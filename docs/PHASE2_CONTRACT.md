# Complaint Pulse — Phase 2 Architectural Contract & Cross-Phase Wiring Blueprint

This contract is the single source of truth tying **Phase 1 (Data & Schema Foundation)** $\leftrightarrow$ **Phase 2 (Privacy-First Intake, CPU Embeddings & Gatekeeper)** $\leftrightarrow$ **Phases 3–6 (Calibration, Routing, Spikes, SOP Retrieval & Flask UI)**. Every Phase 2 step (2.2–2.9) must implement and preserve these exact interfaces and invariants.

---

## A. Upstream Phase 1 Dependencies (MUST Reuse — Never Duplicate)

| Module | Required Reused Symbols & Invariants |
| :--- | :--- |
| `config/settings.py` | `get_hmac_secret()`, `SOURCE_TYPES`, `ALL_CLASSES`, `IT_DEPARTMENTS`, `SPLITS_DIR`, `PII_EVAL_DIR`, `LOCKED_TEST_DIR`, `RESULTS_TABLES_DIR`, `DB_PATH` |
| `core/seeds.py` | `SEEDS = (42, 101, 202, 303, 404)`, `DEFAULT_SEED = 42`, `set_global_seed()` |
| `core/db.py` | `get_connection()`, `db_session()`, `init_database()` (WAL mode + `PRAGMA foreign_keys = ON`) |
| `core/guards.py` | `assert_read_allowed()`, `safe_read_csv()`, `is_under_locked_test()` (all data reads guarded; `allow_locked_test=True` only in final sealed evaluation/audit) |
| `schema.sql` | `intake_queue` (masked text only + sanitized `error_class`, `error_hash`, `retry_count`, `last_error_at`) and `emails_ingested` (composite `UNIQUE (sender_hash, content_sha256, time_bucket)`) |

---

## B. Internal Phase 2 Dataflow Contract

### 1. `core/cleaner.py`
- **Input**: `(subject_raw: str | None, body_raw: str | None)`
- **Output**: `clean_subject_and_body(...) -> (clean_subject: str, clean_body: str)` and `clean_email_text_with_stats(...) -> (cleaned_text: str, stats: CleaningStats)`
- **Invariant**: Strips HTML tags/entities, quoted reply chains, and email boilerplate footers while **preserving** IT diagnostic tokens (error codes, software versions, ports such as `:8443`, `HTTP 500.12`, `ORA-01017`) **and** raw PII strings so `pii_masker` can accurately count and mask every entity.

### 2. `core/pii_masker.py`
- **Input**: `(clean_subject, clean_body)` + `sender_raw`
- **Output**: `MaskResult(masked_text, redaction_count, pii_types)` + 64-char hex HMAC-SHA256 `sender_hash` (keyed via `get_hmac_secret()`)
- **Invariant**: Detects and masks 6 ordered entities (`AUTH_TOKEN`, `PASSWORD`, `EMAIL`, `IP_ADDR`, `EMP_ID`, `PHONE`); preserves IT routing cues (`password reset`, `VPN`, `port :8443`, `HTTP 500.12`, `INC-12345`); **zero** raw secret bytes survive in masked outputs or logs.

### 3. `core/intake_staging.py`
- **Input**: Single email (from Flask UI in Phase 6) OR temporary CSV/JSON batch upload path
- **Output**: `queue_id` (`int`) or `BatchStageSummary` persisted into `intake_queue` (`status='PENDING'`)
- **Invariant**: Cleaning, PII masking, and HMAC pseudonymization execute strictly in RAM before any SQLite write; temporary batch files are **always** removed via `os.unlink()` inside a `finally` block even on corrupt/failing input; all CSV reads go through `core/guards.py`.

### 4. `core/intake_worker.py`
- **Input**: `intake_queue` rows where `status='PENDING'` and `retry_count < 3`
- **Output**: `emails_ingested` rows + `WorkerBatchResult`
- **Invariant**:
  - Recovers stale `PROCESSING` rows after crash/timeout before claiming work.
  - Derives UTC `YYYY-MM-DDTHH` `time_bucket`.
  - Uses composite `UNIQUE (sender_hash, content_sha256, time_bucket)` to distinguish same-sender duplicates (graceful `DONE` without double-insert) from multi-sender outage spikes (all distinct senders inserted).
  - Failures log only sanitized `error_class` + `error_hash` — **never** raw `str(exc)` (which could leak raw text/PII).

### 5. `core/embedder.py`
- **Input**: Masked complaint texts (formatted deterministically via `format_email_for_embedding`)
- **Output**: `(N, 384) float32` L2-normalized CPU embeddings (`all-MiniLM-L6-v2` ONLY) with SHA-256 keyed `.npy` disk cache.
- **Invariant**: Offline-capable once cached, deterministic CPU execution, unit-norm float32 vectors.

### 6. `core/gatekeeper.py`
- **Input**: Masked `(subject, body)` or precomputed `(N, 384)` embeddings
- **Output**: `(is_it: int, gatekeeper_prob: float)` compatible with `intake_worker` (`emails_ingested.is_it`, `emails_ingested.gatekeeper_prob`)
- **Invariant**: Binary IT vs. `NON_IT` gatekeeping with calibrated/probabilistic confidence score in `[0.0, 1.0]`.

### 7. `experiments/exp_e1_gatekeeper_pii.py`
- **Scope**: Benchmarks TF-IDF vs. MiniLM Gatekeeper (including Hard-Negative FPR on `NON_IT` hard negatives), 3-department IT Logistic Regression baseline, and PII Dev/Final Recall + privacy-safe False-Negative shape catalog across `SEEDS = (42, 101, 202, 303, 404)`.

---

## C. Downstream Phase 3–6 Guarantees (Why These Contracts Matter)

- **Phase 3 (Calibration, K-Means++, Novelty)**: Imports `MiniLMEmbedder` and `format_email_for_embedding` directly from `core/embedder.py` so E1, E2, E3, E4, E5, and live runtime produce **bit-identical** 384-D unit vectors.
- **Phase 4 (CRS Router & Rules)**: Depends on `cleaner` + `pii_masker` preserving diagnostic cues (`password`, `MFA`, `VPN`, `HTTP 500`, `ORA-01017`, `:8443`) while removing raw secrets.
- **Phase 5 (Rolling Z-Score Spikes)**: Depends on `emails_ingested.sender_hash` + UTC `time_bucket` (`YYYY-MM-DDTHH`) + composite unique key allowing $N$ distinct senders with identical outage text in the same hour.
- **Phase 6 (Flask UI)**: Calls `stage_single_email()` and `ingest_batch_file()` directly — zero duplicated privacy or masking logic in web routes.
