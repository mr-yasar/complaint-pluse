# Phase 8 Architectural & SRE Contract (`docs/PHASE8_CONTRACT.md`)

## Scope Breakdown
- **Step 8.1 (ACTIVE):** `draft_etag` & ETag cache-coherency seam fix + 3-phase 50-VU real-TCP load test (with under-load RBAC isolation audit) + 500-email 10-wave soak test (GC-normalized heap slope, exact SQLite row/FK/JSONL reconciliation, WAL `TRUNCATE` reclamation) + 4-panel 300-DPI SRE figure + 20 live-TCP tests.
- **Step 8.2 (COMPLETE):** 8-scenario live-TCP chaos fault-injection drills (`8/8 PASS`) & 3 × 10-way `asyncio.Barrier` atomic race stress tests (`3/3 PASS`). Report: `results/tables/e8_step82_chaos_races_report.json`.
- **Step 8.3 (COMPLETE — FINAL PHASE 8 SEAL):** 120-payload 12-class live-TCP adversarial API fuzzer (`120/120 PASS`), active-attack legitimate-officer collateral isolation, post-attack DB/JSONL/PII/SHA-256 forensics, 4-panel 300-DPI Figure #2 (`results/figures/e8_chaos_8drill_and_fuzzer120_val.png`), unified master verdict (`results/tables/e8_phase8_master_slo_verdict.json`, `phase8_all_gates_passed: true`), and 22 non-mocked live-TCP tests (`tests/test_phase8_fuzzer_and_seal.py`).

## Non-Negotiable Phase 8 Guardrails
- `data/locked_test/` (`MANIFEST.sha256`, `test_balanced.csv`, `test_skewed.csv`, `pii_final_100.csv`) MUST remain read-only (`0o444`) and untouched — reserved strictly for Phase 9.
- ZERO modifications to `schema.sql`, Phase 1–6 `core/*.py` modules, live model artifacts (`e1..e6`), or manifests.
- 100% offline CPU execution (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`), zero external APIs, zero CDN URLs, zero new pip/npm packages.
- All load/soak DBs and logs live strictly inside `tempfile.TemporaryDirectory()`.

## Step 8.1 Quantitative SLO Contract (`e8_step81_load_soak_report.json`)
| SLO Key | Target Threshold |
|---|---|
| `zero_http_5xx` | `http_5xx_count == 0` |
| `zero_sqlite_lock_errors` | `sqlite_lock_errors == 0` |
| `zero_cross_dept_rbac_leaks_under_load` | `cross_dept_leak_count == 0` |
| `zero_raw_pii_leaks` | `raw_pii_bytes_found == 0` |
| `zero_corrupt_jsonl_lines` | `corrupt_log_lines == 0` |
| `exact_sqlite_row_reconciliation_ok` | `True` (`orphan_reply_drafts == 0`, exact deltas) |
| `db_integrity_and_fk_ok` | `PRAGMA integrity_check == "ok"`, `foreign_key_check == []` |
| `dept_read_p95_under_500ms` | Warmup 10-VU `dept_reads.p95_ms < 500.0` (single-worker Windows `h11` loopback) |
| `health_spa_p95_under_2500ms_under_50vu_ml_storm` | Peak 50-VU barrier storm with concurrent CPU MiniLM workers `health_spa.p95_ms < 2500.0` |
| `peak_50vu_dept_read_p95_under_2000ms` | Peak 50-VU barrier storm `dept_reads.p95_ms < 2000.0` |
| `peak_50vu_vs_bare_fastapi_ok` | `peak_50vu.dept_reads.p95_ms <= max(500.0, bare_fastapi_50vu.p95_ms * 3.5)` (accounts for 5 concurrent CPU MiniLM neural-net workers sharing the single Python GIL) |
| `cooldown_recovery_ok` | `cooldown.p95_ms <= max(peak.p95_ms * 1.15, warmup.p95_ms * 2.5, 250.0)` |
| `soak_gc_heap_delta_under_25mb` | `wave_2_to_10_heap_delta_mb < 25.0` |
| `soak_heap_slope_under_5mb_per_100` | `heap_slope_mb_per_100_emails < 5.0` |
| `wal_truncate_reclaimed_ok` | `post_wal_kb <= pre_wal_kb` and `post_wal_kb <= 64.0` |
| `zero_connection_and_thread_leaks` | `active_connection_count == 0`, `post_shutdown_thread_delta <= 1` |

## Canonical `draft_etag` Seam Contract
- `GET /api/v1/tickets/{complaint_id}` returns:
  - HTTP `ETag` header hashing the full serialized `TicketDetailResponse` (including `draft_etag` & draft status/text).
  - Body field `draft_etag`: exact quoted ETag from `api.routers.ops._draft_etag(draft_id, draft_text, _current_draft_status(...))` when a draft exists, else `None`.
- `POST /api/v1/drafts/{draft_id}/decision` validates `If-Match` strictly against `_draft_etag(...)` (`409` on mismatch, including ticket-level ETag!).
- `POST /api/v1/tickets/{complaint_id}/override` and `/resolve` validate `If-Match` strictly against `_compute_live_ticket_etag(...)` (byte-identical to `GET /tickets/{complaint_id}`'s `ETag` header).
- Frontend `ComplaintPulseClient` automatically invalidates the active officer's cached GET ETags after every successful mutating non-auth request so immediate refreshes never receive stale `304` payloads.

## Step 8.3 Adversarial API Fuzzer Contract & Final Phase 8 Release Sign-Off
- **120-Payload 12-Class Live-TCP Fuzzer:** `experiments/exp_e8_step83_fuzzer_and_seal.py` (`12 classes × 10 probes = 120`, deterministic `corpus_sha256: 9db3996bfdebfe8166829b565da936a3860cd00694373db2969128e1fb94bda2`).
- **4 Genuine Security/Reliability Bugs Caught & Surgically Patched During Step 8.3:**
  1. `C08-03` (`api/app.py`, `api/middleware.py`): 128-bit integer path parameter (`GET /api/v1/tickets/99999999999999999999999`) threw SQLite `OverflowError` → HTTP `500`. Fixed with 64-bit signed-int guard (`404`) + global `OverflowError` handler (`400`).
  2. `C11-02` (`api/schemas.py`): Pydantic v2 lax `bool` silently coerced `"acknowledge_security_hold": "yes"` to `True`, bypassing the `SECURITY_HOLD_ESCALATION` acknowledgment gate. Fixed by enforcing `StrictBool` on both `acknowledge_security_hold` and `confirm_rollback` (`422`).
  3. `C12-05` (`api/middleware.py`): Duplicate `Authorization` headers accepted the first header (`200`), risking proxy-desync smuggling. Fixed by rejecting `>1` `Authorization` headers with `400 DUPLICATE_AUTH_HEADER`.
  4. `C10-08` (`api/app.py`): Unknown usernames (e.g., email addresses) on failed login were written raw into `security_audit_logs.officer_id`. Fixed by hashing unknown actors as `unknown:<sha256[:10]>`.
- **ReDoS vs Neural Tokenization Note (Honest Finding, Zero `core/*.py` Edits):** All ten `20 KB` ReDoS bombs pass `core/cleaner.py` + `core/pii_masker.py` in `< 25 ms` (measured `0.31–20.27 ms`, zero catastrophic backtracking), and HTTP firewall routes (`C03-05..10`) complete in `< 250 ms`. The 4 full-neural-net `POST /api/v1/intake/email` 20 KB repeated-token probes (`C03-01..04`) trigger HuggingFace WordPiece tokenization of ~12,000 tokens before MiniLM truncates to 256 tokens (`~205–1013 ms` depending on CPU clock; bounded `< 1500 ms`). Flagged cleanly as a post-Phase-8 optimization item (pre-truncate text in frozen `core/embedder.py` before tokenization).
- **Master Release Verdict (`results/tables/e8_phase8_master_slo_verdict.json`):** `phase8_all_gates_passed: true` (`16/16` Step 8.1 SLOs + `8/8` Chaos & `3/3` Atomic Races + `120/120` Fuzzer Probes + Active-Attack Collateral Isolation + Post-Attack DB/JSONL/PII/SHA-256 Forensics).
- **Locked Test Status:** `data/locked_test/` (`MANIFEST.sha256`, `test_balanced.csv`, `test_skewed.csv`, `pii_final_100.csv`) remains read-only (`0o444`) and untouched — reserved strictly for Phase 9.
