# Phase 2 Forensic Audit & Sign-Off Report

**Full Test Suite (`pytest -v`):** `113 passed, 0 failed, 0 skipped` (`37` Phase 1 + `76` Phase 2)  
**Static Compliance Scan (45 files across `core/`, `config/`, `scripts/`, `experiments/`, `tests/`, `schema.sql`, `requirements.txt`, `.gitignore`):**
- **Banned imports/libraries in production code:** `0` *(3 string hits in `tests/test_embedder.py` and `tests/test_gatekeeper.py` are negative unit-test assertions verifying banned-model rejection).*
- **Stubs (`TODO`, `FIXME`, `NotImplementedError`, bare `pass`) or hardcoded `E:\...` paths:** `0`
- **Phase 3+ leaks (`CalibratedClassifierCV`, `LinearSVC`, `KMeans`, `config/rules_v1.json`, routing/priority/spike/SOP/Flask UI):** `0`
- **Raw PII or `str(exc)` disk leaks:** `0` (verified across SQLite `.db`/`.db-wal`/`.db-shm` binary scans and all E1 output CSV/MD/JSON artifacts)

---

## Stage 1 Findings & Fixes Summary

| Area | Severity | Observation During Audit | Resolution / Status |
| :--- | :--- | :--- | :--- |
| `core/embedder.py` (`_get_model`) | **HIGH** *(fixed in Step 2.6)* | Calling `SentenceTransformer(..., local_files_only=False)` on an offline machine caused ~60s HTTP retry stalls even after caching `all-MiniLM-L6-v2`. | Implemented cache-first loading (`local_files_only=True` first, fallback to `False` only on `OSError` when uncached). |
| `core/pii_masker.py` (`_IPV4_RE`) | **MEDIUM** *(fixed in Step 2.3)* | Trailing lookahead `(?![\w.])` failed to redact sentence-ending IPv4s like `192.168.1.50.`. | Updated lookahead to `(?!\.\w\|\w)`, catching sentence-ending IPv4s while rejecting 5-octet/domain strings. |
| `docs/PHASE2_CONTRACT.md` vs `core/cleaner.py` | **LOW** *(doc note)* | Contract sketch wrote `clean_subject_and_body -> (clean_subject, clean_body, stats)` while Step 2.2 spec implemented `clean_subject_and_body -> (str, str)` and `clean_email_text_with_stats -> (str, CleaningStats)`. | Both functions match Step 2.2–2.8 callers seamlessly; documented here with zero breaking impact. |
| `core/guards.py` coverage | **VERIFIED** | Every CSV/file read in Phase 2 (`intake_staging.py`, `exp_e1_gatekeeper_pii.py`) routes through `assert_read_allowed` / `safe_read_csv`. | Verified via unit and subprocess tests (`--split test` without `--allow-locked-test` exits non-zero). |
| Windows path-with-spaces (`E:\complaint pluse`) | **VERIFIED** | Tested atomic `os.replace` `.npy` caching, `os.unlink` temp cleanup, `utf-8-sig` CSV parsing, and subprocess CLI execution from repo root. | All integration and subprocess tests pass cleanly. |

---

## MiniLM CPU Latency Benchmark (`all-MiniLM-L6-v2`)

Measured via `MiniLMEmbedder.benchmark_single_latency` across 10 masked complaint texts (`warmup=3`, `device="cpu"`):

| Metric | Observed Value | Target / Note |
| :--- | :---: | :--- |
| `min_ms` | `53.030 ms` | CPU eager-mode PyTorch |
| `median_ms` | `57.052 ms` | Target: `50.0 ms` (`meets_target: False`, within `+7.1 ms` on local CPU) |
| `mean_ms` | `56.358 ms` | Steady-state single-email encode |
| `p95_ms` | `59.067 ms` | Tight tail latency (`53–59 ms`) |
| `max_ms` | `59.297 ms` | No cold-start spikes after warmup |

---

## Exact Passing Test Breakdown (`113 / 113 PASSED`)

| Suite | File | Tests Passed |
| :--- | :--- | :---: |
| Phase 1 | `tests/test_config_seeds.py` | 4 |
| Phase 1 | `tests/test_data_validator.py` | 6 |
| Phase 1 | `tests/test_dedup.py` | 3 |
| Phase 1 | `tests/test_dual_export.py` | 1 |
| Phase 1 | `tests/test_kappa.py` | 3 |
| Phase 1 | `tests/test_schema.py` | 5 |
| Phase 1 | `tests/test_splitter_and_leakage.py` | 7 |
| Phase 1 | `tests/test_phase1_hardening.py` | 8 |
| **Phase 1 Subtotal** | **8 files** | **37** |
| Phase 2 (2.2) | `tests/test_cleaner.py` | 10 |
| Phase 2 (2.3) | `tests/test_pii_masker.py` | 15 |
| Phase 2 (2.4) | `tests/test_intake_staging.py` | 8 |
| Phase 2 (2.5) | `tests/test_intake_worker.py` | 10 |
| Phase 2 (2.6) | `tests/test_embedder.py` | 11 |
| Phase 2 (2.7) | `tests/test_gatekeeper.py` | 10 |
| Phase 2 (2.8) | `tests/test_exp_e1.py` | 7 |
| Phase 2 (2.9) | `tests/test_phase2_integration.py` | 5 |
| **Phase 2 Subtotal** | **8 files** | **76** |
| **Grand Total** | **16 test files** | **113 / 113 PASSED** |
