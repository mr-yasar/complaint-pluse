# Phase 1 Forensic Audit & Hardening Report

**Database (`data/complaint_pulse.db`):** `13 tables, 2 triggers, 5 indexes` (WAL mode + `PRAGMA foreign_keys = ON`)  
**Test Suite (`pytest -v`):** `37 passed, 0 failed, 0 skipped` (0 warnings)  
**Static Compliance Scan (30 code/config/schema/test files):** `0` banned libraries/imports, `0` stubs/TODOs/`pass`/`NotImplementedError`, `0` Phase 2–6 leaks (`config/rules_v1.json` absent).

## Stage 1 Findings & Stage 2 Fixes Applied

| Severity | File(s) | Issue Found in Stage 1 | Fix Applied in Stage 2 |
| :--- | :--- | :--- | :--- |
| **HIGH** | `config/settings.py` | `SCHEMA_PATH` pointed to `core/schema.sql` instead of root `schema.sql`. | Updated `SCHEMA_PATH` to `PROJECT_ROOT / "schema.sql"` and wired `core/db.py` directly to `SCHEMA_PATH`. |
| **HIGH** | `schema.sql`, `docs/BLUEPRINT_v5.1.md` | Multiple `model_versions` rows could simultaneously have `is_active = 1` (split-brain active model risk). | Added partial unique index `CREATE UNIQUE INDEX idx_one_active_model ON model_versions(is_active) WHERE is_active = 1;`. |
| **HIGH** | `schema.sql`, `docs/BLUEPRINT_v5.1.md` | `clusters` allowed duplicate `(model_version_id, cluster_index)` pairs within the same model version. | Added `UNIQUE (model_version_id, cluster_index)` constraint on `clusters`. |
| **MEDIUM** | `schema.sql`, `docs/BLUEPRINT_v5.1.md` | `sops` allowed `expiry_date < effective_date`. | Added `CHECK (expiry_date >= effective_date)` constraint on `sops`. |
| **MEDIUM** | `core/db.py` | No session context manager existed to guarantee commit/rollback and `conn.close()` on Windows. | Added `@contextmanager def db_session(db_path)` and routed `get_schema_counts` / `init_database` through it. |
| **HIGH** | `core/data_validator.py`, `core/splitter.py` | `NON_IT` rows were not blocked from `VAL_UNSEEN`/`TEST_UNSEEN` tags or `is_multi_issue = 1`. | Enforced `department in IT_DEPARTMENTS` for both unseen novelty tags and `is_multi_issue = 1` in `validate_canonical_df` and `stratified_group_split_70_15_15`. |
| **HIGH** | `core/data_validator.py`, `scripts/prepare_splits.py` | `validate_pii_suite` only checked JSON list type without checking `PII_ENTITY_TYPES` or substring presence in `subject`/`body`; duplicate check existed in `prepare_splits.py`. | Added shared `validate_pii_entities_column` validating strict `type` enum (`AUTH_TOKEN`, `PASSWORD`, `EMAIL`, `IP_ADDR`, `EMP_ID`, `PHONE`) and substring grounding in text. |
| **MEDIUM** | `core/data_validator.py` | Missing validator for Phase 6 E7 SOP Gold Pairs (`val`/`test` disjointness & abstention rules). | Added `validate_sop_gold_pairs(df)` enforcing IT-only `expected_department`, `ABSTAINED_SAFE` empty `expected_sop_id`, `TEMPLATE_GROUNDED` non-empty `expected_sop_id`, and zero `val`/`test` overlap. |
| **HIGH** | `core/guards.py`, `scripts/*.py`, `core/db.py` | Locked-test path checking was duplicated across 6 files with no central `safe_read_csv` traversal firewall. | Created `core/guards.py` (`is_under_locked_test`, `assert_read_allowed`, `safe_read_csv`) and unified `core/db.py` and all Phase 1 scripts to use it. |
| **MEDIUM** | `scripts/check_leakage.py` | Check 4 did not reject `NON_IT` unseen rows; Check 6 did not reject unexpected/unlisted CSVs inside `locked_dir`. | Extended Check 4 to reject `NON_IT` unseen rows and Check 6 to fail on any unlisted file in `locked_dir` (`unlisted_file_in_locked_dir`). |
| **LOW** | `scripts/prepare_splits.py` | CSV serialization used platform default line endings (`\r\n` on Windows). | Standardized `lineterminator="\n"` across split outputs for deterministic byte-for-byte reproducibility. |
| **HIGH** | `tests/` | Missing 13-table downstream lifecycle roundtrip, BLOB roundtrip, active-model/SOP constraint tests, and subprocess CLI tests in paths with spaces. | Added `tests/test_phase1_hardening.py` (8 comprehensive non-mocked stress/lifecycle/CLI tests) and fixed test fixtures to align with hardened PII/IT-only rules. |

## Verification Summary
- **Database Initialization (`python scripts/init_db.py --reset`):** `13 tables, 2 triggers, 5 indexes` in `data/complaint_pulse.db`.
- **Full Pytest Suite (`pytest -v`):** `37 passed in 82.03s` (`tests/test_config_seeds.py` [4], `tests/test_data_validator.py` [6], `tests/test_dedup.py` [3], `tests/test_dual_export.py` [1], `tests/test_kappa.py` [3], `tests/test_phase1_hardening.py` [8], `tests/test_schema.py` [5], `tests/test_splitter_and_leakage.py` [7]).
