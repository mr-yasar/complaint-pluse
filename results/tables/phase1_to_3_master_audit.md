# Complaint Pulse — Grand Master Phase 1 -> Phase 3 Forensic Audit & Gap-Closure Report

This report documents the comprehensive 7-point forensic audit, surgical gap closure, offline verification, and unbroken end-to-end integration validation across **Phase 1 (Data & Schema Foundation)**, **Phase 2 (Privacy-First Intake, CPU Embeddings & Gatekeeper)**, and **Phase 3 (Calibration, 3-Dept Classifier, Spherical K-Means++ Clustering & Novelty Gate)**.

---

## 1. Blueprint v5.1 & Cross-Phase Traceability Matrix (Phases 1–3)

> **Blueprint Status Note:** [BLUEPRINT_v5.1.md](file:///e:/complaint%20pluse/docs/BLUEPRINT_v5.1.md) contains locked **Section 5 (SQLite Relational Schema)** (`schema.sql`) alongside a placeholder header for full-text paste; all Phase 1–3 functional rules, formulas, and constraints are locked across `.antigravityrules`, `AGENTS.md`, [PHASE2_CONTRACT.md](file:///e:/complaint%20pluse/docs/PHASE2_CONTRACT.md), [PHASE3_CONTRACT.md](file:///e:/complaint%20pluse/docs/PHASE3_CONTRACT.md), [PROVENANCE.md](file:///e:/complaint%20pluse/docs/PROVENANCE.md), and [annotation_guidelines.md](file:///e:/complaint%20pluse/docs/annotation_guidelines.md).

### Phase 1 — Data & Database Foundation (`37` tests)

| Requirement | Module / File | Key Symbols | Tests | Status |
| :--- | :--- | :--- | :--- | :--- |
| Workspace & banned-scope rules | [.antigravityrules](file:///e:/complaint%20pluse/.antigravityrules), [AGENTS.md](file:///e:/complaint%20pluse/AGENTS.md), [.gitignore](file:///e:/complaint%20pluse/.gitignore), [requirements.txt](file:///e:/complaint%20pluse/requirements.txt) | Fixed classes, banned list, CPU pins | `test_requirements_txt_covers_all_third_party_imports_in_repo` | COMPLETE |
| Deterministic seeding & strict config | [core/seeds.py](file:///e:/complaint%20pluse/core/seeds.py), [config/settings.py](file:///e:/complaint%20pluse/config/settings.py) | `SEEDS`, `set_global_seed`, `get_hmac_secret`, `CANONICAL_COLUMNS` | [test_config_seeds.py](file:///e:/complaint%20pluse/tests/test_config_seeds.py) (4) | COMPLETE |
| 13-table WAL SQLite schema & triggers | [schema.sql](file:///e:/complaint%20pluse/schema.sql), [core/db.py](file:///e:/complaint%20pluse/core/db.py), [scripts/init_db.py](file:///e:/complaint%20pluse/scripts/init_db.py) | `get_connection`, `db_session`, `init_database`, `trg_audit_logs_no_*` | [test_schema.py](file:///e:/complaint%20pluse/tests/test_schema.py) (5), [test_phase1_hardening.py](file:///e:/complaint%20pluse/tests/test_phase1_hardening.py) (8) | COMPLETE |
| Central locked-test firewall | [core/guards.py](file:///e:/complaint%20pluse/core/guards.py) | `is_under_locked_test`, `assert_read_allowed`, `safe_read_csv` | [test_phase1_hardening.py](file:///e:/complaint%20pluse/tests/test_phase1_hardening.py), [test_phase1_to_3_grand_e2e.py](file:///e:/complaint%20pluse/tests/test_phase1_to_3_grand_e2e.py) | COMPLETE |
| Raw provenance & annotation rubric | [PROVENANCE.md](file:///e:/complaint%20pluse/docs/PROVENANCE.md), [annotation_guidelines.md](file:///e:/complaint%20pluse/docs/annotation_guidelines.md), [scripts/inspect_raw_datasets.py](file:///e:/complaint%20pluse/scripts/inspect_raw_datasets.py) | `inspect_directory`, `load_tabular_file` | CLI & guarded CSV check | COMPLETE |
| Canonical, suite, PII & SOP validators | [core/data_validator.py](file:///e:/complaint%20pluse/core/data_validator.py), [scripts/validate_curated_data.py](file:///e:/complaint%20pluse/scripts/validate_curated_data.py) | `validate_canonical_df`, `validate_core_suite`, `validate_skewed_suite`, `validate_pii_suite`, `validate_sop_gold_pairs` | [test_data_validator.py](file:///e:/complaint%20pluse/tests/test_data_validator.py) (6) | COMPLETE |
| Near-duplicate removal (`cos > 0.92`) | [core/dedup.py](file:///e:/complaint%20pluse/core/dedup.py), [scripts/deduplicate_corpus.py](file:///e:/complaint%20pluse/scripts/deduplicate_corpus.py) | `normalize_for_dedup`, `remove_near_duplicates` | [test_dedup.py](file:///e:/complaint%20pluse/tests/test_dedup.py) (3) | COMPLETE |
| Blind dual-annotation & Kappa (`0.80/0.70`) | [scripts/export_dual_annotation.py](file:///e:/complaint%20pluse/scripts/export_dual_annotation.py), [scripts/compute_kappa.py](file:///e:/complaint%20pluse/scripts/compute_kappa.py) | `export_dual_annotation`, `compute_kappa_report` | [test_dual_export.py](file:///e:/complaint%20pluse/tests/test_dual_export.py) (1), [test_kappa.py](file:///e:/complaint%20pluse/tests/test_kappa.py) (3) | COMPLETE |
| Group 70/15/15 splitter, PII split & 6-check audit | [core/splitter.py](file:///e:/complaint%20pluse/core/splitter.py), [scripts/prepare_splits.py](file:///e:/complaint%20pluse/scripts/prepare_splits.py), [scripts/check_leakage.py](file:///e:/complaint%20pluse/scripts/check_leakage.py) | `stratified_group_split_70_15_15`, `split_pii_dev_final`, `write_manifest`, `run_leakage_audit` | [test_splitter_and_leakage.py](file:///e:/complaint%20pluse/tests/test_splitter_and_leakage.py) (7) | COMPLETE |

### Phase 2 — Privacy Intake, CPU Embeddings & Gatekeeper (`76` tests)

| Requirement | Module / File | Key Symbols | Tests | Status |
| :--- | :--- | :--- | :--- | :--- |
| Phase 2 architectural contract | [PHASE2_CONTRACT.md](file:///e:/complaint%20pluse/docs/PHASE2_CONTRACT.md) | Interface & privacy invariants | Audited vs code | COMPLETE |
| Stdlib HTML/reply/signature cleaner | [core/cleaner.py](file:///e:/complaint%20pluse/core/cleaner.py) | `CleaningStats`, `strip_html`, `strip_reply_chains`, `strip_disclaimers_and_signatures`, `clean_email_text_with_stats`, `clean_subject_and_body` | [test_cleaner.py](file:///e:/complaint%20pluse/tests/test_cleaner.py) (10) | COMPLETE |
| 6-entity PII masker & HMAC sender hash | [core/pii_masker.py](file:///e:/complaint%20pluse/core/pii_masker.py) | `MaskResult`, `hash_sender`, `mask_text`, `mask_email`, `abstract_pattern_shape` | [test_pii_masker.py](file:///e:/complaint%20pluse/tests/test_pii_masker.py) (15) | COMPLETE |
| RAM-only staging & temp cleanup | [core/intake_staging.py](file:///e:/complaint%20pluse/core/intake_staging.py) | `BatchRowError`, `BatchStageSummary`, `stage_single_email`, `ingest_batch_file` | [test_intake_staging.py](file:///e:/complaint%20pluse/tests/test_intake_staging.py) (8) | COMPLETE |
| Spike-safe worker & sanitized retries | [core/intake_worker.py](file:///e:/complaint%20pluse/core/intake_worker.py) | `compute_content_sha256`, `compute_time_bucket`, `sanitize_exception`, `reclaim_stale_processing_rows`, `process_intake_batch` | [test_intake_worker.py](file:///e:/complaint%20pluse/tests/test_intake_worker.py) (10) | COMPLETE |
| CPU-only `all-MiniLM-L6-v2` + `.npy` cache + BLOBs | [core/embedder.py](file:///e:/complaint%20pluse/core/embedder.py) | `MiniLMEmbedder`, `format_email_for_embedding`, `serialize_vector_blob`, `deserialize_vector_blob`, `validate_unit_embeddings` | [test_embedder.py](file:///e:/complaint%20pluse/tests/test_embedder.py) (11) | COMPLETE |
| Binary Non-IT Gatekeeper (`tfidf` / `minilm`) | [core/gatekeeper.py](file:///e:/complaint%20pluse/core/gatekeeper.py) | `GatekeeperModel` | [test_gatekeeper.py](file:///e:/complaint%20pluse/tests/test_gatekeeper.py) (10) | COMPLETE |
| Experiment E1 benchmark & Phase 2 E2E | [experiments/exp_e1_gatekeeper_pii.py](file:///e:/complaint%20pluse/experiments/exp_e1_gatekeeper_pii.py) | `run_e1`, `evaluate_pii_dataset` | [test_exp_e1.py](file:///e:/complaint%20pluse/tests/test_exp_e1.py) (7), [test_phase2_integration.py](file:///e:/complaint%20pluse/tests/test_phase2_integration.py) (5) | COMPLETE |

### Phase 3 — Calibration, 3-Dept Classifier, Spherical K-Means++ & Novelty (`81` tests + `6` Grand E2E)

| Requirement | Module / File | Key Symbols | Tests | Status |
| :--- | :--- | :--- | :--- | :--- |
| Phase 3 architectural contract | [PHASE3_CONTRACT.md](file:///e:/complaint%20pluse/docs/PHASE3_CONTRACT.md) | Sections 1–6 | Audited vs code | COMPLETE |
| Multiclass calibration metrics & 300-DPI plot | [core/calibration.py](file:///e:/complaint%20pluse/core/calibration.py) | `CalibrationBin`, `CalibrationSummary`, `compute_top1_ece`, `evaluate_calibration_suite`, `plot_reliability_diagram` | [test_calibration.py](file:///e:/complaint%20pluse/tests/test_calibration.py) (12) | COMPLETE |
| 3-dept classifier (`l2_lr`, `linear_svm_*`) | [core/classifier.py](file:///e:/complaint%20pluse/core/classifier.py) | `ITDepartmentClassifier`, `softmax_stable`, `MODEL_DB_METADATA` | [test_classifier.py](file:///e:/complaint%20pluse/tests/test_classifier.py) (12) | COMPLETE |
| Experiment E2 calibration & winner lock | [experiments/exp_e2_calibration.py](file:///e:/complaint%20pluse/experiments/exp_e2_calibration.py) | `select_winning_calibrated_model`, `run_e2` | [test_exp_e2.py](file:///e:/complaint%20pluse/tests/test_exp_e2.py) (8) | COMPLETE |
| Pure Spherical K-Means++ & SQLite centroids | [core/clustering.py](file:///e:/complaint%20pluse/core/clustering.py) | `SphericalKMeansClusterer`, `run_k_sweep`, `select_optimal_k`, `compute_laplace_support` | [test_clustering.py](file:///e:/complaint%20pluse/tests/test_clustering.py) (15) | COMPLETE |
| Constrained novelty gate & 95% bootstrap CIs | [core/novelty.py](file:///e:/complaint%20pluse/core/novelty.py) | `NoveltyGate`, `tune_tau_nov`, `bootstrap_novelty_cis`, `verify_disjoint_unseen_sub_issues` | [test_novelty.py](file:///e:/complaint%20pluse/tests/test_novelty.py) (16) | COMPLETE |
| Experiment E5 clustering & novelty benchmark | [experiments/exp_e5_clustering_novelty.py](file:///e:/complaint%20pluse/experiments/exp_e5_clustering_novelty.py) | `run_e5`, `plot_k_sweep_stability`, `plot_novelty_similarity_histogram` | [test_exp_e5.py](file:///e:/complaint%20pluse/tests/test_exp_e5.py) (10) | COMPLETE |
| Phase 3 & Grand E2E cross-phase integration | [tests/test_phase3_integration.py](file:///e:/complaint%20pluse/tests/test_phase3_integration.py), [tests/test_phase1_to_3_grand_e2e.py](file:///e:/complaint%20pluse/tests/test_phase1_to_3_grand_e2e.py) | P1->P2->P3 unbroken chain, offline check, `NaN` trap checks | [test_phase3_integration.py](file:///e:/complaint%20pluse/tests/test_phase3_integration.py) (8), [test_phase1_to_3_grand_e2e.py](file:///e:/complaint%20pluse/tests/test_phase1_to_3_grand_e2e.py) (6) | COMPLETE |

---

## 2. Exact Defects, `NaN`-Traps & Dependency Gaps Found and Fixed (Stages 1–2)

| # | File | Line / Function | Issue Discovered | Fix Applied |
| :-: | :--- | :--- | :--- | :--- |
| 1 | [requirements.txt](file:///e:/complaint%20pluse/requirements.txt) | Line 5 | Direct imports `import torch` in `core/embedder.py` and `core/seeds.py` relied on transitive pull from `sentence-transformers` instead of explicit declaration. | Pinned `torch>=2.2,<3.0` explicitly in `requirements.txt`. |
| 2 | [.gitignore](file:///e:/complaint%20pluse/.gitignore) | Line 11 | `results/models/` was missing from `.gitignore`, risking accidental commits of `.joblib` artifacts. | Added `results/models/` ignore rule cleanly. |
| 3 | [experiments/exp_e2_calibration.py](file:///e:/complaint%20pluse/experiments/exp_e2_calibration.py) | `_guarded_read_csv` | Loaded CSVs without string `dtype={...}`, allowing numeric-like `sub_issue_id`/`template_id` mixed with blank cells to coerce to `float64` (`"101.0"` / `NaN`), and wrote CSVs without explicit UTF-8 / `\n`. | Added explicit string `dtype` preservation and `encoding="utf-8", lineterminator="\n"` on CSV exports. |
| 4 | [experiments/exp_e5_clustering_novelty.py](file:///e:/complaint%20pluse/experiments/exp_e5_clustering_novelty.py) | `_guarded_read_csv`, `run_e5` line 675 | Loaded CSVs without string `dtype={...}`, and `eval_it_df.loc[unseen_mask, "sub_issue_id"].astype(str)` could turn null entries into `"nan"`; CSV exports lacked explicit UTF-8 / `\n`. | Added explicit string `dtype` preservation, `.fillna("").astype(str).str.strip()`, and `encoding="utf-8", lineterminator="\n"` on CSV exports. |
| 5 | [experiments/exp_e1_gatekeeper_pii.py](file:///e:/complaint%20pluse/experiments/exp_e1_gatekeeper_pii.py) | `read_kwargs`, exports | `department`, `template_id`, `sub_issue_id`, `novelty_split_tag`, `source_type` lacked string `dtype` lock; CSV exports lacked `encoding="utf-8", lineterminator="\n"`. | Extended string `dtype` dictionary and normalized CSV exports. |
| 6 | [core/novelty.py](file:///e:/complaint%20pluse/core/novelty.py) | `compute_per_sub_issue_unseen_recall` | Null/NaN `np.nan` in `unseen_sub_issue_ids` relied on string check `raw_id is None` before `str(raw_id)`. | Added explicit `if raw_id is None or pd.isna(raw_id): raise ValueError(...)`. |
| 7 | [core/dedup.py](file:///e:/complaint%20pluse/core/dedup.py) | `remove_near_duplicates` | Null/blank `email_id` values converted to literal `"nan"` via `str(...)` instead of failing validation. | Added fail-fast null/blank `email_id` check raising `ValueError`. |
| 8 | [core/splitter.py](file:///e:/complaint%20pluse/core/splitter.py) | `assign_group_keys`, `stratified_group_split_70_15_15` | Null `email_id` could become `"ID::nan"`; null `department` or `novelty_split_tag` converted via `.astype(str)` before explicit null validation. | Added explicit null/blank guards for `email_id`, `department`, and `novelty_split_tag`. |
| 9 | [core/intake_staging.py](file:///e:/complaint%20pluse/core/intake_staging.py) | `_extract_sender`, `ingest_batch_file` | JSON float `NaN` in `subject`/`body`/`sender_raw` would coerce to `"nan"` via `str(...)`. | Added stdlib `_is_missing_or_nan()` and `_coerce_optional_text()`. |
| 10 | [scripts/export_dual_annotation.py](file:///e:/complaint%20pluse/scripts/export_dual_annotation.py) | `_stratified_sample`, `export_dual_annotation` | Null `email_id` or null `department` lacked pre-stratification check and explicit UTF-8 / `\n` CSV flags. | Added null/blank `email_id` and null `department` validation plus `encoding="utf-8", lineterminator="\n"`. |
| 11 | [scripts/inspect_raw_datasets.py](file:///e:/complaint%20pluse/scripts/inspect_raw_datasets.py) | `load_tabular_file` | Used raw `pd.read_csv(file_path)` after `assert_read_allowed` instead of central `safe_read_csv`. | Routed CSV reading through `safe_read_csv(file_path, allow_locked_test=False)`. |
| 12 | [core/embedder.py](file:///e:/complaint%20pluse/core/embedder.py) | `MiniLMEmbedder._get_model` | Offline missing-cache raised generic HuggingFace/OS error instead of actionable instructions. | Caught `OSError` when `local_files_only=True` and raised contextual `FileNotFoundError` (`OSError` subclass). |
| 13 | [docs/PHASE2_CONTRACT.md](file:///e:/complaint%20pluse/docs/PHASE2_CONTRACT.md), [docs/PHASE3_CONTRACT.md](file:///e:/complaint%20pluse/docs/PHASE3_CONTRACT.md) | Interface descriptions | Minor docstring/symbol mismatches (`clean_subject_and_body` signature note; `CalibrationReport` vs `CalibrationSummary`). | Synchronized both contract docs 100% with implemented interfaces. |
| 14 | [scripts/compute_kappa.py](file:///e:/complaint%20pluse/scripts/compute_kappa.py), [scripts/deduplicate_corpus.py](file:///e:/complaint%20pluse/scripts/deduplicate_corpus.py) | CSV exports | Missing explicit `encoding="utf-8", lineterminator="\n"` and `.fillna("")` on disagreement text export. | Standardized UTF-8 `\n` exports and `fillna("")`. |

---

## 3. Offline Viva Mode, Security, Artifact & Downstream Readiness Proof

- **100% Offline Viva Mode Verified:** `HF_HUB_OFFLINE=1` + `TRANSFORMERS_OFFLINE=1` + `MiniLMEmbedder(local_files_only=True)` loaded cached `sentence-transformers/all-MiniLM-L6-v2` on CPU cleanly and produced `(2, 384) float32` unit embeddings with max L2 norm deviation `0.0`.
- **Anti-Cheat Scan & Data Hygiene:**
  - `0` stubs (`TODO`, `FIXME`, `NotImplementedError`, bare `pass` stub functions), `0` hardcoded `E:\...` paths or production secrets, `0` skips/`MagicMock`/`@patch` mocks, `0` banned imports in production files.
  - Real data folders (`data/raw`, `data/processed`, `data/splits`, `data/pii_eval`, `data/locked_test`) and `results/figures` contain ONLY `.gitkeep`.
- **Lightweight Artifacts (`< 200 KB` budget):** `p2_gatekeeper.joblib` (`4.14 KB`), `e2_winner.joblib` (`30.08 KB`), `e5_clusterer.joblib` (`10.59 KB`), `e5_novelty.json` (`0.26 KB`).
- **300-DPI Agg Figures:** `e2_reliability_diagram_val.png` (`2101x2206` px, `223.55 KB`), `e5_k_sweep_stability_val.png` (`3630x1545` px, `283.79 KB`), `e5_novelty_similarity_hist_val.png` (`2550x1530` px, `177.70 KB`); `0` leaked figures.
- **Zero-PII Disk Audit:** `135,168` SQLite `.db`/WAL bytes and all Phase 1–3 `.csv`, `.json`, and `.md` outputs scanned with `0` leaked canary secrets.
- **Phase 4 / 5 / 6 Readiness Contracts Verified:**
  - Phase 4 CRS inputs ready: `ITDepartmentClassifier.predict_proba_dict()`, `SphericalKMeansClusterer.score_vector()` (with uniform `1/3` novelty fallback), `NoveltyGate.is_novel()`, diagnostic-preserving masked text.
  - Phase 5 Spike & Drift inputs ready: composite `(sender_hash, content_sha256, time_bucket)` UTC buckets, `clusters` 1536-byte BLOBs, `member_count`, and `train_prior`.
  - Phase 6 Governance inputs ready: `model_versions` column mapping from E2 + E5 JSONs, append-only `audit_logs` triggers, `stage_single_email` & `ingest_batch_file`.

---

## 4. Human / Real-Data Action Items Remaining Before Phase 4 Thesis Numbers

1. Download and inspect raw public corpora (`Tobi-Bueck/customer-support-tickets`, Kaggle IT Support, Enron, SpamAssassin) into `data/raw/` using `python scripts/inspect_raw_datasets.py`, and document exact SHA-256 checksums and provenance rows in [PROVENANCE.md](file:///e:/complaint%20pluse/docs/PROVENANCE.md).
2. Curate the full canonical datasets (`2,000` core incl. `>= 100` `NON_IT` hard negatives & `300` controlled synthetic, `500` skewed, `200` PII) and validate with `python scripts/validate_curated_data.py`.
3. Run deduplication (`python scripts/deduplicate_corpus.py`), export blind dual-annotation CSVs (`python scripts/export_dual_annotation.py`), have the second human annotator label `pilot_50.csv`, `blind_400_dept.csv`, and `blind_80_priority.csv`, and verify Cohen's Kappa (`>= 0.80` Dept, `>= 0.70` Priority) via `python scripts/compute_kappa.py`.
4. Generate sealed splits (`python scripts/prepare_splits.py`) and pass the 6-check firewall (`python scripts/check_leakage.py`).
5. Execute real validation benchmarks (`exp_e1_gatekeeper_pii.py --split val`, `exp_e2_calibration.py --split val`, `exp_e5_clustering_novelty.py --split val`) to produce final thesis tables, figures, and locked `K*`/`tau_nov` before Phase 4 CRS implementation.
