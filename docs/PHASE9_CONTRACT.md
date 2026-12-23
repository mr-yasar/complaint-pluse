# Phase 9 Scientific Evaluation & Seal Contract (`docs/PHASE9_CONTRACT.md`)

## Scope Breakdown
- **Step 9.1 (ACTIVE):** One-Shot Sealed Locked-Test Evaluation across `data/locked_test/pii_final_100.csv` (100 rows), `data/locked_test/test_balanced.csv` (300 rows), and `data/locked_test/test_skewed.csv` (500 rows) using the completely frozen `ComplaintPulseEngine` (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`).
- **Step 9.2 (COMPLETE):** Formal Psychometrics & Inter-Annotator Agreement Engine (`experiments/exp_e9_step92_dual_annotation_kappa.py`), zero-fabrication mode enforcement, blind Annotator-B template & `--validate-annotator-b` CLI, upgraded `docs/annotation_guidelines.md`, 4-panel 300-DPI figure, LaTeX IAA table, and unified Phase 9 Master Lock (`results/tables/e9_phase9_master_lock.json`).

## One-Shot Sealed Evaluation Covenant (Zero Tuning Freeze)
1. **Strict Zero-Tuning Rule:** No hyperparameter, threshold, weight, rule, SOP document, model artifact (`results/models/`), or production code (`core/`, `api/`, `frontend/`, `schema.sql`) may be modified before, during, or after inspecting locked-test outputs.
2. **Cryptographic Pre/Post Verification:** Every SHA-256 hash inside `data/locked_test/MANIFEST.sha256` (read-only `0o444`) and all `11/11` frozen artifacts in `results/models/PHASE1_TO_5_ARTIFACT_MANIFEST.json` are verified identically BEFORE and AFTER evaluation and recorded inside `results/tables/e9_locked_test_final_report.json`.
3. **Honest Reporting (Zero Cherry-Picking):** All observed metrics—including generalization deltas versus validation splits, calibration gaps, and failure buckets—are reported verbatim from the single sealed run.
4. **Zero Raw PII Hygiene:** No raw email, phone, password, token, IP, employee ID, or raw locked-test subject/body string may appear in stdout, logs, JSON reports, CSV tables, `.tex` exports, markdown summaries, or PNG figures. Error taxonomy uses `row_sha256_10` prefixes and aggregate diagnostic metadata only.

## Statistical Methodology
- **Bootstrap Confidence Intervals:** `2,000`-resample Stratified Bootstrap (fixed seed `42`) computing percentile 95% CIs (`[2.5, 97.5]`) across PII Entity metrics, Gatekeeper, 3-Way CRS Ablation, and Priority tiers.
- **Paired Hypothesis Testing:** Exact two-sided McNemar's test (`mcnemar_exact_test`) with continuity-corrected $\chi^2$, odds ratio, Cohen's $g$, and step-down **Holm-Bonferroni** family-wise adjustment (`p_holm`) across all ablation contrasts (`Full CRS vs Classifier-Only`, `Full CRS vs Cluster-Only` on Balanced & Skewed).
- **Paired Delta-Metric Intervals:** `2,000`-resample paired bootstrap on identical indices for $\Delta$ Macro-F1, $\Delta$ Accuracy, and Priority Asymmetric SLA Cost Reduction (%).
- **Calibration & Selective Abstention:** 10-bin Expected Calibration Error (`ECE`), Multi-Class Brier Score, Routing Status breakdown (`AUTO_ROUTED`, `HUMAN_REVIEW`, `EMERGING_CANDIDATE`), Risk-Coverage curve, and `AURC` vs Random-Abstention baseline.
- **Runtime & Determinism Proof:** Offline CPU `p50`/`p95`/`p99` ms latency plus a 25-row bit-determinism replay verifying identical predictions and `prediction_sha256`.

## Required Step 9.1 Outputs
- `results/tables/e9_locked_test_final_report.json`
- `results/tables/e9_locked_test_summary.md`
- `results/tables/e9_val_vs_locked_test_comparison.csv`
- `results/tables/e9_error_taxonomy_masked.csv`
- `results/tables/e9_thesis_chapter4_tables.tex`
- `results/figures/e9_locked_test_confusion_and_ablation.png` (`300 DPI`, `>= 1800 px`)
- `results/figures/e9_val_vs_locked_test_generalization.png` (`300 DPI`, `>= 1800 px`)
- `results/figures/e9_locked_test_calibration_and_risk_coverage.png` (`300 DPI`, `>= 1800 px`)
- `tests/test_phase9_locked_eval_integrity.py` (`26` non-mocked integrity tests)

## Step 9.2 Psychometrics, IAA Definitions & Zero-Fabrication Covenant
1. **Zero-Fabrication Rule:** NEVER synthesize, simulate, or fabricate a fake human Annotator B.
   - When both human annotators have `>= 50` overlapping non-null rows: `mode = "HUMAN_DUAL_ANNOTATION_COMPLETE"`.
   - When human Annotator B is not yet populated on disk: `mode = "PENDING_HUMAN_ANNOTATOR_B_WITH_MODEL_REFERENCE"` (`human_annotator_b_populated = False`), reporting strictly labeled **`MODEL_VS_PRIMARY_ANNOTATOR_AGREEMENT`** (frozen `ComplaintPulseEngine` vs primary ground-truth labels on the exact dual-annotation slice) alongside the ready-to-fill blind PII-masked template (`data/processed/dual_annotation/annotator_b_blind_template.csv`).
2. **Implemented Psychometric Estimators:**
   - **Cohen's $\kappa$** (`weights=None` nominal; `linear`; `quadratic` QWK for ordinal `P1–P4`) and **`PABAK = 2 * P_o - 1`**.
   - **Per-Class One-vs-Rest Cohen's $\kappa$** across `IT`/`NON_IT`, `IT_ACCESS`/`NETWORK`/`APPLICATION`, and `P1`–`P4`.
   - **Gwet's AC1 (nominal) & AC2 (quadratic ordinal)** for prevalence-paradox resistance.
   - **Krippendorff's Alpha** (`nominal` and `ordinal` levels).
   - **Bowker's Test of Symmetry** ($\chi^2$, df, $p$-value) for systematic directional bias detection.
   - **2,000-Resample Paired Bootstrap 95% CIs** (`seed=42`, guaranteed `low <= point <= high`) + Donner-Eliasziw sample-size precision adequacy note (`n_samples`, `ci95_half_width`).
3. **Phase 9 Master Lock (`results/tables/e9_phase9_master_lock.json`):** Aggregates Step 9.1 (`e9_locked_test_final_report.json`), Step 9.2 (`e9_step92_iaa_report.json`), `11/11` frozen model artifact SHA-256 hashes, `3/3` locked-test `0o444` SHA-256 hashes, and `check_leakage` (`6/6 PASS`) into `phase9_all_gates_passed: true`.
