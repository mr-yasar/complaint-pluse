# Complaint Pulse — Phase 3 Architectural Contract & Cross-Phase Wiring Blueprint

This contract is the authoritative single source of truth linking **Phases 1–2 (Schema, Guards, Cleaner, PII Masker, CPU Embedder)** $\leftrightarrow$ **Phase 3 (Calibration, 3-Dept IT Classifier, Spherical K-Means++ Clustering, Novelty Gate)** $\leftrightarrow$ **Phases 4–6 (CRS Routing, Rolling Z-Score Spikes, Drift, SOP Retrieval & Flask UI)**. Every Step (3.2–3.8) must implement and preserve these exact contracts.

---

## Section 1 — Locked Upstream Imports (Reuse Verbatim; Zero Duplication)

| Module | Reused Symbols & Invariants |
| :--- | :--- |
| `config/settings.py` | `IT_DEPARTMENTS = ("IT_ACCESS", "NETWORK", "APPLICATION")`, `ALL_CLASSES`, `NOVELTY_TAGS`, `SPLITS_DIR`, `LOCKED_TEST_DIR`, `PROCESSED_DIR`, `RESULTS_TABLES_DIR`, `RESULTS_FIGURES_DIR`, `DB_PATH` |
| `core/seeds.py` | `SEEDS = (42, 101, 202, 303, 404)`, `DEFAULT_SEED = 42`, `set_global_seed()` |
| `core/guards.py` | `safe_read_csv()`, `assert_read_allowed()`, `is_under_locked_test()` (ALL CSV reads guarded; `allow_locked_test=True` strictly gated) |
| `core/cleaner.py` | `clean_subject_and_body()` |
| `core/pii_masker.py` | `mask_email()` |
| `core/embedder.py` | `MiniLMEmbedder`, `format_email_for_embedding()`, `validate_unit_embeddings()`, `serialize_vector_blob()`, `deserialize_vector_blob()`, `EMBEDDING_MODEL_NAME`, `EMBEDDING_DIM = 384`, `VECTOR_BLOB_BYTES = 1536` |
| `core/db.py` | `get_connection()`, `db_session()`, `init_database()` |

---

## Section 2 — Canonical Class Index & Preprocessing Invariant

- **Fixed 3-department index order EVERYWHERE in Phases 3–6**:
  - `0 -> "IT_ACCESS"`
  - `1 -> "NETWORK"`
  - `2 -> "APPLICATION"`
- **Canonical Preprocessing Pipeline**: Every email text entering Phase 3 MUST pass through the exact Phase 2 canonical pipeline BEFORE embedding:
  `clean_subject_and_body(subject, body) -> mask_email(clean_subj, clean_body) -> format_email_for_embedding(masked_subj, masked_body)`
- **Embedding Cache Tag Convention**: Cache tags MUST embed the preprocessing tag `v1_masked` (e.g., `e2_v1_masked_it_train`, `e2_v1_masked_it_val`) so unmasked/raw vectors can never collide with masked production vectors.
- **Strict Data Partition Guards**:
  - **ZERO** `NON_IT` rows may enter 3-department classifier training, calibration evaluation, or K-Means++ fitting.
  - **ZERO** `VAL_UNSEEN` or `TEST_UNSEEN` rows may exist inside `train.csv` (hard-assert before fitting!).

---

## Section 3 — Exact Module Interfaces & Database Mappings (Steps 3.2–3.7)

### 1. `core/calibration.py`
- **Constants**: `CLASS_NAMES = ("IT_ACCESS", "NETWORK", "APPLICATION")`, `CLASS_TO_IDX = {"IT_ACCESS": 0, "NETWORK": 1, "APPLICATION": 2}`.
- **Dataclasses**: `CalibrationBin` (frozen), `CalibrationSummary` (frozen).
- **Functions**:
  - `encode_it_labels(...)`
  - `validate_proba_matrix(...)`
  - `compute_multiclass_brier(...)`
  - `compute_multiclass_log_loss(...)`
  - `compute_top1_ece(n_bins=10, ...)`
  - `compute_confusion_matrix_df(...)`
  - `evaluate_calibration_suite(...)`
  - `plot_reliability_diagram(...)` — headless `matplotlib.use("Agg")`, 300 DPI, Okabe-Ito colorblind-safe palette.

### 2. `core/classifier.py`
- **Exactly 3 supported `model_type` values**:
  - `"l2_lr"` $\rightarrow$ DB mapping: `classifier_type="L2_LR"`, `calibrator_type="NONE_NATIVE_LOGISTIC"`, `is_production_eligible=True`.
  - `"linear_svm_uncal"` $\rightarrow$ DB mapping: `classifier_type="LINEAR_SVM"`, `calibrator_type="UNCALIBRATED_SOFTMAX_BASELINE"`, `is_production_eligible=False` *(reference baseline ONLY — NEVER deployable)*.
  - `"linear_svm_platt"` $\rightarrow$ DB mapping: `classifier_type="LINEAR_SVM"`, `calibrator_type="PLATT_SIGMOID_CV5"`, `is_production_eligible=True`.
- **Exact Phase 4 `P(d)` interface**: `predict_proba_dict(vec) -> dict[str, float]` returning native Python `float`s for `{"IT_ACCESS", "NETWORK", "APPLICATION"}` summing to `1.0` within `1e-6`.
- **Artifact serialization**: Lightweight `.joblib` (`< 200 KB`), zero PyTorch weights pickled, schema version `"it_classifier_v1"`.

### 3. `experiments/exp_e2_calibration.py`
- Evaluates all 3 `model_type` variants across all 5 `SEEDS` on cached Train/Val IT-only masked embeddings.
- Explicitly tracks both `all_it` and `known_it_only` evaluation slices (when `VAL_UNSEEN` rows exist in `val.csv`) so unseen novelty items never silently distort calibration analysis.
- Outputs 7 thesis-ready artifacts:
  1. Per-seed CSV
  2. Summary CSV
  3. Per-bin ECE table CSV
  4. 3x3 winner confusion matrix CSV
  5. Winner metadata JSON (including `model_versions` DB field mapping & 5-seed paired comparison)
  6. Thesis Markdown summary
  7. 300-DPI Reliability Diagram PNG

### 4. `core/clustering.py` *(Step 3.5 — DO NOT CODE YET)*
- Pure spherical-equivalent `KMeans(init="k-means++", n_init=20)` ONLY (NO DBSCAN).
- Unit centroid renormalization, K-sweep `[6, 9, 12, 15, 18, 21, 24]` $\times$ 5 seeds, `min_cluster_size >= 15`, Laplace semantic prior $S(d) = (N_{c^*, d} + 1) / (N_{c^*} + 3)$, uniform `1/3` fallback when $m(x) < \tau_{\text{nov}}$, and SQLite `clusters` 1536-byte `centroid_blob` persistence.

### 5. `core/novelty.py` *(Step 3.6 — DO NOT CODE YET)*
- $m(x) = \max_c \cos(e(x), \mu_c)$, `tune_tau_nov` over `[0.20, 0.85]` step `0.01` maximizing Novelty F1 subject to `FNR <= 0.10` on `KNOWN` Val IT emails (fallback: 5th percentile), hard-assert disjoint `VAL_UNSEEN` vs. `TEST_UNSEEN` `sub_issue_id`.

### 6. `experiments/exp_e5_clustering_novelty.py` *(Step 3.7 — DO NOT CODE YET)*
- Runs K-sweep + $K^*$ fit + $\tau_{\text{nov}}$ tuning + 300-DPI stability/elbow & novelty histogram PNGs.

---

## Section 4 — Downstream Phase 4–6 Wiring Guarantees

- **Phase 4 (`CRS(d) = alpha*P(d) + beta*S(d) + gamma*R(d)`)**: Consumes `P(d)` from `ITDepartmentClassifier.predict_proba_dict()`, `S(d)` and `m(x)` from `SphericalKMeansClusterer.score_vector()`, and `is_novel` from `NoveltyGate.is_novel()`.
- **Phase 5 (Spikes & Cluster PSI Drift)**: Consumes `clusters` SQLite rows + `centroid_blob` + `member_count`.
- **Phase 6 (Flask UI & Governance)**: Populates `model_versions` directly from `e2_winner_metadata` + `e5_metadata` (`classifier_type`, `calibrator_type`, `clustering_k`, `tau_novelty`, `val_macro_f1`, `val_ece`).

---

## Section 5 — Permanently Banned Items & Phase 3 Firewalls

- **ZERO** imports or references to `DBSCAN`, `HDBSCAN`, `OPTICS`, `IsotonicRegression` (use Platt `'sigmoid'` ONLY), `MMD`, LLMs, `LexRank`, `SetFit`, `bge-small`, `e5-small`, `FastAPI`, `React`, `Supabase`, or `config/rules_v1.json`.
- **ZERO** Phase 4+ code: no routing, no rules, no Risk-Coverage/AURC, no priority scoring, no spike alerts, no SOP drafting, no drift snapshots, and no Flask UI routes.

---

## Section 6 — Reproducibility, Plotting & Acceptance Invariants

- **5-Seed Determinism**: Every Phase 3 experiment and training step must accept/iterate `SEEDS = (42, 101, 202, 303, 404)` via `core.seeds.set_global_seed()` and produce deterministic CSV/JSON outputs.
- **Headless Plotting**: All Phase 3 figures must use `matplotlib.use("Agg")`, 300 DPI PNG output, and colorblind-safe Okabe-Ito palettes (`results/figures/`).
- **Zero Locked-Test Leakage**: No Phase 3 script may read `data/locked_test/` unless `--allow-locked-test` is explicitly passed through `core.guards.safe_read_csv()`.
- **Artifact Budget**: Saved `.joblib` models in Phase 3 must stay `< 200 KB` (never pickle PyTorch or `SentenceTransformer` weights).

