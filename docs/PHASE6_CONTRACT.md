# Phase 6 Contract — Production Hardening & Closed-Loop MLOps Governance

## Status & Scope
- **Phase 6, Step 6.1 (Active):** Gatekeeper 5-Way Regularization & Stacking Tournament, Asymmetric Operational Cost & OOB Optimism Audit, Unicode-Safe ReDoS-Proof PII Hardening, Downstream Phase 2→5 Ripple Check, and Atomic Backup/Rollback Promotion.
- **Phase 6, Step 6.2 (Preview Only — Do NOT implement in Step 6.1):** Closed-loop shadow-eval retrainer (`core/retrainer.py`), SQLite `.backup()` snapshotting, versioned model registry, and 1-click atomic rollback (`core/model_registry.py`).
- **Locked Test Firewall:** `data/locked_test/` (`MANIFEST.sha256`, `test_balanced.csv`, `test_skewed.csv`, `pii_final_100.csv`) stays strictly `0o444` untouched. Zero tuning, retuning, or promotion is ever permitted on `--split test`.
- **Offline CPU Constraint:** Strictly offline CPU runtime (`all-MiniLM-L6-v2` only; zero LLMs, zero external APIs, zero GPU dependencies, zero new pip packages).

---

## Step 6.1 Mathematical & Security Contracts

### 1. Gatekeeper 5-Way Tournament (`core/gatekeeper.py`)
Backends supported (100% backward compatible):
- `"tfidf"` (legacy/regularized L2 LogisticRegression on n-gram TF-IDF)
- `"minilm"` (L2 LogisticRegression on L2-normalized 384-D `all-MiniLM-L6-v2` embeddings)
- `"hybrid_ensemble"` (calibrated convex blend: `p_hyb = w_tfidf * p_tfidf + (1.0 - w_tfidf) * p_minilm`, tuned on 5-fold OOF train predictions)
- `"stacked_hybrid"` (leak-free nested 5-fold OOF logit-stacking meta-learner)

**Stacked Meta-Feature Vector** (computed strictly from out-of-fold base probabilities inside `train`):
```text
z = [
    logit(clip(p_tfidf,  1e-4, 1 - 1e-4)),
    logit(clip(p_minilm, 1e-4, 1 - 1e-4)),
    abs(p_tfidf - p_minilm),
    log1p(word_count),
]
```
Standardized via `StandardScaler` (fitted on OOF `z`) and classified by strongly L2-regularized `LogisticRegression(C=meta_c, max_iter=1000, random_state=seed)`.

**Regularized CV Hyperparameter Selection Objective (strictly on `train`, zero `val` peeking):**
```text
selection_score = oof_pr_auc + 0.35 * oof_macro_f1 - 0.25 * max(0.0, train_f1 - oof_macro_f1)
```
TF-IDF vectorizers MUST be fitted strictly inside every CV fold.

### 2. Asymmetric Gatekeeper Operational Cost (`GK-EOC@1000`)
- `c_fn_it = 10.0` (dropped genuine IT ticket)
- `c_fp_hard_neg = 3.0` (IT-adjacent non-IT hard negative routed into IT queue)
- `c_fp_easy_non_it = 1.0` (easy non-IT noise routed into IT queue)
- `c_correct = 0.0`

`gk_eoc_per_1000 = 1000.0 * mean(per_email_cost)`.

### 3. Threshold Calibration & 200-Resample OOB Optimism Audit
Sweep `tau` in `[0.10, 0.90]` (step `0.01`):
- **Primary Tier (FPR-constrained):** `hard_neg_fpr <= 0.10` AND `overall_fpr <= 0.20`, optimizing `(-round(gk_eoc_per_1000, 6), round(it_recall, 6), round(macro_f1, 6), -round(hard_neg_fpr, 6), -abs(tau - 0.50))`.
- **Fallback Tier:** minimize `gk_eoc_per_1000` if no threshold satisfies both caps.
- **200-Resample Stratified OOB Audit:** retune `tau` on each in-bag stratified resample, score out-of-bag rows, and report `tau_ci_95`, `in_bag_eoc`, `oob_eoc`, `eoc_optimism_gap`, `in_bag_f1`, `oob_f1`, `f1_optimism_gap`.

### 4. Multi-Criteria Non-Regression Promotion Gate & Atomic Rollback
A winning CV candidate replaces `results/models/e1_gatekeeper.joblib` ONLY if ALL hold:
1. `train_val_gap < legacy_train_val_gap - 0.02`
2. `val_pr_auc >= legacy_val_pr_auc - 0.005`
3. `hard_neg_fpr <= 0.10` AND `overall_fpr <= 0.20`
4. `gk_eoc_per_1000 <= legacy_gk_eoc_per_1000 + 25.0`
5. `artifact_size_bytes < 200 * 1024`
6. `label_shuffle_collapsed == True` (Val Macro-F1 `< 0.55` under shuffled train labels, `seed=999`)

Before replacement:
- Atomically copy legacy artifact to `results/models/backups/e1_gatekeeper_pre_e7_<sha8>.joblib` and verify SHA-256.
- Atomically promote (`tmp -> os.replace`) and verify bit-identical reload.
- Execute non-destructive rollback dry-run in temp directory verifying exact restoration of legacy probabilities.
- Record complete lineage in `results/models/PHASE6_HARDENING_MANIFEST.json`.

### 5. Unicode-Safe, ReDoS-Proof PII Hardening (`core/pii_masker.py`)
- **Unicode Anti-Evasion Pre-Pass:** strip `\u200b`, `\u200c`, `\u200d`, `\ufeff`, `\u2060` and normalize full-width ASCII punctuation (`＠`, `．`, `：`, `－`, `＋`, `（`, `）`, `［`, `］`, `＝`, `＞`) before regex passes.
- **Surgical Patterns:** obfuscated emails (`[at]`/`(at)`/`{at}`/`[dot]`/`(dot)`/`{dot}`), spaced prefix tokens (`AUTH_TOKEN`), `passphrase`/arrow-separated secrets (`PASSWORD`), space-separated staff/badge/employee IDs (`EMP_ID`), and 4-3-4 spaced phone numbers (`PHONE`).
- **ReDoS Bound:** strictly linear `O(N)` bounded quantifiers, zero nested quantifiers; every 20 KB pathological payload MUST finish in `< 10 ms`.
- **Diagnostic Zero-FP Fortress:** `0/25` false positives across standard IT version/error/ticket/date/port/filename tokens.
- **Targets on `data/pii_eval/pii_dev_100.csv`:** Span Recall `>= 0.96` (hard minimum `>= 0.95`) and Span Precision `>= 0.985`.

---

## Step 6.2 Preview Contract (Future Step — Do Not Implement in Step 6.1)
- `core/retrainer.py`: consumes human-verified `feedback_queue` rows, enforces minimum sample gate, runs shadow evaluation against the active model version, and persists candidate artifacts under `results/models/candidates/`.
- `core/model_registry.py`: atomic SQLite `.backup()` snapshotting, single-active-row `model_versions` enforcement, SHA-256 manifest tracking, and 1-click rollback restoring both DB state and model artifact symlink/file atomically.

---

## Step 6.3 Contract — Unified Pre-Warmed Production Runtime Engine (`core/pipeline_engine.py`)
- **Single-Pass Vector Reuse:** Every IT email is sanitized, cleaned, PII-masked, embedded ONCE on CPU with `all-MiniLM-L6-v2` (384-D L2-normalized `float32`), and that single vector is reused across Gatekeeper (when supported), Department Classifier, Spherical K-Means++ Clusterer, Novelty Gate, Composite Router, Semantic Priority Scorer, and Hybrid SOP Drafter.
- **Airplane-Mode Offline Lock:** Enforces `HF_HUB_OFFLINE="1"` and `TRANSFORMERS_OFFLINE="1"`, loads local cache files only, verifies SHA-256 manifest checksums, and validates cross-artifact contracts (feature dim `384`, `Clusterer.n_clusters == DriftBaseline.n_clusters`, canonical `IT_DEPARTMENTS` parity, `>= 1` active SOP per IT dept, strict `p1_min > p2_min > p3_min >= 0`).
- **Hostile Payload Armor (`sanitize_raw_email_payload`):** Handles `None`/`NaN`/non-string/bytes, strips NUL & C0/C1 control chars, invalid UTF-16 surrogates, Unicode BiDi Trojan-Source overrides (`\u202a-\u202e`, `\u2066-\u2069`, `\u200e`, `\u200f`), giant inline base64 blobs (`>= 256` chars), HTML/XML tag-flood bombs (linear `O(N)`), and whitespace floods; truncates safely on UTF-8 codepoint boundaries; stores only SHA-256 `sender_hash`.
- **Thread-Safe Bounded LRU Cache + Single-Flight Coalescing (`EmbeddingLRUCache`):** Guarded by `threading.RLock`, keys strictly SHA-256 of masked text (zero raw PII), immutable read-only `float32` vectors, and `threading.Event`-based in-flight coalescing so concurrent cache-miss bursts compute MiniLM exactly ONCE with exception-safe wakeup (zero deadlocks).
- **Bounded Concurrency & Graceful Degradation:** `threading.BoundedSemaphore(max_concurrent_embed_calls)` prevents CPU oversubscription; optional stage circuit breaker preserves routed tickets (`degraded=True`) on Priority/SOP faults with safe `P3` / `ABSTAIN_NO_ACTIVE_SOP` fallbacks.
- **Atomic Hot-Reload & Telemetry:** Off-lock bundle load + contract validation + smoke check before atomic reference swap (`reload_artifacts`, `reload_from_registry`); bounded rolling `deque` emits JSON-safe `/health` and `/metrics` snapshots (`p50`/`p95`/`p99` latencies, stage breakdowns, filter/novelty/P1/degraded rates).
- **Memory & Figure Budgets:** Steady-state `tracemalloc` delta `< 15 MB` over 150 repeated tickets; headless `Agg` 300-DPI benchmark chart width `>= 1500 px`, `len(plt.get_fignums()) == 0`.

---

## Step 6.4 Preview Contract (Future Step — Do Not Implement in Step 6.3)
- `core/db_ops.py`: SQLite WAL concurrency tuning, busy timeouts, composite query indexes for officer queues/spikes/drift, transactional retry helpers, and PII-scrubbed DB observability diagnostics.
