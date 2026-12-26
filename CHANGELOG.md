# Changelog

All notable changes to **Complaint Pulse** (*An NLP-Based Framework for Semantic Clustering and Composite Routing*) are documented in this file following the [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) format.

## [2.0.0] - 2026-12-23

Dual-engine `v2.0.0` Grand Release adding the **v2.1 Deep NLP, Active Semantic Clustering, Ordinal Priority & 3-Stage Hybrid SOP-RAG** stack (`core/v2/` + `api/v2_adapter.py` + `--engine v1|v2` launcher & UI) alongside the 100% frozen `v1.0.0` baseline (`11/11` artifacts untouched).

### Added

- **Isolated `core/v2/` Deep NLP & Hybrid RAG Engine (Steps 11.1 & 11.1b):**
  - **Unicode & Structural Preprocessor (`core/v2/preprocess.py`):** Linear-time NFKC/invisible-char armor, multi-line corporate footer stripping, ITIL impact/urgency/security axes, linguistic signals, and structured diagnostic slot extraction.
  - **4-View Manifold Gatekeeper & 3-Way Selective Gating (`core/v2/gatekeeper.py`):** 10-cluster holdout OOF multi-k cosine kNN density + IT-vs-Non-IT sub-cluster prototype margin + MiniLM + Word/Char TF-IDF/SVD fusion with calibrated `[0.215, 0.790]` 3-way selective gating (`IT_CONFIDENT` / `GATE_HUMAN_REVIEW` / `NON_IT_CONFIDENT`).
  - **Active Semantic Clustering & Hybrid OOD CRS (`core/v2/cluster_router.py`):** `16` trimmed spherical sub-clusters (`IT_ACCESS: 4`, `NETWORK: 5`, `APPLICATION: 7`), `beta = 0.20` centroid density posteriors (`alpha = 0.60, beta = 0.20, gamma = 0.20`), and multi-signal zero-day OOD detection (`mahalanobis_dist + centroid_cos_gap + crs_entropy`).
  - **3-Head ITIL Ordinal Priority Engine (`core/v2/priority.py`):** Monotone PAV cumulative ordinal + multiclass + ridge blend with bounded ordered cutpoints and active non-negated hard security/outage floors.
  - **3-Stage Hybrid SOP-RAG & 30-SOP Knowledge Base (`core/v2/sop_rag.py`, `data/sops/nexora_sop_kb_v2.json`):** `30` versioned Nexora SOPs (`24` `ACTIVE`, `2` `EXPIRED`, `2` `DRAFT`, `2` `SUPERSEDED`; `10` per IT department) with DAG lifecycle filtering, grounded `[CIT: ...]` citation verification, and mandatory `officer_approved = 0` human lock.
  - **Frozen `v2.1` Artifact Manifest (`results/models/v2/V2_ARTIFACT_MANIFEST.json`):** `4/4` SHA-256-locked artifacts (`6.3267 MB` total).
- **Dual-Engine Full-Stack Integration (Step 11.2):**
  - Persistent `ticket_v2_intelligence` table (`core/db_ops.py`), `api/v2_adapter.py`, `--engine v1|v2` flag on `scripts/run_complaint_pulse.py`, live engine badge & v2 intelligence panel in `frontend/src/components/TicketDetailDrawer.tsx` (`frontend/dist/`: `76.02 KB` gz JS+CSS / `76.48 KB` total incl. HTML, `0` CDN URLs).
  - Head-to-head one-shot sealed locked-test benchmark (`experiments/exp_e11_step112_v2_vs_v1_locked_eval.py`), `4/4` Booktabs LaTeX table (`results/tables/e11_v2_vs_v1_locked_test_table.tex`), and `2` new 300-DPI figures (`e10_v2_vs_v1_val_upgrade.png` `4260 × 2820 px`, `e11_v2_vs_v1_locked_test_head_to_head.png` `4320 × 2880 px`).
  - `80` new Python tests (`50` in `tests/test_v2_nlp_and_sop_rag.py` + `30` in `tests/test_v2_fullstack_and_locked_eval.py`) and `6` new Vitest UI tests (`frontend/src/__tests__/v2Intelligence.test.tsx`).

### Changed

- Upgraded `scripts/verify_release_ready.py` to audit BOTH `v1.0.0` (`11/11`) AND `v2.1` (`4/4`) manifests, `31` high-res PNGs, `4/4` Booktabs LaTeX tables, dual-engine hardened smoke tests (`--engine v1` and `--engine v2`), `v2.0.0` cross-doc parity, and timestamp-invariant canonical `release_bundle_sha256` covering `v2` manifests & locked-test exports.
- Synced `README.md`, `docs/ARCHITECTURE_AND_SECURITY.md`, `docs/THESIS_CHAPTER4_FINAL_RESULTS.md` (`4.1–4.11`), `docs/VIVA_5MIN_DEMO_AND_QA.md` (`Q1–Q35`), and `docs/PHASE10_CONTRACT.md` to `v2.0.0`.

### Security

- Preserved all `4/4` Step 8.3 AppSec fixes (`C08-03`, `C11-02`, `C12-05`, `C10-08`), all Pass 2 audit-remediation controls, `0` raw PII leaks (`pii_final_100.csv`: `100.00%` Recall / `99.48%` Precision / `99.74%` F1 / `0` diag FPs), `0/450` illegal SOP leaks, `672/672` (`100.00%`) valid citations, `0` `auto_send` violations, and `0` AST anti-cheat violations.

### Verified Sealed Metrics (`v2.1` Head-to-Head vs `v1.0.0` & `B4_TFIDF_LinearSVC`)

- **Department Routing (`test_balanced.csv`, `n=225` IT, `42` zero-day unseen):** **`83.56%` Acc / `83.72%` Macro-F1 `[78.62, 88.44]`** (`+7.93 pp` vs `B4_TFIDF_LinearSVC` `75.79%`, **`p_holm = 0.0016`**; `+1.88 pp` vs `v1.0.0` `81.83%`, `p_holm = 0.5235`), `ECE = 0.0807`, `Brier = 0.2336`, `AUTO_ROUTED = 96.08%` @ `45.33%` cov, **`OOD AUROC = 0.8776`**, Gate-1 Unseen `90.48%` (`38/42`), **Total Unseen Catch `97.62%` (`41/42`)**.
- **Department Routing (`test_skewed.csv`, `n=225` IT, `100%` known):** **`90.22%` Acc / `89.68%` Macro-F1 `[85.20, 93.50]`**, `ECE = 0.0460`, `Brier = 0.1338`, `Log-Loss = 0.2528`, **`AUTO_ROUTED = 99.18%` @ `54.22%` cov**, `AURC = 0.0146`.
- **Gatekeeper (`v2.1`):** Binary `Macro-F1 = 86.25%` (`ECE = 0.0257`, `-86.0%` vs `v1.0.0`!) on Balanced and `86.00%` (`ECE = 0.0543`, `-65.3%` vs `v1.0.0`!) on Skewed; 3-way `[0.215, 0.790]` achieves **`100.00%` Total IT Catch** on both splits (`14.67%` / `13.09%` Auto-Pass FPR).
- **SOP-RAG (`450` IT rows):** **`0/450` illegal leaks**, **`672/672` (`100.00%`) valid `[CIT: ...]` citations**, **`0` `auto_send` violations**, **`1.0000` LexRank faithfulness**.
- **Runtime (20-row replay):** `p50 = 21.953 ms`, `p95 = 33.480 ms`, `bit_deterministic_match = true`, `replay_sha256 = 3b61c643ddf23ca9b1850561a2130b50849e3669677d0124dc5a02fcd5da3eca`.
- **Verification Gate:** **`977 / 977` automated tests PASS** (`935` Python `pytest` + `42` Frontend Vitest), **`14 / 14`** dual-engine release gates PASS, **`6 / 6`** anti-leakage checks PASS.

### Known Tradeoffs & Boundaries (`v2.1`)

- **Priority Calibration Tradeoff (Reported Honestly):** `v2.1` cuts critical under-triage (`11.11%` vs `13.89%` Bal; **`3.23%` vs `16.13%` Skw**, `5×` drop!) and lifts Within-1-Tier (`88.44%` / `84.44%`), while `v1.0.0` retains higher `P1` recall (`55.56%` vs `27.78%` Bal; `74.19%` vs `51.61%` Skw) and lower expected SLA cost (`1.6711` vs `1.7667` Bal; `1.7000` vs `1.8378` Skw; both 95% CIs straddle `0`). Keeping `--engine v1|v2` dual-engine lets operators choose explicitly.
- **Artifact Footprint:** `v2.1` adds `6.3267 MB` (`4` artifacts) alongside `v1.0.0`'s `0.3758 MB` (`11` artifacts).

---

## [1.0.0] - 2026-12-23

Final sealed offline, CPU-first `v1.0.0` release for **Nexora IT Solutions Pvt. Ltd.** spanning Phases 1–10 with zero external APIs, zero paid cloud dependencies, and full cryptographic reproducibility.

### Added

- **Data Foundation & Anti-Leakage Pipeline (Phase 1):**
  - 13-table SQLite WAL schema (`schema.sql`) with `PRAGMA foreign_keys = ON`, spike-safe composite dedup key `UNIQUE (sender_hash, content_sha256, time_bucket)`, and database-level append-only triggers on `audit_logs`.
  - Canonical validator (`core/data_validator.py`), two-pass exact + cosine near-duplicate removal (`core/dedup.py`), stratified `template_id` group splitter (`core/splitter.py`), blind dual-annotation exporter/scorer, and 6-check fail-closed anti-leakage auditor (`scripts/check_leakage.py`).
  - Sealed read-only `data/locked_test/` (`0o444` permissions + `MANIFEST.sha256`: `pii_final_100.csv`, `test_balanced.csv`, `test_skewed.csv`).
- **Coupled 5-Engine Offline CPU NLP Pipeline (Phases 2–5):**
  - **Engine 1 — Cleaner & Linear-Time PII Shield (`core/cleaner.py`, `core/pii_masker.py`):** HTML/reply-chain/signature stripping, BiDi/control-char neutralization, and redaction of `AUTH_TOKEN`, `PASSWORD`, `EMAIL`, `IP_ADDR`, `EMP_ID`, and `PHONE` while preserving diagnostic tokens (`ORA-*`, HTTP codes, version strings).
  - **Engine 2 — Offline Embeddings & Gatekeeper (`core/embedder.py`, `core/gatekeeper.py`):** Air-gapped `sentence-transformers/all-MiniLM-L6-v2` (`384`-d unit vectors, `HF_HUB_OFFLINE=1`) + regularized TF-IDF IT vs `NON_IT` Gatekeeper.
  - **Engine 3 — Semantic Clustering, Novelty & Composite Routing `CRS` (`core/classifier.py`, `core/clustering.py`, `core/novelty.py`, `core/rules.py`, `core/router.py`):** Platt-calibrated `LinearSVC`, spherical K-Means++ (`init="k-means++"`, `n_init=20`), masked-text deterministic rules, and 5-stage gating (`AUTO_ROUTED`, `HUMAN_REVIEW`, `EMERGING_CANDIDATE`).
  - **Engine 4 — Hybrid Priority & 3-Signal Spike Detector (`core/priority.py`, `core/spike_detector.py`):** Asymmetric SLA cost matrix with hard security/outage floors, maintenance-drill de-escalation, and distinct-sender causal rolling Z-score spike alerts.
  - **Engine 5 — Grounded SOP Drafter & Verbatim Summarizer (`core/sop_drafter.py`, `core/summarizer.py`):** Field-weighted BM25F + MiniLM RRF retrieval with DAG temporal governance, `SECURITY_HOLD_ESCALATION` acknowledgment, `officer_approved = 0` human-approval lock (outbound `SMTP`/`IMAP` permanently disabled), and centroid-personalized LexRank + submodular MMR extractive summarization.
- **Closed-Loop MLOps & Production Runtime (Phases 5–6):**
  - 7-signal drift governance (`core/drift_monitor.py`) with pure NumPy 5-scale RBF MK-MMD², C2ST, ICLR ATC, Page-Hinkley, officer override rate, and `TRANSIENT_OUTAGE_SKEW` disambiguation.
  - 4-layer anti-poisoning shadow-eval retrainer (`core/retrainer.py`), hash-chained bundle registry with WAL-safe hot `.backup()` and 1-click atomic rollback (`core/model_registry.py`).
  - Pre-warmed `ComplaintPulseEngine` (`core/pipeline_engine.py`) with bounded SHA-256 `EmbeddingLRUCache`, single-flight stampede coalescing, thread-local SQLite WAL reader/writer pool with keyset pagination and poison-pill DLQ (`core/db_ops.py`), and zero-PII rotating JSONL observability (`core/observability.py`).
- **Hardened FastAPI Backend & Offline React 18 SOC SPA (Phase 7):**
  - 4-role department-isolated RBAC (`IT_ACCESS`, `NETWORK`, `APPLICATION`, `TRIAGE_ADMIN`), PBKDF2-HMAC-SHA256 (`200k` iters), strict HS256 JWT with SQLite JTI revocation, brute-force lockout (`423`), RFC `Idempotency-Key`, `If-Match: draft_etag` optimistic concurrency (`409`), `AdmissionController` load shedding (`503`), and single-origin path-traversal/symlink-proof SPA serving.
  - Zero-CDN React 18 + TypeScript + Tailwind SOC SPA (`frontend/dist`, `74.42 KB` gzipped: `69.85 KB` JS + `4.57 KB` CSS) with in-memory auth only, client-side PII/XSS/CRLF/BiDi pre-flight linter, diff preview, and 1-click outage replay studio.
  - Pre-flight verified launcher (`scripts/run_complaint_pulse.py`) supporting `--check-only`, `--smoke-test`, and `--hardened`.
- **SRE Load, Chaos, Races & Adversarial Fuzzing Suite (Phase 8):**
  - 3-phase 50-VU live-TCP load & 500-email 10-wave soak (`16/16` SLOs, Peak `36.33 req/s`, heap slope `+0.1234 MB/100`, WAL `4120.03 KB → 4.05 KB`).
  - 8-scenario chaos fault-injection matrix (`8/8 PASS`, `50-VU` VPN stampede → `1` encode / `49` avoided / `1` DB row) + `3 × 10-way` `asyncio.Barrier` atomic races (`3/3 PASS`: `{200: 1, 409: 9}`, `{200: 10}`, `{200: 6, 409: 4}`).
  - 120-payload 12-class live-TCP adversarial API fuzzer (`120/120 PASS`, `0` HTTP 5xx, `0` tracebacks, `0` raw PII, `322/322` active-attack collateral OK at `p95 = 79.047 ms`, corpus SHA-256 `9db3996bfdebfe8166829b565da936a3860cd00694373db2969128e1fb94bda2`).
- **One-Shot Sealed Evaluation, Psychometrics & External Baselines (Phase 9):**
  - Zero-tuning read-only locked-test evaluation (`experiments/exp_e9_step91_locked_test_eval.py`) with 2,000-resample Bootstrap 95% CIs, Holm-Bonferroni exact McNemar tests, bit-determinism proof (`bit_deterministic_match: true`), and zero-PII error taxonomy.
  - Zero-fabrication IAA psychometrics engine (`experiments/exp_e9_step92_dual_annotation_kappa.py`) with honest `PENDING_HUMAN_ANNOTATOR_B_WITH_MODEL_REFERENCE` status, blind PII-masked template, and validator CLI.
  - External NLP baselines (`B1_Rule_Only`, `B2_TFIDF_ComplementNB`, `B3_TFIDF_LogReg`, `B4_TFIDF_LinearSVC`), 4-axis slice robustness audit, and analytical 100k/mo TCO comparison (`experiments/exp_e9_step93_baselines_and_slices.py`).
  - 3 Booktabs LaTeX Chapter 4 exports (`results/tables/e9_thesis_chapter4_tables.tex`, `results/tables/e9_step92_iaa_table.tex`, `results/tables/e9_step93_baselines_table.tex`) and 29 verified 300-DPI PNG figures (`results/figures/*.png`, all `width >= 2078 px`).
- **Release Docs, Thesis Synthesis, Viva Kit & 14-Gate Release Auditor (Phase 10):**
  - Portfolio & reproducibility `README.md`, threat-modeled `docs/ARCHITECTURE_AND_SECURITY.md`, 10-section IEEE-style `docs/THESIS_CHAPTER4_FINAL_RESULTS.md`, and examiner-proof `docs/VIVA_5MIN_DEMO_AND_QA.md` (`30` hard Q&A, `0:00–5:00` demo script, `10-Slide` PPT blueprint, verified code-jump map).
  - Fail-closed 14-gate offline release auditor (`scripts/verify_release_ready.py`) emitting `results/tables/phase10_release_manifest.json` (with timestamp-invariant `release_bundle_sha256`) and `results/tables/phase10_release_summary.md`, plus 28 release-readiness/tamper tests (`tests/test_phase10_release_readiness.py`) and 16 Pass 2 audit-remediation regression tests (`tests/test_phase10_audit_pass2_fixes.py`).

### Security

Patched 4 genuine AppSec bugs uncovered by the Step 8.3 120-payload live-TCP adversarial fuzzer:

- **`C08-03` — 128-bit Integer `OverflowError` (`500 → 404/400`):** Added explicit 64-bit signed integer bounds guard in `api/app.py` (`404`) and global `OverflowError` handler in `api/middleware.py` (`400`).
- **`C11-02` — `SECURITY_HOLD_ESCALATION` Coercion Bypass (`200 → 422`):** Enforced Pydantic v2 `StrictBool` on `acknowledge_security_hold` and `confirm_rollback` in `api/schemas.py`, blocking truthy string coercion such as `"yes"`.
- **`C12-05` — Duplicate `Authorization` Header Smuggling (`200 → 400`):** Rejected HTTP requests carrying more than one `Authorization` header with `400 DUPLICATE_AUTH_HEADER` in `api/middleware.py`.
- **`C10-08` — Unknown-Username Email Audit Leak (`1 → 0` disk canary hits):** Hashed unrecognized login actors as `unknown:<sha256[:10]>` inside `security_audit_logs.officer_id` in `api/app.py`.

Pass 2 Adversarial Pre-Release Audit Remediation (`5/5 P1`, `10/10 P2`, `3/3` safe API `P3` closed):

- Stripped plaintext dev officer presets from production SPA builds (`import.meta.env.DEV` gate in `frontend/src/components/LoginScreen.tsx`) and removed `'unsafe-inline'` from `script-src` in `frontend/index.html`.
- Hardened `--hardened` startup (`api/state.py`, `api/config.py`) to fail closed when any `CP_*_PASSWORD` env var is missing, `< 12` chars, or matches a local dev default password.
- Offloaded synchronous 200k-iter PBKDF2 login verification, drift/retrain, rollback, and batch post-lookup work off the asyncio event loop via `asyncio.to_thread()` (`api/app.py`, `api/routers/governance.py`).
- Enforced fail-closed `confirm_rollback: StrictBool = False`, uniform `StrictBool` across remaining request flags, atomic `BEGIN IMMEDIATE` `Idempotency-Key` reservation/conflict protection, exact per-item `(email_id, deduplicated)` batch returns, `COALESCE(final_dept, predicted_dept)` + dept-scoped spikes in `queue_summary`, CORS `If-Match`, fail-closed unmapped-cluster handling (`"UNMAPPED"`), basename-only `db_backup_filename`, `idx_spike_alerts_cluster_status` index, bounded TTL eviction in `LoginAttemptTracker`/`SlidingWindowRateLimiter`, and exact pinned `requirements-lock.txt`.
- Upgraded `scripts/verify_release_ready.py` with `os.listdir()` exact case-sensitive Gate 6 checking, cross-doc test-count sync enforcement in Gate 7, and baked-password scanning across `frontend/dist/` in Gate 10.

### Verified Sealed Metrics (`v1.0.0`)

- **PII Privacy Shield (`pii_final_100.csv`):** **`100.00%` Recall** · **`99.48%` Precision** · **`99.74%` F1** · **`0 / 190` raw leaks** · **`0` diag-token FPs** (`0.110 ms` p50).
- **Composite Routing (`CRS`):** Balanced **`81.78%` Acc / `81.83%` Macro-F1** (`+2.29 pp` over `B4_TFIDF_LinearSVC` `79.55%`); Skewed **`89.78%` Acc / `88.99%` Macro-F1** (`B4_TFIDF_LinearSVC` `90.70%`, `p_holm = 0.8816`).
- **Selective Routing (`AUTO_ROUTED`):** Balanced **`94.63%`** @ `66.2%` cov (`AURC = 0.0438`); Skewed **`95.38%`** @ `76.9%` cov (`AURC = 0.0141`); zero-day unseen catch **`76.19%`** (`40.48%` Gate-1 recall).
- **Priority & SLA Impact:** Asymmetric expected SLA cost reduction **`-34.61%`** (Balanced) / **`-29.95%`** (Skewed) vs majority `P3` baseline; Within-1-Tier **`87.56%`** / **`82.67%`**.
- **SOP & Summarizer Safety:** **`0.00%`** illegal SOP leaks (`0/450`) · **`100.00%`** human-approval lock (`450/450`) · **`1.0000`** verbatim LexRank faithfulness across `12` clusters.
- **Footprint, Speed & TCO:** **`0.3758 MB`** (`11/11` frozen artifacts) · **`53.88 emails/s`** (`17.436 ms` p50) · **`$0.00/mo`** external API cost.
- **Verification Gate:** **`891 / 891` automated tests PASS** (`855` Python `pytest` + `36` Frontend Vitest), **`14 / 14`** release gates PASS, **`6 / 6`** anti-leakage checks PASS, **`0`** static AST violations.

### Known Boundaries

- **Human Annotator B Pending:** Step 9.2 explicitly reports `PENDING_HUMAN_ANNOTATOR_B_WITH_MODEL_REFERENCE` (`human_annotator_b_populated: false`); no synthetic human labels were fabricated.
- **20 KB Repeated-Token Neural Intake:** Direct `core/cleaner.py` + `core/pii_masker.py` complete all ten `20 KB` ReDoS bombs in `50.316 ms` max; full neural intake reaches `1104.111 ms` max because WordPiece tokenizes before MiniLM truncates to 256 tokens (logged as v2 optimization for frozen `core/embedder.py`).
- **Single-Node SQLite & Human-Only Outbound:** Multi-node active-active scaling requires swapping `core/db_ops.py` to a managed server-grade relational database; outbound `SMTP`/`IMAP` remains permanently disabled.
- **Un-tuned Operating-Point Shifts & Deferred Frozen-ML Nits:** Gatekeeper prioritizes IT recall (`98.22%` recall vs `26.91%–30.67%` Non-IT FPR), and `Priority P1 Recall` shifted to `55.56%` on `test_balanced.csv` (`74.19%` on `test_skewed.csv`) — preserved verbatim per the One-Shot Sealed Evaluation covenant. Minor frozen-ML preprocessing nits (`P3-1` direct `mask_text()` `NFKC` folding in `core/pii_masker.py:182` and `P3-2` multi-line disclaimer matching in `core/cleaner.py:191`) are intentionally deferred to v2 so sealed Phase 9 preprocessing remains bit-identical.
