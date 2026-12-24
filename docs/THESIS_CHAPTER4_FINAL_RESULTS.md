# Chapter 4 — Experimental Evaluation, Statistical Validation & Production Security Results

This chapter presents the complete, unbiased empirical evaluation of **Complaint Pulse** under a strict One-Shot Sealed Locked-Test Freeze (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, zero post-hoc tuning). Every reported metric, 95% Bootstrap confidence interval, Holm–Bonferroni adjusted exact McNemar $p$-value, psychometric index, latency percentile, and AppSec verification count is taken verbatim from the sealed Phase 7, Phase 8, and Phase 9 artifacts archived under `results/`.

---

## Research Question & Hypothesis Traceability Matrix (`RQ1–RQ5`)

| ID | Research Question | Sealed Empirical Evidence (95% CI / $p$-value) | Verdict |
|---|---|---|---|
| **RQ1** | Can linear-time local PII redaction achieve near-perfect recall without corrupting diagnostic IT tokens? | `pii_final_100.csv` (`100` emails, `190` entities): **`100.00%`** Recall `[100.00%, 100.00%]`, **`99.48%`** Precision, **`99.74%`** F1 `[99.12%, 100.00%]`, `0/190` raw leaks, `0` diagnostic-token FPs, `0.110 ms` p50 | **Supported** |
| **RQ2** | Does Composite Routing (`CRS`) outperform single-signal ablations and classical NLP baselines under both known and zero-day shifts? | Balanced (`42` zero-day unseen): **`81.83%`** Macro-F1 (`+23.87 pp` vs Cluster-Only, `p_holm < 0.0001`; `+2.62 pp` vs Classifier-Only, `p_holm = 0.1406`; `+2.29 pp` vs `B4_TFIDF_LinearSVC`). Skewed (`100%` known): `88.99%` vs `90.70%` `LinearSVC` (`-1.71 pp`, `p_holm = 0.8816`) | **Supported with Tradeoff** |
| **RQ3** | Do calibrated selective abstention and asymmetric SLA priority scoring substantially reduce routing error and operational cost? | `AUTO_ROUTED`: **`94.63%`** @ `66.2%` cov (`AURC=0.0438` vs `0.1822` rand, Bal); **`95.38%`** @ `76.9%` cov (`AURC=0.0141` vs `0.1022` rand, Skw). Priority SLA cost reduction: **`-34.61% [23.48%, 45.65%]`** (Bal), **`-29.95% [17.86%, 41.49%]`** (Skw) | **Supported** |
| **RQ4** | Do grounded SOP drafting and extractive summarization eliminate hallucination/governance leaks while supporting closed-loop drift governance? | **`0 / 450` (`0.00%`)** expired/future/cross-dept SOP leaks, **`450 / 450` (`100.00%`)** human-approval lock (`auto_send = False`), **`1.0000`** verbatim LexRank faithfulness (`12` locked-test clusters), `TRANSIENT_OUTAGE_SKEW` disambiguation verified | **Supported** |
| **RQ5** | Can the full stack operate 100% air-gapped on CPU under 50-VU load, chaos faults, atomic races, and active hostile fuzzing? | **`0.3758 MB`** (`11/11` artifacts), **`53.88 emails/s`**, **`$0.00/mo`** API cost; Phase 8: **`16/16`** SLOs, **`8/8`** chaos, **`3/3`** 10-way races, **`120/120`** fuzzer (`0` 5xx, `0` locks, `0` PII, `322/322` collateral OK @ `79.047 ms` p95) | **Supported** |

---

## 4.1 Experimental Protocol, Offline CPU Environment & Zero-Tuning Freeze Covenant

All Phase 9 evaluations obeyed four non-negotiable reproducibility covenants locked in [PHASE9_CONTRACT.md](PHASE9_CONTRACT.md):

1. **Cryptographic Pre/Post Freeze:** Pre-evaluation Git commit `55ff515af0c86418fb38d59b388df46169a4c263`, offline environment locks `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`, all **`11/11`** frozen artifacts in [PHASE1_TO_5_ARTIFACT_MANIFEST.json](../results/models/PHASE1_TO_5_ARTIFACT_MANIFEST.json) (`0.3758 MB` total), and all **`3/3`** read-only (`0o444`) locked datasets in `data/locked_test/MANIFEST.sha256` (`pii_final_100.csv`: `100` rows, `test_balanced.csv`: `300` rows, `test_skewed.csv`: `500` rows) matched SHA-256 identically before and after evaluation.
2. **Anti-Leakage Verification:** `scripts/check_leakage.py` passed **`6/6`** checks (`id_disjointness`, `template_disjointness`, `text_hash_disjointness`, `disjoint_unseen_sub_issues`, `synthetic_train_similarity_ceiling`: **`max_observed_cos = 0.702722`** vs `0.85` ceiling, and `locked_manifest_integrity`).
3. **In-Run Bit-Determinism:** Replaying a deterministic `25`-row slice of `test_balanced.csv` yielded **`bit_deterministic_match = true`** with identical digest `eee75f92b512bb87e0761072f96a0d6fb0af8cebdc39e4463972320b8bfdbb45`.
4. **Statistical Testing Protocol:** All confidence intervals use **`2,000`-resample Stratified (or Paired) Bootstrap** percentile bounds (`seed = 42`, clamping guarantees `low <= point <= high`). Pairwise routing significance uses exact two-sided **McNemar's test** with continuity-corrected $\chi^2$, odds ratio, Cohen's $g$, and step-down **Holm–Bonferroni** family-wise adjustment (`p_holm`). Calibration reports 10-bin **ECE** and **Multi-Class Brier Score**; selective abstention reports **AURC** versus random-abstention baseline.

---

## 4.2 Privacy Shield Evaluation (`pii_final_100.csv`)

The frozen linear-time redaction engine (`core/pii_masker.py`) was executed once across all `100` sealed emails containing **`190`** labeled PII entities spanning six categories. Source: [e9_locked_test_final_report.json](../results/tables/e9_locked_test_final_report.json).

| Entity Type | Expected | TP | FP | FN | Recall | Precision | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `AUTH_TOKEN` | 37 | 37 | 0 | 0 | 100.00% | 100.00% | 100.00% |
| `PASSWORD` | 36 | 36 | 1 | 0 | 100.00% | 97.30% | 98.63% |
| `EMAIL` | 28 | 28 | 0 | 0 | 100.00% | 100.00% | 100.00% |
| `IP_ADDR` | 26 | 26 | 0 | 0 | 100.00% | 100.00% | 100.00% |
| `EMP_ID` | 30 | 30 | 0 | 0 | 100.00% | 100.00% | 100.00% |
| `PHONE` | 33 | 33 | 0 | 0 | 100.00% | 100.00% | 100.00% |
| **OVERALL MICRO** | **190** | **190** | **1** | **0** | **100.00%** `[100.00, 100.00]` | **99.48%** `[98.26, 100.00]` | **99.74%** `[99.12, 100.00]` |

- **Zero-Leak & Diagnostic Preservation:** Exactly **`0 / 190` raw PII leaks** and **`0` diagnostic-token false positives** (`ORA-*`, `ERR-*`, HTTP status codes, version strings).
- **CPU Latency:** `p50 = 0.110 ms`, `p95 = 0.251 ms`, `p99 = 0.484 ms`, `mean = 0.136 ms`.
- **Output Hygiene:** An automated in-memory scan confirmed `0` raw secret matches across every generated JSON, CSV, Markdown, and LaTeX artifact (`output_zero_pii_verified = true`).

---

## 4.3 Gatekeeper, 3-Way CRS Ablation, Calibration & Selective Risk-Coverage

### Stage 1 — Gatekeeper (`IT` vs `NON_IT`)

| Split | Rows (`IT` / `NON_IT`) | Accuracy [95% CI] | Macro-F1 [95% CI] | IT Recall | FPR (`NON_IT → IT`) | ROC-AUC | PR-AUC | Brier | 10-bin ECE | CM `[[TN,FP],[FN,TP]]` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `test_balanced.csv` | `300` (`225` / `75`) | **91.00%** `[88.00, 93.67]` | **86.82%** `[81.92, 91.19]` | **98.22%** | `30.67%` | `0.9320` | `0.9679` | `0.1075` | `0.1833` | `[[52, 23], [4, 221]]` |
| `test_skewed.csv` | `500` (`225` / `275`) | **84.40%** `[81.40, 87.20]` | **84.38%** `[81.31, 87.20]` | **98.22%** | `26.91%` | `0.9671` | `0.9534` | `0.1119` | `0.1565` | `[[201, 74], [4, 221]]` |

Compared against a `TF-IDF + LogisticRegression` Gatekeeper baseline trained strictly on `data/splits/train.csv` (`Balanced`: `Macro-F1 = 0.8761`, `IT Recall = 95.56%`, `FPR = 22.67%`, `PR-AUC = 0.9686`; `Skewed`: `Macro-F1 = 0.8760`, `IT Recall = 96.00%`, `FPR = 19.27%`, `PR-AUC = 0.9527`), the frozen Gatekeeper intentionally favors **higher IT recall (`98.22%`, missing only `4` IT tickets per split)** at the expense of higher Non-IT pass-through (`FPR = 26.91%–30.67%`).

### Stage 2 — 3-Way CRS Ablation, Paired Significance & Selective Routing

Booktabs LaTeX export: [e9_thesis_chapter4_tables.tex](../results/tables/e9_thesis_chapter4_tables.tex).

| Split | Comparison | $\Delta$ Macro-F1 (pp) `[95% CI]` | McNemar `(b, c)` | Odds Ratio | $p_{\text{raw}}$ | $p_{\text{holm}}$ |
|---|---|---:|---|---:|---:|---:|
| Balanced (`225` IT) | `Full CRS` vs `Classifier-Only` | **`+2.62 [+0.41, +5.30]`** | `(7, 1)` | `7.00` | `0.0703` | `0.1406` |
| Balanced (`225` IT) | `Full CRS` vs `Cluster-Only` | **`+23.87 [+17.14, +30.65]`** | `(63, 12)` | `5.25` | `<0.0001` | **`0.0000`** |
| Skewed (`225` IT) | `Full CRS` vs `Classifier-Only` | **`+1.29 [+0.00, +2.96]`** | `(3, 0)` | `3.00` | `0.2500` | `0.2500` |
| Skewed (`225` IT) | `Full CRS` vs `Cluster-Only` | **`+19.48 [+13.33, +25.47]`** | `(51, 7)` | `7.29` | `<0.0001` | **`0.0000`** |

- **Forced Full-Coverage CRS:** Balanced **`81.78%`** Acc `[76.44, 86.67]` / **`81.83%`** Macro-F1 `[76.65, 86.71]` (`183` Known: `84.70%` Acc; `42` Zero-Day Unseen: **`40.48%`** Gate-1 recall, **`76.19%`** total human-review catch rate); Skewed **`89.78%`** Acc `[85.78, 93.33]` / **`88.99%`** Macro-F1 `[84.70, 93.03]`.
- **Calibration & Selective Abstention:** Balanced 10-bin `ECE = 0.1202`, `Brier = 0.2534`; Skewed `ECE = 0.1369`, `Brier = 0.1804`. Gating uncertain tickets to human review lifts **Balanced** accuracy from `81.78%` to **`94.63%`** on `149` `AUTO_ROUTED` tickets (`66.2%` coverage; deferred `76` tickets `56.58%` acc; **`AURC = 0.0438`** vs Random **`0.1822`**, Oracle `0.0181`), and **Skewed** accuracy from `89.78%` to **`95.38%`** on `173` `AUTO_ROUTED` tickets (`76.9%` coverage; deferred `52` tickets `71.15%` acc; **`AURC = 0.0141`** vs Random **`0.1022`**, Oracle `0.0056`).

![Figure 4.1 — Sealed Locked-Test Confusion Matrices, 3-Way CRS Ablation and PII Shield](../results/figures/e9_locked_test_confusion_and_ablation.png)
*Figure 4.1: Normalized 3-department CRS confusion matrix (A), 4-tier priority confusion matrix (B), 3-way CRS ablation with 95% Bootstrap CIs and Holm–Bonferroni McNemar $p$-value (C), and per-entity PII recall/precision on `pii_final_100.csv` (D).*

![Figure 4.2 — Sealed Calibration, Risk-Coverage, Per-Department Scores and Asymmetric SLA Cost](../results/figures/e9_locked_test_calibration_and_risk_coverage.png)
*Figure 4.2: 10-bin CRS reliability diagram (A), selective routing risk-coverage curve vs random abstention showing the `AUTO_ROUTED` operating point (B), per-department precision/recall/F1 (C), and asymmetric SLA cost reduction vs majority-class baseline (D).*

---

## 4.4 External Literature Baselines & 4-Axis Per-Slice Robustness Audit

All four external baselines (`B1_Rule_Only`, `B2_TFIDF_ComplementNB`, `B3_TFIDF_LogReg`, `B4_TFIDF_LinearSVC`) were trained strictly in-memory on masked/cleaned `data/splits/train.csv` (`1,400` total / `1,050` IT rows, `seed = 42`) with zero writes to `results/models/`. Sources: [e9_step93_baselines_slices_report.json](../results/tables/e9_step93_baselines_slices_report.json) and [e9_step93_baselines_table.tex](../results/tables/e9_step93_baselines_table.tex).

| Split | System | Accuracy `[95% CI]` | Macro-F1 `[95% CI]` | $\Delta$ Macro-F1 (CP − Base) | `p_holm` | p50 (ms) |
|---|---|---:|---:|---:|---:|---:|
| Balanced | `B1_Rule_Only` | `59.56% [54.22, 65.33]` | `58.33% [51.54, 64.85]` | `+23.51 [+15.40, +31.50]` | `0.00000` | `0.76` |
| Balanced | `B2_TFIDF_ComplementNB` | `72.89% [66.67, 78.67]` | `72.86% [66.62, 78.64]` | `+8.97 [+3.71, +14.66]` | `0.01444` | `1.60` |
| Balanced | `B3_TFIDF_LogReg` | `76.44% [70.67, 81.78]` | `76.66% [70.98, 81.86]` | `+5.17 [-0.68, +10.98]` | `0.33421` | `0.47` |
| Balanced | `B4_TFIDF_LinearSVC` | `79.11% [73.33, 84.44]` | `79.55% [73.96, 84.67]` | `+2.29 [-3.42, +7.99]` | `0.88160` | `3.57` |
| Balanced | **`ComplaintPulse_Full_CRS`** | **`81.78% [76.89, 86.67]`** | **`81.83% [76.76, 86.73]`** | --- | --- | `15.05` |
| Skewed | `B1_Rule_Only` | `60.89% [56.00, 65.78]` | `56.19% [48.85, 62.95]` | `+32.80 [+25.69, +40.54]` | `0.00000` | `0.86` |
| Skewed | `B2_TFIDF_ComplementNB` | `79.56% [73.78, 84.89]` | `78.90% [73.04, 84.44]` | `+10.09 [+4.52, +15.93]` | `0.00364` | `1.66` |
| Skewed | `B3_TFIDF_LogReg` | `84.89% [80.00, 89.33]` | `84.12% [79.03, 88.91]` | `+4.87 [+0.32, +9.80]` | `0.20896` | `0.45` |
| Skewed | `B4_TFIDF_LinearSVC` | `91.11% [87.11, 94.67]` | `90.70% [86.57, 94.38]` | `-1.71 [-6.03, +2.68]` | `0.88160` | `3.60` |
| Skewed | **`ComplaintPulse_Full_CRS`** | **`89.78% [85.77, 93.78]`** | **`88.99% [84.48, 93.17]`** | --- | --- | `15.49` |

**Interpretation:** On `test_balanced.csv` (open-set zero-day shift with `42` unseen sub-issues), frozen `ComplaintPulse_Full_CRS` (**`81.83%`**) outperforms all four external baselines, achieving statistically significant gains over `B1_Rule_Only` (`p_holm < 0.0001`) and `B2_TFIDF_ComplementNB` (`p_holm = 0.0144`) and `+2.29 pp` over `B4_TFIDF_LinearSVC`. On `test_skewed.csv` (`100%` known in-distribution tickets), word+char `B4_TFIDF_LinearSVC` (`90.70%`) slightly exceeds forced-coverage `Full CRS` (`88.99%`, non-significant `p_holm = 0.8816`); however, ComplaintPulse provides **`95.38%` selective `AUTO_ROUTED` precision**, zero-day abstention, SLA escalation, and grounded SOP governance unavailable in standalone linear classifiers.

### 4-Axis Per-Slice Robustness Audit (`test_balanced.csv`, `225` IT Rows)

| Axis | Slice | Rows | Full CRS Acc | Macro-F1 | `AUTO_ROUTED` Cov | `AUTO_ROUTED` Acc | Priority W1-Tier |
|---|---|---:|---:|---:|---:|---:|---:|
| Length | Short (`<25w`) | 25 | 96.00% | 95.99% | 68.0% | **100.00%** | 92.00% |
| Length | Medium (`25–60w`) | 122 | 82.79% | 82.87% | 67.2% | **96.34%** | 86.07% |
| Length | Long (`>60w`) | 78 | 75.64% | 76.65% | 64.1% | **90.00%** | 88.46% |
| Privacy | PII Masked (`>0` spans) | 2 | 100.00% | 100.00% | 100.0% | **100.00%** | 100.00% |
| Privacy | Clean (No PII) | 223 | 81.61% | 81.70% | 65.9% | **94.56%** | 87.44% |
| Novelty | Known IT | 183 | 84.70% | 84.69% | 76.0% | **94.24%** | 86.89% |
| Novelty | Unseen Zero-Day | 42 | 69.05% | 69.30% | 23.8% | **100.00%** | 90.48% (`76.19%` caught) |
| Density | Diagnostic Token Present | 41 | 75.61% | 75.66% | 58.5% | **91.67%** | 87.80% |
| Density | Natural Language Only | 184 | 83.15% | 83.09% | 67.9% | **95.20%** | 87.50% |

![Figure 4.3 — External Baselines, 4-Axis Per-Slice Robustness and Offline CPU TCO](../results/figures/e9_step93_baselines_slices_and_tco.png)
*Figure 4.3: Macro-F1 comparison across external baselines and frozen ComplaintPulse (A), per-slice accuracy stability across length, privacy, and token-density buckets (B), accuracy vs offline CPU latency frontier (C), and local disk/TCO seal card (D).*

---

## 4.5 Priority Scoring, Asymmetric SLA Cost, Grounded SOP Safety & Summarization

- **Priority Engine (`P1–P4`, `225` IT rows per split):**
  - `test_balanced.csv`: Exact Acc **`51.56%`** `[45.33, 57.78]`, Macro-F1 `39.11%` `[32.21, 46.29]`, **Within-1-Tier `87.56%`** `[83.56, 91.56]`, `P1 Recall = 55.56%`, `P1 Precision = 32.26%`, Critical Under-Triage (`P1 → P3/P4`) `13.89%`, `QWK = 0.3734`. Expected asymmetric SLA cost fell from `2.556` (majority `P3`) to **`1.671`** (**`-34.61% [23.48%, 45.65%]`**).
  - `test_skewed.csv`: Exact Acc **`52.44%`** `[46.67, 58.22]`, Macro-F1 `41.15%` `[34.37, 48.27]`, **Within-1-Tier `82.67%`** `[78.22, 87.56]`, **`P1 Recall = 74.19%`**, `P1 Precision = 33.33%`, Critical Under-Triage `16.13%`, `QWK = 0.3794`. Expected asymmetric SLA cost fell from `2.427` (majority `P3`) to **`1.700`** (**`-29.95% [17.86%, 41.49%]`**).
- **Grounded SOP Drafter (`450` IT decisions across both splits):** **`0 / 450` (`0.00%`) illegal expired, future, or cross-department SOP leaks** and **`450 / 450` (`100.00%`) human-approval lock** (`officer_approved = 0`, zero auto-SMTP). Outcome mix: Balanced (`ACKNOWLEDGMENT_NON_AUTO_ROUTE=76`, `ABSTAIN_LOW_RELEVANCE=75`, `GROUNDED_SOP_DRAFT=49`, `SECURITY_HOLD_ESCALATION=18`, `ABSTAIN_AMBIGUOUS_SOP=7`); Skewed (`ABSTAIN_LOW_RELEVANCE=81`, `GROUNDED_SOP_DRAFT=53`, `ACKNOWLEDGMENT_NON_AUTO_ROUTE=52`, `SECURITY_HOLD_ESCALATION=28`, `ABSTAIN_AMBIGUOUS_SOP=11`).
- **Verbatim Extractive Summarizer (`LexRankSummarizer`):** Across `6` largest locked-test clusters per split (`12` total), minimum and mean extractive faithfulness equaled **`1.0000`** (zero hallucinated tokens).

---

## 4.6 Inter-Annotator Agreement & Human-Labeling Reliability Protocol

An honest disk audit of `data/processed/dual_annotation/` confirmed `0` completed human Annotator B rows across `blind_400_dept.csv` (`400`), `blind_80_priority.csv` (`80`), and `pilot_50.csv` (`50`). Under the **Zero-Fabrication Covenant**, Step 9.2 explicitly set **`mode = "PENDING_HUMAN_ANNOTATOR_B_WITH_MODEL_REFERENCE"`** (`human_annotator_b_populated = false`) rather than synthesizing fake human labels. Source: [e9_step92_iaa_report.json](../results/tables/e9_step92_iaa_report.json) and [e9_step92_iaa_table.tex](../results/tables/e9_step92_iaa_table.tex).

| Task (`MODEL_VS_PRIMARY_ANNOTATOR_AGREEMENT`) | $N$ | $P_o$ | Cohen's $\kappa$ / QWK `[95% CI]` | PABAK | Gwet's AC1/AC2 `[95% CI]` | Krippendorff's $\alpha$ | Bowker $p$ | Band |
|---|---:|---:|---|---:|---|---:|---:|---|
| Gatekeeper (`IT` vs `NON_IT`) | 400 | 0.9450 | **`0.8533 [0.7929, 0.9107]`** | 0.8900 | `0.9120 [0.8720, 0.9475]` | 0.8535 | `1.0000` | Almost Perfect |
| 3-Department Routing | 300 | 0.9167 | **`0.8750 [0.8249, 0.9198]`** | 0.8333 | `0.8750 [0.8251, 0.9201]` | 0.8752 | `0.5433` | Almost Perfect |
| 4-Tier Priority (`P1–P4`, QWK) | 80 | 0.5500 | **`0.5145 [0.3289, 0.6888]`** | 0.1000 | `0.7382 [0.6057, 0.8516]` | 0.5262 | **`0.0197`** | Moderate |

- **Per-Class One-vs-Rest $\kappa$:** Gatekeeper `IT = 0.8533` / `NON_IT = 0.8533`; Department `NETWORK = 0.8861`, `IT_ACCESS = 0.8728`, `APPLICATION = 0.8663`; Priority `P3 = 0.4469`, `P1 = 0.3667`, `P2 = 0.1916`, `P4 = 0.1816`. The Bowker symmetry result (`p = 0.0197`) reflects conservative upward SLA escalation floors on borderline priorities, while `Gwet's AC2 = 0.7382` demonstrates *Substantial* ordinal agreement free of the prevalence paradox.
- **Reproducible Human Completion Workflow:** Formal rubric in [annotation_guidelines.md](annotation_guidelines.md), pre-masked blind sheet in [annotator_b_blind_template.csv](../data/processed/dual_annotation/annotator_b_blind_template.csv) (`0` raw PII hits), and CLI validator (`--validate-annotator-b`).

![Figure 4.4 — Step 9.2 Psychometrics, Per-Class Agreement and Phase 9 Master Lock](../results/figures/e9_step92_iaa_kappa_and_ceiling.png)
*Figure 4.4: Multi-metric agreement with 95% Bootstrap CIs (A), per-class one-vs-rest Cohen's $\kappa$ (B), 3-department rater matrix with Bowker symmetry $p$-value (C), and Phase 9 master lock summary explicitly badged `PENDING B (MODEL REF)` (D).*

---

## 4.7 Production Systems Reliability, Chaos Engineering & AppSec Validation (Phases 7–8)

- **Phase 7 OWASP & Offline SPA Seal ([phase7_pentest_report.json](../results/tables/phase7_pentest_report.json)):** `29/29` unauthenticated endpoints enforced `401`, `14/14` admin endpoints enforced `403`, `28/28` frontend-backend API paths synced (`0` orphans), path traversal/double-encoding/null-byte/symlink escapes returned `404`, forged `Host` returned `400`, `Server` banner stripped, and built offline React 18 SPA totaled **`76.02 KB` gz JS+CSS (`76.48 KB` total incl. HTML)** (`0` CDN URLs, `0` plaintext dev passwords).
- **Phase 8 Load, Soak, Chaos, Races & Fuzzer ([e8_phase8_master_slo_verdict.json](../results/tables/e8_phase8_master_slo_verdict.json)):**
  - **Step 8.1 (`16/16` SLOs):** Peak 50-VU `36.33 req/s` (`0` 5xx, `0` SQLite locks, `30×403` RBAC verified); 500-email 10-wave soak `36.99 emails/s`, heap slope **`+0.1234 MB / 100 emails`**, WAL reclaimed **`4120.03 KB → 4.05 KB`**, `0` active connections, `0` thread delta.
  - **Step 8.2 (`8/8` Chaos + `3/3` 10-Way Atomic Races):** Corrupted hot-reload rejected (`27/27` reader `200`s); hot `.backup()` under write storm (`8×200`, `fk_errors = 0`); `503` saturation recovery; DLQ poison-pill cap (`replayed=2`, `permanent_failure=1`); `429`/`423` isolation; graceful drain; uncheckpointed WAL cold restart (`10/10` tickets survived, revoked JWT `401`); **50-VU VPN outage stampede (`1` MiniLM encode / `49` avoided / `1` DB row)**; Race A draft approval `{200: 1, 409: 9}`, Race B idempotency `{200: 10}` (`1` DB row), Race C governance mutex `{200: 6, 409: 4}`.
  - **Step 8.3 (`120/120` Adversarial Fuzzer):** `0` HTTP `5xx`, `0` Python tracebacks, `0` raw canary PII bytes, **`322/322`** concurrent legitimate officer calls OK (`p95 = 79.047 ms`), `11/11` model hashes untouched, and **4 real security bugs caught & patched** (`C08-03` 128-bit `OverflowError`, `C11-02` `StrictBool` security-hold bypass, `C12-05` duplicate `Authorization` header smuggling, and `C10-08` raw unknown-username email audit leak).

![Figure 4.5 — Phase 8 3-Phase 50-VU Load Test and 500-Email 10-Wave Soak](../results/figures/e8_load_50vu_latency_and_soak_val.png)
*Figure 4.5: Warmup/Peak/Cooldown 50-VU latency distributions, bare-FastAPI baseline, cache hit-rate ramp (`0% → 9.0%`), GC-normalized heap slope, and WAL `TRUNCATE` reclamation.*

![Figure 4.6 — Phase 8 Chaos Drills, 10-Way Atomic Races and 120-Payload API Fuzzer](../results/figures/e8_chaos_8drill_and_fuzzer120_val.png)
*Figure 4.6: Step 8.2 8-scenario chaos and 3 × 10-way atomic race durations (A), 120-payload HTTP status breakdown with `0 HTTP 5xx` (B), per-class max latency vs parser ReDoS ceiling and active-attack collateral `p95` (C), and Phase 8 master seal card (D).*

---

## 4.8 Offline CPU Resource Footprint & Analytical TCO Comparison

Source: [e9_step93_baselines_slices_report.json](../results/tables/e9_step93_baselines_slices_report.json).

- **Local Deployment Footprint:** All `11/11` frozen artifacts occupy **`0.3758 MB`** (`394,016` bytes) on disk; `schema.sql` is `11.05 KB`; `tracemalloc` 10-email delta is `+0.028 MB` (peak `0.1062 MB`); offline CPU throughput is **`53.88 emails/s`** (`p50 = 17.436 ms`, `p95 = 30.146 ms`).
- **Analytical 100,000-Email/Month TCO (`analytical_estimate: true`, `500` in + `250` out tokens/email):**
  - **ComplaintPulse (Local Offline CPU):** **`$0.00 / mo`**, **`0` external PII egress**, air-gapped, deterministic (`17.436 ms` p50).
  - **Generic Cloud LLM Mini Tier (`$0.15/$0.60` per 1M):** **`$22.50 / mo`**, `100,000` emails external egress, non-deterministic (`400–1200 ms`).
  - **Generic Cloud LLM Frontier Tier (`$2.50/$10.00` per 1M):** **`$375.00 / mo`**, `100,000` emails external egress, non-deterministic (`800–2500 ms`).

---

## 4.9 Candid Generalization Gap, Masked Error Analysis & v2 Engineering Roadmap

Source: [e9_val_vs_locked_test_comparison.csv](../results/tables/e9_val_vs_locked_test_comparison.csv) and [e9_error_taxonomy_masked.csv](../results/tables/e9_error_taxonomy_masked.csv) (`179` total diagnostic entries, zero raw text/PII).

- **Validation vs Sealed Shifts:** `PII F1` (`+0.25 pp`), `Gatekeeper Macro-F1` (`+4.87 pp`), `CRS Acc` (`-3.11 pp`), `CRS Macro-F1` (`-3.21 pp`), `CRS ECE` (`+0.54 pp`), and `Priority Within-1-Tier` (`-2.66 pp`) remained inside the `±5 pp` `STABLE` band. Honest `SHIFT_DROP` metrics preserved un-tuned: `Priority Accuracy` (`-6.22 pp`), `Priority QWK` (`-10.15 pp`), and `Priority P1 Recall` on `test_balanced` (`-17.97 pp`: `73.53% → 55.56%`, while holding `74.19%` on `test_skewed`).
- **Masked Error Taxonomy Counts (`179` entries across Balanced + Skewed):**
  - `NON_IT_FALSE_POSITIVE`: **`97`** (recall-first Gatekeeper letting IT-adjacent admin emails through to human queues).
  - `AMBIGUOUS_LOW_MARGIN_CORRECTLY_DEFERRED`: **`48`** (CRS safely abstaining rather than guessing).
  - `HIGH_CONFIDENCE_AUTO_ROUTE_ERROR`: **`16`** (`322` total `AUTO_ROUTED` IT decisions = `95.0%` combined precision).
  - `PRIORITY_CRITICAL_UNDER_TRIAGE`: **`10`** (`P1 → P3/P4`).
  - `IT_MISSED_BY_GATEKEEPER`: **`8`** (`4` Balanced + `4` Skewed out of `450` IT rows).
- **5 Concrete v2 Engineering Upgrades:** (1) Cost-calibrated Gatekeeper threshold + expanded HR/finance hard-negative training examples; (2) Pre-truncate text in frozen `core/embedder.py` before MiniLM WordPiece tokenization (eliminates `20 KB` `1104 ms` repeated-token spike); (3) Collect completed human Annotator B sheet via `--annotator-b` to finalize human-human $\kappa$ ceiling; (4) Ordinal cost-weighted retraining on verified officer overrides to lift balanced `P1 Recall`; (5) Optional clustered RDBMS adapter for multi-node active-active deployment.

![Figure 4.7 — Honest Validation vs One-Shot Sealed Locked-Test Generalization](../results/figures/e9_val_vs_locked_test_generalization.png)
*Figure 4.7: Validation vs Locked-Balanced vs Locked-Skewed core KPIs with 95% Bootstrap CIs (A) and percentage-point generalization delta forest plot with `±5 pp` stability band and cryptographic seal footer (B).*

---

## 4.10 Threats to Validity & Complete Thesis Artifact Index

### IEEE Threats to Validity

| Validity Class | Identified Threat | Implemented Control |
|---|---|---|
| **Internal** | Data leakage via duplicate templates or synthetic copies across train/val/test | `scripts/check_leakage.py` (`6/6 PASS`): template/ID/text-hash disjointness + cosine ceiling `0.702722 < 0.85` |
| **Construct** | Prevalence paradox distorting nominal Cohen's $\kappa$ on skewed classes; single-annotator ceiling | Paired `PABAK`, `Gwet's AC1/AC2`, `Krippendorff's α`, Bowker symmetry test, and honest `PENDING_HUMAN_ANNOTATOR_B` flag |
| **External** | Synthetic/public corpora vs live enterprise noise and unseen zero-day incidents | Dual sealed splits (`test_balanced` with `42` unseen sub-issues + imbalanced `test_skewed`), 4-axis slice audit, and 120-payload fuzzer |
| **Conclusion** | Multiple-comparison inflation or post-hoc threshold peeking on locked test | One-Shot Zero-Tuning Covenant, `2,000`-resample stratified/paired Bootstrap 95% CIs, and joint Holm–Bonferroni exact McNemar adjustment |

---

## 4.11 Version `2.1` Deep NLP, Active Clustering & 3-Stage Hybrid SOP-RAG Upgrade (Head-to-Head Sealed Evaluation)

Building strictly on `data/splits/train.csv` OOF cross-validation (with untouched `val.csv` holdout in Step 11.1b and zero access to `data/locked_test/` until the single read-only Step 11.2 benchmark), **Complaint Pulse `v2.1`** (`core/v2/`, `4/4` frozen artifacts, `6.3267 MB` in [V2_ARTIFACT_MANIFEST.json](../results/models/v2/V2_ARTIFACT_MANIFEST.json)) upgrades four NLP subsystems while keeping `v1.0.0` (`11/11` artifacts) immutable. Sources: [e10_step111_v2_vs_v1_val_report.json](../results/tables/e10_step111_v2_vs_v1_val_report.json), [e11_v2_vs_v1_locked_test_report.json](../results/tables/e11_v2_vs_v1_locked_test_report.json), and Booktabs Table 4.6 ([e11_v2_vs_v1_locked_test_table.tex](../results/tables/e11_v2_vs_v1_locked_test_table.tex)).

### Validation Holdout (`val.csv`, Step 11.1b — Zero Locked-Test Access)

- **Gatekeeper `v2.1`:** `Macro-F1 = 82.32%` (`vs 81.54%` v1), **`ECE = 0.0409`** (`vs 0.1033` v1), `PR-AUC = 0.9708`, 3-way `[0.215, 0.790]` Auto-Pass FPR **`14.67%`**, Total IT Catch **`95.56%`** (`20.00%` review).
- **Active Clustering & CRS `v2.1` (`alpha=0.60, beta=0.20, gamma=0.20`):** `16` trimmed sub-clusters (`IT_ACCESS: 4`, `NETWORK: 5`, `APPLICATION: 7`), `Acc = 85.33%`, `Macro-F1 = 85.46%`, `OOD AUROC = 0.7598`, Total Unseen Catch `88.10%`, `AUTO_ROUTED = 99.02%` @ `45.33%` cov.
- **Ordinal Priority & 3-Stage SOP-RAG `v2.1`:** `Priority Macro-F1 = 46.68%` (`vs 42.45%` v1), `QWK = 0.4105`, `P1 Recall = 64.71%`; `30`-SOP KB (`24` `ACTIVE`, `6` lifecycle decoys) hit **`100.00%`** `R@1` / `MRR@3` / Abstention / Citation Precision, `0/36` leaks, `p50 = 0.119 ms`.

### One-Shot Sealed Locked-Test Head-to-Head (`v1.0.0` vs `B4_TFIDF_LinearSVC` vs `v2.1`, Step 11.2)

| Split | Subsystem / System | Accuracy / Recall | Macro-F1 `[95% CI]` / F1 | Calibration / Cost | Safety / OOD / Contrast |
|---|---|---:|---:|---:|---|
| `pii_final_100` | `v2.1` Privacy Shield | **`100.00%`** Rec | **`99.74%`** F1 | `p50 = 0.0679 ms` | `0/190` leaks · `0` diag FPs |
| Balanced (`300`) | `v2.1` Gatekeeper | `90.67%` (`98.22%` IT Rec) | `86.25% [81.01, 90.79]` | **`ECE 0.0257`** (`-86.0%` vs v1) | 3-way **`100.00%`** IT catch (`14.67%` FPR) |
| Balanced (`225` IT) | `B4_TFIDF_LinearSVC` | `75.56%` | `75.79% [69.88, 81.04]` | `Brier 0.2973` / `ECE 0.0837` | Unseen Acc `30.95%` |
| Balanced (`225` IT) | `v1.0.0` Full CRS | `81.78%` | `81.83% [76.84, 86.81]` | `Brier 0.2534` / `ECE 0.1202` | Unseen Acc `69.05%` |
| Balanced (`225` IT) | **`v2.1` Full CRS ($\beta=0.20$)** | **`83.56%`** | **`83.72% [78.62, 88.44]`** | **`Brier 0.2336` / `ECE 0.0807`** | `v2.1 vs B4`: `+7.93 pp`, **`p_holm = 0.0016`**; **OOD AUROC `0.8776`**, **`97.62%`** (`41/42`) catch, `AUTO_ROUTED` **`96.08%`** |
| Skewed (`500`) | `v2.1` Gatekeeper | **`86.00%`** (`96.00%` IT Rec) | **`86.00% [82.76, 88.95]`** | **`ECE 0.0543`** (`-65.3%` vs v1) | 3-way **`100.00%`** IT catch (`13.09%` FPR) |
| Skewed (`225` IT) | `B4_TFIDF_LinearSVC` | `88.00%` | `86.72% [81.59, 91.11]` | `Brier 0.1903` / `ECE 0.0838` | `v2.1 vs B4`: `p_holm = 0.8005` |
| Skewed (`225` IT) | `v1.0.0` Full CRS | `89.78%` | `88.99% [84.37, 93.18]` | `Brier 0.1804` / `ECE 0.1369` | `v2.1 vs v1`: `p_holm = 1.0000` |
| Skewed (`225` IT) | **`v2.1` Full CRS ($\beta=0.20$)** | **`90.22%`** | **`89.68% [85.20, 93.50]`** | **`Brier 0.1338` / `ECE 0.0460`** | **`AUTO_ROUTED` `99.18%`** @ `54.22%` cov (`AURC = 0.0146`) |
| Bal / Skw (`450` IT) | `v2.1` SOP-RAG + LexRank | `0/450` leaks | **`672/672` (`100.00%`)** `[CIT:]` | `0` `auto_send` | **`1.0000`** LexRank faithfulness |

- **Honest Priority Tradeoff (`v2.1` vs `v1.0.0`):** On `test_balanced.csv`, `v2.1` lifts Within-1-Tier (`88.44%` vs `87.56%`) and Macro-F1 (`39.28%` vs `39.11%`) and lowers critical under-triage (`11.11%` vs `13.89%`), while `v1.0.0` keeps higher `P1` recall (`55.56%` vs `27.78%`) and lower expected SLA cost (`1.6711` vs `1.7667`, `ΔCost = +0.0956 [-0.1711, +0.3622]`). On `test_skewed.csv`, `v2.1` achieves a **`5×` drop in critical under-triage (`3.23%` vs `16.13%`)** and higher Within-1-Tier (`84.44%` vs `82.67%`), while `v1.0.0` keeps higher `P1` recall (`74.19%` vs `51.61%`) and lower SLA cost (`1.7000` vs `1.8378`, `ΔCost = +0.1378 [-0.1489, +0.4156]`).
- **Runtime & Determinism:** 20-row replay yields `p50 = 21.953 ms`, `p95 = 33.480 ms`, **`bit_deterministic_match = true`**, `replay_sha256 = 3b61c643ddf23ca9b1850561a2130b50849e3669677d0124dc5a02fcd5da3eca`.

![Figure 4.8 — Validation Upgrade: v2.1 vs v1.0.0 (Step 11.1b)](../results/figures/e10_v2_vs_v1_val_upgrade.png)
*Figure 4.8: Validation-holdout comparison across Gatekeeper ECE/3-way gating, 5-way CRS ablation, ordinal Priority, and 3-stage hybrid SOP-RAG (`val.csv`, zero locked-test access).*

![Figure 4.9 — Sealed Head-to-Head Locked-Test Evaluation: Frozen v1.0.0 vs B4_TFIDF_LinearSVC vs Frozen v2.1](../results/figures/e11_v2_vs_v1_locked_test_head_to_head.png)
*Figure 4.9: One-shot sealed locked-test Macro-F1 & calibration, Known-vs-Zero-Day OOD AUROC (`0.8776`) and `97.62%` unseen catch, Priority SLA tradeoff, and `672/672` grounded SOP-RAG safety card.*

### Automated Verification Gate & Reproducibility

- Full single-pass regression gate: **`977/977` PASS** (`935/935` Python `pytest` + `42/42` Vitest UI tests), `scripts/check_leakage.py` **`6/6 PASS`**, offline SPA bundle **`76.02 KB` gz JS+CSS (`76.48 KB` total incl. HTML)** (`0` external CDNs, `0` plaintext dev passwords).

### List of Auto-Exported Booktabs LaTeX Tables (`4`)

1. **Table 4.1–4.3** — [e9_thesis_chapter4_tables.tex](../results/tables/e9_thesis_chapter4_tables.tex): Sealed Scorecard, 3-Way CRS Ablation with Holm–Bonferroni McNemar, and Val-vs-Locked-Test Generalization.
2. **Table 4.4** — [e9_step92_iaa_table.tex](../results/tables/e9_step92_iaa_table.tex): Inter-Rater Agreement Psychometrics ($\kappa$/QWK, PABAK, AC1/AC2, $\alpha$, Bowker $p$).
3. **Table 4.5** — [e9_step93_baselines_table.tex](../results/tables/e9_step93_baselines_table.tex): External Literature Baselines (`B1–B4`) vs Frozen `ComplaintPulse_Full_CRS`.
4. **Table 4.6** — [e11_v2_vs_v1_locked_test_table.tex](../results/tables/e11_v2_vs_v1_locked_test_table.tex): Head-to-Head Locked-Test Comparison (`v1.0.0` vs `B4_TFIDF_LinearSVC` vs `v2.1`).

### List of Verified 300-DPI Thesis Figures (`9` Phase 8–11 PNGs; `31` Total in `results/figures/`)

| Figure | File | Dimensions (`WxH` px) | Size (KB) |
|---|---|---|---:|
| Fig 4.1 | [e9_locked_test_confusion_and_ablation.png](../results/figures/e9_locked_test_confusion_and_ablation.png) | `4080 × 2880` | `404.85` |
| Fig 4.2 | [e9_locked_test_calibration_and_risk_coverage.png](../results/figures/e9_locked_test_calibration_and_risk_coverage.png) | `4080 × 2820` | `437.59` |
| Fig 4.3 | [e9_step93_baselines_slices_and_tco.png](../results/figures/e9_step93_baselines_slices_and_tco.png) | `4260 × 2820` | `432.34` |
| Fig 4.4 | [e9_step92_iaa_kappa_and_ceiling.png](../results/figures/e9_step92_iaa_kappa_and_ceiling.png) | `4200 × 2820` | `450.68` |
| Fig 4.5 | [e8_load_50vu_latency_and_soak_val.png](../results/figures/e8_load_50vu_latency_and_soak_val.png) | `4200 × 2760` | `551.33` |
| Fig 4.6 | [e8_chaos_8drill_and_fuzzer120_val.png](../results/figures/e8_chaos_8drill_and_fuzzer120_val.png) | `4200 × 2760` | `515.53` |
| Fig 4.7 | [e9_val_vs_locked_test_generalization.png](../results/figures/e9_val_vs_locked_test_generalization.png) | `4140 × 1740` | `244.52` |
| Fig 4.8 | [e10_v2_vs_v1_val_upgrade.png](../results/figures/e10_v2_vs_v1_val_upgrade.png) | `4260 × 2820` | `381.60` |
| Fig 4.9 | [e11_v2_vs_v1_locked_test_head_to_head.png](../results/figures/e11_v2_vs_v1_locked_test_head_to_head.png) | `4320 × 2880` | `369.25` |
