# Complaint Pulse (`v2.0.0` Dual-Engine)

**Complaint Pulse: An NLP-Based Framework for Semantic Clustering and Composite Routing**

An offline, CPU-first enterprise IT Operations, Governance, MLOps, and SOC Intelligence platform engineered for **Nexora IT Solutions Pvt. Ltd.** across four isolated role views (`IT_ACCESS`, `NETWORK`, `APPLICATION`, and `TRIAGE_ADMIN`). Version **`v2.0.0`** ships **dual-engine runtime switching (`--engine v1|v2`)**: the frozen `v1.0.0` baseline (`11/11` artifacts, `0.3758 MB`) alongside the upgraded **`v2.1` Deep NLP, Active Semantic Clustering, Ordinal Priority & 3-Stage Hybrid SOP-RAG** stack (`4/4` artifacts, `6.3267 MB`). Every stage runs **100% air-gapped on local CPU** with zero paid external APIs.

---

## Executive Proof Strip (Verified On-Disk Artifacts)

| Dimension | Verified Result | Source Artifact |
|---|---|---|
| Automated Test Suite | **977 / 977 PASSED** (`935` Python pytest + `42` Frontend Vitest) | Single-pass full-repo gate |
| PII Privacy Shield (`pii_final_100.csv`) | **100.00% Recall** · **99.48% Precision** · **99.74% F1** (`0 / 190` raw leaks, `0` diag-token FPs) | [e11_v2_vs_v1_locked_test_report.json](results/tables/e11_v2_vs_v1_locked_test_report.json) |
| `v2.1` Composite Routing (`CRS`) | **83.72%** Macro-F1 (Bal, `p_holm = 0.0016` vs `B4`) · **89.68%** Macro-F1 (Skw) · **96.08% / 99.18%** `AUTO_ROUTED` | [e11_v2_vs_v1_locked_test_report.json](results/tables/e11_v2_vs_v1_locked_test_report.json) |
| `v2.1` Zero-Day OOD & 3-Way Gate | **0.8776** OOD AUROC · **97.62%** (`41/42`) unseen catch · **100.00%** 3-way Total IT Catch (both splits) | [e11_v2_vs_v1_locked_test_report.json](results/tables/e11_v2_vs_v1_locked_test_report.json) |
| `v2.1` SOP-RAG & Summarizer Safety | **0/450** illegal leaks · **672/672 (100.00%)** valid `[CIT: ...]` · **0** `auto_send` · **1.0000** LexRank | [e11_v2_vs_v1_locked_test_report.json](results/tables/e11_v2_vs_v1_locked_test_report.json) |
| Offline CPU Footprint & Cost | `v1`: **0.3758 MB** (`11/11`) · `v2.1`: **6.3267 MB** (`4/4`) · `21.953 ms` p50 (`v2.1`) · **$0.00/mo** API cost | [V2_ARTIFACT_MANIFEST.json](results/models/v2/V2_ARTIFACT_MANIFEST.json) |
| Load, Chaos, Races & Fuzzing | **0** HTTP 5xx · **0** SQLite locks · **0** tracebacks · **16/16** SLOs · **8/8** chaos · **3/3** races · **120/120** fuzzer | [e8_phase8_master_slo_verdict.json](results/tables/e8_phase8_master_slo_verdict.json) |
| AppSec & SPA Bundle Hygiene | **29/29** unauth `401` · **14/14** admin `403` · **28/28** contract sync · **76.02 KB** gz JS+CSS (`76.48 KB` total, `0` CDN) | [phase7_pentest_report.json](results/tables/phase7_pentest_report.json) |
| Cryptographic Integrity | **11/11** `v1` + **4/4** `v2.1` model SHA-256 · **3/3** locked-test `0o444` SHA-256 · **6/6** anti-leakage checks | [phase10_release_manifest.json](results/tables/phase10_release_manifest.json) |

---

## End-to-End Architecture Pipeline

```mermaid
flowchart LR
    A[Untrusted Email Intake] --> B[Cleaner & Linear PII Shield]
    B --> C[Offline MiniLM-L6-v2 + LRU / Single-Flight]
    C --> D[Gatekeeper IT vs Non-IT]
    D -->|NON_IT| N[Filtered & Archived]
    D -->|IT| E[K-Means++ Clustering & Composite Routing CRS]
    E --> F[Priority Engine & Rolling Z-Score Spikes]
    F --> G[Grounded SOP Drafter & Verbatim LexRank]
    G --> H[SQLite WAL Pool & Immutable Audit Logs]
    H --> I[Hardened FastAPI RBAC / OWASP Layer]
    I --> J[Offline React 18 SPA Dashboards]
    J --> K[Closed-Loop Overrides & 7-Signal Drift]
    K --> L[4-Layer Anti-Poisoning & 1-Click Rollback]
```

Full threat model, equations, sequence diagram, failure-mode matrix, and OWASP mapping live in [docs/ARCHITECTURE_AND_SECURITY.md](docs/ARCHITECTURE_AND_SECURITY.md).

---

## One-Shot Sealed Locked-Test Results (Phase 9: Steps 9.1 + 9.2 + 9.3)

All locked-test metrics below come from a single strictly read-only, zero-tuning run of the completely frozen `ComplaintPulseEngine` under `HF_HUB_OFFLINE=1` & `TRANSFORMERS_OFFLINE=1`, verified pre- and post-run against `data/locked_test/MANIFEST.sha256` (`0o444`) and `results/models/PHASE1_TO_5_ARTIFACT_MANIFEST.json` (`11/11`).

### Table A — Sealed Subsystem Scorecard

| Benchmark | Subsystem / Metric | Locked Balanced (`300`: `183` Known / `42` Zero-Day IT + `75` Non-IT) | Locked Skewed (`500`: `225` Known IT + `275` Non-IT) |
|---|---|---|---|
| `pii_final_100.csv` | Micro-Recall / Precision / F1 | **100.00%** / **99.48%** / **99.74%** `[99.12, 100.00]` (`0/190` leaks) | Same sealed PII set |
| Gatekeeper | Macro-F1 / IT Recall / FPR / PR-AUC | **86.82%** / **98.22%** / `30.67%` / `0.9679` | **84.38%** / **98.22%** / `26.91%` / `0.9534` |
| Full CRS (Forced) | Accuracy / Macro-F1 | **81.78%** `[76.44, 86.67]` / **81.83%** `[76.65, 86.71]` | **89.78%** `[85.78, 93.33]` / **88.99%** `[84.70, 93.03]` |
| Full CRS (Calibration) | 10-bin ECE / Multi-Class Brier | `0.1202` / `0.2534` | `0.1369` / `0.1804` |
| Selective Routing | `AUTO_ROUTED` Acc @ Cov / AURC | **94.63%** @ `66.2%` / `0.0438` (vs `0.1822` rand) | **95.38%** @ `76.9%` / `0.0141` (vs `0.1022` rand) |
| Open-Set Novelty | Known Acc / Zero-Day Total Catch | `84.70%` / **76.19%** (`40.48%` Gate-1 recall) | `89.78%` / `N/A` (`0` unseen rows) |
| Priority (`P1–P4`) | Within-1-Tier / P1 Recall / QWK | **87.56%** / `55.56%` / `0.3734` | **82.67%** / `74.19%` / `0.3794` |
| Priority Cost | Asymmetric SLA Cost Reduction (95% CI) | **-34.61%** `[23.48, 45.65]` (`1.671` vs `2.556` maj.) | **-29.95%** `[17.86, 41.49]` (`1.700` vs `2.427` maj.) |
| SOP & Summarizer | Illegal Leaks / Human Lock / LexRank | **0.00%** / **100.00%** / **1.0000** (`6` clusters) | **0.00%** / **100.00%** / **1.0000** (`6` clusters) |
| Runtime (CPU) | Throughput / p50 / p95 ms | `53.88 emails/s` / `17.436 ms` / `30.146 ms` | `53.66 emails/s` / `16.547 ms` / `34.791 ms` |

- **Bit-Determinism Proof (25-row replay):** `bit_deterministic_match = true` (`prediction_sha256: eee75f92b512bb87e0761072f96a0d6fb0af8cebdc39e4463972320b8bfdbb45`).
- **Inter-Annotator Agreement Note (Step 9.2):** Mode is honestly recorded as **`PENDING_HUMAN_ANNOTATOR_B_WITH_MODEL_REFERENCE`** (`human_annotator_b_populated: false`) in [e9_step92_iaa_report.json](results/tables/e9_step92_iaa_report.json) — no synthetic human annotator was fabricated. Model-vs-Primary reference agreement yields Gatekeeper `κ = 0.8533`, 3-Department `κ = 0.8750` (Bowker `p = 0.5433`), and Priority `QWK = 0.5145` (`Gwet AC2 = 0.7382`). A blind PII-masked template ([annotator_b_blind_template.csv](data/processed/dual_annotation/annotator_b_blind_template.csv)) and validator CLI are ready for a real second human annotator.

### Table B — External Literature Baselines vs Frozen `ComplaintPulse_Full_CRS`

All four baselines fit strictly in-memory on masked/cleaned [train.csv](data/splits/train.csv) (`1,400` total / `1,050` IT rows, `seed = 42`, zero writes to `results/models/`). Holm-Bonferroni `p_holm` adjusts jointly across all 8 contrasts.

| Split | System | Accuracy [95% CI] | Macro-F1 [95% CI] | $\Delta$ Macro-F1 (CP − Base) | `p_holm` | p50 (ms) |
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

### Table C — Offline CPU Footprint & 100k-Ticket/Month Analytical TCO

| System (`100,000` emails/mo; `500` in + `250` out tokens) | Disk Footprint | Monthly API Cost | External PII Egress | p50 Latency | Deterministic |
|---|---:|---:|---:|---:|---|
| **ComplaintPulse (Local Offline CPU)** | **0.3758 MB** (`11/11` artifacts) | **$0.00 / mo** | **0 emails (Air-Gapped)** | **17.436 ms** | Yes |
| Generic Cloud LLM Mini Tier* (`$0.15/$0.60` per 1M) | Cloud-hosted | `$22.50 / mo` | `100,000` emails | `400–1200 ms` | No |
| Generic Cloud LLM Frontier Tier* (`$2.50/$10.00` per 1M) | Cloud-hosted | `$375.00 / mo` | `100,000` emails | `800–2500 ms` | No |

*\*Marked `analytical_estimate: true` inside [e9_step93_baselines_slices_report.json](results/tables/e9_step93_baselines_slices_report.json).*

### Table D — Sealed Head-to-Head Locked-Test Upgrade (`v1.0.0` vs `B4_TFIDF_LinearSVC` vs `v2.1`)

One-shot strictly read-only comparison from [e11_v2_vs_v1_locked_test_report.json](results/tables/e11_v2_vs_v1_locked_test_report.json) (`seals_pre = seals_post = true`; `11/11` v1 + `4/4` v2.1 + `3/3` locked-test `0o444` intact). Booktabs export: [e11_v2_vs_v1_locked_test_table.tex](results/tables/e11_v2_vs_v1_locked_test_table.tex).

| Split | Metric | `B4_TFIDF_LinearSVC` | Frozen `v1.0.0` | Frozen `v2.1` | Key Delta / Safety Proof |
|---|---|---:|---:|---:|---|
| `pii_final_100` | Recall / F1 / Leaks | --- | `100.00%` / `99.74%` / `0` | **`100.00%` / `99.74%` / `0`** | `0` diag FPs (`p50 = 0.0679 ms`) |
| Balanced (`300`) | Gatekeeper Macro-F1 / ECE | --- | `86.82%` / `0.1833` | **`86.25%` / `0.0257`** | `-86.0%` ECE; 3-way **100.00%** IT catch (`14.67%` FPR) |
| Balanced (`225` IT) | CRS Acc / Macro-F1 / ECE | `75.56%` / `75.79%` / `0.0837` | `81.78%` / `81.83%` / `0.1202` | **`83.56%` / `83.72%` / `0.0807`** | `+7.93 pp` vs `B4` (**`p_holm = 0.0016`**); `AUTO_ROUTED` **`96.08%`** |
| Balanced (`42` OOD) | Zero-Day AUROC / Total Catch | Unseen Acc `30.95%` | Unseen Acc `69.05%` | **AUROC `0.8776` / `97.62%` (`41/42`)** | Known Acc **`89.07%`**; Gate-1 Unseen **`90.48%`** |
| Skewed (`500`) | Gatekeeper Macro-F1 / ECE | --- | `84.38%` / `0.1565` | **`86.00%` / `0.0543`** | `-65.3%` ECE; 3-way **100.00%** IT catch (`13.09%` FPR) |
| Skewed (`225` IT) | CRS Acc / Macro-F1 / ECE | `88.00%` / `86.72%` / `0.0838` | `89.78%` / `88.99%` / `0.1369` | **`90.22%` / `89.68%` / `0.0460`** | **`AUTO_ROUTED` `99.18%`** @ `54.22%` cov (`AURC = 0.0146`) |
| Bal / Skw Priority | Under-Triage / `P1` Rec / Cost | --- | `13.89%`/`16.13%` · `55.56%`/`74.19%` · `1.671`/`1.700` | **`11.11%`/`3.23%`** · `27.78%`/`51.61%` · `1.767`/`1.838` | `5×` lower Skw under-triage; higher `v1` `P1` recall |
| Both (`450` IT) | SOP-RAG Leaks / Citations | --- | `0/450` leaks | **`0/450` leaks · `672/672` (`100.00%`)** | `0` `auto_send`; **`1.0000` LexRank** faithfulness |

### Visual Evidence (Local 300-DPI Figures)

![Head-to-Head Locked-Test Evaluation: Frozen v1.0.0 vs B4_TFIDF_LinearSVC vs Frozen v2.1](results/figures/e11_v2_vs_v1_locked_test_head_to_head.png)

![Locked-Test Confusion Matrices, 3-Way CRS Ablation and PII Shield](results/figures/e9_locked_test_confusion_and_ablation.png)

![External Baselines, 4-Axis Slice Robustness and Offline CPU TCO](results/figures/e9_step93_baselines_slices_and_tco.png)

![Phase 8 Chaos Drills, Atomic Races and 120-Payload API Fuzzer](results/figures/e8_chaos_8drill_and_fuzzer120_val.png)

---

## Production Reliability, Chaos & AppSec Scorecard (Phase 7 + Phase 8)

| Gate | Verified Outcome | Key Measured Evidence |
|---|---|---|
| 3-Phase 50-VU Live-TCP Load | **16 / 16 SLOs PASS** | Peak 50-VU `36.33 req/s` · `0` HTTP 5xx · `0` SQLite locks · `0` cross-dept RBAC leaks (`30×403` verified) |
| 500-Email 10-Wave Soak | **PASS** | `36.99 emails/s` · heap slope `+0.1234 MB/100` · WAL `4120.03 KB → 4.05 KB` · `0` orphan drafts · `0` pool/thread leaks |
| 8-Scenario Chaos Fault Matrix | **8 / 8 PASS** | `50-VU` VPN stampede → **`1` MiniLM encode / `49` avoided / `1` DB row** · uncheckpointed WAL restart → `10/10` tickets survived, revoked JWT `401` |
| 3 × 10-Way Atomic Races | **3 / 3 PASS** | Draft approval `{200: 1, 409: 9}` · Idempotency intake `{200: 10}` (`1` DB row) · Governance mutex `{200: 6, 409: 4}` |
| 120-Payload 12-Class API Fuzzer | **120 / 120 PASS** | `0` HTTP 5xx · `0` tracebacks · `0` raw canary PII · `322/322` active-attack collateral OK (`p95 = 79.047 ms`) · `4` real security bugs caught & patched |
| OWASP & SPA Pentest Seal | **PASS** | `29/29` unauth `401` · `14/14` admin `403` · `28/28` frontend-backend contract sync · path traversal/symlink `404` · Host `400` · `0` CDN URLs |

---

## Honest Engineering Tradeoffs & Known Boundaries

- **Open-Set vs In-Distribution Routing:** On `test_balanced.csv` (with `42` zero-day unseen sub-issues), frozen `ComplaintPulse_Full_CRS` (`81.83%`) outperforms all 4 external baselines (`+2.29 pp` over `B4_TFIDF_LinearSVC`). On `test_skewed.csv` (`100%` known in-distribution tickets), `B4_TFIDF_LinearSVC` (`90.70%`) edges forced-coverage `Full CRS` (`88.99%`, non-significant `p_holm = 0.8816`); in production, ComplaintPulse trades that `1.71 pp` forced-coverage gap for `95.38%` `AUTO_ROUTED` precision, zero-day deferral, SLA escalation, and grounded SOP governance.
- **Un-tuned Operating-Point Shifts & `v2.1` Priority Tradeoff (Preserved Honestly):** On `test_balanced.csv`, `v1.0.0` `Priority P1 Recall` shifted from `73.53%` (val) to `55.56%` (`74.19%` on `test_skewed.csv`). In `v2.1`, the 3-head ordinal engine cuts critical under-triage (`11.11%` Bal, **`3.23%`** Skw — a `5×` drop!) and lifts Within-1-Tier (`88.44%` / `84.44%`), while `v1.0.0` keeps higher `P1` recall and slightly lower expected SLA cost (`ΔCost = +0.0956` Bal / `+0.1378` Skw, both 95% CIs straddling `0`). Shipping both engines behind `--engine v1|v2` preserves full operator transparency.
- **20 KB Neural Intake Tokenization:** Direct `core/cleaner.py` + `core/pii_masker.py` complete all ten `20 KB` ReDoS bombs in `50.316 ms` max (`0.31–20.27 ms` standalone). Full neural-net `POST /api/v1/intake/email` on repeated-token `20 KB` bombs reaches `1104.111 ms` max because WordPiece tokenizes ~12k tokens before MiniLM truncates to 256 tokens (documented future optimization for frozen `core/embedder.py`).
- **Human-in-the-Loop & Single-Node Scope:** Outbound email (`SMTP`/`IMAP`) is permanently disabled—every draft requires explicit human approval (`officer_approved = 0` at creation). Persistence uses single-node SQLite WAL; multi-node active-active deployments would require migrating the storage adapter to a clustered RDBMS.

---

## 1-Command Quickstart & Verification (Windows PowerShell)

### Boot & Pre-Flight (`scripts/run_complaint_pulse.py`)

```powershell
# 1. Offline, manifest (11/11 v1 + 4/4 v2.1), and frontend/dist pre-flight checks
.venv\Scripts\python.exe scripts/run_complaint_pulse.py --check-only --engine v2

# 2. Ephemeral hardened live-TCP smoke test (v2.1 default or --engine v1 legacy)
.venv\Scripts\python.exe scripts/run_complaint_pulse.py --smoke-test --hardened --engine v2
.venv\Scripts\python.exe scripts/run_complaint_pulse.py --smoke-test --hardened --engine v1

# 3. Single-origin local demo server (http://127.0.0.1:8000, docs + demo burst replay enabled)
.venv\Scripts\python.exe scripts/run_complaint_pulse.py --engine v2 --host 127.0.0.1 --port 8000

# 4. Hardened server mode (disables /docs, demo replay, and live retrain promotion)
.venv\Scripts\python.exe scripts/run_complaint_pulse.py --hardened --engine v2 --host 127.0.0.1 --port 8000
```

Supported launcher flags verified directly from [scripts/run_complaint_pulse.py](scripts/run_complaint_pulse.py): `--host`, `--port`, `--db-path`, `--log-path`, `--hardened`, `--build-frontend`, `--check-only`, `--smoke-test`, `--engine`.

### Verification & Dual-Annotation Commands

```powershell
# Full single-pass Python test suite (935 tests)
.venv\Scripts\python.exe -m pytest -v

# Frontend TypeScript check, Vitest suite (42 tests), and offline production build
$env:PATH = "C:\Program Files\nodejs;" + $env:PATH
cd frontend; npm.cmd run typecheck; npm.cmd test; npm.cmd run build; cd ..

# 6-check anti-leakage & locked-test SHA-256 audit
.venv\Scripts\python.exe scripts/check_leakage.py

# 14-gate dual-engine offline release auditor
.venv\Scripts\python.exe scripts/verify_release_ready.py

# Validate a completed human Annotator B CSV (exits 0 valid, 2 invalid)
.venv\Scripts\python.exe experiments/exp_e9_step92_dual_annotation_kappa.py --validate-annotator-b path\to\annotator_b.csv

# Re-run Step 9.2 Psychometrics & IAA Engine with real human Annotator B CSV
.venv\Scripts\python.exe experiments/exp_e9_step92_dual_annotation_kappa.py --annotator-b path\to\annotator_b.csv
```

### Local Nexora 4-Role Access Matrix

| Username | Role | Department Scope | Permitted Capabilities |
|---|---|---|---|
| `acc_officer` | `ROLE_IT_ACCESS` | `IT_ACCESS` only | Own queue, ticket detail, HITL draft decision, override, resolve, spikes & summary (`403` on others) |
| `net_officer` | `ROLE_NETWORK` | `NETWORK` only | Own queue, ticket detail, HITL draft decision, override, resolve, spikes & summary (`403` on others) |
| `app_officer` | `ROLE_APPLICATION` | `APPLICATION` only | Own queue, ticket detail, HITL draft decision, override, resolve, spikes & summary (`403` on others) |
| `triage_admin` | `ROLE_TRIAGE_ADMIN` | `ALL` departments | Intake, cross-dept filter, metrics, drift, retrain, atomic rollback, DLQ, logs, keyset audit, demo replay |

*(Local dev passwords are configured via `CP_ACC_OFFICER_PASSWORD`, `CP_NET_OFFICER_PASSWORD`, `CP_APP_OFFICER_PASSWORD`, and `CP_TRIAGE_ADMIN_PASSWORD` environment variables; `--hardened` fails closed unless every variable is set, `>= 12` chars, and distinct from local dev defaults; see [api/auth.py](api/auth.py) and pinned [requirements-lock.txt](requirements-lock.txt).)*

---

## Repository Map & Reproducibility Index

```text
core/          Frozen v1.0.0 ML/NLP/MLOps engines + isolated core/v2/ Deep NLP/RAG stack
               (preprocess, gatekeeper, cluster_router, priority, sop_rag, pipeline)
api/           Hardened FastAPI core (config, auth, schemas, middleware, state, app, v2_adapter) + routers/
frontend/      Decoupled offline React 18 + TypeScript + Tailwind SPA (dist/ zero-CDN build, 76.02 KB gz JS+CSS)
scripts/       Launcher (run_complaint_pulse.py --engine v1|v2), check_leakage.py, verify_release_ready.py
experiments/   Reproducible E1–E11 evaluation, load/soak, chaos, fuzzer, IAA, baseline & v2 runners
tests/         935 non-mocked Python pytest tests across Phases 1–11
results/       Frozen v1 (11/11) & v2.1 (4/4) manifests, JSON/CSV/MD reports, 4 LaTeX tables & 31 300-DPI PNGs
data/          SQLite WAL schema/DB, 30-SOP KB v2, splits, blind dual-annotation & read-only locked_test/
```

### Key Documentation & Thesis Exports

- **Architecture & Threat Model:** [docs/ARCHITECTURE_AND_SECURITY.md](docs/ARCHITECTURE_AND_SECURITY.md)
- **Phase Contracts:** [PHASE7_CONTRACT.md](docs/PHASE7_CONTRACT.md) · [PHASE8_CONTRACT.md](docs/PHASE8_CONTRACT.md) · [PHASE9_CONTRACT.md](docs/PHASE9_CONTRACT.md) · [PHASE10_CONTRACT.md](docs/PHASE10_CONTRACT.md)
- **Human Annotation Protocol & v2 SOP KB:** [docs/annotation_guidelines.md](docs/annotation_guidelines.md) · [docs/PROVENANCE.md](docs/PROVENANCE.md) · [nexora_sop_kb_v2.json](data/sops/nexora_sop_kb_v2.json)
- **Booktabs LaTeX Chapter 4 Tables (`4/4`):** [e9_thesis_chapter4_tables.tex](results/tables/e9_thesis_chapter4_tables.tex) · [e9_step92_iaa_table.tex](results/tables/e9_step92_iaa_table.tex) · [e9_step93_baselines_table.tex](results/tables/e9_step93_baselines_table.tex) · [e11_v2_vs_v1_locked_test_table.tex](results/tables/e11_v2_vs_v1_locked_test_table.tex)
- **Additional Phase 9 & 11 Figures:** [e9_val_vs_locked_test_generalization.png](results/figures/e9_val_vs_locked_test_generalization.png) · [e9_locked_test_calibration_and_risk_coverage.png](results/figures/e9_locked_test_calibration_and_risk_coverage.png) · [e9_step92_iaa_kappa_and_ceiling.png](results/figures/e9_step92_iaa_kappa_and_ceiling.png) · [e10_v2_vs_v1_val_upgrade.png](results/figures/e10_v2_vs_v1_val_upgrade.png)
- **Thesis Chapter 4 & Viva Defense Kit:** [THESIS_CHAPTER4_FINAL_RESULTS.md](docs/THESIS_CHAPTER4_FINAL_RESULTS.md) · [VIVA_5MIN_DEMO_AND_QA.md](docs/VIVA_5MIN_DEMO_AND_QA.md)
- **Release Seal & Changelog (`v2.0.0`):** [CHANGELOG.md](CHANGELOG.md) · [verify_release_ready.py](scripts/verify_release_ready.py) · [phase10_release_manifest.json](results/tables/phase10_release_manifest.json) · [phase10_release_summary.md](results/tables/phase10_release_summary.md) · [test_phase10_release_readiness.py](tests/test_phase10_release_readiness.py) · [test_phase10_audit_pass2_fixes.py](tests/test_phase10_audit_pass2_fixes.py)

---

## Deployment & Operations (v4.0.1)

### Local Windows Dual-Portal Demo (Zero-Docker)
Launches Complaint Pulse (`:8000`) and NexoraMail (`:8080`), rebuilds `frontend/dist` only if sources changed, and waits for both `/health` probes:
```powershell
powershell -ExecutionPolicy Bypass -File scripts/start_all.ps1
```

### Hardened Docker Compose + Nginx Edge Proxy (Linux / GitHub Codespaces)
Runs non-root (`UID/GID 10001`), CPU-only PyTorch (`--index-url https://download.pytorch.org/whl/cpu`), build-time baked `all-MiniLM-L6-v2` weights (offline-boot safe), `init: true`, `stop_grace_period: 25s`, `no-new-privileges:true`, `cap_drop: [ALL]`, JSON log rotation (`10m x 3`), internal-only backends (`expose:` only — zero Nginx bypass), persistent SQLite & HuggingFace cache volumes (`cp_data`, `hf_model_cache`), and Nginx edge rate limits (`:80` -> Complaint Pulse, `:8080` -> NexoraMail, `/healthz` -> `200 ok`). Verified live on `ubuntu-latest` by the `docker-boot-e2e` job in [.github/workflows/ci.yml](.github/workflows/ci.yml). Copy `.env.example` to `.env` if customizing public ports or allowlists:
```bash
docker compose up -d --build --wait
bash scripts/verify_docker_stack.sh
```

### Online SQLite Backup, HMAC Verifier & Rolling Retention (`keep=7`)
Safely snapshots the WAL-active database via SQLite's Online Backup API into `data/.backups/cp_backup_<timestamp>.db`, verifies `PRAGMA integrity_check == ok`, `PRAGMA foreign_key_check == 0`, zero plaintext `@` emails, active immutability triggers, and intact HMAC-SHA256 audit chain, and automatically retains the latest 7 snapshots:
```powershell
.venv\Scripts\python.exe scripts/backup_and_verify.py
```

### Fast Zero-Model DevSecOps CI Gate (`<5s`)
Runs offline unit checks for zero-ML `crypto_vault` import isolation, AES-256-GCM+AAD + key rotation, Circuit Breaker (`4xx`/`5xx`), zero-PII TTL cache invalidation, SSRF/BiDi/magic-byte/CSV firewalls, NexoraMail ASGI health, untracked secret verification, and tracked-source secret scanning (mirrored in [.github/workflows/ci.yml](.github/workflows/ci.yml)):
```powershell
.venv\Scripts\python.exe scripts/verify_ci_unit_security.py
```
