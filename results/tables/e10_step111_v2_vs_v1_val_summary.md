# Complaint Pulse v2.0.0 — Step 11.1 Deep NLP & SOP-RAG Validation Summary

- **Generated (UTC):** `2026-12-23T13:39:06.123317+00:00`
- **Protocol:** Strict 5-Fold Stratified OOF on `data/splits/train.csv` ONLY; single untouched evaluation on `data/splits/val.csv`; **ZERO access to `data/locked_test/`**.
- **CRS v2 Locked Weights:** `alpha=0.6`, **`beta=0.2` (>=0.15)**, `gamma=0.2`, `tau_s=0.18`, `T_crs=0.4835`.

## Gatekeeper (Untouched `val.csv`)

| System | Accuracy | Macro-F1 | IT Recall | Non-IT FPR | PR-AUC | ECE (10-bin) |
|---|---:|---:|---:|---:|---:|---:|
| `v1.0.0` | 85.33% | 81.54% | 87.11% | 20.00% | 0.9630 | 0.1033 |
| **`v2.1` Binary (`tau_f1=0.650`)** | **86.33%** | **82.32%** | **89.33%** | **22.67%** | **0.9708** | **0.0409** |
| `v2.1` 3-Way (`[0.215, 0.790]`) | — | — | `95.56%` catch | `14.67%` auto-pass | **0.9708** | **0.0409** |

## 5-Way CRS v2 Ablation (Untouched `val.csv`, `n=225` IT)

| System | Accuracy | Macro-F1 | Brier | ECE (10-bin) | Log-Loss |
|---|---:|---:|---:|---:|---:|
| `v1.0.0 Full CRS` | 84.89% | 85.05% | 0.2317 | 0.1148 | 0.4405 |
| `Cluster_Only` | 64.89% | 64.04% | 0.4605 | 0.1490 | 0.8012 |
| `TFIDF_LinearSVC` | 84.00% | 84.00% | 0.2511 | 0.0872 | 0.4830 |
| `Classifier_Only` | 84.89% | 84.97% | 0.2294 | 0.0504 | 0.4500 |
| `CRS_v2_beta0` | 85.33% | 85.46% | 0.2298 | 0.0786 | 0.4151 |
| `Full_CRS_v2` | 85.33% | 85.46% | 0.2126 | 0.0829 | 0.3657 |

- **Selective Routing & Zero-Day OOD (`Full CRS v2.1`):** `AUTO_ROUTED` Acc **`99.02%`** @ `45.33%` coverage · `AURC=0.0304` · **OOD AUROC=`0.7598`** · **Gate-1 Unseen=`59.52%`** · **Total Unseen Catch=`88.10%`**.

## Ordinal Priority (`val.csv`, `n=225` IT)

| System | Exact Acc | Within-1-Tier | P1 Recall | QWK | Critical Under-Triage | Expected SLA Cost | SLA Red. % |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v1.0.0` | 56.44% | 90.67% | 73.53% | 0.4705 | 2.94% | 1.4222 | 39.96% |
| **`v2.0.0`** | **55.11%** | **87.56%** | **64.71%** | **0.4105** | **5.88%** | **1.5000** | **36.68%** |

## 3-Stage Hybrid SOP-RAG v2 Scorecard (`36`-Query Benchmark)

- **KB Composition:** `24` ACTIVE + `6` lifecycle decoys (`tau_sop=0.02791`)
- **Recall@1:** `100.00%` · **Recall@3:** `100.00%` · **MRR@3:** `1.0000`
- **Abstention Precision / Recall:** `100.00%` / `100.00%`
- **Illegal Leaks:** `0/36` (`0.00%`) · **Citation Precision:** `100.00%` · **Retrieval p50:** `0.119 ms`
