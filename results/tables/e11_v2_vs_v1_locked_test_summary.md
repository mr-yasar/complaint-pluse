# Complaint Pulse — Step 11.2 One-Shot Sealed Locked-Test Evaluation (`v1.0.0` vs `B4_LinearSVC` vs `v2.1`)

- **Generated (UTC):** `2026-12-23T13:51:03.373763+00:00`
- **Pre/Post Seals Intact:** `pre=True`, `post=True`
- **Runtime (20-row replay):** `p50=21.953 ms`, `p95=33.480 ms`, `deterministic=True`

## 1. Privacy Shield (`pii_final_100.csv`, `100` emails / `190` entities)

| System | Micro Recall | Micro Precision | Micro F1 | Raw Leaks | Diag Token FPs | p50 ms |
|---|---:|---:|---:|---:|---:|---:|
| `v1.0.0` | 100.00% | 99.48% | 99.74% | 0 | 0 | 0.063 |
| **`v2.1`** | **100.00%** | **99.48%** | **99.74%** | **0** | **0** | **0.068** |

## 2. Gatekeeper (`test_balanced.csv` & `test_skewed.csv`)

| Split | System | Acc | Macro-F1 | IT Rec | Non-IT FPR | PR-AUC | ECE |
|---|---|---:|---:|---:|---:|---:|---:|
| `test_balanced` | `v1.0.0` | 91.00% | 86.82% | 98.22% | 30.67% | 0.9679 | 0.1833 |
| `test_balanced` | **`v2.1` (bin)** | **90.67%** | **86.25%** | **98.22%** | **32.00%** | **0.9748** | **0.0257** |
| `test_balanced` | `v2.1` (3-way) | — | — | `100.00%` catch | `14.67%` auto-pass | **0.9748** | **0.0257** |
| `test_skewed` | `v1.0.0` | 84.40% | 84.38% | 98.22% | 26.91% | 0.9534 | 0.1565 |
| `test_skewed` | **`v2.1` (bin)** | **86.00%** | **86.00%** | **96.00%** | **22.18%** | **0.9468** | **0.0543** |
| `test_skewed` | `v2.1` (3-way) | — | — | `100.00%` catch | `13.09%` auto-pass | **0.9468** | **0.0543** |

## 3. Department Routing, OOD & Known-vs-Unseen Slices

| Split | System | Acc | Macro-F1 (95% CI) | Brier | ECE | Log-Loss | p_holm vs v2.1 |
|---|---|---:|---:|---:|---:|---:|---:|
| `test_balanced` | `B4_LinearSVC` | 75.56% | 75.79% [69.9,81.0] | 0.2973 | 0.0837 | 0.5188 | 0.0016 |
| `test_balanced` | `v1.0.0 CRS` | 81.78% | 81.83% [76.8,86.8] | 0.2534 | 0.1202 | 0.4677 | 0.5235 |
| `test_balanced` | **`v2.1 CRS`** | **83.56%** | **83.72%** [78.6,88.4] | **0.2336** | **0.0807** | **0.3896** | ref |
| `test_skewed` | `B4_LinearSVC` | 88.00% | 86.72% [81.6,91.1] | 0.1903 | 0.0838 | 0.3576 | 0.8005 |
| `test_skewed` | `v1.0.0 CRS` | 89.78% | 88.99% [84.4,93.2] | 0.1804 | 0.1369 | 0.3750 | 1.0000 |
| `test_skewed` | **`v2.1 CRS`** | **90.22%** | **89.68%** [85.2,93.5] | **0.1338** | **0.0460** | **0.2528** | ref |

## 4. Priority (`v1.0.0` vs `v2.1`)

| Split | System | Exact | Macro-F1 | Within-1 | P1 Rec | QWK | Under-Triage | SLA Cost | Red. % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `test_balanced` | `v1.0.0` | 51.56% | 39.11% | 87.56% | 55.56% | 0.3734 | 13.89% | 1.6711 | 34.61% |
| `test_balanced` | `v2.1` | 49.78% | 39.28% | 88.44% | 27.78% | 0.3612 | 11.11% | 1.7667 | 30.87% |
| `test_skewed` | `v1.0.0` | 52.44% | 41.15% | 82.67% | 74.19% | 0.3794 | 16.13% | 1.7000 | 29.95% |
| `test_skewed` | `v2.1` | 44.00% | 35.77% | 84.44% | 51.61% | 0.3158 | 3.23% | 1.8378 | 24.27% |
