# v5.1 Phase 3 — Blind N=805 Conformal Audit & N=200 4-Way ERASER Ablation

- **Locked Test:** `data/locked_test_v3_6dept.jsonl` (`SHA-256: 42713953aeb74a5a...`, `SEED=42`)
- **Active Method:** `MONDRIAN_LAC` (`T* = 0.125918`, `Zero-Torch: True`)

## Part A — 3-Way Conformal Audit (`N = 805`, `ε = 0.05`)

| Method | Overall Cov | Worst-Class Cov | CovGap | SSCV | Avg Size | Empty % | Singleton Acc |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MARGINAL_APS | 0.9988 | 0.9922 | 0.0487 | 0.0500 | 3.5031 | 11.93% | 1.0000 |
| MONDRIAN_LAC | 0.9503 | 0.9219 | 0.0145 | 0.0873 | 1.0882 | 0.00% | 0.9570 |
| MONDRIAN_RAPS | 0.9689 | 0.9141 | 0.0303 | 0.1100 | 1.1764 | 7.08% | 0.9753 |

## Part B — 4-Way ERASER Faithfulness Ablation (`N = 200` Stratified)

| Method | COMP AOPC ↑ | SUFF AOPC ↓ | DFFOT ↓ |
| :--- | ---: | ---: | ---: |
| X0 Random-Span | 0.0585 | 0.5152 | 0.5200 |
| X1 Lexical-Only | 0.0739 | 0.4247 | 0.4200 |
| X2 Single-Span LOSO | 0.2626 | 0.0911 | 0.1150 |
| **X3 Antithetic Full-CRS Shapley** | **0.2894** | **0.0850** | **0.0950** |

- **Shapley Efficiency Residual:** `0.00e+00` | **P/S/R Conservation Residual:** `0.00e+00`
- **Collinear-Pair Recovery:** `5/5`
- **X3 Latency:** `p50=1062.97 ms`, `p95=3867.79 ms`
- **Gates Passed:** `9/10` — `{'conf_overall_ge_0945': True, 'conf_worst_class_ge_090': True, 'conf_empty_0': True, 'conf_avg_sz_le_165': True, 'conf_singleton_acc_ge_096': False, 'x3_comp_gt_x0': True, 'x3_suff_lt_x0': True, 'x3_eff_res_lt_1e4': True, 'x3_comp_res_lt_1e4': True, 'zero_torch_loaded': True}`
