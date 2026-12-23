# Phase 9, Step 9.3 — External Baselines, Per-Slice Robustness & Offline TCO Summary

- **Generated UTC:** `2026-12-23T09:10:17.185868+00:00`
- **Train Rows (In-Memory Baselines Only):** `1400` total / `1050` IT
- **Frozen Manifest Match (Pre/Post):** `11/11` / `11/11`
- **Locked Manifest Match (Pre/Post):** `True` / `True`

## External Baselines vs Frozen ComplaintPulse

| Split | System | Accuracy [95% CI] | Macro-F1 [95% CI] | Δ Macro-F1 (CP − Base) | p_holm | p50 (ms) |
|---|---|---|---|---|---:|---:|
| Balanced | `B1_Rule_Only` | `59.56% [54.22, 65.33]` | `58.33% [51.54, 64.85]` | `+23.51 [+15.40, +31.50]` | 0.00000 | 0.76 |
| Balanced | `B2_TFIDF_ComplementNB` | `72.89% [66.67, 78.67]` | `72.86% [66.62, 78.64]` | `+8.97 [+3.71, +14.66]` | 0.01444 | 1.60 |
| Balanced | `B3_TFIDF_LogReg` | `76.44% [70.67, 81.78]` | `76.66% [70.98, 81.86]` | `+5.17 [-0.68, +10.98]` | 0.33421 | 0.47 |
| Balanced | `B4_TFIDF_LinearSVC` | `79.11% [73.33, 84.44]` | `79.55% [73.96, 84.67]` | `+2.29 [-3.42, +7.99]` | 0.88160 | 3.57 |
| Balanced | `ComplaintPulse_Full_CRS` | `81.78% [76.89, 86.67]` | `81.83% [76.76, 86.73]` | --- | --- | 15.05 |
| Skewed | `B1_Rule_Only` | `60.89% [56.00, 65.78]` | `56.19% [48.85, 62.95]` | `+32.80 [+25.69, +40.54]` | 0.00000 | 0.86 |
| Skewed | `B2_TFIDF_ComplementNB` | `79.56% [73.78, 84.89]` | `78.90% [73.04, 84.44]` | `+10.09 [+4.52, +15.93]` | 0.00364 | 1.66 |
| Skewed | `B3_TFIDF_LogReg` | `84.89% [80.00, 89.33]` | `84.12% [79.03, 88.91]` | `+4.87 [+0.32, +9.80]` | 0.20896 | 0.45 |
| Skewed | `B4_TFIDF_LinearSVC` | `91.11% [87.11, 94.67]` | `90.70% [86.57, 94.38]` | `-1.71 [-6.03, +2.68]` | 0.88160 | 3.60 |
| Skewed | `ComplaintPulse_Full_CRS` | `89.78% [85.77, 93.78]` | `88.99% [84.48, 93.17]` | --- | --- | 15.49 |
