# Complaint Pulse v4.1 — Publication-Grade Benchmark & Statistical Tables

- **Generated UTC:** `2026-12-27T12:02:00.598215+00:00`
- **Git Commit:** `bac9e3a8c3f2` | **Seed:** `42`
- **Train Split:** `6637` rows (`SHA-256: c8bb4ecf648505cd...`)
- **Locked Test Split:** `805` 100% real emails (`SHA-256: 42713953aeb74a5a...`, exact & normalized overlap = `0`)
- **OOF Temperature Scalar (`T*` fitted strictly on Train OOF):** `0.4832` (preserves exact `CRS` `argmax` 100%; raw uncalibrated `CRS` ECE = `0.1698`)

---

## Table 1 — 5-Model Head-to-Head Benchmark on Locked Real Test (`N = 805`)

| Model | Macro F1 (95% CI) | Weighted F1 | Accuracy | Global ECE ↓ | Classwise ECE ↓ | Brier ↓ | CPU p50 / p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| B1: Keyword / Regex | 0.5460 [0.5216, 0.5715] | 0.5435 | 0.5466 | 0.0570 | 0.0520 | 0.4664 | 0.83 / 2.68 |
| B2: TF-IDF + LogReg | 0.8893 [0.8651, 0.9093] | 0.8915 | 0.8919 | 0.1784 | 0.0613 | 0.1974 | 0.74 / 0.92 |
| B3: MiniLM Dense SVC | 0.8863 [0.8625, 0.9069] | 0.8879 | 0.8882 | 0.0370 | 0.0168 | 0.1669 | 13.75 / 28.39 |
| B4: Hybrid P(d)-Only | 0.9206 [0.9010, 0.9379] | 0.9215 | 0.9217 | 0.0284 | 0.0149 | 0.1194 | 15.76 / 31.06 |
| **B5: Proposed Full CRS** | 0.9231 [0.9040, 0.9395] | 0.9241 | 0.9242 | 0.0234 | 0.0125 | 0.1090 | 23.17 / 51.58 |

> **Live Pipeline Note:** Invoking `EnterpriseV3Engine.predict_department_and_sop("", text, bypass_ood=True)` end-to-end (with the 6-layer noisy-text normalizer active on clean benchmark text) achieves Macro F1 = `0.9209`, Accuracy = `0.9217` (`Δ = -0.0022`), while retaining `32/32` recovery on messy SMS/QWERTY/Tanglish production messages.

### Per-Department F1 Breakdown (`N = 805`)

| Model | IT_ACCESS | NETWORK | APPLICATION | SECURITY | PAYMENT | NON_IT |
|---|---:|---:|---:|---:|---:|---:|
| B1: Keyword / Regex | 0.4772 | 0.6984 | 0.4207 | 0.8854 | 0.7665 | 0.0276 |
| B2: TF-IDF + LogReg | 0.8711 | 0.8458 | 0.8211 | 0.9677 | 0.9462 | 0.8836 |
| B3: MiniLM Dense SVC | 0.8723 | 0.8684 | 0.8175 | 0.9399 | 0.9395 | 0.8803 |
| B4: Hybrid P(d)-Only | 0.8982 | 0.9145 | 0.8745 | 0.9541 | 0.9606 | 0.9220 |
| **B5: Proposed Full CRS** | 0.9046 | 0.9145 | 0.8765 | 0.9541 | 0.9677 | 0.9214 |

---

## Table 2 — Statistical Significance: Exact McNemar & Paired Stratified Bootstrap (`B5` vs Baselines)

| Comparison | ΔMacro F1 (95% Paired Bootstrap CI) | b (B5✓ Base✗) | c (B5✗ Base✓) | Test Method | Stat | Exact/Two-Sided p-value | Significant (p < 0.05) |
|---|---:|---:|---:|---|---:|---:|:---:|
| B5 vs B1: Keyword / Regex | +0.3772 [+0.3457, +0.4075] | 325 | 21 | `chi2_continuity_corrected` | 265.3439 | `1.17e-59` | YES |
| B5 vs B2: TF-IDF + LogReg | +0.0339 [+0.0161, +0.0523] | 40 | 14 | `chi2_continuity_corrected` | 11.5741 | `0.0007` | YES |
| B5 vs B3: MiniLM Dense SVC | +0.0368 [+0.0228, +0.0508] | 31 | 2 | `chi2_continuity_corrected` | 23.7576 | `1.09e-06` | YES |
| B5 vs B4: Hybrid P(d)-Only | +0.0025 [-0.0041, +0.0100] | 5 | 3 | `exact_binomial` | 3.0000 | `0.7266` | NO |

---

## Table 3 — Split Conformal Prediction (APS, Calibrated on Train OOF `N = 6,637`)

| Miscoverage ε | Target Coverage | Empirical Coverage (N=805) | Avg Set Size E[\|C(x)\|] | Singleton Auto-Route % | Singleton Accuracy % | Multi-Label Escalation % |
|---:|---:|---:|---:|---:|---:|---:|
| 0.10 | 90.0% | **96.52%** | 1.133 | 88.32% (711) | **97.19%** | 11.68% |
| 0.05 | 95.0% | **98.01%** | 1.250 | 81.86% (659) | **98.48%** | 18.14% |
| 0.02 | 98.0% | **98.88%** | 1.516 | 64.97% (523) | **99.62%** | 35.03% |

---

## Table 4 — Selective Risk–Coverage Sweep & AURC (`B5 Full CRS` vs `B4 P-Only`)

- **`B5 Full CRS` AURC:** `0.00840` (E-AURC: `0.00541`) vs **`B4 P-Only` AURC:** `0.00904` (E-AURC: `0.00585`)
- **Production Operating Gate (`conf >= 0.50` & `margin >= 0.08`):** Coverage = `92.05%`, Auto-Routed Accuracy = `96.36%`, Auto-Routed Macro F1 = `0.9622`, Review Rate = `7.95%`

| Threshold τ | Coverage % | Auto-Routed Accuracy % | Auto-Routed Macro F1 | Review Rate % |
|---:|---:|---:|---:|---:|
| 0.00 | 100.00% | 92.42% | 0.9231 | 0.00% |
| 0.40 | 99.50% | 92.63% | 0.9252 | 0.50% |
| 0.50 | 98.39% | 93.31% | 0.9318 | 1.61% |
| 0.55 | 97.52% | 93.76% | 0.9363 | 2.48% |
| 0.60 | 96.15% | 94.70% | 0.9461 | 3.85% |
| 0.65 | 95.03% | 95.29% | 0.9518 | 4.97% |
| 0.70 | 93.42% | 95.48% | 0.9536 | 6.58% |
| 0.75 | 91.93% | 96.35% | 0.9623 | 8.07% |
| 0.80 | 90.06% | 96.97% | 0.9683 | 9.94% |
| 0.85 | 87.08% | 97.57% | 0.9744 | 12.92% |
| 0.90 | 82.73% | 98.50% | 0.9836 | 17.27% |

---

## Table 5 — Top Confusion Pairs (`B5 Full CRS`, Total Errors = `61/805`)

| Rank | True Dept → Predicted Dept | Count | Share of Errors | Mean Calibrated Conf |
|---:|---|---:|---:|---:|
| 1 | `APPLICATION -> IT_ACCESS` | 9 | 14.8% | 0.8390 |
| 2 | `IT_ACCESS -> APPLICATION` | 6 | 9.8% | 0.6642 |
| 3 | `APPLICATION -> NON_IT` | 5 | 8.2% | 0.7119 |
| 4 | `NON_IT -> NETWORK` | 4 | 6.6% | 0.7326 |
| 5 | `NETWORK -> SECURITY` | 3 | 4.9% | 0.8187 |
| 6 | `SECURITY -> NETWORK` | 3 | 4.9% | 0.8118 |
| 7 | `NETWORK -> IT_ACCESS` | 3 | 4.9% | 0.8092 |
| 8 | `APPLICATION -> NETWORK` | 3 | 4.9% | 0.7032 |

---

## IEEE Two-Column LaTeX Export (`Table I` & `Table II`)

```latex
\begin{table*}[t]
\centering
\caption{Five-Model Head-to-Head Evaluation on the 100\% Real Locked Test Set ($N = 805$, 6 Enterprise Departments, CPU-Only).}
\label{tab:five_model_benchmark}
\begin{tabular}{lccccccc}
\toprule
\textbf{Model} & \textbf{Macro F1 (95\% CI)} & \textbf{W-F1} & \textbf{Acc.} & \textbf{ECE $\downarrow$} & \textbf{CW-ECE $\downarrow$} & \textbf{Brier $\downarrow$} & \textbf{p50 / p95 (ms)} \\
\midrule
B1: Keyword / Regex & 0.5460 [0.5216, 0.5715] & 0.5435 & 0.5466 & 0.0570 & 0.0520 & 0.4664 & 0.83 / 2.68 \\
B2: TF-IDF + LogReg & 0.8893 [0.8651, 0.9093] & 0.8915 & 0.8919 & 0.1784 & 0.0613 & 0.1974 & 0.74 / 0.92 \\
B3: MiniLM Dense SVC & 0.8863 [0.8625, 0.9069] & 0.8879 & 0.8882 & 0.0370 & 0.0168 & 0.1669 & 13.75 / 28.39 \\
B4: Hybrid $P(d)$-Only & 0.9206 [0.9010, 0.9379] & 0.9215 & 0.9217 & 0.0284 & 0.0149 & 0.1194 & 15.76 / 31.06 \\
\textbf{B5: Proposed Full CRS} & 0.9231 [0.9040, 0.9395] & 0.9241 & 0.9242 & 0.0234 & 0.0125 & 0.1090 & 23.17 / 51.58 \\
\bottomrule
\end{tabular}
\end{table*}

\begin{table}[t]
\centering
\caption{Split Conformal Prediction (APS) on Locked Test ($N = 805$, Calibrated Strictly on Train OOF $N = 6,637$).}
\label{tab:conformal_aps}
\begin{tabular}{ccccc}
\toprule
$\varepsilon$ & \textbf{Target} & \textbf{Emp. Cov.} & $\mathbb{E}[|C(x)|]$ & \textbf{Sing. Acc.} \\
\midrule
0.10 & 90\% & 96.52\% & 1.133 & 97.19\% \\
0.05 & 95\% & 98.01\% & 1.250 & 98.48\% \\
0.02 & 98\% & 98.88\% & 1.516 & 99.62\% \\
\bottomrule
\end{tabular}
\end{table}
```
