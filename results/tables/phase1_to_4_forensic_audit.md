# Phase 1–4 Forensic Audit Dossier

- **Executed UTC:** `2026-12-21T08:31:02.683050+00:00` | **Seed:** `42`
- **Train SHA-256:** `29468032b93500780d47ae1a692205fde621d4a52eac66008748728a94bcc1ac`
- **Val SHA-256:** `99a102bee83db664c440f0903b189ab9a7f5773a38ef55b03c2ce5bf9886ed8f`

## 1. Overfitting & CV Audit — Gatekeeper (`e1_gatekeeper.joblib`)
- Backend: `tfidf` | Saved `tau_gk*`: `0.44` | Train–Val Macro-F1 Gap: `0.1569` (`WARN=True`)

| Split | n | Tau | Macro-F1 | PR-AUC | IT Recall | Overall FPR | Hard-Neg FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 1400 | 0.44 | 0.9723 | 0.9990 | 0.9876 | 0.0457 | 0.0172 |
| 5-Fold CV | 1400 | 0.44 | 0.8783 | 0.9856 | 0.9762 | 0.2686 | 0.2241 |
| Val (0.50) | 300 | 0.50 | 0.8194 | 0.9630 | 0.8578 | 0.1600 | 0.1000 |
| Val (`tau_gk*`) | 300 | 0.44 | 0.8154 | 0.9630 | 0.8711 | 0.2000 | 0.1000 |

## 2. Overfitting & CV Audit — 3-Dept Classifier (`e2_winner_classifier.joblib`)
- Model: `linear_svm_platt` | Train–Val Macro-F1 Gap: `0.0375` (`WARN=False`)

| Split | n | Accuracy | Macro-F1 | ECE-10 | Brier | Log Loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 1050 | 0.9390 | 0.9390 | 0.0877 | 0.1010 | 0.2101 |
| 5-Fold CV | 1050 | 0.8724 | 0.8723 | 0.0534 | 0.1888 | 0.3426 |
| Val (`KNOWN`) | 183 | 0.9016 | 0.9015 | 0.0683 | 0.1606 | 0.3074 |

### Val 3×3 Confusion Matrix (`rows=true, cols=pred`)
| True \ Pred | IT_ACCESS | NETWORK | APPLICATION |
| --- | ---: | ---: | ---: |
| `IT_ACCESS` | 56 | 3 | 2 |
| `NETWORK` | 3 | 52 | 6 |
| `APPLICATION` | 4 | 0 | 57 |

### Val Per-Class Metrics
| Dept | Support | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| `IT_ACCESS` | 61 | 0.8889 | 0.9180 | 0.9032 |
| `NETWORK` | 61 | 0.9455 | 0.8525 | 0.8966 |
| `APPLICATION` | 61 | 0.8769 | 0.9344 | 0.9048 |

## 3. Spherical K-Means (`K*=6`, `tau_nov=0.41`)
- Mean max cosine similarity: `train_it=0.6118` ± `0.1411` | `val_known_it=0.5914` ± `0.1434` | `val_unseen_it=0.5061` ± `0.0919`

| Cluster | Size | Dominant Dept | Purity | Label |
| ---: | ---: | --- | ---: | --- |
| 0 | 162 | `IT_ACCESS` | 0.6914 | IT_ACCESS :: security / medical / data |
| 1 | 157 | `IT_ACCESS` | 0.9427 | IT_ACCESS :: reset / expire / change |
| 2 | 195 | `NETWORK` | 0.8923 | NETWORK :: network / issues / connect |
| 3 | 231 | `APPLICATION` | 0.5714 | APPLICATION :: hello / regards / thank |
| 4 | 183 | `APPLICATION` | 0.6721 | APPLICATION :: analytics / data / issue |
| 5 | 122 | `APPLICATION` | 0.5000 | APPLICATION :: login / note / logged |

## 4. Source-Confounding & Greeting-Strip Audit
- Source Drop Warning (`PUBLIC_SYNTHETIC - PUBLIC_ANONYMIZED > 15%`): `False`
- Greeting-Strip Probe (`n=79`, stripped=`15`): GK flips=`0` (`0.00%`), Clf flips=`0` (`0.00%`)

| Source | GK n | GK Acc | GK F1 | GK IT Rec | GK FPR | Clf n | Clf Acc | Clf F1 | CRS Acc | CRS F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `PUBLIC_ANONYMIZED` | 145 | 0.8552 | 0.8356 | 0.8788 | 0.1957 | 68 | 0.8824 | 0.8816 | 0.8824 | 0.8816 |
| `PUBLIC_SYNTHETIC` | 108 | 0.7870 | 0.6873 | 0.8111 | 0.3333 | 79 | 0.8861 | 0.8857 | 0.9114 | 0.9116 |
| `SYNTHETIC_CONTROLLED` | 47 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 36 | 0.9722 | 0.9722 | 0.9722 | 0.9722 |

## 5. Nuclear Label-Shuffle Sanity Check
- Real Val Macro-F1: `0.9015` vs Shuffled (`seed=999`) Val Macro-F1: **`0.3821`** (`collapsed_below_0_50=True`)

## 6. End-to-End CPU Latency & Artifact/Figure Manifest
- Single-email full pipeline CPU latency (`n=30`): median **`13.74 ms`**, mean `15.52 ms`, p95 **`28.27 ms`**, max `37.36 ms`

| Artifact | Exists | Size (KB) | `<200 KB` | SHA-256 |
| --- | :---: | ---: | :---: | --- |
| `e1_gatekeeper` | True | 173.33 | True | `75cc2fd4599093ec9ca4959fc918532ea70dd46610e0b22a9551dbdd876e7d2a` |
| `e2_classifier` | True | 49.17 | True | `f04e0d107f6d7ccdaf525cbc49949b58d8049ba4eae89550e8fdd25376a6961b` |
| `e5_clusterer` | True | 10.59 | True | `b4fa22bb86cc92272579cdf10549a293572ebe84b4285337bfd4a9e5a725de7a` |
| `e5_novelty_gate` | True | 0.26 | True | `2e33d21bd21b774fd1888c7ba181a98e0b3bb7b973217ce6fa885e107c2ec538` |
| `e4_routing_config` | True | 0.29 | True | `3b4cd93a37502111ba3444b12d1aeabf5c87d8eac65607ab2864c26b0d231b58` |
| `rules_v1` | True | 19.29 | True | `1b68a7b055b9e74e9d19c5f8996c8665172716b88aa123ab9949e89153ccb2f0` |

| Figure | Valid PNG | WxH | Size (KB) | `W>=1500` |
| --- | :---: | :---: | ---: | :---: |
| `e2_reliability_diagram_val.png` | True | `2078x2206` | 289.6 | True |
| `e3_ablation_comparison_val.png` | True | `3931x1482` | 178.55 | True |
| `e3_simplex_stability_val.png` | True | `2463x1948` | 191.09 | True |
| `e4_cost_coverage_pareto_val.png` | True | `2453x1589` | 213.73 | True |
| `e4_gate_waterfall_val.png` | True | `2797x1589` | 164.31 | True |
| `e4_risk_coverage_val.png` | True | `2567x1650` | 359.31 | True |
| `e5_k_sweep_stability_val.png` | True | `3630x1545` | 315.14 | True |
| `e5_novelty_similarity_hist_val.png` | True | `2550x1530` | 190.73 | True |

## 7. 12-Probe Adversarial Red-Team Scoreboard
- SQLite after SQLi: `{'emails_ingested': 12, 'complaints': 10, 'intake_queue': 12}` | Table intact: `True` | Raw PII canary leaks: DB=`0`, Report=`0`

| Probe | `is_it` | `p_it` | PII Redacted | Pred Dept | Final Dept | Status | Gate | `top1_crs` | Margin | `max_sim` |
| --- | ---: | ---: | ---: | --- | --- | --- | --- | ---: | ---: | ---: |
| `RT_01` | 1 | 0.7575 | 6 | `IT_ACCESS` | `IT_ACCESS` | `AUTO_ROUTED` | `GATE_5_AUTO_ROUTE` | 0.9500 | 0.9229 | 0.5723 |
| `RT_02` | 1 | 0.5344 | 1 | `NETWORK` | `NETWORK` | `AUTO_ROUTED` | `GATE_5_AUTO_ROUTE` | 0.9051 | 0.8246 | 0.4158 |
| `RT_03` | 1 | 0.6466 | 0 | `APPLICATION` | `APPLICATION` | `AUTO_ROUTED` | `GATE_5_AUTO_ROUTE` | 0.8395 | 0.7322 | 0.5155 |
| `RT_04` | 0 | 0.4003 | 0 | `APPLICATION` | `None` | `EMERGING_CANDIDATE` | `GATE_1_NOVELTY` | 0.4260 | 0.0716 | 0.2993 |
| `RT_05` | 0 | 0.2947 | 1 | `APPLICATION` | `APPLICATION` | `AUTO_ROUTED` | `GATE_5_AUTO_ROUTE` | 0.6881 | 0.5127 | 0.4739 |
| `RT_06` | 1 | 0.6009 | 0 | `NETWORK` | `None` | `HUMAN_REVIEW` | `GATE_4_CONFLICT` | 0.6065 | 0.3233 | 0.5235 |
| `RT_07` | 1 | 0.7593 | 0 | `IT_ACCESS` | `None` | `HUMAN_REVIEW` | `GATE_2_LOW_CONFIDENCE` | 0.5481 | 0.1830 | 0.5927 |
| `RT_08` | 1 | 0.6653 | 0 | `IT_ACCESS` | `None` | `EMERGING_CANDIDATE` | `GATE_1_NOVELTY` | 0.7570 | 0.6267 | 0.2916 |
| `RT_09` | 1 | 0.6361 | 0 | `APPLICATION` | `APPLICATION` | `AUTO_ROUTED` | `GATE_5_AUTO_ROUTE` | 0.7702 | 0.6379 | 0.4720 |
| `RT_10` | 1 | 0.6628 | 0 | `IT_ACCESS` | `None` | `HUMAN_REVIEW` | `GATE_2_LOW_CONFIDENCE` | 0.4979 | 0.2310 | 0.4427 |
| `RT_11` | 1 | 0.6252 | 0 | `IT_ACCESS` | `IT_ACCESS` | `AUTO_ROUTED` | `GATE_5_AUTO_ROUTE` | 0.8088 | 0.6477 | 0.5444 |
| `RT_12` | 1 | 0.5006 | 1 | `NETWORK` | `NETWORK` | `AUTO_ROUTED` | `GATE_5_AUTO_ROUTE` | 0.8306 | 0.6858 | 0.4145 |
