# Experiment E5: Spherical K-Means++ Clustering & Novelty Gate (val)

## Dataset Hygiene & Split Counts
- Train IT rows: `1050` (excluded NON_IT: `350`)
- Eval Known IT rows: `183`
- Eval Unseen IT rows: `42`
- Eval excluded NON_IT rows: `75`
- Selected K*: `6` | `tau_nov`: `0.4100` (`TUNED_ON_VAL`)

## K-Sweep Stability Summary (Train-Only Multi-Seed)
| K | Cosine Silhouette | Cross-Seed ARI | Min Size (worst) | Davies-Bouldin | NMI | Purity |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 0.1704 | 0.9556 | 122 | 3.0291 | 0.2945 | 0.7090 |
| 9 | 0.1668 | 0.7925 | 37 | 3.2033 | 0.2813 | 0.7128 |
| 12 | 0.1524 | 0.7032 | 22 | 3.2842 | 0.2778 | 0.7265 |
| 15 | 0.1282 | 0.6636 | 18 | 3.2098 | 0.2774 | 0.7507 |
| 18 | 0.1196 | 0.5833 | 18 | 3.3180 | 0.2801 | 0.7712 |
| 21 | 0.1175 | 0.6034 | 4 | 3.1903 | 0.2795 | 0.7726 |
| 24 | 0.1026 | 0.5750 | 13 | 3.1859 | 0.2727 | 0.7697 |

## Validated Cluster Catalog Summary
| idx | label_name | dom_dept | count | prior | purity | S(IT_ACCESS) | S(NETWORK) | S(APPLICATION) |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | IT_ACCESS :: security / medical / data | `IT_ACCESS` | 162 | 0.1543 | 0.6914 | 0.6848 | 0.2545 | 0.0606 |
| 1 | IT_ACCESS :: reset / expire / change | `IT_ACCESS` | 157 | 0.1495 | 0.9427 | 0.9313 | 0.0063 | 0.0625 |
| 2 | NETWORK :: network / issues / connect | `NETWORK` | 195 | 0.1857 | 0.8923 | 0.0303 | 0.8838 | 0.0859 |
| 3 | APPLICATION :: hello / regards / thank | `APPLICATION` | 231 | 0.2200 | 0.5714 | 0.1239 | 0.3077 | 0.5684 |
| 4 | APPLICATION :: analytics / data / issue | `APPLICATION` | 183 | 0.1743 | 0.6721 | 0.0430 | 0.2903 | 0.6667 |
| 5 | APPLICATION :: login / note / logged | `APPLICATION` | 122 | 0.1162 | 0.5000 | 0.4080 | 0.0960 | 0.4960 |

## Novelty Evaluation & Stratified 95% Bootstrap CIs
- TP (Unseen Detected): `7` | FN (Missed): `35` | FP (Known Rejected): `16` | TN (Known Retained): `167`
- AUROC: `0.6808` | PR-AUC: `0.2841` | Mean Gap: `0.0853`

| Metric | Point Estimate | 95% CI Lower | 95% CI Upper | N Bootstrap |
| :--- | ---: | ---: | ---: | ---: |
| `novelty_f1` | 0.2154 | 0.0923 | 0.3430 | 1000 |
| `unseen_recall` | 0.1667 | 0.0714 | 0.2857 | 1000 |
| `unseen_precision` | 0.3043 | 0.1379 | 0.4762 | 1000 |
| `known_false_reject_rate` | 0.0874 | 0.0492 | 0.1311 | 1000 |
| `novelty_auroc` | 0.6808 | 0.6039 | 0.7571 | 1000 |

## False-Reject Cap Sensitivity Table (5% / 10% / 15%)
| Max Reject Cap | tau_nov | Fallback | Novelty F1 | Precision | Unseen Recall | Known FRR |
| ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| 0.05 | 0.3600 | `False` | 0.1786 | 0.3571 | 0.1190 | 0.0492 |
| 0.10 | 0.4100 | `False` | 0.2154 | 0.3043 | 0.1667 | 0.0874 |
| 0.15 | 0.4400 | `False` | 0.2564 | 0.2778 | 0.2381 | 0.1421 |

## Per-Sub-Issue Unseen Recall
| sub_issue_id | n_samples | n_detected | unseen_recall | mean_max_sim |
| :--- | ---: | ---: | ---: | ---: |
| `UNSEEN_VAL_BIOMETRIC_SMARTCARD` | 14 | 0 | 0.0000 | 0.5489 |
| `UNSEEN_VAL_BI_ANALYTICS_ETL` | 14 | 5 | 0.3571 | 0.4530 |
| `UNSEEN_VAL_VOIP_CONFERENCE_AV` | 14 | 2 | 0.1429 | 0.5165 |

## Production DB Contract (`model_versions`)
- `clustering_k`: `6`
- `tau_novelty`: `0.41`
- `clusterer_artifact_path`: `results\models\e5_clusterer.joblib`
- `novelty_artifact_path`: `results\models\e5_novelty_gate.json`
