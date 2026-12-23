# Experiment E7 — Phase 6 Hardening Summary (`val`)

- **Winner Candidate:** `Regularized_TFIDF_CV` (`tau_star=0.45`)
- **Promoted:** `False` | **All Gates Passed:** `False` | **Rollback Dry-Run:** `False`
- **PII Overall:** Recall `1.0000` | Precision `0.9899` | Diag FPs `0/25` | ReDoS Max `1.56 ms`

## 5-Way Gatekeeper Tournament
| model_name | backend | tau_star | train_f1 | cv_f1 | val_f1 | train_val_gap | val_pr_auc | val_brier | val_ece_10 | it_recall | it_recall_ci95 | overall_fpr | hard_neg_fpr | gk_eoc_per_1000 | oob_eoc_gap | artifact_kb |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Legacy_TFIDF_Baseline | tfidf | 0.4400 | 0.9723 | 0.8891 | 0.8154 | 0.1569 | 0.9630 | 0.1317 | 0.1033 | 0.8711 | [0.820, 0.912] | 0.2000 | 0.1000 | 1030.0000 | 0.0000 | 173.3300 |
| Regularized_TFIDF_CV | tfidf | 0.4500 | 0.9399 | 0.8891 | 0.8216 | 0.1183 | 0.9627 | 0.1394 | 0.1117 | 0.8667 | [0.815, 0.908] | 0.1733 | 0.1000 | 1056.6700 | 13.8200 | 37.1100 |
| Regularized_MiniLM_CV | minilm | 0.4000 | 0.9109 | 0.8596 | 0.7848 | 0.1261 | 0.9642 | 0.1421 | 0.0676 | 0.8311 | [0.776, 0.878] | 0.2000 | 0.0500 | 1323.3300 | 51.5900 | 3.9000 |
| Convex_Hybrid_CV | hybrid_ensemble | 0.4700 | 0.9440 | 0.8946 | 0.8010 | 0.1430 | 0.9673 | 0.1336 | 0.0760 | 0.8400 | [0.785, 0.885] | 0.1733 | 0.1000 | 1256.6700 | 25.7000 | 40.7800 |
| Stacked_Hybrid_CV | stacked_hybrid | 0.5000 | 0.9417 | 0.8997 | 0.8085 | 0.1333 | 0.9699 | 0.1137 | 0.0808 | 0.8622 | [0.810, 0.904] | 0.2000 | 0.1000 | 1096.6700 | 43.8900 | 41.1200 |

## Paired Statistical Tests vs Legacy
| candidate | eoc_diff_vs_legacy | eoc_ci95_low | eoc_ci95_high | bootstrap_p_raw | mcnemar_p_raw | bootstrap_p_holm | mcnemar_p_holm |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Regularized_TFIDF_CV | 26.6700 | -76.6700 | 130.0000 | 0.8272 | 1.0000 | 1.0000 | 1.0000 |
| Regularized_MiniLM_CV | 293.3300 | 20.0000 | 593.3300 | 0.0420 | 0.1078 | 0.1259 | 0.4310 |
| Convex_Hybrid_CV | 226.6700 | 63.3300 | 400.0000 | 0.0040 | 0.1797 | 0.0160 | 0.5391 |
| Stacked_Hybrid_CV | 66.6700 | -100.0000 | 200.0000 | 0.5335 | 0.6875 | 1.0000 | 1.0000 |

## PII Hardening Audit
| entity_type | expected | tp | fn | fp | before_recall | after_recall | before_precision | after_precision | after_f1 | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AUTH_TOKEN | 28 | 28 | 0 | 0 | 0.8929 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | PASS |
| PASSWORD | 29 | 29 | 0 | 2 | 0.8966 | 1.0000 | 0.9630 | 0.9355 | 0.9667 | PASS |
| EMAIL | 37 | 37 | 0 | 0 | 0.9730 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | PASS |
| IP_ADDR | 38 | 38 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | PASS |
| EMP_ID | 34 | 34 | 0 | 0 | 0.9412 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | PASS |
| PHONE | 31 | 31 | 0 | 0 | 0.9355 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | PASS |
| OVERALL_MICRO | 197 | 197 | 0 | 2 | 0.9442 | 1.0000 | 0.9947 | 0.9899 | 0.9949 | PASS |
