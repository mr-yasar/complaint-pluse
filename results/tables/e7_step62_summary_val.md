# Phase 6 Step 6.2 — MLOps Retrainer, Registry & Past-Phase Fixes Summary

- **Priority Bundle Promoted:** `False` (`shadow_passed=False`, winner=`pca_multiclass_lr`, `C=0.02`, `pca=64`)
- **Gatekeeper Fine-CV Promoted:** `False` (`winner=Regularized_TFIDF_CV`, `tau=0.455`, `eoc=1056.6666666666667`)
- **6-Path MLOps Proof:** `True` | **Registry Integrity:** `True`

## Priority 3-Architecture Tournament
| model_name | architecture | pca_components | C | train_f1 | cv_f1 | val_f1 | train_val_gap | cv_qwk | val_qwk | p1_recall | sla_cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Champion_Legacy_C1 | multiclass_lr | N/A | 1.0000 | 0.6453 | 0.4607 | 0.4914 | 0.1539 | 0.2452 | 0.4800 | 0.7353 | 1.3844 |
| Best_multiclass_lr | multiclass_lr | N/A | 1.0000 | 0.4979 | 0.3656 | 0.4168 | 0.0811 | 0.2820 | 0.4171 | 0.5000 | 1.5222 |
| Best_pca_multiclass_lr | pca_multiclass_lr | 64.0000 | 1.0000 | 0.4329 | 0.3626 | 0.4125 | 0.0203 | 0.2881 | 0.4420 | 0.5588 | 1.5044 |
| Best_ordinal_cumulative_lr | ordinal_cumulative_lr | N/A | 1.0000 | 0.4551 | 0.3548 | 0.3887 | 0.0664 | 0.2748 | 0.3797 | 0.4412 | 1.6244 |

## Summarizer Cleanup (K*=6 Real Val Clusters)
| cluster_index | label | n_emails | faithfulness | redundancy | centroid_coverage | email_coverage_ratio | has_corporate_footer |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | IT_ACCESS :: security / medical / data | 29 | 1.0000 | 0.5661 | 0.5983 | 0.1034 | False |
| 1 | IT_ACCESS :: reset / expire / change | 23 | 1.0000 | 0.7115 | 0.5790 | 0.1304 | False |
| 2 | NETWORK :: network / issues / connect | 32 | 1.0000 | 0.5494 | 0.4191 | 0.0938 | False |
| 3 | APPLICATION :: hello / regards / thank | 67 | 1.0000 | 0.3759 | 0.3808 | 0.0299 | False |
| 4 | APPLICATION :: analytics / data / issue | 44 | 1.0000 | 0.3989 | 0.4267 | 0.0682 | False |
| 5 | APPLICATION :: login / note / logged | 30 | 1.0000 | 0.3510 | 0.3266 | 0.4000 | False |
