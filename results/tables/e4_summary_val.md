# Experiment E4 Summary (`split=val`)

- **Config Source:** `TUNED_ON_VAL` | **Selection Tier:** `TIER1_SLA_AND_UNSEEN_SAFE` | **Fallback:** `False`
- **Locked Config:** `alpha=0.75, beta=0.0, gamma=0.25, tau_nov=0.41, tau_conf=0.6, tau_margin=0.05`
- **Overall Auto Coverage:** `0.6933` | **Selective Acc:** `0.9423076923076923` | **95% CP Risk UCB:** `0.1066910275718608`
- **EOC/1,000:** `1551.11` | **Savings vs Manual:** `-55.11111111111111`% | **Savings vs Blind Auto:** `55.822784810126585`%
- **Error Catalog Rows:** `24` | **Saved Config:** `E:\complaint pluse\results\models\e4_routing_config.json`

## Dual SLA Coverage Table (`known_it_only`)

| target_coverage | actual_coverage | n_selected | n_abstained | selective_accuracy | selective_risk | oracle_risk_at_c | risk_lcb_95 | risk_ucb_95 | sel_acc_lcb_95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.5000 | 0.5027 | 92 | 91 | 0.9891 | 0.0109 | 0.0000 | 0.0003 | 0.0591 | 0.9409 |
| 0.6000 | 0.6011 | 110 | 73 | 0.9818 | 0.0182 | 0.0000 | 0.0022 | 0.0641 | 0.9359 |
| 0.7000 | 0.7049 | 129 | 54 | 0.9690 | 0.0310 | 0.0000 | 0.0085 | 0.0775 | 0.9225 |
| 0.7500 | 0.7541 | 138 | 45 | 0.9638 | 0.0362 | 0.0000 | 0.0119 | 0.0825 | 0.9175 |
| 0.8000 | 0.8033 | 147 | 36 | 0.9592 | 0.0408 | 0.0000 | 0.0151 | 0.0867 | 0.9133 |
| 0.8500 | 0.8525 | 156 | 27 | 0.9487 | 0.0513 | 0.0000 | 0.0224 | 0.0985 | 0.9015 |
| 0.9000 | 0.9016 | 165 | 18 | 0.9455 | 0.0545 | 0.0000 | 0.0252 | 0.1010 | 0.8990 |
| 0.9500 | 0.9508 | 174 | 9 | 0.9310 | 0.0690 | 0.0402 | 0.0361 | 0.1174 | 0.8826 |
| 1.0000 | 1.0000 | 183 | 0 | 0.9126 | 0.0874 | 0.0874 | 0.0508 | 0.1381 | 0.8619 |

## Per-Department Equity

| department | support | forced_recall | auto_route_coverage | selective_accuracy | selective_risk | human_review_count |
| --- | --- | --- | --- | --- | --- | --- |
| IT_ACCESS | 75 | 0.8000 | 0.7200 | 0.9444 | 0.0556 | 21 |
| NETWORK | 75 | 0.8000 | 0.6800 | 0.9216 | 0.0784 | 24 |
| APPLICATION | 75 | 0.9467 | 0.6800 | 0.9608 | 0.0392 | 24 |

## Cost-Ratio Sensitivity

| regime | cost_human_review | cost_wrong_auto_known | cost_unseen_auto_leak | eoc_per_1000 | all_manual_eoc_per_1000 | blind_auto_eoc_per_1000 | savings_vs_manual_pct | savings_vs_blind_auto_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mild | 1.0000 | 5.0000 | 7.5000 | 928.8889 | 1000.0000 | 1755.5556 | 7.1111 | 47.0886 |
| Default | 1.0000 | 10.0000 | 15.0000 | 1551.1111 | 1000.0000 | 3511.1111 | -55.1111 | 55.8228 |
| Strict | 1.0000 | 20.0000 | 30.0000 | 2795.5556 | 1000.0000 | 7022.2222 | -179.5556 | 60.1899 |
| Critical_SLA | 1.0000 | 50.0000 | 75.0000 | 6528.8889 | 1000.0000 | 17555.5556 | -552.8889 | 62.8101 |

## Open-Set Unseen Rescue per `sub_issue_id`

| sub_issue_id | n_total | caught_gate1_novelty | rescued_gate2_low_conf | rescued_gate3_low_margin | rescued_gate4_conflict | total_caught | total_catch_rate | leaked_auto_routed | mean_max_sim | mean_top1_crs | mean_margin |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| UNSEEN_VAL_BIOMETRIC_SMARTCARD | 14 | 0 | 12 | 0 | 0 | 12 | 0.8571 | 2 | 0.5489 | 0.5381 | 0.2122 |
| UNSEEN_VAL_BI_ANALYTICS_ETL | 14 | 5 | 0 | 0 | 0 | 5 | 0.3571 | 9 | 0.4530 | 0.7945 | 0.6491 |
| UNSEEN_VAL_VOIP_CONFERENCE_AV | 14 | 2 | 7 | 0 | 2 | 11 | 0.7857 | 3 | 0.5165 | 0.6313 | 0.3520 |
