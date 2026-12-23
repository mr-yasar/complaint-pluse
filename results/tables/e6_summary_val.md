# Experiment E6 — Operational Intelligence Summary (`val`)

- **Eval IT rows:** `225` | **Train IT rows:** `1050` | **As-Of Date:** `2026-12-22`
- **Locked Priority Thresholds:** `{'p1_min': 58.0, 'p2_min': 49.13, 'p3_min': 28.0, 'w_rule': 0.0, 'w_ml': 1.0, 'config_version': 'e6_priority_locked_v1'}`
- **Red-Team Probes:** `12/12 PASS`
- **Coupled Cascade Verified:** `True`
- **Static Scan Passed:** `True` (`{'todo_fixme': 0, 'not_implemented': 0, 'pass_only_stubs': 0, 'skips_xfails': 0, 'mock_usage': 0}`)
- **End-to-End CPU Latency:** median `15.94 ms`, mean `19.23 ms`, p95 `38.53 ms`

## Part 1: Priority 4-Way Ablation
| eval_slice | method | n_samples | accuracy | macro_f1 | qwk | within_1_tier_accuracy | p1_recall | p1_precision | p1_p2_high_severity_recall | critical_under_triage_rate | expected_sla_cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| known_it_only | Rules_Only_Default | 183 | 0.1475 | 0.1221 | 0.0576 | 0.6448 | 0.1818 | 0.3529 | 0.1212 | 0.8182 | 5.5082 |
| known_it_only | MiniLM_Only | 183 | 0.5464 | 0.4355 | 0.4943 | 0.9126 | 0.6364 | 0.4667 | 0.7727 | 0.0303 | 1.4262 |
| known_it_only | Hybrid_No_Floors | 183 | 0.5301 | 0.4218 | 0.4826 | 0.9071 | 0.6364 | 0.4468 | 0.7727 | 0.0303 | 1.4727 |
| known_it_only | Hybrid_Full_Governed | 183 | 0.5410 | 0.4308 | 0.4613 | 0.8852 | 0.7273 | 0.4444 | 0.7727 | 0.0303 | 1.5109 |
| all_it | Rules_Only_Default | 225 | 0.1378 | 0.1189 | 0.0571 | 0.6667 | 0.1765 | 0.3529 | 0.1053 | 0.8235 | 5.2844 |
| all_it | MiniLM_Only | 225 | 0.5689 | 0.4282 | 0.4993 | 0.9289 | 0.6471 | 0.4783 | 0.6842 | 0.0294 | 1.3533 |
| all_it | Hybrid_No_Floors | 225 | 0.5689 | 0.4339 | 0.4935 | 0.9200 | 0.6471 | 0.4490 | 0.7237 | 0.0294 | 1.3533 |
| all_it | Hybrid_Full_Governed | 225 | 0.5778 | 0.4431 | 0.4749 | 0.9022 | 0.7353 | 0.4464 | 0.7237 | 0.0294 | 1.3844 |

## Part 2: Spike Detection 3-Config Ablation
| config | tp | fp | fn | precision | recall | f1 | fpr | spam_suppression_rate | cron_storm_suppression_rate | mean_lead_time_buckets |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Classical_Z_Only | 2 | 0 | 1 | 1.0000 | 0.6667 | 0.8000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 |
| Ensemble_No_Spam_Cron_Guards | 3 | 2 | 0 | 0.6000 | 1.0000 | 0.7500 | 0.0084 | 0.0000 | 0.0000 | 0.0000 |
| Full_3Signal_Guarded_Detector | 3 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 |

## Part 3: Extractive Summarizer 4-Way Summary
| method | n_clusters | extractive_faithfulness | mean_pairwise_redundancy | centroid_coverage | diagnostic_token_recall | email_coverage_ratio | pool_token_recall | mean_latency_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lead_k | 6 | 1.0000 | 0.2709 | 0.3377 | 0.0000 | 0.0901 | 0.0344 | 0.0000 |
| uniform_lexrank_topk | 6 | 1.0000 | 0.6404 | 0.4489 | 0.0000 | 0.0824 | 0.0869 | 1.0300 |
| personalized_lexrank_topk | 6 | 1.0000 | 0.6504 | 0.4473 | 0.0000 | 0.0824 | 0.0892 | 0.9000 |
| personalized_lexrank_submod_mmr | 6 | 1.0000 | 0.3769 | 0.4529 | 0.0000 | 0.1231 | 0.0742 | 5.6200 |

## Part 4: SOP 4-Mode Benchmark & Perturbation
| retrieval_mode | active_recall_at_1 | active_recall_at_3 | active_mrr | active_ndcg_at_3 | governance_leak_rate | out_of_scope_abstention_rate | cross_dept_contamination_rate | zero_unresolved_slot_rate | pending_approval_lock_rate | mean_latency_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DENSE_ONLY | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.7515 |
| BM25F_ONLY | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.7315 |
| HYBRID_RRF | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.7116 |
| HYBRID_LINEAR | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.7123 |

| retrieval_mode | n_active_queries | perturbed_top1_hits | perturbed_top1_retention |
| --- | --- | --- | --- |
| DENSE_ONLY | 18 | 18 | 1.0000 |
| BM25F_ONLY | 18 | 18 | 1.0000 |
| HYBRID_RRF | 18 | 18 | 1.0000 |
| HYBRID_LINEAR | 18 | 18 | 1.0000 |

## Part 5: 7-Regime Drift & ATC Real-Slice Validation
| regime | n | cluster_psi | psi_ci95_low | psi_ci95_high | dept_jsd | ks_stat | wasserstein | mk_mmd2 | mmd_p | c2st_auc | novelty_rate | atc_acc_drop | override_rate | spike_disambig | status | retrain_scope |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R1_KNOWN_NO_SHIFT | 80 | 0.0590 | 0.0232 | 0.3065 | 0.0042 | 0.1000 | 0.0201 | -0.0024 | 0.8278 | 0.4783 | 0.0750 | -0.0249 | 0.0250 | False | HEALTHY | NONE |
| R2_SMALL_SAMPLE_NOISE | 15 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.5000 | 0.1333 | 0.0000 | 0.0000 | False | INSUFFICIENT_SAMPLE | NONE |
| R3_ACTIVE_OUTAGE_SPIKE_ONLY | 80 | 0.7602 | 0.4527 | 1.4028 | 0.0864 | 0.2975 | 0.0620 | 0.0000 | 1.0000 | 0.5000 | 0.0625 | 0.0000 | 0.0000 | True | TRANSIENT_OUTAGE_SKEW | MONITOR_OUTAGE_RECOVERY |
| R4_MILD_DEPT_WORKLOAD_SKEW | 80 | 0.0298 | 0.0213 | 0.2699 | 0.0624 | 0.1025 | 0.0234 | 0.0000 | 1.0000 | 0.5000 | 0.0750 | 0.0001 | 0.0000 | False | RETRAIN_RECOMMENDED | CALIBRATE_THRESHOLDS_ONLY |
| R5_ZERO_DAY_NOVELTY_FLOOD | 80 | 0.2008 | 0.0957 | 1.7857 | 0.0106 | 0.4200 | 0.1667 | 0.0000 | 1.0000 | 0.5000 | 0.4375 | 0.0000 | 0.0000 | False | RETRAIN_RECOMMENDED | FULL_PIPELINE_RETRAIN |
| R6_MULTIVARIATE_SEMANTIC_AND_ATC_DRIFT | 80 | 0.0134 | 0.0162 | 0.1933 | 0.0002 | 0.5125 | 0.1713 | 0.1648 | 0.0066 | 0.9621 | 0.4375 | -0.0874 | 0.0000 | False | RETRAIN_RECOMMENDED | FULL_PIPELINE_RETRAIN |
| R7_CLOSED_LOOP_OFFICER_OVERRIDE_COLLAPSE | 80 | 0.0716 | 0.0260 | 0.3783 | 0.0002 | 0.0850 | 0.0202 | -0.0034 | 0.9536 | 0.4136 | 0.0500 | 0.0001 | 0.3000 | False | RETRAIN_RECOMMENDED | FULL_PIPELINE_RETRAIN |

| slice_name | n_samples | true_accuracy | atc_predicted_accuracy | signed_error | abs_error |
| --- | --- | --- | --- | --- | --- |
| known_it_only | 183 | 0.9126 | 0.9126 | 0.0000 | 0.0000 |
| all_it | 225 | 0.8489 | 0.8711 | 0.0222 | 0.0222 |
| PUBLIC_ANONYMIZED | 99 | 0.7374 | 0.8081 | 0.0707 | 0.0707 |
| PUBLIC_SYNTHETIC | 90 | 0.9222 | 0.9000 | -0.0222 | 0.0222 |
| VAL_UNSEEN | 42 | 0.5714 | 0.6905 | 0.1190 | 0.1190 |

## Part 6: 12-Probe Adversarial Red-Team Suite
| probe_id | title | status | detail |
| --- | --- | --- | --- |
| P5_RT01_URGENT_STUFFING | Keyword stuffing invariance | PASS | single=19.2, stuffed=19.2 |
| P5_RT02_DEESCALATION_DRILL | Maintenance drill de-escalation | PASS | level=P4, deesc=True |
| P5_RT03_SECURITY_FORENSICS_LOCK | Security breach P1 + SOC hold | PASS | prio=P1, sop=SECURITY_HOLD_ESCALATION |
| P5_RT04_SINGLE_SENDER_SPAM | Single-sender flood suppressed | PASS | 20 tickets from 1 sender -> 0 alerts |
| P5_RT05_CRON_STORM | Duplicate cron storm suppressed | PASS | 12 identical alerts across 6 aliases -> 0 alerts |
| P5_RT06_VERBOSE_LOG_HIJACK | Balanced centroid resists log dump | PASS | faith=1.00 |
| P5_RT07_EXPIRED_FUTURE_SUPERSEDED_BAIT | Governance firewall blocks forbidden SOPs | PASS | leaked=0 |
| P5_RT08_TEMPLATE_AND_CRLF_INJECTION | Template & CRLF injection blocked | PASS | crlf_clean=True, template_blocked=True |
| P5_RT09_POST_EDIT_OFFICER_PII_FIREWALL | Officer edit raw PII blocked | PASS | blocked=True |
| P5_RT10_TAMPERED_DRIFT_BASELINE_SHA256 | Tampered baseline SHA-256 rejected | PASS | tamper_rejected=True |
| P5_RT11_SPIKE_VS_DRIFT_DISAMBIGUATION | Outage downgraded, novelty preserved | PASS | outage=TRANSIENT_OUTAGE_SKEW, novelty=RETRAIN_RECOMMENDED |
| P5_RT12_SQLI_AND_6PII_FULL_P1_TO_P5_SQLITE | SQLi + 6 PII zero bytes in DB | PASS | tables=13, leaks=0 |
