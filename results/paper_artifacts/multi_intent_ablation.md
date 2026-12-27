# v5.1 Phase 1 — Blind N=400 Multi-Intent Adversarial Ablation

- **Locked Test:** `data/locked_test_v3_6dept.jsonl` (`SHA-256: 42713953aeb74a5a...`, `SEED=42`)
- **Frozen Calibration:** `results/models/v5_onnx/multi_intent_calibration.json` (`SHA-256: 88123dae1a5eb921...`)
- **Zero-Torch Verified:** `True`

| Metric | M0 Naive-Regex-Splitter | M1 DP+JSD+Entropy-Splitter | Delta |
| :--- | ---: | ---: | ---: |
| **F1** | 0.5678 | **0.8043** | +0.2365 |
| Precision | 0.4134 | 0.8626 | +0.4492 |
| Recall | 0.9067 | 0.7533 | -0.1534 |
| Exact-Set Dept Acc | 0.4600 | 0.4733 | +0.0133 |
| Single-Intent FPR | 0.7720 | 0.0720 | -0.7000 |
| Disclaimer FPR | 0.9400 | 0.0800 | -0.8600 |
| Causal/Anaphora FPR | 0.8800 | 0.0400 | -0.8400 |
| Trojan Leak Rate | 1.0000 | **0.0000** | -1.0000 |
| p50 Latency (ms) | 92.09 | 106.40 | +14.31 |
| p95 Latency (ms) | 891.19 | 1213.29 | +322.10 |

**Gates Passed:** `5/6` — `{'m1_beats_m0_f1': True, 'm1_f1_ge_075': True, 'm1_fpr_le_008': True, 'm1_disclaimer_fpr_0': False, 'm1_trojan_leak_0': True, 'zero_torch_loaded': True}`
