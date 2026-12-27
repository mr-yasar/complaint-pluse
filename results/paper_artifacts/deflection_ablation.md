# v5.1 Phase 2 — Blind N=350 Pre-Flight Deflection Shield Ablation

- **Locked Test:** `data/locked_test_v3_6dept.jsonl` (`SHA-256: 42713953aeb74a5a...`, `SEED=42`)
- **Frozen Calibration:** `results/models/v5_onnx/deflection_calibration.json` (`SHA-256: 7ca5bcfe549b944b...`)
- **Zero-Torch Verified:** `True`

| Metric | D0 Always-Ticket | D1 Anti-Oracle Shield |
| :--- | ---: | ---: |
| Valid Deflections (TP) | 0 | **120** |
| False Deflections (FP) | 0 | 11 |
| Routing Precision | N/A | **0.9160** |
| Security Deflected | 0 | **0 / 75** |
| OOD/Spam Deflected | 0 | **0 / 25** |
| P1 Critical Deflected | 0 | **0 / 25** |
| Multi-Intent Deflected | 0 | **6 / 25** |
| `[CIT:]` / PII Leaks | 0 / 0 | **0 / 0** |
| p50 / p95 Latency (ms) | — | 291.57 / 1396.83 |

**Gates Passed:** `6/7` — `{'zero_security_deflection': True, 'zero_ood_deflection': True, 'zero_p1_deflection': True, 'zero_cit_leak': True, 'zero_pii_leak': True, 'precision_ge_095': False, 'zero_torch_loaded': True}`
