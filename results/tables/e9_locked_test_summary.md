# Phase 9, Step 9.1 — One-Shot Sealed Locked-Test Evaluation Summary

- **Generated UTC:** `2026-12-23T07:06:05.010472+00:00`
- **Git SHA:** `55ff515af0c86418fb38d59b388df46169a4c263` (`clean=False`)
- **Offline Mode:** `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`
- **Locked Manifest Intact (Pre / Post):** `True` / `True`
- **Frozen Model Manifest (Pre / Post):** `11/11` / `11/11`
- **Bit-Determinism (25 rows):** `True` (`eee75f92b512bb87e0761072f96a0d6fb0af8cebdc39e4463972320b8bfdbb45`)

## Sealed Summary Scorecard (Zero Tuning)

| Benchmark | Key Metric | Score [95% CI] |
|---|---|---|
| `pii_final_100.csv` | Micro-Recall / Precision / F1 | `100.00%` / `99.48%` / `99.74% [99.12, 100.00]` |
| `pii_final_100.csv` | Raw Leaks / Diag Token FPs | `0` / `0` |
| `test_balanced.csv` | Gatekeeper Macro-F1 / FPR / ROC-AUC | `86.82%` / `30.67%` / `0.9320` |
| `test_balanced.csv` | Full CRS Acc / Macro-F1 | `81.78%` / `81.83%` |
| `test_balanced.csv` | Selective `AUTO_ROUTED` Acc @ Cov | `94.63%` @ `66.2%` (AURC `0.0438` vs rand `0.1822`) |
| `test_balanced.csv` | Priority W1-Tier / P1 Rec / QWK / Cost Red | `87.56%` / `55.56%` / `0.3734` / `34.6%` |
| `test_skewed.csv` | Gatekeeper Macro-F1 / FPR / ROC-AUC | `84.38%` / `26.91%` / `0.9671` |
| `test_skewed.csv` | Full CRS Acc / Macro-F1 | `89.78%` / `88.99%` |
| `test_skewed.csv` | Selective `AUTO_ROUTED` Acc @ Cov | `95.38%` @ `76.9%` (AURC `0.0141` vs rand `0.1022`) |
| `test_skewed.csv` | Priority W1-Tier / P1 Rec / QWK / Cost Red | `82.67%` / `74.19%` / `0.3794` / `29.9%` |

## Error Taxonomy Counts (Strictly Zero-PII)

| Failure Bucket | Count |
|---|---:|
| `AMBIGUOUS_LOW_MARGIN_CORRECTLY_DEFERRED` | 48 |
| `HIGH_CONFIDENCE_AUTO_ROUTE_ERROR` | 16 |
| `IT_MISSED_BY_GATEKEEPER` | 8 |
| `NON_IT_FALSE_POSITIVE` | 97 |
| `PRIORITY_CRITICAL_UNDER_TRIAGE` | 10 |
