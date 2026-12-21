# Experiment E1 Summary (`split=val`)

- **Train Rows:** 1400 | **Eval Rows:** 300 | **Hard Negatives:** 20 | **Seeds:** [42, 101, 202, 303, 404]
- **MiniLM Skipped:** `False` | **Overall PII Recall:** `0.9442` (`WARNING`)

## Part A1 — Gatekeeper at Default Threshold (0.50, Mean ± Std)

| Backend | GK Macro-F1 | GK PR-AUC | Overall FPR | Hard-Neg FPR | IT Recall | 3-Dept Macro-F1 | 3-Dept Acc |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `tfidf` | 0.8194 ± 0.0000 | 0.9630 ± 0.0000 | 0.1600 ± 0.0000 | 0.1000 ± 0.0000 | 0.8578 ± 0.0000 | 0.7690 ± 0.0000 | 0.7689 ± 0.0000 |
| `minilm` | 0.7317 ± 0.0000 | 0.9614 ± 0.0000 | 0.1600 ± 0.0000 | 0.0500 ± 0.0000 | 0.7378 ± 0.0000 | 0.7883 ± 0.0000 | 0.7867 ± 0.0000 |

## Part A2 — Gatekeeper at Calibrated Threshold (`tau_gk*`, Mean ± Std)

| Backend | `tau_gk*` | GK Macro-F1 | Overall FPR | Hard-Neg FPR | IT Recall |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `tfidf` | 0.4400 ± 0.0000 | 0.8154 ± 0.0000 | 0.2000 ± 0.0000 | 0.1000 ± 0.0000 | 0.8711 ± 0.0000 |
| `minilm` | 0.4000 ± 0.0000 | 0.7651 ± 0.0000 | 0.2000 ± 0.0000 | 0.1000 ± 0.0000 | 0.8044 ± 0.0000 |

- **Selected Winner Artifact:** `E:\complaint pluse\results\models\e1_gatekeeper.joblib` | backend=`tfidf` | `tau_gk*=0.44` | tier=`TIER1_FPR_CONSTRAINED`

## Part B — PII Redaction Audit

| Entity Type | Expected | TP | FN | FP | Precision | Recall | F1 | Status |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `AUTH_TOKEN` | 28 | 25 | 3 | 0 | 1.0000 | 0.8929 | 0.9434 | `WARNING` |
| `PASSWORD` | 29 | 26 | 3 | 1 | 0.9630 | 0.8966 | 0.9286 | `WARNING` |
| `EMAIL` | 37 | 36 | 1 | 0 | 1.0000 | 0.9730 | 0.9863 | `PASS` |
| `IP_ADDR` | 38 | 38 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | `PASS` |
| `EMP_ID` | 34 | 32 | 2 | 0 | 1.0000 | 0.9412 | 0.9697 | `WARNING` |
| `PHONE` | 31 | 29 | 2 | 0 | 1.0000 | 0.9355 | 0.9667 | `WARNING` |
| `OVERALL_MICRO` | 197 | 186 | 11 | 1 | 0.9947 | 0.9442 | 0.9688 | `WARNING` |
