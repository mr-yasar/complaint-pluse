# Complaint Pulse v3.5 — Real Multi-Source 6-Dept Evaluation Summary

- **Winner Model:** `C2_Fused_CalibLinearSVC` (dense scale `1.7x`, sparse scale `0.65x`)
- **Train / Locked Test:** `6637` / `805` (100% REAL locked test, 0 near-dups >= 0.92)
- **Locked-Test Macro F1:** **`0.9206`** (target >= 0.88)
- **Locked-Test Weighted F1:** `0.9215` | **Accuracy:** `0.9217`
- **ECE:** **`0.0284`** (target <= 0.08) | **Brier:** `0.1194`
- **30-Sentence Colloquial Probe:** **`27/30`** (target >= 27/30)

## Per-Department F1 (100% Real Locked Test)
- `IT_ACCESS`: **`0.8982`**
- `NETWORK`: **`0.9145`**
- `APPLICATION`: **`0.8745`**
- `SECURITY`: **`0.9541`**
- `PAYMENT`: **`0.9606`**
- `NON_IT`: **`0.9220`**

## 4-Candidate 5-Fold CV Bakeoff
| Candidate | CV Macro F1 | Log-Loss | Infer ms/sample |
|---|---:|---:|---:|
| `C1_Fused_CalibLR` | 0.9154 ± 0.0049 | 0.2903 | 0.0220 |
| `C2_Fused_CalibLinearSVC` | 0.9265 ± 0.0046 | 0.2326 | 0.0217 |
| `C3_Dense_MiniLM_MLP` | 0.8933 ± 0.0057 | 0.3215 | 0.0024 |
| `C4_Hybrid_Ensemble` | 0.9180 ± 0.0045 | 0.2396 | 0.0241 |

## 6x6 Locked-Test Confusion Matrix
Rows = True, Cols = `IT_ACCESS, NETWORK, APPLICATION, SECURITY, PAYMENT, NON_IT`
- `IT_ACCESS   ` `[128, 0, 5, 2, 2, 3]`
- `NETWORK     ` `[3, 107, 3, 3, 0, 1]`
- `APPLICATION ` `[11, 3, 108, 1, 0, 5]`
- `SECURITY    ` `[0, 3, 1, 135, 1, 0]`
- `PAYMENT     ` `[1, 1, 1, 0, 134, 3]`
- `NON_IT      ` `[2, 3, 1, 2, 2, 130]`
