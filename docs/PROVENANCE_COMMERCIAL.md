# Complaint Pulse v5.0 — Clean-Room Commercial Provenance & Model Card

- **Generated UTC:** `2026-12-27T17:06:57.747722+00:00`
- **Runtime Embedder:** Zero-Torch ONNX INT8 (`SHA-256: cf8634a2e842a288...`)
- **Allowed Licenses Only:** `Apache-2.0, BSD-2-Clause, BSD-3-Clause, CC-BY-4.0, CC0-1.0, FIRST_PARTY_CURATED, MIT`
- **Raw PII Leaks in Training Data:** `0` (verified regex-scrubbed & fail-closed)
- **Near-Duplicates Purged (`cos >= 0.92` vs Locked Test):** `196` (retained `4996` rows)
- **Sub-Clusters:** `35` (`k-means++` across 6 departments)

## Commercial-Clean Training Sources

| Source | License | Rows Retained |
|---|---|---:|
| `corp_gap_first_party` | See allowlist | 398 |
| `kaggle_it_tickets` | See allowlist | 3538 |
| `local_splits_first_party` | See allowlist | 199 |
| `local_splits_public_anonymized` | See allowlist | 657 |
| `polyai_banking77` | See allowlist | 400 |

### License Breakdown
- **`CC-BY-4.0`**: `400` rows
- **`CC0-1.0`**: `4195` rows
- **`FIRST_PARTY_CURATED`**: `597` rows

### Explicitly Purged Non-Commercial / Copyleft / Share-Alike Sources
- ~~`tobi_bueck (CC-BY-NC-4.0 (Non-Commercial))`~~: `2429` rows purged (0% retained)
- ~~`phishing_ds (LGPL-3.0 (Copyleft))`~~: `633` rows purged (0% retained)
- ~~`bitext (CDLA-Sharing-1.0 (Share-Alike))`~~: `329` rows purged (0% retained)
- ~~`local_splits_public_synthetic (CC-BY-NC-4.0 / synthetic)`~~: `544` rows purged (0% retained)

## Locked-Test Evaluation (`N = 805`, Zero-Torch ONNX INT8)

- **5-Fold CV Macro F1:** `0.8708` | **CV ECE:** `0.1003`
- **Locked-Test Macro F1:** **`0.7349`** | **Accuracy:** `0.7280` | **ECE:** **`0.0481`**
- **3-Zone OOD Gate AUROC (synthetic probe):** `1.0000`

| Department | Locked-Test F1 |
|---|---:|
| `IT_ACCESS` | `0.7854` |
| `NETWORK` | `0.7805` |
| `APPLICATION` | `0.6899` |
| `SECURITY` | `0.6860` |
| `PAYMENT` | `0.8108` |
| `NON_IT` | `0.6569` |

> **Disclosure:** `data/locked_test_v3_6dept.jsonl` is retained strictly as an internal read-only evaluation benchmark (never shipped inside the commercial training bundle or runtime container).
