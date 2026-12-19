# Complaint Pulse — Data Provenance & Licence Ledger

All raw datasets ingested into `data/raw/` must be recorded in this ledger before preprocessing. Run `python scripts/inspect_raw_datasets.py` after placing files in `data/raw/` to populate verified row counts and SHA-256 checksums.

| Source Name | URL / Slug | Licence | Verified Human vs LLM? | Source Tag | Rows Used | SHA-256 Checksum |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| HuggingFace Customer Support Tickets (`Tobi-Bueck`) | `hf://datasets/Tobi-Bueck/customer-support-tickets` | Check dataset card on HuggingFace prior to ingestion (record exact SPDX/custom licence here) | - [ ] Checked dataset card & sample style for LLM generation (`PUBLIC_SYNTHETIC` if LLM-generated, `PUBLIC_ANONYMIZED` if verified human-written) | `PUBLIC_SYNTHETIC` / `PUBLIC_ANONYMIZED` *(confirm via checkbox)* | TBD *(target share of ~1,700 public rows)* | `PENDING_INSPECTION` |
| Kaggle IT Support Ticket Dataset | `kaggle://<exact-owner>/<exact-dataset-slug>` *(record exact slug & retrieval date YYYY-MM-DD)* | Check Kaggle dataset metadata (record exact licence & retrieval date) | - [ ] Verified human enterprise/helpdesk origin vs. synthetic generation | `PUBLIC_ANONYMIZED` *(pending verification)* | TBD *(target share of ~1,700 public rows)* | `PENDING_INSPECTION` |
| Enron Email Corpus (CMU / FERC Academic Corpus) | `https://www.cs.cmu.edu/~enron/` | Academic/public FERC release — **note: not formal public domain** (retain attribution; exclude sensitive personal records) | Verified human corporate emails (1999–2002 FERC release) | `PUBLIC_ANONYMIZED` | TBD *(selected `NON_IT` / general corporate emails)* | `PENDING_INSPECTION` |
| Apache SpamAssassin Public Corpus | `https://spamassassin.apache.org/old/publiccorpus/` | Apache / public email corpus (verify per-archive `README` notice) | Verified human ham/spam email corpus | `PUBLIC_ANONYMIZED` | TBD *(selected `NON_IT` noise / spam samples)* | `PENDING_INSPECTION` |
| IT-Adjacent Hard Negatives | Internally authored / curated in `data/raw/` *(vendor software invoices, HR laptop procurement, IT budget approvals, training notices)* | Project-owned (MCA capstone internal) | Verified human-authored (`HAND_AUTHORED`) | `SYNTHETIC_CONTROLLED` | `>= 100` (`NON_IT`, `is_hard_negative = 1`) | `PENDING_INSPECTION` |
| Controlled Synthetic Edge Cases | Internally generated (`TEMPLATE_CONTROLLED` / `HAND_AUTHORED`) for boundary, skew, and PII evaluation | Project-owned (MCA capstone internal) | Controlled synthetic (`300` core + `100` skewed + `200` PII = `600` total) | `SYNTHETIC_CONTROLLED` | `600` (`300` core + `100` skewed + `200` PII; PII split `100 Dev / 100 Final`) | `PENDING_INSPECTION` |

## Provenance Audit Checklist
1. **Tobi-Bueck Verification Gate**: Complete the `- [ ]` check above before assigning `source_type` (`PUBLIC_SYNTHETIC` vs. `PUBLIC_ANONYMIZED`). Never label unverified synthetic tickets as `PUBLIC_ANONYMIZED`.
2. **Checksum Recording**: Execute `python scripts/inspect_raw_datasets.py` and copy every reported `SHA-256` digest into the table above.
3. **Firewall**: Never place or inspect locked holdout test files (`data/locked_test/`) in this raw ingestion ledger.
