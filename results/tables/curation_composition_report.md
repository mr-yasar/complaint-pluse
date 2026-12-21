# Real Dataset Curation Composition Report (Stage 2B)

## 1. Suite Totals & Validator Alignment

> **Contract Alignment Note:** `core/data_validator.py` enforces exact locked counts (`CORE_EXPECTED_ROWS=2000`, `CORE_EXPECTED_SYNTHETIC=300`, `SKEWED_EXPECTED_ROWS=500`, `SKEWED_EXPECTED_COUNTS={'NON_IT': 275, 'IT_ACCESS': 100, 'APPLICATION': 75, 'NETWORK': 50}`, `SKEWED_EXPECTED_SYNTHETIC=100`, `PII_EXPECTED_ROWS=200`). The skewed suite follows `core/data_validator.py`'s exact locked distribution (`NON_IT=275, IT_ACCESS=100, APPLICATION=75, NETWORK=50`, `100` synthetic) rather than the alternate 200/125/100/75 numbers mentioned in prose so `validate_curated_data.py` and `prepare_splits.py` exit `0` unmodified.

- **Core Suite (`data/processed/curated_core_2000.csv`)**: `2000` rows (`500` per class, `300` `SYNTHETIC_CONTROLLED`)
- **Skewed Suite (`data/processed/curated_skewed_500.csv`)**: `500` rows (`100` `SYNTHETIC_CONTROLLED`)
- **PII Suite (`data/processed/curated_pii_200.csv`)**: `200` rows (`387` total grounded entity spans)
- **Max TF-IDF (1,2) Cosine Similarity (Any Synthetic vs. All Other Core+Skewed Rows)**: `0.6368` (threshold `< 0.85`)

## 2. Core Suite — `department x source_type` (Anti-Confounding Check)

| department | PUBLIC_ANONYMIZED | PUBLIC_SYNTHETIC | SYNTHETIC_CONTROLLED |
| --- | --- | --- | --- |
| APPLICATION | 217 | 208 | 75 |
| IT_ACCESS | 241 | 184 | 75 |
| NETWORK | 215 | 210 | 75 |
| NON_IT | 280 | 145 | 75 |

## 3. Core Suite — `department x raw_corpus_origin`

| department | KAGGLE_IT | SPAMASSASSIN_SPAM_HAM | SPAMASSASSIN_SPAM_SPAM | SYNTHETIC_CORE_KNOWN | SYNTHETIC_UNSEEN_TEST_CDN | SYNTHETIC_UNSEEN_TEST_SSH | TOBI_BUECK_EN |
| --- | --- | --- | --- | --- | --- | --- | --- |
| APPLICATION | 217 | 0 | 0 | 75 | 0 | 0 | 208 |
| IT_ACCESS | 241 | 0 | 0 | 62 | 0 | 13 | 184 |
| NETWORK | 215 | 0 | 0 | 69 | 6 | 0 | 210 |
| NON_IT | 155 | 85 | 40 | 75 | 0 | 0 | 145 |

## 4. Skewed Suite — `department x source_type`

| department | PUBLIC_ANONYMIZED | PUBLIC_SYNTHETIC | SYNTHETIC_CONTROLLED |
| --- | --- | --- | --- |
| APPLICATION | 30 | 30 | 15 |
| IT_ACCESS | 40 | 40 | 20 |
| NETWORK | 20 | 20 | 10 |
| NON_IT | 140 | 80 | 55 |

## 5. Open-Set Unseen Sub-Issues (Strictly Excluded from `KNOWN` Pools)

| novelty_split_tag | department | sub_issue_id | count |
| --- | --- | --- | --- |
| TEST_UNSEEN | APPLICATION | UNSEEN_TEST_CONTAINER_CICD_PIPELINE | 14 |
| TEST_UNSEEN | IT_ACCESS | UNSEEN_TEST_SSH_GPG_CERT_AUTH | 14 |
| TEST_UNSEEN | NETWORK | UNSEEN_TEST_CDN_WAF_LOADBALANCER | 14 |
| VAL_UNSEEN | APPLICATION | UNSEEN_VAL_BI_ANALYTICS_ETL | 14 |
| VAL_UNSEEN | IT_ACCESS | UNSEEN_VAL_BIOMETRIC_SMARTCARD | 14 |
| VAL_UNSEEN | NETWORK | UNSEEN_VAL_VOIP_CONFERENCE_AV | 14 |

### Authentic vs. Synthetic Top-Up per Unseen Sub-Issue

- `UNSEEN_TEST_CDN_WAF_LOADBALANCER`: {'department': 'NETWORK', 'split_tag': 'TEST_UNSEEN', 'authentic': 8, 'synthetic_topup': 6, 'total': 14}
- `UNSEEN_TEST_CONTAINER_CICD_PIPELINE`: {'department': 'APPLICATION', 'split_tag': 'TEST_UNSEEN', 'authentic': 14, 'synthetic_topup': 0, 'total': 14}
- `UNSEEN_TEST_SSH_GPG_CERT_AUTH`: {'department': 'IT_ACCESS', 'split_tag': 'TEST_UNSEEN', 'authentic': 1, 'synthetic_topup': 13, 'total': 14}
- `UNSEEN_VAL_BIOMETRIC_SMARTCARD`: {'department': 'IT_ACCESS', 'split_tag': 'VAL_UNSEEN', 'authentic': 14, 'synthetic_topup': 0, 'total': 14}
- `UNSEEN_VAL_BI_ANALYTICS_ETL`: {'department': 'APPLICATION', 'split_tag': 'VAL_UNSEEN', 'authentic': 14, 'synthetic_topup': 0, 'total': 14}
- `UNSEEN_VAL_VOIP_CONFERENCE_AV`: {'department': 'NETWORK', 'split_tag': 'VAL_UNSEEN', 'authentic': 14, 'synthetic_topup': 0, 'total': 14}

## 6. Hard Negatives, Multi-Issue & Priority Distribution (Core)

- **Hard Negatives (`is_hard_negative == 1`, strictly `NON_IT`)**: Core `155` (min `100`), Skewed `115`
- **Multi-Issue IT Tickets (`is_multi_issue == 1`, strictly IT)**: Core `78`, Skewed `17`

| department | P1 | P2 | P3 | P4 |
| --- | --- | --- | --- | --- |
| APPLICATION | 67 | 114 | 259 | 60 |
| IT_ACCESS | 62 | 105 | 292 | 41 |
| NETWORK | 101 | 87 | 260 | 52 |

## 7. PII Evaluation Suite (`curated_pii_200.csv`) Entity Distribution

- Zero-PII negative-lookalike control rows: `24`
- Entity counts across all 6 types: `{'AUTH_TOKEN': 65, 'EMAIL': 65, 'EMP_ID': 64, 'IP_ADDR': 64, 'PASSWORD': 65, 'PHONE': 64}`
