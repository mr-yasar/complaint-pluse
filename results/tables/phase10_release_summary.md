# Complaint Pulse v2.0.0 — 14-Gate Release Summary

- **Generated (UTC):** `2026-12-23T14:34:03.606228+00:00`
- **Overall Verdict:** **PASS (14/14 GATES)**
- **Smoke Test Executed:** `True` (`smoke_skipped=False`)
- **Canonical `release_bundle_sha256`:** `ae5d202e3f9752c3522a9abcbad852a6050705a3929dfc3c7338bae4db38190e`

| # | Gate | Status | Key Metric / Notes |
|---:|---|---|---|
| 1 | `model_manifests_intact` | **PASS** | 11/11 v1, 4/4 v2.1, 3 P6 figs |
| 2 | `locked_test_and_leakage_6_of_6` | **PASS** | 3/3 locked `0o444`, leakage=PASS |
| 3 | `phase7_8_9_master_seals_green` | **PASS** | P7=PASS, P8=True, P9=True |
| 4 | `all_figures_valid_high_res_png` | **PASS** | 31 PNGs valid via stdlib IHDR (width >= 1500 px) |
| 5 | `frontend_offline_zero_cdn_and_hygiene` | **PASS** | 2 assets (76.02 KB gz), 0 CDN, 0 src hits |
| 6 | `zero_broken_links_and_balanced_fences` | **PASS** | 17 docs, 0 broken, 0 CDN |
| 7 | `cross_doc_json_parity_and_structure` | **PASS** | 27 tokens, 4/4 LaTeX tables |
| 8 | `zero_raw_pii_across_all_docs_and_tables` | **PASS** | 339 tokens scanned across 138 files, 0 matches |
| 9 | `machine_portability_zero_absolute_paths` | **PASS** | 21 files scanned, 0 hits |
| 10 | `secret_scan_large_file_and_repo_hygiene` | **PASS** | placeholders=0, stray=0, creds=0, >10MB=0 |
| 11 | `launcher_offline_preflight_and_hardened_smoke` | **PASS** | preflight=True, smoke_skipped=False, v1=True, v2=True |
| 12 | `static_ast_and_requirements_coverage_clean` | **PASS** | 128 py files, AST=0, missing_deps=0, PIL=0 |
| 13 | `changelog_v1_0_0_present_and_consistent` | **PASS** | 117 lines, 4/4 AppSec fixes |
| 14 | `canonical_deterministic_release_bundle_sha256` | **PASS** | 21 canonical files, idempotent=True |
