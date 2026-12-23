# Complaint Pulse v1.0.0 — 14-Gate Release Summary

- **Generated (UTC):** `2026-12-23T12:40:09.888651+00:00`
- **Overall Verdict:** **PASS (14/14 GATES)**
- **Smoke Test Executed:** `True` (`smoke_skipped=False`)
- **Canonical `release_bundle_sha256`:** `9b468266c97ddcfd98744082fae4816ee7508e32ef5463da58e85d6fa6de7c84`

| # | Gate | Status | Key Metric / Notes |
|---:|---|---|---|
| 1 | `model_manifests_intact` | **PASS** | 11/11 models, 3 Phase 6 figs |
| 2 | `locked_test_and_leakage_6_of_6` | **PASS** | 3/3 locked `0o444`, leakage=PASS |
| 3 | `phase7_8_9_master_seals_green` | **PASS** | P7=PASS, P8=True, P9=True |
| 4 | `all_figures_valid_high_res_png` | **PASS** | 29 PNGs valid via stdlib IHDR (width >= 1500 px) |
| 5 | `frontend_offline_zero_cdn_and_hygiene` | **PASS** | 2 assets (74.42 KB gz), 0 CDN, 0 src hits |
| 6 | `zero_broken_links_and_balanced_fences` | **PASS** | 17 docs, 0 broken, 0 CDN |
| 7 | `cross_doc_json_parity_and_structure` | **PASS** | 17 tokens, 3/3 LaTeX tables |
| 8 | `zero_raw_pii_across_all_docs_and_tables` | **PASS** | 339 tokens scanned across 133 files, 0 matches |
| 9 | `machine_portability_zero_absolute_paths` | **PASS** | 20 files scanned, 0 hits |
| 10 | `secret_scan_large_file_and_repo_hygiene` | **PASS** | placeholders=0, stray=0, creds=0, >10MB=0 |
| 11 | `launcher_offline_preflight_and_hardened_smoke` | **PASS** | preflight=True, smoke_skipped=False, smoke_ok=True |
| 12 | `static_ast_and_requirements_coverage_clean` | **PASS** | 117 py files, AST=0, missing_deps=0, PIL=0 |
| 13 | `changelog_v1_0_0_present_and_consistent` | **PASS** | 74 lines, 4/4 AppSec fixes |
| 14 | `canonical_deterministic_release_bundle_sha256` | **PASS** | 18 canonical files, idempotent=True |
