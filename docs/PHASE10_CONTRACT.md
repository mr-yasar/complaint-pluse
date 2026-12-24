# Phase 10 Final Release, Thesis Sync & Viva Packaging Contract (`docs/PHASE10_CONTRACT.md`)

## Scope Breakdown

- **Step 10.1 (ACTIVE — Release & Architecture Documentation):**
  - Create `docs/PHASE10_CONTRACT.md` (this file).
  - Replace legacy placeholder `README.md` with a definitive, offline-readable portfolio and academic showcase grounded strictly in sealed Phase 7, Phase 8, and Phase 9 JSON reports.
  - Create `docs/ARCHITECTURE_AND_SECURITY.md` documenting trust boundaries, threat model, 5-engine ML equations, SQLite WAL & stampede coalescing internals, OWASP API Top 10 mapping, 8-fault failure-mode degradation matrix, the 4 real AppSec bugs caught in Step 8.3, and the cryptographic integrity chain.
- **Step 10.2 (COMPLETED — Thesis Synthesis & Viva Defense Kit):**
  - [THESIS_CHAPTER4_FINAL_RESULTS.md](THESIS_CHAPTER4_FINAL_RESULTS.md) — 10-section IEEE/MCA Chapter 4 (`RQ1–RQ5`, Sections `4.1–4.10`, Threats to Validity, 3 LaTeX tables, 7 × 300-DPI PNG figures).
  - [VIVA_5MIN_DEMO_AND_QA.md](VIVA_5MIN_DEMO_AND_QA.md) — 30s pre-flight, 3-tier fallback, 12-row numbers cheat-sheet, whiteboard formulas, verified code-jump map, `0:00–5:00` demo script, `10-Slide` PPT blueprint, and `Q1–Q30`.
- **Step 10.3 (FINAL SEAL — `v1.0.0` Release Lock):**
  - [CHANGELOG.md](../CHANGELOG.md) — Keep-a-Changelog `[1.0.0]` release notes summarizing Phases 1–10, 4 Step 8.3 AppSec fixes, sealed metrics, and known boundaries.
  - [verify_release_ready.py](../scripts/verify_release_ready.py) — 14-gate fail-closed offline release auditor writing [phase10_release_manifest.json](../results/tables/phase10_release_manifest.json) (including timestamp-invariant `release_bundle_sha256`) and [phase10_release_summary.md](../results/tables/phase10_release_summary.md).
  - [test_phase10_release_readiness.py](../tests/test_phase10_release_readiness.py) — 28 release-readiness and fail-closed tamper-detection tests, plus [test_phase10_audit_pass2_fixes.py](../tests/test_phase10_audit_pass2_fixes.py) — 16 Pass 2 audit-remediation regression tests.
  - Final single-pass verification gate: **`891/891` automated tests** (`855` Python `pytest` + `36` Frontend Vitest), `14/14` release gates PASS, `6/6` anti-leakage checks PASS, `0` AST violations, and `100%` `requirements.txt` coverage.

## Quantitative Acceptance Gates (Step 10.1)

| Gate | Requirement | Verification Method |
|---|---|---|
| Relative Links & PNGs | `0` broken local links; every embedded PNG valid via stdlib `IHDR` (`width >= 1500 px`) | Automated regex + `Path.is_file()` + `struct.unpack` |
| 5-JSON Numeric Parity | All cited KPIs match `e9_locked_test_final_report.json`, `e9_step92_iaa_report.json`, `e9_step93_baselines_slices_report.json`, `e8_phase8_master_slo_verdict.json`, and `phase7_pentest_report.json` verbatim | Automated substring assertion |
| CLI Flag Parity | Every documented `--flag` for `scripts/run_complaint_pulse.py` and `experiments/exp_e9_step92_dual_annotation_kappa.py` exists verbatim in source | Source inspection |
| Mermaid & Offline Clean | Balanced triple-backtick fences, `>= 2` valid Mermaid blocks, `0` external CDN/badge URLs, `0` placeholder tokens | Automated scanner |
| Zero Raw PII | `0` raw PII strings from `data/locked_test/pii_final_100.csv` present in any doc | In-memory set scan |
| Absolute Code Freeze | `0` edits to `core/`, `api/`, `frontend/`, `schema.sql`, `results/models/`, `experiments/`, `tests/`, or `data/locked_test/` | `git status --short` + `scripts/check_leakage.py` (`6/6 PASS`) |

## Non-Regression Rules

1. Never alter frozen Phase 1–5 model artifacts (`11/11` SHA-256 hashes in `results/models/PHASE1_TO_5_ARTIFACT_MANIFEST.json`) or frozen `v2.1` artifacts (`4/4` SHA-256 hashes in `results/models/v2/V2_ARTIFACT_MANIFEST.json`).
2. Never read, write, chmod, or re-tune against `data/locked_test/` (`3/3` files + `MANIFEST.sha256` at `0o444`).
3. Maintain 100% offline execution (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`) with zero external APIs, zero external badge URLs, and zero CDN dependencies.
4. Preserve every historical `v1.0.0` lock while updating current release verification cleanly.

---

## Phase 11 / `v2.0.0` Grand Release Seal (Steps 11.1–11.3)

- **Steps 11.1 & 11.1b (COMPLETED — `v2.1` Deep NLP, Active Clustering & 3-Stage Hybrid SOP-RAG):**
  - Strictly `train.csv` OOF training, untouched `val.csv` holdout, `0` access to `data/locked_test/`.
  - Deliverables: `core/v2/` (`preprocess.py`, `gatekeeper.py`, `cluster_router.py`, `priority.py`, `sop_rag.py`, `pipeline.py`), `data/sops/nexora_sop_kb_v2.json` (`30` SOPs: `24` `ACTIVE`, `2` `EXPIRED`, `2` `DRAFT`, `2` `SUPERSEDED`), `4/4` SHA-256-locked artifacts in `results/models/v2/V2_ARTIFACT_MANIFEST.json` (`6.3267 MB`), `results/tables/e10_step111_v2_vs_v1_val_report.json`, and `results/figures/e10_v2_vs_v1_val_upgrade.png` (`4260 × 2820 px`, `381.60 KB`).
- **Step 11.2 (COMPLETED — Dual-Engine Full-Stack & One-Shot Sealed Locked-Test Evaluation):**
  - Dual-engine integration (`--engine v1|v2`): `ticket_v2_intelligence` table (`core/db_ops.py`), `api/v2_adapter.py`, `scripts/run_complaint_pulse.py`, `frontend/src/components/TicketDetailDrawer.tsx` (`76.02 KB` gz JS+CSS / `76.48 KB` total incl. HTML, `0` CDN URLs).
  - Read-only sealed benchmark: `experiments/exp_e11_step112_v2_vs_v1_locked_eval.py`, `results/tables/e11_v2_vs_v1_locked_test_report.json`, `results/tables/e11_v2_vs_v1_locked_test_table.tex` (`4/4` Booktabs `.tex`), and `results/figures/e11_v2_vs_v1_locked_test_head_to_head.png` (`4320 × 2880 px`, `369.25 KB`).
- **Step 11.3 (FINAL SEAL — `v2.0.0` Docs Sync & Dual-Engine 14-Gate Release Auditor):**
  - Synced `CHANGELOG.md`, `README.md`, `docs/ARCHITECTURE_AND_SECURITY.md`, `docs/THESIS_CHAPTER4_FINAL_RESULTS.md` (`4.1–4.11`), `docs/VIVA_5MIN_DEMO_AND_QA.md` (`Q1–Q35`), and `docs/PHASE10_CONTRACT.md` verbatim with sealed `e11` / `e10` numbers.
  - Upgraded `scripts/verify_release_ready.py` to audit `v1.0.0` (`11/11`) + `v2.1` (`4/4`) manifests, `31` high-res PNGs, `4/4` LaTeX tables, dual-engine hardened smoke tests (`--engine v1` + `--engine v2`), and canonical timestamp-invariant `release_bundle_sha256`.
  - Final single-pass verification gate: **`977 / 977` automated tests PASS** (`935` Python `pytest` + `42` Frontend Vitest), **`14 / 14`** release gates PASS, **`6 / 6`** anti-leakage checks PASS, **`0`** static AST violations.
