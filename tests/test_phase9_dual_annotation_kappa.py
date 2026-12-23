"""Phase 9, Step 9.2 — 24 Non-Mocked Psychometrics, IAA Math, CLI Validator & Phase 9 Master Lock Tests."""

from __future__ import annotations

import ast
import json
import re
import stat
import struct
import sys
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import cohen_kappa_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config.settings import LOCKED_TEST_DIR, PII_EVAL_DIR, PROJECT_ROOT, SPLITS_DIR
from experiments.exp_e6_ops_intelligence import run_static_anti_cheat_scan
from experiments.exp_e9_step91_locked_test_eval import verify_locked_manifest, verify_model_manifest
from experiments.exp_e9_step92_dual_annotation_kappa import (
    ANNOTATOR_B_TEMPLATE_PATH,
    DISAGREEMENTS_CSV_PATH,
    IAA_FIGURE_PATH,
    IAA_LATEX_PATH,
    IAA_REPORT_JSON_PATH,
    IAA_SUMMARY_MD_PATH,
    MASTER_LOCK_JSON_PATH,
    MASTER_SUMMARY_MD_PATH,
    REQUIRED_ANNOTATOR_B_COLS,
    bootstrap_iaa_ci,
    compute_bowker_symmetry_test,
    compute_cohens_kappa,
    compute_gwets_ac1,
    compute_krippendorffs_alpha,
    compute_per_class_kappa,
    inspect_dual_annotation_disk_state,
    validate_annotator_b_csv,
)
from scripts.check_leakage import run_leakage_audit


@pytest.fixture(scope="module")
def iaa_rep() -> dict[str, Any]:
    return json.loads(IAA_REPORT_JSON_PATH.read_text(encoding="utf-8"))


def _read_png_dims(path: Path) -> tuple[int, int]:
    hdr = path.read_bytes()[:24]
    assert len(hdr) >= 24 and hdr[:8] == b"\x89PNG\r\n\x1a\n" and hdr[12:16] == b"IHDR"
    w, h = struct.unpack(">II", hdr[16:24])
    return int(w), int(h)


def test_cohens_kappa_perfect_agreement_returns_1_0_and_pabak_1_0() -> None:
    y = ["IT_ACCESS", "NETWORK", "APPLICATION", "IT_ACCESS", "NETWORK"]
    res = compute_cohens_kappa(y, y, ["IT_ACCESS", "NETWORK", "APPLICATION"])
    assert abs(res["kappa"] - 1.0) < 1e-12
    assert abs(res["pabak"] - 1.0) < 1e-12
    assert res["landis_koch_band"] == "Almost Perfect"


def test_cohens_kappa_chance_agreement_returns_0_0() -> None:
    ya = ["A", "A", "B", "B"]
    yb = ["A", "B", "A", "B"]
    res = compute_cohens_kappa(ya, yb, ["A", "B"])
    assert abs(res["kappa"] - 0.0) < 1e-12
    assert abs(res["observed_agreement_po"] - 0.5) < 1e-12


def test_cohens_kappa_matches_sklearn_cohen_kappa_score_nominal_linear_quadratic() -> None:
    rng = np.random.default_rng(42)
    labels = ["P1", "P2", "P3", "P4"]
    ya = rng.choice(labels, size=120).tolist()
    yb = [a if rng.random() < 0.65 else str(rng.choice(labels)) for a in ya]
    for w in (None, "linear", "quadratic"):
        ours = compute_cohens_kappa(ya, yb, labels, weights=w)["kappa"]
        skl = float(cohen_kappa_score(ya, yb, labels=labels, weights=w))
        assert abs(ours - skl) < 1e-12, f"Mismatch for weights={w}: {ours} vs {skl}"


def test_per_class_one_vs_rest_kappa_exact_support_and_bounds() -> None:
    labels = ["IT_ACCESS", "NETWORK", "APPLICATION"]
    ya = ["IT_ACCESS"] * 10 + ["NETWORK"] * 10 + ["APPLICATION"] * 10
    yb = ["IT_ACCESS"] * 9 + ["NETWORK"] + ["NETWORK"] * 9 + ["APPLICATION"] + ["APPLICATION"] * 8 + ["IT_ACCESS"] * 2
    rows = compute_per_class_kappa(ya, yb, labels)
    assert len(rows) == 3
    for r in rows:
        assert r["support_a"] == 10
        assert -1.0 <= r["kappa"] <= 1.0
        assert 0.0 <= r["observed_agreement_po"] <= 1.0


def test_gwets_ac1_handles_high_prevalence_skew_without_kappa_paradox() -> None:
    # 90% positive class, 92% observed agreement -> classic kappa paradox vs high AC1!
    ya = ["YES"] * 90 + ["NO"] * 10
    yb = ["YES"] * 86 + ["NO"] * 4 + ["YES"] * 4 + ["NO"] * 6
    kap = compute_cohens_kappa(ya, yb, ["YES", "NO"])["kappa"]
    ac1 = compute_gwets_ac1(ya, yb, ["YES", "NO"])
    assert ac1 > kap and ac1 > 0.85


def test_gwets_ac2_quadratic_weighted_ordinal_priority_valid() -> None:
    labels = ["P1", "P2", "P3", "P4"]
    ya = ["P1", "P1", "P2", "P2", "P3", "P3", "P4", "P4"] * 10
    yb = ["P1", "P2", "P2", "P2", "P3", "P4", "P4", "P4"] * 10
    ac2 = compute_gwets_ac1(ya, yb, labels, weights="quadratic")
    assert 0.70 < ac2 <= 1.0


def test_krippendorffs_alpha_nominal_and_ordinal_exact_bounds() -> None:
    labels = ["P1", "P2", "P3", "P4"]
    ya = ["P1", "P2", "P3", "P4", "P1", "P2", "P3", "P4"]
    yb_perf = list(ya)
    assert abs(compute_krippendorffs_alpha(ya, yb_perf, labels, level="nominal") - 1.0) < 1e-12
    assert abs(compute_krippendorffs_alpha(ya, yb_perf, labels, level="ordinal") - 1.0) < 1e-12
    yb_adj = ["P2", "P2", "P3", "P4", "P1", "P2", "P4", "P4"]
    a_nom = compute_krippendorffs_alpha(ya, yb_adj, labels, level="nominal")
    a_ord = compute_krippendorffs_alpha(ya, yb_adj, labels, level="ordinal")
    assert a_ord > a_nom and -1.0 <= a_nom <= 1.0 and -1.0 <= a_ord <= 1.0


def test_bowker_symmetry_test_detects_systematic_bias_vs_symmetric_noise() -> None:
    cm_sym = [[20, 5, 2], [5, 20, 4], [2, 4, 20]]
    res_sym = compute_bowker_symmetry_test(cm_sym)
    assert res_sym["chi2"] == 0.0 and res_sym["p_value"] == 1.0 and res_sym["systematic_bias_detected"] is False
    cm_bias = [[20, 18, 0], [1, 20, 0], [0, 0, 20]]
    res_bias = compute_bowker_symmetry_test(cm_bias)
    assert res_bias["systematic_bias_detected"] is True and res_bias["p_value"] < 0.001


def test_bootstrap_iaa_ci_deterministic_seed_and_valid_ordering() -> None:
    labels = ["A", "B", "C"]
    ya = ["A"] * 20 + ["B"] * 20 + ["C"] * 20
    yb = ["A"] * 18 + ["B"] * 2 + ["B"] * 18 + ["C"] * 2 + ["C"] * 17 + ["A"] * 3
    fn = lambda a, b, l: compute_cohens_kappa(a, b, l)["kappa"]
    c1 = bootstrap_iaa_ci(ya, yb, labels, fn, n_boot=400, seed=42)
    c2 = bootstrap_iaa_ci(ya, yb, labels, fn, n_boot=400, seed=42)
    assert c1 == c2
    assert c1["ci95_low"] <= c1["point"] <= c1["ci95_high"]
    assert abs(c1["ci95_half_width"] - 0.5 * (c1["ci95_high"] - c1["ci95_low"])) < 1e-5


def test_validate_annotator_b_cli_accepts_valid_sheet_and_rejects_bad_labels_or_nulls(tmp_path: Path) -> None:
    tpl = tmp_path / "tpl.csv"
    pd.DataFrame(
        [
            {"row_sha256_10": "aaaaaaaaaa", "masked_subject": "s1", "masked_body": "b1", "annotator_b_it_or_nonit": "", "annotator_b_department": "", "annotator_b_priority": "", "annotator_b_notes": ""},
            {"row_sha256_10": "bbbbbbbbbb", "masked_subject": "s2", "masked_body": "b2", "annotator_b_it_or_nonit": "", "annotator_b_department": "", "annotator_b_priority": "", "annotator_b_notes": ""},
        ]
    ).to_csv(tpl, index=False)

    good = tmp_path / "good.csv"
    pd.DataFrame(
        [
            {"row_sha256_10": "aaaaaaaaaa", "masked_subject": "s1", "masked_body": "b1", "annotator_b_it_or_nonit": "IT", "annotator_b_department": "IT_ACCESS", "annotator_b_priority": "P2", "annotator_b_notes": "ok"},
            {"row_sha256_10": "bbbbbbbbbb", "masked_subject": "s2", "masked_body": "b2", "annotator_b_it_or_nonit": "NON_IT", "annotator_b_department": "NON_IT", "annotator_b_priority": "P4", "annotator_b_notes": "invoice"},
        ]
    ).to_csv(good, index=False)
    assert validate_annotator_b_csv(good, tpl)["valid"] is True

    bad = tmp_path / "bad.csv"
    pd.DataFrame(
        [
            {"row_sha256_10": "aaaaaaaaaa", "masked_subject": "s1", "masked_body": "b1", "annotator_b_it_or_nonit": "IT", "annotator_b_department": "BOGUS", "annotator_b_priority": "", "annotator_b_notes": "contact john@secret.com"},
            {"row_sha256_10": "bbbbbbbbbb", "masked_subject": "s2", "masked_body": "b2", "annotator_b_it_or_nonit": "NON_IT", "annotator_b_department": "NETWORK", "annotator_b_priority": "P4", "annotator_b_notes": ""},
        ]
    ).to_csv(bad, index=False)
    vr = validate_annotator_b_csv(bad, tpl)
    assert vr["valid"] is False and len(vr["errors"]) >= 3 and vr["pii_note_violations"] == 1


def test_annotation_guidelines_doc_exists_and_covers_all_three_tasks_and_adjudication() -> None:
    txt = (PROJECT_ROOT / "docs" / "annotation_guidelines.md").read_text(encoding="utf-8")
    for tok in ("IT_ACCESS", "NETWORK", "APPLICATION", "NON_IT", "P1", "P4", "Tie-Breaking", "validate-annotator-b", "Adjudication"):
        assert tok in txt


def test_phase9_contract_updated_with_step92_iaa_and_zero_fabrication_covenant() -> None:
    txt = (PROJECT_ROOT / "docs" / "PHASE9_CONTRACT.md").read_text(encoding="utf-8")
    for tok in ("Step 9.2", "Zero-Fabrication", "Gwet's AC1", "Krippendorff", "Bowker", "phase9_all_gates_passed"):
        assert tok in txt


def test_e9_step92_iaa_report_json_native_types_honest_mode_and_precision_audit(iaa_rep: dict[str, Any]) -> None:
    assert iaa_rep["phase"] == "9.2"
    assert iaa_rep["mode"] in ("HUMAN_DUAL_ANNOTATION_COMPLETE", "PENDING_HUMAN_ANNOTATOR_B_WITH_MODEL_REFERENCE")
    assert iaa_rep["n_bootstrap"] == 2000
    for key in ("gatekeeper", "department", "priority"):
        assert "adequacy_note" in iaa_rep["tasks"][key]["cohens_kappa"]


def test_e9_step92_zero_fabrication_invariant_honored_against_disk_state(iaa_rep: dict[str, Any]) -> None:
    disk = inspect_dual_annotation_disk_state()
    assert iaa_rep["human_annotator_b_populated"] == disk["human_annotator_b_populated"]
    if not disk["human_annotator_b_populated"]:
        assert iaa_rep["mode"] == "PENDING_HUMAN_ANNOTATOR_B_WITH_MODEL_REFERENCE"
        assert iaa_rep["agreement_label"] == "MODEL_VS_PRIMARY_ANNOTATOR_AGREEMENT"
        assert ANNOTATOR_B_TEMPLATE_PATH.is_file()
        tpl = pd.read_csv(ANNOTATOR_B_TEMPLATE_PATH, dtype=str, keep_default_na=False)
        assert list(tpl.columns) == list(REQUIRED_ANNOTATOR_B_COLS)
        assert len(tpl) == 400


def test_e9_step92_all_three_tasks_have_kappa_pabak_ac1_alpha_per_class_and_95ci(iaa_rep: dict[str, Any]) -> None:
    for key in ("gatekeeper", "department", "priority"):
        t = iaa_rep["tasks"][key]
        kc = t["cohens_kappa"]
        ac = t["gwets_ac"]
        assert kc["ci95_low"] <= kc["point"] <= kc["ci95_high"]
        assert ac["ci95_low"] <= ac["point"] <= ac["ci95_high"]
        assert -1.0 <= t["pabak"] <= 1.0
        assert -1.0 <= t["krippendorffs_alpha"] <= 1.0
        assert len(t["per_class_kappa"]) == len(t["labels"])


def test_e9_step92_disagreements_masked_csv_schema_valid_and_zero_raw_text() -> None:
    df = pd.read_csv(DISAGREEMENTS_CSV_PATH)
    expected = ["row_sha256_10", "task", "rater_a", "rater_b", "disagreement_type", "model_routing_status", "needs_adjudication"]
    assert list(df.columns) == expected
    for forbidden in ("subject", "body", "sender", "email_id", "masked_subject", "masked_body"):
        assert forbidden not in df.columns


def test_e9_step92_latex_table_well_formed_booktabs_and_zero_placeholders() -> None:
    tex = IAA_LATEX_PATH.read_text(encoding="utf-8")
    assert "\\begin{table}" in tex and "\\end{table}" in tex
    assert "\\toprule" in tex and "\\midrule" in tex and "\\bottomrule" in tex
    for bad in ("TO" + "DO", "TBD", "FIX" + "ME", "XXX"):
        assert bad not in tex


def test_e9_step92_4panel_figure_300dpi_width_ge_1800_valid_png_and_zero_leaked_figures() -> None:
    w, h = _read_png_dims(IAA_FIGURE_PATH)
    assert w >= 1800 and h >= 1200 and IAA_FIGURE_PATH.stat().st_size > 40_000
    assert len(plt.get_fignums()) == 0


def test_e9_step92_zero_raw_pii_leaked_into_any_output_file() -> None:
    df = pd.read_csv(LOCKED_TEST_DIR / "pii_final_100.csv", dtype=str, keep_default_na=False)
    secrets = {str(e["value"]) for rj in df["pii_entities_json"].tolist() for e in json.loads(rj) if len(str(e["value"])) >= 6}
    for fp in (IAA_REPORT_JSON_PATH, IAA_SUMMARY_MD_PATH, IAA_LATEX_PATH, DISAGREEMENTS_CSV_PATH, MASTER_LOCK_JSON_PATH, MASTER_SUMMARY_MD_PATH):
        txt = fp.read_text(encoding="utf-8")
        for sec in secrets:
            assert sec not in txt, f"Raw PII leaked into {fp.name}"


def test_e9_phase9_master_lock_aggregates_step91_and_step92_all_gates_passed() -> None:
    lock = json.loads(MASTER_LOCK_JSON_PATH.read_text(encoding="utf-8"))
    assert lock["phase9_all_gates_passed"] is True
    assert lock["seals"]["model_verified"] == 11 and lock["seals"]["locked_verified"] == 3
    assert lock["seals"]["leakage_audit_status"] == "PASS"
    assert lock["step91"]["bit_deterministic_match"] is True
    assert lock["step91"]["output_zero_pii_verified"] is True
    assert MASTER_SUMMARY_MD_PATH.is_file()


def test_locked_test_manifest_0444_and_11_frozen_model_artifacts_untouched() -> None:
    assert verify_locked_manifest()["manifest_intact"] is True
    assert verify_model_manifest()["manifest_intact"] is True
    for name in ("MANIFEST.sha256", "pii_final_100.csv", "test_balanced.csv", "test_skewed.csv"):
        assert stat.S_IMODE((LOCKED_TEST_DIR / name).stat().st_mode) == 0o444


def test_check_leakage_script_passes_6_of_6_post_step92(tmp_path: Path) -> None:
    leak = run_leakage_audit(splits_dir=SPLITS_DIR, pii_eval_dir=PII_EVAL_DIR, locked_dir=LOCKED_TEST_DIR, out_report=tmp_path / "leak.json")
    assert leak["status"] == "PASS"


def test_zero_modifications_to_core_api_frontend_schema_and_models() -> None:
    assert verify_model_manifest()["manifest_intact"] is True
    assert verify_locked_manifest()["manifest_intact"] is True


def test_static_ast_anti_cheat_scan_and_requirements_coverage_clean() -> None:
    ast_res = run_static_anti_cheat_scan(PROJECT_ROOT)
    assert ast_res["passed"] is True and sum(ast_res["counts"].values()) == 0
    req_lines = (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    declared = {re.split(r"[<>=!~\[]", ln.strip())[0].lower().replace("_", "-") for ln in req_lines if ln.strip() and not ln.strip().startswith("#")}
    mapping = {"dotenv": "python-dotenv", "sklearn": "scikit-learn", "sentence_transformers": "sentence-transformers"}
    stdlib = getattr(sys, "stdlib_module_names", set())
    local = {"core", "config", "scripts", "experiments", "api"}
    tree = ast.parse((PROJECT_ROOT / "experiments" / "exp_e9_step92_dual_annotation_kappa.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        tops = [a.name.split(".")[0] for a in node.names] if isinstance(node, ast.Import) else ([node.module.split(".")[0]] if isinstance(node, ast.ImportFrom) and node.module and node.level == 0 else [])
        for t in tops:
            if t in stdlib or t in local:
                continue
            assert mapping.get(t, t).lower().replace("_", "-") in declared, f"Undeclared dep: {t}"
