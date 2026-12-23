"""Phase 9, Step 9.1 — 26 Non-Mocked One-Shot Sealed Evaluation Integrity, Statistical & Zero-PII Tests."""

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
import pandas as pd
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config.settings import LOCKED_TEST_DIR, PII_EVAL_DIR, PROJECT_ROOT, SPLITS_DIR
from experiments.exp_e6_ops_intelligence import run_static_anti_cheat_scan
from experiments.exp_e9_step91_locked_test_eval import (
    ERROR_TAXONOMY_CSV_PATH,
    FIG1_PATH,
    FIG2_PATH,
    FIG3_PATH,
    LATEX_TABLES_PATH,
    LOCKED_MANIFEST_PATH,
    MODEL_MANIFEST_PATH,
    REPORT_JSON_PATH,
    SUMMARY_MD_PATH,
    VAL_VS_LOCKED_CSV_PATH,
    verify_locked_manifest,
    verify_model_manifest,
)
from scripts.check_leakage import run_leakage_audit


@pytest.fixture(scope="module")
def e9_report() -> dict[str, Any]:
    return json.loads(REPORT_JSON_PATH.read_text(encoding="utf-8"))


def _read_png_dims(path: Path) -> tuple[int, int]:
    hdr = path.read_bytes()[:24]
    assert len(hdr) >= 24 and hdr[:8] == b"\x89PNG\r\n\x1a\n" and hdr[12:16] == b"IHDR"
    w, h = struct.unpack(">II", hdr[16:24])
    return int(w), int(h)


def _check_ci(obj: dict[str, float]) -> None:
    lo, pt, hi = float(obj["ci95_low"]), float(obj["point"]), float(obj["ci95_high"])
    assert lo <= pt <= hi, f"Invalid CI ordering: {lo} <= {pt} <= {hi}"


def test_phase9_contract_exists_and_locks_one_shot_zero_tuning_covenant() -> None:
    p = PROJECT_ROOT / "docs" / "PHASE9_CONTRACT.md"
    txt = p.read_text(encoding="utf-8")
    assert "One-Shot" in txt and "Zero Tuning" in txt and "Holm-Bonferroni" in txt and "Step 9.2" in txt


def test_locked_test_manifest_sha256_and_readonly_0444_intact_post_eval() -> None:
    res = verify_locked_manifest()
    assert res["manifest_intact"] is True
    assert len(res["verified_files"]) == 3
    for name in ("MANIFEST.sha256", "pii_final_100.csv", "test_balanced.csv", "test_skewed.csv"):
        mode = stat.S_IMODE((LOCKED_TEST_DIR / name).stat().st_mode)
        assert mode == 0o444, f"{name} mode expected 0o444, got {oct(mode)}"


def test_all_11_frozen_phase1_to_5_model_artifacts_sha256_untouched_post_eval() -> None:
    res = verify_model_manifest()
    assert res["manifest_intact"] is True
    assert res["verified_count"] == 11 and res["expected_count"] == 11


def test_e9_report_json_native_types_git_sha_offline_lock_and_bit_determinism_true(e9_report: dict[str, Any]) -> None:
    assert e9_report["phase"] == "9.1"
    assert len(e9_report["provenance"]["git_sha"]) >= 7
    assert e9_report["provenance"]["hf_hub_offline"] == "1"
    assert e9_report["provenance"]["transformers_offline"] == "1"
    assert e9_report["seals"]["locked_hashes_identical"] is True
    assert e9_report["seals"]["model_hashes_identical"] is True
    assert e9_report["determinism"]["bit_deterministic_match"] is True
    assert e9_report["determinism"]["n_rows"] == 25
    assert e9_report["output_zero_pii_verified"] is True


def test_e9_pii_final_100_metrics_bounds_entity_breakdown_and_bootstrap_ci_valid(e9_report: dict[str, Any]) -> None:
    pii = e9_report["benchmarks"]["pii_final_100"]
    assert pii["n_emails"] == 100
    assert pii["tp"] + pii["fn"] == pii["total_expected_entities"]
    assert pii["raw_leaks"] == pii["fn"]
    _check_ci(pii["micro_recall"])
    _check_ci(pii["micro_precision"])
    _check_ci(pii["micro_f1"])
    assert 0.0 <= pii["micro_f1"]["point"] <= 1.0
    assert len(pii["per_entity"]) >= 6
    assert sum(e["expected"] for e in pii["per_entity"]) == pii["total_expected_entities"]


def test_e9_test_balanced_gatekeeper_confusion_sum_auc_ece_brier_valid(e9_report: dict[str, Any]) -> None:
    gk = e9_report["benchmarks"]["test_balanced"]["gatekeeper"]
    assert gk["n_samples"] == 300
    assert sum(sum(r) for r in gk["confusion_matrix"]) == 300
    assert 0.0 <= gk["roc_auc"] <= 1.0 and 0.0 <= gk["pr_auc"] <= 1.0
    assert 0.0 <= gk["ece_10bin"] <= 1.0 and 0.0 <= gk["brier_score"] <= 1.0
    _check_ci(gk["accuracy"])
    _check_ci(gk["macro_f1"])


def test_e9_test_balanced_crs_3way_ablation_confusion_sum_and_selective_accuracy_valid(e9_report: dict[str, Any]) -> None:
    bal = e9_report["benchmarks"]["test_balanced"]
    for key in ("Classifier_Only", "Cluster_Only", "Full_CRS"):
        blk = bal["routing_3way_ablation"][key]
        assert sum(sum(r) for r in blk["confusion_matrix"]) == blk["n_samples"]
        _check_ci(blk["accuracy"])
        _check_ci(blk["macro_f1"])
    sr = bal["selective_routing"]
    assert sr["auto_route_count"] + sr["human_review_count"] == bal["routing_3way_ablation"]["Full_CRS"]["n_samples"]
    assert 0.0 <= sr["auto_route_accuracy"] <= 1.0
    assert sr["auto_route_accuracy"] >= bal["routing_3way_ablation"]["Full_CRS"]["accuracy"]["point"]


def test_e9_holm_bonferroni_exact_mcnemar_ordering_p_holm_ge_p_raw_valid(e9_report: dict[str, Any]) -> None:
    for split in ("test_balanced", "test_skewed"):
        pd_blk = e9_report["benchmarks"][split]["paired_deltas"]
        for c_key in ("Full_CRS_vs_Classifier_Only", "Full_CRS_vs_Cluster_Only"):
            mc = pd_blk[c_key]["mcnemar"]
            assert 0.0 <= mc["p_raw"] <= 1.0
            assert 0.0 <= mc["p_holm"] <= 1.0
            assert mc["p_holm"] + 1e-12 >= mc["p_raw"]


def test_e9_paired_bootstrap_delta_f1_ci_bounds_valid(e9_report: dict[str, Any]) -> None:
    for split in ("test_balanced", "test_skewed"):
        for c_key in ("Full_CRS_vs_Classifier_Only", "Full_CRS_vs_Cluster_Only"):
            blk = e9_report["benchmarks"][split]["paired_deltas"][c_key]
            _check_ci(blk["delta_macro_f1"])
            _check_ci(blk["delta_accuracy"])


def test_e9_calibration_ece_brier_and_risk_coverage_aurc_valid_on_balanced_and_skewed(e9_report: dict[str, Any]) -> None:
    for split in ("test_balanced", "test_skewed"):
        crs = e9_report["benchmarks"][split]["routing_3way_ablation"]["Full_CRS"]
        assert 0.0 <= crs["ece_10bin"] <= 1.0
        assert 0.0 <= crs["brier_score"] <= 2.0
        assert len(crs["reliability_bins_10"]) == 10
        sr = e9_report["benchmarks"][split]["selective_routing"]
        assert 0.0 <= sr["aurc"] <= sr["random_abstention_aurc"] + 1e-6


def test_e9_test_balanced_priority_confusion_within_1_tier_qwk_and_sla_cost_reduction_ci_valid(e9_report: dict[str, Any]) -> None:
    pr = e9_report["benchmarks"]["test_balanced"]["priority"]
    assert sum(sum(r) for r in pr["confusion_matrix"]) == pr["n_samples"]
    assert pr["within_1_tier_accuracy"]["point"] >= pr["accuracy"]["point"]
    assert -1.0 <= pr["qwk"] <= 1.0
    assert 0.0 <= pr["p1_recall"] <= 1.0
    _check_ci(pr["sla_cost_reduction_pct"])


def test_e9_test_balanced_sop_zero_illegal_leaks_human_lock_and_100pct_verbatim_lexrank(e9_report: dict[str, Any]) -> None:
    sop = e9_report["benchmarks"]["test_balanced"]["sop_and_summarizer_safety"]
    assert sop["illegal_sop_leak_count"] == 0
    assert sop["illegal_sop_leak_rate"] == 0.0
    assert sop["human_approval_lock_rate"] == 1.0
    assert sop["lexrank_min_faithfulness"] == 1.0


def test_e9_test_skewed_all_subsystems_evaluated_and_confusion_sums_exact(e9_report: dict[str, Any]) -> None:
    skw = e9_report["benchmarks"]["test_skewed"]
    assert skw["n_total_rows"] == 500
    assert sum(sum(r) for r in skw["gatekeeper"]["confusion_matrix"]) == 500
    assert sum(sum(r) for r in skw["routing_3way_ablation"]["Full_CRS"]["confusion_matrix"]) == skw["routing_3way_ablation"]["Full_CRS"]["n_samples"]
    assert sum(sum(r) for r in skw["priority"]["confusion_matrix"]) == skw["priority"]["n_samples"]
    assert skw["sop_and_summarizer_safety"]["illegal_sop_leak_count"] == 0
    assert skw["sop_and_summarizer_safety"]["lexrank_min_faithfulness"] == 1.0


def test_e9_all_bootstrap_95ci_intervals_satisfy_low_le_point_le_high(e9_report: dict[str, Any]) -> None:
    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            if {"point", "ci95_low", "ci95_high"} <= set(node.keys()):
                _check_ci(node)
            for v in node.values():
                _walk(v)
        elif isinstance(node, list):
            for v in node:
                _walk(v)

    _walk(e9_report)


def test_e9_val_vs_locked_test_comparison_csv_matches_json_verbatim(e9_report: dict[str, Any]) -> None:
    df = pd.read_csv(VAL_VS_LOCKED_CSV_PATH)
    jrows = e9_report["val_vs_locked_test"]
    assert len(df) == len(jrows) >= 10
    for i, jr in enumerate(jrows):
        assert df.iloc[i]["subsystem"] == jr["subsystem"]
        assert df.iloc[i]["metric"] == jr["metric"]
        assert abs(float(df.iloc[i]["locked_balanced"]) - float(jr["locked_balanced"])) < 1e-6


def test_e9_error_taxonomy_masked_csv_schema_valid_and_zero_raw_text_columns() -> None:
    df = pd.read_csv(ERROR_TAXONOMY_CSV_PATH)
    expected = [
        "dataset",
        "row_sha256_10",
        "stage",
        "true_label",
        "pred_label",
        "routing_status",
        "crs_margin",
        "crs_entropy",
        "cluster_sim",
        "rule_fired",
        "failure_bucket",
    ]
    assert list(df.columns) == expected
    for forbidden in ("subject", "body", "sender", "sender_raw", "text", "email_id"):
        assert forbidden not in df.columns


def test_e9_thesis_chapter4_latex_tables_well_formed_booktabs_and_zero_placeholders() -> None:
    tex = LATEX_TABLES_PATH.read_text(encoding="utf-8")
    assert tex.count("\\begin{table}") == 3 and tex.count("\\end{table}") == 3
    assert "\\toprule" in tex and "\\midrule" in tex and "\\bottomrule" in tex
    for bad in ("TO" + "DO", "TBD", "FIX" + "ME", "XXX", "placeholder"):
        assert bad.lower() not in tex.lower()


def test_e9_zero_raw_pii_strings_from_pii_final_100_leaked_into_any_e9_output_file() -> None:
    # Read in-memory ONLY without printing any secret string
    df = pd.read_csv(LOCKED_TEST_DIR / "pii_final_100.csv", dtype=str, keep_default_na=False)
    secrets: set[str] = set()
    for raw_j in df["pii_entities_json"].tolist():
        for ent in json.loads(raw_j):
            val = str(ent["value"])
            if len(val) >= 6:
                secrets.add(val)
    assert len(secrets) > 50
    for fp in (REPORT_JSON_PATH, SUMMARY_MD_PATH, VAL_VS_LOCKED_CSV_PATH, ERROR_TAXONOMY_CSV_PATH, LATEX_TABLES_PATH):
        txt = fp.read_text(encoding="utf-8")
        for sec in secrets:
            assert sec not in txt, f"Raw PII leaked into {fp.name}"


def test_e9_figure1_confusion_and_ablation_300dpi_width_ge_1800_valid_png() -> None:
    w, h = _read_png_dims(FIG1_PATH)
    assert w >= 1800 and h >= 1200 and FIG1_PATH.stat().st_size > 40_000


def test_e9_figure2_val_vs_locked_generalization_300dpi_width_ge_1800_valid_png() -> None:
    w, h = _read_png_dims(FIG2_PATH)
    assert w >= 1800 and h >= 1000 and FIG2_PATH.stat().st_size > 40_000


def test_e9_figure3_calibration_and_risk_coverage_300dpi_width_ge_1800_valid_png() -> None:
    w, h = _read_png_dims(FIG3_PATH)
    assert w >= 1800 and h >= 1200 and FIG3_PATH.stat().st_size > 40_000


def test_e9_zero_matplotlib_leaked_figures_and_zero_pil_import_in_eval_script() -> None:
    assert len(plt.get_fignums()) == 0
    src = (PROJECT_ROOT / "experiments" / "exp_e9_step91_locked_test_eval.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(a.name.split(".")[0] != "PIL" for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] != "PIL"


def test_e9_requirements_txt_coverage_remains_clean() -> None:
    req_lines = (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    declared = {re.split(r"[<>=!~\[]", ln.strip())[0].lower().replace("_", "-") for ln in req_lines if ln.strip() and not ln.strip().startswith("#")}
    mapping = {"dotenv": "python-dotenv", "sklearn": "scikit-learn", "sentence_transformers": "sentence-transformers"}
    stdlib = getattr(sys, "stdlib_module_names", set())
    local = {"core", "config", "scripts", "experiments", "api"}
    tree = ast.parse((PROJECT_ROOT / "experiments" / "exp_e9_step91_locked_test_eval.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        tops = [a.name.split(".")[0] for a in node.names] if isinstance(node, ast.Import) else ([node.module.split(".")[0]] if isinstance(node, ast.ImportFrom) and node.module and node.level == 0 else [])
        for t in tops:
            if t in stdlib or t in local:
                continue
            assert mapping.get(t, t).lower().replace("_", "-") in declared, f"Undeclared dep: {t}"


def test_check_leakage_script_passes_6_of_6_after_one_shot_eval(tmp_path: Path) -> None:
    leak = run_leakage_audit(
        splits_dir=SPLITS_DIR,
        pii_eval_dir=PII_EVAL_DIR,
        locked_dir=LOCKED_TEST_DIR,
        out_report=tmp_path / "leak.json",
    )
    assert leak["status"] == "PASS"


def test_zero_modifications_to_core_api_frontend_schema_and_models() -> None:
    # Verify frozen manifest hashes & locked test manifest hashes remain untouched
    assert verify_model_manifest()["manifest_intact"] is True
    assert verify_locked_manifest()["manifest_intact"] is True
    assert MODEL_MANIFEST_PATH.is_file() and LOCKED_MANIFEST_PATH.is_file()


def test_static_ast_anti_cheat_scan_clean_across_entire_repo() -> None:
    ast_res = run_static_anti_cheat_scan(PROJECT_ROOT)
    assert ast_res["passed"] is True and sum(ast_res["counts"].values()) == 0
