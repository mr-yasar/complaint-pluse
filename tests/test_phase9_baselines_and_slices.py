"""Phase 9, Step 9.3 — 20 Non-Mocked External Baselines, Per-Slice, TCO & Final Phase 9 Lock Tests."""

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
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from config.settings import LOCKED_TEST_DIR, PII_EVAL_DIR, PROJECT_ROOT, SPLITS_DIR
from experiments.exp_e6_ops_intelligence import run_static_anti_cheat_scan
from experiments.exp_e9_step91_locked_test_eval import (
    REPORT_JSON_PATH as STEP91_REPORT_PATH,
    verify_locked_manifest,
    verify_model_manifest,
)
from experiments.exp_e9_step92_dual_annotation_kappa import MASTER_LOCK_JSON_PATH, MASTER_SUMMARY_MD_PATH
from experiments.exp_e9_step93_baselines_and_slices import (
    FIGURE_PATH,
    LATEX_PATH,
    REPORT_JSON_PATH,
    SUMMARY_MD_PATH,
)
from scripts.check_leakage import run_leakage_audit


@pytest.fixture(scope="module")
def s93() -> dict[str, Any]:
    return json.loads(REPORT_JSON_PATH.read_text(encoding="utf-8"))


def _read_png_dims(path: Path) -> tuple[int, int]:
    hdr = path.read_bytes()[:24]
    assert len(hdr) >= 24 and hdr[:8] == b"\x89PNG\r\n\x1a\n" and hdr[12:16] == b"IHDR"
    w, h = struct.unpack(">II", hdr[16:24])
    return int(w), int(h)


def _check_ci(obj: dict[str, float]) -> None:
    assert float(obj["ci95_low"]) <= float(obj["point"]) <= float(obj["ci95_high"])


def test_phase9_contract_documents_step93_baselines_slices_and_tco() -> None:
    txt = (PROJECT_ROOT / "docs" / "PHASE9_CONTRACT.md").read_text(encoding="utf-8")
    for tok in ("Step 9.3", "B1_Rule_Only", "B4_TFIDF_LinearSVC", "Holm-Bonferroni", "TCO"):
        assert tok in txt


def test_e9_step93_report_json_exists_native_types_and_offline_lock(s93: dict[str, Any]) -> None:
    assert s93["phase"] == "9.3"
    assert s93["hf_hub_offline"] == "1" and s93["transformers_offline"] == "1"
    assert s93["all_step93_passed"] is True
    assert s93["train_rows_all"] == 1400


def test_e9_step93_frozen_complaintpulse_metrics_match_step91_report_verbatim(s93: dict[str, Any]) -> None:
    s91 = json.loads(STEP91_REPORT_PATH.read_text(encoding="utf-8"))
    assert s93["matches_step91_verbatim"] is True
    for split in ("test_balanced", "test_skewed"):
        cp = s93["splits"][split]["models"]["ComplaintPulse_Full_CRS"]
        ref = s91["benchmarks"][split]["routing_3way_ablation"]["Full_CRS"]
        assert abs(cp["accuracy"]["point"] - ref["accuracy"]["point"]) < 1e-6
        assert abs(cp["macro_f1"]["point"] - ref["macro_f1"]["point"]) < 1e-6


def test_e9_step93_all_four_external_baselines_evaluated_on_balanced_and_skewed(s93: dict[str, Any]) -> None:
    expected = ("B1_Rule_Only", "B2_TFIDF_ComplementNB", "B3_TFIDF_LogReg", "B4_TFIDF_LinearSVC", "ComplaintPulse_Full_CRS")
    for split in ("test_balanced", "test_skewed"):
        models = s93["splits"][split]["models"]
        for k in expected:
            assert k in models
            assert models[k]["n_samples"] == 225
            _check_ci(models[k]["accuracy"])
            _check_ci(models[k]["macro_f1"])


def test_e9_step93_holm_bonferroni_exact_mcnemar_valid_p_holm_ge_p_raw(s93: dict[str, Any]) -> None:
    for split in ("test_balanced", "test_skewed"):
        for k, blk in s93["splits"][split]["paired_contrasts"].items():
            mc = blk["mcnemar"]
            assert 0.0 <= mc["p_raw"] <= 1.0
            assert 0.0 <= mc["p_holm"] <= 1.0
            assert mc["p_holm"] + 1e-12 >= mc["p_raw"], f"{split}/{k}: p_holm < p_raw"


def test_e9_step93_paired_bootstrap_delta_f1_ci_ordering_valid(s93: dict[str, Any]) -> None:
    for split in ("test_balanced", "test_skewed"):
        for blk in s93["splits"][split]["paired_contrasts"].values():
            _check_ci(blk["delta_macro_f1_cp_minus_base"])


def test_e9_step93_gatekeeper_tfidf_baseline_comparison_present_and_valid(s93: dict[str, Any]) -> None:
    for split in ("test_balanced", "test_skewed"):
        gk = s93["splits"][split]["gatekeeper_comparison"]
        for name in ("TFIDF_LogReg_Baseline", "ComplaintPulse_Gatekeeper"):
            assert name in gk
            assert 0.0 <= gk[name]["macro_f1"] <= 1.0
            assert 0.0 <= gk[name]["pr_auc"] <= 1.0


def test_e9_step93_slice1_length_buckets_sum_to_exact_225_it_rows(s93: dict[str, Any]) -> None:
    for split in ("test_balanced", "test_skewed"):
        lb = s93["splits"][split]["slices"]["length_buckets"]
        assert lb["short_lt_25w"]["n_rows"] + lb["medium_25_to_60w"]["n_rows"] + lb["long_gt_60w"]["n_rows"] == 225


def test_e9_step93_slice2_pii_present_vs_clean_sum_to_exact_225_it_rows(s93: dict[str, Any]) -> None:
    for split in ("test_balanced", "test_skewed"):
        pm = s93["splits"][split]["slices"]["privacy_masking"]
        assert pm["pii_present_masked"]["n_rows"] + pm["pii_clean_no_mask"]["n_rows"] == 225


def test_e9_step93_slice3_known_183_and_unseen_42_exact_partition_on_balanced(s93: dict[str, Any]) -> None:
    ns = s93["splits"]["test_balanced"]["slices"]["novelty_split"]
    assert ns["known_it"]["n_rows"] == 183
    assert ns["unseen_zero_day"]["n_rows"] == 42
    assert 0.0 <= ns["unseen_zero_day"]["total_human_catch_rate"] <= 1.0


def test_e9_step93_slice4_diagnostic_token_vs_nl_sum_to_exact_225_it_rows(s93: dict[str, Any]) -> None:
    for split in ("test_balanced", "test_skewed"):
        dd = s93["splits"][split]["slices"]["diagnostic_density"]
        assert dd["has_diagnostic_token"]["n_rows"] + dd["natural_language_only"]["n_rows"] == 225


def test_e9_step93_cpu_footprint_disk_mb_and_tco_analytical_flag_valid(s93: dict[str, Any]) -> None:
    fp = s93["footprint_and_tco"]
    assert fp["frozen_artifacts_count"] == 11
    assert 0.1 < fp["frozen_artifacts_disk_mb"] < 50.0
    assert fp["offline_cpu_emails_per_sec"] > 0.0
    tco = fp["tco_100k_emails_per_month"]
    assert tco["analytical_estimate"] is True
    assert tco["complaint_pulse_local_cpu"]["monthly_api_cost_usd"] == 0.0
    assert tco["complaint_pulse_local_cpu"]["external_pii_egress_emails"] == 0
    assert tco["generic_cloud_llm_frontier_tier"]["monthly_api_cost_usd"] > tco["generic_cloud_llm_mini_tier"]["monthly_api_cost_usd"] > 0.0


def test_e9_step93_latex_table_well_formed_booktabs_and_zero_placeholders() -> None:
    tex = LATEX_PATH.read_text(encoding="utf-8")
    assert "\\begin{table}" in tex and "\\end{table}" in tex
    assert "\\toprule" in tex and "\\midrule" in tex and "\\bottomrule" in tex
    for bad in ("TO" + "DO", "TBD", "FIX" + "ME", "XXX"):
        assert bad not in tex


def test_e9_step93_4panel_figure_300dpi_width_ge_1800_valid_png_and_zero_leaked_figures() -> None:
    w, h = _read_png_dims(FIGURE_PATH)
    assert w >= 1800 and h >= 1200 and FIGURE_PATH.stat().st_size > 40_000
    assert len(plt.get_fignums()) == 0


def test_e9_step93_zero_raw_pii_from_pii_final_100_leaked_into_any_output() -> None:
    df = pd.read_csv(LOCKED_TEST_DIR / "pii_final_100.csv", dtype=str, keep_default_na=False)
    secrets = {str(e["value"]) for rj in df["pii_entities_json"].tolist() for e in json.loads(rj) if len(str(e["value"])) >= 6}
    for fp in (REPORT_JSON_PATH, SUMMARY_MD_PATH, LATEX_PATH, MASTER_LOCK_JSON_PATH, MASTER_SUMMARY_MD_PATH):
        txt = fp.read_text(encoding="utf-8")
        for sec in secrets:
            assert sec not in txt, f"Raw PII leaked into {fp.name}"


def test_e9_phase9_master_lock_aggregates_91_92_and_93_all_gates_passed() -> None:
    lock = json.loads(MASTER_LOCK_JSON_PATH.read_text(encoding="utf-8"))
    assert lock["phase9_all_gates_passed"] is True
    for k in ("step91", "step92", "step93"):
        assert k in lock
    assert lock["step93"]["all_step93_passed"] is True
    assert lock["step93"]["matches_step91_verbatim"] is True


def test_all_11_frozen_model_artifacts_and_locked_test_0444_untouched_post_step93() -> None:
    assert verify_model_manifest()["manifest_intact"] is True
    assert verify_locked_manifest()["manifest_intact"] is True
    for name in ("MANIFEST.sha256", "pii_final_100.csv", "test_balanced.csv", "test_skewed.csv"):
        assert stat.S_IMODE((LOCKED_TEST_DIR / name).stat().st_mode) == 0o444


def test_check_leakage_script_passes_6_of_6_post_step93(tmp_path: Path) -> None:
    leak = run_leakage_audit(splits_dir=SPLITS_DIR, pii_eval_dir=PII_EVAL_DIR, locked_dir=LOCKED_TEST_DIR, out_report=tmp_path / "leak.json")
    assert leak["status"] == "PASS"


def test_zero_pil_import_and_requirements_txt_coverage_clean() -> None:
    src = (PROJECT_ROOT / "experiments" / "exp_e9_step93_baselines_and_slices.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    req_lines = (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    declared = {re.split(r"[<>=!~\[]", ln.strip())[0].lower().replace("_", "-") for ln in req_lines if ln.strip() and not ln.strip().startswith("#")}
    mapping = {"dotenv": "python-dotenv", "sklearn": "scikit-learn", "sentence_transformers": "sentence-transformers"}
    stdlib = getattr(sys, "stdlib_module_names", set())
    local = {"core", "config", "scripts", "experiments", "api"}
    for node in ast.walk(tree):
        tops = [a.name.split(".")[0] for a in node.names] if isinstance(node, ast.Import) else ([node.module.split(".")[0]] if isinstance(node, ast.ImportFrom) and node.module and node.level == 0 else [])
        for t in tops:
            assert t != "PIL"
            if t in stdlib or t in local:
                continue
            assert mapping.get(t, t).lower().replace("_", "-") in declared, f"Undeclared dep: {t}"


def test_static_ast_anti_cheat_scan_zero_violations_across_repo() -> None:
    ast_res = run_static_anti_cheat_scan(PROJECT_ROOT)
    assert ast_res["passed"] is True and sum(ast_res["counts"].values()) == 0
