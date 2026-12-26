"""Phase 10, Step 10.3 — 28 Non-Mocked Release-Readiness & Tamper-Detection Tests."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path

from scripts.verify_release_ready import (
    APPSEC_FUZZER_FIX_IDS,
    LATEX_CHAPTER4_FILES,
    PROJECT_ROOT,
    compute_release_bundle_sha256,
    gate_1_model_manifests_intact,
    gate_2_locked_test_and_leakage_6_of_6,
    gate_3_phase7_8_9_master_seals_green,
    gate_4_all_figures_valid_high_res_png,
    gate_5_frontend_offline_zero_cdn_and_hygiene,
    gate_6_zero_broken_links_and_balanced_fences,
    gate_7_cross_doc_json_parity_and_structure,
    gate_8_zero_raw_pii_across_all_docs_and_tables,
    gate_9_machine_portability_zero_absolute_paths,
    gate_10_secret_scan_large_file_and_repo_hygiene,
    gate_12_static_ast_and_requirements_coverage_clean,
    gate_13_changelog_v1_0_0_present_and_consistent,
    gate_14_canonical_deterministic_release_bundle_sha256,
    run_all_gates,
)

RELEASE_MANIFEST_PATH = PROJECT_ROOT / "results" / "tables" / "phase10_release_manifest.json"
RELEASE_SUMMARY_PATH = PROJECT_ROOT / "results" / "tables" / "phase10_release_summary.md"


def test_phase10_contract_exists_and_locks_steps_101_102_103() -> None:
    path = PROJECT_ROOT / "docs" / "PHASE10_CONTRACT.md"
    assert path.is_file()
    txt = path.read_text(encoding="utf-8")
    for token in ("Step 10.1", "Step 10.2", "Step 10.3", "v1.0.0", "release_bundle_sha256"):
        assert token in txt, f"Missing token in PHASE10_CONTRACT.md: {token}"


def test_changelog_v1_0_0_exists_keep_a_changelog_format_and_four_fuzzer_fixes() -> None:
    res = gate_13_changelog_v1_0_0_present_and_consistent(PROJECT_ROOT)
    assert res["passed"] is True, res
    assert res["appsec_fixes_verified"] == len(APPSEC_FUZZER_FIX_IDS)


def test_readme_exists_has_mermaid_quickstart_figures_and_no_placeholders() -> None:
    txt = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    assert "```mermaid" in txt
    assert "run_complaint_pulse.py" in txt
    assert "results/figures/" in txt
    assert "977 / 977" in txt
    assert "--engine v2" in txt
    for bad in ("TO" + "DO", "FIX" + "ME", "T" + "BD", "Coming " + "Soon"):
        assert re.search(rf"\b{re.escape(bad)}\b", txt, re.I) is None


def test_architecture_and_security_doc_covers_trust_boundaries_owasp_wal_and_four_fuzzer_fixes() -> None:
    txt = (PROJECT_ROOT / "docs" / "ARCHITECTURE_AND_SECURITY.md").read_text(encoding="utf-8")
    for token in ("TB-1", "TB-5", "OWASP", "SQLite WAL", "sequenceDiagram", "C08-03", "C11-02", "C12-05", "C10-08"):
        assert token in txt, f"Missing token in ARCHITECTURE_AND_SECURITY.md: {token}"


def test_thesis_chapter4_doc_has_rq1_to_rq5_sections_41_to_410_and_threats_to_validity() -> None:
    txt = (PROJECT_ROOT / "docs" / "THESIS_CHAPTER4_FINAL_RESULTS.md").read_text(encoding="utf-8")
    for i in range(1, 6):
        assert f"RQ{i}" in txt
    for i in range(1, 12):
        assert re.search(rf"\b4\.{i}\b", txt) is not None
    assert "Threats to Validity" in txt


def test_viva_doc_has_5min_script_whiteboard_formulas_10slide_ppt_and_30_questions() -> None:
    txt = (PROJECT_ROOT / "docs" / "VIVA_5MIN_DEMO_AND_QA.md").read_text(encoding="utf-8")
    assert "0:00" in txt and "5:00" in txt
    assert "Whiteboard" in txt
    assert "10-Slide" in txt or "Slide 10" in txt
    for i in range(1, 36):
        assert re.search(rf"\bQ{i}\b", txt) is not None, f"Missing Q{i}"


def test_viva_code_jump_map_paths_all_exist_on_disk() -> None:
    txt = (PROJECT_ROOT / "docs" / "VIVA_5MIN_DEMO_AND_QA.md").read_text(encoding="utf-8")
    paths = sorted(set(re.findall(r"`((?:core|api|frontend|scripts|experiments|config)/[A-Za-z0-9_./-]+)`", txt)))
    assert len(paths) >= 15
    missing = [p for p in paths if not (PROJECT_ROOT / p).exists()]
    assert missing == [], f"Missing code-jump paths: {missing}"


def test_zero_broken_relative_markdown_links_and_balanced_fences_across_all_docs() -> None:
    res = gate_6_zero_broken_links_and_balanced_fences(PROJECT_ROOT)
    assert res["passed"] is True, res
    assert res["broken_links"] == []
    assert res["unbalanced_fences"] == []


def test_zero_external_cdn_or_badge_urls_across_readme_changelog_and_docs() -> None:
    res = gate_6_zero_broken_links_and_balanced_fences(PROJECT_ROOT)
    assert res["cdn_urls"] == [], res


def test_cross_doc_verbatim_metric_parity_matches_e9_e8_and_phase7_jsons() -> None:
    res = gate_7_cross_doc_json_parity_and_structure(PROJECT_ROOT)
    assert res["passed"] is True, res


def test_all_three_chapter4_latex_tables_exist_valid_booktabs_and_zero_placeholders() -> None:
    assert len(LATEX_CHAPTER4_FILES) == 4
    for rel in LATEX_CHAPTER4_FILES:
        path = PROJECT_ROOT / rel
        assert path.is_file(), f"Missing LaTeX table: {rel}"
        txt = path.read_text(encoding="utf-8")
        assert "\\toprule" in txt and "\\midrule" in txt and "\\bottomrule" in txt
        for bad in ("TO" + "DO", "FIX" + "ME", "T" + "BD"):
            assert re.search(rf"\b{re.escape(bad)}\b", txt) is None


def test_zero_raw_pii_from_pii_final_100_leaked_into_readme_changelog_docs_or_tables() -> None:
    res = gate_8_zero_raw_pii_across_all_docs_and_tables(PROJECT_ROOT)
    assert res["passed"] is True, f"PII leak detected: files={res['matched_files']}, count={res['match_count']}"
    assert res["raw_tokens_scanned"] > 0
    assert res["match_count"] == 0


def test_machine_portability_zero_hardcoded_absolute_paths_in_docs_and_latex() -> None:
    res = gate_9_machine_portability_zero_absolute_paths(PROJECT_ROOT)
    assert res["passed"] is True, res
    assert res["hit_count"] == 0


def test_secret_scan_large_file_and_repo_hygiene_clean() -> None:
    res = gate_10_secret_scan_large_file_and_repo_hygiene(PROJECT_ROOT)
    assert res["passed"] is True, res


def test_all_results_figures_valid_png_width_ge_1500_via_stdlib_ihdr() -> None:
    res = gate_4_all_figures_valid_high_res_png(PROJECT_ROOT)
    assert res["passed"] is True, res
    assert res["figure_count"] >= 31


def test_frontend_dist_offline_zero_cdn_and_src_security_hygiene_clean() -> None:
    res = gate_5_frontend_offline_zero_cdn_and_hygiene(PROJECT_ROOT)
    assert res["passed"] is True, res
    assert res["cdn_hits"] == []
    assert res["src_hygiene_hits"] == []
    assert res["asset_count"] >= 2


def test_all_11_frozen_model_artifacts_and_phase6_manifest_sha256_intact() -> None:
    res = gate_1_model_manifests_intact(PROJECT_ROOT)
    assert res["passed"] is True, res
    assert res["phase1_to_5_verified"] == 11
    assert res["phase1_to_5_expected"] == 11
    assert res["v2_verified"] == 4
    assert res["v2_expected"] == 4


def test_locked_test_manifest_3_of_3_sha256_and_readonly_0444_intact() -> None:
    res = gate_2_locked_test_and_leakage_6_of_6(PROJECT_ROOT)
    assert res["passed"] is True, res
    assert res["locked_verified_count"] == 3
    locked_dir = PROJECT_ROOT / "data" / "locked_test"
    for name in ("MANIFEST.sha256", "pii_final_100.csv", "test_balanced.csv", "test_skewed.csv"):
        assert stat.S_IMODE((locked_dir / name).stat().st_mode) == 0o444


def test_phase7_phase8_phase9_master_seals_all_green() -> None:
    res = gate_3_phase7_8_9_master_seals_green(PROJECT_ROOT)
    assert res["passed"] is True, res
    assert res["phase7_status"] == "PASS"
    assert res["phase8_all_gates_passed"] is True
    assert res["phase9_all_gates_passed"] is True


def test_verify_release_ready_skip_smoke_mode_passes_all_14_gates_cleanly() -> None:
    manifest = run_all_gates(PROJECT_ROOT, skip_smoke=True, write_outputs=False)
    assert manifest["all_14_gates_passed"] is True, manifest["gates"]
    assert manifest["gates_passed"] == 14
    assert manifest["gates_total"] == 14
    assert manifest["smoke_skipped"] is True


def test_phase10_release_manifest_json_all_14_gates_passed_smoke_executed_and_native_types() -> None:
    assert RELEASE_MANIFEST_PATH.is_file(), "Run scripts/verify_release_ready.py first"
    raw = json.loads(RELEASE_MANIFEST_PATH.read_text(encoding="utf-8"))
    assert raw["release_version"] == "2.0.0"
    assert raw["all_14_gates_passed"] is True
    assert raw["smoke_skipped"] is False
    assert raw["gates_passed"] == 14
    assert raw["gates_total"] == 14
    assert isinstance(raw["release_bundle_sha256"], str) and len(raw["release_bundle_sha256"]) == 64
    assert type(raw["offline_mode"]) is bool
    assert len(raw["gates"]) == 14
    for gate in raw["gates"]:
        assert type(gate["passed"]) is bool
        assert gate["passed"] is True


def test_phase10_release_summary_md_exists_and_zero_placeholders() -> None:
    assert RELEASE_SUMMARY_PATH.is_file(), "Run scripts/verify_release_ready.py first"
    txt = RELEASE_SUMMARY_PATH.read_text(encoding="utf-8")
    assert "PASS (14/14 GATES)" in txt
    assert "release_bundle_sha256" in txt
    for bad in ("TO" + "DO", "FIX" + "ME", "T" + "BD", "Coming " + "Soon"):
        assert re.search(rf"\b{re.escape(bad)}\b", txt, re.I) is None


def test_canonical_release_bundle_sha256_idempotent_and_matches_current_disk_state() -> None:
    gate = gate_14_canonical_deterministic_release_bundle_sha256(PROJECT_ROOT)
    assert gate["passed"] is True, gate
    assert gate["idempotent_match"] is True
    saved = json.loads(RELEASE_MANIFEST_PATH.read_text(encoding="utf-8"))
    live = compute_release_bundle_sha256(PROJECT_ROOT)
    assert saved["release_bundle_sha256"] == live["release_bundle_sha256"]


def test_launcher_check_only_exits_0_under_offline_flags() -> None:
    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "run_complaint_pulse.py"), "--check-only"],
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "PREFLIGHT_OK" in proc.stdout


def test_check_leakage_6_of_6_static_ast_zero_violations_and_requirements_100pct() -> None:
    leak_proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "check_leakage.py")],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert leak_proc.returncode == 0, leak_proc.stderr
    leak_json = json.loads(leak_proc.stdout)
    assert leak_json["status"] == "PASS" and len(leak_json["checks"]) == 6

    g12 = gate_12_static_ast_and_requirements_coverage_clean(PROJECT_ROOT)
    assert g12["passed"] is True, g12
    assert g12["ast_violation_count"] == 0
    assert g12["undeclared_deps"] == []
    assert g12["pil_imports"] == []


def test_tamper_detection_gate6_fails_closed_on_broken_markdown_link_in_tmp_copy(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "README.md").write_text("# Demo\n\nBroken [link](docs/does_not_exist.md).\n", encoding="utf-8")
    res = gate_6_zero_broken_links_and_balanced_fences(tmp_path)
    assert res["passed"] is False
    assert any("does_not_exist.md" in item for item in res["broken_links"])


def test_tamper_detection_gate8_fails_closed_on_injected_pii_canary_in_tmp_copy(tmp_path: Path) -> None:
    canary_email = "canary.tamper.user" + "@example.invalid"
    pii_csv = tmp_path / "data" / "locked_test" / "pii_final_100.csv"
    pii_csv.parent.mkdir(parents=True)
    with pii_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["email_id", "sender_raw", "subject", "body", "pii_entities_json"])
        writer.writeheader()
        writer.writerow(
            {
                "email_id": "E-TAMPER-1",
                "sender_raw": canary_email,
                "subject": "Reset request",
                "body": f"Please contact {canary_email}.",
                "pii_entities_json": json.dumps([{"type": "EMAIL", "value": canary_email}]),
            }
        )
    (tmp_path / "README.md").write_text(f"# Leak\nContact {canary_email}\n", encoding="utf-8")
    res = gate_8_zero_raw_pii_across_all_docs_and_tables(tmp_path, pii_csv=pii_csv)
    assert res["passed"] is False
    assert res["match_count"] >= 1
    assert "README.md" in res["matched_files"]


def test_tamper_detection_gate1_fails_closed_on_corrupted_artifact_sha256_in_tmp_copy(tmp_path: Path) -> None:
    m1_src = PROJECT_ROOT / "results" / "models" / "PHASE1_TO_5_ARTIFACT_MANIFEST.json"
    m1_data = json.loads(m1_src.read_text(encoding="utf-8"))
    for entry in m1_data["artifacts"]:
        src = PROJECT_ROOT / entry["path"]
        dst = tmp_path / entry["path"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    # Tamper with one byte of the first artifact file in the isolated tmp copy
    first_rel = m1_data["artifacts"][0]["path"]
    tampered = tmp_path / first_rel
    raw = bytearray(tampered.read_bytes())
    raw[0] ^= 0xFF
    tampered.write_bytes(bytes(raw))
    assert hashlib.sha256(tampered.read_bytes()).hexdigest() != m1_data["artifacts"][0]["sha256"]

    (tmp_path / "results" / "models" / "PHASE1_TO_5_ARTIFACT_MANIFEST.json").write_text(
        json.dumps(m1_data), encoding="utf-8"
    )
    m6_dst = tmp_path / "results" / "models" / "PHASE6_HARDENING_MANIFEST.json"
    shutil.copy2(PROJECT_ROOT / "results" / "models" / "PHASE6_HARDENING_MANIFEST.json", m6_dst)

    res = gate_1_model_manifests_intact(tmp_path)
    assert res["passed"] is False
    assert any(f"SHA_MISMATCH:{first_rel}" == err for err in res["errors"])
