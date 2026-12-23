"""Phase 8, Step 8.3 — 22 Non-Mocked Live-Uvicorn Adversarial Fuzzer, Collateral & Master Seal Tests."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import closing
from pathlib import Path
from typing import Any

import httpx
import matplotlib
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from config.settings import LOCKED_TEST_DIR, PII_EVAL_DIR, PROJECT_ROOT, RESULTS_FIGURES_DIR, RESULTS_TABLES_DIR, SPLITS_DIR
from core.pipeline_engine import ComplaintPulseEngine
from experiments.exp_e6_ops_intelligence import run_static_anti_cheat_scan
from experiments.exp_e8_step83_fuzzer_and_seal import (
    COLLATERAL_P95_CEILING_MS,
    FIGURE2_PATH,
    FUZZ_CANARIES,
    FUZZER_REPORT_PATH,
    MANIFEST_PATH,
    MASTER_VERDICT_PATH,
    NEURAL_20KB_INTAKE_CEILING_MS,
    REDOS_CEILING_MS,
    SEAL_SUMMARY_MD_PATH,
    STEP81_REPORT_PATH,
    STEP82_REPORT_PATH,
    _base_settings,
    _build_probe_specs,
    _execute_single_probe,
    _has_canary,
    _live_uvicorn,
    _scan_files_for_canaries,
    _seed_fuzzer_state,
    _seed_temp_registry,
    _validate_jsonl_files,
    verify_frozen_artifact_manifest,
)
from scripts.check_leakage import run_leakage_audit


@pytest.fixture(scope="module")
def fuzz_env(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    td = tmp_path_factory.mktemp("step83_fuzz_suite")
    engine = ComplaintPulseEngine(prewarm=True)
    reg = _seed_temp_registry(td / "reg", td / "reg_files")
    cfg = _base_settings(td, "fuzz_pytest", registry_dir=reg.registry_dir)
    t_before = threading.active_count()
    stop_ev = threading.Event()
    legit_rows: list[dict[str, Any]] = []
    legit_rbac_leaks = 0
    all_results: list[dict[str, Any]] = []

    with _live_uvicorn(cfg, engine) as (base_url, port, app):
        app.state.app_state.registry = reg
        ctx = _seed_fuzzer_state(base_url)
        probes = _build_probe_specs(ctx)
        acc_h = {"Authorization": f"Bearer {ctx['tokens']['acc_officer']}"}

        def _collateral() -> None:
            nonlocal legit_rbac_leaks
            idx = 0
            with httpx.Client(base_url=base_url, timeout=10.0) as c:
                while not stop_ev.is_set() or len(legit_rows) < 32:
                    t0 = time.perf_counter()
                    slot = idx % 4
                    idx += 1
                    if slot == 0:
                        r = c.get("/api/v1/tickets", headers=acc_h)
                    elif slot == 1:
                        r = c.get("/api/v1/queue/summary", headers=acc_h)
                    elif slot == 2:
                        r = c.get("/health")
                    else:
                        r = c.get("/ready")
                    lat_ms = (time.perf_counter() - t0) * 1000.0
                    if slot == 0 and r.status_code == 200:
                        for it in r.json().get("items", []):
                            if str(it.get("final_dept") or it.get("predicted_dept")) != "IT_ACCESS":
                                legit_rbac_leaks += 1
                    legit_rows.append(
                        {"status_code": int(r.status_code), "latency_ms": lat_ms, "has_pii": _has_canary(r.text)}
                    )
                    time.sleep(0.015)

        ct = threading.Thread(target=_collateral, daemon=True)
        ct.start()
        time.sleep(0.05)
        try:
            for spec in probes:
                all_results.append(_execute_single_probe(spec, base_url, port, ctx))
        finally:
            stop_ev.set()
            ct.join(timeout=15.0)

        with httpx.Client(base_url=base_url, timeout=10.0) as c:
            post_ready = int(c.get("/ready").status_code)
        pool_ref = app.state.app_state.pool

    active_conns = int(pool_ref.active_connection_count())
    thread_delta = max(0, threading.active_count() - t_before)
    jsonl_files = sorted(cfg.log_path.parent.glob(f"{cfg.log_path.name}*"))
    total_jsonl, corrupt_jsonl = _validate_jsonl_files(jsonl_files)
    disk_pii = _scan_files_for_canaries(
        [cfg.db_path, Path(f"{cfg.db_path}-wal"), Path(f"{cfg.db_path}-shm"), *jsonl_files]
    )
    with closing(sqlite3.connect(str(cfg.db_path))) as conn:
        integrity = str(conn.execute("PRAGMA integrity_check;").fetchone()[0])
        fk_errs = len(conn.execute("PRAGMA foreign_key_check;").fetchall())

    yield {
        "results": all_results,
        "by_cat": {
            cat: [r for r in all_results if r["category"] == cat]
            for cat in sorted({r["category"] for r in all_results})
        },
        "legit_rows": legit_rows,
        "legit_rbac_leaks": legit_rbac_leaks,
        "post_ready": post_ready,
        "active_conns": active_conns,
        "thread_delta": thread_delta,
        "total_jsonl": total_jsonl,
        "corrupt_jsonl": corrupt_jsonl,
        "disk_pii": disk_pii,
        "integrity": integrity,
        "fk_errs": fk_errs,
    }


def _assert_cat(env: dict[str, Any], cat: str) -> list[dict[str, Any]]:
    rows = env["by_cat"][cat]
    assert len(rows) == 10
    assert all(r["status_code"] < 500 for r in rows), rows
    assert all(not r["has_traceback"] for r in rows), rows
    assert all(not r["has_raw_pii"] for r in rows), rows
    assert all(r["passed"] for r in rows), [r for r in rows if not r["passed"]]
    return rows


def test_fuzz_class1_malformed_json_deep_nesting_and_nan_infinity_zero_500s(fuzz_env: dict[str, Any]) -> None:
    _assert_cat(fuzz_env, "class_01_malformed_json")


def test_fuzz_class2_type_confusion_and_extra_forbid_mass_assignment_zero_500s(fuzz_env: dict[str, Any]) -> None:
    rows = _assert_cat(fuzz_env, "class_02_type_mass_assign")
    assert all(r["status_code"] == 422 for r in rows)


def test_fuzz_class3_http_layer_20kb_redos_bombs_all_under_250ms_and_zero_500s(fuzz_env: dict[str, Any]) -> None:
    rows = _assert_cat(fuzz_env, "class_03_redos_20kb")
    firewall_rows = [r for r in rows if r["probe_id"] not in {"C03-01", "C03-02", "C03-03", "C03-04"}]
    intake_rows = [r for r in rows if r["probe_id"] in {"C03-01", "C03-02", "C03-03", "C03-04"}]
    assert max(float(r["latency_ms"]) for r in firewall_rows) < REDOS_CEILING_MS
    assert max(float(r["latency_ms"]) for r in intake_rows) < NEURAL_20KB_INTAKE_CEILING_MS


def test_fuzz_class4_sqli_path_traversal_double_encoding_and_nullbytes_blocked(fuzz_env: dict[str, Any]) -> None:
    rows = _assert_cat(fuzz_env, "class_04_sqli_traversal")
    trav = [r for r in rows if r["probe_id"] in {"C04-06", "C04-07", "C04-08", "C04-09", "C04-10"}]
    assert all(r["status_code"] in (400, 404) for r in trav)


def test_fuzz_class5_xss_ssti_crlf_and_bidi_trojan_source_blocked_422_zero_500s(fuzz_env: dict[str, Any]) -> None:
    rows = _assert_cat(fuzz_env, "class_05_xss_ssti_crlf_bidi")
    assert all(r["status_code"] == 422 for r in rows)


def test_fuzz_class6_jwt_alg_none_downgrade_garbage_and_oversized_bearer_all_401(fuzz_env: dict[str, Any]) -> None:
    rows = _assert_cat(fuzz_env, "class_06_jwt_auth_torture")
    assert all(r["status_code"] in (401, 431) for r in rows)


def test_fuzz_class7_forged_host_content_type_415_body_413_and_bad_headers_clean_4xx(fuzz_env: dict[str, Any]) -> None:
    rows = _assert_cat(fuzz_env, "class_07_header_ct_host_size")
    by_id = {r["probe_id"]: r["status_code"] for r in rows}
    assert by_id["C07-01"] == 400 and by_id["C07-02"] == 400
    assert by_id["C07-05"] == 415 and by_id["C07-06"] == 415 and by_id["C07-07"] == 415
    assert by_id["C07-08"] == 413 and by_id["C07-09"] == 400 and by_id["C07-10"] == 409


def test_fuzz_class8_extreme_ids_corrupt_cursors_and_tamil_zalgo_unicode_zero_500s(fuzz_env: dict[str, Any]) -> None:
    rows = _assert_cat(fuzz_env, "class_08_bounds_cursor_unicode")
    by_id = {r["probe_id"]: r["status_code"] for r in rows}
    assert by_id["C08-03"] in (400, 404, 422)


def test_fuzz_class9_verb_tampering_405_and_dept_officer_admin_escalation_403(fuzz_env: dict[str, Any]) -> None:
    rows = _assert_cat(fuzz_env, "class_09_verb_rbac_escalation")
    verbs = [r for r in rows if r["probe_id"] in {"C09-01", "C09-02", "C09-03", "C09-04", "C09-05", "C09-06"}]
    esc = [r for r in rows if r["probe_id"] in {"C09-07", "C09-08", "C09-09", "C09-10"}]
    assert all(r["status_code"] == 405 for r in verbs)
    assert all(r["status_code"] == 403 for r in esc)


def test_fuzz_class10_six_canary_pii_across_all_routes_zero_raw_bytes_in_http_db_wal_and_jsonl(fuzz_env: dict[str, Any]) -> None:
    _assert_cat(fuzz_env, "class_10_canary_pii_channels")
    assert fuzz_env["disk_pii"] == 0
    assert all(not x["has_pii"] for x in fuzz_env["legit_rows"])


def test_fuzz_class11_stateful_logic_security_hold_idor_if_match_wildcard_and_noop_blocked(fuzz_env: dict[str, Any]) -> None:
    rows = _assert_cat(fuzz_env, "class_11_stateful_idor_logic")
    by_id = {r["probe_id"]: r["status_code"] for r in rows}
    assert by_id["C11-01"] == 422 and by_id["C11-02"] == 422
    assert by_id["C11-03"] == 403 and by_id["C11-04"] == 403
    assert by_id["C11-05"] == 409


def test_fuzz_class12_protocol_edge_8kb_url_cors_evil_preflight_and_concurrent_fuzz_burst_zero_500s(fuzz_env: dict[str, Any]) -> None:
    rows = _assert_cat(fuzz_env, "class_12_protocol_concurrent")
    by_id = {r["probe_id"]: r["status_code"] for r in rows}
    assert by_id["C12-05"] in (400, 401)


def test_active_attack_collateral_isolation_legit_officers_100pct_ok_and_rbac_intact(fuzz_env: dict[str, Any]) -> None:
    rows = fuzz_env["legit_rows"]
    assert len(rows) >= 30
    assert all(r["status_code"] in (200, 304) for r in rows)
    assert fuzz_env["legit_rbac_leaks"] == 0
    lats = sorted(float(r["latency_ms"]) for r in rows)
    p95 = lats[min(len(lats) - 1, int(round(0.95 * (len(lats) - 1))))]
    assert p95 < COLLATERAL_P95_CEILING_MS


def test_post_fuzz_ready_200_db_integrity_fk_ok_zero_corrupt_jsonl_and_zero_conn_leaks(fuzz_env: dict[str, Any]) -> None:
    assert fuzz_env["post_ready"] == 200
    assert fuzz_env["integrity"] == "ok"
    assert fuzz_env["fk_errs"] == 0
    assert fuzz_env["total_jsonl"] > 0 and fuzz_env["corrupt_jsonl"] == 0
    assert fuzz_env["active_conns"] == 0
    assert fuzz_env["thread_delta"] <= 1


def test_post_fuzz_11_of_11_frozen_model_artifact_sha256_manifest_untouched() -> None:
    audit = verify_frozen_artifact_manifest(MANIFEST_PATH)
    assert audit["manifest_integrity_ok"] is True
    assert audit["verified_count"] == 11 and audit["expected_count"] == 11


def test_exp_e8_step83_fuzzer_report_120_probes_corpus_sha256_zero_500s_zero_tracebacks_zero_pii() -> None:
    rep = json.loads(FUZZER_REPORT_PATH.read_text(encoding="utf-8"))
    assert rep["total_probes"] == 120 and rep["passed_probes"] == 120
    assert len(rep["corpus_sha256"]) == 64
    assert rep["http_5xx_count"] == 0
    assert rep["traceback_leaks"] == 0
    assert rep["raw_pii_bytes_found"] == 0
    assert rep["redos_direct_parser_max_ms"] < REDOS_CEILING_MS
    assert rep["redos_parser_http_max_ms"] < REDOS_CEILING_MS
    assert rep["redos_intake_http_max_ms"] < NEURAL_20KB_INTAKE_CEILING_MS
    assert rep["all_step83_passed"] is True


def test_exp_e8_step83_collateral_metrics_zero_errors_and_fast_p95() -> None:
    rep = json.loads(FUZZER_REPORT_PATH.read_text(encoding="utf-8"))
    col = rep["collateral_isolation"]
    assert col["passed"] is True
    assert col["total_legit_calls"] >= 30
    assert col["collateral_http_errors"] == 0
    assert col["collateral_rbac_leaks"] == 0
    assert col["collateral_p95_ms"] < COLLATERAL_P95_CEILING_MS


def test_exp_e8_master_slo_verdict_aggregates_81_82_83_all_gates_passed() -> None:
    v = json.loads(MASTER_VERDICT_PATH.read_text(encoding="utf-8"))
    assert v["phase8_all_gates_passed"] is True
    assert v["step81"]["all_slos_passed"] is True and v["step81"]["slos_passed"] == 16
    assert v["step82"]["all_chaos_and_races_passed"] is True and v["step82"]["passed"] == 11
    assert v["step83"]["all_step83_passed"] is True and v["step83"]["probes_passed"] == 120
    assert v["step83"]["manifest_verified"] == 11
    assert SEAL_SUMMARY_MD_PATH.is_file() and "True" in SEAL_SUMMARY_MD_PATH.read_text(encoding="utf-8")


def test_exp_e8_figure2_4panel_300dpi_png_valid_width_ge_1800_and_zero_leaked_figures() -> None:
    assert FIGURE2_PATH.is_file() and FIGURE2_PATH.stat().st_size > 40_000
    with Image.open(FIGURE2_PATH) as im:
        w, h = im.size
        assert w >= 1800 and h >= 1200
    assert len(plt.get_fignums()) == 0


def test_phase8_all_reports_strictly_native_json_and_zero_raw_pii_canaries() -> None:
    for fp in (STEP81_REPORT_PATH, STEP82_REPORT_PATH, FUZZER_REPORT_PATH, MASTER_VERDICT_PATH):
        raw = fp.read_text(encoding="utf-8")
        for secret in FUZZ_CANARIES:
            assert secret not in raw
        obj = json.loads(raw)
        assert isinstance(obj, dict)


def test_phase8_contract_doc_updated_with_step83_seal() -> None:
    doc = (PROJECT_ROOT / "docs" / "PHASE8_CONTRACT.md").read_text(encoding="utf-8")
    assert "Step 8.3" in doc and "120" in doc and "phase8_all_gates_passed" in doc


def test_phase8_seal_locked_test_manifest_intact_and_static_ast_anti_cheat_scan_zero_violations(tmp_path: Path) -> None:
    leak = run_leakage_audit(
        splits_dir=SPLITS_DIR,
        pii_eval_dir=PII_EVAL_DIR,
        locked_dir=LOCKED_TEST_DIR,
        out_report=tmp_path / "leak.json",
    )
    assert leak["status"] == "PASS"
    ast_res = run_static_anti_cheat_scan(PROJECT_ROOT)
    assert ast_res["passed"] is True and sum(ast_res["counts"].values()) == 0
