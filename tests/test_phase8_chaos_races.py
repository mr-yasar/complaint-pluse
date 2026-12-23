"""Phase 8, Step 8.2 — 20 Non-Mocked Live-Uvicorn Chaos & 10-Way Atomic Race Tests."""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from config.settings import LOCKED_TEST_DIR, PII_EVAL_DIR, PROJECT_ROOT, RESULTS_FIGURES_DIR, RESULTS_TABLES_DIR, SPLITS_DIR
from core.pipeline_engine import ComplaintPulseEngine
from experiments.exp_e6_ops_intelligence import run_static_anti_cheat_scan
from experiments.exp_e8_step82_chaos_races import (
    CHAOS_CANARIES,
    REPORT_JSON_PATH,
    _base_settings,
    _hdr,
    _live_uvicorn,
    _login,
    _make_pii_body,
    _scan_raw_pii,
    run_chaos1_corrupted_hot_reload,
    run_chaos2_backup_under_write_storm,
    run_chaos3_admission_503_saturation,
    run_chaos4_dlq_self_healing_and_poison_cap,
    run_chaos5_rate_limit_and_lockout_isolation,
    run_chaos6_drain_and_airplane_smoke,
    run_chaos7_wal_cold_restart_durability,
    run_chaos8_fifty_vu_vpn_stampede,
    run_race_a_draft_approval,
    run_race_b_idempotency_intake,
    run_race_c_governance_mutex,
)
from scripts.check_leakage import run_leakage_audit


@pytest.fixture(scope="module")
def shared_engine() -> ComplaintPulseEngine:
    return ComplaintPulseEngine(prewarm=True)


def test_step81_chart_polish_cache_hit_rate_nonzero_and_png_valid() -> None:
    rep_p = RESULTS_TABLES_DIR / "e8_step81_load_soak_report.json"
    fig_p = RESULTS_FIGURES_DIR / "e8_load_50vu_latency_and_soak_val.png"
    assert rep_p.is_file() and fig_p.is_file()
    data = json.loads(rep_p.read_text(encoding="utf-8"))
    assert data["all_slos_passed"] is True
    assert max(w["cache_hit_rate"] for w in data["soak"]["waves"]) > 0.0
    with Image.open(fig_p) as im:
        w, h = im.size
    assert w >= 1800 and h >= 1000 and len(plt.get_fignums()) == 0


def test_chaos1_corrupted_joblib_hot_reload_zero_downtime_under_live_http_readers(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    res = run_chaos1_corrupted_hot_reload(tmp_path, shared_engine)
    assert res["joblib_rejected"] is True and res["fingerprint_preserved"] is True and res["http_5xx_count"] == 0 and res["reader_non_200"] == 0


def test_chaos1_mismatched_contract_hot_reload_rejected_preserving_live_bundle(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    bad_nov = tmp_path / "bad_nov.json"
    bad_nov.write_text('{"tau_nov": "bad"}', encoding="utf-8")
    before = shared_engine.get_health_report()["bundle_fingerprint_sha256"]
    with pytest.raises(Exception):
        shared_engine.reload_artifacts(updated_paths={"novelty_gate": bad_nov}, skip_manifest=True)
    assert shared_engine.get_health_report()["bundle_fingerprint_sha256"] == before


def test_chaos2_concurrent_hot_backup_and_restore_drill_during_active_http_write_storm(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    res = run_chaos2_backup_under_write_storm(tmp_path, shared_engine)
    assert res["passed"] is True and res["backup_integrity_ok"] is True and res["backup_fk_errors"] == 0 and res["http_5xx_count"] == 0


def test_chaos3_admission_control_503_saturation_retry_after_and_instant_200_recovery(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    res = run_chaos3_admission_503_saturation(tmp_path, shared_engine)
    assert res["passed"] is True and res["retry_after_present_on_503"] is True and res["recovery_status"] == 200 and res["http_5xx_count"] == 0


def test_chaos4_dlq_replay_heals_two_healthy_tickets_and_caps_poison_pill_permanent_failure(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    res = run_chaos4_dlq_self_healing_and_poison_cap(tmp_path, shared_engine)
    assert res["passed"] is True and res["replayed_count"] == 2 and res["permanent_failure_count"] == 1


def test_chaos4_dlq_permanent_failure_not_reprocessed_on_subsequent_replay(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    res = run_chaos4_dlq_self_healing_and_poison_cap(tmp_path, shared_engine)
    assert res["pass4_inspected"] == 0


def test_chaos5_rate_limit_429_burst_keeps_health_200_responsive(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    res = run_chaos5_rate_limit_and_lockout_isolation(tmp_path, shared_engine)
    assert res["count_429"] >= 1 and res["health_during_429"] == 200


def test_chaos5_per_account_lockout_423_isolates_attacker_without_blocking_other_officers(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    res = run_chaos5_rate_limit_and_lockout_isolation(tmp_path, shared_engine)
    assert res["attacker_lockout_status"] == 423 and res["innocent_officer_login_status"] == 200


def test_chaos6_graceful_drain_503_api_and_ready_while_health_200_and_wal_ok(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    res = run_chaos6_drain_and_airplane_smoke(tmp_path, shared_engine)
    assert res["drain_api_status"] == 503 and res["drain_ready_status"] == 503 and res["drain_health_status"] == 200 and res["wal_integrity_ok"] is True


def test_chaos6_hardened_launcher_smoke_test_airplane_mode_exit_0(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    res = run_chaos6_drain_and_airplane_smoke(tmp_path, shared_engine)
    assert res["airplane_smoke_ok"] is True


def test_chaos7_uncheckpointed_wal_cold_restart_preserves_tickets_overrides_and_revoked_jwt_401(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    res = run_chaos7_wal_cold_restart_durability(tmp_path, shared_engine)
    assert res["passed"] is True and res["tickets_survived"] == 10 and res["revoked_jwt_status"] == 401 and res["raw_pii_leaks"] == 0


def test_chaos8_thirty_vu_identical_vpn_stampede_coalesces_minilm_and_persists_exact_one_row(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    res = run_chaos8_fifty_vu_vpn_stampede(tmp_path, shared_engine, n_vus=30)
    assert res["passed"] is True and res["complaints_rows_persisted"] == 1 and res["cache_misses_minilm_encodes"] <= 5


def test_race_a_ten_way_concurrent_draft_approval_exact_one_200_nine_409_and_one_audit(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    res = run_race_a_draft_approval(tmp_path, shared_engine)
    assert res["passed"] is True and res["approval_audit_rows"] == 1


def test_race_b_ten_way_concurrent_identical_idempotency_key_zero_5xx_exact_one_complaint_row(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    res = run_race_b_idempotency_intake(tmp_path, shared_engine)
    assert res["passed"] is True and res["complaints_rows_persisted"] == 1 and res["http_5xx_count"] == 0


def test_race_c_ten_way_concurrent_governance_mutex_zero_5xx_registry_hash_chain_intact(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    res = run_race_c_governance_mutex(tmp_path, shared_engine)
    assert res["passed"] is True and res["registry_integrity_ok"] is True and res["post_race_ready_status"] == 200


def test_chaos_and_races_zero_raw_canary_pii_bytes_across_db_wal_shm_and_jsonl(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    cfg = _base_settings(tmp_dir=tmp_path, name="pii82")
    with _live_uvicorn(cfg, shared_engine) as (base_url, _app):
        adm = _login(base_url, "triage_admin")
        import httpx
        with httpx.Client(base_url=base_url, timeout=20.0) as c:
            r = c.post("/api/v1/intake/email", headers=_hdr(adm), json={"ticket_ref": "PII-C82", "subject": "PII chaos check", "body": _make_pii_body("VPN DNS timeout.")})
    assert r.status_code == 200
    for s in CHAOS_CANARIES:
        assert s not in r.text
    assert _scan_raw_pii([cfg.db_path, Path(f"{cfg.db_path}-wal"), Path(f"{cfg.db_path}-shm"), cfg.log_path]) == 0


def test_chaos_and_races_zero_python_tracebacks_in_all_error_responses(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    cfg = _base_settings(tmp_dir=tmp_path, name="tb82")
    with _live_uvicorn(cfg, shared_engine) as (base_url, _app):
        adm = _login(base_url, "triage_admin")
        import httpx
        with httpx.Client(base_url=base_url, timeout=20.0) as c:
            for resp in (
                c.get("/api/v1/tickets/999999", headers=_hdr(adm)),
                c.get("/api/v1/tickets?cursor=INVALID!!", headers=_hdr(adm)),
                c.post("/api/v1/intake/email", headers=_hdr(adm), json={"unexpected_field": 1}),
            ):
                assert "Traceback" not in resp.text and "File \"" not in resp.text


def test_exp_e8_step82_report_json_all_11_passed_native_types_and_zero_pii() -> None:
    assert REPORT_JSON_PATH.is_file(), f"Run exp_e8_step82_chaos_races.py first: missing {REPORT_JSON_PATH}"
    raw = REPORT_JSON_PATH.read_text(encoding="utf-8")
    for s in CHAOS_CANARIES:
        assert s not in raw
    data = json.loads(raw)
    assert data["all_chaos_and_races_passed"] is True
    assert data["chaos_passed_count"] == 8 and data["races_passed_count"] == 3


def test_locked_test_manifest_intact_and_static_ast_anti_cheat_scan_zero_violations(tmp_path: Path) -> None:
    leak = run_leakage_audit(
        splits_dir=SPLITS_DIR,
        pii_eval_dir=PII_EVAL_DIR,
        locked_dir=LOCKED_TEST_DIR,
        out_report=tmp_path / "leak.json",
    )
    assert leak["status"] == "PASS"
    ast_res = run_static_anti_cheat_scan(PROJECT_ROOT)
    assert ast_res["passed"] is True and sum(ast_res["counts"].values()) == 0
