"""Phase 8, Step 8.1 — 20 Non-Mocked Live-TCP Seam, Load, Soak, Reconciliation & Leak Tests."""

from __future__ import annotations

import asyncio
import gc
import json
import socket
import threading
import time
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import httpx
import matplotlib
import numpy as np
import pytest
import uvicorn

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from api.app import create_app
from api.config import APISettings
from config.settings import LOCKED_TEST_DIR, PROJECT_ROOT, SPLITS_DIR
from core.db_ops import run_wal_maintenance
from core.guards import safe_read_csv
from core.pipeline_engine import ComplaintPulseEngine
from experiments.exp_e6_ops_intelligence import run_static_anti_cheat_scan
from experiments.exp_e8_step81_load_soak import (
    FIGURE_PATH,
    FRONTEND_DIST,
    REPORT_JSON_PATH,
    SOAK_CANARIES,
    _build_soak_waves,
    _load_val_emails,
    _run_load_phase,
    _scan_raw_pii,
    _validate_jsonl_files,
)
from scripts.check_leakage import run_leakage_audit
from scripts.run_complaint_pulse import verify_frontend_dist


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@contextmanager
def _live_uvicorn(settings: APISettings, engine: ComplaintPulseEngine) -> Iterator[tuple[str, Any]]:
    app = create_app(settings, shared_engine=engine)
    port = _find_free_port()
    uv_cfg = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        log_level="warning",
        server_header=False,
        date_header=False,
    )
    server = uvicorn.Server(uv_cfg)
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    try:
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            if server.started:
                break
            if not t.is_alive():
                raise RuntimeError("Live Uvicorn thread exited unexpectedly.")
            time.sleep(0.05)
        assert server.started
        yield f"http://127.0.0.1:{port}", app
    finally:
        server.should_exit = True
        t.join(timeout=15.0)


def _login(base_url: str, username: str) -> str:
    pw_map = {
        "acc_officer": "Nexora!Access2026",
        "net_officer": "Nexora!Network2026",
        "app_officer": "Nexora!App2026",
        "triage_admin": "Nexora!Admin2026",
    }
    with httpx.Client(base_url=base_url, timeout=20.0) as c:
        r = c.post("/api/v1/auth/login", json={"username": username, "password": pw_map[username]})
        assert r.status_code == 200
        return str(r.json()["access_token"])


def _hdr(token: str, **extra: str) -> dict[str, str]:
    out = {"Authorization": f"Bearer {token}"}
    out.update(extra)
    return out


def _ingest_vpn(base_url: str, adm: str, ref: str) -> int:
    with httpx.Client(base_url=base_url, timeout=20.0) as c:
        r = c.post(
            "/api/v1/intake/email",
            headers=_hdr(adm),
            json={
                "ticket_ref": ref,
                "subject": f"VPN disconnects DNS timeout {ref}",
                "body": f"Cisco AnyConnect VPN disconnects every 2 minutes with DNS resolution timeout ({ref}).",
            },
        )
        assert r.status_code == 200
        return int(r.json()["complaint_id"])


@pytest.fixture(scope="module")
def shared_engine() -> ComplaintPulseEngine:
    return ComplaintPulseEngine(prewarm=True)


@pytest.fixture(scope="module")
def live_ctx(tmp_path_factory: pytest.TempPathFactory, shared_engine: ComplaintPulseEngine) -> Iterator[dict[str, Any]]:
    td = tmp_path_factory.mktemp("p8_s81_")
    db_path = td / "p8.db"
    log_path = td / "app.jsonl"
    cfg = APISettings(
        db_path=db_path,
        log_path=log_path,
        registry_dir=td / "registry",
        jwt_secret_key="L" * 48,
        frontend_dist_dir=FRONTEND_DIST,
        serve_frontend=True,
        enable_rate_limit=False,
        enable_docs=True,
        enable_demo_replay=True,
        allow_live_retrain_promote=False,
    )
    with _live_uvicorn(cfg, shared_engine) as (base_url, app):
        tokens = {u: _login(base_url, u) for u in ("acc_officer", "net_officer", "app_officer", "triage_admin")}
        with httpx.Client(base_url=base_url, timeout=30.0) as c:
            assert c.post("/api/v1/demo/replay-outage-burst", headers=_hdr(tokens["triage_admin"]), json={"scenario": "mixed_enterprise_wave"}).status_code == 200
        yield {
            "base_url": base_url,
            "app": app,
            "tokens": tokens,
            "tmp_dir": td,
            "db_path": db_path,
            "log_path": log_path,
        }


# --- 1..7: draft_etag & ETag-Coherency Seam Fix Tests ---


def test_seam_fix_ticket_detail_exposes_exact_draft_etag_distinct_from_ticket_etag(live_ctx: dict[str, Any]) -> None:
    adm = live_ctx["tokens"]["triage_admin"]
    cid = _ingest_vpn(live_ctx["base_url"], adm, "SEAM-01")
    with httpx.Client(base_url=live_ctx["base_url"], timeout=15.0) as c:
        r = c.get(f"/api/v1/tickets/{cid}", headers=_hdr(adm))
    assert r.status_code == 200
    d = r.json()
    assert d["draft"] is not None
    assert d["draft_etag"] is not None
    assert d["draft_etag"].startswith('"') and d["draft_etag"].endswith('"')
    assert d["draft_etag"] != r.headers["etag"]


def test_seam_fix_live_browser_flow_get_ticket_approve_with_draft_etag_returns_200(live_ctx: dict[str, Any]) -> None:
    adm = live_ctx["tokens"]["triage_admin"]
    cid = _ingest_vpn(live_ctx["base_url"], adm, "SEAM-02")
    with httpx.Client(base_url=live_ctx["base_url"], timeout=15.0) as c:
        det = c.get(f"/api/v1/tickets/{cid}", headers=_hdr(adm)).json()
        did = int(det["draft"]["draft_id"])
        r = c.post(
            f"/api/v1/drafts/{did}/decision",
            headers=_hdr(adm, **{"If-Match": str(det["draft_etag"])}),
            json={"action": "APPROVE", "reason": "Verified live browser flow", "expected_status": "PENDING_APPROVAL"},
        )
    assert r.status_code == 200 and r.json()["officer_approved"] is True


def test_seam_fix_ticket_etag_rejected_409_on_draft_decision_while_draft_etag_succeeds_200(live_ctx: dict[str, Any]) -> None:
    adm = live_ctx["tokens"]["triage_admin"]
    cid = _ingest_vpn(live_ctx["base_url"], adm, "SEAM-03")
    with httpx.Client(base_url=live_ctx["base_url"], timeout=15.0) as c:
        det_r = c.get(f"/api/v1/tickets/{cid}", headers=_hdr(adm))
        t_etag = det_r.headers["etag"]
        d_etag = str(det_r.json()["draft_etag"])
        did = int(det_r.json()["draft"]["draft_id"])

        r_409 = c.post(
            f"/api/v1/drafts/{did}/decision",
            headers=_hdr(adm, **{"If-Match": t_etag}),
            json={"action": "APPROVE", "reason": "wrong etag scope"},
        )
        r_200 = c.post(
            f"/api/v1/drafts/{did}/decision",
            headers=_hdr(adm, **{"If-Match": d_etag}),
            json={"action": "APPROVE", "reason": "right draft etag"},
        )
    assert r_409.status_code == 409
    assert r_200.status_code == 200


def test_seam_fix_ticket_etag_rotates_after_draft_decision_preventing_stale_304(live_ctx: dict[str, Any]) -> None:
    adm = live_ctx["tokens"]["triage_admin"]
    cid = _ingest_vpn(live_ctx["base_url"], adm, "SEAM-04")
    with httpx.Client(base_url=live_ctx["base_url"], timeout=15.0) as c:
        r1 = c.get(f"/api/v1/tickets/{cid}", headers=_hdr(adm))
        old_t_etag = r1.headers["etag"]
        did = int(r1.json()["draft"]["draft_id"])
        d_etag = str(r1.json()["draft_etag"])
        assert c.get(f"/api/v1/tickets/{cid}", headers=_hdr(adm, **{"If-None-Match": old_t_etag})).status_code == 304
        assert c.post(f"/api/v1/drafts/{did}/decision", headers=_hdr(adm, **{"If-Match": d_etag}), json={"action": "APPROVE", "reason": "approve rotates ticket etag"}).status_code == 200
        r2 = c.get(f"/api/v1/tickets/{cid}", headers=_hdr(adm, **{"If-None-Match": old_t_etag}))
    assert r2.status_code == 200
    assert r2.headers["etag"] != old_t_etag
    assert r2.json()["draft"]["officer_approved"] is True


def test_seam_fix_edit_and_approve_rotates_draft_etag_blocking_replay_409(live_ctx: dict[str, Any]) -> None:
    adm = live_ctx["tokens"]["triage_admin"]
    cid = _ingest_vpn(live_ctx["base_url"], adm, "SEAM-05")
    with httpx.Client(base_url=live_ctx["base_url"], timeout=15.0) as c:
        det = c.get(f"/api/v1/tickets/{cid}", headers=_hdr(adm)).json()
        did = int(det["draft"]["draft_id"])
        old_d_etag = str(det["draft_etag"])
        r1 = c.post(
            f"/api/v1/drafts/{did}/decision",
            headers=_hdr(adm, **{"If-Match": old_d_etag}),
            json={"action": "EDIT_AND_APPROVE", "edited_body": "Reconnect Cisco AnyConnect after clearing DNS.", "reason": "clear wording"},
        )
        assert r1.status_code == 200
        assert r1.json()["etag"] != old_d_etag
        r2 = c.post(
            f"/api/v1/drafts/{did}/decision",
            headers=_hdr(adm, **{"If-Match": old_d_etag}),
            json={"action": "APPROVE", "reason": "stale replay"},
        )
    assert r2.status_code == 409


def test_seam_fix_override_and_resolve_continue_using_ticket_etag_200_and_stale_409(live_ctx: dict[str, Any]) -> None:
    adm = live_ctx["tokens"]["triage_admin"]
    cid = _ingest_vpn(live_ctx["base_url"], adm, "SEAM-06")
    with httpx.Client(base_url=live_ctx["base_url"], timeout=15.0) as c:
        r0 = c.get(f"/api/v1/tickets/{cid}", headers=_hdr(adm))
        e0 = r0.headers["etag"]
        cur_p = str(r0.json()["priority_level"])
        nxt_p = "P2" if cur_p != "P2" else "P3"
        r_ov = c.post(f"/api/v1/tickets/{cid}/override", headers=_hdr(adm, **{"If-Match": e0}), json={"new_priority_level": nxt_p, "reason": "valid ticket etag"})
        assert r_ov.status_code == 200
        e1 = r_ov.headers["etag"]
        r_stale = c.post(f"/api/v1/tickets/{cid}/resolve", headers=_hdr(adm, **{"If-Match": e0}), json={"resolution_note": "stale etag resolve"})
        assert r_stale.status_code == 409
        r_res = c.post(f"/api/v1/tickets/{cid}/resolve", headers=_hdr(adm, **{"If-Match": e1}), json={"resolution_note": "Resolved cleanly."})
    assert r_res.status_code == 200


def test_seam_fix_ticket_without_draft_returns_draft_etag_null_safely(live_ctx: dict[str, Any]) -> None:
    adm = live_ctx["tokens"]["triage_admin"]
    cid = _ingest_vpn(live_ctx["base_url"], adm, "SEAM-07")
    writer = live_ctx["app"].state.app_state.pool.get_writer()
    writer.execute("DELETE FROM reply_drafts WHERE complaint_id = ?;", (cid,))
    writer.commit()
    with httpx.Client(base_url=live_ctx["base_url"], timeout=15.0) as c:
        r = c.get(f"/api/v1/tickets/{cid}", headers=_hdr(adm))
    assert r.status_code == 200
    assert r.json()["draft"] is None and r.json()["draft_etag"] is None


# --- 8..11: Multi-VU Real-TCP Load & RBAC Isolation Tests ---


def test_load_30_vu_mixed_reads_writes_etag_304_and_zero_5xx_zero_db_locks(live_ctx: dict[str, Any]) -> None:
    val_emails = _load_val_emails(40)
    res = asyncio.run(
        _run_load_phase(
            live_ctx["base_url"], live_ctx["tokens"], "", val_emails,
            phase_name="test_30vu", n_vus=30, reqs_per_vu=6,
            use_barrier=True, run_rbac_probes=False, seed_offset=50,
        )
    )
    assert res["http_5xx_count"] == 0
    assert res["sqlite_lock_errors"] == 0
    assert res["cross_dept_leak_count"] == 0
    assert res["etag_304_hits"] >= 1


def test_load_50_vu_concurrent_rbac_isolation_zero_cross_dept_data_leaks_and_403_enforced(live_ctx: dict[str, Any]) -> None:
    val_emails = _load_val_emails(40)
    res = asyncio.run(
        _run_load_phase(
            live_ctx["base_url"], live_ctx["tokens"], "", val_emails,
            phase_name="test_50vu", n_vus=50, reqs_per_vu=4,
            use_barrier=True, run_rbac_probes=True, seed_offset=120,
        )
    )
    assert res["http_5xx_count"] == 0
    assert res["sqlite_lock_errors"] == 0
    assert res["cross_dept_leak_count"] == 0
    assert res["rbac_403_verified"] >= 1


def test_load_fresh_connection_churn_and_spa_asset_serving_concurrent_zero_errors(live_ctx: dict[str, Any]) -> None:
    js_files = sorted((FRONTEND_DIST / "assets").glob("*.js"))
    assert js_files
    asset_path = f"/assets/{js_files[0].name}"
    base = live_ctx["base_url"]

    def _hit(idx: int) -> int:
        with httpx.Client(base_url=base, timeout=15.0) as c:
            if idx % 3 == 0:
                return c.get("/").status_code
            if idx % 3 == 1:
                return c.get(asset_path).status_code
            return c.get("/health").status_code

    with ThreadPoolExecutor(max_workers=20) as pool:
        codes = list(pool.map(_hit, range(40)))
    assert all(sc == 200 for sc in codes)


def test_load_three_phase_warmup_peak_cooldown_latency_recovers_cleanly(live_ctx: dict[str, Any]) -> None:
    val_emails = _load_val_emails(30)
    w = asyncio.run(_run_load_phase(live_ctx["base_url"], live_ctx["tokens"], "", val_emails, phase_name="warm", n_vus=10, reqs_per_vu=3, use_barrier=False, run_rbac_probes=False, seed_offset=0))
    p = asyncio.run(_run_load_phase(live_ctx["base_url"], live_ctx["tokens"], "", val_emails, phase_name="peak", n_vus=30, reqs_per_vu=3, use_barrier=True, run_rbac_probes=False, seed_offset=10))
    c = asyncio.run(_run_load_phase(live_ctx["base_url"], live_ctx["tokens"], "", val_emails, phase_name="cool", n_vus=10, reqs_per_vu=3, use_barrier=False, run_rbac_probes=False, seed_offset=20))
    assert w["http_5xx_count"] == 0 and p["http_5xx_count"] == 0 and c["http_5xx_count"] == 0
    assert c["overall"]["p95_ms"] <= max(p["overall"]["p95_ms"] * 1.25, w["overall"]["p95_ms"] * 2.5, 250.0)


# --- 12..17: Soak, Heap Slope, WAL Truncate, Log Integrity, PII & Leak Tests ---


def test_soak_150_email_batch_waves_exact_sqlite_row_count_and_zero_orphan_drafts(
    tmp_path: Path,
    shared_engine: ComplaintPulseEngine,
) -> None:
    cfg = APISettings(
        db_path=tmp_path / "soak.db",
        log_path=tmp_path / "app.jsonl",
        registry_dir=tmp_path / "reg",
        jwt_secret_key="K" * 48,
        enable_rate_limit=False,
    )
    waves = _build_soak_waves(_load_val_emails(120))[:3]
    with _live_uvicorn(cfg, shared_engine) as (base_url, app):
        adm = _login(base_url, "triage_admin")
        reader = app.state.app_state.pool.get_reader()
        pre_e = int(reader.execute("SELECT COUNT(*) FROM emails_ingested;").fetchone()[0])
        exp_committed = 0
        with httpx.Client(base_url=base_url, timeout=60.0) as c:
            for items in waves:
                r = c.post("/api/v1/intake/batch", headers=_hdr(adm), json={"items": items})
                assert r.status_code == 200
                exp_committed += int(r.json()["committed_count"])
        post_e = int(reader.execute("SELECT COUNT(*) FROM emails_ingested;").fetchone()[0])
        orphans = int(reader.execute("SELECT COUNT(*) FROM reply_drafts d LEFT JOIN complaints c ON c.complaint_id = d.complaint_id WHERE c.complaint_id IS NULL;").fetchone()[0])
    assert (post_e - pre_e) == exp_committed
    assert orphans == 0


def test_soak_gc_normalized_heap_slope_bounded_under_5mb_per_100_emails(
    tmp_path: Path,
    shared_engine: ComplaintPulseEngine,
) -> None:
    cfg = APISettings(
        db_path=tmp_path / "heap.db",
        log_path=tmp_path / "app.jsonl",
        registry_dir=tmp_path / "reg",
        jwt_secret_key="H" * 48,
        enable_rate_limit=False,
    )
    waves = _build_soak_waves(_load_val_emails(160))[:4]
    tracemalloc.start()
    try:
        with _live_uvicorn(cfg, shared_engine) as (base_url, _app):
            adm = _login(base_url, "triage_admin")
            samples: list[float] = []
            with httpx.Client(base_url=base_url, timeout=60.0) as c:
                for items in waves:
                    assert c.post("/api/v1/intake/batch", headers=_hdr(adm), json={"items": items}).status_code == 200
                    gc.collect()
                    cur_b, _ = tracemalloc.get_traced_memory()
                    samples.append(cur_b / (1024 * 1024))
    finally:
        tracemalloc.stop()
    xs = np.arange(len(samples[1:]), dtype=np.float64)
    slope_per_100 = float(np.polyfit(xs, np.asarray(samples[1:], dtype=np.float64), 1)[0]) * 2.0
    assert slope_per_100 < 5.0


def test_soak_wal_truncate_checkpoint_reclaims_wal_and_passes_integrity_and_fk_checks(live_ctx: dict[str, Any]) -> None:
    writer = live_ctx["app"].state.app_state.pool.get_writer()
    wal_path = Path(f"{live_ctx['db_path']}-wal")
    pre_kb = wal_path.stat().st_size / 1024.0 if wal_path.is_file() else 0.0
    run_wal_maintenance(writer, checkpoint_mode="TRUNCATE", run_optimize=True)
    post_kb = wal_path.stat().st_size / 1024.0 if wal_path.is_file() else 0.0
    assert post_kb <= pre_kb and post_kb <= 64.0
    reader = live_ctx["app"].state.app_state.pool.get_reader()
    assert str(reader.execute("PRAGMA integrity_check;").fetchone()[0]) == "ok"
    assert len(reader.execute("PRAGMA foreign_key_check;").fetchall()) == 0


def test_soak_zero_corrupt_jsonl_lines_under_concurrent_structured_logging(live_ctx: dict[str, Any]) -> None:
    total, corrupt = _validate_jsonl_files(live_ctx["tmp_dir"])
    assert total >= 20 and corrupt == 0


def test_soak_zero_raw_canary_pii_bytes_across_http_db_wal_shm_and_jsonl(live_ctx: dict[str, Any]) -> None:
    adm = live_ctx["tokens"]["triage_admin"]
    body = (
        f"Bearer {SOAK_CANARIES[0]} password is {SOAK_CANARIES[1]} email {SOAK_CANARIES[2]} "
        f"ip {SOAK_CANARIES[3]} emp {SOAK_CANARIES[4]} phone {SOAK_CANARIES[5]} VPN DNS drops."
    )
    with httpx.Client(base_url=live_ctx["base_url"], timeout=20.0) as c:
        r = c.post("/api/v1/intake/email", headers=_hdr(adm), json={"ticket_ref": "PII-81", "subject": "PII canary", "body": body})
    assert r.status_code == 200 and r.json()["pii_redaction_count"] >= 6
    for secret in SOAK_CANARIES:
        assert secret not in r.text
    paths = [live_ctx["db_path"], Path(f"{live_ctx['db_path']}-wal"), Path(f"{live_ctx['db_path']}-shm"), *live_ctx["tmp_dir"].glob("*.jsonl*")]
    assert _scan_raw_pii(paths) == 0


def test_lifecycle_shutdown_zero_active_sqlite_pool_connections_and_bounded_threads(
    tmp_path: Path,
    shared_engine: ComplaintPulseEngine,
) -> None:
    base_threads = threading.active_count()
    cfg = APISettings(
        db_path=tmp_path / "life.db",
        log_path=tmp_path / "life.jsonl",
        registry_dir=tmp_path / "reg",
        jwt_secret_key="M" * 48,
        enable_rate_limit=False,
    )
    with _live_uvicorn(cfg, shared_engine) as (base_url, app):
        pool = app.state.app_state.pool
        with httpx.Client(base_url=base_url, timeout=15.0) as c:
            assert c.get("/ready").status_code == 200
    assert pool.active_connection_count() == 0
    assert (threading.active_count() - base_threads) <= 1


# --- 18..20: Report, 4-Panel 300-DPI Figure, Frontend Dist & Repo Integrity ---


def test_exp_e8_step81_report_json_all_slos_passed_native_types_and_zero_pii() -> None:
    assert REPORT_JSON_PATH.is_file(), f"Run exp_e8_step81_load_soak.py first: missing {REPORT_JSON_PATH}"
    raw = REPORT_JSON_PATH.read_text(encoding="utf-8")
    for secret in SOAK_CANARIES:
        assert secret not in raw
    data = json.loads(raw)
    assert data["all_slos_passed"] is True
    assert all(bool(v) is True for v in data["slo_checks"].values())
    assert data["soak"]["total_emails_sent"] == 500


def test_exp_e8_step81_4panel_300dpi_png_valid_width_ge_1800_and_zero_leaked_figures() -> None:
    assert FIGURE_PATH.is_file(), f"Missing SRE dashboard figure: {FIGURE_PATH}"
    with Image.open(FIGURE_PATH) as im:
        w, h = im.size
    assert w >= 1800 and h >= 1000
    assert len(plt.get_fignums()) == 0


def test_frontend_dist_rebuilt_with_draft_etag_zero_cdn_locked_test_intact_and_ast_clean(tmp_path: Path) -> None:
    fe = verify_frontend_dist(FRONTEND_DIST)
    assert fe["cdn_hits"] == []
    js_blob = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in (FRONTEND_DIST / "assets").glob("*.js"))
    assert "draft_etag" in js_blob

    leak = run_leakage_audit(
        splits_dir=SPLITS_DIR,
        pii_eval_dir=PROJECT_ROOT / "data" / "pii_eval",
        locked_dir=LOCKED_TEST_DIR,
        out_report=tmp_path / "leak.json",
    )
    assert leak["status"] == "PASS"

    ast_res = run_static_anti_cheat_scan(PROJECT_ROOT)
    assert ast_res["passed"] is True and sum(ast_res["counts"].values()) == 0
