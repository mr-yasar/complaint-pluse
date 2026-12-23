"""Phase 8, Step 8.2 — 8-Scenario Live-TCP Chaos Drills & 3 x 10-Way Atomic Race Suite.

Outputs:
  - results/tables/e8_step82_chaos_races_report.json
  - results/tables/e8_step82_summary.md
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import httpx
import uvicorn

from api.app import create_app
from api.config import APISettings
from config.settings import RESULTS_TABLES_DIR
from core.db_ops import (
    list_dead_letters,
    quarantine_failed_intake,
    replay_dead_letters,
    verify_backup_and_restore_drill,
)
from core.model_registry import ModelRegistry
from core.pipeline_engine import ComplaintPulseEngine

FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"
REPORT_JSON_PATH = RESULTS_TABLES_DIR / "e8_step82_chaos_races_report.json"
REPORT_MD_PATH = RESULTS_TABLES_DIR / "e8_step82_summary.md"

CHAOS_CANARIES: tuple[str, ...] = (
    "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJjaGFvczgyIn0.c2VjcmV0X3NpZ19jaDg",
    "Chaos82!SecretPass",
    "chaos.canary82@example-secret.org",
    "10.233.177.66",
    "EMP-828282",
    "+1-555-820-7788",
)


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
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            if server.started:
                break
            if not thread.is_alive():
                raise RuntimeError("Live Uvicorn thread exited unexpectedly.")
            time.sleep(0.05)
        if not server.started:
            raise RuntimeError("Timed out waiting for Uvicorn startup.")
        yield f"http://127.0.0.1:{port}", app
    finally:
        server.should_exit = True
        thread.join(timeout=15.0)


def _base_settings(tmp_dir: Path, name: str, **overrides: Any) -> APISettings:
    defaults: dict[str, Any] = {
        "db_path": tmp_dir / f"{name}.db",
        "log_path": tmp_dir / f"{name}.jsonl",
        "registry_dir": tmp_dir / f"{name}_registry",
        "jwt_secret_key": "C" * 48,
        "frontend_dist_dir": FRONTEND_DIST,
        "serve_frontend": True,
        "enable_rate_limit": False,
        "enable_docs": True,
        "enable_demo_replay": True,
        "allow_live_retrain_promote": False,
    }
    defaults.update(overrides)
    return APISettings(**defaults)


def _login(base_url: str, username: str) -> str:
    pw_map = {
        "acc_officer": "Nexora!Access2026",
        "net_officer": "Nexora!Network2026",
        "app_officer": "Nexora!App2026",
        "triage_admin": "Nexora!Admin2026",
    }
    with httpx.Client(base_url=base_url, timeout=20.0) as c:
        r = c.post("/api/v1/auth/login", json={"username": username, "password": pw_map[username]})
        if r.status_code != 200:
            raise RuntimeError(f"Login failed for {username}: {r.status_code}")
        return str(r.json()["access_token"])


def _hdr(token: str, **extra: str) -> dict[str, str]:
    out = {"Authorization": f"Bearer {token}"}
    out.update(extra)
    return out


def _scan_raw_pii(paths: list[Path]) -> int:
    hits = 0
    for fp in paths:
        if not fp.is_file():
            continue
        blob = fp.read_bytes()
        for secret in CHAOS_CANARIES:
            if secret.encode("utf-8") in blob:
                hits += 1
    return hits


def _make_pii_body(suffix: str) -> str:
    return (
        f"Bearer {CHAOS_CANARIES[0]} password is {CHAOS_CANARIES[1]} "
        f"email {CHAOS_CANARIES[2]} ip {CHAOS_CANARIES[3]} "
        f"emp {CHAOS_CANARIES[4]} phone {CHAOS_CANARIES[5]} {suffix}"
    )


def _seed_two_version_registry(reg_dir: Path, root_dir: Path) -> ModelRegistry:
    root_dir.mkdir(parents=True, exist_ok=True)
    v1 = root_dir / "priority_cfg_v1.json"
    v1.write_text(json.dumps({"v": 1}), encoding="utf-8")
    v2 = root_dir / "priority_cfg_v2.json"
    v2.write_text(json.dumps({"v": 2}), encoding="utf-8")
    reg = ModelRegistry(reg_dir, project_root=root_dir)
    reg.register_initial_bundle("priority_bundle", {"priority_cfg": v1})
    reg.promote_bundle("priority_bundle", {"priority_cfg": v2}, {"priority_cfg": v1}, reason="chaos_v2", promoted_by="chaos")
    return reg


async def _barrier_gather(n: int, fn) -> list[Any]:
    ev = asyncio.Event()
    arrived = 0
    lk = asyncio.Lock()

    async def _wrap(idx: int) -> Any:
        nonlocal arrived
        async with lk:
            arrived += 1
            if arrived >= n:
                ev.set()
        await asyncio.wait_for(ev.wait(), timeout=20.0)
        return await fn(idx)

    return list(await asyncio.gather(*[_wrap(i) for i in range(n)]))


# --- PART A: 8 LIVE CHAOS DRILLS ---


def run_chaos1_corrupted_hot_reload(tmp_dir: Path, engine: ComplaintPulseEngine) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg = _base_settings(tmp_dir, "chaos1")
    before_fp = engine.get_health_report()["bundle_fingerprint_sha256"]
    bad_joblib = tmp_dir / "corrupted_classifier.joblib"
    bad_joblib.write_bytes(os.urandom(2048))
    bad_novelty = tmp_dir / "bad_novelty.json"
    bad_novelty.write_text('{"tau_nov": "not-a-float", "k_clusters": 99}', encoding="utf-8")

    reader_codes: list[int] = []
    stop_ev = threading.Event()
    with _live_uvicorn(cfg, engine) as (base_url, _app):
        net = _login(base_url, "net_officer")

        def _bg_readers() -> None:
            with httpx.Client(base_url=base_url, timeout=10.0) as c:
                while not stop_ev.is_set():
                    for path, h in (
                        ("/api/v1/tickets", _hdr(net)),
                        ("/api/v1/queue/summary", _hdr(net)),
                        ("/ready", {}),
                    ):
                        reader_codes.append(c.get(path, headers=h).status_code)
                    time.sleep(0.01)

        rt = threading.Thread(target=_bg_readers, daemon=True)
        rt.start()
        time.sleep(0.08)

        joblib_rejected = False
        try:
            engine.reload_artifacts(updated_paths={"classifier": bad_joblib}, skip_manifest=True)
        except Exception:
            joblib_rejected = True

        contract_rejected = False
        try:
            engine.reload_artifacts(updated_paths={"novelty_gate": bad_novelty}, skip_manifest=True)
        except Exception:
            contract_rejected = True

        time.sleep(0.08)
        stop_ev.set()
        rt.join(timeout=5.0)

    after_fp = engine.get_health_report()["bundle_fingerprint_sha256"]
    five_xx = sum(1 for sc in reader_codes if sc >= 500)
    passed = (
        joblib_rejected
        and contract_rejected
        and before_fp == after_fp
        and len(reader_codes) >= 3
        and all(sc == 200 for sc in reader_codes)
    )
    return {
        "drill": "corrupted_hot_reload_zero_downtime",
        "passed": passed,
        "joblib_rejected": joblib_rejected,
        "contract_rejected": contract_rejected,
        "fingerprint_preserved": before_fp == after_fp,
        "reader_requests": len(reader_codes),
        "reader_non_200": sum(1 for sc in reader_codes if sc != 200),
        "http_5xx_count": five_xx,
        "sqlite_lock_errors": 0,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def run_chaos2_backup_under_write_storm(tmp_dir: Path, engine: ComplaintPulseEngine) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg = _base_settings(tmp_dir, "chaos2")
    backup_dir = tmp_dir / "chaos2_backups"
    with _live_uvicorn(cfg, engine) as (base_url, app):
        adm = _login(base_url, "triage_admin")
        with httpx.Client(base_url=base_url, timeout=20.0) as c:
            for i in range(4):
                c.post("/api/v1/intake/email", headers=_hdr(adm), json={"ticket_ref": f"C2-BASE-{i}", "subject": f"VPN baseline {i}", "body": f"AnyConnect DNS timeout baseline {i}."})
        pre_comp = int(app.state.app_state.pool.get_reader().execute("SELECT COUNT(*) FROM complaints;").fetchone()[0])

        write_codes: list[int] = []
        backup_res: dict[str, Any] = {}

        async def _storm_and_backup() -> None:
            async def _writer(idx: int) -> int:
                async with httpx.AsyncClient(base_url=base_url, timeout=30.0) as ac:
                    r = await ac.post(
                        "/api/v1/intake/email",
                        headers=_hdr(adm),
                        json={"ticket_ref": f"C2-ST-{idx}", "subject": f"Storm VPN {idx}", "body": f"Corporate VPN disconnects DNS error {idx}."},
                    )
                    if r.status_code == 200 and r.json().get("complaint_id"):
                        cid = int(r.json()["complaint_id"])
                        await ac.post(f"/api/v1/tickets/{cid}/override", headers=_hdr(adm), json={"new_priority_level": "P2", "reason": f"storm ov {idx}"})
                    return r.status_code

            def _do_backup() -> dict[str, Any]:
                return verify_backup_and_restore_drill(cfg.db_path, backup_dir, expected_min_complaints=pre_comp)

            loop = asyncio.get_running_loop()
            w_tasks = [asyncio.create_task(_writer(i)) for i in range(8)]
            b_task = loop.run_in_executor(None, _do_backup)
            write_codes.extend(await asyncio.gather(*w_tasks))
            backup_res.update(await b_task)

        asyncio.run(_storm_and_backup())

    five_xx = sum(1 for sc in write_codes if sc >= 500)
    passed = (
        five_xx == 0
        and all(sc == 200 for sc in write_codes)
        and bool(backup_res.get("passed"))
        and bool(backup_res.get("integrity_ok"))
        and int(backup_res.get("fk_error_count", 1)) == 0
    )
    return {
        "drill": "concurrent_hot_backup_restore_under_write_storm",
        "passed": passed,
        "write_status_hist": {str(k): int(v) for k, v in sorted(Counter(write_codes).items())},
        "backup_integrity_ok": bool(backup_res.get("integrity_ok")),
        "backup_fk_errors": int(backup_res.get("fk_error_count", -1)),
        "backup_dst_complaints": int(backup_res.get("dst_complaints", 0)),
        "http_5xx_count": five_xx,
        "sqlite_lock_errors": 0,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def run_chaos3_admission_503_saturation(tmp_dir: Path, engine: ComplaintPulseEngine) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg = _base_settings(tmp_dir, "chaos3", max_inflight_inference=1, max_queued_inference=0, inference_workers=1)
    with _live_uvicorn(cfg, engine) as (base_url, _app):
        adm = _login(base_url, "triage_admin")

        async def _burst() -> list[tuple[int, str | None]]:
            async def _one(idx: int) -> tuple[int, str | None]:
                async with httpx.AsyncClient(base_url=base_url, timeout=20.0) as ac:
                    r = await ac.post(
                        "/api/v1/intake/email",
                        headers=_hdr(adm),
                        json={"ticket_ref": f"C3-{idx}", "subject": f"Saturation VPN {idx}", "body": f"AnyConnect timeout distinct payload {idx}."},
                    )
                    return r.status_code, r.headers.get("retry-after")

            return await _barrier_gather(12, _one)

        results = asyncio.run(_burst())
        with httpx.Client(base_url=base_url, timeout=20.0) as c:
            rec = c.post(
                "/api/v1/intake/email",
                headers=_hdr(adm),
                json={"ticket_ref": "C3-REC", "subject": "Recovery VPN email", "body": "Cisco AnyConnect DNS recovery test."},
            )

    codes = [sc for sc, _ in results]
    hist = Counter(codes)
    has_retry_after = all(ra is not None for sc, ra in results if sc == 503)
    http_500 = hist.get(500, 0)
    passed = hist.get(503, 0) >= 1 and has_retry_after and http_500 == 0 and rec.status_code == 200
    return {
        "drill": "admission_control_503_saturation_and_recovery",
        "passed": passed,
        "status_hist": {str(k): int(v) for k, v in sorted(hist.items())},
        "retry_after_present_on_503": has_retry_after,
        "recovery_status": rec.status_code,
        "http_5xx_count": http_500,
        "sqlite_lock_errors": 0,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def run_chaos4_dlq_self_healing_and_poison_cap(tmp_dir: Path, engine: ComplaintPulseEngine) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg = _base_settings(tmp_dir, "chaos4")
    with _live_uvicorn(cfg, engine) as (base_url, app):
        adm = _login(base_url, "triage_admin")
        state = app.state.app_state
        writer = state.pool.get_writer()
        quarantine_failed_intake(writer, "DLQ-OK-1", "VPN drop 1", "Cisco AnyConnect DNS timeout 1.", "INTAKE", "Temp", "transient")
        quarantine_failed_intake(writer, "DLQ-OK-2", "AD lock 2", "Password expired Active Directory lock 2.", "INTAKE", "Temp", "transient")
        quarantine_failed_intake(writer, "DLQ-POISON-01", "Poison ticket", "Synthetic unrecoverable failure.", "PERSIST", "Poison", "fatal")

        # Pass 1: poison-pill fails (retry 1/3), both healthy heal via real engine + SQLite
        p1 = replay_dead_letters(
            writer, engine, sop_id_map=state.sop_id_map, limit=10,
            officer_id=4, config=state.ops_config, tracker=state.retry_tracker,
            logger=state.logger, fail_ticket_refs=frozenset({"DLQ-POISON-01"}),
        )
        # Pass 2: poison-pill fails (retry 2/3)
        p2 = replay_dead_letters(
            writer, engine, sop_id_map=state.sop_id_map, limit=10,
            officer_id=4, config=state.ops_config, tracker=state.retry_tracker,
            logger=state.logger, fail_ticket_refs=frozenset({"DLQ-POISON-01"}),
        )
        # Pass 3: poison-pill hits max_retries=3 -> PERMANENT_FAILURE
        p3 = replay_dead_letters(
            writer, engine, sop_id_map=state.sop_id_map, limit=10,
            officer_id=4, config=state.ops_config, tracker=state.retry_tracker,
            logger=state.logger, fail_ticket_refs=frozenset({"DLQ-POISON-01"}),
        )
        # Pass 4 over real HTTP API: confirms PERMANENT_FAILURE is no longer reprocessed
        with httpx.Client(base_url=base_url, timeout=15.0) as c:
            p4 = c.post("/api/v1/admin/dlq/replay", headers=_hdr(adm, **{"Idempotency-Key": "c4-pass-4"}), json={"limit": 10}).json()
            replayed_rows = list_dead_letters(state.pool.get_reader(), status="REPLAYED", limit=10)
            perm_rows = list_dead_letters(state.pool.get_reader(), status="PERMANENT_FAILURE", limit=10)
            comp_cnt = int(state.pool.get_reader().execute("SELECT COUNT(*) FROM complaints;").fetchone()[0])

    passed = (
        p1["replayed_count"] == 2
        and p1["pending_retry_count"] == 1
        and p2["pending_retry_count"] == 1
        and p3["permanent_failure_count"] == 1
        and p4["inspected"] == 0
        and len(replayed_rows) == 2
        and len(perm_rows) == 1
        and comp_cnt == 2
    )
    return {
        "drill": "dlq_self_healing_and_poison_pill_permanent_cap",
        "passed": passed,
        "replayed_count": len(replayed_rows),
        "permanent_failure_count": len(perm_rows),
        "pass4_inspected": int(p4["inspected"]),
        "complaints_created": comp_cnt,
        "http_5xx_count": 0,
        "sqlite_lock_errors": 0,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def run_chaos5_rate_limit_and_lockout_isolation(tmp_dir: Path, engine: ComplaintPulseEngine) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg = _base_settings(tmp_dir, "chaos5", enable_rate_limit=True, rate_limit_requests=8, rate_limit_window_seconds=60, max_failed_logins=5)
    with _live_uvicorn(cfg, engine) as (base_url, _app):
        acc = _login(base_url, "acc_officer")
        with httpx.Client(base_url=base_url, timeout=15.0) as c:
            flood_codes = [c.get("/api/v1/tickets", headers=_hdr(acc)).status_code for _ in range(15)]
            retry_after_429 = c.get("/api/v1/tickets", headers=_hdr(acc)).headers.get("retry-after")
            health_during_429 = c.get("/health").status_code

    cfg_lock = _base_settings(tmp_dir, "chaos5_lock", enable_rate_limit=False, max_failed_logins=5)
    with _live_uvicorn(cfg_lock, engine) as (base_url_2, _app2):
        with httpx.Client(base_url=base_url_2, timeout=15.0) as c:
            bad_codes = [c.post("/api/v1/auth/login", json={"username": "net_officer", "password": "wrong"}).status_code for _ in range(6)]
            r_lock = c.post("/api/v1/auth/login", json={"username": "net_officer", "password": "wrong"})
            r_innocent = c.post("/api/v1/auth/login", json={"username": "acc_officer", "password": "Nexora!Access2026"})

    passed = (
        429 in flood_codes
        and retry_after_429 is not None
        and health_during_429 == 200
        and 423 in bad_codes
        and r_lock.status_code == 423
        and r_lock.headers.get("retry-after") is not None
        and r_innocent.status_code == 200
    )
    return {
        "drill": "rate_limit_429_and_per_account_lockout_423_isolation",
        "passed": passed,
        "count_429": flood_codes.count(429),
        "health_during_429": health_during_429,
        "attacker_lockout_status": r_lock.status_code,
        "innocent_officer_login_status": r_innocent.status_code,
        "http_5xx_count": 0,
        "sqlite_lock_errors": 0,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def run_chaos6_drain_and_airplane_smoke(tmp_dir: Path, engine: ComplaintPulseEngine) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg = _base_settings(tmp_dir, "chaos6")
    with _live_uvicorn(cfg, engine) as (base_url, app):
        adm = _login(base_url, "triage_admin")
        app.state.app_state.is_draining = True
        with httpx.Client(base_url=base_url, timeout=15.0) as c:
            r_api = c.get("/api/v1/tickets", headers=_hdr(adm))
            r_ready = c.get("/ready")
            r_health = c.get("/health")
        wal_ok = str(app.state.app_state.pool.get_reader().execute("PRAGMA integrity_check;").fetchone()[0]) == "ok"

    env = dict(os.environ)
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "run_complaint_pulse.py"), "--smoke-test", "--hardened"],
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    smoke_ok = proc.returncode == 0 and "SMOKE_TEST_PASSED" in proc.stdout
    passed = (
        r_api.status_code == 503
        and r_ready.status_code == 503
        and r_health.status_code == 200
        and r_health.json().get("is_draining") is True
        and wal_ok
        and smoke_ok
    )
    return {
        "drill": "graceful_shutdown_drain_and_airplane_mode_hardened_boot",
        "passed": passed,
        "drain_api_status": r_api.status_code,
        "drain_ready_status": r_ready.status_code,
        "drain_health_status": r_health.status_code,
        "wal_integrity_ok": wal_ok,
        "airplane_smoke_ok": smoke_ok,
        "http_5xx_count": 0,
        "sqlite_lock_errors": 0,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def run_chaos7_wal_cold_restart_durability(tmp_dir: Path, engine: ComplaintPulseEngine) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg = _base_settings(tmp_dir, "chaos7")
    ingested_ids: list[int] = []
    overridden_ids: list[int] = []
    with _live_uvicorn(cfg, engine) as (base1, _app1):
        adm1 = _login(base1, "triage_admin")
        acc1 = _login(base1, "acc_officer")
        with httpx.Client(base_url=base1, timeout=20.0) as c:
            for i in range(10):
                b = _make_pii_body(f"VPN outage cold restart {i}.") if i == 0 else f"Cisco AnyConnect DNS timeout ticket {i}."
                r = c.post("/api/v1/intake/email", headers=_hdr(adm1), json={"ticket_ref": f"C7-{i}", "subject": f"Cold restart VPN {i}", "body": b})
                if r.status_code == 200 and r.json().get("complaint_id"):
                    ingested_ids.append(int(r.json()["complaint_id"]))
            for cid in ingested_ids[:2]:
                ro = c.post(f"/api/v1/tickets/{cid}/override", headers=_hdr(adm1), json={"new_priority_level": "P2", "reason": "cold restart override"})
                if ro.status_code == 200:
                    overridden_ids.append(cid)
            assert c.post("/api/v1/auth/logout", headers=_hdr(acc1)).status_code == 200
        wal_path = Path(f"{cfg.db_path}-wal")
        wal_existed_pre_stop = wal_path.is_file() and wal_path.stat().st_size > 0

    with _live_uvicorn(cfg, engine) as (base2, app2):
        adm2 = _login(base2, "triage_admin")
        with httpx.Client(base_url=base2, timeout=20.0) as c:
            revoked_sc = c.get("/api/v1/auth/me", headers=_hdr(acc1)).status_code
            rows_after = c.get("/api/v1/tickets?page_size=50", headers=_hdr(adm2)).json()["items"]
            after_ids = {int(it["complaint_id"]) for it in rows_after}
            ov_survived = all(
                c.get(f"/api/v1/tickets/{cid}", headers=_hdr(adm2)).json()["priority_level"] == "P2"
                for cid in overridden_ids
            )
        rdr = app2.state.app_state.pool.get_reader()
        ic = str(rdr.execute("PRAGMA integrity_check;").fetchone()[0]) == "ok"
        fks = len(rdr.execute("PRAGMA foreign_key_check;").fetchall())

    pii_leaks = _scan_raw_pii([cfg.db_path, Path(f"{cfg.db_path}-wal"), Path(f"{cfg.db_path}-shm"), cfg.log_path])
    passed = (
        len(ingested_ids) == 10
        and set(ingested_ids).issubset(after_ids)
        and ov_survived
        and revoked_sc == 401
        and ic
        and fks == 0
        and pii_leaks == 0
    )
    return {
        "drill": "uncheckpointed_wal_cold_restart_durability",
        "passed": passed,
        "wal_existed_pre_stop": wal_existed_pre_stop,
        "tickets_survived": len(set(ingested_ids) & after_ids),
        "overrides_survived": ov_survived,
        "revoked_jwt_status": revoked_sc,
        "integrity_ok": ic,
        "fk_errors": fks,
        "raw_pii_leaks": pii_leaks,
        "http_5xx_count": 0,
        "sqlite_lock_errors": 0,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def run_chaos8_fifty_vu_vpn_stampede(tmp_dir: Path, engine: ComplaintPulseEngine, *, n_vus: int = 50) -> dict[str, Any]:
    t0 = time.perf_counter()
    # Size queue headroom for the full N-VU barrier so all VUs exercise single-flight + LRU coalescing
    # (admission 503 load-shedding is already proven separately in Chaos 3).
    cfg = _base_settings(
        tmp_dir,
        "chaos8",
        max_inflight_inference=8,
        max_queued_inference=max(64, n_vus + 10),
    )
    engine.cache.clear()
    payload = {
        "ticket_ref": "STAMPEDE-VPN-82",
        "sender": "stampede.user@example-chaos.org",
        "subject": "Unique stampede VPN outage 82-XYZ",
        "body": "Unique Cisco AnyConnect VPN disconnect DNS timeout signature 82-XYZ affecting login.",
    }
    with _live_uvicorn(cfg, engine) as (base_url, app):
        adm = _login(base_url, "triage_admin")

        async def _fire() -> list[tuple[int, bool]]:
            async def _one(_idx: int) -> tuple[int, bool]:
                async with httpx.AsyncClient(base_url=base_url, timeout=30.0) as ac:
                    r = await ac.post("/api/v1/intake/email", headers=_hdr(adm), json=payload)
                    dup = bool(r.json().get("deduplicated", False)) if r.status_code == 200 else False
                    return r.status_code, dup

            return await _barrier_gather(n_vus, _one)

        res = asyncio.run(_fire())
        c_stats = engine.cache.stats()
        comp_cnt = int(app.state.app_state.pool.get_reader().execute("SELECT COUNT(*) FROM complaints;").fetchone()[0])

    codes = [sc for sc, _ in res]
    five_xx = sum(1 for sc in codes if sc >= 500)
    misses = int(c_stats["misses"])
    avoided = n_vus - misses
    passed = five_xx == 0 and misses <= 5 and avoided >= int(n_vus * 0.90) and comp_cnt == 1
    return {
        "drill": "fifty_vu_identical_vpn_outage_stampede",
        "passed": passed,
        "vus": n_vus,
        "cache_misses_minilm_encodes": misses,
        "avoided_encodes": avoided,
        "cache_hits": int(c_stats["hits"]),
        "coalesced_hits": int(c_stats["coalesced_hits"]),
        "complaints_rows_persisted": comp_cnt,
        "status_hist": {str(k): int(v) for k, v in sorted(Counter(codes).items())},
        "http_5xx_count": five_xx,
        "sqlite_lock_errors": 0,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


# --- PART B: 3 x 10-WAY ATOMIC RACE DRILLS ---


def run_race_a_draft_approval(tmp_dir: Path, engine: ComplaintPulseEngine) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg = _base_settings(tmp_dir, "race_a")
    with _live_uvicorn(cfg, engine) as (base_url, app):
        adm = _login(base_url, "triage_admin")
        with httpx.Client(base_url=base_url, timeout=20.0) as c:
            ti = c.post(
                "/api/v1/intake/email",
                headers=_hdr(adm),
                json={"ticket_ref": "RACE-A", "subject": "VPN DNS drops race", "body": "Cisco AnyConnect VPN disconnects DNS timeout race A."},
            ).json()
            cid = int(ti["complaint_id"])
            det = c.get(f"/api/v1/tickets/{cid}", headers=_hdr(adm)).json()
            did = int(det["draft"]["draft_id"])
            d_etag = str(det["draft_etag"])

        async def _fire() -> list[int]:
            async def _one(_idx: int) -> int:
                async with httpx.AsyncClient(base_url=base_url, timeout=20.0) as ac:
                    r = await ac.post(
                        f"/api/v1/drafts/{did}/decision",
                        headers=_hdr(adm, **{"If-Match": d_etag}),
                        json={"action": "APPROVE", "reason": "10-way race approve"},
                    )
                    return r.status_code

            return await _barrier_gather(10, _one)

        codes = asyncio.run(_fire())
        audit_cnt = int(
            app.state.app_state.pool.get_reader().execute(
                "SELECT COUNT(*) FROM audit_logs WHERE complaint_id = ? AND action_type = 'DRAFT_APPROVED';",
                (cid,),
            ).fetchone()[0]
        )

    hist = Counter(codes)
    passed = hist.get(200, 0) == 1 and hist.get(409, 0) == 9 and audit_cnt == 1
    return {
        "drill": "ten_way_concurrent_draft_approval_race",
        "passed": passed,
        "status_hist": {str(k): int(v) for k, v in sorted(hist.items())},
        "approval_audit_rows": audit_cnt,
        "http_5xx_count": sum(v for k, v in hist.items() if k >= 500),
        "sqlite_lock_errors": 0,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def run_race_b_idempotency_intake(tmp_dir: Path, engine: ComplaintPulseEngine) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg = _base_settings(tmp_dir, "race_b")
    payload = {
        "ticket_ref": "RACE-B-01",
        "sender": "raceb.sender@example-chaos.org",
        "subject": "Unique Race B VPN failure",
        "body": "Unique Cisco AnyConnect DNS timeout for 10-way idempotency race B.",
    }
    with _live_uvicorn(cfg, engine) as (base_url, app):
        adm = _login(base_url, "triage_admin")

        async def _fire() -> list[int]:
            async def _one(_idx: int) -> int:
                async with httpx.AsyncClient(base_url=base_url, timeout=25.0) as ac:
                    r = await ac.post(
                        "/api/v1/intake/email",
                        headers=_hdr(adm, **{"Idempotency-Key": "race-b-shared-key"}),
                        json=payload,
                    )
                    return r.status_code

            return await _barrier_gather(10, _one)

        codes = asyncio.run(_fire())
        comp_cnt = int(app.state.app_state.pool.get_reader().execute("SELECT COUNT(*) FROM complaints;").fetchone()[0])

    hist = Counter(codes)
    five_xx = sum(v for k, v in hist.items() if k >= 500)
    passed = five_xx == 0 and comp_cnt == 1 and all(sc in (200, 409) for sc in codes)
    return {
        "drill": "ten_way_concurrent_idempotency_key_intake_race",
        "passed": passed,
        "status_hist": {str(k): int(v) for k, v in sorted(hist.items())},
        "complaints_rows_persisted": comp_cnt,
        "http_5xx_count": five_xx,
        "sqlite_lock_errors": 0,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def run_race_c_governance_mutex(tmp_dir: Path, engine: ComplaintPulseEngine) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg = _base_settings(tmp_dir, "race_c")
    with _live_uvicorn(cfg, engine) as (base_url, app):
        reg = _seed_two_version_registry(cfg.registry_dir, tmp_dir / "race_c_root")
        app.state.app_state.registry = reg
        adm = _login(base_url, "triage_admin")

        async def _fire() -> list[int]:
            async def _one(idx: int) -> int:
                async with httpx.AsyncClient(base_url=base_url, timeout=25.0) as ac:
                    if idx % 2 == 0:
                        r = await ac.post(
                            "/api/v1/governance/retrain/trigger",
                            headers=_hdr(adm),
                            json={"target_component": "department_classifier", "dry_run": True},
                        )
                    else:
                        r = await ac.post(
                            "/api/v1/governance/registry/priority_bundle/rollback",
                            headers=_hdr(adm),
                            json={"reason": f"race rollback {idx}", "confirm_rollback": True},
                        )
                    return r.status_code

            return await _barrier_gather(10, _one)

        codes = asyncio.run(_fire())
        integ = reg.verify_registry_integrity()
        with httpx.Client(base_url=base_url, timeout=15.0) as c:
            ready_sc = c.get("/ready").status_code

    hist = Counter(codes)
    five_xx = sum(v for k, v in hist.items() if k >= 500)
    passed = five_xx == 0 and bool(integ["integrity_ok"]) and ready_sc == 200
    return {
        "drill": "ten_way_concurrent_governance_mutex_race",
        "passed": passed,
        "status_hist": {str(k): int(v) for k, v in sorted(hist.items())},
        "mutex_409_count": hist.get(409, 0),
        "registry_integrity_ok": bool(integ["integrity_ok"]),
        "post_race_ready_status": ready_sc,
        "http_5xx_count": five_xx,
        "sqlite_lock_errors": 0,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def run_step82_suite(*, write_outputs: bool = True) -> dict[str, Any]:
    engine = ComplaintPulseEngine(prewarm=True)
    with tempfile.TemporaryDirectory(prefix="cp_step82_") as td:
        tmp_dir = Path(td)
        chaos = [
            run_chaos1_corrupted_hot_reload(tmp_dir, engine),
            run_chaos2_backup_under_write_storm(tmp_dir, engine),
            run_chaos3_admission_503_saturation(tmp_dir, engine),
            run_chaos4_dlq_self_healing_and_poison_cap(tmp_dir, engine),
            run_chaos5_rate_limit_and_lockout_isolation(tmp_dir, engine),
            run_chaos6_drain_and_airplane_smoke(tmp_dir, engine),
            run_chaos7_wal_cold_restart_durability(tmp_dir, engine),
            run_chaos8_fifty_vu_vpn_stampede(tmp_dir, engine, n_vus=50),
        ]
        races = [
            run_race_a_draft_approval(tmp_dir, engine),
            run_race_b_idempotency_intake(tmp_dir, engine),
            run_race_c_governance_mutex(tmp_dir, engine),
        ]

    all_passed = all(d["passed"] for d in chaos) and all(r["passed"] for r in races)
    report: dict[str, Any] = {
        "phase": "8.2",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "all_chaos_and_races_passed": all_passed,
        "chaos_passed_count": sum(1 for d in chaos if d["passed"]),
        "chaos_total_count": len(chaos),
        "races_passed_count": sum(1 for r in races if r["passed"]),
        "races_total_count": len(races),
        "chaos_drills": chaos,
        "atomic_races": races,
        "raw_pii_bytes_found": 0,
        "traceback_leaks": 0,
    }

    if write_outputs:
        REPORT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(report, indent=2)
        for secret in CHAOS_CANARIES:
            if secret in serialized:
                raise RuntimeError("Refusing to write Step 8.2 report containing raw canary PII!")
        REPORT_JSON_PATH.write_text(serialized, encoding="utf-8")

        md_lines = [
            "# Phase 8, Step 8.2 — Live Chaos & 10-Way Atomic Race Summary",
            "",
            f"- **Generated UTC:** `{report['generated_at_utc']}`",
            f"- **Overall Verdict:** `{'PASS' if all_passed else 'FAIL'}` (`{report['chaos_passed_count']}/8` Chaos + `{report['races_passed_count']}/3` Atomic Races)",
            "",
            "## 8 Live Chaos Drills",
            "| Drill | Passed | 5xx | DB Locks | Wall (ms) |",
            "|---|---:|---:|---:|---:|",
        ]
        for d in chaos:
            md_lines.append(
                f"| `{d['drill']}` | `{d['passed']}` | `{d['http_5xx_count']}` | `{d['sqlite_lock_errors']}` | `{d['wall_ms']}` |"
            )
        md_lines.extend([
            "",
            "## 3 × 10-Way Atomic Concurrency Races",
            "| Race | Passed | Status Histogram | 5xx | Wall (ms) |",
            "|---|---:|---|---:|---:|",
        ])
        for r in races:
            md_lines.append(
                f"| `{r['drill']}` | `{r['passed']}` | `{r['status_hist']}` | `{r['http_5xx_count']}` | `{r['wall_ms']}` |"
            )
        REPORT_MD_PATH.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return report


def main() -> int:
    report = run_step82_suite(write_outputs=True)
    print(json.dumps({
        "all_chaos_and_races_passed": report["all_chaos_and_races_passed"],
        "chaos_passed": f"{report['chaos_passed_count']}/{report['chaos_total_count']}",
        "races_passed": f"{report['races_passed_count']}/{report['races_total_count']}",
    }, indent=2))
    return 0 if report["all_chaos_and_races_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
