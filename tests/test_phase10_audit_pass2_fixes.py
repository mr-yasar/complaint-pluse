"""Phase 10 Pass 2 — 16 Non-Mocked Forensic Audit Remediation Regression Tests."""

from __future__ import annotations

import asyncio
import ast
import re
import sqlite3
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from api.app import create_app
from api.auth import SEEDED_OFFICERS, LoginAttemptTracker
from api.config import APISettings
from api.middleware import SlidingWindowRateLimiter
from api.schemas import (
    DemoReplayRequest,
    DriftEvaluateRequest,
    RegistryRollbackRequest,
    RetrainTriggerRequest,
    SpikeAckRequest,
)
from api.state import ensure_api_runtime_tables, seed_nexora_officers
from core.db import init_database
from core.db_ops import ensure_production_indexes_and_dlq
from core.model_registry import ModelRegistry
from core.pipeline_engine import ComplaintPulseEngine
from scripts.verify_release_ready import (
    PROJECT_ROOT,
    gate_6_zero_broken_links_and_balanced_fences,
    gate_10_secret_scan_large_file_and_repo_hygiene,
)


@pytest.fixture(scope="module")
def shared_engine() -> ComplaintPulseEngine:
    return ComplaintPulseEngine(prewarm=True)


def _settings(tmp_path: Path, **overrides: object) -> APISettings:
    base: dict[str, object] = {
        "db_path": tmp_path / "p2.db",
        "log_path": tmp_path / "p2.jsonl",
        "registry_dir": tmp_path / "reg",
        "jwt_secret_key": "P" * 48,
        "frontend_dist_dir": PROJECT_ROOT / "frontend" / "dist",
        "serve_frontend": True,
        "enable_rate_limit": False,
    }
    base.update(overrides)
    return APISettings(**base)  # type: ignore[arg-type]


def _login(client: TestClient, username: str) -> str:
    spec = next(o for o in SEEDED_OFFICERS if o["username"] == username)
    resp = client.post(
        "/api/v1/auth/login",
        json={"username": username, "password": spec["default_password"]},
    )
    assert resp.status_code == 200, resp.text
    return str(resp.json()["access_token"])


def _hdr(token: str, **extra: str) -> dict[str, str]:
    h = {"Authorization": f"Bearer {token}"}
    h.update(extra)
    return h


def test_p1_sec1_frontend_dist_zero_plaintext_dev_passwords() -> None:
    dist_dir = PROJECT_ROOT / "frontend" / "dist"
    assert dist_dir.is_dir()
    banned = (
        "Nexora" + "!Access2026",
        "Nexora" + "!Network2026",
        "Nexora" + "!App2026",
        "Nexora" + "!Admin2026",
        "Nexora" + "!",
    )
    files = sorted(p for p in dist_dir.rglob("*") if p.is_file() and p.suffix in {".html", ".js", ".css"})
    assert len(files) >= 2
    for fp in files:
        txt = fp.read_text(encoding="utf-8", errors="ignore")
        for tok in banned:
            assert tok not in txt, f"Hardcoded password leaked into {fp.name}"


def test_p1_sec2_hardened_mode_fails_closed_on_missing_short_or_default_passwords(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "hard.db"
    init_database(db_path=db_path, reset=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    ensure_api_runtime_tables(conn)

    # 1. Missing env vars -> RuntimeError
    for spec in SEEDED_OFFICERS:
        monkeypatch.delenv(spec["password_env"], raising=False)
    with pytest.raises(RuntimeError, match="requires environment variable"):
        seed_nexora_officers(conn, hardened=True)

    # 2. Short password (<12 chars) -> RuntimeError
    for spec in SEEDED_OFFICERS:
        monkeypatch.setenv(spec["password_env"], "Short123!")
    with pytest.raises(RuntimeError, match="at least 12"):
        seed_nexora_officers(conn, hardened=True)

    # 3. Default dev password -> RuntimeError
    for spec in SEEDED_OFFICERS:
        monkeypatch.setenv(spec["password_env"], spec["default_password"])
    with pytest.raises(RuntimeError, match="rejects known default"):
        seed_nexora_officers(conn, hardened=True)

    # 4. Distinct strong env passwords -> succeeds
    for idx, spec in enumerate(SEEDED_OFFICERS):
        monkeypatch.setenv(spec["password_env"], f"HardenedStrongPass#{idx:02d}_2026!")
    ids = seed_nexora_officers(conn, hardened=True)
    assert len(ids) == 4
    conn.close()


def test_p1_perf1_auth_login_offloads_pbkdf2_and_does_not_stall_concurrent_health(
    tmp_path: Path, shared_engine: ComplaintPulseEngine
) -> None:
    src = (PROJECT_ROOT / "api" / "app.py").read_text(encoding="utf-8")
    assert "asyncio.to_thread(_verify_login_sync)" in src

    app = create_app(_settings(tmp_path), shared_engine=shared_engine)

    async def _run() -> tuple[list[int], list[int]]:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
            login_tasks = [
                ac.post("/api/v1/auth/login", json={"username": "unknown_user_x", "password": "wrong"})
                for _ in range(3)
            ]
            health_tasks = [ac.get("/health") for _ in range(5)]
            res = await asyncio.gather(*login_tasks, *health_tasks)
        return [r.status_code for r in res[:3]], [r.status_code for r in res[3:]]

    with TestClient(app):
        login_codes, health_codes = asyncio.run(_run())
    assert login_codes == [401, 401, 401]
    assert health_codes == [200, 200, 200, 200, 200]


def test_p1_perf2_governance_retrain_and_rollback_offload_sync_work_via_to_thread() -> None:
    gov_src = (PROJECT_ROOT / "api" / "routers" / "governance.py").read_text(encoding="utf-8")
    app_src = (PROJECT_ROOT / "api" / "app.py").read_text(encoding="utf-8")
    assert "asyncio.to_thread(_run_retrain)" in gov_src
    assert "asyncio.to_thread(_run_rollback)" in gov_src
    assert "SELECT email_id, is_it FROM emails_ingested WHERE content_sha256" not in app_src
    # Confirm valid AST for both files
    ast.parse(gov_src)
    ast.parse(app_src)


def test_p1_aud1_gate6_case_sensitive_link_check_fails_closed_on_wrong_case(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "real_guide.md").write_text("# Real\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# Index\n\nSee [guide](docs/REAL_GUIDE.md).\n", encoding="utf-8")
    res = gate_6_zero_broken_links_and_balanced_fences(tmp_path)
    assert res["passed"] is False
    assert any("REAL_GUIDE.md" in ln for ln in res["broken_links"])


def test_p1_aud1_gate10_dist_scan_fails_closed_on_baked_password_in_tmp(tmp_path: Path) -> None:
    dist_assets = tmp_path / "frontend" / "dist" / "assets"
    dist_assets.mkdir(parents=True)
    leaked_pw = "Nexora" + "!Admin2026"
    (dist_assets / "app.js").write_text(f'const pw = "{leaked_pw}";\n', encoding="utf-8")
    res = gate_10_secret_scan_large_file_and_repo_hygiene(tmp_path)
    assert res["passed"] is False
    assert len(res["dist_password_hits"]) == 1


def test_p2_api1_rollback_omitting_confirm_rollback_fails_closed_422(
    tmp_path: Path, shared_engine: ComplaintPulseEngine
) -> None:
    req = RegistryRollbackRequest(reason="valid rollback reason")
    assert req.confirm_rollback is False

    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        resp = client.post(
            "/api/v1/governance/registry/any_bundle/rollback",
            headers=_hdr(adm),
            json={"reason": "omitted confirm flag"},
        )
        assert resp.status_code == 422


def test_p2_api2_idempotency_concurrent_different_payloads_returns_409_no_overwrite(
    tmp_path: Path, shared_engine: ComplaintPulseEngine
) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)

    async def _race() -> list[int]:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
            adm = (
                await ac.post(
                    "/api/v1/auth/login",
                    json={"username": "triage_admin", "password": SEEDED_OFFICERS[3]["default_password"]},
                )
            ).json()["access_token"]
            hdr = {"Authorization": f"Bearer {adm}", "Idempotency-Key": "race-diff-key-01"}
            p1 = {"subject": "VPN tunnel dropped floor 1", "body": "Cisco AnyConnect disconnects every minute."}
            p2 = {"subject": "SAP billing export crash", "body": "HTTP 500 stack trace when exporting CSV ledger."}
            responses = await asyncio.gather(
                ac.post("/api/v1/intake/email", headers=hdr, json=p1),
                ac.post("/api/v1/intake/email", headers=hdr, json=p2),
            )
            return sorted(r.status_code for r in responses)

    with TestClient(app) as client:
        codes = asyncio.run(_race())
        assert codes == [200, 409], codes
        cnt = app.state.app_state.pool.get_reader().execute("SELECT COUNT(*) FROM api_idempotency_keys;").fetchone()[0]
        assert int(cnt) == 1
        _ = client


def test_p2_api2_idempotency_concurrent_identical_payloads_preserves_200_single_row(
    tmp_path: Path, shared_engine: ComplaintPulseEngine
) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)

    async def _race() -> list[int]:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
            adm = (
                await ac.post(
                    "/api/v1/auth/login",
                    json={"username": "triage_admin", "password": SEEDED_OFFICERS[3]["default_password"]},
                )
            ).json()["access_token"]
            hdr = {"Authorization": f"Bearer {adm}", "Idempotency-Key": "race-same-key-01"}
            payload = {"subject": "Corporate Wi-Fi DNS outage", "body": "Branch subnet cannot resolve internal hosts."}
            responses = await asyncio.gather(
                *[ac.post("/api/v1/intake/email", headers=hdr, json=payload) for _ in range(10)]
            )
            return [r.status_code for r in responses]

    with TestClient(app):
        codes = asyncio.run(_race())
        assert codes == [200] * 10, codes
        db_rows = app.state.app_state.pool.get_reader().execute("SELECT COUNT(*) FROM emails_ingested;").fetchone()[0]
        assert int(db_rows) == 1


def test_p2_api3_intake_batch_returns_exact_email_id_and_true_deduplicated_flag(
    tmp_path: Path, shared_engine: ComplaintPulseEngine
) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        item = {
            "sender": "batch.dedup@example.invalid",
            "subject": "Okta MFA push timeout",
            "body": "Authenticator push expires repeatedly during SSO sign-in.",
        }
        r1 = client.post("/api/v1/intake/batch", headers=_hdr(adm), json={"items": [item]})
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["committed_count"] == 1 and d1["deduplicated_count"] == 0
        assert d1["items"][0]["deduplicated"] is False
        eid1 = d1["items"][0]["email_id"]
        assert eid1 >= 1

        r2 = client.post("/api/v1/intake/batch", headers=_hdr(adm), json={"items": [item]})
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["committed_count"] == 0 and d2["deduplicated_count"] == 1
        assert d2["items"][0]["deduplicated"] is True
        assert d2["items"][0]["email_id"] == eid1


def test_p2_api4_queue_summary_uses_final_dept_and_scopes_spikes_per_dept(
    tmp_path: Path, shared_engine: ComplaintPulseEngine
) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        net = _login(client, "net_officer")
        app_tok = _login(client, "app_officer")
        # Ingest a NETWORK ticket
        r_in = client.post(
            "/api/v1/intake/email",
            headers=_hdr(adm),
            json={
                "subject": "Corporate VPN tunnel drops",
                "body": "AnyConnect IPSec VPN drops every 2 minutes on branch Wi-Fi with DNS timeout.",
            },
        )
        assert r_in.status_code == 200
        cid = r_in.json()["complaint_id"]
        assert cid is not None
        orig_dept = r_in.json()["department"]
        target_dept = "APPLICATION" if orig_dept != "APPLICATION" else "NETWORK"
        # Override department
        r_ov = client.post(
            f"/api/v1/tickets/{cid}/override",
            headers=_hdr(adm),
            json={"new_department": target_dept, "reason": "Reassigned after triage review"},
        )
        assert r_ov.status_code == 200
        # Verify final_dept is counted in queue_summary
        s_target = client.get(f"/api/v1/queue/summary?department={target_dept}", headers=_hdr(adm)).json()
        s_orig = client.get(f"/api/v1/queue/summary?department={orig_dept}", headers=_hdr(adm)).json()
        assert s_target["total_complaints"] == 1
        assert s_orig["total_complaints"] == 0

        # Insert an OPEN spike alert on a NETWORK cluster and verify scope isolation
        state = app.state.app_state
        net_db_cid = next(db_cid for db_cid, dept in state.cluster_dept_map.items() if dept == "NETWORK")
        state.pool.get_writer().execute(
            """
            INSERT INTO spike_alerts (cluster_id, window_start, window_end, unique_sender_count, raw_email_count, baseline_mean, baseline_std, z_score, status)
            VALUES (?, '2026-12-23 10:00:00', '2026-12-23 11:00:00', 8, 12, 1.0, 0.5, 6.0, 'OPEN');
            """,
            (net_db_cid,),
        )
        state.pool.get_writer().commit()
        assert client.get("/api/v1/queue/summary", headers=_hdr(net)).json()["active_spike_alerts"] == 1
        assert client.get("/api/v1/queue/summary", headers=_hdr(app_tok)).json()["active_spike_alerts"] == 0


def test_p2_api5_and_sec1_cors_allows_if_match_and_index_html_drops_unsafe_inline(
    tmp_path: Path, shared_engine: ComplaintPulseEngine
) -> None:
    html = (PROJECT_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    m = re.search(r"script-src\s+([^;\"]+)", html)
    assert m is not None
    assert "'unsafe-inline'" not in m.group(1)

    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        preflight = client.options(
            "/api/v1/tickets/1/override",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Authorization,If-Match,Content-Type",
            },
        )
        assert preflight.status_code == 200
        allow_hdrs = preflight.headers.get("access-control-allow-headers", "").lower()
        assert "if-match" in allow_hdrs


def test_p2_db1_spike_alerts_query_uses_index_in_explain_query_plan() -> None:
    conn = sqlite3.connect(":memory:")
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.executescript((PROJECT_ROOT / "schema.sql").read_text(encoding="utf-8"))
    ensure_production_indexes_and_dlq(conn, run_analyze=False)
    plan = [
        r[3]
        for r in conn.execute(
            "EXPLAIN QUERY PLAN SELECT alert_id FROM spike_alerts WHERE cluster_id = ? AND status = 'OPEN';",
            (1,),
        ).fetchall()
    ]
    conn.close()
    assert any("idx_spike_alerts_cluster_status" in step and "SEARCH" in step for step in plan), plan


def test_p2_mem1_login_tracker_and_rate_limiter_evict_stale_keys_bounded() -> None:
    tracker = LoginAttemptTracker(max_failures=5, lockout_seconds=60, max_tracked_keys=20)
    for i in range(60):
        tracker.record_failure(f"spray_{i}")
    assert len(tracker._failures) <= 20
    assert len(tracker._last_seen) <= 20

    limiter = SlidingWindowRateLimiter(max_requests=5, window_seconds=60, max_tracked_clients=20)
    for i in range(60):
        limiter.allow(f"10.0.0.{i}")
    assert len(limiter._buckets) <= 20


def test_p2_dep1_requirements_lock_portable_pinned_and_zero_file_urls() -> None:
    lock_path = PROJECT_ROOT / "requirements-lock.txt"
    assert lock_path.is_file()
    txt = lock_path.read_text(encoding="utf-8")
    assert "file:" + "///" not in txt
    assert "-e " not in txt
    req_pkgs = {
        re.split(r"[<>=!~\[]", ln.strip())[0].lower().replace("_", "-")
        for ln in (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    }
    lock_pkgs: set[str] = set()
    for ln in txt.splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        assert "==" in s, f"Unpinned entry in requirements-lock.txt: {s}"
        lock_pkgs.add(s.split("==", 1)[0].strip().lower().replace("_", "-"))
    assert req_pkgs == lock_pkgs


def test_p3_api_hardening_strict_bools_no_network_fallback_and_no_raw_backup_path(
    tmp_path: Path, shared_engine: ComplaintPulseEngine
) -> None:
    # 1. StrictBool enforced across remaining request models
    with pytest.raises(Exception):
        SpikeAckRequest(note="valid note", mark_resolved="yes")  # type: ignore[arg-type]
    with pytest.raises(Exception):
        DriftEvaluateRequest(persist="true")  # type: ignore[arg-type]
    with pytest.raises(Exception):
        RetrainTriggerRequest(dry_run=1)  # type: ignore[arg-type]
    with pytest.raises(Exception):
        DemoReplayRequest(run_full_cascade="yes")  # type: ignore[arg-type]

    # 2. Fail-closed UNMAPPED cluster fallback in ops.py
    ops_src = (PROJECT_ROOT / "api" / "routers" / "ops.py").read_text(encoding="utf-8")
    assert 'cluster_dept_map.get(cid, "NETWORK")' not in ops_src
    assert 'cluster_dept_map.get(int(row["cluster_id"]), "NETWORK")' not in ops_src
    assert 'cluster_dept_map.get(int(cluster_id), "NETWORK")' not in ops_src

    # 3. Rollback returns basename only (`db_backup_filename`), never raw filesystem path
    reg_dir = tmp_path / "reg_rb"
    live = tmp_path / "a.bin"
    live.write_bytes(b"V1")
    reg = ModelRegistry(reg_dir, project_root=tmp_path)
    reg.register_initial_bundle("rb_bundle", {"a": live})
    cand = tmp_path / "cand.bin"
    cand.write_bytes(b"V2")
    reg.promote_bundle("rb_bundle", {"a": cand}, {"a": live}, metrics={"f1": 0.9}, promoted_by="test")

    app = create_app(_settings(tmp_path, registry_dir=reg_dir), shared_engine=shared_engine)
    with TestClient(app) as client:
        app.state.app_state.registry = reg
        adm = _login(client, "triage_admin")
        resp = client.post(
            "/api/v1/governance/registry/rb_bundle/rollback",
            headers=_hdr(adm),
            json={"reason": "verify basename backup", "confirm_rollback": True},
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert "db_backup_path" not in body
        bname = body["db_backup_filename"]
        assert bname is not None and "/" not in bname and "\\" not in bname
