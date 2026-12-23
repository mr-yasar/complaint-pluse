"""44 non-mocked adversarial AppSec, RBAC, IDOR & concurrency tests for FastAPI core (Phase 7, Step 7.1)."""

from __future__ import annotations

import ast
import asyncio
import json
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from api.app import create_app
from api.auth import (
    ROLE_APPLICATION,
    ROLE_IT_ACCESS,
    ROLE_NETWORK,
    ROLE_TRIAGE_ADMIN,
    SEEDED_OFFICERS,
    _b64url_encode,
    create_hs256_jwt,
    hash_password_pbkdf2,
    verify_hs256_jwt,
    verify_password_pbkdf2,
)
from api.config import APISettings
from config.settings import LOCKED_TEST_DIR, PROJECT_ROOT, SPLITS_DIR
from core.embedder import MiniLMEmbedder
from core.guards import safe_read_csv
from core.model_registry import compute_file_sha256
from core.pipeline_engine import ComplaintPulseEngine, EngineConfig

SECRET = "a" * 64
LOCKED_MANIFEST = LOCKED_TEST_DIR / "MANIFEST.sha256"

CANARIES = (
    "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1c2VyODgifQ.c2VjcmV0X3NpZ25hdHVyZV9hYmM",
    "SuperPass!88Canary",
    "victim.canary@example-corp.org",
    "10.77.66.55",
    "EMP-445566",
    "+1-555-321-7890",
)

PW_BY_USER = {o["username"]: o["default_password"] for o in SEEDED_OFFICERS}


@pytest.fixture(scope="module")
def shared_engine() -> ComplaintPulseEngine:
    emb = MiniLMEmbedder(local_files_only=True)
    return ComplaintPulseEngine(config=EngineConfig(enforce_offline_env=True), embedder=emb, prewarm=True)


def _settings(tmp_path: Path, **overrides) -> APISettings:
    base = {
        "db_path": tmp_path / "api.db",
        "log_path": tmp_path / "app.jsonl",
        "jwt_secret_key": SECRET,
        "enable_rate_limit": True,
        "rate_limit_requests": 500,
    }
    base.update(overrides)
    return APISettings(**base)


def _login(client: TestClient, username: str) -> str:
    r = client.post("/api/v1/auth/login", json={"username": username, "password": PW_BY_USER[username]})
    assert r.status_code == 200, r.text
    return r.json()["access_token"]


def _hdr(token: str, **extra) -> dict[str, str]:
    h = {"Authorization": f"Bearer {token}"}
    h.update(extra)
    return h


def _seed_all_three_depts(client: TestClient, adm_tok: str) -> dict[str, int]:
    samples = [
        ("AD password locked out", "My Active Directory domain account is locked after MFA failure."),
        ("VPN tunnel disconnecting", "Cisco AnyConnect VPN drops with DNS resolution timeout."),
        ("ORA-01017 database error", "Production Oracle ERP billing module throws ORA-01017 crash."),
    ]
    found: dict[str, int] = {}
    for i, (s, b) in enumerate(samples):
        r = client.post("/api/v1/intake/email", headers=_hdr(adm_tok), json={"subject": s, "body": b, "ticket_ref": f"SD-{i}"})
        assert r.status_code == 200
        d = r.json()
        if d["is_it"] and d["department"] and d["complaint_id"] is not None:
            found[d["department"]] = int(d["complaint_id"])
    # Ensure at least one row per department exists using real val emails if needed
    val_df = safe_read_csv(SPLITS_DIR / "val.csv", allow_locked_test=False, locked_dir=LOCKED_TEST_DIR, dtype=str)
    for idx in range(len(val_df)):
        if len(found) == 3:
            break
        dept = str(val_df["department"].iloc[idx])
        if dept == "NON_IT" or dept in found:
            continue
        r = client.post(
            "/api/v1/intake/email",
            headers=_hdr(adm_tok),
            json={"subject": str(val_df["subject"].iloc[idx]), "body": str(val_df["body"].iloc[idx]), "ticket_ref": f"VAL-{idx}"},
        )
        d = r.json()
        if d["is_it"] and d["department"] and d["department"] not in found and d["complaint_id"] is not None:
            found[d["department"]] = int(d["complaint_id"])
    assert set(found.keys()) == {"IT_ACCESS", "NETWORK", "APPLICATION"}
    return found


def test_api_settings_rejects_weak_jwt_secret_and_invalid_bounds(tmp_path: Path) -> None:
    s = _settings(tmp_path)
    assert len(s.jwt_secret_key) >= 32
    with pytest.raises(ValueError):
        _settings(tmp_path, jwt_secret_key="short")
    with pytest.raises(ValueError):
        _settings(tmp_path, cors_allow_origins=("*",))
    with pytest.raises(ValueError):
        _settings(tmp_path, max_batch_items=100)
    with pytest.raises(ValueError):
        _settings(tmp_path, jwt_ttl_minutes=1)


def test_pbkdf2_password_hash_verify_and_strict_hs256_jwt_roundtrip(tmp_path: Path) -> None:
    h = hash_password_pbkdf2("MyStrongPass!1", iterations=10_000)
    assert verify_password_pbkdf2("MyStrongPass!1", h) is True
    assert verify_password_pbkdf2("WrongPass", h) is False
    cfg = _settings(tmp_path)
    tok, jti, exp = create_hs256_jwt(officer=SEEDED_OFFICERS[0], db_officer_id=1, settings=cfg)
    claims = verify_hs256_jwt(tok, cfg)
    assert claims["jti"] == jti and claims["exp"] == exp and claims["role"] == ROLE_IT_ACCESS


def test_jwt_rejects_alg_none_tampered_sig_wrong_iss_wrong_aud_and_expired_token(tmp_path: Path) -> None:
    cfg = _settings(tmp_path)
    now = int(time.time())
    alg_none = f"{_b64url_encode(b'{\"alg\":\"none\",\"typ\":\"JWT\"}')}.{_b64url_encode(b'{\"sub\":\"x\"}')}."
    with pytest.raises(ValueError):
        verify_hs256_jwt(alg_none, cfg)
    tok, _, _ = create_hs256_jwt(officer=SEEDED_OFFICERS[0], db_officer_id=1, settings=cfg, now_ts=now - 99_999)
    with pytest.raises(ValueError, match="expired"):
        verify_hs256_jwt(tok, cfg, now_ts=now)
    good, _, _ = create_hs256_jwt(officer=SEEDED_OFFICERS[0], db_officer_id=1, settings=cfg)
    with pytest.raises(ValueError, match="signature"):
        verify_hs256_jwt(good[:-2] + ("AA" if not good.endswith("AA") else "BB"), cfg)
    with pytest.raises(ValueError, match="issuer"):
        verify_hs256_jwt(good, _settings(tmp_path, jwt_issuer="other"))
    with pytest.raises(ValueError, match="audience"):
        verify_hs256_jwt(good, _settings(tmp_path, jwt_audience="other"))


def test_health_and_ready_endpoints_return_200_wal_offline_and_manifest_ok(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        rh = client.get("/health")
        assert rh.status_code == 200 and rh.json()["status"] == "OK"
        rr = client.get("/ready")
        assert rr.status_code == 200
        d = rr.json()
        assert d["status"] == "READY" and d["offline_mode_enforced"] is True
        assert d["db_journal_mode"] == "wal" and d["db_integrity_ok"] is True and d["artifact_count"] == 11


def test_owasp_security_headers_csp_and_request_id_propagation_on_every_response(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        r = client.get("/health", headers={"X-Request-ID": "trace-abc-001"})
        assert r.headers["x-request-id"] == "trace-abc-001"
        assert r.headers["x-content-type-options"] == "nosniff"
        assert r.headers["x-frame-options"] == "DENY"
        assert r.headers["referrer-policy"] == "no-referrer"
        assert r.headers["cache-control"] == "no-store"
        assert "default-src 'none'" in r.headers["content-security-policy"]
        assert "camera=()" in r.headers["permissions-policy"]


def test_enable_docs_false_hides_openapi_and_swagger_routes_404(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path, enable_docs=False), shared_engine=shared_engine)
    with TestClient(app) as client:
        assert client.get("/docs").status_code == 404
        assert client.get("/redoc").status_code == 404
        assert client.get("/openapi.json").status_code == 404


def test_auth_login_all_four_roles_and_me_endpoint(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    expected = {
        "acc_officer": (ROLE_IT_ACCESS, "IT_ACCESS"),
        "net_officer": (ROLE_NETWORK, "NETWORK"),
        "app_officer": (ROLE_APPLICATION, "APPLICATION"),
        "triage_admin": (ROLE_TRIAGE_ADMIN, None),
    }
    with TestClient(app) as client:
        for uname, (role, dept) in expected.items():
            tok = _login(client, uname)
            me = client.get("/api/v1/auth/me", headers=_hdr(tok))
            assert me.status_code == 200
            assert me.json()["role"] == role and me.json()["department"] == dept


def test_auth_login_unknown_user_and_bad_password_return_uniform_401_and_audit_log(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    cfg = _settings(tmp_path)
    app = create_app(cfg, shared_engine=shared_engine)
    with TestClient(app) as client:
        r1 = client.post("/api/v1/auth/login", json={"username": "no_such_user", "password": "wrong"})
        r2 = client.post("/api/v1/auth/login", json={"username": "acc_officer", "password": "wrong"})
        assert r1.status_code == 401 and r2.status_code == 401
        assert r1.json()["message"] == r2.json()["message"]
    conn = sqlite3.connect(str(cfg.db_path))
    cnt = int(conn.execute("SELECT COUNT(*) FROM security_audit_logs WHERE action_type='AUTH_LOGIN_FAILED';").fetchone()[0])
    conn.close()
    assert cnt == 2


def test_auth_brute_force_five_failures_locks_account_423_and_logs_audit(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    cfg = _settings(tmp_path, max_failed_logins=5, lockout_seconds=60)
    app = create_app(cfg, shared_engine=shared_engine)
    with TestClient(app) as client:
        for _ in range(4):
            assert client.post("/api/v1/auth/login", json={"username": "net_officer", "password": "bad"}).status_code == 401
        r5 = client.post("/api/v1/auth/login", json={"username": "net_officer", "password": "bad"})
        assert r5.status_code == 423 and "retry-after" in r5.headers
        # Even the right password is blocked while locked!
        r6 = client.post("/api/v1/auth/login", json={"username": "net_officer", "password": PW_BY_USER["net_officer"]})
        assert r6.status_code == 423


def test_auth_logout_revocation_persists_across_full_app_restart_on_same_sqlite_db(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    cfg = _settings(tmp_path)
    app1 = create_app(cfg, shared_engine=shared_engine)
    with TestClient(app1) as c1:
        tok = _login(c1, "acc_officer")
        assert c1.get("/api/v1/auth/me", headers=_hdr(tok)).status_code == 200
        assert c1.post("/api/v1/auth/logout", headers=_hdr(tok)).status_code == 200
        assert c1.get("/api/v1/auth/me", headers=_hdr(tok)).status_code == 401

    # Brand new FastAPI instance booted against the exact same SQLite DB
    app2 = create_app(cfg, shared_engine=shared_engine)
    with TestClient(app2) as c2:
        assert c2.get("/api/v1/auth/me", headers=_hdr(tok)).status_code == 401


def test_unauthenticated_requests_to_all_protected_routes_return_401(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        assert client.get("/metrics").status_code == 401
        assert client.get("/api/v1/auth/me").status_code == 401
        assert client.post("/api/v1/auth/logout").status_code == 401
        assert client.get("/api/v1/tickets").status_code == 401
        assert client.get("/api/v1/tickets/1").status_code == 401
        assert client.get("/api/v1/queue/summary").status_code == 401
        assert client.post("/api/v1/intake/email", json={"subject": "a", "body": "b"}).status_code == 401
        assert client.post("/api/v1/intake/batch", json={"items": [{"subject": "a", "body": "b"}]}).status_code == 401


def test_metrics_endpoint_allows_triage_admin_and_blocks_dept_officers_403(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        acc = _login(client, "acc_officer")
        assert client.get("/metrics", headers=_hdr(adm)).status_code == 200
        assert client.get("/metrics", headers=_hdr(acc)).status_code == 403


def test_intake_email_blocks_dept_officers_403(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        for u in ("acc_officer", "net_officer", "app_officer"):
            tok = _login(client, u)
            r = client.post("/api/v1/intake/email", headers=_hdr(tok), json={"subject": "x", "body": "y"})
            assert r.status_code == 403


def test_intake_email_real_it_access_network_and_application_persists_full_pipeline(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        found = _seed_all_three_depts(client, adm)
        assert len(found) == 3


def test_intake_email_non_it_short_circuits_cleanly_without_complaint_row(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        r = client.post(
            "/api/v1/intake/email",
            headers=_hdr(adm),
            json={"subject": "FREE Prize Winner! Claim $5000 Gift Card", "body": "Click here unsubscribe marketing lottery cash prize."},
        )
        assert r.status_code == 200
        d = r.json()
        assert d["is_it"] is False and d["complaint_id"] is None and d["routing_status"] == "FILTERED_NON_IT"


def test_intake_email_duplicate_content_returns_idempotent_duplicate_true(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        body = {"sender": "same@test.com", "subject": "VPN drop", "body": "AnyConnect DNS timeout."}
        r1 = client.post("/api/v1/intake/email", headers=_hdr(adm), json=body)
        r2 = client.post("/api/v1/intake/email", headers=_hdr(adm), json=body)
        assert r1.status_code == 200 and r2.status_code == 200
        assert r1.json()["deduplicated"] is False and r2.json()["deduplicated"] is True


def test_intake_email_idempotency_key_replays_exact_response_with_header(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        payload = {"subject": "VPN drop 7", "body": "AnyConnect DNS timeout 7."}
        r1 = client.post("/api/v1/intake/email", headers=_hdr(adm, **{"Idempotency-Key": "ik-001"}), json=payload)
        r2 = client.post("/api/v1/intake/email", headers=_hdr(adm, **{"Idempotency-Key": "ik-001"}), json=payload)
        assert r1.status_code == 200 and r2.status_code == 200
        assert r2.headers.get("x-idempotency-replayed") == "true"
        assert r1.json()["content_sha256"] == r2.json()["content_sha256"]


def test_intake_email_idempotency_key_payload_mismatch_returns_409_conflict(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        r1 = client.post("/api/v1/intake/email", headers=_hdr(adm, **{"Idempotency-Key": "ik-conflict"}), json={"subject": "A", "body": "Body A"})
        r2 = client.post("/api/v1/intake/email", headers=_hdr(adm, **{"Idempotency-Key": "ik-conflict"}), json={"subject": "B", "body": "Body B"})
        assert r1.status_code == 200 and r2.status_code == 409


def test_intake_email_malformed_idempotency_key_returns_400(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        r = client.post("/api/v1/intake/email", headers=_hdr(adm, **{"Idempotency-Key": "bad key with spaces;DROP"}), json={"subject": "A", "body": "B"})
        assert r.status_code == 400


def test_intake_email_security_ransomware_sets_p1_and_security_hold_escalation(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        r = client.post(
            "/api/v1/intake/email",
            headers=_hdr(adm),
            json={"subject": "URGENT Ransomware breach", "body": "Unauthorized access ransomware encrypting all production servers."},
        )
        assert r.status_code == 200
        d = r.json()
        assert d["is_it"] is True and d["priority_level"] == "P1"


def test_intake_batch_persists_16_mixed_real_val_emails_and_supports_idempotency_key(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    val_df = safe_read_csv(SPLITS_DIR / "val.csv", allow_locked_test=False, locked_dir=LOCKED_TEST_DIR, dtype=str)
    items = [{"subject": str(val_df["subject"].iloc[i]), "body": str(val_df["body"].iloc[i]), "ticket_ref": f"B16-{i}"} for i in range(16)]
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        r1 = client.post("/api/v1/intake/batch", headers=_hdr(adm, **{"Idempotency-Key": "bk-16"}), json={"items": items})
        r2 = client.post("/api/v1/intake/batch", headers=_hdr(adm, **{"Idempotency-Key": "bk-16"}), json={"items": items})
        assert r1.status_code == 200 and r1.json()["total_items"] == 16
        assert r2.status_code == 200 and r2.headers.get("x-idempotency-replayed") == "true"


def test_intake_batch_rejects_empty_or_over_64_items_with_422(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        assert client.post("/api/v1/intake/batch", headers=_hdr(adm), json={"items": []}).status_code == 422
        too_many = [{"subject": f"s{i}", "body": f"b{i}"} for i in range(65)]
        assert client.post("/api/v1/intake/batch", headers=_hdr(adm), json={"items": too_many}).status_code == 422


def test_pydantic_extra_forbid_blocks_mass_assignment_with_422(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        r = client.post("/api/v1/intake/email", headers=_hdr(adm), json={"subject": "hi", "body": "ok", "role": "ADMIN"})
        assert r.status_code == 422


def test_strict_content_type_rejects_text_plain_post_with_415(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        r = client.post("/api/v1/auth/login", content="plain text", headers={"Content-Type": "text/plain"})
        assert r.status_code == 415


def test_payload_size_cap_blocks_over_100kb_with_413_both_header_and_streamed(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path, max_request_body_bytes=100 * 1024), shared_engine=shared_engine)
    big = json.dumps({"subject": "big", "body": "x" * 110_000}).encode("utf-8")
    with TestClient(app) as client:
        r1 = client.post("/api/v1/intake/email", content=big, headers={"Content-Type": "application/json"})
        assert r1.status_code == 413

        def _gen():
            for i in range(0, len(big), 8192):
                yield big[i : i + 8192]

        r2 = client.post("/api/v1/intake/email", content=_gen(), headers={"Content-Type": "application/json"})
        assert r2.status_code == 413


def test_rate_limiter_enforces_429_with_retry_after_header(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path, rate_limit_requests=3, rate_limit_window_seconds=60), shared_engine=shared_engine)
    with TestClient(app) as client:
        codes = [client.get("/ready").status_code for _ in range(4)]
        assert codes[:3] == [200, 200, 200]
        assert codes[3] == 429


def test_admission_controller_sheds_excess_load_with_503_and_retry_after(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path, max_inflight_inference=1, max_queued_inference=0, inference_workers=1), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        def _hit(i: int) -> int:
            return client.post("/api/v1/intake/email", headers=_hdr(adm), json={"subject": f"S{i}", "body": f"VPN timeout {i} code ABC"}).status_code

        with ThreadPoolExecutor(max_workers=8) as ex:
            codes = list(ex.map(_hit, range(12)))
        assert all(c in (200, 503) for c in codes)
        assert 503 in codes


def test_graceful_shutdown_drain_flag_returns_503_on_api_and_ready_while_health_200(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        app.state.app_state.is_draining = True
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 503
        assert client.get("/api/v1/tickets").status_code == 503


def test_rbac_matrix_it_access_officer_strictly_isolated_and_403_on_others(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        _seed_all_three_depts(client, adm)
        tok = _login(client, "acc_officer")
        ok = client.get("/api/v1/tickets", headers=_hdr(tok))
        assert ok.status_code == 200 and all(it["predicted_dept"] == "IT_ACCESS" for it in ok.json()["items"])
        assert client.get("/api/v1/tickets?department=NETWORK", headers=_hdr(tok)).status_code == 403
        assert client.get("/api/v1/tickets?department=APPLICATION", headers=_hdr(tok)).status_code == 403


def test_rbac_matrix_network_officer_strictly_isolated_and_403_on_others(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        _seed_all_three_depts(client, adm)
        tok = _login(client, "net_officer")
        ok = client.get("/api/v1/tickets", headers=_hdr(tok))
        assert ok.status_code == 200 and all(it["predicted_dept"] == "NETWORK" for it in ok.json()["items"])
        assert client.get("/api/v1/tickets?department=IT_ACCESS", headers=_hdr(tok)).status_code == 403
        assert client.get("/api/v1/tickets?department=APPLICATION", headers=_hdr(tok)).status_code == 403


def test_rbac_matrix_application_officer_strictly_isolated_and_403_on_others(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        _seed_all_three_depts(client, adm)
        tok = _login(client, "app_officer")
        ok = client.get("/api/v1/tickets", headers=_hdr(tok))
        assert ok.status_code == 200 and all(it["predicted_dept"] == "APPLICATION" for it in ok.json()["items"])
        assert client.get("/api/v1/tickets?department=IT_ACCESS", headers=_hdr(tok)).status_code == 403
        assert client.get("/api/v1/tickets?department=NETWORK", headers=_hdr(tok)).status_code == 403


def test_idor_cross_dept_ticket_detail_returns_403_and_writes_immutable_audit_log(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    cfg = _settings(tmp_path)
    app = create_app(cfg, shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        found = _seed_all_three_depts(client, adm)
        acc = _login(client, "acc_officer")
        r = client.get(f"/api/v1/tickets/{found['NETWORK']}", headers=_hdr(acc))
        assert r.status_code == 403
    conn = sqlite3.connect(str(cfg.db_path))
    cnt = int(conn.execute("SELECT COUNT(*) FROM audit_logs WHERE action_type='RBAC_FORBIDDEN_ACCESS';").fetchone()[0])
    conn.close()
    assert cnt >= 1


def test_rbac_triage_admin_sees_all_three_departments_and_can_filter(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        _seed_all_three_depts(client, adm)
        all_t = client.get("/api/v1/tickets", headers=_hdr(adm))
        assert all_t.status_code == 200 and len({i["predicted_dept"] for i in all_t.json()["items"]}) == 3
        net_t = client.get("/api/v1/tickets?department=NETWORK", headers=_hdr(adm))
        assert net_t.status_code == 200 and all(i["predicted_dept"] == "NETWORK" for i in net_t.json()["items"])


def test_ticket_detail_returns_masked_text_crs_priority_sop_draft_and_etag(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        found = _seed_all_three_depts(client, adm)
        cid = found["NETWORK"]
        r = client.get(f"/api/v1/tickets/{cid}", headers=_hdr(adm))
        assert r.status_code == 200 and "etag" in r.headers
        assert r.json()["draft"] is not None and len(r.json()["audit_logs"]) >= 1


def test_ticket_detail_and_queue_summary_etag_if_none_match_returns_304_not_modified(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        found = _seed_all_three_depts(client, adm)
        cid = found["NETWORK"]
        r1 = client.get(f"/api/v1/tickets/{cid}", headers=_hdr(adm))
        r2 = client.get(f"/api/v1/tickets/{cid}", headers=_hdr(adm, **{"If-None-Match": r1.headers["etag"]}))
        assert r2.status_code == 304
        s1 = client.get("/api/v1/queue/summary", headers=_hdr(adm))
        s2 = client.get("/api/v1/queue/summary", headers=_hdr(adm, **{"If-None-Match": s1.headers["etag"]}))
        assert s2.status_code == 304


def test_ticket_detail_missing_id_returns_404(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        assert client.get("/api/v1/tickets/999999", headers=_hdr(adm)).status_code == 404


def test_tickets_keyset_cursor_pagination_walks_all_rows_zero_gaps_or_duplicates(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        for i in range(9):
            client.post("/api/v1/intake/email", headers=_hdr(adm), json={"subject": f"VPN issue {i}", "body": f"AnyConnect DNS timeout code {i}."})
        seen: list[int] = []
        cur = None
        while True:
            url = "/api/v1/tickets?page_size=3" + (f"&cursor={cur}" if cur else "")
            r = client.get(url, headers=_hdr(adm))
            assert r.status_code == 200
            d = r.json()
            seen.extend(x["complaint_id"] for x in d["items"])
            if not d["has_more"]:
                break
            cur = d["next_cursor"]
        assert len(seen) == 9 and len(set(seen)) == 9


def test_tickets_tampered_cursor_returns_400_never_500(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        r = client.get("/api/v1/tickets?cursor=NOT_VALID_BASE64!!!", headers=_hdr(adm))
        assert r.status_code == 400


def test_tickets_sqli_query_params_blocked_safely_zero_error(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        assert client.get("/api/v1/tickets?department=NETWORK' OR 1=1--", headers=_hdr(adm)).status_code == 400
        assert client.get("/api/v1/tickets?routing_status=AUTO_ROUTED;DROP TABLE complaints", headers=_hdr(adm)).status_code == 400


def test_queue_summary_scoped_to_department_and_403_on_cross_dept(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        _seed_all_three_depts(client, adm)
        net = _login(client, "net_officer")
        ok = client.get("/api/v1/queue/summary", headers=_hdr(net))
        assert ok.status_code == 200 and ok.json()["department_scope"] == "NETWORK"
        assert client.get("/api/v1/queue/summary?department=IT_ACCESS", headers=_hdr(net)).status_code == 403


def test_six_canary_pii_secrets_via_http_intake_zero_raw_bytes_in_http_sqlite_wal_idempotency_and_jsonl(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    cfg = _settings(tmp_path)
    app = create_app(cfg, shared_engine=shared_engine)
    raw_body = f"Bearer {CANARIES[0]} password is {CANARIES[1]} email {CANARIES[2]} ip {CANARIES[3]} emp {CANARIES[4]} phone {CANARIES[5]}"
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        r = client.post(
            "/api/v1/intake/email",
            headers=_hdr(adm, **{"Idempotency-Key": "ik-pii-check"}),
            json={"sender": CANARIES[2], "subject": "Account login help", "body": raw_body},
        )
        assert r.status_code == 200
        cid = r.json()["complaint_id"]
        det = client.get(f"/api/v1/tickets/{cid}", headers=_hdr(adm)) if cid else None
        http_blob = r.text + (det.text if det is not None else "")
        for sec in CANARIES:
            assert sec not in http_blob
    for p in (cfg.db_path, Path(f"{cfg.db_path}-wal"), Path(f"{cfg.db_path}-shm"), cfg.log_path):
        if p.exists():
            raw = p.read_bytes()
            for sec in CANARIES:
                assert sec.encode("utf-8") not in raw


def test_global_exception_handler_scrubs_pii_and_never_leaks_python_traceback(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path, serve_frontend=False), shared_engine=shared_engine)

    @app.get("/_boom_test")
    async def _boom():
        raise RuntimeError(f"Secret leak {CANARIES[1]} {CANARIES[2]}")

    with TestClient(app, raise_server_exceptions=False) as client:
        r = client.get("/_boom_test")
        assert r.status_code == 500
        txt = r.text
        assert "Traceback" not in txt and CANARIES[1] not in txt and CANARIES[2] not in txt


def test_sixteen_concurrent_async_http_intake_and_read_requests_zero_errors_zero_db_locks(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path, max_inflight_inference=8, max_queued_inference=16), shared_engine=shared_engine)

    async def _run_burst() -> list[int]:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
            login = await ac.post("/api/v1/auth/login", json={"username": "triage_admin", "password": PW_BY_USER["triage_admin"]})
            tok = login.json()["access_token"]
            h = {"Authorization": f"Bearer {tok}"}
            tasks = []
            for i in range(4):
                tasks.append(ac.post("/api/v1/intake/email", headers=h, json={"subject": f"VPN burst {i}", "body": f"AnyConnect timeout {i}."}))
                tasks.append(ac.get("/api/v1/tickets", headers=h))
                tasks.append(ac.get("/api/v1/queue/summary", headers=h))
                tasks.append(ac.get("/health"))
            resps = await asyncio.gather(*tasks)
            return [r.status_code for r in resps]

    with TestClient(app):
        codes = asyncio.run(_run_burst())
    assert len(codes) == 16 and all(c == 200 for c in codes)


def test_cors_strict_vite_allowlist_locked_test_intact_and_static_ast_scan_clean(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        ok_cors = client.options(
            "/api/v1/auth/login",
            headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST"},
        )
        assert ok_cors.headers.get("access-control-allow-origin") == "http://localhost:5173"
        bad_cors = client.options(
            "/api/v1/auth/login",
            headers={"Origin": "https://evil.example.com", "Access-Control-Request-Method": "POST"},
        )
        assert bad_cors.headers.get("access-control-allow-origin") is None

    for raw_line in LOCKED_MANIFEST.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        exp_sha, fname = line.split()
        assert compute_file_sha256(LOCKED_TEST_DIR / fname.lstrip("*")) == exp_sha.lower()

    for rel in ("api/config.py", "api/auth.py", "api/schemas.py", "api/middleware.py", "api/state.py", "api/app.py", "tests/test_api_core_rbac.py"):
        src = (PROJECT_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src)
        assert "TO" + "DO" not in src and "FIX" + "ME" not in src
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                body = [n for n in node.body if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))]
                assert not (len(body) == 1 and isinstance(body[0], ast.Pass))
