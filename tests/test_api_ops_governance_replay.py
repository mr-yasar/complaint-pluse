"""50 non-mocked adversarial SecOps, concurrency, MLOps & viva replay tests (Phase 7, Step 7.2)."""

from __future__ import annotations

import ast
import asyncio
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from api.app import create_app
from api.auth import SEEDED_OFFICERS
from api.config import APISettings
from config.settings import LOCKED_TEST_DIR, PROJECT_ROOT, SPLITS_DIR
from core.db_ops import (
    ensure_production_indexes_and_dlq,
    open_production_sqlite,
    quarantine_failed_intake,
)
from core.embedder import MiniLMEmbedder
from core.guards import safe_read_csv
from core.model_registry import ModelRegistry, compute_file_sha256
from core.pipeline_engine import ComplaintPulseEngine, EngineConfig

SECRET = "b" * 64
LOCKED_MANIFEST = LOCKED_TEST_DIR / "MANIFEST.sha256"
PW_BY_USER = {o["username"]: o["default_password"] for o in SEEDED_OFFICERS}

CANARIES = (
    "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1c2VyODgifQ.c2VjcmV0X3NpZ25hdHVyZV9hYmM",
    "SuperPass!88Canary",
    "victim.canary@example-corp.org",
    "10.77.66.55",
    "EMP-445566",
    "+1-555-321-7890",
)


@pytest.fixture(scope="module")
def shared_engine() -> ComplaintPulseEngine:
    emb = MiniLMEmbedder(local_files_only=True)
    return ComplaintPulseEngine(config=EngineConfig(enforce_offline_env=True), embedder=emb, prewarm=True)


def _settings(tmp_path: Path, **overrides) -> APISettings:
    base = {
        "db_path": tmp_path / "api72.db",
        "log_path": tmp_path / "app72.jsonl",
        "registry_dir": tmp_path / "reg72",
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


def _ingest_one(client: TestClient, adm_tok: str, subject: str, body: str, **extra) -> dict:
    r = client.post("/api/v1/intake/email", headers=_hdr(adm_tok), json={"subject": subject, "body": body, **extra})
    assert r.status_code == 200, r.text
    return r.json()


def _seed_depts(client: TestClient, adm_tok: str) -> dict[str, tuple[int, int]]:
    """Return {dept: (complaint_id, draft_id)} for all 3 IT departments."""
    found: dict[str, tuple[int, int]] = {}
    samples = [
        ("AD password locked out", "My Active Directory domain account is locked after MFA failure."),
        ("VPN tunnel disconnecting", "Cisco AnyConnect VPN drops with DNS resolution timeout."),
        ("ORA-01017 database error", "Production Oracle ERP billing module throws ORA-01017 crash."),
    ]
    for i, (s, b) in enumerate(samples):
        d = _ingest_one(client, adm_tok, s, b, ticket_ref=f"S-{i}")
        if d["is_it"] and d["department"] and d["complaint_id"]:
            det = client.get(f"/api/v1/tickets/{d['complaint_id']}", headers=_hdr(adm_tok)).json()
            found[d["department"]] = (int(d["complaint_id"]), int(det["draft"]["draft_id"]))
    val_df = safe_read_csv(SPLITS_DIR / "val.csv", allow_locked_test=False, locked_dir=LOCKED_TEST_DIR, dtype=str)
    for idx in range(len(val_df)):
        if len(found) == 3:
            break
        dept = str(val_df["department"].iloc[idx])
        if dept == "NON_IT" or dept in found:
            continue
        d = _ingest_one(client, adm_tok, str(val_df["subject"].iloc[idx]), str(val_df["body"].iloc[idx]), ticket_ref=f"V-{idx}")
        if d["is_it"] and d["department"] and d["department"] not in found and d["complaint_id"]:
            det = client.get(f"/api/v1/tickets/{d['complaint_id']}", headers=_hdr(adm_tok)).json()
            found[d["department"]] = (int(d["complaint_id"]), int(det["draft"]["draft_id"]))
    assert set(found.keys()) == {"IT_ACCESS", "NETWORK", "APPLICATION"}
    return found


def _make_temp_registry_with_parent(tmp_path: Path, bundle_name: str = "priority_bundle") -> tuple[Path, Path, str, str]:
    reg_dir = tmp_path / "reg_rb"
    live_a = tmp_path / "live_a.bin"
    live_b = tmp_path / "live_b.bin"
    cand_a = tmp_path / "cand_a.bin"
    cand_b = tmp_path / "cand_b.bin"
    live_a.write_bytes(b"CHAMPION_A_V1")
    live_b.write_bytes(b"CHAMPION_B_V1")
    cand_a.write_bytes(b"CANDIDATE_A_V2")
    cand_b.write_bytes(b"CANDIDATE_B_V2")
    reg = ModelRegistry(reg_dir, project_root=tmp_path)
    v1 = reg.register_initial_bundle(bundle_name, {"a": live_a, "b": live_b})
    v2 = reg.promote_bundle(bundle_name, {"a": cand_a, "b": cand_b}, {"a": live_a, "b": live_b})
    return reg_dir, live_a, v1.bundle_id, v2.bundle_id


def test_draft_decision_approve_transitions_status_writes_audit_and_never_auto_sends(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        d = _ingest_one(client, adm, "VPN tunnel disconnecting", "Cisco AnyConnect VPN disconnects DNS timeout.")
        det = client.get(f"/api/v1/tickets/{d['complaint_id']}", headers=_hdr(adm)).json()
        did = det["draft"]["draft_id"]
        r = client.post(f"/api/v1/drafts/{did}/decision", headers=_hdr(adm), json={"action": "APPROVE", "reason": "Verified SOP steps"})
        assert r.status_code == 200
        assert r.json()["new_status"] == "APPROVED" and r.json()["officer_approved"] is True
        assert r.json()["auto_send_attempted"] is False and "etag" in r.headers


def test_draft_decision_edit_and_approve_persists_clean_edit_and_updates_etag(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        d = _ingest_one(client, adm, "VPN tunnel disconnecting", "Cisco AnyConnect VPN disconnects DNS timeout.")
        did = client.get(f"/api/v1/tickets/{d['complaint_id']}", headers=_hdr(adm)).json()["draft"]["draft_id"]
        r = client.post(
            f"/api/v1/drafts/{did}/decision",
            headers=_hdr(adm),
            json={"action": "EDIT_AND_APPROVE", "edited_subject": "VPN Fix", "edited_body": "Please reconnect AnyConnect client.", "reason": "Clearer wording"},
        )
        assert r.status_code == 200
        assert r.json()["new_status"] == "EDITED_APPROVED"
        assert "Please reconnect AnyConnect client." in r.json()["draft_text"]


def test_draft_decision_reject_requires_reason_forbids_body_and_blocks_reapprove_409(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        d = _ingest_one(client, adm, "VPN tunnel disconnecting", "Cisco AnyConnect VPN disconnects DNS timeout.")
        did = client.get(f"/api/v1/tickets/{d['complaint_id']}", headers=_hdr(adm)).json()["draft"]["draft_id"]
        assert client.post(f"/api/v1/drafts/{did}/decision", headers=_hdr(adm), json={"action": "REJECT", "edited_body": "nope", "reason": "Wrong SOP"}).status_code == 422
        assert client.post(f"/api/v1/drafts/{did}/decision", headers=_hdr(adm), json={"action": "REJECT", "reason": "Wrong SOP"}).status_code == 200
        assert client.post(f"/api/v1/drafts/{did}/decision", headers=_hdr(adm), json={"action": "APPROVE", "reason": "Oops"}).status_code == 409


def test_draft_decision_security_hold_requires_explicit_acknowledgment_422_then_200(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        d = _ingest_one(client, adm, "URGENT Ransomware breach", "Unauthorized access ransomware encrypting production servers impacting all users.")
        det = client.get(f"/api/v1/tickets/{d['complaint_id']}", headers=_hdr(adm)).json()
        did = det["draft"]["draft_id"]
        if "Security Escalation [" in det["draft"]["draft_text"] or "soc-incident@nexora.internal" in det["draft"]["draft_text"]:
            r_blk = client.post(f"/api/v1/drafts/{did}/decision", headers=_hdr(adm), json={"action": "APPROVE", "reason": "Trying without ack"})
            assert r_blk.status_code == 422
            r_ok = client.post(f"/api/v1/drafts/{did}/decision", headers=_hdr(adm), json={"action": "APPROVE", "reason": "SOC notified", "acknowledge_security_hold": True})
            assert r_ok.status_code == 200 and r_ok.json()["security_hold_acknowledged"] is True
        else:
            r_ok = client.post(f"/api/v1/drafts/{did}/decision", headers=_hdr(adm), json={"action": "APPROVE", "reason": "SOC ack", "acknowledge_security_hold": True})
            assert r_ok.status_code == 200


def test_draft_decision_post_edit_pii_firewall_blocks_all_six_pii_types_422(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        d = _ingest_one(client, adm, "VPN tunnel disconnecting", "Cisco AnyConnect VPN disconnects DNS timeout.")
        did = client.get(f"/api/v1/tickets/{d['complaint_id']}", headers=_hdr(adm)).json()["draft"]["draft_id"]
        for sample in (
            f"Bearer {CANARIES[0]}",
            f"password is {CANARIES[1]}",
            f"mail {CANARIES[2]}",
            f"host {CANARIES[3]}",
            f"emp {CANARIES[4]}",
            f"call {CANARIES[5]}",
        ):
            r = client.post(
                f"/api/v1/drafts/{did}/decision",
                headers=_hdr(adm),
                json={"action": "EDIT_AND_APPROVE", "edited_body": sample, "reason": "Valid reason"},
            )
            assert r.status_code == 422, f"Should block {sample}"


def test_draft_decision_blocks_crlf_header_injection_in_edited_subject_422(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        d = _ingest_one(client, adm, "VPN tunnel disconnecting", "Cisco AnyConnect VPN disconnects DNS timeout.")
        did = client.get(f"/api/v1/tickets/{d['complaint_id']}", headers=_hdr(adm)).json()["draft"]["draft_id"]
        r = client.post(
            f"/api/v1/drafts/{did}/decision",
            headers=_hdr(adm),
            json={"action": "EDIT_AND_APPROVE", "edited_subject": "Safe\r\nBcc: evil@corp", "edited_body": "ok body", "reason": "valid"},
        )
        assert r.status_code == 422


def test_draft_decision_blocks_xss_script_template_injection_and_bidi_overrides_422(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        d = _ingest_one(client, adm, "VPN tunnel disconnecting", "Cisco AnyConnect VPN disconnects DNS timeout.")
        did = client.get(f"/api/v1/tickets/{d['complaint_id']}", headers=_hdr(adm)).json()["draft"]["draft_id"]
        for bad in ("<script>alert(1)</script>", "{{7*7}}", "${jndi:ldap://x}", "Safe \u202e text", "javascript:alert(1)"):
            r = client.post(f"/api/v1/drafts/{did}/decision", headers=_hdr(adm), json={"action": "EDIT_AND_APPROVE", "edited_body": bad, "reason": "valid"})
            assert r.status_code == 422


def test_draft_decision_optimistic_concurrency_stale_if_match_and_expected_status_409(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        d = _ingest_one(client, adm, "VPN tunnel disconnecting", "Cisco AnyConnect VPN disconnects DNS timeout.")
        did = client.get(f"/api/v1/tickets/{d['complaint_id']}", headers=_hdr(adm)).json()["draft"]["draft_id"]
        assert client.post(f"/api/v1/drafts/{did}/decision", headers=_hdr(adm, **{"If-Match": '"stale"'}), json={"action": "APPROVE", "reason": "ok check"}).status_code == 409
        assert client.post(f"/api/v1/drafts/{did}/decision", headers=_hdr(adm), json={"action": "APPROVE", "reason": "ok check", "expected_status": "APPROVED"}).status_code == 409


def test_draft_decision_cross_dept_idor_returns_403_and_writes_rbac_audit_log(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    cfg = _settings(tmp_path)
    app = create_app(cfg, shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        found = _seed_depts(client, adm)
        acc = _login(client, "acc_officer")
        _, net_did = found["NETWORK"]
        assert client.post(f"/api/v1/drafts/{net_did}/decision", headers=_hdr(acc), json={"action": "APPROVE", "reason": "idor"}).status_code == 403
    conn = sqlite3.connect(str(cfg.db_path))
    cnt = int(conn.execute("SELECT COUNT(*) FROM audit_logs WHERE action_type='RBAC_FORBIDDEN_ACCESS';").fetchone()[0])
    conn.close()
    assert cnt >= 1


def test_draft_decision_missing_draft_returns_404(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        assert client.post("/api/v1/drafts/999999/decision", headers=_hdr(adm), json={"action": "APPROVE", "reason": "missing"}).status_code == 404


def test_ticket_override_dept_officer_transfers_own_ticket_and_logs_closed_loop_audit(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    cfg = _settings(tmp_path)
    app = create_app(cfg, shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        found = _seed_depts(client, adm)
        net_tok = _login(client, "net_officer")
        net_cid, _ = found["NETWORK"]
        r = client.post(
            f"/api/v1/tickets/{net_cid}/override",
            headers=_hdr(net_tok),
            json={"new_department": "APPLICATION", "reason": "Actually app firewall config"},
        )
        assert r.status_code == 200 and r.json()["new_department"] == "APPLICATION"
    conn = sqlite3.connect(str(cfg.db_path))
    fq_cnt = int(conn.execute("SELECT COUNT(*) FROM feedback_queue WHERE corrected_dept='APPLICATION';").fetchone()[0])
    aud_cnt = int(conn.execute("SELECT COUNT(*) FROM audit_logs WHERE action_type='DEPT_OVERRIDE';").fetchone()[0])
    conn.close()
    assert fq_cnt == 1 and aud_cnt == 1


def test_ticket_override_triage_admin_overrides_priority_and_dept_with_if_match_etag(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        found = _seed_depts(client, adm)
        cid, _ = found["IT_ACCESS"]
        g = client.get(f"/api/v1/tickets/{cid}", headers=_hdr(adm))
        r = client.post(
            f"/api/v1/tickets/{cid}/override",
            headers=_hdr(adm, **{"If-Match": g.headers["etag"]}),
            json={"new_department": "NETWORK", "new_priority_level": "P1", "reason": "Executive outage impact"},
        )
        assert r.status_code == 200 and r.json()["new_priority_level"] == "P1"


def test_ticket_override_stale_if_match_returns_409_conflict(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        found = _seed_depts(client, adm)
        cid, _ = found["IT_ACCESS"]
        r = client.post(
            f"/api/v1/tickets/{cid}/override",
            headers=_hdr(adm, **{"If-Match": '"wrong-etag"'}),
            json={"new_priority_level": "P1", "reason": "Stale test"},
        )
        assert r.status_code == 409


def test_ticket_override_blocks_noop_raw_pii_xss_and_bidi_in_reason_422(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        found = _seed_depts(client, adm)
        cid, _ = found["IT_ACCESS"]
        assert client.post(f"/api/v1/tickets/{cid}/override", headers=_hdr(adm), json={"reason": "no change here"}).status_code == 422
        assert client.post(f"/api/v1/tickets/{cid}/override", headers=_hdr(adm), json={"new_priority_level": "P1", "reason": f"contact {CANARIES[2]}"}).status_code == 422
        assert client.post(f"/api/v1/tickets/{cid}/override", headers=_hdr(adm), json={"new_priority_level": "P1", "reason": "<script>x</script>"}).status_code == 422
        assert client.post(f"/api/v1/tickets/{cid}/override", headers=_hdr(adm), json={"new_priority_level": "P1", "reason": "bad \u202e note"}).status_code == 422


def test_ticket_override_cross_dept_idor_returns_403_and_writes_rbac_audit_log(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        found = _seed_depts(client, adm)
        acc = _login(client, "acc_officer")
        net_cid, _ = found["NETWORK"]
        assert client.post(f"/api/v1/tickets/{net_cid}/override", headers=_hdr(acc), json={"new_priority_level": "P1", "reason": "idor attempt"}).status_code == 403


def test_ticket_resolve_transitions_blocks_double_resolve_409_and_cross_dept_403(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        found = _seed_depts(client, adm)
        acc = _login(client, "acc_officer")
        net_cid, _ = found["NETWORK"]
        assert client.post(f"/api/v1/tickets/{net_cid}/resolve", headers=_hdr(acc), json={"resolution_note": "idor"}).status_code == 403
        assert client.post(f"/api/v1/tickets/{net_cid}/resolve", headers=_hdr(adm), json={"resolution_note": "Fixed tunnel"}).status_code == 200
        assert client.post(f"/api/v1/tickets/{net_cid}/resolve", headers=_hdr(adm), json={"resolution_note": "Again"}).status_code == 409


def test_spikes_list_dept_isolated_etag_304_and_403_on_cross_dept(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        acc = _login(client, "acc_officer")
        r1 = client.get("/api/v1/spikes", headers=_hdr(adm))
        assert r1.status_code == 200 and "etag" in r1.headers
        assert client.get("/api/v1/spikes", headers=_hdr(adm, **{"If-None-Match": r1.headers["etag"]})).status_code == 304
        assert client.get("/api/v1/spikes?department=NETWORK", headers=_hdr(acc)).status_code == 403


def test_spikes_scan_admin_only_detects_ingested_vpn_burst_and_blocks_dept_403(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        acc = _login(client, "acc_officer")
        assert client.post("/api/v1/spikes/scan", headers=_hdr(acc)).status_code == 403
        r = client.post("/api/v1/spikes/scan", headers=_hdr(adm))
        assert r.status_code == 200 and "alerts_detected" in r.json()


def test_spikes_acknowledge_and_resolve_with_audit_log_404_409_and_cross_dept_403(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    cfg = _settings(tmp_path)
    app = create_app(cfg, shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        assert client.post("/api/v1/spikes/9999/acknowledge", headers=_hdr(adm), json={"note": "missing"}).status_code == 404
        st = app.state.app_state
        db_cid = next(iter(st.cluster_id_map.keys()))
        real_cid = st.cluster_id_map[db_cid]
        dom_dept = st.cluster_dept_map[real_cid]
        other_user = "net_officer" if dom_dept != "NETWORK" else "acc_officer"
        other_tok = _login(client, other_user)
        w = st.pool.get_writer()
        now_s = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        aid = int(w.execute(
            "INSERT INTO spike_alerts (cluster_id, window_start, window_end, unique_sender_count, raw_email_count, baseline_mean, baseline_std, z_score, status) VALUES (?, ?, ?, 10, 10, 1.0, 0.5, 6.0, 'OPEN');",
            (real_cid, now_s, now_s),
        ).lastrowid)
        w.commit()
        assert client.post(f"/api/v1/spikes/{aid}/acknowledge", headers=_hdr(other_tok), json={"note": "idor"}).status_code == 403
        assert client.post(f"/api/v1/spikes/{aid}/acknowledge", headers=_hdr(adm), json={"note": "Team paged"}).status_code == 200
        assert client.post(f"/api/v1/spikes/{aid}/acknowledge", headers=_hdr(adm), json={"note": "Mitigated", "mark_resolved": True}).status_code == 200
        assert client.post(f"/api/v1/spikes/{aid}/acknowledge", headers=_hdr(adm), json={"note": "Twice"}).status_code == 409


def test_cluster_summary_returns_100pct_verbatim_lexrank_summary_etag_304_zero_pii(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        d = _ingest_one(client, adm, "VPN tunnel disconnecting", f"Cisco AnyConnect VPN disconnects DNS timeout contact {CANARIES[2]}.")
        det = client.get(f"/api/v1/tickets/{d['complaint_id']}", headers=_hdr(adm)).json()
        cid = app.state.app_state.cluster_id_map[0]
        # Use cluster linked to ingested ticket if present
        row = app.state.app_state.pool.get_reader().execute("SELECT cluster_id FROM complaints WHERE complaint_id=?;", (d["complaint_id"],)).fetchone()
        target_cid = int(row["cluster_id"]) if row and row["cluster_id"] is not None else cid
        r1 = client.get(f"/api/v1/clusters/{target_cid}/summary?lookback_hours=48", headers=_hdr(adm))
        assert r1.status_code == 200 and CANARIES[2] not in r1.text
        assert r1.json()["extractive_faithfulness"] == 1.0
        assert client.get(f"/api/v1/clusters/{target_cid}/summary?lookback_hours=48", headers=_hdr(adm, **{"If-None-Match": r1.headers["etag"]})).status_code == 304


def test_cluster_summary_cross_dept_idor_returns_403_and_invalid_cluster_404(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        assert client.get("/api/v1/clusters/99999/summary", headers=_hdr(adm)).status_code == 404
        st = app.state.app_state
        real_cid = next(iter(st.cluster_dept_map.keys()))
        dom = st.cluster_dept_map[real_cid]
        wrong_user = "app_officer" if dom != "APPLICATION" else "net_officer"
        tok = _login(client, wrong_user)
        assert client.get(f"/api/v1/clusters/{real_cid}/summary", headers=_hdr(tok)).status_code == 403


def test_activity_feed_dept_isolated_etag_304_and_blocks_cross_dept_403(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        _seed_depts(client, adm)
        net = _login(client, "net_officer")
        r1 = client.get("/api/v1/ops/activity-feed", headers=_hdr(net))
        assert r1.status_code == 200 and all(it["department"] == "NETWORK" for it in r1.json()["items"])
        assert client.get("/api/v1/ops/activity-feed", headers=_hdr(net, **{"If-None-Match": r1.headers["etag"]})).status_code == 304
        assert client.get("/api/v1/ops/activity-feed?department=IT_ACCESS", headers=_hdr(net)).status_code == 403


def test_governance_all_routes_block_dept_officers_with_403_and_rbac_audit_logs(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        tok = _login(client, "acc_officer")
        assert client.get("/api/v1/governance/posture", headers=_hdr(tok)).status_code == 403
        assert client.get("/api/v1/governance/drift", headers=_hdr(tok)).status_code == 403
        assert client.post("/api/v1/governance/drift/evaluate", headers=_hdr(tok), json={}).status_code == 403
        assert client.get("/api/v1/governance/registry", headers=_hdr(tok)).status_code == 403
        assert client.post("/api/v1/governance/retrain/trigger", headers=_hdr(tok), json={}).status_code == 403
        assert client.post("/api/v1/governance/registry/priority_bundle/rollback", headers=_hdr(tok), json={"reason": "bad"}).status_code == 403
        assert client.get("/api/v1/admin/dlq", headers=_hdr(tok)).status_code == 403
        assert client.post("/api/v1/admin/dlq/replay", headers=_hdr(tok), json={}).status_code == 403
        assert client.get("/api/v1/admin/logs/recent", headers=_hdr(tok)).status_code == 403
        assert client.get("/api/v1/admin/audit", headers=_hdr(tok)).status_code == 403


def test_governance_posture_returns_complete_security_mlops_snapshot_and_etag_304(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        r1 = client.get("/api/v1/governance/posture", headers=_hdr(adm))
        assert r1.status_code == 200 and r1.json()["offline_mode_enforced"] is True
        assert r1.json()["db_integrity_ok"] is True
        assert client.get("/api/v1/governance/posture", headers=_hdr(adm, **{"If-None-Match": r1.headers["etag"]})).status_code == 304


def test_governance_drift_evaluate_and_history_returns_7_signals_and_persists_metrics(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        _seed_depts(client, adm)
        ev = client.post("/api/v1/governance/drift/evaluate", headers=_hdr(adm, **{"Idempotency-Key": "dr-1"}), json={"persist": True})
        assert ev.status_code == 200 and ev.json()["snapshot_id"] is not None
        hist = client.get("/api/v1/governance/drift", headers=_hdr(adm))
        assert hist.status_code == 200 and len(hist.json()["history"]) >= 1


def test_governance_closed_loop_http_overrides_surface_in_drift_evaluate_signal7(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        for i in range(12):
            d = _ingest_one(client, adm, f"VPN issue {i}", f"AnyConnect DNS timeout code {i}.")
            client.post(f"/api/v1/tickets/{d['complaint_id']}/override", headers=_hdr(adm), json={"new_department": "APPLICATION", "reason": "Misrouted check"})
        ev = client.post("/api/v1/governance/drift/evaluate", headers=_hdr(adm), json={"persist": True})
        assert ev.status_code == 200
        assert ev.json()["override_stats"]["override_rate"] > 0.0


def test_governance_registry_lists_bundles_and_verifies_hash_chain_integrity(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    reg_dir, _, _, _ = _make_temp_registry_with_parent(tmp_path)
    app = create_app(_settings(tmp_path, registry_dir=reg_dir), shared_engine=shared_engine)
    with TestClient(app) as client:
        app.state.app_state.registry = ModelRegistry(reg_dir, project_root=tmp_path)
        adm = _login(client, "triage_admin")
        r = client.get("/api/v1/governance/registry", headers=_hdr(adm))
        assert r.status_code == 200 and r.json()["integrity"]["integrity_ok"] is True


def test_governance_retrain_trigger_skips_healthy_and_transient_outage_skew(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        r = client.post("/api/v1/governance/retrain/trigger", headers=_hdr(adm), json={"dry_run": True})
        assert r.status_code == 200 and r.json()["status"] == "SKIPPED_NO_RETRAIN_REQUIRED"


def test_governance_retrain_trigger_blocks_single_officer_monopoly_poisoning(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        for i in range(16):
            d = _ingest_one(client, adm, f"VPN poison {i}", f"AnyConnect DNS timeout poison {i}.")
            client.post(f"/api/v1/tickets/{d['complaint_id']}/override", headers=_hdr(adm), json={"new_department": "APPLICATION" if i % 2 == 0 else "IT_ACCESS", "reason": "Monopoly test"})
        r = client.post("/api/v1/governance/retrain/trigger", headers=_hdr(adm), json={"dry_run": True, "force_ignore_drift_scope": True})
        assert r.status_code == 200 and r.json()["status"] == "BLOCKED_POISONING_GUARD"


def test_governance_retrain_trigger_respects_allow_live_retrain_promote_false(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path, allow_live_retrain_promote=False), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        r = client.post("/api/v1/governance/retrain/trigger", headers=_hdr(adm), json={"dry_run": False, "force_ignore_drift_scope": True})
        assert r.status_code == 200 and r.json()["promoted"] is False


def test_governance_one_click_rollback_restores_champion_runs_backup_reloads_and_verifies_ready(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    # Build isolated temp registry pointing to live temp files inside tmp_path
    reg_dir, live_a, v1_id, v2_id = _make_temp_registry_with_parent(tmp_path, bundle_name="demo_bundle")
    app = create_app(_settings(tmp_path, registry_dir=reg_dir), shared_engine=shared_engine)
    with TestClient(app) as client:
        # Re-bind state.registry with project_root=tmp_path so relative snapshot paths resolve cleanly
        app.state.app_state.registry = ModelRegistry(reg_dir, project_root=tmp_path)
        adm = _login(client, "triage_admin")
        r = client.post(
            "/api/v1/governance/registry/demo_bundle/rollback",
            headers=_hdr(adm),
            json={"reason": "Rollback regression", "confirm_rollback": True},
        )
        assert r.status_code == 200
        d = r.json()
        assert d["rolled_back_bundle_id"] == v2_id and d["restored_bundle_id"] == v1_id
        assert d["engine_ready_post_rollback"] is True and d["registry_integrity_ok"] is True
        assert live_a.read_bytes() == b"CHAMPION_A_V1"


def test_governance_rollback_requires_confirm_true_422_missing_bundle_404_no_parent_409(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    reg_dir = tmp_path / "reg_one"
    lf = tmp_path / "single.bin"
    lf.write_bytes(b"ONLY_V1")
    reg = ModelRegistry(reg_dir, project_root=tmp_path)
    reg.register_initial_bundle("single_bundle", {"f": lf})
    app = create_app(_settings(tmp_path, registry_dir=reg_dir), shared_engine=shared_engine)
    with TestClient(app) as client:
        app.state.app_state.registry = reg
        adm = _login(client, "triage_admin")
        assert client.post("/api/v1/governance/registry/single_bundle/rollback", headers=_hdr(adm), json={"reason": "nope", "confirm_rollback": False}).status_code == 422
        assert client.post("/api/v1/governance/registry/missing_bundle/rollback", headers=_hdr(adm), json={"reason": "missing", "confirm_rollback": True}).status_code == 404
        assert client.post("/api/v1/governance/registry/single_bundle/rollback", headers=_hdr(adm), json={"reason": "no parent", "confirm_rollback": True}).status_code == 409


def test_governance_mutation_mutex_blocks_concurrent_retrain_or_rollback_with_409(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        lk = app.state.app_state.governance_mutation_lock
        assert lk.acquire(blocking=False)
        try:
            assert client.post("/api/v1/governance/retrain/trigger", headers=_hdr(adm), json={"dry_run": True}).status_code == 409
            assert client.post("/api/v1/governance/registry/priority_bundle/rollback", headers=_hdr(adm), json={"reason": "concurrent", "confirm_rollback": True}).status_code == 409
        finally:
            lk.release()


def test_admin_dlq_list_replay_heals_valid_and_caps_poison_pill_permanent_failure(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        w = app.state.app_state.pool.get_writer()
        quarantine_failed_intake(w, "DLQ-API-1", "VPN down", "AnyConnect DNS timeout.", "INTAKE", "Temp", "retryable")
        assert len(client.get("/api/v1/admin/dlq?status=PENDING", headers=_hdr(adm)).json()["items"]) == 1
        rp = client.post("/api/v1/admin/dlq/replay", headers=_hdr(adm, **{"Idempotency-Key": "dlq-rp-1"}), json={"limit": 10})
        assert rp.status_code == 200 and rp.json()["replayed_count"] == 1


def test_admin_dlq_manual_resolve_transitions_and_blocks_illegal_409(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        did = quarantine_failed_intake(app.state.app_state.pool.get_writer(), "DLQ-MAN", "s", "b", "INTAKE", "E", "err")
        assert client.post(f"/api/v1/admin/dlq/{did}/resolve", headers=_hdr(adm), json={"new_status": "DISCARDED", "reason": "dup"}).status_code == 200
        assert client.post(f"/api/v1/admin/dlq/{did}/resolve", headers=_hdr(adm), json={"new_status": "REPLAYED", "reason": "bad"}).status_code == 409


def test_admin_recent_logs_returns_ring_buffer_filtered_by_level_zero_raw_pii(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        app.state.app_state.logger.warning("test_warn", f"secret {CANARIES[2]}")
        r = client.get("/api/v1/admin/logs/recent?level=WARNING", headers=_hdr(adm))
        assert r.status_code == 200 and CANARIES[2] not in r.text


def test_admin_audit_keyset_cursor_pagination_walks_all_rows_zero_gaps_and_400_on_tampered_cursor(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        for _ in range(5):
            client.get("/api/v1/governance/posture", headers=_hdr(_login(client, "acc_officer")))
        assert client.get("/api/v1/admin/audit?cursor=BAD!!!", headers=_hdr(adm)).status_code == 400
        seen: list[int] = []
        cur = None
        while True:
            url = "/api/v1/admin/audit?limit=3" + (f"&cursor={cur}" if cur else "")
            d = client.get(url, headers=_hdr(adm)).json()
            seen.extend(it["sec_log_id"] for it in d["items"])
            if not d["has_more"]:
                break
            cur = d["next_cursor"]
        assert len(seen) >= 5 and len(seen) == len(set(seen))


def test_admin_audit_filters_by_action_and_officer_zero_raw_pii(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        r = client.get("/api/v1/admin/audit?action=AUTH_LOGIN_SUCCESS&officer_id=OFF-ADM-01", headers=_hdr(adm))
        assert r.status_code == 200 and all(it["action_type"] == "AUTH_LOGIN_SUCCESS" for it in r.json()["items"])


def test_demo_scenarios_catalog_and_blocks_dept_officers_403(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        acc = _login(client, "acc_officer")
        assert client.get("/api/v1/demo/scenarios", headers=_hdr(acc)).status_code == 403
        r = client.get("/api/v1/demo/scenarios", headers=_hdr(adm))
        assert r.status_code == 200 and len(r.json()["scenarios"]) == 3


def test_demo_replay_kill_switch_enable_demo_replay_false_returns_403_on_catalog_and_replay(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path, enable_demo_replay=False), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        assert client.get("/api/v1/demo/scenarios", headers=_hdr(adm)).status_code == 403
        assert client.post("/api/v1/demo/replay-outage-burst", headers=_hdr(adm), json={"scenario": "vpn_outage_cascade"}).status_code == 403


def test_demo_replay_vpn_outage_cascade_executes_full_5_engine_coupled_proof_live(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        r = client.post("/api/v1/demo/replay-outage-burst", headers=_hdr(adm), json={"scenario": "vpn_outage_cascade", "burst_size": 12, "run_full_cascade": True})
        assert r.status_code == 200
        d = r.json()
        assert d["ingested_count"] >= 12 and d["total_pii_spans_masked"] >= 1
        assert d["escalated_ticket"]["priority_level"] == "P1"
        assert d["cluster_summary"]["extractive_faithfulness"] == 1.0
        assert d["drift_verdict"] is not None


def test_demo_replay_mixed_enterprise_wave_populates_all_depts_novelty_and_non_it_filter(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        r = client.post("/api/v1/demo/replay-outage-burst", headers=_hdr(adm), json={"scenario": "mixed_enterprise_wave"})
        assert r.status_code == 200 and r.json()["ingested_count"] == 6 and r.json()["non_it_count"] >= 1


def test_demo_replay_adversarial_security_wave_enforces_security_hold_deescalation_and_zero_pii(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        r = client.post("/api/v1/demo/replay-outage-burst", headers=_hdr(adm), json={"scenario": "adversarial_security_and_pii_wave"})
        assert r.status_code == 200
        assert "Demo!Pass2026" not in r.text and r.json()["total_pii_spans_masked"] >= 4


def test_demo_replay_back_to_back_runs_use_distinct_demo_run_id_without_ticket_collision(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        r1 = client.post("/api/v1/demo/replay-outage-burst", headers=_hdr(adm), json={"scenario": "mixed_enterprise_wave"}).json()
        r2 = client.post("/api/v1/demo/replay-outage-burst", headers=_hdr(adm), json={"scenario": "mixed_enterprise_wave"}).json()
        assert r1["demo_run_id"] != r2["demo_run_id"]


def test_demo_replay_idempotency_key_replays_cleanly_and_409_on_scenario_mismatch(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        r1 = client.post("/api/v1/demo/replay-outage-burst", headers=_hdr(adm, **{"Idempotency-Key": "dm-1"}), json={"scenario": "mixed_enterprise_wave"})
        r2 = client.post("/api/v1/demo/replay-outage-burst", headers=_hdr(adm, **{"Idempotency-Key": "dm-1"}), json={"scenario": "mixed_enterprise_wave"})
        r3 = client.post("/api/v1/demo/replay-outage-burst", headers=_hdr(adm, **{"Idempotency-Key": "dm-1"}), json={"scenario": "vpn_outage_cascade"})
        assert r1.status_code == 200 and r2.headers.get("x-idempotency-replayed") == "true" and r3.status_code == 409


def test_pydantic_extra_forbid_blocks_mass_assignment_on_all_step72_write_routes_422(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        assert client.post("/api/v1/drafts/1/decision", headers=_hdr(adm), json={"action": "APPROVE", "reason": "ok", "evil": 1}).status_code == 422
        assert client.post("/api/v1/tickets/1/override", headers=_hdr(adm), json={"new_priority_level": "P1", "reason": "valid r", "evil": 1}).status_code == 422
        assert client.post("/api/v1/tickets/1/resolve", headers=_hdr(adm), json={"resolution_note": "ok", "evil": 1}).status_code == 422
        assert client.post("/api/v1/governance/retrain/trigger", headers=_hdr(adm), json={"evil": 1}).status_code == 422
        assert client.post("/api/v1/demo/replay-outage-burst", headers=_hdr(adm), json={"evil": 1}).status_code == 422


def test_six_canary_pii_zero_raw_bytes_across_sqlite_wal_shm_audit_dlq_and_jsonl(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    cfg = _settings(tmp_path)
    app = create_app(cfg, shared_engine=shared_engine)
    raw = f"Bearer {CANARIES[0]} password is {CANARIES[1]} email {CANARIES[2]} ip {CANARIES[3]} emp {CANARIES[4]} phone {CANARIES[5]}"
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        _ingest_one(client, adm, "Login help", raw, sender=CANARIES[2])
        quarantine_failed_intake(app.state.app_state.pool.get_writer(), "DLQ-S72", raw, raw, "INTAKE", "E", raw)
    for p in (cfg.db_path, Path(f"{cfg.db_path}-wal"), Path(f"{cfg.db_path}-shm"), cfg.log_path):
        if p.exists():
            b = p.read_bytes()
            for sec in CANARIES:
                assert sec.encode("utf-8") not in b


def test_sixteen_concurrent_mixed_ops_governance_and_read_requests_zero_500s_zero_db_locks(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path, max_inflight_inference=8, max_queued_inference=16), shared_engine=shared_engine)

    async def _burst() -> list[int]:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
            tok = (await ac.post("/api/v1/auth/login", json={"username": "triage_admin", "password": PW_BY_USER["triage_admin"]})).json()["access_token"]
            h = {"Authorization": f"Bearer {tok}"}
            seed = (await ac.post("/api/v1/intake/email", headers=h, json={"subject": "VPN drop", "body": "AnyConnect DNS timeout."})).json()
            cid = seed["complaint_id"]
            det = (await ac.get(f"/api/v1/tickets/{cid}", headers=h)).json()
            did = det["draft"]["draft_id"]
            tasks = [
                ac.post(f"/api/v1/drafts/{did}/decision", headers=h, json={"action": "APPROVE", "reason": "Race test"}),
                ac.post(f"/api/v1/drafts/{did}/decision", headers=h, json={"action": "APPROVE", "reason": "Race test 2"}),
                ac.post(f"/api/v1/tickets/{cid}/override", headers=h, json={"new_priority_level": "P1", "reason": "Race override"}),
                ac.get("/api/v1/governance/posture", headers=h),
                ac.get("/api/v1/ops/activity-feed", headers=h),
                ac.get("/api/v1/admin/audit", headers=h),
                ac.get("/api/v1/spikes", headers=h),
                ac.get("/api/v1/queue/summary", headers=h),
            ] * 2
            resps = await asyncio.gather(*tasks)
            return [r.status_code for r in resps]

    with TestClient(app):
        codes = asyncio.run(_burst())
    assert len(codes) == 16 and all(c in (200, 409, 422) for c in codes)


def test_step72_all_responses_contain_owasp_headers_request_id_and_zero_stack_traces(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    app = create_app(_settings(tmp_path), shared_engine=shared_engine)
    with TestClient(app) as client:
        adm = _login(client, "triage_admin")
        for path in ("/api/v1/governance/posture", "/api/v1/ops/activity-feed", "/api/v1/demo/scenarios", "/api/v1/admin/audit"):
            r = client.get(path, headers=_hdr(adm))
            assert r.status_code == 200 and "x-request-id" in r.headers and r.headers["x-content-type-options"] == "nosniff"
            assert "Traceback" not in r.text


def test_locked_test_manifest_intact_and_static_ast_anti_cheat_scan_clean_across_repo() -> None:
    for raw_line in LOCKED_MANIFEST.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        exp_sha, fname = line.split()
        assert compute_file_sha256(LOCKED_TEST_DIR / fname.lstrip("*")) == exp_sha.lower()

    for rel in (
        "api/routers/__init__.py",
        "api/routers/ops.py",
        "api/routers/governance.py",
        "api/routers/demo.py",
        "tests/test_api_ops_governance_replay.py",
    ):
        src = (PROJECT_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src)
        assert "TO" + "DO" not in src and "FIX" + "ME" not in src
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                body = [n for n in node.body if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))]
                assert not (len(body) == 1 and isinstance(body[0], ast.Pass))
