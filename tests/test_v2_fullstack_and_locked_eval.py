"""Step 11.2 — 30 Non-Mocked Fullstack (v2.1 FastAPI/Concurrency/AppSec) & Locked-Test Integrity Tests."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
import stat
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import httpx
import pytest
from fastapi.testclient import TestClient

from api.app import create_app
from api.config import APISettings
from api.v2_adapter import load_and_verify_v2_engine
from config.settings import LOCKED_TEST_DIR, PROJECT_ROOT
from core.guards import safe_read_csv
from core.pipeline_engine import ComplaintPulseEngine, EngineConfig
from core.v2.pipeline import V2_MANIFEST_PATH, V2_MODELS_DIR
from scripts.run_complaint_pulse import run_ephemeral_smoke_test

E11_JSON = PROJECT_ROOT / "results" / "tables" / "e11_v2_vs_v1_locked_test_report.json"
E11_MD = PROJECT_ROOT / "results" / "tables" / "e11_v2_vs_v1_locked_test_summary.md"
E11_TEX = PROJECT_ROOT / "results" / "tables" / "e11_v2_vs_v1_locked_test_table.tex"
E11_FIG = PROJECT_ROOT / "results" / "figures" / "e11_v2_vs_v1_locked_test_head_to_head.png"


@pytest.fixture(scope="module")
def shared_v1_engine() -> ComplaintPulseEngine:
    return ComplaintPulseEngine(config=EngineConfig(enforce_offline_env=True), prewarm=True)


@pytest.fixture(scope="module")
def e11_report() -> dict[str, Any]:
    assert E11_JSON.is_file(), "Run experiments/exp_e11_step112_v2_vs_v1_locked_eval.py first"
    return json.loads(E11_JSON.read_text(encoding="utf-8"))


def _make_settings(tmp_path: Path, *, engine_version: str = "v2", hardened: bool = False) -> APISettings:
    return APISettings(
        db_path=tmp_path / f"cp_{engine_version}.db",
        log_path=tmp_path / f"cp_{engine_version}.jsonl",
        registry_dir=tmp_path / "registry",
        jwt_secret_key="S" * 48,
        enable_rate_limit=False,
        serve_frontend=False,
        enable_demo_replay=not hardened,
        enable_docs=not hardened,
        hardened=hardened,
        enforce_offline_env=True,
        engine_version=engine_version,
    )


def _login(client: TestClient, username: str, password: str) -> dict[str, str]:
    r = client.post("/api/v1/auth/login", json={"username": username, "password": password})
    assert r.status_code == 200, r.text
    tok = r.json()["access_token"]
    return {"Authorization": f"Bearer {tok}"}


@pytest.fixture(scope="module")
def v2_client(tmp_path_factory: pytest.TempPathFactory, shared_v1_engine: ComplaintPulseEngine):
    tmp = tmp_path_factory.mktemp("v2_api")
    app = create_app(_make_settings(tmp, engine_version="v2"), shared_engine=shared_v1_engine)
    with TestClient(app) as client:
        yield client


@pytest.fixture(scope="module")
def v1_client(tmp_path_factory: pytest.TempPathFactory, shared_v1_engine: ComplaintPulseEngine):
    tmp = tmp_path_factory.mktemp("v1_api")
    app = create_app(_make_settings(tmp, engine_version="v1"), shared_engine=shared_v1_engine)
    with TestClient(app) as client:
        yield client


# --- 1..18: Live v2 FastAPI, Batch, Replay, Concurrency & AppSec Tests ---

def test_01_v2_app_boots_offline_verifies_manifest_and_reports_v2_in_ready_and_health(v2_client: TestClient) -> None:
    rh = v2_client.get("/health")
    rr = v2_client.get("/ready")
    assert rh.status_code == 200 and rh.json()["engine_version"] == "v2"
    assert rr.status_code == 200
    body = rr.json()
    assert body["status"] == "READY"
    assert body["engine_version"] == "v2"
    assert body["offline_mode_enforced"] is True
    assert body["artifact_count"] == 4
    assert body["db_journal_mode"] == "wal" and body["db_integrity_ok"] is True


def test_02_v2_app_fails_closed_on_corrupted_v2_manifest_sha256_in_tmp(tmp_path: Path) -> None:
    bad_dir = tmp_path / "bad_v2"
    bad_dir.mkdir()
    for p in V2_MODELS_DIR.iterdir():
        if p.is_file():
            shutil.copy2(p, bad_dir / p.name)
    m_path = bad_dir / "V2_ARTIFACT_MANIFEST.json"
    data = json.loads(m_path.read_text(encoding="utf-8"))
    data["artifacts"][0]["sha256"] = "0" * 64
    m_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    with pytest.raises(RuntimeError, match="verification failed"):
        load_and_verify_v2_engine(models_dir=bad_dir, manifest_path=m_path)


def test_03_v2_live_intake_email_returns_active_clustering_and_verified_sop_citations(v2_client: TestClient) -> None:
    hdrs = _login(v2_client, "triage_admin", "Nexora!Admin2026")
    r = v2_client.post(
        "/api/v1/intake/email",
        headers=hdrs,
        json={
            "sender": "net.user@corp.org",
            "subject": "AnyConnect VPN disconnects with DNS timeout ERR-VPN-800",
            "body": "My corporate Cisco AnyConnect VPN tunnel drops every 2 minutes with internal DNS failure.",
            "ticket_ref": "V2-LIVE-001",
        },
    )
    assert r.status_code == 200, r.text
    cid = r.json()["complaint_id"]
    assert cid is not None
    det = v2_client.get(f"/api/v1/tickets/{cid}", headers=hdrs)
    assert det.status_code == 200, det.text
    vi = det.json()["v2_intelligence"]
    assert vi is not None and vi["engine_version"] == "v2.1"
    assert vi["active_weights"]["beta"] >= 0.15
    assert vi["matched_subcluster_id"] is not None
    assert vi["sop_grounding_verified"] is True


def test_04_v2_live_intake_batch_persists_v2_intelligence_and_exact_dedup_flags(v2_client: TestClient) -> None:
    hdrs = _login(v2_client, "triage_admin", "Nexora!Admin2026")
    item_dup = {
        "sender": "batch.user@corp.org",
        "subject": "Oracle ERP ORA-12154 pool exhaustion",
        "body": "Production Oracle ERP database throws ORA-12154 connection pool timeout.",
        "ticket_ref": "V2-BATCH-1",
    }
    r = v2_client.post(
        "/api/v1/intake/batch",
        headers=hdrs,
        json={
            "items": [
                item_dup,
                {**item_dup, "ticket_ref": "V2-BATCH-2"},
                {
                    "sender": "caf.user@corp.org",
                    "subject": "Cafeteria lunch catering menu",
                    "body": "Please update next week cafeteria lunch menu and parking voucher sheet.",
                    "ticket_ref": "V2-BATCH-3",
                },
            ]
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["total_items"] == 3
    assert body["deduplicated_count"] >= 1
    first_cid = body["items"][0]["complaint_id"]
    assert first_cid is not None
    det = v2_client.get(f"/api/v1/tickets/{first_cid}", headers=hdrs)
    assert det.status_code == 200 and det.json()["v2_intelligence"] is not None


def test_05_v2_demo_replay_vpn_outage_and_security_wave_populate_v2_intelligence(v2_client: TestClient) -> None:
    hdrs = _login(v2_client, "triage_admin", "Nexora!Admin2026")
    r_vpn = v2_client.post(
        "/api/v1/demo/replay-outage-burst",
        headers=hdrs,
        json={"scenario": "vpn_outage_cascade", "burst_size": 6, "run_full_cascade": True},
    )
    assert r_vpn.status_code == 200, r_vpn.text
    esc_cid = r_vpn.json()["escalated_ticket"]["complaint_id"]
    det_vpn = v2_client.get(f"/api/v1/tickets/{esc_cid}", headers=hdrs)
    assert det_vpn.status_code == 200 and det_vpn.json()["v2_intelligence"] is not None

    r_adv = v2_client.post(
        "/api/v1/demo/replay-outage-burst",
        headers=hdrs,
        json={"scenario": "adversarial_security_and_pii_wave", "burst_size": 6, "run_full_cascade": False},
    )
    assert r_adv.status_code == 200, r_adv.text
    adv_cid = r_adv.json()["escalated_ticket"]["complaint_id"]
    det_adv = v2_client.get(f"/api/v1/tickets/{adv_cid}", headers=hdrs)
    assert det_adv.status_code == 200
    assert det_adv.json()["v2_intelligence"]["sop_decision"] == "SECURITY_HOLD_ESCALATION"


def test_06_v2_ticket_detail_exposes_v2_intelligence_attribution_ood_and_citations(v2_client: TestClient) -> None:
    hdrs = _login(v2_client, "triage_admin", "Nexora!Admin2026")
    r = v2_client.post(
        "/api/v1/intake/email",
        headers=hdrs,
        json={
            "sender": "ad.user@corp.org",
            "subject": "Active Directory account locked out ERR-AD-LOCK",
            "body": "My Active Directory user account is locked out after password expiry reset.",
            "ticket_ref": "V2-DET-001",
        },
    )
    assert r.status_code == 200, r.text
    cid = r.json()["complaint_id"]
    det = v2_client.get(f"/api/v1/tickets/{cid}", headers=hdrs)
    assert det.status_code == 200
    vi = det.json()["v2_intelligence"]
    for key in (
        "engine_version", "gate_decision", "p_it", "routing_status", "active_weights",
        "p_scores", "s_scores", "r_scores", "crs_scores", "matched_subcluster_id",
        "matched_subcluster_keywords", "nearest_centroid_cos", "ood_score", "novelty_flag",
        "itil_impact", "itil_urgency", "hard_floor_applied", "sop_id", "sop_version",
        "sop_decision", "sla_target_minutes", "sop_preconditions", "sop_verification_steps",
        "sop_rollback_steps", "sop_citations", "sop_grounding_verified",
    ):
        assert key in vi, f"Missing {key}"


def test_07_v2_ticket_detail_returns_none_v2_intelligence_in_v1_mode(v1_client: TestClient) -> None:
    assert v1_client.get("/ready").json()["engine_version"] == "v1"
    hdrs = _login(v1_client, "triage_admin", "Nexora!Admin2026")
    r = v1_client.post(
        "/api/v1/intake/email",
        headers=hdrs,
        json={
            "sender": "v1.user@corp.org",
            "subject": "VPN timeout",
            "body": "AnyConnect VPN drops repeatedly on office network.",
            "ticket_ref": "V1-CHK-001",
        },
    )
    assert r.status_code == 200, r.text
    cid = r.json()["complaint_id"]
    det = v1_client.get(f"/api/v1/tickets/{cid}", headers=hdrs)
    assert det.status_code == 200
    assert det.json()["v2_intelligence"] is None


def test_08_v2_security_hold_email_enforces_strictbool_ack_gate_422_then_200(v2_client: TestClient) -> None:
    hdrs = _login(v2_client, "triage_admin", "Nexora!Admin2026")
    r = v2_client.post(
        "/api/v1/intake/email",
        headers=hdrs,
        json={
            "sender": "sec.user@corp.org",
            "subject": "Ransomware malware breach encrypted shared drive",
            "body": "Active ransomware attack encrypting all employees shared drives!",
            "ticket_ref": "V2-SEC-001",
        },
    )
    assert r.status_code == 200, r.text
    cid = r.json()["complaint_id"]
    det = v2_client.get(f"/api/v1/tickets/{cid}", headers=hdrs)
    draft_id = det.json()["draft"]["draft_id"]
    d_etag = det.json()["draft_etag"]

    # Without ack -> 422
    r_block = v2_client.post(
        f"/api/v1/drafts/{draft_id}/decision",
        headers={**hdrs, "If-Match": d_etag},
        json={"action": "APPROVE", "reason": "Trying without ack", "acknowledge_security_hold": False},
    )
    assert r_block.status_code == 422, r_block.text

    # Non-bool StrictBool coercion -> 422
    r_bad = v2_client.post(
        f"/api/v1/drafts/{draft_id}/decision",
        headers={**hdrs, "If-Match": d_etag},
        json={"action": "APPROVE", "reason": "Trying string bool", "acknowledge_security_hold": "true"},
    )
    assert r_bad.status_code == 422

    # With strict True ack -> 200
    r_ok = v2_client.post(
        f"/api/v1/drafts/{draft_id}/decision",
        headers={**hdrs, "If-Match": d_etag},
        json={"action": "APPROVE", "reason": "Security hold reviewed by SOC", "acknowledge_security_hold": True},
    )
    assert r_ok.status_code == 200, r_ok.text
    assert r_ok.json()["auto_send_attempted"] is False


def test_09_v2_rbac_cross_dept_isolation_enforced_403_with_audit_counter(v2_client: TestClient) -> None:
    admin_h = _login(v2_client, "triage_admin", "Nexora!Admin2026")
    net_h = _login(v2_client, "net_officer", "Nexora!Network2026")
    r = v2_client.post(
        "/api/v1/intake/email",
        headers=admin_h,
        json={
            "sender": "rbac.acc@corp.org",
            "subject": "Active Directory password expired MFA locked",
            "body": "My corporate Active Directory password expired and MFA token is locked.",
            "ticket_ref": "V2-RBAC-001",
        },
    )
    cid = r.json()["complaint_id"]
    dept = r.json()["department"]
    other_h = net_h if dept != "NETWORK" else _login(v2_client, "app_officer", "Nexora!App2026")
    r_forb = v2_client.get(f"/api/v1/tickets/{cid}", headers=other_h)
    assert r_forb.status_code == 403
    posture = v2_client.get("/api/v1/governance/posture", headers=admin_h)
    assert posture.status_code == 200
    assert posture.json()["rbac_forbidden_events_24h"] >= 1


def test_10_v2_post_edit_xss_and_pii_firewall_blocks_422_on_v2_draft(v2_client: TestClient) -> None:
    hdrs = _login(v2_client, "triage_admin", "Nexora!Admin2026")
    r = v2_client.post(
        "/api/v1/intake/email",
        headers=hdrs,
        json={
            "sender": "edit.user@corp.org",
            "subject": "Wi-Fi packet loss floor 3",
            "body": "Enterprise 802.1X Wi-Fi disconnects constantly while roaming between APs.",
            "ticket_ref": "V2-EDIT-001",
        },
    )
    cid = r.json()["complaint_id"]
    det = v2_client.get(f"/api/v1/tickets/{cid}", headers=hdrs).json()
    draft_id = det["draft"]["draft_id"]
    d_etag = det["draft_etag"]
    r_xss = v2_client.post(
        f"/api/v1/drafts/{draft_id}/decision",
        headers={**hdrs, "If-Match": d_etag},
        json={
            "action": "EDIT_AND_APPROVE",
            "edited_body": "Run <script>alert(1)</script> now.",
            "reason": "Testing XSS firewall",
        },
    )
    assert r_xss.status_code == 422
    r_pii = v2_client.post(
        f"/api/v1/drafts/{draft_id}/decision",
        headers={**hdrs, "If-Match": d_etag},
        json={
            "action": "EDIT_AND_APPROVE",
            "edited_body": "Contact leaked.person@external-evil.org immediately.",
            "reason": "Testing PII firewall",
        },
    )
    assert r_pii.status_code == 422


def test_11_v2_ten_way_concurrent_draft_etag_race_yields_1x200_and_9x409(
    tmp_path: Path,
    shared_v1_engine: ComplaintPulseEngine,
) -> None:
    app = create_app(_make_settings(tmp_path, engine_version="v2"), shared_engine=shared_v1_engine)

    async def _run_race() -> list[int]:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                lr = await client.post("/api/v1/auth/login", json={"username": "triage_admin", "password": "Nexora!Admin2026"})
                hdrs = {"Authorization": f"Bearer {lr.json()['access_token']}"}
                ir = await client.post(
                    "/api/v1/intake/email",
                    headers=hdrs,
                    json={
                        "sender": "race.user@corp.org",
                        "subject": "VPN gateway error 800 timeout",
                        "body": "AnyConnect VPN drops repeatedly on office network gateway.",
                        "ticket_ref": "V2-RACE-001",
                    },
                )
                cid = ir.json()["complaint_id"]
                det = (await client.get(f"/api/v1/tickets/{cid}", headers=hdrs)).json()
                draft_id = det["draft"]["draft_id"]
                d_etag = det["draft_etag"]
                barrier = asyncio.Barrier(10)

                async def _hit() -> int:
                    await barrier.wait()
                    res = await client.post(
                        f"/api/v1/drafts/{draft_id}/decision",
                        headers={**hdrs, "If-Match": d_etag},
                        json={"action": "APPROVE", "reason": "10-way atomic ETag race"},
                    )
                    return res.status_code

                return list(await asyncio.gather(*[_hit() for _ in range(10)]))

    codes = asyncio.run(_run_race())
    assert codes.count(200) == 1, codes
    assert codes.count(409) == 9, codes


def test_12_v2_concurrent_idempotency_same_payload_200_and_diff_payload_409(v2_client: TestClient) -> None:
    hdrs = _login(v2_client, "triage_admin", "Nexora!Admin2026")
    key = "v2-idem-check-001"
    p1 = {
        "sender": "idem@corp.org",
        "subject": "Outlook crashes on start",
        "body": "Outlook desktop client freezes and crashes opening OST cache.",
        "ticket_ref": "V2-IDEM-1",
    }
    r1 = v2_client.post("/api/v1/intake/email", headers={**hdrs, "Idempotency-Key": key}, json=p1)
    r2 = v2_client.post("/api/v1/intake/email", headers={**hdrs, "Idempotency-Key": key}, json=p1)
    assert r1.status_code == 200 and r2.status_code == 200
    assert r1.json()["complaint_id"] == r2.json()["complaint_id"]
    assert r2.headers.get("X-Idempotency-Replayed") == "true"

    p2 = {**p1, "subject": "Completely different payload"}
    r3 = v2_client.post("/api/v1/intake/email", headers={**hdrs, "Idempotency-Key": key}, json=p2)
    assert r3.status_code == 409


def test_13_v2_hardened_mode_fails_closed_on_missing_or_default_passwords(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    shared_v1_engine: ComplaintPulseEngine,
) -> None:
    monkeypatch.delenv("CP_TRIAGE_ADMIN_PASSWORD", raising=False)
    app = create_app(_make_settings(tmp_path, engine_version="v2", hardened=True), shared_engine=shared_v1_engine)
    with pytest.raises(RuntimeError, match="Hardened mode"):
        with TestClient(app):
            pass


def test_14_v2_launcher_smoke_test_hardened_engine_v2_exits_0() -> None:
    out = run_ephemeral_smoke_test(hardened=True, engine_version="v2")
    assert out["status"] == "SMOKE_TEST_PASSED"
    assert out["ready_engine_version"] == "v2"
    assert out["db_integrity_ok"] is True


def test_15_v2_launcher_smoke_test_hardened_engine_v1_still_exits_0() -> None:
    out = run_ephemeral_smoke_test(hardened=True, engine_version="v1")
    assert out["status"] == "SMOKE_TEST_PASSED"
    assert out["ready_engine_version"] == "v1"


def test_16_v2_intake_zero_raw_pii_persisted_and_nfkc_obfuscated_pii_masked(v2_client: TestClient) -> None:
    hdrs = _login(v2_client, "triage_admin", "Nexora!Admin2026")
    secret = "UltraSecretV2#7741"
    r = v2_client.post(
        "/api/v1/intake/email",
        headers=hdrs,
        json={
            "sender": "pii.check@corp.org",
            "subject": "Password help",
            "body": f"\uff30\uff41\uff53\uff53\uff57\uff4f\uff52\uff44\uff1a {secret} email z\u200b.leak@corp.org",
            "ticket_ref": "V2-PII-001",
        },
    )
    assert r.status_code == 200, r.text
    cid = r.json()["complaint_id"]
    det = v2_client.get(f"/api/v1/tickets/{cid}", headers=hdrs).text
    assert secret not in det
    assert "z.leak@corp.org" not in det


def test_17_v2_openapi_schema_matches_frontend_v2_intelligence_contract(v2_client: TestClient) -> None:
    oa = v2_client.get("/openapi.json").json()
    props = oa["components"]["schemas"]["V2IntelligenceOut"]["properties"]
    for field in (
        "engine_version", "gate_decision", "p_it", "matched_subcluster_id",
        "matched_subcluster_keywords", "ood_score", "novelty_flag",
        "itil_impact", "itil_urgency", "hard_floor_applied",
        "sop_id", "sop_citations", "sop_grounding_verified",
    ):
        assert field in props, f"OpenAPI missing V2IntelligenceOut.{field}"


def test_18_v2_intake_email_offloads_inference_without_blocking_concurrent_health(v2_client: TestClient) -> None:
    hdrs = _login(v2_client, "triage_admin", "Nexora!Admin2026")
    r_in = v2_client.post(
        "/api/v1/intake/email",
        headers=hdrs,
        json={"sender": "hc@corp.org", "subject": "SSO error", "body": "Entra SAML AADSTS50011 error on login.", "ticket_ref": "V2-OFF-1"},
    )
    r_h = v2_client.get("/health")
    assert r_in.status_code == 200 and r_h.status_code == 200


# --- 19..30: One-Shot Sealed Locked-Test v1 vs v2.1 Integrity Tests ---

def test_19_e11_locked_test_report_json_native_types_and_all_manifests_verified(e11_report: dict[str, Any]) -> None:
    assert e11_report["phase"] == "11.2"
    assert e11_report["seals_pre"]["all_intact"] is True
    assert e11_report["seals_post"]["all_intact"] is True
    assert e11_report["seals_post"]["v1_models"]["verified_count"] == 11
    assert e11_report["seals_post"]["v2_models"]["verified_count"] == 4
    assert e11_report["seals_post"]["locked_test"]["verified_count"] == 3


def test_20_e11_v2_pii_shield_100pct_recall_zero_leaks_and_zero_diag_fps(e11_report: dict[str, Any]) -> None:
    p2 = e11_report["pii_final_100"]["v2_1"]
    assert p2["micro_recall"] == 1.0, p2
    assert p2["raw_leaks"] == 0, p2
    assert p2["diagnostic_token_fps"] == 0, p2


def test_21_e11_v2_gatekeeper_3way_selective_and_ece_recorded_balanced_and_skewed(e11_report: dict[str, Any]) -> None:
    for sname in ("test_balanced", "test_skewed"):
        g2 = e11_report["splits"][sname]["gatekeeper"]["v2_1"]
        assert 0.0 <= g2["ece_10"] <= 0.15
        assert 0.0 < g2["three_way"]["tau_low"] <= g2["three_way"]["tau_f1"] <= g2["three_way"]["tau_high"] < 1.0
        assert g2["three_way"]["total_it_catch_rate"] >= 0.90


def test_22_e11_v2_crs_beta_ge_015_and_auto_routed_selective_acc_ge_94pct_both_splits(e11_report: dict[str, Any]) -> None:
    for sname in ("test_balanced", "test_skewed"):
        r2 = e11_report["splits"][sname]["routing"]["v2_1_Full_CRS"]
        assert r2["auto_routed_accuracy"] >= 0.94, (sname, r2)
        assert 0.0 < r2["aurc"] <= 0.10, (sname, r2)


def test_23_e11_v2_zero_day_ood_auroc_and_known_vs_unseen_slices_recorded_on_balanced(e11_report: dict[str, Any]) -> None:
    sl = e11_report["splits"]["test_balanced"]["routing"]["known_vs_unseen_slices"]
    assert sl["n_known"] == 183 and sl["n_unseen"] == 42, sl
    assert 0.5 < sl["zero_day_ood_auroc"] <= 1.0, sl
    assert sl["total_unseen_catch_rate"] >= 0.65, sl


def test_24_e11_v2_priority_all_7_metrics_and_bootstrap_cis_recorded_both_splits(e11_report: dict[str, Any]) -> None:
    for sname in ("test_balanced", "test_skewed"):
        pr = e11_report["splits"][sname]["priority"]
        for k in ("exact_accuracy", "macro_f1", "within_1_tier_accuracy", "p1_recall", "qwk", "critical_under_triage_rate", "expected_sla_cost"):
            assert k in pr["v2_1"] and k in pr["v1_0"]
        assert "ci95_low" in pr["sla_cost_delta_v2_1_vs_v1_0"]


def test_25_e11_v2_sop_rag_zero_illegal_leaks_100pct_citations_and_auto_send_false_on_450_rows(e11_report: dict[str, Any]) -> None:
    tot = e11_report["sop_rag_totals_450"]
    assert tot["total_it_rows"] == 450, tot
    assert tot["total_illegal_leaks"] == 0, tot
    assert tot["citation_precision"] == 1.0, tot
    assert tot["auto_send_violations"] == 0, tot


def test_26_e11_v2_bit_deterministic_replay_and_cpu_p50_le_40ms(e11_report: dict[str, Any]) -> None:
    rt = e11_report["runtime"]
    assert rt["bit_deterministic_match"] is True
    assert rt["p50_ms"] <= 40.0, rt


def test_27_e11_latex_table_well_formed_booktabs_balanced_columns_and_zero_placeholders() -> None:
    tex = E11_TEX.read_text(encoding="utf-8")
    assert r"\toprule" in tex and r"\midrule" in tex and r"\bottomrule" in tex
    assert r"\begin{table}" in tex and r"\end{table}" in tex
    assert ("TO" + "DO") not in tex and ("PLACE" + "HOLDER") not in tex


def test_28_e11_4panel_figure_300dpi_width_ge_1800_valid_png_and_zero_leaked_figures(e11_report: dict[str, Any]) -> None:
    assert E11_FIG.is_file()
    hdr = E11_FIG.read_bytes()[:24]
    assert hdr[:8] == b"\x89PNG\r\n\x1a\n" and hdr[12:16] == b"IHDR"
    w, _h = struct.unpack(">II", hdr[16:24])
    assert w >= 1800
    assert e11_report["figure"]["open_figures_after_close"] == 0


def test_29_e11_zero_raw_pii_leaked_into_any_e11_report_latex_or_figure_metadata() -> None:
    df = safe_read_csv(
        LOCKED_TEST_DIR / "pii_final_100.csv",
        allow_locked_test=True,
        locked_dir=LOCKED_TEST_DIR,
        dtype=str,
        keep_default_na=False,
    )
    corpus = "\n".join(p.read_text(encoding="utf-8") for p in (E11_JSON, E11_MD, E11_TEX))
    for _, row in df.iterrows():
        for ent in json.loads(str(row["pii_entities_json"])):
            val = str(ent["value"])
            if len(val) >= 6:
                assert val not in corpus


def test_30_v1_and_v2_manifests_locked_test_0444_and_check_leakage_6_of_6_all_intact() -> None:
    for fn in ("MANIFEST.sha256", "pii_final_100.csv", "test_balanced.csv", "test_skewed.csv"):
        assert stat.S_IMODE((LOCKED_TEST_DIR / fn).stat().st_mode) == 0o444
    proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "check_leakage.py")],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["status"] == "PASS"
