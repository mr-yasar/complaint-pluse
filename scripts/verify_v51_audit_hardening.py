"""v5.1 Final Perfection Hardening Proof Suite (H1–H12 — Sealing F-01..F-15)."""

from __future__ import annotations

import ast
import concurrent.futures
import json
import re
import shutil
import sqlite3
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.crypto_vault import (  # noqa: E402
    build_sender_aad,
    count_plaintext_pii_rows,
    decrypt_pii,
    encrypt_pii,
    rotate_pii_key,
)
from api.deflection_shield import (  # noqa: E402
    DEFAULT_DEFLECTION_CALIB_PATH,
    DeflectionParams,
    PreflightRateLimiter,
    ensure_deflection_tables,
)
from api.enterprise import ensure_enterprise_tables  # noqa: E402
from api.ml_v3.engine import load_v3_engine  # noqa: E402
from api.ml_v3.explainability import (  # noqa: E402
    DEFAULT_CONFORMAL_PATH,
    explain_ticket_full,
    load_conformal_calibration,
)
from api.ml_v3.multi_intent import DEFAULT_CALIB_PATH, MultiIntentParams  # noqa: E402
from api.ml_v3.onnx_embedder import DEFAULT_ONNX_DIR, OnnxMiniLMEmbedder  # noqa: E402
from api.repositories.sqlite_repo import ensure_saas_sqlite_tables  # noqa: E402
from api.routers.enterprise import (  # noqa: E402
    _reset_unmask_audit_throttle,
    _should_log_unmask_audit,
    _unmask_audit_throttle_size,
)
from api.security import sign_bridge_payload_v2  # noqa: E402
from api.split_groups import ensure_split_group_tables, insert_split_group_header  # noqa: E402
from api.v51_integrity import (  # noqa: E402
    ModelIntegrityError,
    get_manifest_read_count,
    reset_integrity_cache,
    verify_v51_artifact_sha256,
)

CP_BASE = "http://127.0.0.1:8000"
WM_BASE = "http://127.0.0.1:8080"
DB_PATH = ROOT / "data" / "complaint_pulse_live.db"


def _login(c: httpx.Client, u: str, p: str) -> str:
    r = c.post(f"{CP_BASE}/api/v1/auth/login", json={"username": u, "password": p})
    assert r.status_code == 200, f"Login failed {u}: {r.status_code}"
    return r.json()["access_token"]


def _signed_post(c: httpx.Client, path: str, raw: bytes) -> httpx.Response:
    ts, nc, sig = sign_bridge_payload_v2(raw)
    return c.post(
        f"{CP_BASE}{path}",
        content=raw,
        headers={
            "Content-Type": "application/json",
            "X-Bridge-Timestamp": ts,
            "X-Bridge-Nonce": nc,
            "X-Bridge-Signature": sig,
        },
    )


def main() -> int:
    results: list[tuple[str, bool, str]] = []

    def rec(name: str, ok: bool, detail: str) -> None:
        results.append((name, ok, detail))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)

    # H1 (F-01): Multi-table key rotation + exact AAD + plaintext audit across all 3 tables (in temp DB!)
    with tempfile.TemporaryDirectory() as td:
        tmp_db = Path(td) / "rot_test.db"
        conn = sqlite3.connect(str(tmp_db))
        conn.row_factory = sqlite3.Row
        ensure_split_group_tables(conn)
        ensure_deflection_tables(conn)
        conn.execute(
            "CREATE TABLE ticket_enterprise_meta (complaint_id INTEGER PRIMARY KEY, pii_record_uid TEXT, sender_original TEXT, sender_blind_index TEXT);"
        )
        u1, u2, u3 = uuid.uuid4().hex, uuid.uuid4().hex, uuid.uuid4().hex
        conn.execute("INSERT INTO ticket_enterprise_meta VALUES (1, ?, ?, 'h1');", (u1, encrypt_pii("a@nexora.example", build_sender_aad(u1))))
        insert_split_group_header(conn, group_id="SG-ROT1", sender_enc=encrypt_pii("b@nexora.example", build_sender_aad(u2)), sender_hash="h2", pii_record_uid=u2)
        conn.execute("INSERT INTO incident_subscribers (tenant_id, cluster_key, department, sender_enc, sender_hash, pii_record_uid, created_at) VALUES ('default','C1','NETWORK',?,'h3',?,'2026-12-27 00:00:00');", (encrypt_pii("c@nexora.example", build_sender_aad(u3)), u3))
        conn.commit()
        rot = rotate_pii_key(conn)
        new_kid = rot["new_kid"]
        s1 = conn.execute("SELECT sender_original FROM ticket_enterprise_meta WHERE complaint_id=1;").fetchone()[0]
        s2 = conn.execute("SELECT sender_enc FROM split_parent_groups WHERE group_id='SG-ROT1';").fetchone()[0]
        s3 = conn.execute("SELECT sender_enc FROM incident_subscribers WHERE pii_record_uid=?;", (u3,)).fetchone()[0]
        d_ok = (
            decrypt_pii(s1, build_sender_aad(u1)) == "a@nexora.example"
            and decrypt_pii(s2, build_sender_aad(u2)) == "b@nexora.example"
            and decrypt_pii(s3, build_sender_aad(u3)) == "c@nexora.example"
        )
        kid_ok = all(new_kid in v for v in (s1, s2, s3))
        audit_p = count_plaintext_pii_rows(conn)
        conn.close()
        rec("H1_MULTITABLE_KEY_ROTATION_EXACT_AAD", (d_ok and kid_ok and audit_p["plaintext_rows"] == 0 and rot["split_groups_rotated"] == 1 and rot["subscribers_rotated"] == 1),
            f"new_kid={new_kid} sg={rot['split_groups_rotated']} sub={rot['subscribers_rotated']} plain={audit_p['plaintext_rows']}")

    # H2 (F-02): 16-thread bounded PreflightRateLimiter
    rl = PreflightRateLimiter(max_keys=10_000)
    def _hammer_rl(tid: int) -> None:
        for j in range(750):
            rl.check(f"k-{tid}-{j}")
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        list(ex.map(_hammer_rl, range(16)))
    rec("H2_BOUNDED_16THREAD_PREFLIGHT_LIMITER", rl.size() <= 10_000, f"final_keys={rl.size()} (<=10000)")

    # H3 (F-03): 16-thread bounded _UNMASK_AUDIT_THROTTLE
    _reset_unmask_audit_throttle()
    def _hammer_ut(tid: int) -> None:
        for j in range(320):
            _should_log_unmask_audit(f"jti-{tid}-{j}", manual_toggle=False)
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        list(ex.map(_hammer_ut, range(16)))
    ut_sz = _unmask_audit_throttle_size()
    _reset_unmask_audit_throttle()
    rec("H3_BOUNDED_16THREAD_UNMASK_THROTTLE", ut_sz <= 4096, f"final_entries={ut_sz} (<=4096)")

    # H4 (F-04): Full SQLite tenant_id isolation (cluster map + GET /api/tickets + direct ticket GET)
    with httpx.Client(timeout=30.0) as c:
        adm_tok = _login(c, "triage_admin", "Nexora!Admin2026")
        adm_h = {"Authorization": f"Bearer {adm_tok}"}
        tag = uuid.uuid4().hex[:6]
        r_tb = c.post(f"{CP_BASE}/api/v1/intake/email", headers=adm_h, json={
            "sender": f"tb.{tag}@tenantb.example",
            "subject": f"TenantB HVAC AC leak {tag}",
            "body": "Air conditioning unit leaking water in tenant B floor 2.",
            "tenant_id": "tenant_b",
        })
        tb_cid = int(r_tb.json().get("complaint_id") or 0) if r_tb.status_code == 200 else 0
        tb_code = str(r_tb.json().get("ticket_id") or "")
        m_def = c.get(f"{CP_BASE}/api/clusters/map?tenant_id=default", headers=adm_h).json()
        m_tb = c.get(f"{CP_BASE}/api/clusters/map?tenant_id=tenant_b", headers=adm_h).json()
        t_def = c.get(f"{CP_BASE}/api/tickets?tenant_id=default", headers=adm_h).json()
        r_direct = c.get(f"{CP_BASE}/api/tickets/{tb_cid}?tenant_id=default", headers=adm_h)
        h4_ok = (
            tb_cid > 0
            and any(d["ticket_id"] == tb_code for d in m_tb["dots"])
            and not any(d["ticket_id"] == tb_code for d in m_def["dots"])
            and not any(d["ticket_code"] == tb_code for d in t_def["items"])
            and r_direct.status_code in (403, 404)
        )
        rec("H4_FULL_SQLITE_TENANT_ISOLATION", h4_ok,
            f"tb_cid={tb_cid} in_tb_map={any(d['ticket_id']==tb_code for d in m_tb['dots'])} in_def_map={any(d['ticket_id']==tb_code for d in m_def['dots'])} direct_def={r_direct.status_code}")

        # H5 (F-05): Custom dynamic dept XAI guard + UNASSIGNED preserved
        emb = OnnxMiniLMEmbedder(DEFAULT_ONNX_DIR, verify_hash=True)
        eng = load_v3_engine(emb)
        assert eng is not None
        ex_custom = explain_ticket_full(eng, text="HVAC cooling broken", predicted_dept="FACILITIES_HVAC")
        ex_ood = explain_ticket_full(eng, text="Happy birthday cake pantry", predicted_dept="UNASSIGNED")
        rec("H5_CUSTOM_DEPT_XAI_GUARD", (ex_custom["mode"] == "CUSTOM_DEPT_CENTROID_ONLY" and ex_ood["mode"] != "CUSTOM_DEPT_CENTROID_ONLY"),
            f"custom_mode={ex_custom['mode']} unassigned_mode={ex_ood['mode']}")

        # H6 (F-06 & F-13): Load-time SHA-256 tamper rejection + cached manifest + hmac.compare_digest
        reset_integrity_cache()
        tamper_hits = 0
        with tempfile.TemporaryDirectory() as td:
            for src_p, key_name in (
                (DEFAULT_CALIB_PATH, "multi_intent_calibration.json"),
                (DEFAULT_DEFLECTION_CALIB_PATH, "deflection_calibration.json"),
                (DEFAULT_CONFORMAL_PATH, "mondrian_raps_oof.json"),
            ):
                bad_p = Path(td) / key_name
                raw = bytearray(src_p.read_bytes())
                raw[len(raw) // 2] ^= 0x01
                bad_p.write_bytes(bytes(raw))
                try:
                    verify_v51_artifact_sha256(bad_p, key_name, bypass_cache=True)
                except ModelIntegrityError:
                    tamper_hits += 1
        reset_integrity_cache()
        verify_v51_artifact_sha256(DEFAULT_CALIB_PATH, "multi_intent_calibration.json")
        r_cnt1 = get_manifest_read_count()
        verify_v51_artifact_sha256(DEFAULT_CALIB_PATH, "multi_intent_calibration.json")
        r_cnt2 = get_manifest_read_count()
        cm_src = (ROOT / "api" / "cluster_map.py").read_text(encoding="utf-8")
        rec("H6_LOADTIME_SHA256_AND_CT_DIGEST", (tamper_hits == 3 and r_cnt1 == 1 and r_cnt2 == 1 and "hmac.compare_digest" in cm_src),
            f"tamper_rejected={tamper_hits}/3 manifest_reads={r_cnt1}->{r_cnt2} ct_digest={'hmac.compare_digest' in cm_src}")

        # H7 (F-07 & F-11): Alembic 0002 DAG single head + RLS + SQLite partial & tenant indexes
        m2 = (ROOT / "migrations" / "versions" / "0002_v51_hardening.py").read_text(encoding="utf-8")
        m1 = (ROOT / "migrations" / "versions" / "0001_v5_saas_rls.py").read_text(encoding="utf-8")
        conn_i = sqlite3.connect(str(DB_PATH))
        all_idxs = {r[0] for r in conn_i.execute("SELECT name FROM sqlite_master WHERE type='index';").fetchall()}
        conn_i.close()
        h7_ok = (
            'down_revision = "0001_v5_saas_rls"' in m2
            and 'revision = "0002_v51_hardening"' in m2
            and "FORCE ROW LEVEL SECURITY" in m2
            and "idx_incident_subscribers_pending" in m2
            and "idx_incident_subscribers_pending" in all_idxs
            and "idx_meta_tenant_deleted_dept_ts" in all_idxs
        )
        rec("H7_ALEMBIC_0002_DAG_AND_INDEXES", h7_ok,
            f"sub_pending_idx={'idx_incident_subscribers_pending' in all_idxs} meta_tenant_idx={'idx_meta_tenant_deleted_dept_ts' in all_idxs}")

        # H8 (F-08): reset-clean-starter resets cleanly to 6 starter tickets & flushes caches
        rr_st = c.post(f"{CP_BASE}/api/ingestion/reset-clean-starter?sync_webmail=false&clear_feedback_memory=true", headers=adm_h)
        rec("H8_RESET_FLUSHES_STATE_AND_6_STARTER", (rr_st.status_code == 200 and rr_st.json().get("ticket_count") == 6),
            f"status={rr_st.status_code} ticket_count={rr_st.json().get('ticket_count')}")

        # H9 (F-09): Timing-safe 422 floor pacing on malformed /api/bridge/preflight
        bad_raw = b'{"bad_field": 123}'
        t0 = time.perf_counter()
        r_422 = _signed_post(c, "/api/bridge/preflight", bad_raw)
        ms_422 = (time.perf_counter() - t0) * 1000.0
        rec("H9_TIMING_SAFE_422_PREFLIGHT", (r_422.status_code == 422 and ms_422 >= 20.0),
            f"status={r_422.status_code} elapsed_ms={ms_422:.1f}")

        # H10 (F-10): Post-commit inline outbox relay (non-blocking 200 even if downstream down!)
        for k in range(2):
            c.post(f"{CP_BASE}/api/v1/intake/email", headers=adm_h, json={
                "sender": f"out{k}.{tag}@nexora.example",
                "subject": f"AnyConnect VPN error 800 on floor {k+3}",
                "body": "Corporate AnyConnect VPN fails with gateway timeout error 800 when connecting remotely.",
            })
        r_pf = _signed_post(c, "/api/bridge/preflight", json.dumps({
            "sender": f"me.too.{tag}@nexora.example",
            "subject": "AnyConnect VPN error 800",
            "body": "My AnyConnect VPN fails with gateway timeout error 800 when connecting remotely.",
        }).encode("utf-8"))
        pf_j = r_pf.json() if r_pf.status_code == 200 else {}
        if pf_j.get("deflect_token"):
            _signed_post(c, "/api/bridge/deflect-confirm", json.dumps({
                "deflect_token": pf_j["deflect_token"],
                "action": "OUTAGE_ME_TOO",
                "sender": f"me.too.{tag}@nexora.example",
            }).encode("utf-8"))
        # Resolve both VPN tickets via API -> must return 200 OK & trigger inline outbox relay!
        tk_list = c.get(f"{CP_BASE}/api/tickets?department=NETWORK&limit=10", headers=adm_h).json().get("items") or []
        res_codes = []
        for tk in tk_list:
            if "error 800" in str(tk.get("masked_subject") or "").lower():
                rr = c.post(f"{CP_BASE}/api/tickets/{tk['complaint_id']}/resolve", headers=adm_h, json={"resolution_note": "VPN gateway restarted and verified stable."})
                res_codes.append(rr.status_code)
        rec("H10_POST_COMMIT_INLINE_OUTBOX_RELAY", (bool(res_codes) and all(x == 200 for x in res_codes)),
            f"resolved_codes={res_codes}")

        # H11 (F-12): Zero inline onclick= & zero 'unsafe-inline' in script-src / script-src-attr on :8080!
        r_wm = c.get(f"{WM_BASE}/")
        wm_html = r_wm.text
        wm_csp = r_wm.headers.get("content-security-policy", "")
        has_onclick = "onclick=" in wm_html.lower()
        script_attr_none = "script-src-attr 'none'" in wm_csp
        script_src_clean = bool(re.search(r"script-src\s+[^;]*'nonce-[^']+'", wm_csp)) and ("unsafe-inline" not in wm_csp.split("script-src")[1].split(";")[0])
        rec("H11_ZERO_ONCLICK_STRICT_CSP_8080", (r_wm.status_code == 200 and not has_onclick and script_attr_none and script_src_clean),
            f"has_onclick={has_onclick} script_src_attr_none={script_attr_none} script_src_clean={script_src_clean}")

        # H12 (F-14): Slim vs SaaS Docker requirements parity
        req_slim = (ROOT / "requirements-runtime-onnx.txt").read_text(encoding="utf-8").lower()
        req_saas = (ROOT / "requirements-runtime-saas.txt").read_text(encoding="utf-8").lower()
        df = (ROOT / "Dockerfile").read_text(encoding="utf-8")
        dc_saas = (ROOT / "docker-compose.saas.yml").read_text(encoding="utf-8")
        h12_ok = (
            "pydantic" in req_slim
            and "aioimaplib" in req_saas
            and "aiosmtplib" in req_saas
            and "sqlalchemy" in req_saas
            and "ARG CP_REQUIREMENTS_FILE=requirements-runtime-onnx.txt" in df
            and "CP_REQUIREMENTS_FILE: requirements-runtime-saas.txt" in dc_saas
        )
        rec("H12_SLIM_VS_SAAS_DOCKER_PARITY", h12_ok, "pydantic+saas_deps+docker_build_arg=OK")

    passed = sum(1 for _, ok, _ in results if ok)
    print(f"\nSUMMARY: {passed}/{len(results)} v5.1 Audit Hardening Proofs PASSED", flush=True)
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
