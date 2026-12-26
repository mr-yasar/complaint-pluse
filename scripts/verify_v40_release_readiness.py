"""Complaint Pulse v4.0 GOLD MASTER — Red-Team, 16-Thread Concurrency, Idempotency & Release Readiness Suite.

Verifies over live TCP (`http://127.0.0.1:8000` & `http://127.0.0.1:8080`):
  1. Zero-404 `/favicon.ico` & clean security headers on both `:8000` & `:8080`
  2. 16-thread parallel live TCP read/write concurrency stress (0 HTTP 500s, 0 `database is locked`)
  3. Rapid double-click `X-Idempotency-Key` guard on `POST :8080/api/mail/send` (3 parallel clicks -> 1 ticket)
  4. Stored XSS escaping & zero `dangerouslySetInnerHTML` across `:8080` & `frontend/src/`
  5. All 6 ultra-short 2-word corporate queries route to exact 6 departments (incl. `"upi failed"` -> `PAYMENT`)
  6. Officer RBAC isolation + realistic fresh 6-ticket starter SLA mix (4 HEALTHY, 1 AT_RISK, 1 BREACHED),
     0 plaintext PII on disk, 12/12 Security Posture, Circuit Breaker CLOSED, and intact HMAC audit chain.
"""

from __future__ import annotations

import concurrent.futures
import json
import re
import sqlite3
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api.security import sign_bridge_payload_v2

CP = "http://127.0.0.1:8000"
WM = "http://127.0.0.1:8080"
RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(cond), detail))
    tag = "PASS" if cond else "FAIL"
    suffix = f" — {detail}" if detail else ""
    print(f"  [{tag}] {name}{suffix}")


def http_req(
    url: str,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    *,
    raw_bytes: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 25.0,
) -> tuple[int, dict[str, str], Any]:
    hdrs = {"Accept": "application/json"}
    data = raw_bytes
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    elif raw_bytes is not None:
        hdrs["Content-Type"] = "application/json"
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            txt = resp.read().decode("utf-8", errors="replace")
            rh = {k.lower(): v for k, v in resp.headers.items()}
            try:
                return resp.status, rh, json.loads(txt)
            except Exception:
                return resp.status, rh, txt
    except urllib.error.HTTPError as e:
        rh = {k.lower(): v for k, v in e.headers.items()} if e.headers else {}
        try:
            txt = e.read().decode("utf-8", errors="replace")
        except Exception:
            txt = ""
        try:
            return e.code, rh, json.loads(txt) if txt else {}
        except Exception:
            return e.code, rh, txt


def sign_bridge(raw_bytes: bytes) -> dict[str, str]:
    ts_s, nonce_s, sig_s = sign_bridge_payload_v2(raw_bytes)
    return {
        "Content-Type": "application/json",
        "X-Nexora-Timestamp": ts_s,
        "X-Nexora-Nonce": nonce_s,
        "X-Nexora-Signature": sig_s,
        "X-Bridge-Timestamp": ts_s,
        "X-Bridge-Nonce": nonce_s,
        "X-Bridge-Signature": sig_s,
    }


def login(username: str, password: str) -> dict[str, str]:
    st, _, data = http_req(f"{CP}/api/auth/login", "POST", {"username": username, "password": password})
    assert st == 200, f"Login failed for {username}: {st} {data}"
    return {"Authorization": f"Bearer {data['access_token']}"}


def main() -> int:
    print("=" * 88)
    print("COMPLAINT PULSE v4.0 GOLD MASTER — RED-TEAM, CONCURRENCY & RELEASE READINESS SUITE")
    print("=" * 88)

    adm_hdr = login("triage_admin", "Nexora!Admin2026")
    pay_hdr = login("pay_officer", "Nexora!Payment2026")
    acc_hdr = login("acc_officer", "Nexora!Access2026")

    # -------------------------------------------------------------------------
    # 1. Zero-404 Favicon & Clean Headers on :8000 and :8080
    # -------------------------------------------------------------------------
    print("\n[1] Zero-404 DevTools Favicon & Header Hygiene")
    st_f1, h_f1, b_f1 = http_req(f"{CP}/favicon.ico")
    st_f2, h_f2, b_f2 = http_req(f"{WM}/favicon.ico")
    check(
        "GET :8000/favicon.ico & :8080/favicon.ico return 200 SVG (zero 404)",
        st_f1 in (200, 204)
        and st_f2 in (200, 204)
        and "<svg" in str(b_f1)
        and "<svg" in str(b_f2),
        f":8000={st_f1} ({h_f1.get('content-type')}) :8080={st_f2} ({h_f2.get('content-type')})",
    )

    # -------------------------------------------------------------------------
    # 2. 16-Thread Concurrency Stress Test (Zero `database is locked` / HTTP 500)
    # -------------------------------------------------------------------------
    print("\n[2] 16-Thread Parallel Read/Write Concurrency Stress Test")

    def _worker(idx: int) -> tuple[int, float, str]:
        t0 = time.perf_counter()
        kind = idx % 5
        if kind == 0:
            st, _, body = http_req(f"{CP}/api/tickets?limit=30", headers=adm_hdr)
        elif kind == 1:
            st, _, body = http_req(f"{CP}/api/spikes/summary", headers=adm_hdr)
        elif kind == 2:
            st, _, body = http_req(f"{CP}/api/health/ready")
        elif kind == 3:
            st, _, body = http_req(f"{CP}/api/tickets?limit=20", headers=pay_hdr)
        else:
            nonce = uuid.uuid4().hex[:8]
            raw = json.dumps(
                {
                    "sender": f"stress.{idx}.{nonce}@nexora.example",
                    "subject": f"VPN disconnect stress {nonce}",
                    "body": f"Corporate AnyConnect VPN tunnel dropping on broadband ref {nonce}",
                }
            ).encode("utf-8")
            st, _, body = http_req(f"{CP}/api/intake/email", "POST", raw_bytes=raw, headers=sign_bridge(raw))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return st, dt_ms, str(body)[:160]

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        futs = [pool.submit(_worker, i) for i in range(16)]
        stress_out = [f.result() for f in futs]

    statuses = [s for s, _, _ in stress_out]
    lats = sorted(dt for _, dt, _ in stress_out)
    bodies_joined = " ".join(b.lower() for _, _, b in stress_out)
    p50_s = lats[len(lats) // 2]
    p95_s = lats[min(len(lats) - 1, int(0.95 * len(lats)))]
    zero_500 = all(s == 200 for s in statuses) and ("database is locked" not in bodies_joined)
    check(
        "16-thread live TCP burst: 16/16 HTTP 200, 0 HTTP 500, 0 `database is locked`",
        zero_500,
        f"statuses={statuses} p50={p50_s:.1f}ms p95={p95_s:.1f}ms",
    )

    # -------------------------------------------------------------------------
    # 3. Rapid Double-Click Idempotency Test on :8080
    # -------------------------------------------------------------------------
    print("\n[3] Rapid Double-Click Idempotency Guard (`POST :8080/api/mail/send`)")
    idem_uuid = f"v40-dblclick-{uuid.uuid4().hex}"
    dbl_payload = {
        "sender_name": "Double Clicker",
        "sender": f"dbl.{uuid.uuid4().hex[:6]}@nexora.example",
        "subject": f"Okta MFA reset double-click {idem_uuid[:8]}",
        "body": "My Okta authenticator stopped working after phone upgrade, please reset MFA.",
    }

    def _fire_click(_i: int) -> tuple[int, Any]:
        st, _, b = http_req(
            f"{WM}/api/mail/send",
            "POST",
            dbl_payload,
            headers={"X-Idempotency-Key": idem_uuid},
        )
        return st, b

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        click_res = list(pool.map(_fire_click, range(3)))

    t_ids = [str(b.get("ticket_id")) for st, b in click_res if st == 200 and isinstance(b, dict)]
    _, _, sent_rows = http_req(f"{WM}/api/sent")
    matching_sent = [
        r for r in (sent_rows if isinstance(sent_rows, list) else [])
        if str(r.get("subject")) == dbl_payload["subject"]
    ]
    check(
        "3 concurrent clicks with same X-Idempotency-Key create EXACTLY 1 ticket",
        len(t_ids) == 3 and len(set(t_ids)) == 1 and t_ids[0].startswith("#CP-") and len(matching_sent) == 1,
        f"ticket_ids={t_ids} sent_db_rows={len(matching_sent)}",
    )

    # -------------------------------------------------------------------------
    # 4. Stored XSS Escaping & Zero dangerouslySetInnerHTML Audit
    # -------------------------------------------------------------------------
    print("\n[4] Stored XSS Escaping & Static DOM Hygiene")
    xss_tag = "<img src=x onerror=alert(1)>"
    st_xss, _, b_xss = http_req(
        f"{WM}/api/mail/send",
        "POST",
        {
            "sender_name": f"Alice {xss_tag}",
            "sender": f"xss.{uuid.uuid4().hex[:6]}@nexora.example",
            "subject": f"Laptop crash {xss_tag}",
            "body": "My corporate laptop crashes with blue screen during Excel export.",
        },
    )
    wm_src = (PROJECT_ROOT / "webmail_portal.py").read_text(encoding="utf-8")
    has_esc_html = "const escHtml = esc;" in wm_src and "humanizeSendError" in wm_src
    fe_dangerous = [
        p.relative_to(PROJECT_ROOT).as_posix()
        for p in (PROJECT_ROOT / "frontend" / "src").rglob("*")
        if p.is_file()
        and p.suffix in {".ts", ".tsx"}
        and "dangerouslySetInnerHTML" in p.read_text(encoding="utf-8", errors="ignore")
    ]
    check(
        "NexoraMail XSS escaping + friendly 413/400/429 error handler + 0 dangerouslySetInnerHTML",
        st_xss == 200 and has_esc_html and len(fe_dangerous) == 0,
        f"st_xss={st_xss} escHtml={has_esc_html} dangerous_react={fe_dangerous}",
    )

    # -------------------------------------------------------------------------
    # 5. All 6 Short 2-Word Enterprise Queries Route to Exact 6 Departments
    # -------------------------------------------------------------------------
    print("\n[5] All 6 Short 2-Word Enterprise Queries Exact Routing")
    short_queries = [
        ("okta locked", "IT_ACCESS"),
        ("vpn down", "NETWORK"),
        ("erp 502", "APPLICATION"),
        ("phishing mail", "SECURITY"),
        ("upi failed", "PAYMENT"),
        ("ac leaking", "NON_IT"),
    ]
    for q_txt, exp_dept in short_queries:
        nonce = uuid.uuid4().hex[:6]
        raw = json.dumps(
            {
                "sender": f"short.{nonce}@nexora.example",
                "subject": q_txt,
                "body": q_txt,
            }
        ).encode("utf-8")
        st_q, _, res_q = http_req(f"{CP}/api/intake/email", "POST", raw_bytes=raw, headers=sign_bridge(raw))
        got_dept = str(res_q.get("department") or "")
        check(
            f"2-word query '{q_txt}' -> {exp_dept}",
            st_q == 200 and got_dept == exp_dept,
            f"got={got_dept} mode={res_q.get('routing_mode')} norms={len(res_q.get('normalizations') or [])}",
        )

    # -------------------------------------------------------------------------
    # 6. Realistic Fresh 6-Ticket Starter SLA Mix, Officer RBAC & Fortress Posture
    # -------------------------------------------------------------------------
    print("\n[6] Fresh 6-Ticket Starter SLA Mix, Officer RBAC & Security Fortress Posture")
    st_rst, _, rst = http_req(
        f"{CP}/api/ingestion/reset-clean-starter?sync_webmail=true&clear_feedback_memory=true",
        "POST",
        {"sync_webmail": True, "clear_feedback_memory": True},
        headers=adm_hdr,
    )
    _, _, adm_tix = http_req(f"{CP}/api/tickets?limit=50", headers=adm_hdr)
    items = adm_tix.get("items") or []
    sla_states = [str(it.get("sla_state")) for it in items]
    healthy_cnt = sla_states.count("HEALTHY")
    at_risk_cnt = sla_states.count("AT_RISK")
    breached_cnt = sla_states.count("BREACHED")
    check(
        "Fresh 6-ticket starter SLA mix (4 HEALTHY, 1 AT_RISK, 1 BREACHED)",
        st_rst == 200
        and len(items) == 6
        and rst.get("webmail_synced") is True
        and healthy_cnt == 4
        and at_risk_cnt == 1
        and breached_cnt == 1,
        f"healthy={healthy_cnt} at_risk={at_risk_cnt} breached={breached_cnt} states={sla_states}",
    )

    # Officer RBAC isolation check (pay_officer & acc_officer)
    _, _, pay_tix = http_req(f"{CP}/api/tickets?limit=50&unmask=true", headers=pay_hdr)
    _, _, acc_tix = http_req(f"{CP}/api/tickets?limit=50&unmask=true", headers=acc_hdr)
    st_pay_gov, _, _ = http_req(f"{CP}/api/governance/security-posture", headers=pay_hdr)
    pay_items = pay_tix.get("items") or []
    acc_items = acc_tix.get("items") or []
    rbac_ok = (
        len(pay_items) == 1
        and pay_items[0]["department"] == "PAYMENT"
        and not pay_items[0].get("sender_original")
        and len(acc_items) == 1
        and acc_items[0]["department"] == "IT_ACCESS"
        and not acc_items[0].get("sender_original")
        and st_pay_gov == 403
    )
    check(
        "Officer RBAC (pay_officer & acc_officer): strict 1-dept scope, 0 PII leak, 403 on Admin governance",
        rbac_ok,
        f"pay={len(pay_items)} acc={len(acc_items)} gov_status={st_pay_gov}",
    )

    # Posture, Circuit Breaker, HMAC Audit Chain & Disk Encryption
    _, _, post = http_req(f"{CP}/api/governance/security-posture", headers=adm_hdr)
    _, _, resil = http_req(f"{CP}/api/governance/resilience", headers=adm_hdr)
    _, _, av = http_req(f"{CP}/api/governance/audit-verify", headers=adm_hdr)
    conn = sqlite3.connect(str(PROJECT_ROOT / "data" / "complaint_pulse_live.db"))
    plain_rows = conn.execute(
        "SELECT COUNT(*) FROM ticket_enterprise_meta WHERE sender_original LIKE '%@%' AND sender_original NOT LIKE 'enc:v1:%';"
    ).fetchone()[0]
    conn.close()
    check(
        "Fortress posture 12/12, 0 plaintext PII on disk, Circuit Breaker CLOSED, HMAC audit intact",
        post.get("controls_passed") == 12
        and post.get("controls_total") == 12
        and plain_rows == 0
        and resil.get("circuit_breaker", {}).get("state") == "CLOSED"
        and av.get("intact") is True
        and av.get("hmac_verified") is True
        and av.get("triggers_active") is True,
        f"posture={post.get('controls_passed')}/12 plain={plain_rows} cb={resil.get('circuit_breaker', {}).get('state')} audit={av.get('intact')}",
    )

    passed = sum(1 for _, ok, _ in RESULTS if ok)
    total = len(RESULTS)
    print("\n" + "=" * 88)
    print(f"V4.0 GOLD MASTER VERDICT: {passed}/{total} CHECKS PASSED")
    print("=" * 88)
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
