"""Gate 3 Live TCP Verification — Phase 3: 7-Role RBAC, Anti-IDOR, State Machine, Audited PII & Cross-Portal Sync."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
from typing import Any

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from api.crypto_vault import get_bridge_hmac_secret  # noqa: E402

CP = "http://127.0.0.1:8000"
BRIDGE_SECRET = get_bridge_hmac_secret()

ACCOUNTS = [
    ("triage_admin", "Nexora!Admin2026", None),
    ("acc_officer", "Nexora!Access2026", "IT_ACCESS"),
    ("net_officer", "Nexora!Network2026", "NETWORK"),
    ("app_officer", "Nexora!App2026", "APPLICATION"),
    ("sec_officer", "Nexora!Security2026", "SECURITY"),
    ("pay_officer", "Nexora!Payment2026", "PAYMENT"),
    ("nonit_officer", "Nexora!NonIT2026", "NON_IT"),
]


def req(url: str, method: str = "GET", payload: dict[str, Any] | None = None, headers: dict[str, str] | None = None) -> tuple[int, Any]:
    hdrs = {"Accept": "application/json"}
    raw = None
    if payload is not None:
        raw = json.dumps(payload).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    if headers:
        hdrs.update(headers)
    r = urllib.request.Request(url, data=raw, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(r, timeout=30) as resp:
            raw_r = resp.read().decode("utf-8")
            ct = (resp.headers.get("Content-Type") or "").lower()
            return resp.status, (json.loads(raw_r) if "json" in ct else raw_r)
    except urllib.error.HTTPError as e:
        raw_err = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(raw_err)
        except Exception:
            return e.code, {"detail": raw_err}


def sign_v2(payload: dict[str, Any]) -> dict[str, str]:
    raw = json.dumps(payload).encode("utf-8")
    ts = str(int(time.time()))
    nonce = str(uuid.uuid4())
    sig = hmac.new(BRIDGE_SECRET, f"{ts}.{nonce}.".encode("ascii") + raw, hashlib.sha256).hexdigest()
    return {"X-Nexora-Timestamp": ts, "X-Nexora-Nonce": nonce, "X-Nexora-Signature": sig}


def main() -> int:
    passed = 0
    failed = 0

    def rec(name: str, ok: bool, detail: str = "") -> None:
        nonlocal passed, failed
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
        if ok:
            passed += 1
        else:
            failed += 1

    print("=" * 72)
    print("GATE 3 LIVE TCP VERIFICATION — PHASE 3 7-ROLE RBAC & STATE MACHINE")
    print("=" * 72)

    # 1. Login as ALL 7 accounts -> assert 14400s TTL
    tokens: dict[str, str] = {}
    for uname, pw, dept in ACCOUNTS:
        st, body = req(f"{CP}/api/auth/login", "POST", {"username": uname, "password": pw})
        ok = (
            st == 200
            and body.get("expires_in_seconds") == 14400
            and body.get("officer", {}).get("department") == dept
            and not str(body.get("officer", {}).get("full_name", "")).startswith("OFF-")
        )
        rec(f"Login {uname} (4h TTL, dept={dept or 'ALL'})", ok, f"status={st} ttl={body.get('expires_in_seconds') if isinstance(body, dict) else None}")
        if st == 200:
            tokens[uname] = body["access_token"]

    adm_hdr = {"Authorization": f"Bearer {tokens['triage_admin']}"}
    pay_hdr = {"Authorization": f"Bearer {tokens['pay_officer']}"}
    nit_hdr = {"Authorization": f"Bearer {tokens['nonit_officer']}"}

    # Check Admin governance overview baseline
    _, gov_before = req(f"{CP}/api/governance/overview", headers=adm_hdr)
    blocked_before = int(gov_before["rbac_blocked_24h"])
    rec("Admin Active Role Logins (24H) >= 7", int(gov_before["active_role_logins_24h"]) >= 7, f"logins={gov_before['active_role_logins_24h']}")

    # Seed fresh Payment, Network, Non-IT, and Security Hold tickets for clean testing
    tag = int(time.time())
    p_pay = {"sender": "emp.pay@nexora.example", "subject": f"Gate3 salary delayed {tag}", "body": "My monthly salary credit is delayed and payroll batch is stuck in processing."}
    _, t_pay = req(f"{CP}/api/v1/intake/email", "POST", p_pay, headers=sign_v2(p_pay))
    pay_id = int(t_pay["complaint_id"])

    p_net = {"sender": "emp.net@nexora.example", "subject": f"Gate3 VPN gateway error {tag}", "body": "Corporate AnyConnect VPN throws gateway timeout error 800 for remote staff."}
    _, t_net = req(f"{CP}/api/v1/intake/email", "POST", p_net, headers=sign_v2(p_net))
    net_id = int(t_net["complaint_id"])

    p_nit = {"sender": "emp.nit@nexora.example", "subject": f"Gate3 casual leave {tag}", "body": "Applying for casual leave Monday and Tuesday next week for a family event."}
    _, t_nit = req(f"{CP}/api/v1/intake/email", "POST", p_nit, headers=sign_v2(p_nit))
    nit_id = int(t_nit["complaint_id"])

    p_sec = {"sender": "emp.sec@nexora.example", "subject": f"Gate3 ransomware note {tag}", "body": "My desktop files end in .lockd with READ_ME_TO_RECOVER crypto ransom demand."}
    _, t_sec = req(f"{CP}/api/v1/intake/email", "POST", p_sec, headers=sign_v2(p_sec))
    sec_id = int(t_sec["complaint_id"])

    # 2. Data Minimization & Strict Scoping for pay_officer
    st_pl, pay_list = req(f"{CP}/api/tickets?limit=100", headers=pay_hdr)
    items = pay_list.get("items", []) if isinstance(pay_list, dict) else []
    only_pay = all(it.get("department") == "PAYMENT" for it in items) and len(items) > 0
    zero_raw = all("sender_raw" not in it and "sender_original" not in it for it in items)
    rec("pay_officer GET /api/tickets strictly scoped to PAYMENT & zero sender_raw", st_pl == 200 and only_pay and zero_raw, f"count={len(items)} only_pay={only_pay} zero_raw={zero_raw}")

    # 3. 6 RBAC / Anti-IDOR Probes -> ALL 6 must return 403 & increment RBAC_BLOCKED by 6!
    probes = [
        ("GET ?department=NETWORK", f"{CP}/api/tickets?department=NETWORK", "GET", None),
        ("GET /tickets/<net_id>", f"{CP}/api/tickets/{net_id}", "GET", None),
        ("POST /tickets/<pay_id>/reveal-sender", f"{CP}/api/tickets/{pay_id}/reveal-sender", "POST", {"reason": "probe"}),
        ("DELETE /tickets/<pay_id>", f"{CP}/api/tickets/{pay_id}", "DELETE", None),
        ("GET /governance/overview", f"{CP}/api/governance/overview", "GET", None),
        ("GET /governance/audit-export", f"{CP}/api/governance/audit-export?format=csv", "GET", None),
    ]
    all_403 = True
    for label, url, method, pl in probes:
        ps, _ = req(url, method, pl, headers=pay_hdr)
        ok_p = ps == 403
        if not ok_p:
            all_403 = False
        rec(f"RBAC 403 probe: {label}", ok_p, f"status={ps}")

    _, gov_after = req(f"{CP}/api/governance/overview", headers=adm_hdr)
    delta_blk = int(gov_after["rbac_blocked_24h"]) - blocked_before
    rec("Admin Blocked Access Attempts (RBAC 403) incremented by 6", all_403 and delta_blk >= 6, f"delta={delta_blk}")

    # 4. SOP scoping: Admin gets 24, pay_officer gets 4 PAYMENT SOPs, ?department=NETWORK -> 403
    _, adm_sops = req(f"{CP}/api/sops", headers=adm_hdr)
    _, pay_sops = req(f"{CP}/api/sops", headers=pay_hdr)
    st_sop_403, _ = req(f"{CP}/api/sops?department=NETWORK", headers=pay_hdr)
    rec(
        "SOP RBAC scoping (Admin=24, Officer=4, cross-dept=403)",
        adm_sops.get("count") == 24 and pay_sops.get("count") == 4 and st_sop_403 == 403,
        f"admin={adm_sops.get('count')} pay={pay_sops.get('count')} cross={st_sop_403}",
    )

    # 5. SECURITY_HOLD Universal Lock (BOTH approve-reply and resolve return 422 without security_ack)
    st_sh1, _ = req(f"{CP}/api/tickets/{sec_id}/approve-reply", "POST", {"reply_body": "Investigating this security alert right now.", "security_ack": False}, headers=adm_hdr)
    st_sh2, _ = req(f"{CP}/api/tickets/{sec_id}/resolve", "POST", {"resolution_note": "Attempting resolve without ack.", "security_ack": False}, headers=adm_hdr)
    rec("SECURITY_HOLD lock blocks BOTH approve-reply & resolve (422)", st_sh1 == 422 and st_sh2 == 422, f"approve={st_sh1} resolve={st_sh2}")

    # 6. XSS Firewall -> 400 XSS_PAYLOAD_BLOCKED
    st_xss, b_xss = req(f"{CP}/api/tickets/{pay_id}/approve-reply", "POST", {"reply_body": "Hello <script>alert(1)</script> please check.", "security_ack": False}, headers=pay_hdr)
    rec("XSS firewall blocks <script> payload (400)", st_xss == 400, f"status={st_xss} body={b_xss}")

    # 7. Audited PII Reveal & Audit CSV Export (Admin only)
    st_rev, b_rev = req(f"{CP}/api/tickets/{pay_id}/reveal-sender", "POST", {"reason": "Gate 3 verification"}, headers=adm_hdr)
    rec(
        "Admin audited PII reveal returns raw sender & audited=true",
        st_rev == 200 and b_rev.get("sender_raw") == "emp.pay@nexora.example" and b_rev.get("audited") is True,
        f"status={st_rev} raw={b_rev.get('sender_raw')}",
    )
    st_csv, csv_body = req(f"{CP}/api/governance/audit-export?format=csv", headers=adm_hdr)
    rec("Admin audit CSV export returns 200 valid CSV", st_csv == 200 and "row_hash" in str(csv_body), f"status={st_csv} len={len(str(csv_body))}")

    # 8. Cross-Portal Sync: pay_officer resolves ticket; nonit_officer escalates ticket
    st_res, b_res = req(f"{CP}/api/tickets/{pay_id}/resolve", "POST", {"resolution_note": "Payroll batch re-submitted and salary settled."}, headers=pay_hdr)
    _, adm_chk = req(f"{CP}/api/tickets/{pay_id}", headers=adm_hdr)
    rec(
        "pay_officer resolves ticket -> Admin sees RESOLVED",
        st_res == 200 and adm_chk.get("ticket_status") == "RESOLVED",
        f"res_status={st_res} admin_view={adm_chk.get('ticket_status')}",
    )

    st_esc, _ = req(f"{CP}/api/tickets/{nit_id}/escalate", "POST", {"suggested_department": "PAYMENT", "reason": "Employee actually asking about overtime payroll."}, headers=nit_hdr)
    _, adm_nit = req(f"{CP}/api/tickets/{nit_id}", headers=adm_hdr)
    rec(
        "nonit_officer escalates ticket -> Admin sees ESCALATED + suggested PAYMENT",
        st_esc == 200 and adm_nit.get("ticket_status") == "ESCALATED" and adm_nit.get("suggested_department") == "PAYMENT",
        f"esc_status={st_esc} ticket_status={adm_nit.get('ticket_status')} sugg={adm_nit.get('suggested_department')}",
    )

    # 9. Soft-delete + 410 TICKET_DELETED guard
    st_del, _ = req(f"{CP}/api/tickets/{net_id}", "DELETE", headers=adm_hdr)
    st_mut_del, _ = req(f"{CP}/api/tickets/{net_id}/resolve", "POST", {"resolution_note": "Should fail on deleted ticket."}, headers=adm_hdr)
    rec("Soft-deleted ticket returns 410 TICKET_DELETED on mutation", st_del == 200 and st_mut_del == 410, f"del={st_del} resolve_deleted={st_mut_del}")

    # 10. Audit hash chain verified intact
    st_av, av_b = req(f"{CP}/api/governance/audit-verify", headers=adm_hdr)
    rec("Audit SHA-256 hash chain intact: true", st_av == 200 and av_b.get("intact") is True, f"events={av_b.get('total_events')} intact={av_b.get('intact')}")

    print("=" * 72)
    print(f"GATE 3 SUMMARY: {passed} PASSED | {failed} FAILED")
    print("=" * 72)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
