"""V3.7 GATE 3 — Audited Admin PII Toggle, 3-Officer Zero-Leak, SLA/KPI Reconciliation,
Dual-Audience Anti-Jargon Reply Sanitizer & Live Bundle/HTML Sanity Verification.

Runs strictly over live TCP sockets: http://127.0.0.1:8000 & http://127.0.0.1:8080.
"""

from __future__ import annotations

import json
import re
import sys
import time
import urllib.error
import urllib.request
from typing import Any

CP = "http://127.0.0.1:8000"
WM = "http://127.0.0.1:8080"

VALID_SLA_STATES = {"HEALTHY", "AT_RISK", "BREACHED", "MET", "HELD"}
BANNED_FORBIDDEN_KEYS = {"sender_raw", "sender_original", "sender_display_unmasked"}


def http_req(
    url: str,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, Any]:
    hdrs = {"Accept": "application/json, text/html, */*"}
    raw = None
    if payload is not None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=raw, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            txt = resp.read().decode("utf-8", errors="replace")
            ct = resp.headers.get("Content-Type", "")
            if "json" in ct:
                return resp.status, json.loads(txt)
            try:
                return resp.status, json.loads(txt)
            except Exception:
                return resp.status, txt
    except urllib.error.HTTPError as e:
        txt = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(txt)
        except Exception:
            return e.code, txt


def login(username: str, password: str) -> str:
    st, data = http_req(
        f"{CP}/api/v1/auth/login",
        "POST",
        {"username": username, "password": password},
    )
    assert st == 200, f"Login failed for {username}: {st} {data}"
    return str(data["access_token"])


def _find_forbidden_keys_or_emails(obj: Any, real_emails: set[str], path: str = "$") -> list[str]:
    hits: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in BANNED_FORBIDDEN_KEYS:
                hits.append(f"forbidden_key:{path}.{k}")
            hits.extend(_find_forbidden_keys_or_emails(v, real_emails, f"{path}.{k}"))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            hits.extend(_find_forbidden_keys_or_emails(item, real_emails, f"{path}[{idx}]"))
    elif isinstance(obj, str):
        low = obj.lower()
        for em in real_emails:
            if em and em in low:
                hits.append(f"real_email_leak:{path}:{em}")
    return hits


def main() -> int:
    passed = 0
    total = 0

    def check(name: str, ok: bool, detail: str = "") -> None:
        nonlocal passed, total
        total += 1
        if ok:
            passed += 1
            print(f"  [PASS] {name}" + (f" ({detail})" if detail else ""))
        else:
            print(f"  [FAIL] {name}" + (f" -> {detail}" if detail else ""))

    print("=" * 82)
    print("V3.7 GATE 3 — LIVE TCP UX, PII ZERO-LEAK, SLA/KPI, DUAL-AUDIENCE & BUNDLE PROOF")
    print("=" * 82)

    admin_hdr = {"Authorization": f"Bearer {login('triage_admin', 'Nexora!Admin2026')}"}

    # Ensure at least one known real sender exists in IT_ACCESS/PAYMENT/NON_IT
    run_id = str(int(time.time()))
    seed_email = f"arjun.sharma@nexora.example"
    st_wm, wm_res = http_req(
        f"{WM}/api/mail/send",
        "POST",
        {
            "sender": seed_email,
            "subject": f"Okta MFA reset needed for new phone {run_id}",
            "body": "Hi team, I got a new phone today and my Okta MFA authenticator codes stopped working. Please reset my MFA.",
        },
    )
    check("Seed IT_ACCESS ticket via NexoraMail :8080", st_wm in (200, 201), f"status={st_wm}")
    it_ticket_code = str(wm_res.get("ticket_id") or "")
    it_complaint_id = int(wm_res.get("complaint_id") or 0)

    # ------------------------------------------------------------------
    # CHECK 1: Admin PII Toggle & 3-Officer Zero-Leak
    # ------------------------------------------------------------------
    print("\n[CHECK 1] Admin Audited PII Toggle & 3-Officer Zero-Leak")
    st, masked_q = http_req(f"{CP}/api/tickets", headers=admin_hdr)
    check("Admin default GET /api/tickets -> 200", st == 200)
    check(
        "Admin default response is masked (unmasked=False)",
        masked_q.get("unmasked") is False
        and all("sender_display_unmasked" not in it for it in masked_q.get("items", [])),
    )

    st, unmasked_q = http_req(
        f"{CP}/api/tickets?unmask=true&manual_toggle=true", headers=admin_hdr
    )
    check("Admin unmask=true&manual_toggle=true -> 200", st == 200)
    real_emails: set[str] = {seed_email.lower()}
    unmasked_items = unmasked_q.get("items", [])
    for it in unmasked_items:
        raw_val = it.get("sender_display_unmasked")
        if isinstance(raw_val, str) and "@" in raw_val:
            real_emails.add(raw_val.lower())
    check(
        "Admin unmasked returns real unmasked senders",
        unmasked_q.get("unmasked") is True
        and any(it.get("sender_display_unmasked") == seed_email for it in unmasked_items),
        f"discovered_real_emails={len(real_emails)}",
    )

    st, audit_ev = http_req(f"{CP}/api/governance/audit-events?limit=30", headers=admin_hdr)
    ev_items = audit_ev.get("items", []) if isinstance(audit_ev, dict) else []
    check(
        "PII_QUEUE_UNMASKED recorded in audit_events",
        st == 200 and any(e.get("event_type") == "PII_QUEUE_UNMASKED" for e in ev_items),
    )

    st, audit_ver = http_req(f"{CP}/api/governance/audit-verify", headers=admin_hdr)
    check(
        "Hash-chained audit log intact after PII toggle",
        st == 200 and audit_ver.get("intact") is True,
        f"intact={audit_ver.get('intact')}",
    )

    for officer_user, officer_pw in [
        ("acc_officer", "Nexora!Access2026"),
        ("pay_officer", "Nexora!Payment2026"),
        ("nonit_officer", "Nexora!NonIT2026"),
    ]:
        off_hdr = {"Authorization": f"Bearer {login(officer_user, officer_pw)}"}
        st_o, o_q = http_req(
            f"{CP}/api/tickets?unmask=true&manual_toggle=true", headers=off_hdr
        )
        leaks = _find_forbidden_keys_or_emails(o_q, real_emails)
        check(
            f"Officer {officer_user} unmask attempt yields ZERO PII leak",
            st_o == 200 and o_q.get("unmasked") is False and len(leaks) == 0,
            f"leaks={leaks[:3]}" if leaks else f"items={len(o_q.get('items', []))}",
        )

    # ------------------------------------------------------------------
    # CHECK 2: KPI Reconciliation & Live SLA Fields
    # ------------------------------------------------------------------
    print("\n[CHECK 2] KPI Reconciliation & Live SLA Engine")
    st_ood, _ = http_req(
        f"{WM}/api/mail/send",
        "POST",
        {"sender": "random.user@nexora.example", "subject": "god", "body": "god"},
    )
    check("Send OOD probe ('god') via :8080", st_ood in (200, 201), f"status={st_ood}")

    st_q, q_all = http_req(f"{CP}/api/tickets?limit=250", headers=admin_hdr)
    items = q_all.get("items", []) if isinstance(q_all, dict) else []
    total_all = int(q_all.get("total_all", -1))
    total_routed = int(q_all.get("total_routed", -1))
    total_quarantined = int(q_all.get("total_quarantined", -1))
    dept_counts = q_all.get("dept_counts", {})
    dept_sum = sum(int(v) for v in dept_counts.values()) if isinstance(dept_counts, dict) else -1
    check(
        "total_all == total_routed + total_quarantined == len(items)",
        st_q == 200 and total_all == total_routed + total_quarantined == len(items),
        f"total_all={total_all}, routed={total_routed}, quarantined={total_quarantined}, items={len(items)}",
    )
    check(
        "sum(dept_counts.values()) == total_all",
        dept_sum == total_all,
        f"dept_sum={dept_sum}, total_all={total_all}, counts={dept_counts}",
    )
    bad_sla = [
        it.get("ticket_code")
        for it in items
        if not it.get("sla_target_minutes")
        or not it.get("sla_due_at")
        or it.get("sla_state") not in VALID_SLA_STATES
    ]
    check(
        "Every ticket has valid SLA target/due/state",
        len(items) > 0 and len(bad_sla) == 0,
        f"bad={bad_sla[:3]}" if bad_sla else f"verified={len(items)}",
    )

    # ------------------------------------------------------------------
    # CHECK 3: Dual-Audience Reply & Anti-Jargon Sanitizer
    # ------------------------------------------------------------------
    print("\n[CHECK 3] Dual-Audience Employee Reply & Anti-Jargon Sanitizer")
    if not it_complaint_id:
        for it in items:
            if it.get("ticket_code") == it_ticket_code:
                it_complaint_id = int(it["complaint_id"])
                break
    st_det, det = http_req(f"{CP}/api/tickets/{it_complaint_id}", headers=admin_hdr)
    runbook = det.get("internal_sop_runbook") if isinstance(det, dict) else None
    guidance = det.get("employee_guidance") if isinstance(det, dict) else None
    check(
        "GET /api/tickets/{id} has internal_sop_runbook + employee_guidance",
        st_det == 200
        and isinstance(runbook, dict)
        and isinstance(guidance, dict)
        and bool(guidance.get("what_we_are_doing"))
        and bool(guidance.get("employee_next_steps"))
        and bool(guidance.get("expected_sla_text")),
        f"ticket={it_ticket_code} (id={it_complaint_id})",
    )
    check(
        "internal_sop_runbook preserves grounded [CIT:] citations",
        isinstance(runbook, dict)
        and any("[CIT:" in str(c) or "SOP-" in str(c) for c in (runbook.get("citations") or [])),
        f"citations={(runbook or {}).get('citations', [])[:2]}",
    )

    injected_reply = (
        "Thank you for contacting IT. [CIT: SOP-ACC-01#1.1] "
        "Please verify HR directory photo match before approving and sending your MFA reset token."
    )
    st_ap, ap_res = http_req(
        f"{CP}/api/tickets/{it_complaint_id}/approve-reply",
        "POST",
        {"reply_body": injected_reply, "security_ack": True},
        headers=admin_hdr,
    )
    check("approve-reply with injected jargon succeeds", st_ap == 200, f"status={st_ap}")

    time.sleep(0.5)
    st_in, inbox = http_req(f"{WM}/api/mail/inbox")
    msgs = inbox.get("items", inbox.get("messages", inbox)) if isinstance(inbox, dict) else inbox
    matched = [
        m for m in (msgs if isinstance(msgs, list) else [])
        if str(m.get("ticket_id", "")) == it_ticket_code or it_ticket_code in str(m.get("subject", ""))
    ]
    check("Delivered reply appears in NexoraMail :8080 inbox", st_in == 200 and len(matched) > 0, f"matches={len(matched)}")
    if matched:
        m = matched[0]
        body_txt = str(m.get("body") or m.get("reply_body") or "")
        meta = m.get("meta") if isinstance(m.get("meta"), dict) else {}
        combined = body_txt + " " + json.dumps(meta, ensure_ascii=False)
        low_comb = combined.lower()
        check(
            "Delivered reply personalized with 'Hi Arjun,'",
            "hi arjun," in body_txt.lower(),
            f"snippet={body_txt[:80]!r}",
        )
        check(
            "Delivered reply contains structured guidance & SLA",
            ("what we are doing" in low_comb or bool(meta.get("what_we_are_doing")))
            and ("what you need to do" in low_comb or bool(meta.get("employee_next_steps")))
            and bool(meta.get("expected_sla_text") or re.search(r"within\s+\d+\s*(min|hour)", low_comb)),
            f"meta_keys={sorted(meta.keys())[:6]}",
        )
        check(
            "Anti-jargon sanitizer stripped [CIT:], 'before approving and sending', 'HR directory photo match'",
            "[cit:" not in low_comb
            and "before approving and sending" not in low_comb
            and "hr directory photo match" not in low_comb,
            f"body_len={len(body_txt)}",
        )
    else:
        for nm in (
            "Delivered reply personalized with 'Hi Arjun,'",
            "Delivered reply contains structured guidance & SLA",
            "Anti-jargon sanitizer stripped [CIT:], 'before approving and sending', 'HR directory photo match'",
        ):
            check(nm, False, "no inbox message found")

    st_det2, det2 = http_req(f"{CP}/api/tickets/{it_complaint_id}", headers=admin_hdr)
    rb2 = det2.get("internal_sop_runbook") if isinstance(det2, dict) else {}
    check(
        "Officer ticket detail STILL preserves internal_sop_runbook after reply",
        st_det2 == 200
        and isinstance(rb2, dict)
        and any("[CIT:" in str(c) or "SOP-" in str(c) for c in (rb2.get("citations") or [])),
    )

    # ------------------------------------------------------------------
    # CHECK 4: Live Bundle & HTML Sanity
    # ------------------------------------------------------------------
    print("\n[CHECK 4] Live Served Bundle (:8000) & NexoraMail HTML (:8080)")
    st_h8, html_8000 = http_req(f"{CP}/")
    assets = re.findall(r'/(assets/[^"\'>\s]+\.(?:js|css))', str(html_8000))
    bundle_text = str(html_8000)
    for rel in assets:
        st_a, a_txt = http_req(f"{CP}/{rel}")
        if st_a == 200:
            bundle_text += "\n" + str(a_txt)
    check(
        ":8000 bundle contains v3.7, rowArrivePulse, prefers-reduced-motion, Ctrl+K, Employee Preview",
        st_h8 == 200
        and all(
            tok in bundle_text
            for tok in ("v3.7", "rowArrivePulse", "prefers-reduced-motion", "Ctrl+K", "Employee Preview")
        ),
        f"assets={assets}",
    )
    stale_hits = [
        tok for tok in ("v2.1 • 6 Dept", "OFF-ADM", "WAL • OFFLINE") if tok in bundle_text
    ]
    check(
        ":8000 served bundle has ZERO stale branding",
        len(stale_hits) == 0,
        f"stale={stale_hits}",
    )

    st_h80, html_8080 = http_req(f"{WM}/")
    wm_tokens = ("height: 100vh", "white-space: nowrap", "Edit &amp; Resend", "Support Team Review", "timeline", "drawerIn")
    missing_wm = [tok for tok in wm_tokens if tok not in str(html_8080)]
    check(
        ":8080 HTML contains sticky sidebar, nowrap pills, Edit & Resend, stepper, timeline, drawerIn",
        st_h80 == 200 and len(missing_wm) == 0,
        f"missing={missing_wm}",
    )

    print("\n" + "=" * 82)
    print(f"V3.7 GATE 3 RESULT: {passed}/{total} checks passed")
    print("=" * 82)
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
