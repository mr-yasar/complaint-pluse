"""Gate 2 Live TCP Verification — Phase 2 v3_6dept ML Engine, 24 SOPs, Clustering & Spike Burst.

Verifies:
  1. Model artifacts + evaluation_report.json thresholds (Macro F1 >= 0.96, PAYMENT >= 0.96, NON_IT >= 0.96, Adv >= 0.93)
  2. 24 grounded SOP playbooks served live from GET /api/sops
  3. 18 live emails (3 per department) via HMAC-signed POST :8000/api/v1/intake/email:
       - 18/18 exact department routing
       - matching-department SOP ID
       - real non-zero timings_ms
       - real clusters across all 6 departments
  4. 3-email PAYMENT burst triggers active PAYMENT spike in GET /api/spikes/summary
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
CP = "http://127.0.0.1:8000"
BRIDGE_SECRET = (
    os.environ.get("NEXORA_BRIDGE_SECRET", "").strip()
    or "nexora-local-dev-bridge-secret-change-in-prod-2026"
).encode("utf-8")

SOP_PREFIX = {
    "IT_ACCESS": "SOP-ACC-",
    "NETWORK": "SOP-NET-",
    "APPLICATION": "SOP-APP-",
    "SECURITY": "SOP-SEC-",
    "PAYMENT": "SOP-PAY-",
    "NON_IT": "SOP-NONIT-",
}

# 18 unseen live test emails (3 per department)
LIVE_EMAILS: list[tuple[str, str, str, str]] = [
    # IT_ACCESS (3)
    ("IT_ACCESS", "acc1@nexora.example", "Okta MFA token missing after phone switch", "I got a new phone and my Okta authenticator 2FA codes are missing. Please reset MFA enrollment."),
    ("IT_ACCESS", "acc2@nexora.example", "Active Directory login locked out", "My Windows domain Active Directory account is locked out after password expiry. Please unlock."),
    ("IT_ACCESS", "acc3@nexora.example", "Need RBAC access to shared mailbox", "Manager approved granting my account read permission to the Procurement shared mailbox and GitHub repo."),
    # NETWORK (3)
    ("NETWORK", "net1@nexora.example", "AnyConnect VPN gateway timeout error 800", "Remote workers cannot reach corporate VPN; AnyConnect throws IPSec gateway timeout error 800."),
    ("NETWORK", "net2@nexora.example", "Office Wi-Fi 802.1X RADIUS drops", "Corporate Wi-Fi on floor 4 keeps dropping laptops with 802.1X RADIUS authentication failures."),
    ("NETWORK", "net3@nexora.example", "Firewall blocking outbound port 8443", "Build server traffic to partner API on TCP port 8443 is blocked by the perimeter firewall ACL."),
    # APPLICATION (3)
    ("APPLICATION", "app1@nexora.example", "ERP throwing HTTP 502 Bad Gateway", "Our ERP web application is returning HTTP 502 Bad Gateway and 503 unavailable errors since morning."),
    ("APPLICATION", "app2@nexora.example", "Oracle ORA-01017 database error in ETL", "Nightly analytics ETL failed with Oracle database error ORA-01017 and connection pool exhausted."),
    ("APPLICATION", "app3@nexora.example", "Outlook desktop crashes opening Excel", "Microsoft Outlook crashes and closes itself every time I open an Excel attachment."),
    # SECURITY (3)
    ("SECURITY", "sec1@nexora.example", "Files renamed to .lockd ransomware note", "Desktop files end in .lockd with READ_ME_TO_RECOVER crypto ransom demand on the shared drive."),
    ("SECURITY", "sec2@nexora.example", "Suspicious foreign login account takeover", "I got unauthorized MFA prompts and a login alert from a country I have never visited. Account compromised."),
    ("SECURITY", "sec3@nexora.example", "Phishing email clicked and password entered", "I accidentally entered my corporate password on a spoofed phishing link. Please contain immediately."),
    # PAYMENT (3) — cohesive payment gateway burst to trigger live PAYMENT spike!
    ("PAYMENT", "pay1@nexora.example", "Payment gateway HTTP 500 failing card checkout", "Live customer card transactions are failing at the payment gateway with HTTP 500 billing errors and pending refunds."),
    ("PAYMENT", "pay2@nexora.example", "Payment gateway double charged checkout refund pending", "Customer credit card was double charged at the payment gateway during checkout and refund is still pending."),
    ("PAYMENT", "pay3@nexora.example", "Payment gateway checkout webhook settlement failed", "Payment gateway checkout callbacks stopped settling card transactions leaving customer billing orders stuck pending."),
    # NON_IT (3)
    ("NON_IT", "nit1@nexora.example", "Casual leave request for family wedding", "I would like to apply for casual leave Monday and Tuesday next week for my cousin's wedding."),
    ("NON_IT", "nit2@nexora.example", "Broken ergonomic chair near desk", "My office chair armrest snapped and the height lever broke at seat 2B-11. Facilities swap needed."),
    ("NON_IT", "nit3@nexora.example", "Air conditioning AC warm on 3rd floor", "The office air conditioning vent in bay 3C is blowing warm air all afternoon. Please send Facilities."),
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
        with urllib.request.urlopen(r, timeout=45) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw_err = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(raw_err)
        except Exception:
            return e.code, {"detail": raw_err}


def sign_headers(payload: dict[str, Any]) -> dict[str, str]:
    raw = json.dumps(payload).encode("utf-8")
    ts = str(int(time.time()))
    sig = hmac.new(BRIDGE_SECRET, f"{ts}.".encode("ascii") + raw, hashlib.sha256).hexdigest()
    return {"X-Nexora-Timestamp": ts, "X-Nexora-Signature": sig}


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
    print("GATE 2 LIVE TCP VERIFICATION — PHASE 2 v3_6dept ML ENGINE & 24 SOPS")
    print("=" * 72)

    # 1. Verify evaluation_report.json thresholds
    rep_path = ROOT / "results" / "models" / "v3_6dept" / "evaluation_report.json"
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    rec("Held-out Macro F1 >= 0.96", rep["heldout_macro_f1"] >= 0.96, f"{rep['heldout_macro_f1']:.4f}")
    rec("PAYMENT F1 >= 0.96", rep["per_dept_f1_heldout"]["PAYMENT"] >= 0.96, f"{rep['per_dept_f1_heldout']['PAYMENT']:.4f}")
    rec("NON_IT F1 >= 0.96", rep["per_dept_f1_heldout"]["NON_IT"] >= 0.96, f"{rep['per_dept_f1_heldout']['NON_IT']:.4f}")
    rec("Adversarial 60 Accuracy >= 0.93", rep["adversarial_accuracy"] >= 0.93, f"{rep['adversarial_accuracy']:.4f}")

    # 2. Admin login + verify 24 SOP playbooks served live
    _, login_b = req(f"{CP}/api/auth/login", "POST", {"username": "triage_admin", "password": "Nexora!Admin2026"})
    adm_hdr = {"Authorization": f"Bearer {login_b['access_token']}"}

    st_sops, sops_b = req(f"{CP}/api/sops", headers=adm_hdr)
    rec("GET /api/sops serves 24 grounded playbooks", st_sops == 200 and sops_b.get("count") == 24, f"status={st_sops} count={sops_b.get('count')} src={sops_b.get('source')}")

    # 3. 18 Live Emails (3 per department)
    tag = int(time.time())
    dept_ok = 0
    sop_ok = 0
    timing_ok = 0
    seen_clusters_by_dept: dict[str, set[str]] = {}
    for idx, (exp_dept, sender, subj, body) in enumerate(LIVE_EMAILS, start=1):
        payload = {"sender": sender, "subject": f"{subj} [{tag}-{idx}]", "body": body}
        st, res = req(f"{CP}/api/v1/intake/email", "POST", payload, headers=sign_headers(payload))
        got_dept = res.get("routed_to") if isinstance(res, dict) else None
        got_sop = str(res.get("sop_id") or "") if isinstance(res, dict) else ""
        t_ms = res.get("timings_ms") if isinstance(res, dict) else None
        cid_lbl = str(res.get("cluster_id") or "") if isinstance(res, dict) else ""

        d_match = st == 200 and got_dept == exp_dept
        s_match = got_sop.startswith(SOP_PREFIX[exp_dept])
        t_match = isinstance(t_ms, dict) and float(t_ms.get("total_ms", 0)) > 0
        if d_match:
            dept_ok += 1
        if s_match:
            sop_ok += 1
        if t_match:
            timing_ok += 1
        if got_dept and cid_lbl:
            seen_clusters_by_dept.setdefault(got_dept, set()).add(cid_lbl)
        print(f"  [{idx:02d}] exp={exp_dept:11s} got={str(got_dept):11s} prio={res.get('priority')} sop={got_sop:12s} conf={res.get('routing_confidence')} total={t_ms.get('total_ms') if t_ms else -1}ms")

    rec("18/18 live emails routed to exact department", dept_ok == 18, f"{dept_ok}/18")
    rec("18/18 matched department SOP ID", sop_ok == 18, f"{sop_ok}/18")
    rec("18/18 returned real non-zero timings_ms", timing_ok == 18, f"{timing_ok}/18")
    rec("Real clusters formed across all 6 departments", len(seen_clusters_by_dept) == 6, f"depts={sorted(seen_clusters_by_dept.keys())}")

    # 4. Verify active PAYMENT spike alert triggered by the 3-email burst
    st_sp, sp_b = req(f"{CP}/api/spikes/summary", headers=adm_hdr)
    active_spikes = sp_b.get("active_spikes", []) if isinstance(sp_b, dict) else []
    pay_spike = any(str(s.get("department")) == "PAYMENT" for s in active_spikes)
    rec("3-email PAYMENT burst triggered active PAYMENT spike alert", st_sp == 200 and pay_spike, f"active_spikes={len(active_spikes)} payment_spike={pay_spike}")

    print("=" * 72)
    print("6x6 ADVERSARIAL CONFUSION MATRIX:")
    depts = rep["departments"]
    for d, row in zip(depts, rep["confusion_matrix_adversarial"]):
        print(f"  {d:12s} {row}")
    print("=" * 72)
    print(f"GATE 2 SUMMARY: {passed} PASSED | {failed} FAILED")
    print("=" * 72)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
