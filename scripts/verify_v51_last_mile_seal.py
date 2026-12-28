"""v5.1 Last-Mile Gold-Master Seal Suite (L1–L8)."""

from __future__ import annotations

import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent.parent
CP_BASE = "http://127.0.0.1:8000"
WM_BASE = "http://127.0.0.1:8080"

OFFICERS = [
    ("acc_officer", "Nexora!Access2026", "IT_ACCESS"),
    ("net_officer", "Nexora!Network2026", "NETWORK"),
    ("app_officer", "Nexora!App2026", "APPLICATION"),
    ("sec_officer", "Nexora!Security2026", "SECURITY"),
    ("pay_officer", "Nexora!Payment2026", "PAYMENT"),
    ("nonit_officer", "Nexora!NonIT2026", "NON_IT"),
]


def _login(c: httpx.Client, u: str, p: str) -> str:
    r = c.post(f"{CP_BASE}/api/v1/auth/login", json={"username": u, "password": p})
    assert r.status_code == 200, f"Login failed {u}: {r.status_code} {r.text[:160]}"
    return r.json()["access_token"]


def _has_bad_float(obj: Any) -> bool:
    if isinstance(obj, float):
        return math.isnan(obj) or math.isinf(obj)
    if isinstance(obj, dict):
        return any(_has_bad_float(v) for v in obj.values())
    if isinstance(obj, list):
        return any(_has_bad_float(v) for v in obj)
    return False


def _has_raw_email(obj: Any) -> list[str]:
    hits: list[str] = []
    if isinstance(obj, str):
        for m in re.findall(r"[A-Za-z0-9._%+*-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", obj):
            if "*" not in m and "[EMAIL" not in m and "masked" not in m.lower():
                hits.append(m)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if k in ("sender_masked", "username", "actor_name"):
                continue
            hits.extend(_has_raw_email(v))
    elif isinstance(obj, list):
        for v in obj:
            hits.extend(_has_raw_email(v))
    return hits


def _run_node_live_jsdom(live_html: str) -> tuple[bool, str]:
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as tf:
        tf.write(live_html)
        html_path = Path(tf.name)
    js_script = r"""
const fs = require('fs');
const vm = require('vm');
const path = require('path');
const { JSDOM } = require(path.join(process.cwd(), 'frontend', 'node_modules', 'jsdom'));
const html = fs.readFileSync(process.argv[1], 'utf-8');
const scriptMatch = html.match(/<script[^>]*>([\s\S]*?)<\/script>/i);
if (!scriptMatch) throw new Error('missing <script> block');
new vm.Script(scriptMatch[1], { filename: 'live_8080.js' });
const htmlActs = new Set([...html.matchAll(/data-action=["']([^"']+)["']/g)].map(m => m[1]));
const jsActs = new Set([...scriptMatch[1].matchAll(/act\s*===\s*["']([^"']+)["']/g)].map(m => m[1]));
if (scriptMatch[1].includes('dataset.action === "close-thread-bg"')) jsActs.add('close-thread-bg');
const missingHandlers = [...htmlActs].filter(a => !jsActs.has(a));
const deadHandlers = [...jsActs].filter(a => !htmlActs.has(a));
if (missingHandlers.length || deadHandlers.length) {
  throw new Error('bijection failed missing=' + JSON.stringify(missingHandlers) + ' dead=' + JSON.stringify(deadHandlers));
}
const errors = [];
const called = [];
const dom = new JSDOM(html, {
  url: 'http://127.0.0.1:8080/',
  runScripts: 'dangerously',
  beforeParse(win) {
    win.addEventListener('error', (e) => errors.push(String(e.error || e.message)));
    win.setInterval = () => 0;
    win.fetch = async (url, init) => {
      called.push(String(url));
      if (String(url).includes('/api/health')) return new Response(JSON.stringify({ connected: true }), { status: 200 });
      if (String(url).includes('/api/mail/sent')) return new Response(JSON.stringify({ items: [{ ticket_id: '#CP-1', routed_department: 'NETWORK', department_label: 'Network', priority: 'P2', subject: 'VPN', status: 'HELD FOR REVIEW', sent_at: '2026-12-28T06:00:00Z' }] }), { status: 200 });
      if (String(url).includes('/api/mail/inbox')) return new Response(JSON.stringify({ unread_count: 1, items: [{ id: 1, ticket_id: '#CP-2', from_department: 'PAYMENT', department_label: 'Payment', officer_name: 'Pay', subject: 'Done', reply_body: 'Fixed', status: 'RESOLVED', is_read: false, received_at: '2026-12-28T06:00:00Z' }] }), { status: 200 });
      if (String(url).includes('/api/mail/thread/')) return new Response(JSON.stringify({ sent: { ticket_id: '#CP-1', sender_name: 'A', sender_email: 'a@nexora.example', routed_department: 'UNASSIGNED', department_label: 'Unassigned', status: 'HELD FOR REVIEW', subject: 'VPN', body: 'Need help', sent_at: '2026-12-28T06:00:00Z' }, replies: [{ status: 'RESOLVED', officer_name: 'Pay', department_label: 'Payment', reply_body: 'Fixed', received_at: '2026-12-28T06:05:00Z' }] }), { status: 200 });
      if (String(url).includes('/api/mail/preflight')) return new Response(JSON.stringify({ mode: 'ACTIVE_OUTAGE', deflect_token: 'tok-live', headline: 'VPN degraded & investigating' }), { status: 200 });
      return new Response(JSON.stringify({ ok: true, ticket_id: '#CP-9', department: 'NETWORK', department_label: 'Network', priority: 'P2', timings_ms: { total_ms: 8.1 } }), { status: 200 });
    };
  },
});
(async () => {
  const doc = dom.window.document;
  const wait = () => new Promise(r => setTimeout(r, 20));
  doc.querySelector('#nav-sent span').dispatchEvent(new dom.window.MouseEvent('click', { bubbles: true })); await wait();
  doc.querySelector('[data-action="load-sent"]').dispatchEvent(new dom.window.MouseEvent('click', { bubbles: true })); await wait();
  doc.querySelector('[data-action="open-thread"]').dispatchEvent(new dom.window.MouseEvent('click', { bubbles: true })); await wait();
  doc.querySelector('[data-action="edit-resend"]').dispatchEvent(new dom.window.MouseEvent('click', { bubbles: true })); await wait();
  doc.querySelector('[data-action="load-preset"]').dispatchEvent(new dom.window.MouseEvent('click', { bubbles: true }));
  await dom.window.runPreflightCheck();
  const txt = doc.getElementById('preflightPanel').textContent || '';
  if (!txt.includes('VPN degraded & investigating') || txt.includes('&amp;')) throw new Error('preflight escaping bug: ' + txt);
  doc.querySelector('[data-action="clear-compose"]').dispatchEvent(new dom.window.MouseEvent('click', { bubbles: true }));
  doc.querySelector('#nav-inbox span').dispatchEvent(new dom.window.MouseEvent('click', { bubbles: true })); await wait();
  doc.querySelector('[data-action="load-inbox"]').dispatchEvent(new dom.window.MouseEvent('click', { bubbles: true })); await wait();
  doc.querySelector('[data-action="mark-read"]').dispatchEvent(new dom.window.MouseEvent('click', { bubbles: true })); await wait();
  doc.querySelector('[data-action="send-followup"]').dispatchEvent(new dom.window.MouseEvent('click', { bubbles: true })); await wait();
  doc.querySelector('[data-action="load-preset"]').dispatchEvent(new dom.window.MouseEvent('click', { bubbles: true }));
  doc.querySelector('[data-action="send-mail"]').dispatchEvent(new dom.window.MouseEvent('click', { bubbles: true })); await wait();
  if (errors.length) throw new Error('js errors: ' + JSON.stringify(errors));
  console.log('LIVE_JSDOM_OK unique_actions=' + htmlActs.size + ' js_errors=0 fetch_calls=' + called.length);
  dom.window.close();
})().catch(err => { console.error(err); process.exit(1); });
"""
    try:
        proc = subprocess.run(
            ["node", "-e", js_script, str(html_path)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=30,
        )
        out = (proc.stdout + proc.stderr).strip().splitlines()
        return proc.returncode == 0, (out[-1] if out else f"rc={proc.returncode}")
    finally:
        html_path.unlink(missing_ok=True)


def main() -> int:
    results: list[tuple[str, bool, str]] = []

    def rec(name: str, ok: bool, detail: str) -> None:
        results.append((name, ok, detail))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)

    with httpx.Client(timeout=30.0) as c:
        # L1: :8080 JS syntax + 0 inline on*= + strict CSP + unique CSPRNG nonces
        r1 = c.get(f"{WM_BASE}/")
        r2 = c.get(f"{WM_BASE}/")
        csp1 = r1.headers.get("content-security-policy", "")
        csp2 = r2.headers.get("content-security-policy", "")
        n1 = re.search(r"'nonce-([^']+)'", csp1)
        n2 = re.search(r"'nonce-([^']+)'", csp2)
        inline_on = re.findall(r'\bon(click|change|submit|input|keydown|keyup|mouseover|onerror|onload)\s*=', r1.text, re.I)
        l1_ok = (
            r1.status_code == 200
            and not inline_on
            and "script-src-attr 'none'" in csp1
            and bool(n1 and n2 and n1.group(1) != n2.group(1))
        )
        rec(
            "L1_8080_STRICT_CSP_UNIQUE_NONCE",
            l1_ok,
            f"status={r1.status_code} inline_on={len(inline_on)} unique_nonce={bool(n1 and n2 and n1.group(1) != n2.group(1))}",
        )

        # L2: Live JSDOM bijective data-action + nested span closest() + preflight escaping proof
        l2_ok, l2_detail = _run_node_live_jsdom(r1.text)
        rec("L2_8080_BIJECTIVE_LIVE_JSDOM", l2_ok, l2_detail)

        # L3: Post-stress reset-clean-starter determinism (burst + 3 consecutive resets)
        adm_tok = _login(c, "triage_admin", "Nexora!Admin2026")
        adm_h = {"Authorization": f"Bearer {adm_tok}"}
        for _ in range(15):
            c.get(f"{CP_BASE}/health")
        reset_res = []
        for _ in range(3):
            rr = c.post(
                f"{CP_BASE}/api/ingestion/reset-clean-starter?sync_webmail=true&clear_feedback_memory=true",
                headers=adm_h,
            )
            j = rr.json() if rr.status_code == 200 else {}
            reset_res.append((rr.status_code, j.get("ticket_count"), j.get("webmail_synced")))
        av = c.get(f"{CP_BASE}/api/governance/audit-verify", headers=adm_h).json()
        l3_ok = all(st == 200 and cnt == 6 and wm is True for st, cnt, wm in reset_res) and bool(av.get("intact"))
        rec("L3_RESET_DETERMINISM_3X", l3_ok, f"resets={reset_res} audit_intact={av.get('intact')}")

        # L4: Admin zero-noise navigation matrix
        adm_routes = [
            "/api/tickets",
            "/api/spikes/summary",
            "/api/clusters/map",
            "/api/governance/conformal-health?window=100",
            "/api/governance/deflection-analytics",
            "/api/governance/split-groups",
            "/api/governance/emerging-outages",
            "/api/governance/audit-verify",
            "/api/health/ready",
        ]
        adm_bad = []
        adm_pii = []
        for rt in adm_routes:
            rr = c.get(f"{CP_BASE}{rt}", headers=adm_h)
            if rr.status_code != 200:
                adm_bad.append((rt, rr.status_code))
                continue
            body = rr.json()
            if _has_bad_float(body):
                adm_bad.append((rt, "NaN/Inf"))
            if "audit-verify" not in rt:
                adm_pii.extend([(rt, h) for h in _has_raw_email(body)])
        rec("L4_ADMIN_ZERO_NOISE_MATRIX", (not adm_bad and not adm_pii), f"routes={len(adm_routes)} bad={adm_bad} pii={adm_pii}")

        # L5: 6-Officer zero-noise navigation matrix + strict dept isolation + 0 PII
        off_issues = []
        for uname, pw, dept in OFFICERS:
            try:
                tok = _login(c, uname, pw)
            except AssertionError as exc:
                off_issues.append((uname, str(exc)))
                continue
            oh = {"Authorization": f"Bearer {tok}"}
            tq = c.get(f"{CP_BASE}/api/tickets", headers=oh)
            sp = c.get(f"{CP_BASE}/api/spikes/summary", headers=oh)
            cm = c.get(f"{CP_BASE}/api/clusters/map", headers=oh)
            if (tq.status_code, sp.status_code, cm.status_code) != (200, 200, 200):
                off_issues.append((uname, "codes", tq.status_code, sp.status_code, cm.status_code))
                continue
            items = tq.json().get("items") or []
            dots = cm.json().get("dots") or []
            if any(it.get("department") != dept for it in items):
                off_issues.append((uname, "cross_dept_ticket"))
            if any(dt.get("department") != dept for dt in dots):
                off_issues.append((uname, "cross_dept_dot"))
            if _has_raw_email(tq.json()) or _has_raw_email(sp.json()) or _has_raw_email(cm.json()):
                off_issues.append((uname, "raw_pii_leak"))
            if items:
                cid = items[0]["complaint_id"]
                td = c.get(f"{CP_BASE}/api/v1/tickets/{cid}", headers=oh)
                tm = c.get(f"{CP_BASE}/api/tickets/{cid}", headers=oh)
                if td.status_code != 200 or tm.status_code != 200:
                    off_issues.append((uname, "detail_codes", td.status_code, tm.status_code))
                if _has_raw_email(td.json()) or _has_raw_email(tm.json()):
                    off_issues.append((uname, "detail_pii_leak"))
        rec("L5_6OFFICER_ZERO_NOISE_MATRIX", not off_issues, f"officers={len(OFFICERS)} issues={off_issues}")

        # L6: Static frontend audit — governance API callers guarded by isAdmin
        gov_files = []
        for p in sorted((ROOT / "frontend" / "src").rglob("*.tsx")):
            if "__tests__" in str(p):
                continue
            txt = p.read_text(encoding="utf-8")
            if re.search(r"apiClient\.(getGovernance|getEmergingOutages|getFeedbackMemory|getSecurityPosture|getConformalHealth|verifyAuditChain|getOutboundDlq|getAuditEvents)", txt):
                gov_files.append((p.name, "isAdmin" in txt))
        unguarded = [n for n, ok in gov_files if not ok]
        rec("L6_FRONTEND_ADMIN_GUARD_AUDIT", (bool(gov_files) and not unguarded), f"files={gov_files}")

        # L7: Live 3-minute Viva demo dry-run (1. compound split -> 2. XAI/Mondrian -> 3. map ETag/304 -> 4. clean reset)
        split_r = c.post(
            f"{CP_BASE}/api/v1/intake/email",
            headers=adm_h,
            json={
                "sender": "viva.demo@nexora.example",
                "subject": "VPN down and salary not credited",
                "body": "My corporate VPN is failing with gateway timeout error 800. Separately, my April salary was not credited into my bank account.",
            },
        )
        sj = split_r.json() if split_r.status_code == 200 else {}
        is_split = bool(sj.get("is_split"))
        children = sj.get("children") or []
        cid_demo = int(
            sj.get("complaint_id")
            or (children[0].get("complaint_id") if children else 0)
            or 0
        )
        xai_ok = False
        if cid_demo > 0:
            meta_r = c.get(f"{CP_BASE}/api/tickets/{cid_demo}", headers=adm_h)
            xai = (meta_r.json() if meta_r.status_code == 200 else {}).get("xai_conformal") or {}
            xai_ok = bool(xai.get("conformal") and xai.get("shapley"))
        m1 = c.get(f"{CP_BASE}/api/clusters/map", headers=adm_h)
        etag = m1.headers.get("etag")
        m304 = c.get(f"{CP_BASE}/api/clusters/map", headers={**adm_h, "If-None-Match": etag}) if etag else None
        rr_end = c.post(
            f"{CP_BASE}/api/ingestion/reset-clean-starter?sync_webmail=true&clear_feedback_memory=true",
            headers=adm_h,
        )
        end_j = rr_end.json() if rr_end.status_code == 200 else {}
        l7_ok = (
            split_r.status_code == 200
            and is_split
            and xai_ok
            and m1.status_code == 200
            and m304 is not None
            and m304.status_code == 304
            and rr_end.status_code == 200
            and end_j.get("ticket_count") == 6
            and end_j.get("webmail_synced") is True
        )
        rec(
            "L7_LIVE_VIVA_DRY_RUN",
            l7_ok,
            f"split={is_split} xai={xai_ok} etag304={m304.status_code if m304 else None} reset={end_j.get('ticket_count')}/{end_j.get('webmail_synced')}",
        )

        # L8: Zero-Torch ONNX check + frozen zone git diff empty
        p_torch = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                "import sys; from api.ml_v3.onnx_embedder import OnnxMiniLMEmbedder; "
                "e=OnnxMiniLMEmbedder(); _=e.encode(['vpn down']); "
                "print('TORCH=' + str('torch' in sys.modules))",
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=60,
        )
        zero_torch = p_torch.returncode == 0 and "TORCH=False" in p_torch.stdout
        p_git = subprocess.run(
            ["git", "diff", "--name-only", "v4.1-viva-proof..HEAD", "--", "core/", "core/v2/", "data/locked_test/"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=15,
        )
        frozen_empty = p_git.returncode == 0 and not p_git.stdout.strip()
        rec("L8_ZERO_TORCH_AND_FROZEN_LOCK", (zero_torch and frozen_empty), f"zero_torch={zero_torch} frozen_empty={frozen_empty}")

    passed = sum(1 for _, ok, _ in results if ok)
    print(f"\nSUMMARY: {passed}/{len(results)} v5.1 Last-Mile Gold-Master Proofs PASSED", flush=True)
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
