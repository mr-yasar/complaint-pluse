"""v5.0 Phase 4 — 8-Contract Production SaaS Verification Suite (C1–C8).

Validates every invariant against real SQLite, real ONNX INT8, real live TCP FastAPI,
real Alembic RLS migration SQL, real ZoneInfo IST business-hours SLA, and real HMAC CSAT:
  C1: RFC 5322 Threading + Idempotent Dedup + Reopen + Anti-Hijack Sender Verification
  C2: Email Auth Boost (Authentication-Results: spf=fail; dkim=fail; dmarc=fail)
  C3: Transactional Outbox + Exponential Backoff + Poison-Pill DLQ Isolation
  C4: Multi-Tenant Isolation + Postgres FORCE RLS Migration Audit + SET LOCAL check
  C5: Zero-URL-JWT SSE (`?token=<jwt>` -> 401; single-use ticket connects & rejects replay)
  C6: Zero-Retrain Dynamic Dept (`FACILITIES_HVAC` routes AC leak immediately via ONNX)
  C7: IST Business-Hours & Holiday SLA Math (Fri 17:30 + 120m + Mon holiday -> Tue 10:30 IST)
  C8: Single-Use CSAT (200 once, 409 replay, 403 tampered) + Envelope Encryption Vault check
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.adapters.email.base import InboundEmail, parse_authentication_results
from api.adapters.email.threading import ensure_threading_tables, process_inbound_with_threading
from api.csat import mint_csat_token
from api.repositories.base import TenantEnvelopeVault
from api.repositories.sqlite_repo import ensure_saas_sqlite_tables
from api.sla_calendar import BusinessCalendar, add_business_minutes, elapsed_business_minutes
from api.sse import StreamPrincipal, get_sse_broker
from api.worker import enqueue_outbox_event, relay_outbox_batch_sqlite

CP = "http://127.0.0.1:8000"


def http_raw(
    url: str,
    method: str = "GET",
    body: dict[str, Any] | None = None,
    token: str | None = None,
    headers_extra: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], str]:
    hdrs: dict[str, str] = {"Accept": "application/json"}
    data: bytes | None = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    if token:
        hdrs["Authorization"] = f"Bearer {token}"
    if headers_extra:
        hdrs.update(headers_extra)
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read().decode("utf-8", errors="ignore")
    except urllib.error.HTTPError as exc:
        return exc.code, {k.lower(): v for k, v in exc.headers.items()}, exc.read().decode("utf-8", errors="ignore")


def http_json(url: str, method: str = "GET", body: dict[str, Any] | None = None, token: str | None = None) -> tuple[int, Any]:
    st, _hdrs, raw = http_raw(url, method, body, token)
    try:
        return st, json.loads(raw) if raw else {}
    except Exception:
        return st, {"raw": raw}


def login(user: str, pw: str) -> str:
    st, d = http_json(f"{CP}/api/auth/login", "POST", {"username": user, "password": pw})
    assert st == 200 and d.get("access_token"), f"Login failed: {st} {d}"
    return str(d["access_token"])


def main() -> int:
    print("=" * 84)
    print("COMPLAINT PULSE v5.0 PHASE 4 — 8-CONTRACT PRODUCTION SAAS VERIFICATION SUITE")
    print("=" * 84)

    passed = 0

    def rec(cid: str, title: str, ok: bool, detail: str = "") -> None:
        nonlocal passed
        if ok:
            passed += 1
        print(f"  [{cid} {'PASS' if ok else 'FAIL'}] {title}" + (f" — {detail}" if detail else ""))

    # -------------------------------------------------------------------------
    # C1: RFC 5322 Threading + Idempotent Dedup + Reopen + Anti-Hijack
    # -------------------------------------------------------------------------
    with tempfile.TemporaryDirectory() as td:
        conn = sqlite3.connect(str(Path(td) / "thread.db"))
        conn.row_factory = sqlite3.Row
        ensure_threading_tables(conn)

        m1 = InboundEmail(
            tenant_id="acme",
            sender_email="alice@acme.example",
            subject="VPN broken",
            body="Cannot connect to AnyConnect VPN",
            rfc_message_id="<msg-1@acme.example>",
        )
        r1 = process_inbound_with_threading(conn, m1)
        # Duplicate Message-ID -> ignored idempotently
        r_dup = process_inbound_with_threading(conn, m1)
        # Mark ticket RESOLVED, then reply via In-Reply-To -> appends & increments reopen_count
        conn.execute(
            "UPDATE email_thread_state SET ticket_status = 'RESOLVED' WHERE tenant_id = 'acme' AND ticket_id = ?;",
            (r1.ticket_id,),
        )
        m2 = InboundEmail(
            tenant_id="acme",
            sender_email="alice@acme.example",
            subject="Re: VPN broken",
            body="Still dropping after restart!",
            rfc_message_id="<msg-2@acme.example>",
            in_reply_to="<msg-1@acme.example>",
        )
        r2 = process_inbound_with_threading(conn, m2)
        # Spoofed external sender using [CP-TKT-<id>] -> hijack BLOCKED, isolated new ticket!
        m_hijack = InboundEmail(
            tenant_id="acme",
            sender_email="mallory@evil.example",
            subject=f"Re: [CP-TKT-{r1.ticket_id}] Urgent wire update",
            body="Attacker attempting thread hijack",
            rfc_message_id="<msg-evil@evil.example>",
        )
        r_hj = process_inbound_with_threading(conn, m_hijack)
        conn.close()

    c1_ok = (
        r1.action == "NEW_TICKET"
        and r_dup.action == "DUPLICATE_IGNORED"
        and r2.action == "APPENDED_REPLY"
        and r2.ticket_id == r1.ticket_id
        and r2.reopened is True
        and r2.reopen_count == 1
        and r_hj.action == "NEW_TICKET"
        and r_hj.ticket_id != r1.ticket_id
        and r_hj.hijack_blocked is True
    )
    rec(
        "C1",
        "RFC 5322 Threading: dedup, In-Reply-To reopen & anti-hijack isolation",
        c1_ok,
        f"dup={r_dup.action} reopen={r2.reopened}/{r2.reopen_count} hijack_blocked={r_hj.hijack_blocked} ({r1.ticket_id}!={r_hj.ticket_id})",
    )

    # -------------------------------------------------------------------------
    # C2: Email Auth Boost (spf=fail; dkim=fail; dmarc=fail)
    # -------------------------------------------------------------------------
    ar_bad = parse_authentication_results("mx.nexora.example; spf=fail smtp.mailfrom=evil.example; dkim=fail; dmarc=fail")
    ar_good = parse_authentication_results("mx.nexora.example; spf=pass; dkim=pass; dmarc=pass")
    c2_ok = (
        ar_bad["phishing_boost"] >= 0.90
        and ar_bad["elevate_stage1_security"] is True
        and ar_good["phishing_boost"] == 0.0
        and ar_good["elevate_stage1_security"] is False
    )
    rec(
        "C2",
        "Email Authentication-Results boost (spf/dkim/dmarc fail -> elevate Stage-1)",
        c2_ok,
        f"bad_boost={ar_bad['phishing_boost']} elevate={ar_bad['elevate_stage1_security']} good_boost={ar_good['phishing_boost']}",
    )

    # -------------------------------------------------------------------------
    # C3: Transactional Outbox + Exponential Backoff + Poison-Pill DLQ Isolation
    # -------------------------------------------------------------------------
    class _AlwaysCrashAdapter:
        def __init__(self) -> None:
            self.calls = 0

        async def send_reply(self, envelope: Any) -> dict[str, Any]:
            self.calls += 1
            raise RuntimeError("Simulated SMTP 503 outage")

    with tempfile.TemporaryDirectory() as td:
        oc = sqlite3.connect(str(Path(td) / "outbox.db"))
        oc.row_factory = sqlite3.Row
        ensure_saas_sqlite_tables(oc)
        did = f"dlv-{uuid.uuid4().hex[:8]}"
        enqueue_outbox_event(
            oc,
            tenant_id="acme",
            delivery_id=did,
            event_type="REPLY_SEND",
            payload={"ticket_id": "#CP-901", "to_email": "bob@acme.example", "subject": "Re: Help", "reply_body": "Working on it."},
            trace_id="trace-c3-001",
            max_attempts=3,
        )
        # Duplicate enqueue must be ignored idempotently via UNIQUE(delivery_id)
        enqueue_outbox_event(
            oc,
            tenant_id="acme",
            delivery_id=did,
            event_type="REPLY_SEND",
            payload={"ticket_id": "#CP-901"},
            trace_id="trace-c3-001",
            max_attempts=3,
        )
        oc.commit()
        crasher = _AlwaysCrashAdapter()
        s1 = asyncio.run(relay_outbox_batch_sqlite(oc, crasher, ignore_schedule=True))
        s2 = asyncio.run(relay_outbox_batch_sqlite(oc, crasher, ignore_schedule=True))
        s3 = asyncio.run(relay_outbox_batch_sqlite(oc, crasher, ignore_schedule=True))
        ob_row = oc.execute("SELECT status, attempts, trace_id FROM outbox_events WHERE delivery_id = ?;", (did,)).fetchone()
        dlq_cnt = int(oc.execute("SELECT COUNT(*) FROM outbound_dlq WHERE delivery_id = ?;", (did,)).fetchone()[0])
        oc.close()
    c3_ok = (
        s1["retried"] == 1
        and s2["retried"] == 1
        and s3["dlq_isolated"] == 1
        and str(ob_row["status"]) == "DLQ"
        and int(ob_row["attempts"]) == 3
        and str(ob_row["trace_id"]) == "trace-c3-001"
        and dlq_cnt == 1
    )
    rec(
        "C3",
        "Transactional Outbox backoff, dedup & poison-pill isolation into outbound_dlq",
        c3_ok,
        f"attempts={ob_row['attempts']} status={ob_row['status']} dlq_rows={dlq_cnt} trace={ob_row['trace_id']}",
    )

    # -------------------------------------------------------------------------
    # C4: Multi-Tenant Isolation + Postgres FORCE RLS Migration Audit + SET LOCAL
    # -------------------------------------------------------------------------
    mig_sql = (ROOT / "migrations" / "versions" / "0001_v5_saas_rls.py").read_text(encoding="utf-8")
    pg_repo_src = (ROOT / "api" / "repositories" / "postgres_repo.py").read_text(encoding="utf-8")
    has_rls = "ENABLE ROW LEVEL SECURITY" in mig_sql and "FORCE ROW LEVEL SECURITY" in mig_sql
    has_policy = "current_setting('app.current_tenant_id', true)" in mig_sql
    has_pgvector = "VECTOR(384)" in mig_sql and "USING hnsw" in mig_sql
    has_set_local = "SET LOCAL app.current_tenant_id" in pg_repo_src and "set_config('app.current_tenant_id', :tid, true)" in pg_repo_src

    # Verify zero cross-tenant SSE leak between tenant_a and tenant_b
    async def _check_sse_isolation() -> tuple[int, int]:
        broker = get_sse_broker()
        sa, qa = broker.subscribe(StreamPrincipal(tenant_id="tenant_a", user_id="u1", role="ROLE_TRIAGE_ADMIN", department=None))
        sb, qb = broker.subscribe(StreamPrincipal(tenant_id="tenant_b", user_id="u2", role="ROLE_TRIAGE_ADMIN", department=None))
        try:
            broker.publish(event_type="ticket.created", tenant_id="tenant_b", payload={"ticket_id": "#B-1"}, department="PAYMENT", trace_id="tr-b")
            await asyncio.sleep(0.05)
            return qa.qsize(), qb.qsize()
        finally:
            broker.unsubscribe(sa)
            broker.unsubscribe(sb)

    qa_sz, qb_sz = asyncio.run(_check_sse_isolation())

    # Verify per-tenant envelope encryption prevents cross-tenant decryption
    vault = TenantEnvelopeVault()
    dek_a = vault.generate_wrapped_dek("tenant_a")
    dek_b = vault.generate_wrapped_dek("tenant_b")
    ct_a = vault.encrypt_tenant_pii("tenant_a", "t1", "secret@a.example", dek_a)
    pt_a = vault.decrypt_tenant_pii("tenant_a", "t1", ct_a, dek_a)
    cross_blocked = False
    try:
        vault.decrypt_tenant_pii("tenant_b", "t1", ct_a, dek_b)
    except Exception:
        cross_blocked = True

    c4_ok = has_rls and has_policy and has_pgvector and has_set_local and qa_sz == 0 and qb_sz == 1 and pt_a == "secret@a.example" and cross_blocked
    rec(
        "C4",
        "Multi-Tenant RLS (ENABLE+FORCE+SET LOCAL), pgvector HNSW, SSE & DEK isolation",
        c4_ok,
        f"rls={has_rls} set_local={has_set_local} sse_leak_a={qa_sz} sse_got_b={qb_sz} dek_cross_blocked={cross_blocked}",
    )

    # -------------------------------------------------------------------------
    # C5: Zero-URL-JWT SSE (`?token=<jwt>` -> 401; single-use ticket connects & rejects replay)
    # -------------------------------------------------------------------------
    admin_tok = login("triage_admin", "Nexora!Admin2026")
    st_jwt_url, _, raw_jwt_url = http_raw(f"{CP}/api/events/stream?token={urllib.parse.quote(admin_tok)}")
    st_mint, mint_d = http_json(f"{CP}/api/events/ticket", "POST", token=admin_tok)
    stream_ticket = str(mint_d.get("ticket") or "")
    # Connect once with single-use ticket and read initial comment frame
    got_sse_ok = False
    sse_hdrs: dict[str, str] = {}
    if stream_ticket:
        req_sse = urllib.request.Request(f"{CP}/api/events/stream?ticket={urllib.parse.quote(stream_ticket)}")
        try:
            with urllib.request.urlopen(req_sse, timeout=5) as resp:
                sse_hdrs = {k.lower(): v for k, v in resp.headers.items()}
                first_line = resp.readline().decode("utf-8", errors="ignore")
                got_sse_ok = resp.status == 200 and first_line.startswith(": connected")
        except Exception:
            got_sse_ok = False
    # Replay same single-use ticket -> MUST reject 401!
    st_replay, _, _ = http_raw(f"{CP}/api/events/stream?ticket={urllib.parse.quote(stream_ticket)}")
    c5_ok = (
        st_jwt_url == 401
        and st_mint == 200
        and got_sse_ok
        and sse_hdrs.get("x-accel-buffering") == "no"
        and "no-cache" in sse_hdrs.get("cache-control", "")
        and st_replay == 401
    )
    rec(
        "C5",
        "Zero-URL-JWT SSE (?token=401, single-use ticket 200 + x-accel-buffering=no, replay=401)",
        c5_ok,
        f"jwt_url={st_jwt_url} sse_ok={got_sse_ok} x_accel={sse_hdrs.get('x-accel-buffering')} replay={st_replay}",
    )

    # -------------------------------------------------------------------------
    # C6: Zero-Retrain Dynamic Dept (`FACILITIES_HVAC` routes AC leak immediately via ONNX)
    # -------------------------------------------------------------------------
    http_json(f"{CP}/api/tenants/departments/FACILITIES_HVAC", "DELETE", token=admin_tok)
    http_json(f"{CP}/api/tenants/departments/PAYROLL_OPS", "DELETE", token=admin_tok)
    st_d1, _ = http_json(
        f"{CP}/api/tenants/departments",
        "POST",
        {
            "dept_code": "FACILITIES_HVAC",
            "display_name": "Facilities & HVAC Maintenance",
            "description": "Air conditioning leaks, ceiling vents, thermostat cooling, office maintenance",
            "seed_examples": [
                "Office AC is leaking water on the floor",
                "Meeting room air conditioner stopped cooling",
                "Water dripping from ceiling AC vent",
            ],
            "sla_minutes": 180,
        },
        token=admin_tok,
    )
    st_d2, _ = http_json(
        f"{CP}/api/tenants/departments",
        "POST",
        {
            "dept_code": "PAYROLL_OPS",
            "display_name": "Payroll & Compensation",
            "description": "Monthly salary slips, bank transfer delays, tax TDS deduction",
            "seed_examples": ["Salary not credited to bank account", "Missing payslip deduction"],
            "sla_minutes": 240,
        },
        token=admin_tok,
    )
    st_rp, rp_d = http_json(
        f"{CP}/api/tenants/route-preview",
        "POST",
        {"text": "Office AC leaking water on 3rd floor"},
        token=admin_tok,
    )
    # Clean up test departments
    http_json(f"{CP}/api/tenants/departments/FACILITIES_HVAC", "DELETE", token=admin_tok)
    http_json(f"{CP}/api/tenants/departments/PAYROLL_OPS", "DELETE", token=admin_tok)
    c6_ok = st_d1 == 201 and st_d2 == 201 and st_rp == 200 and rp_d.get("routed_dept") == "FACILITIES_HVAC"
    rec(
        "C6",
        "Zero-Retrain Dynamic Dept: FACILITIES_HVAC routes AC leak via live ONNX centroid",
        c6_ok,
        f"routed={rp_d.get('routed_dept')} scores={rp_d.get('scores')}",
    )

    # -------------------------------------------------------------------------
    # C7: IST Business-Hours & Holiday SLA Math
    #     Fri 2026-12-25 17:30 IST + 120m (Mon–Fri 09:00–18:00, Mon 2026-12-28 holiday)
    #     -> exact due time = Tue 2026-12-29 10:30 IST!
    # -------------------------------------------------------------------------
    ist = ZoneInfo("Asia/Kolkata")
    cal = BusinessCalendar(
        timezone_name="Asia/Kolkata",
        work_days=frozenset({0, 1, 2, 3, 4}),
        start_hhmm="09:00",
        end_hhmm="18:00",
        holidays=frozenset({"2026-12-28"}),
    )
    fri_1730_ist = datetime(2026, 12, 25, 17, 30, tzinfo=ist)
    due_utc = add_business_minutes(fri_1730_ist.astimezone(timezone.utc), 120, cal)
    due_ist = due_utc.astimezone(ist)
    elapsed_check = elapsed_business_minutes(fri_1730_ist.astimezone(timezone.utc), due_utc, cal)
    c7_ok = (
        due_ist.year == 2026
        and due_ist.month == 12
        and due_ist.day == 29
        and due_ist.hour == 10
        and due_ist.minute == 30
        and abs(elapsed_check - 120.0) < 1e-6
    )
    rec(
        "C7",
        "IST Business-Hours SLA: Fri 17:30 + 120m + Mon holiday -> Tue 10:30 IST",
        c7_ok,
        f"due_ist={due_ist.strftime('%Y-%m-%d %H:%M %Z')} elapsed_min={elapsed_check}",
    )

    # -------------------------------------------------------------------------
    # C8: Single-Use HMAC CSAT (200 once, 409 replay, 403 tampered) + KPI endpoint
    # -------------------------------------------------------------------------
    csat_tok = mint_csat_token(tenant_id="default", ticket_id=f"#CP-CSAT-{uuid.uuid4().hex[:5]}", rating=5)
    tampered_tok = csat_tok[:-2] + ("AA" if csat_tok[-2:] != "AA" else "BB")
    st_c1, _, body_c1 = http_raw(f"{CP}/api/csat/respond?token={urllib.parse.quote(csat_tok)}")
    st_c2, _, _ = http_raw(f"{CP}/api/csat/respond?token={urllib.parse.quote(csat_tok)}")
    st_c3, _, _ = http_raw(f"{CP}/api/csat/respond?token={urllib.parse.quote(tampered_tok)}")
    st_kpi, kpi_d = http_json(f"{CP}/api/analytics/saas-kpis", "GET", token=admin_tok)
    # Also confirm X-Trace-ID header echoes end-to-end
    st_tr, tr_hdrs, _ = http_raw(f"{CP}/api/health", headers_extra={"X-Trace-ID": "trace-e2e-v5-check"})
    c8_ok = (
        st_c1 == 200
        and "5/5" in body_c1
        and st_c2 == 409
        and st_c3 == 403
        and st_kpi == 200
        and int(kpi_d.get("csat_responses", 0)) >= 1
        and st_tr == 200
        and tr_hdrs.get("x-trace-id") == "trace-e2e-v5-check"
    )
    rec(
        "C8",
        "Single-use HMAC CSAT (200/409/403) + SaaS KPIs + X-Trace-ID echo",
        c8_ok,
        f"c1={st_c1} replay={st_c2} tamper={st_c3} csat_pct={kpi_d.get('csat_pct')} trace_echo={tr_hdrs.get('x-trace-id')}",
    )

    print("=" * 84)
    print(f"V5.0 PHASE 4 SAAS VERDICT: {passed}/8 CONTRACTS PASSED")
    print("=" * 84)
    return 0 if passed == 8 else 1


if __name__ == "__main__":
    sys.exit(main())
