"""RFC 5322 Threading, Idempotent Dedup, Reopen Logic & Anti-Hijack Sender Verification."""

from __future__ import annotations

import hmac
import json
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from api.adapters.email.base import (
    InboundEmail,
    hmac_sender_hash,
    normalize_message_id,
    parse_authentication_results,
)

_SUBJ_TAG_RE = re.compile(r"\[CP-TKT-(\d+)\]", re.I)

_THREADING_DDL: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS email_thread_state (
        id                  INTEGER PRIMARY KEY AUTOINCREMENT,
        tenant_id           TEXT NOT NULL,
        ticket_id           INTEGER NOT NULL,
        rfc_message_id      TEXT NOT NULL,
        rfc_thread_root_id  TEXT NOT NULL,
        sender_hmac_hash    TEXT NOT NULL,
        ticket_status       TEXT NOT NULL DEFAULT 'OPEN',
        reopen_count        INTEGER NOT NULL DEFAULT 0,
        auth_boost          REAL NOT NULL DEFAULT 0.0,
        last_trace_id       TEXT,
        updated_at          TEXT NOT NULL,
        UNIQUE(tenant_id, rfc_message_id)
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_thread_tenant_ticket ON email_thread_state(tenant_id, ticket_id);",
    "CREATE INDEX IF NOT EXISTS idx_thread_tenant_root ON email_thread_state(tenant_id, rfc_thread_root_id);",
    """
    CREATE TABLE IF NOT EXISTS email_thread_messages (
        id                  INTEGER PRIMARY KEY AUTOINCREMENT,
        tenant_id           TEXT NOT NULL,
        ticket_id           INTEGER NOT NULL,
        rfc_message_id      TEXT NOT NULL,
        rfc_thread_root_id  TEXT NOT NULL,
        sender_hmac_hash    TEXT NOT NULL,
        direction           TEXT NOT NULL CHECK (direction IN ('INBOUND', 'OUTBOUND')),
        subject_masked      TEXT NOT NULL,
        body_excerpt        TEXT NOT NULL,
        auth_boost          REAL NOT NULL DEFAULT 0.0,
        auth_flags_json     TEXT NOT NULL DEFAULT '[]',
        hijack_blocked      INTEGER NOT NULL DEFAULT 0 CHECK (hijack_blocked IN (0, 1)),
        trace_id            TEXT,
        created_at          TEXT NOT NULL,
        UNIQUE(tenant_id, rfc_message_id)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS mailbox_watermarks (
        tenant_id      TEXT NOT NULL,
        adapter_name   TEXT NOT NULL,
        folder         TEXT NOT NULL,
        uidvalidity    TEXT NOT NULL DEFAULT '',
        last_uid       INTEGER NOT NULL DEFAULT 0,
        history_id     TEXT NOT NULL DEFAULT '',
        delta_link     TEXT NOT NULL DEFAULT '',
        updated_at     TEXT NOT NULL,
        PRIMARY KEY (tenant_id, adapter_name, folder)
    );
    """,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def ensure_threading_tables(conn: sqlite3.Connection) -> None:
    for ddl in _THREADING_DDL:
        conn.execute(ddl)


@dataclass(frozen=True)
class ThreadResolution:
    action: str  # "DUPLICATE_IGNORED" | "APPENDED_REPLY" | "NEW_TICKET"
    ticket_id: int | None
    rfc_thread_root_id: str
    matched_by: str  # "message_id_dedup" | "in_reply_to" | "references" | "subject_tag_verified" | "none" | "hijack_blocked_new_ticket"
    reopened: bool
    reopen_count: int
    hijack_blocked: bool
    auth_results: dict[str, Any]


def resolve_rfc5322_thread(
    conn: sqlite3.Connection,
    inbound: InboundEmail,
) -> ThreadResolution:
    """Resolve RFC 5322 thread strictly in order:
    0. Duplicate check: UNIQUE(tenant_id, rfc_message_id) -> DUPLICATE_IGNORED
    1. Exact match on In-Reply-To
    2. Right-to-left match on References
    3. Subject tag [CP-TKT-<id>] fallback ONLY IF HMAC sender hash matches existing ticket
       (blocks thread hijacking by spoofed external senders!)
    """
    ensure_threading_tables(conn)
    tid = str(inbound.tenant_id or "default")
    msg_id = normalize_message_id(inbound.rfc_message_id)
    in_reply = normalize_message_id(inbound.in_reply_to)
    refs_rtl = [normalize_message_id(x) for x in reversed(list(inbound.references)) if normalize_message_id(x)]
    sender_hash = hmac_sender_hash(inbound.sender_email, tenant_id=tid)
    auth_res = parse_authentication_results(inbound.authentication_results)

    # 0. Exact idempotent dedup on (tenant_id, rfc_message_id)
    if msg_id:
        dup = conn.execute(
            "SELECT ticket_id, rfc_thread_root_id FROM email_thread_messages WHERE tenant_id = ? AND rfc_message_id = ? LIMIT 1;",
            (tid, msg_id),
        ).fetchone()
        if dup is not None:
            st_row = conn.execute(
                "SELECT reopen_count FROM email_thread_state WHERE tenant_id = ? AND ticket_id = ? LIMIT 1;",
                (tid, int(dup["ticket_id"])),
            ).fetchone()
            return ThreadResolution(
                action="DUPLICATE_IGNORED",
                ticket_id=int(dup["ticket_id"]),
                rfc_thread_root_id=str(dup["rfc_thread_root_id"]),
                matched_by="message_id_dedup",
                reopened=False,
                reopen_count=int(st_row["reopen_count"]) if st_row else 0,
                hijack_blocked=False,
                auth_results=auth_res,
            )

    # 1. Exact match on In-Reply-To
    matched_row: sqlite3.Row | None = None
    matched_by = "none"
    if in_reply:
        matched_row = conn.execute(
            "SELECT ticket_id, rfc_thread_root_id, sender_hmac_hash FROM email_thread_messages WHERE tenant_id = ? AND rfc_message_id = ? LIMIT 1;",
            (tid, in_reply),
        ).fetchone()
        if matched_row is not None:
            matched_by = "in_reply_to"

    # 2. Right-to-left match on References
    if matched_row is None and refs_rtl:
        for ref_id in refs_rtl:
            row = conn.execute(
                "SELECT ticket_id, rfc_thread_root_id, sender_hmac_hash FROM email_thread_messages WHERE tenant_id = ? AND rfc_message_id = ? LIMIT 1;",
                (tid, ref_id),
            ).fetchone()
            if row is not None:
                matched_row = row
                matched_by = "references"
                break

    # 3. Subject tag [CP-TKT-<id>] fallback ONLY IF HMAC sender hash matches existing ticket!
    hijack_blocked = False
    if matched_row is None:
        m_tag = _SUBJ_TAG_RE.search(str(inbound.subject or ""))
        if m_tag:
            cand_tid = int(m_tag.group(1))
            trow = conn.execute(
                "SELECT ticket_id, rfc_thread_root_id, sender_hmac_hash FROM email_thread_state WHERE tenant_id = ? AND ticket_id = ? LIMIT 1;",
                (tid, cand_tid),
            ).fetchone()
            if trow is not None:
                expected_hash = str(trow["sender_hmac_hash"])
                if hmac.compare_digest(expected_hash, sender_hash):
                    matched_row = trow
                    matched_by = "subject_tag_verified"
                else:
                    hijack_blocked = True
                    matched_by = "hijack_blocked_new_ticket"

    if matched_row is not None:
        return ThreadResolution(
            action="APPENDED_REPLY",
            ticket_id=int(matched_row["ticket_id"]),
            rfc_thread_root_id=str(matched_row["rfc_thread_root_id"]),
            matched_by=matched_by,
            reopened=False,
            reopen_count=0,
            hijack_blocked=False,
            auth_results=auth_res,
        )

    root_id = msg_id or f"root-{inbound.trace_id}"
    return ThreadResolution(
        action="NEW_TICKET",
        ticket_id=None,
        rfc_thread_root_id=root_id,
        matched_by=matched_by,
        reopened=False,
        reopen_count=0,
        hijack_blocked=hijack_blocked,
        auth_results=auth_res,
    )


def process_inbound_with_threading(
    conn: sqlite3.Connection,
    inbound: InboundEmail,
    *,
    new_ticket_id_allocator: Any = None,
) -> ThreadResolution:
    """Apply RFC 5322 thread resolution transactionally: dedup, append/reopen, or isolate new ticket."""
    ensure_threading_tables(conn)
    res = resolve_rfc5322_thread(conn, inbound)
    if res.action == "DUPLICATE_IGNORED":
        return res

    now_iso = inbound.received_at or _utc_now_iso()
    tid = str(inbound.tenant_id or "default")
    msg_id = normalize_message_id(inbound.rfc_message_id) or f"gen-{inbound.trace_id}"
    sender_hash = hmac_sender_hash(inbound.sender_email, tenant_id=tid)
    auth_boost = float(res.auth_results["phishing_boost"])
    flags_json = json.dumps(res.auth_results["flags"])

    if res.action == "APPENDED_REPLY" and res.ticket_id is not None:
        st_row = conn.execute(
            "SELECT ticket_status, reopen_count FROM email_thread_state WHERE tenant_id = ? AND ticket_id = ? LIMIT 1;",
            (tid, int(res.ticket_id)),
        ).fetchone()
        cur_status = str(st_row["ticket_status"]).upper() if st_row else "OPEN"
        cur_reopens = int(st_row["reopen_count"]) if st_row else 0
        reopened = cur_status in ("RESOLVED", "CLOSED")
        new_status = "REOPENED" if reopened else cur_status
        new_reopens = cur_reopens + (1 if reopened else 0)

        conn.execute(
            """
            INSERT INTO email_thread_messages (
                tenant_id, ticket_id, rfc_message_id, rfc_thread_root_id, sender_hmac_hash,
                direction, subject_masked, body_excerpt, auth_boost, auth_flags_json,
                hijack_blocked, trace_id, created_at
            ) VALUES (?, ?, ?, ?, ?, 'INBOUND', ?, ?, ?, ?, 0, ?, ?);
            """,
            (
                tid,
                int(res.ticket_id),
                msg_id,
                res.rfc_thread_root_id,
                sender_hash,
                str(inbound.subject or "")[:180],
                str(inbound.body or "")[:300],
                auth_boost,
                flags_json,
                inbound.trace_id,
                now_iso,
            ),
        )
        conn.execute(
            """
            UPDATE email_thread_state
            SET ticket_status = ?, reopen_count = ?, auth_boost = MAX(auth_boost, ?),
                last_trace_id = ?, updated_at = ?
            WHERE tenant_id = ? AND ticket_id = ?;
            """,
            (new_status, new_reopens, auth_boost, inbound.trace_id, now_iso, tid, int(res.ticket_id)),
        )
        return ThreadResolution(
            action="APPENDED_REPLY",
            ticket_id=int(res.ticket_id),
            rfc_thread_root_id=res.rfc_thread_root_id,
            matched_by=res.matched_by,
            reopened=reopened,
            reopen_count=new_reopens,
            hijack_blocked=False,
            auth_results=res.auth_results,
        )

    # New isolated ticket (including spoofed hijack attempts!)
    if callable(new_ticket_id_allocator):
        new_tid = int(new_ticket_id_allocator())
    else:
        mx = conn.execute("SELECT COALESCE(MAX(ticket_id), 0) FROM email_thread_state;").fetchone()[0]
        new_tid = int(mx) + 1

    conn.execute(
        """
        INSERT INTO email_thread_state (
            tenant_id, ticket_id, rfc_message_id, rfc_thread_root_id, sender_hmac_hash,
            ticket_status, reopen_count, auth_boost, last_trace_id, updated_at
        ) VALUES (?, ?, ?, ?, ?, 'OPEN', 0, ?, ?, ?);
        """,
        (tid, new_tid, msg_id, res.rfc_thread_root_id, sender_hash, auth_boost, inbound.trace_id, now_iso),
    )
    conn.execute(
        """
        INSERT INTO email_thread_messages (
            tenant_id, ticket_id, rfc_message_id, rfc_thread_root_id, sender_hmac_hash,
            direction, subject_masked, body_excerpt, auth_boost, auth_flags_json,
            hijack_blocked, trace_id, created_at
        ) VALUES (?, ?, ?, ?, ?, 'INBOUND', ?, ?, ?, ?, ?, ?, ?);
        """,
        (
            tid,
            new_tid,
            msg_id,
            res.rfc_thread_root_id,
            sender_hash,
            str(inbound.subject or "")[:180],
            str(inbound.body or "")[:300],
            auth_boost,
            flags_json,
            1 if res.hijack_blocked else 0,
            inbound.trace_id,
            now_iso,
        ),
    )
    return ThreadResolution(
        action="NEW_TICKET",
        ticket_id=new_tid,
        rfc_thread_root_id=res.rfc_thread_root_id,
        matched_by=res.matched_by,
        reopened=False,
        reopen_count=0,
        hijack_blocked=res.hijack_blocked,
        auth_results=res.auth_results,
    )
