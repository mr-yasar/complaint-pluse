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


def route_reply_to_split_child(
    conn: sqlite3.Connection,
    *,
    group_id: str,
    sender_email: str,
    reply_text: str,
    embed_fn: Any,
    dept_prob_fn: Any,
    tenant_id: str = "default",
    now_iso: str | None = None,
) -> dict[str, Any]:
    """Semantic reply-to-child routing with HMAC sender_hash anti-hijack guard.

    Score(k) = 0.65 * cos(e_reply, e_child_k) + 0.35 * p_reply(dept_k).
    Reopens ONLY the single winning child ticket and syncs parent derived_status.
    """
    import numpy as np
    from api.split_groups import ensure_split_group_tables, sync_split_group_status

    ensure_split_group_tables(conn)
    tid = str(tenant_id or "default")
    grp = conn.execute(
        "SELECT group_id, sender_hash, derived_status FROM split_parent_groups WHERE tenant_id = ? AND group_id = ? LIMIT 1;",
        (tid, str(group_id)),
    ).fetchone()
    if grp is None:
        return {"routed": False, "reason": "GROUP_NOT_FOUND"}

    incoming_hash = hmac_sender_hash(sender_email, tenant_id=tid)
    expected_hash = str(grp["sender_hash"] or "")
    sender_ok = False
    if expected_hash:
        if hmac.compare_digest(expected_hash, incoming_hash):
            sender_ok = True
        else:
            try:
                from api.crypto_vault import blind_index_pii
                if hmac.compare_digest(expected_hash, blind_index_pii(sender_email)):
                    sender_ok = True
            except Exception:
                pass
    if not sender_ok:
        return {"routed": False, "hijack_blocked": True, "reason": "SENDER_HASH_MISMATCH"}

    children = conn.execute(
        """
        SELECT m.complaint_id, m.ticket_code, m.final_dept, m.ticket_status,
               m.clause_index, m.clause_excerpt, c.masked_subject, c.masked_body
        FROM ticket_enterprise_meta m
        JOIN complaints c ON c.complaint_id = m.complaint_id
        WHERE m.split_group_id = ? AND m.is_deleted = 0
        ORDER BY COALESCE(m.clause_index, 999) ASC, m.complaint_id ASC;
        """,
        (str(group_id),),
    ).fetchall()
    if not children:
        return {"routed": False, "reason": "NO_ACTIVE_CHILDREN"}

    e_reply = np.asarray(embed_fn([str(reply_text or "")]), dtype=np.float32)[0]
    nr = float(np.linalg.norm(e_reply))
    if nr > 1e-8:
        e_reply = e_reply / nr

    child_texts = [
        f"{c['clause_excerpt'] or ''} {c['masked_subject'] or ''} {c['masked_body'] or ''}".strip()
        for c in children
    ]
    e_children = np.asarray(embed_fn(child_texts), dtype=np.float32)
    norms = np.linalg.norm(e_children, axis=1, keepdims=True)
    e_children = e_children / np.maximum(norms, 1e-8)

    p_map = dept_prob_fn(str(reply_text or "")) or {}
    scored: list[dict[str, Any]] = []
    for i, c in enumerate(children):
        cos_sim = float(np.dot(e_reply, e_children[i]))
        dept_k = str(c["final_dept"])
        p_dept = float(p_map.get(dept_k, 0.0))
        score = 0.65 * max(-1.0, min(1.0, cos_sim)) + 0.35 * max(0.0, min(1.0, p_dept))
        scored.append(
            {
                "complaint_id": int(c["complaint_id"]),
                "ticket_id": str(c["ticket_code"]),
                "department": dept_k,
                "clause_index": int(c["clause_index"] or (i + 1)),
                "prev_status": str(c["ticket_status"]),
                "cosine": round(cos_sim, 4),
                "p_dept": round(p_dept, 4),
                "score": round(score, 4),
            }
        )

    scored.sort(key=lambda x: x["score"], reverse=True)
    winner = scored[0]
    ts = now_iso or _utc_now_iso()
    win_cid = int(winner["complaint_id"])
    reopened = winner["prev_status"].upper() in ("RESOLVED", "CLOSED")

    if reopened:
        conn.execute(
            "UPDATE ticket_enterprise_meta SET ticket_status = 'REOPENED', updated_at = ? WHERE complaint_id = ?;",
            (ts, win_cid),
        )
        conn.execute(
            "UPDATE complaints SET ticket_status = 'OPEN', updated_at = ? WHERE complaint_id = ?;",
            (ts, win_cid),
        )
        sync_split_group_status(
            conn,
            group_id=str(group_id),
            actor_name="NexoraMail Reply Router",
            actor_role="Bridge",
            event_hint="REOPENED",
            now_iso=ts,
        )

    return {
        "routed": True,
        "hijack_blocked": False,
        "group_id": str(group_id),
        "target_complaint_id": win_cid,
        "target_ticket_id": str(winner["ticket_id"]),
        "target_department": str(winner["department"]),
        "reopened": reopened,
        "scores": scored,
    }
