"""v5.1 Phase 1 — Atomic Split Parent Groups, Derived State Machine & Sanitized RBAC Helpers.

Invariants:
- NEVER stores 'MULTI_SPLIT' inside complaints.predicted_dept / ticket_enterprise_meta.final_dept.
- NEVER stores plaintext sender emails / raw PII in split_parent_groups or clause_excerpt.
- Partial UNIQUE indexes enforce concurrency-safe idempotency on (tenant_id, rfc_message_id)
  and (tenant_id, idempotency_key) inside BEGIN IMMEDIATE transactions.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from typing import Any

from core.pii_masker import mask_text

VALID_PARENT_STATUSES = frozenset({"OPEN", "PARTIALLY_RESOLVED", "RESOLVED", "REOPENED"})
_RESOLVED_CHILD_STATES = frozenset({"RESOLVED", "CLOSED"})


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def ensure_split_group_tables(conn: sqlite3.Connection) -> None:
    """Create split_parent_groups table, partial unique indexes, and nullable meta columns."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS split_parent_groups (
            group_id        TEXT PRIMARY KEY,
            tenant_id       TEXT NOT NULL DEFAULT 'default',
            rfc_message_id  TEXT,
            idempotency_key TEXT,
            subject_masked  TEXT NOT NULL DEFAULT '',
            sender_enc      TEXT NOT NULL DEFAULT '',
            sender_hash     TEXT NOT NULL DEFAULT '',
            pii_record_uid  TEXT NOT NULL DEFAULT '',
            derived_status  TEXT NOT NULL DEFAULT 'OPEN'
                CHECK (derived_status IN ('OPEN', 'PARTIALLY_RESOLVED', 'RESOLVED', 'REOPENED')),
            child_count     INTEGER NOT NULL DEFAULT 0,
            telemetry_json  TEXT NOT NULL DEFAULT '{}',
            created_at      TEXT NOT NULL,
            updated_at      TEXT NOT NULL
        );
        """
    )
    conn.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS uq_split_groups_tenant_msgid
        ON split_parent_groups(tenant_id, rfc_message_id)
        WHERE rfc_message_id IS NOT NULL AND rfc_message_id != '';
        """
    )
    conn.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS uq_split_groups_tenant_idem
        ON split_parent_groups(tenant_id, idempotency_key)
        WHERE idempotency_key IS NOT NULL AND idempotency_key != '';
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_split_groups_created ON split_parent_groups(created_at DESC);"
    )

    mtbl = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='ticket_enterprise_meta';"
    ).fetchone()
    if mtbl is not None:
        cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(ticket_enterprise_meta);").fetchall()}
        if "split_group_id" not in cols:
            conn.execute("ALTER TABLE ticket_enterprise_meta ADD COLUMN split_group_id TEXT;")
        if "clause_index" not in cols:
            conn.execute("ALTER TABLE ticket_enterprise_meta ADD COLUMN clause_index INTEGER;")
        if "clause_excerpt" not in cols:
            conn.execute("ALTER TABLE ticket_enterprise_meta ADD COLUMN clause_excerpt TEXT;")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_meta_split_group_id ON ticket_enterprise_meta(split_group_id);"
        )


def format_split_reply_prefix(clause_index: int, clause_total: int, dept_display_name: str) -> str:
    """Employee-safe reply prefix for split sub-tickets."""
    k = max(1, int(clause_index))
    total = max(k, int(clause_total))
    dept_clean = str(dept_display_name or "Support").strip()
    return f"[Update for Part {k} of {total} — {dept_clean}]"


def find_existing_split_group(
    conn: sqlite3.Connection,
    *,
    tenant_id: str = "default",
    rfc_message_id: str | None = None,
    idempotency_key: str | None = None,
) -> dict[str, Any] | None:
    """Return existing split group + child IDs if either unique key already exists."""
    ensure_split_group_tables(conn)
    tid = str(tenant_id or "default")
    row = None
    if rfc_message_id and str(rfc_message_id).strip():
        row = conn.execute(
            "SELECT * FROM split_parent_groups WHERE tenant_id = ? AND rfc_message_id = ? LIMIT 1;",
            (tid, str(rfc_message_id).strip()),
        ).fetchone()
    if row is None and idempotency_key and str(idempotency_key).strip():
        row = conn.execute(
            "SELECT * FROM split_parent_groups WHERE tenant_id = ? AND idempotency_key = ? LIMIT 1;",
            (tid, str(idempotency_key).strip()),
        ).fetchone()
    if row is None:
        return None
    gid = str(row["group_id"])
    children = conn.execute(
        """
        SELECT complaint_id, ticket_code, final_dept, ticket_status, clause_index
        FROM ticket_enterprise_meta
        WHERE split_group_id = ? AND is_deleted = 0
        ORDER BY COALESCE(clause_index, 999) ASC, complaint_id ASC;
        """,
        (gid,),
    ).fetchall()
    return {
        "group_id": gid,
        "tenant_id": str(row["tenant_id"]),
        "derived_status": str(row["derived_status"]),
        "child_count": len(children),
        "child_ticket_ids": [str(c["ticket_code"]) for c in children],
        "child_complaint_ids": [int(c["complaint_id"]) for c in children],
        "children": [
            {
                "complaint_id": int(c["complaint_id"]),
                "ticket_id": str(c["ticket_code"]),
                "department": str(c["final_dept"]),
                "status": str(c["ticket_status"]),
                "clause_index": int(c["clause_index"] or (i + 1)),
            }
            for i, c in enumerate(children)
        ],
        "telemetry": json.loads(str(row["telemetry_json"] or "{}")),
        "duplicate": True,
    }


def insert_split_group_header(
    conn: sqlite3.Connection,
    *,
    group_id: str | None = None,
    tenant_id: str = "default",
    rfc_message_id: str | None = None,
    idempotency_key: str | None = None,
    subject_masked: str = "",
    sender_enc: str = "",
    sender_hash: str = "",
    pii_record_uid: str = "",
    child_count: int = 2,
    telemetry: dict[str, Any] | None = None,
    now_iso: str | None = None,
) -> str:
    """Insert a split_parent_groups header row inside caller's transaction."""
    ensure_split_group_tables(conn)
    gid = group_id or f"SG-{uuid.uuid4().hex[:10].upper()}"
    ts = now_iso or _utc_now_iso()
    safe_subj = mask_text(str(subject_masked or "")).masked_text[:240]
    if "@" in safe_subj:
        safe_subj = safe_subj.replace("@", "[at]")
    conn.execute(
        """
        INSERT INTO split_parent_groups (
            group_id, tenant_id, rfc_message_id, idempotency_key,
            subject_masked, sender_enc, sender_hash, pii_record_uid,
            derived_status, child_count, telemetry_json, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', ?, ?, ?, ?);
        """,
        (
            gid,
            str(tenant_id or "default"),
            str(rfc_message_id).strip() if (rfc_message_id and str(rfc_message_id).strip()) else None,
            str(idempotency_key).strip() if (idempotency_key and str(idempotency_key).strip()) else None,
            safe_subj,
            str(sender_enc or ""),
            str(sender_hash or ""),
            str(pii_record_uid or ""),
            int(child_count),
            json.dumps(telemetry or {}, ensure_ascii=False),
            ts,
            ts,
        ),
    )
    return gid


def attach_child_to_split_group(
    conn: sqlite3.Connection,
    *,
    complaint_id: int,
    split_group_id: str,
    clause_index: int,
    clause_excerpt: str,
) -> None:
    """Link a canonical ticket_enterprise_meta row to its split parent group with masked excerpt."""
    ensure_split_group_tables(conn)
    safe_exc = mask_text(str(clause_excerpt or "")).masked_text[:280]
    if "@" in safe_exc:
        safe_exc = safe_exc.replace("@", "[at]")
    conn.execute(
        """
        UPDATE ticket_enterprise_meta
        SET split_group_id = ?, clause_index = ?, clause_excerpt = ?
        WHERE complaint_id = ?;
        """,
        (str(split_group_id), int(clause_index), safe_exc, int(complaint_id)),
    )


def derive_parent_status(child_statuses: list[str], *, prior_status: str = "OPEN", event_hint: str | None = None) -> str:
    """Pure deterministic parent state derivation from child ticket statuses."""
    if not child_statuses:
        return "OPEN"
    norm = [str(s or "").upper() for s in child_statuses]
    n_res = sum(1 for s in norm if s in _RESOLVED_CHILD_STATES)
    n_tot = len(norm)
    if n_res == n_tot:
        return "RESOLVED"
    if event_hint == "REOPENED" or any(s == "REOPENED" for s in norm):
        if n_res > 0 and event_hint != "REOPENED":
            return "PARTIALLY_RESOLVED"
        return "REOPENED"
    if n_res > 0:
        return "PARTIALLY_RESOLVED"
    return "OPEN"


def sync_split_group_status(
    conn: sqlite3.Connection,
    *,
    group_id: str,
    actor_name: str,
    actor_role: str,
    event_hint: str | None = None,
    now_iso: str | None = None,
) -> dict[str, Any] | None:
    """Recompute derived_status from active children & emit HMAC audit event on transitions."""
    from api.enterprise import record_audit_event

    ensure_split_group_tables(conn)
    grp = conn.execute(
        "SELECT group_id, derived_status, child_count FROM split_parent_groups WHERE group_id = ? LIMIT 1;",
        (str(group_id),),
    ).fetchone()
    if grp is None:
        return None
    children = conn.execute(
        """
        SELECT complaint_id, ticket_code, final_dept, ticket_status
        FROM ticket_enterprise_meta
        WHERE split_group_id = ? AND is_deleted = 0
        ORDER BY COALESCE(clause_index, 999) ASC, complaint_id ASC;
        """,
        (str(group_id),),
    ).fetchall()
    child_statuses = [str(c["ticket_status"]) for c in children]
    prev_status = str(grp["derived_status"]).upper()
    new_status = derive_parent_status(child_statuses, prior_status=prev_status, event_hint=event_hint)
    n_res = sum(1 for s in child_statuses if s.upper() in _RESOLVED_CHILD_STATES)
    n_tot = len(children)
    ts = now_iso or _utc_now_iso()

    conn.execute(
        "UPDATE split_parent_groups SET derived_status = ?, child_count = ?, updated_at = ? WHERE group_id = ?;",
        (new_status, n_tot, ts, str(group_id)),
    )

    if new_status != prev_status or event_hint == "REOPENED":
        ev_map = {
            "PARTIALLY_RESOLVED": "MULTI_INTENT_PARTIAL_RESOLVED",
            "RESOLVED": "MULTI_INTENT_FULLY_RESOLVED",
            "REOPENED": "MULTI_INTENT_REOPENED",
            "OPEN": "MULTI_INTENT_STATUS_UPDATED",
        }
        ev_type = ev_map.get(new_status, "MULTI_INTENT_STATUS_UPDATED")
        record_audit_event(
            conn,
            actor_name=actor_name,
            actor_role=actor_role,
            event_type=ev_type,
            target_id=str(group_id),
            target_dept="ALL",
            outcome="SUCCESS",
            summary=f"Split group {group_id} transitioned {prev_status} -> {new_status} ({n_res}/{n_tot} resolved)",
            metadata={
                "group_id": str(group_id),
                "prev_status": prev_status,
                "new_status": new_status,
                "resolved_count": n_res,
                "child_count": n_tot,
                "children": [str(c["ticket_code"]) for c in children],
            },
            timestamp=ts,
        )

    return {
        "group_id": str(group_id),
        "prev_status": prev_status,
        "derived_status": new_status,
        "resolved_count": n_res,
        "child_count": n_tot,
    }


def get_ticket_split_context(conn: sqlite3.Connection, complaint_id: int) -> dict[str, Any] | None:
    """Return sanitized split-group context for a single ticket (zero sibling body/excerpt/PII!)."""
    ensure_split_group_tables(conn)
    row = conn.execute(
        """
        SELECT m.split_group_id, m.clause_index, g.derived_status, g.child_count, g.telemetry_json
        FROM ticket_enterprise_meta m
        LEFT JOIN split_parent_groups g ON g.group_id = m.split_group_id
        WHERE m.complaint_id = ? AND m.is_deleted = 0
        LIMIT 1;
        """,
        (int(complaint_id),),
    ).fetchone()
    if row is None or not row["split_group_id"]:
        return None
    gid = str(row["split_group_id"])
    siblings = conn.execute(
        """
        SELECT complaint_id, ticket_code, final_dept, ticket_status, clause_index
        FROM ticket_enterprise_meta
        WHERE split_group_id = ? AND is_deleted = 0
        ORDER BY COALESCE(clause_index, 999) ASC, complaint_id ASC;
        """,
        (gid,),
    ).fetchall()
    total = max(int(row["child_count"] or 0), len(siblings))
    resolved_count = sum(1 for s in siblings if str(s["ticket_status"]).upper() in _RESOLVED_CHILD_STATES)
    k = int(row["clause_index"] or 1)
    telemetry = json.loads(str(row["telemetry_json"] or "{}"))
    return {
        "split_group_id": gid,
        "clause_index": k,
        "clause_total": total,
        "derived_status": str(row["derived_status"] or "OPEN"),
        "resolved_count": resolved_count,
        "telemetry": {
            "d_js": float(telemetry.get("d_js", 0.0) or 0.0),
            "delta_h": float(telemetry.get("delta_h", 0.0) or 0.0),
            "dp_gain": float(telemetry.get("dp_gain", 0.0) or 0.0),
            "k_selected": int(telemetry.get("k_selected", total) or total),
            "latency_ms": float(telemetry.get("latency_ms", 0.0) or 0.0),
        },
        # Strictly sanitized sibling summary — NO sibling subject, body, excerpt, or sender PII!
        "linked_siblings": [
            {
                "ticket_id": str(s["ticket_code"]),
                "department": str(s["final_dept"]),
                "status": str(s["ticket_status"]),
                "clause_index": int(s["clause_index"] or (i + 1)),
                "is_self": int(s["complaint_id"]) == int(complaint_id),
            }
            for i, s in enumerate(siblings)
        ],
    }


def list_split_groups(conn: sqlite3.Connection, *, limit: int = 50) -> list[dict[str, Any]]:
    """Admin-only list of split parent groups with zero plaintext PII."""
    ensure_split_group_tables(conn)
    rows = conn.execute(
        """
        SELECT group_id, tenant_id, subject_masked, derived_status, child_count,
               telemetry_json, created_at, updated_at
        FROM split_parent_groups
        ORDER BY created_at DESC
        LIMIT ?;
        """,
        (max(1, min(int(limit), 200)),),
    ).fetchall()
    out: list[dict[str, Any]] = []
    for r in rows:
        gid = str(r["group_id"])
        children = conn.execute(
            """
            SELECT complaint_id, ticket_code, final_dept, ticket_status, priority_level, clause_index, clause_excerpt
            FROM ticket_enterprise_meta
            WHERE split_group_id = ? AND is_deleted = 0
            ORDER BY COALESCE(clause_index, 999) ASC, complaint_id ASC;
            """,
            (gid,),
        ).fetchall()
        n_res = sum(1 for c in children if str(c["ticket_status"]).upper() in _RESOLVED_CHILD_STATES)
        out.append(
            {
                "group_id": gid,
                "tenant_id": str(r["tenant_id"]),
                "subject_masked": str(r["subject_masked"]),
                "derived_status": str(r["derived_status"]),
                "resolved_count": n_res,
                "child_count": len(children),
                "telemetry": json.loads(str(r["telemetry_json"] or "{}")),
                "created_at": str(r["created_at"]),
                "updated_at": str(r["updated_at"]),
                "children": [
                    {
                        "complaint_id": int(c["complaint_id"]),
                        "ticket_id": str(c["ticket_code"]),
                        "department": str(c["final_dept"]),
                        "status": str(c["ticket_status"]),
                        "priority_level": str(c["priority_level"]),
                        "clause_index": int(c["clause_index"] or (i + 1)),
                        "clause_excerpt": str(c["clause_excerpt"] or ""),
                    }
                    for i, c in enumerate(children)
                ],
            }
        )
    return out


def get_split_group_detail(conn: sqlite3.Connection, group_id: str) -> dict[str, Any] | None:
    """Admin-only detail for one split parent group (zero plaintext PII)."""
    ensure_split_group_tables(conn)
    r = conn.execute(
        """
        SELECT group_id, tenant_id, rfc_message_id, idempotency_key, subject_masked,
               derived_status, child_count, telemetry_json, created_at, updated_at
        FROM split_parent_groups WHERE group_id = ? LIMIT 1;
        """,
        (str(group_id),),
    ).fetchone()
    if r is None:
        return None
    children = conn.execute(
        """
        SELECT complaint_id, ticket_code, final_dept, ticket_status, priority_level, clause_index, clause_excerpt
        FROM ticket_enterprise_meta
        WHERE split_group_id = ? AND is_deleted = 0
        ORDER BY COALESCE(clause_index, 999) ASC, complaint_id ASC;
        """,
        (str(group_id),),
    ).fetchall()
    n_res = sum(1 for c in children if str(c["ticket_status"]).upper() in _RESOLVED_CHILD_STATES)
    return {
        "group_id": str(r["group_id"]),
        "tenant_id": str(r["tenant_id"]),
        "rfc_message_id": r["rfc_message_id"],
        "idempotency_key": r["idempotency_key"],
        "subject_masked": str(r["subject_masked"]),
        "derived_status": str(r["derived_status"]),
        "resolved_count": n_res,
        "child_count": len(children),
        "telemetry": json.loads(str(r["telemetry_json"] or "{}")),
        "created_at": str(r["created_at"]),
        "updated_at": str(r["updated_at"]),
        "children": [
            {
                "complaint_id": int(c["complaint_id"]),
                "ticket_id": str(c["ticket_code"]),
                "department": str(c["final_dept"]),
                "status": str(c["ticket_status"]),
                "priority_level": str(c["priority_level"]),
                "clause_index": int(c["clause_index"] or (i + 1)),
                "clause_excerpt": str(c["clause_excerpt"] or ""),
            }
            for i, c in enumerate(children)
        ],
    }
