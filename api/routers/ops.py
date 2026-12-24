"""HITL SOP approval/edit, officer overrides, spikes, LexRank summaries & activity feed (Phase 7, Step 7.2)."""

from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response, status
from fastapi.responses import JSONResponse

from api.auth import (
    ROLE_TRIAGE_ADMIN,
    AuthenticatedOfficer,
    enforce_department_access,
    get_current_officer,
    require_triage_admin,
)
from api.schemas import (
    DraftDecisionRequest,
    DraftDecisionResponse,
    SpikeAckRequest,
    TicketOverrideRequest,
    TicketOverrideResponse,
    TicketResolveRequest,
    TicketResolveResponse,
)
from api.state import AppState, compute_etag
from config.settings import IT_DEPARTMENTS
from core.db_ops import execute_write_with_retry, load_v2_intelligence
from core.pii_masker import mask_text
from core.sop_drafter import transition_draft_approval
from core.spike_detector import (
    get_active_spike_levels_from_sqlite,
    persist_spike_alerts,
    scan_sqlite_complaints,
)
from core.summarizer import summarize_cluster_from_sqlite

router = APIRouter(prefix="/api/v1", tags=["ops"])

_INTERNAL_ALIAS_RE = re.compile(r"(?i)\b[A-Za-z0-9._%+-]+@nexora\.internal\b")
_BIDI_RE = re.compile(r"[\u202a-\u202e\u2066-\u2069]")
_XSS_TMPL_RE = re.compile(
    r"(?i)(?:<\s*/?\s*script\b|javascript:|onerror\s*=|onload\s*=|\{\{|\}\}|\{%|%\}|\$\{)"
)
_SECURITY_HOLD_MARKERS: tuple[str, ...] = (
    "Security Escalation [",
    "SECURITY_HOLD_ESCALATION",
    "soc-incident@nexora.internal",
)
_ACTION_MAP: dict[str, str] = {
    "APPROVE": "APPROVED",
    "EDIT_AND_APPROVE": "EDITED_APPROVED",
    "REJECT": "REJECTED",
}


def validate_officer_text_safe(
    field_name: str,
    text: str,
    *,
    allow_newlines: bool = True,
    allow_internal_alias: bool = False,
) -> str:
    """Multi-layer SecOps officer input firewall (PII + CRLF + XSS/Template + BiDi -> 422)."""
    if not isinstance(text, str):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Invalid text type for '{field_name}'.",
        )
    if not allow_newlines and any(ch in text for ch in ("\r", "\n", "\x00")):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"CRLF or NUL characters forbidden in '{field_name}'.",
        )
    if "\x00" in text:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"NUL character forbidden in '{field_name}'.",
        )
    if _BIDI_RE.search(text):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"BiDi override characters forbidden in '{field_name}'.",
        )
    if _XSS_TMPL_RE.search(text):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Potential script or template injection rejected in '{field_name}'.",
        )
    check_str = _INTERNAL_ALIAS_RE.sub("[INTERNAL_ALIAS]", text) if allow_internal_alias else text
    m = mask_text(check_str)
    if m.redaction_count > 0:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Raw PII detected in officer input; redact before saving.",
        )
    return text.strip()


def _draft_etag(draft_id: int, draft_text: str, draft_status: str) -> str:
    return compute_etag({"draft_id": int(draft_id), "status": str(draft_status), "text": str(draft_text)})


def _current_draft_status(conn: sqlite3.Connection, draft_id: int, complaint_id: int, officer_approved: int) -> str:
    if int(officer_approved) == 1:
        row = conn.execute(
            """
            SELECT action_type FROM audit_logs
            WHERE complaint_id = ? AND action_type IN ('DRAFT_APPROVED', 'DRAFT_EDITED_APPROVED')
            AND old_value LIKE ? ORDER BY log_id DESC LIMIT 1;
            """,
            (int(complaint_id), f"draft_id={int(draft_id)}|%"),
        ).fetchone()
        return "EDITED_APPROVED" if (row and row["action_type"] == "DRAFT_EDITED_APPROVED") else "APPROVED"
    rej = conn.execute(
        """
        SELECT 1 FROM audit_logs
        WHERE complaint_id = ? AND action_type = 'DRAFT_REJECTED'
        AND old_value LIKE ? LIMIT 1;
        """,
        (int(complaint_id), f"draft_id={int(draft_id)}|%"),
    ).fetchone()
    return "REJECTED" if rej is not None else "PENDING_APPROVAL"


def _compute_live_ticket_etag(reader: sqlite3.Connection, complaint_id: int) -> str:
    row = reader.execute(
        """
        SELECT complaint_id, email_id, masked_subject, masked_body,
               predicted_dept, final_dept, routing_status, priority_level,
               priority_score, priority_breakdown_json, ticket_status,
               max_centroid_sim, created_at, updated_at
        FROM complaints WHERE complaint_id = ?;
        """,
        (int(complaint_id),),
    ).fetchone()
    d_row = reader.execute(
        """
        SELECT draft_id, sop_id, draft_mode, draft_text, similarity_score, officer_approved, created_at
        FROM reply_drafts WHERE complaint_id = ? ORDER BY draft_id DESC LIMIT 1;
        """,
        (int(complaint_id),),
    ).fetchone()
    a_rows = reader.execute(
        """
        SELECT log_id, action_type, old_value, new_value, reason, timestamp
        FROM audit_logs WHERE complaint_id = ? ORDER BY log_id DESC LIMIT 20;
        """,
        (int(complaint_id),),
    ).fetchall()
    draft_etag_val: str | None = None
    if d_row is not None:
        d_status = _current_draft_status(
            reader, int(d_row["draft_id"]), int(complaint_id), int(d_row["officer_approved"])
        )
        draft_etag_val = _draft_etag(int(d_row["draft_id"]), str(d_row["draft_text"]), d_status)

    payload = {
        "complaint_id": int(row["complaint_id"]),
        "email_id": int(row["email_id"]),
        "masked_subject": str(row["masked_subject"]),
        "masked_body": str(row["masked_body"]),
        "predicted_dept": str(row["predicted_dept"]),
        "final_dept": None if row["final_dept"] is None else str(row["final_dept"]),
        "routing_status": str(row["routing_status"]),
        "priority_level": str(row["priority_level"]),
        "priority_score": float(row["priority_score"]),
        "priority_breakdown": json.loads(str(row["priority_breakdown_json"] or "{}")),
        "ticket_status": str(row["ticket_status"]),
        "max_centroid_sim": float(row["max_centroid_sim"]),
        "created_at": str(row["created_at"]),
        "updated_at": str(row["updated_at"]),
        "draft": (
            None
            if d_row is None
            else {
                "draft_id": int(d_row["draft_id"]),
                "sop_id": None if d_row["sop_id"] is None else int(d_row["sop_id"]),
                "draft_mode": str(d_row["draft_mode"]),
                "draft_text": str(d_row["draft_text"]),
                "similarity_score": float(d_row["similarity_score"]),
                "officer_approved": bool(d_row["officer_approved"]),
                "created_at": str(d_row["created_at"]),
            }
        ),
        "draft_etag": draft_etag_val,
        "audit_logs": [
            {
                "log_id": int(a["log_id"]),
                "action_type": str(a["action_type"]),
                "old_value": a["old_value"],
                "new_value": a["new_value"],
                "reason": str(a["reason"]),
                "timestamp": str(a["timestamp"]),
            }
            for a in a_rows
        ],
        "v2_intelligence": load_v2_intelligence(reader, int(complaint_id)),
    }
    return compute_etag(payload)


def _is_security_hold_draft(draft_text: str) -> bool:
    return any(tok in draft_text for tok in _SECURITY_HOLD_MARKERS)


@router.post("/drafts/{draft_id}/decision", response_model=DraftDecisionResponse)
async def decide_draft(
    draft_id: int,
    payload: DraftDecisionRequest,
    request: Request,
    if_match: str | None = Header(default=None, alias="If-Match"),
    officer: AuthenticatedOfficer = Depends(get_current_officer),
) -> Any:
    state: AppState = request.app.state.app_state
    rid = getattr(request.state, "request_id", None)
    reader = state.pool.get_reader()
    row = reader.execute(
        """
        SELECT d.draft_id, d.complaint_id, d.draft_text, d.officer_approved,
               c.predicted_dept, c.final_dept
        FROM reply_drafts d
        JOIN complaints c ON c.complaint_id = d.complaint_id
        WHERE d.draft_id = ?;
        """,
        (int(draft_id),),
    ).fetchone()
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Draft not found.")

    eff_dept = str(row["final_dept"] or row["predicted_dept"])
    enforce_department_access(
        officer, eff_dept, state, rid, complaint_id=int(row["complaint_id"]), resource_ref=f"draft:{draft_id}"
    )

    clean_reason = validate_officer_text_safe("reason", payload.reason, allow_newlines=False)
    clean_subj = (
        validate_officer_text_safe("edited_subject", payload.edited_subject, allow_newlines=False, allow_internal_alias=True)
        if payload.edited_subject is not None
        else None
    )
    clean_body = (
        validate_officer_text_safe("edited_body", payload.edited_body, allow_newlines=True, allow_internal_alias=True)
        if payload.edited_body is not None
        else None
    )

    if payload.action == "REJECT" and (clean_body or clean_subj):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="edited_subject and edited_body are forbidden when action='REJECT'.",
        )
    if payload.action == "EDIT_AND_APPROVE" and not clean_body:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="edited_body is required when action='EDIT_AND_APPROVE'.",
        )

    orig_text = str(row["draft_text"])
    if _is_security_hold_draft(orig_text) and payload.action in ("APPROVE", "EDIT_AND_APPROVE"):
        if not payload.acknowledge_security_hold:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Explicit security hold acknowledgment is required before approving a security escalation draft.",
            )

    prev_status = _current_draft_status(reader, int(draft_id), int(row["complaint_id"]), int(row["officer_approved"]))
    cur_etag = _draft_etag(int(draft_id), orig_text, prev_status)
    if if_match is not None and if_match.strip() != cur_etag:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Stale If-Match ETag on draft.")
    if payload.expected_status is not None and payload.expected_status.strip().upper() != prev_status:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Draft status mismatch: expected '{payload.expected_status}', actual '{prev_status}'.",
        )

    final_edit_text: str | None = None
    if payload.action == "EDIT_AND_APPROVE":
        final_edit_text = f"Subject: {clean_subj}\n\n{clean_body}" if clean_subj else str(clean_body)

    mapped_action = _ACTION_MAP[payload.action]
    writer = state.pool.get_writer()
    try:
        tx_res = transition_draft_approval(
            writer,
            draft_id=int(draft_id),
            action=mapped_action,
            officer_id=int(officer.db_officer_id),
            edited_body=final_edit_text,
            reason=f"{clean_reason} | sec_ack={bool(payload.acknowledge_security_hold)} | req={rid}",
        )
    except ValueError as exc:
        msg = str(exc)
        if "already" in msg.lower():
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Draft is already finalized.") from exc
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail="Draft transition rejected.") from exc

    updated_text = writer.execute("SELECT draft_text, officer_approved FROM reply_drafts WHERE draft_id = ?;", (int(draft_id),)).fetchone()
    new_text = str(updated_text["draft_text"])
    new_approved = bool(updated_text["officer_approved"])
    try:
        from api.enterprise import ROLE_DISPLAY_NAMES, record_audit_event

        ent_st = "Approved" if payload.action in ("APPROVE", "EDIT_AND_APPROVE") else "Clustered"
        now_ev = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        execute_write_with_retry(
            writer,
            lambda c: (
                c.execute(
                    "UPDATE ticket_enterprise_meta SET ticket_status = ?, updated_at = ? WHERE complaint_id = ?;",
                    (ent_st, now_ev, int(row["complaint_id"])),
                ),
                record_audit_event(
                    c,
                    actor_name=officer.full_name,
                    actor_role=ROLE_DISPLAY_NAMES.get(officer.role, "Officer"),
                    event_type="REPLY_APPROVED" if payload.action in ("APPROVE", "EDIT_AND_APPROVE") else "DEPT_ROUTED",
                    target_id=f"#CP-{int(row['complaint_id']):03d}",
                    target_dept=eff_dept,
                    outcome="SUCCESS",
                    summary=f"{officer.full_name} executed {payload.action} on #CP-{int(row['complaint_id']):03d} reply draft",
                ),
            ),
            config=state.ops_config,
            tracker=state.retry_tracker,
        )
    except Exception:
        pass
    new_etag = _draft_etag(int(draft_id), new_text, mapped_action)

    resp = DraftDecisionResponse(
        draft_id=int(draft_id),
        complaint_id=int(row["complaint_id"]),
        action=payload.action,
        previous_status=prev_status,
        new_status=str(tx_res.get("new_status", mapped_action)),
        officer_approved=new_approved,
        security_hold_acknowledged=bool(payload.acknowledge_security_hold),
        draft_text=new_text,
        etag=new_etag,
        auto_send_attempted=False,
        request_id=rid,
    )
    return JSONResponse(status_code=200, content=resp.model_dump(), headers={"ETag": new_etag})


@router.post("/tickets/{complaint_id}/override", response_model=TicketOverrideResponse)
async def override_ticket(
    complaint_id: int,
    payload: TicketOverrideRequest,
    request: Request,
    if_match: str | None = Header(default=None, alias="If-Match"),
    officer: AuthenticatedOfficer = Depends(get_current_officer),
) -> Any:
    state: AppState = request.app.state.app_state
    rid = getattr(request.state, "request_id", None)
    clean_reason = validate_officer_text_safe("reason", payload.reason, allow_newlines=False)
    reader = state.pool.get_reader()
    row = reader.execute(
        "SELECT complaint_id, predicted_dept, final_dept, priority_level FROM complaints WHERE complaint_id = ?;",
        (int(complaint_id),),
    ).fetchone()
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Ticket not found.")

    old_dept = str(row["final_dept"] or row["predicted_dept"])
    old_prio = str(row["priority_level"])
    enforce_department_access(
        officer, old_dept, state, rid, complaint_id=int(complaint_id), resource_ref=f"override:{complaint_id}"
    )

    if if_match is not None:
        cur_etag = _compute_live_ticket_etag(reader, int(complaint_id))
        if if_match.strip() != cur_etag:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Stale If-Match ETag on ticket.")

    new_dept = str(payload.new_department or old_dept)
    new_prio = str(payload.new_priority_level or old_prio)
    if new_dept == old_dept and new_prio == old_prio:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Override must change department and/or priority level.",
        )

    now_s = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    writer = state.pool.get_writer()

    def _apply(c: sqlite3.Connection) -> None:
        c.execute(
            "UPDATE complaints SET final_dept = ?, priority_level = ?, updated_at = ? WHERE complaint_id = ?;",
            (new_dept, new_prio, now_s, int(complaint_id)),
        )
        c.execute(
            """
            INSERT INTO audit_logs (complaint_id, officer_id, action_type, old_value, new_value, reason, timestamp)
            VALUES (?, ?, 'DEPT_OVERRIDE', ?, ?, ?, ?);
            """,
            (
                int(complaint_id),
                int(officer.db_officer_id),
                f"dept={old_dept}|prio={old_prio}",
                f"dept={new_dept}|prio={new_prio}",
                f"{clean_reason} | req={rid}",
                now_s,
            ),
        )
        c.execute(
            """
            INSERT INTO feedback_queue (complaint_id, officer_id, corrected_dept, corrected_priority, used_for_retraining, created_at)
            VALUES (?, ?, ?, ?, 0, ?);
            """,
            (
                int(complaint_id),
                int(officer.db_officer_id),
                new_dept if new_dept != old_dept else None,
                new_prio if new_prio != old_prio else None,
                now_s,
            ),
        )

    execute_write_with_retry(writer, _apply, config=state.ops_config, tracker=state.retry_tracker)
    try:
        from api.enterprise import DEPT_SHORT_NAMES, ROLE_DISPLAY_NAMES, record_audit_event

        execute_write_with_retry(
            writer,
            lambda c: (
                c.execute(
                    "UPDATE ticket_enterprise_meta SET final_dept = ?, priority_level = ?, routing_status = 'OVERRIDDEN', routing_mode = 'Override', updated_at = ? WHERE complaint_id = ?;",
                    (new_dept, new_prio, now_s, int(complaint_id)),
                ),
                record_audit_event(
                    c,
                    actor_name=officer.full_name,
                    actor_role=ROLE_DISPLAY_NAMES.get(officer.role, "Officer"),
                    event_type="DEPT_OVERRIDDEN",
                    target_id=f"#CP-{int(complaint_id):03d}",
                    target_dept=new_dept,
                    outcome="SUCCESS",
                    summary=f"{officer.full_name} reassigned #CP-{int(complaint_id):03d} from {DEPT_SHORT_NAMES.get(old_dept, old_dept)} to {DEPT_SHORT_NAMES.get(new_dept, new_dept)} — {clean_reason}",
                    metadata={
                        "complaint_id": int(complaint_id),
                        "previous_department": old_dept,
                        "new_department": new_dept,
                        "previous_priority": old_prio,
                        "new_priority": new_prio,
                    },
                    reversible=True,
                ),
            ),
            config=state.ops_config,
            tracker=state.retry_tracker,
        )
    except Exception:
        pass
    new_etag = _compute_live_ticket_etag(state.pool.get_reader(), int(complaint_id))
    resp = TicketOverrideResponse(
        complaint_id=int(complaint_id),
        old_department=old_dept,
        new_department=new_dept,
        old_priority_level=old_prio,
        new_priority_level=new_prio,
        etag=new_etag,
        request_id=rid,
    )
    return JSONResponse(status_code=200, content=resp.model_dump(), headers={"ETag": new_etag})


@router.post("/tickets/{complaint_id}/resolve", response_model=TicketResolveResponse)
async def resolve_ticket(
    complaint_id: int,
    payload: TicketResolveRequest,
    request: Request,
    if_match: str | None = Header(default=None, alias="If-Match"),
    officer: AuthenticatedOfficer = Depends(get_current_officer),
) -> Any:
    state: AppState = request.app.state.app_state
    rid = getattr(request.state, "request_id", None)
    clean_note = validate_officer_text_safe("resolution_note", payload.resolution_note, allow_newlines=False)
    reader = state.pool.get_reader()
    row = reader.execute(
        "SELECT complaint_id, predicted_dept, final_dept, ticket_status FROM complaints WHERE complaint_id = ?;",
        (int(complaint_id),),
    ).fetchone()
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Ticket not found.")

    eff_dept = str(row["final_dept"] or row["predicted_dept"])
    enforce_department_access(
        officer, eff_dept, state, rid, complaint_id=int(complaint_id), resource_ref=f"resolve:{complaint_id}"
    )

    prev_st = str(row["ticket_status"])
    if prev_st == "RESOLVED":
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Ticket is already resolved.")

    if if_match is not None:
        cur_etag = _compute_live_ticket_etag(reader, int(complaint_id))
        if if_match.strip() != cur_etag:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Stale If-Match ETag on ticket.")

    now_s = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    writer = state.pool.get_writer()

    def _apply(c: sqlite3.Connection) -> None:
        c.execute(
            "UPDATE complaints SET ticket_status = 'RESOLVED', updated_at = ? WHERE complaint_id = ?;",
            (now_s, int(complaint_id)),
        )
        c.execute(
            """
            INSERT INTO audit_logs (complaint_id, officer_id, action_type, old_value, new_value, reason, timestamp)
            VALUES (?, ?, 'TICKET_RESOLVED', ?, 'RESOLVED', ?, ?);
            """,
            (int(complaint_id), int(officer.db_officer_id), prev_st, f"{clean_note} | req={rid}", now_s),
        )

    execute_write_with_retry(writer, _apply, config=state.ops_config, tracker=state.retry_tracker)
    try:
        from api.enterprise import ROLE_DISPLAY_NAMES, record_audit_event

        execute_write_with_retry(
            writer,
            lambda c: (
                c.execute(
                    "UPDATE ticket_enterprise_meta SET ticket_status = 'Resolved', updated_at = ? WHERE complaint_id = ?;",
                    (now_s, int(complaint_id)),
                ),
                record_audit_event(
                    c,
                    actor_name=officer.full_name,
                    actor_role=ROLE_DISPLAY_NAMES.get(officer.role, "Officer"),
                    event_type="REPLY_APPROVED",
                    target_id=f"#CP-{int(complaint_id):03d}",
                    target_dept=eff_dept,
                    outcome="SUCCESS",
                    summary=f"{officer.full_name} marked #CP-{int(complaint_id):03d} Resolved — {clean_note}",
                ),
            ),
            config=state.ops_config,
            tracker=state.retry_tracker,
        )
    except Exception:
        pass
    new_etag = _compute_live_ticket_etag(state.pool.get_reader(), int(complaint_id))
    resp = TicketResolveResponse(
        complaint_id=int(complaint_id),
        previous_ticket_status=prev_st,
        new_ticket_status="RESOLVED",
        etag=new_etag,
        request_id=rid,
    )
    return JSONResponse(status_code=200, content=resp.model_dump(), headers={"ETag": new_etag})


@router.get("/spikes")
async def list_spikes(
    request: Request,
    department: str | None = Query(default=None),
    active_only: bool = Query(default=True),
    limit: int = Query(default=50, ge=1, le=200),
    if_none_match: str | None = Header(default=None, alias="If-None-Match"),
    officer: AuthenticatedOfficer = Depends(get_current_officer),
) -> Any:
    state: AppState = request.app.state.app_state
    rid = getattr(request.state, "request_id", None)
    if officer.role == ROLE_TRIAGE_ADMIN:
        eff_dept = department
    else:
        if department is not None:
            enforce_department_access(officer, department, state, rid, resource_ref="spikes_list")
        eff_dept = officer.department
    if eff_dept is not None and eff_dept not in IT_DEPARTMENTS:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid department filter.")

    reader = state.pool.get_reader()
    st_filter = "WHERE s.status IN ('OPEN', 'ACKNOWLEDGED')" if active_only else ""
    rows = reader.execute(
        f"""
        SELECT s.alert_id, s.cluster_id, s.window_start, s.window_end,
               s.unique_sender_count, s.raw_email_count, s.baseline_mean,
               s.baseline_std, s.z_score, s.status, s.created_at,
               c.label_name
        FROM spike_alerts s
        JOIN clusters c ON c.cluster_id = s.cluster_id
        {st_filter}
        ORDER BY s.alert_id DESC
        LIMIT ?;
        """,
        (int(limit),),
    ).fetchall()
    items = []
    for r in rows:
        cid = int(r["cluster_id"])
        dom_dept = state.cluster_dept_map.get(cid, "UNMAPPED")
        if eff_dept is not None and dom_dept != eff_dept:
            continue
        items.append(
            {
                "alert_id": int(r["alert_id"]),
                "cluster_id": cid,
                "cluster_label": str(r["label_name"]),
                "dominant_department": dom_dept,
                "window_start": str(r["window_start"]),
                "window_end": str(r["window_end"]),
                "unique_sender_count": int(r["unique_sender_count"]),
                "raw_email_count": int(r["raw_email_count"]),
                "baseline_mean": float(r["baseline_mean"]),
                "baseline_std": float(r["baseline_std"]),
                "z_score": float(r["z_score"]),
                "status": str(r["status"]),
                "created_at": str(r["created_at"]),
            }
        )
    payload = {"items": items, "count": len(items), "department_scope": eff_dept or "ALL"}
    etag = compute_etag(payload)
    if if_none_match and if_none_match.strip() == etag:
        return Response(status_code=status.HTTP_304_NOT_MODIFIED, headers={"ETag": etag})
    return JSONResponse(status_code=200, content=payload, headers={"ETag": etag})


@router.post("/spikes/scan")
async def trigger_spike_scan(
    request: Request,
    lookback_hours: int = Query(default=48, ge=6, le=720),
    admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> dict[str, Any]:
    state: AppState = request.app.state.app_state
    rid = getattr(request.state, "request_id", None)

    def _scan() -> dict[str, Any]:
        writer = state.pool.get_writer()
        alerts = scan_sqlite_complaints(writer, lookback_hours=int(lookback_hours), include_global_rollup=True)
        inserted = persist_spike_alerts(writer, alerts, only_alerts=True)
        levels = get_active_spike_levels_from_sqlite(writer)
        return {
            "alerts_detected": int(sum(1 for a in alerts if a.is_alert)),
            "alerts_persisted": int(inserted),
            "active_spike_levels": {str(k): str(v) for k, v in levels.items()},
            "alerts": [a.to_dict() for a in alerts if a.is_alert],
        }

    out = await state.admission.run(_scan)
    state.record_security_audit(
        action_type="SPIKE_SCAN_EXECUTED",
        officer_id=admin.officer_id,
        db_officer_id=admin.db_officer_id,
        complaint_id=None,
        reason=f"detected={out['alerts_detected']} persisted={out['alerts_persisted']}",
        request_id=rid,
    )
    return out


@router.post("/spikes/{alert_id}/acknowledge")
async def acknowledge_spike(
    alert_id: int,
    payload: SpikeAckRequest,
    request: Request,
    officer: AuthenticatedOfficer = Depends(get_current_officer),
) -> dict[str, Any]:
    state: AppState = request.app.state.app_state
    rid = getattr(request.state, "request_id", None)
    clean_note = validate_officer_text_safe("note", payload.note, allow_newlines=False)
    reader = state.pool.get_reader()
    row = reader.execute(
        "SELECT alert_id, cluster_id, status FROM spike_alerts WHERE alert_id = ?;",
        (int(alert_id),),
    ).fetchone()
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Spike alert not found.")

    dom_dept = state.cluster_dept_map.get(int(row["cluster_id"]), "UNMAPPED")
    enforce_department_access(officer, dom_dept, state, rid, resource_ref=f"spike:{alert_id}")

    old_st = str(row["status"])
    if old_st == "RESOLVED":
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Spike alert is already resolved.")
    new_st = "RESOLVED" if payload.mark_resolved else "ACKNOWLEDGED"

    writer = state.pool.get_writer()
    execute_write_with_retry(
        writer,
        lambda c: c.execute(
            "UPDATE spike_alerts SET status = ?, acknowledged_by_officer_id = ? WHERE alert_id = ?;",
            (new_st, int(officer.db_officer_id), int(alert_id)),
        ),
        config=state.ops_config,
        tracker=state.retry_tracker,
    )
    act = "SPIKE_RESOLVED" if payload.mark_resolved else "SPIKE_ACKNOWLEDGED"
    state.record_security_audit(
        action_type=act,
        officer_id=officer.officer_id,
        db_officer_id=officer.db_officer_id,
        complaint_id=None,
        old_value=old_st,
        new_value=new_st,
        reason=f"alert_id={alert_id} | {clean_note}",
        request_id=rid,
    )
    return {"alert_id": int(alert_id), "old_status": old_st, "new_status": new_st, "request_id": rid}


@router.get("/clusters/{cluster_id}/summary")
async def cluster_summary(
    cluster_id: int,
    request: Request,
    lookback_hours: int = Query(default=24, ge=1, le=720),
    max_sentences: int = Query(default=4, ge=1, le=8),
    if_none_match: str | None = Header(default=None, alias="If-None-Match"),
    officer: AuthenticatedOfficer = Depends(get_current_officer),
) -> Any:
    state: AppState = request.app.state.app_state
    rid = getattr(request.state, "request_id", None)
    reader = state.pool.get_reader()
    c_row = reader.execute(
        "SELECT cluster_id, label_name FROM clusters WHERE cluster_id = ?;", (int(cluster_id),)
    ).fetchone()
    if c_row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Cluster not found.")

    dom_dept = state.cluster_dept_map.get(int(cluster_id), "UNMAPPED")
    enforce_department_access(officer, dom_dept, state, rid, resource_ref=f"cluster:{cluster_id}")

    def _summarize() -> dict[str, Any]:
        from core.summarizer import LexRankSummarizer, SummarizerConfig

        sm = LexRankSummarizer(SummarizerConfig(max_sentences=int(max_sentences)))
        res = summarize_cluster_from_sqlite(
            state.pool.get_reader(),
            cluster_id=int(cluster_id),
            embedder=state.engine.embedder,
            summarizer=sm,
            lookback_hours=int(lookback_hours),
        )
        d = res.to_dict()
        d["cluster_label"] = str(c_row["label_name"])
        d["dominant_department"] = dom_dept
        d["n_tickets_analyzed"] = int(res.n_input_emails)
        return d

    payload = await state.admission.run(_summarize)
    etag = compute_etag({k: v for k, v in payload.items() if k != "latency_ms"})
    if if_none_match and if_none_match.strip() == etag:
        return Response(status_code=status.HTTP_304_NOT_MODIFIED, headers={"ETag": etag})
    return JSONResponse(status_code=200, content=payload, headers={"ETag": etag})


@router.get("/ops/activity-feed")
async def activity_feed(
    request: Request,
    department: str | None = Query(default=None),
    limit: int = Query(default=30, ge=1, le=100),
    if_none_match: str | None = Header(default=None, alias="If-None-Match"),
    officer: AuthenticatedOfficer = Depends(get_current_officer),
) -> Any:
    state: AppState = request.app.state.app_state
    rid = getattr(request.state, "request_id", None)
    if officer.role == ROLE_TRIAGE_ADMIN:
        eff_dept = department
    else:
        if department is not None:
            enforce_department_access(officer, department, state, rid, resource_ref="activity_feed")
        eff_dept = officer.department
    if eff_dept is not None and eff_dept not in IT_DEPARTMENTS:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid department filter.")

    reader = state.pool.get_reader()
    if eff_dept is not None:
        rows = reader.execute(
            """
            SELECT a.log_id, a.complaint_id, a.action_type, a.old_value, a.new_value,
                   a.reason, a.timestamp, COALESCE(c.final_dept, c.predicted_dept) AS dept
            FROM audit_logs a
            JOIN complaints c ON c.complaint_id = a.complaint_id
            WHERE COALESCE(c.final_dept, c.predicted_dept) = ?
            ORDER BY a.timestamp DESC, a.log_id DESC
            LIMIT ?;
            """,
            (eff_dept, int(limit)),
        ).fetchall()
    else:
        rows = reader.execute(
            """
            SELECT a.log_id, a.complaint_id, a.action_type, a.old_value, a.new_value,
                   a.reason, a.timestamp, COALESCE(c.final_dept, c.predicted_dept) AS dept
            FROM audit_logs a
            JOIN complaints c ON c.complaint_id = a.complaint_id
            ORDER BY a.timestamp DESC, a.log_id DESC
            LIMIT ?;
            """,
            (int(limit),),
        ).fetchall()

    items = [
        {
            "log_id": int(r["log_id"]),
            "complaint_id": int(r["complaint_id"]),
            "department": str(r["dept"]),
            "action_type": str(r["action_type"]),
            "old_value": r["old_value"],
            "new_value": r["new_value"],
            "reason": str(r["reason"]),
            "timestamp": str(r["timestamp"]),
        }
        for r in rows
    ]
    payload = {"department_scope": eff_dept or "ALL", "items": items, "count": len(items)}
    etag = compute_etag(payload)
    if if_none_match and if_none_match.strip() == etag:
        return Response(status_code=status.HTTP_304_NOT_MODIFIED, headers={"ETag": etag})
    return JSONResponse(status_code=200, content=payload, headers={"ETag": etag})
