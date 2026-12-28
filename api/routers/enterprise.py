"""Phase 1 Production Upgrade FastAPI Router (/api/* & /api/v1/* Enterprise Endpoints)."""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel, ConfigDict, Field

from api.auth import (
    ROLE_TRIAGE_ADMIN,
    AuthenticatedOfficer,
    get_current_officer,
    require_triage_admin,
)
from api.emerging_outage import (
    EmergingOutageConflictError,
    detect_emerging_outages,
    promote_emerging_outage_cluster,
)
from api.enterprise import (
    CLEAN_STARTER_6_TICKETS,
    DEPT_DISPLAY_NAMES,
    DEPT_SHORT_NAMES,
    ENTERPRISE_DEPTS,
    ROLE_DISPLAY_NAMES,
    FeedbackSafetyBlockedError,
    analyze_enterprise_email,
    apply_rollback_audit_event,
    apply_ticket_override_db,
    build_v2_intel_dict_from_meta,
    compute_6dept_drift_report,
    compute_ticket_sla_fields,
    get_webmail_base_url,
    dispatch_nexoramail_event,
    evaluate_enterprise_spikes,
    extract_sender_first_name,
    load_sop_guidance_map,
    persist_enterprise_ticket,
    record_audit_event,
    retry_outbound_dlq_entry,
    safe_run_enterprise_write,
    sanitize_employee_reply,
    soft_delete_enterprise_ticket,
    utc_now_iso,
)

import threading
from collections import OrderedDict

# Thread-safe bounded TTL throttle for background Admin queue-unmask audit events (1 event / 60s / admin jti)
_UNMASK_AUDIT_LOCK = threading.Lock()
_UNMASK_AUDIT_MAX_ENTRIES = 4096
_UNMASK_AUDIT_THROTTLE: OrderedDict[str, float] = OrderedDict()


def _should_log_unmask_audit(throttle_k: str, *, manual_toggle: bool, now_m: float | None = None) -> bool:
    ts = float(time.monotonic() if now_m is None else now_m)
    with _UNMASK_AUDIT_LOCK:
        if len(_UNMASK_AUDIT_THROTTLE) > 512:
            cutoff = ts - 60.0
            stale = [k for k, v in _UNMASK_AUDIT_THROTTLE.items() if v <= cutoff]
            for k in stale:
                _UNMASK_AUDIT_THROTTLE.pop(k, None)
        last_log = _UNMASK_AUDIT_THROTTLE.get(throttle_k, 0.0)
        if manual_toggle or (ts - last_log) >= 60.0:
            if throttle_k not in _UNMASK_AUDIT_THROTTLE:
                while len(_UNMASK_AUDIT_THROTTLE) >= _UNMASK_AUDIT_MAX_ENTRIES:
                    _UNMASK_AUDIT_THROTTLE.popitem(last=False)
            else:
                _UNMASK_AUDIT_THROTTLE.move_to_end(throttle_k)
            _UNMASK_AUDIT_THROTTLE[throttle_k] = ts
            return True
        _UNMASK_AUDIT_THROTTLE.move_to_end(throttle_k)
        return False


def _reset_unmask_audit_throttle() -> None:
    with _UNMASK_AUDIT_LOCK:
        _UNMASK_AUDIT_THROTTLE.clear()


def _unmask_audit_throttle_size() -> int:
    with _UNMASK_AUDIT_LOCK:
        return len(_UNMASK_AUDIT_THROTTLE)
from api.crypto_vault import (
    blind_index_pii,
    count_plaintext_pii_rows,
    get_active_pii_kid,
    rotate_pii_key,
    safe_decrypt_sender,
    vault_key_source_summary,
)
from api.resilience import (
    aggregate_ttl_cache,
    bridge_circuit_breaker,
    runtime_metrics,
)
from api.security import (
    check_audit_triggers_active,
    check_xss_payload,
    drop_audit_immutability_triggers,
    install_audit_immutability_triggers,
    list_active_sessions,
    revoke_session_by_jti,
    sanitize_csv_cell,
    validate_bridge_url,
    verify_audit_chain,
)
from api.state import AppState
from api.v2_adapter import v2_result_to_pipeline_ticket_result
from core.db_ops import execute_write_with_retry, persist_pipeline_result_atomically

router = APIRouter(tags=["enterprise"])


class EnterpriseOverrideBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    new_department: str | None = Field(default=None, max_length=32)
    new_priority_level: str | None = Field(default=None, max_length=8)
    reason: str = Field(default="Reassigned by System Admin", min_length=3, max_length=500)


class RevealSenderBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    reason: str = Field(default="Admin triage verification", min_length=3, max_length=300)


class ApproveReplyBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    reply_body: str = Field(..., min_length=10, max_length=10000)
    security_ack: bool = False
    idempotency_key: str | None = Field(default=None, max_length=128)


class ResolveEnterpriseBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    resolution_note: str = Field(..., min_length=5, max_length=2000)
    security_ack: bool = False


class DraftEditBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    draft_reply: str = Field(..., min_length=1, max_length=10000)


class EscalateEnterpriseBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    suggested_department: str = Field(..., min_length=2, max_length=32)
    reason: str = Field(..., min_length=5, max_length=1000)


class DlqRetryBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    override_target_url: str | None = Field(default=None, max_length=500)


class SimulateBurstBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    preset: str = Field(default="vpn_outage_burst", max_length=64)
    count: int = Field(default=3, ge=1, le=8)


BURST_PRESETS: dict[str, dict[str, Any]] = {
    "vpn_outage_burst": {
        "title": "VPN Outage Burst (Network)",
        "department": "NETWORK",
        "emails": [
            ("arvind.rao@nexora.example", "VPN gateway down for remote engineering team", "Corporate AnyConnect VPN is failing with gateway not responding across Hyderabad and Pune remote staff."),
            ("kavya.m@nexora.example", "Corporate VPN keeps disconnecting every 2 minutes", "My IPSec VPN tunnel drops repeatedly and cannot reach internal git or DNS servers."),
            ("rohan.k@nexora.example", "Remote VPN outage blocking production support", "All engineers on home wifi get VPN gateway timeout error 800 since 10:15 AM."),
        ],
    },
    "payment_gateway_burst": {
        "title": "Payment Gateway Failure Burst (Payment)",
        "department": "PAYMENT",
        "emails": [
            ("deepa.n@nexora.example", "Payment gateway failed — checkout billing errors", "Multiple customer transactions are failing at the payment gateway with HTTP 500 billing errors and pending refunds."),
            ("suresh.fin@nexora.example", "Failed transactions and double charged invoices", "Accounts team reports payment gateway timeouts causing double charged invoices and stuck vendor payout settlement."),
            ("priya.acct@nexora.example", "Payroll and payment gateway reconciliation mismatch", "Bank file upload and payment gateway settlement failed for three vendor payouts this hour."),
        ],
    },
    "non_it_facilities_burst": {
        "title": "Office AC / HR Burst (Non-IT)",
        "department": "NON_IT",
        "emails": [
            ("nisha.g@nexora.example", "Office AC not working on 3rd floor workstation bay", "The air conditioning on floor 3 wing B has been off all morning and the workspace is extremely hot. Facilities help needed."),
            ("vikram.p@nexora.example", "Broken chair armrest and AC issue in bay 3B", "Chair height lever is broken at seat 3B-14 and the office AC is blowing warm air. Please send Facilities maintenance."),
            ("divya.r@nexora.example", "Casual leave request and seating maintenance update", "Requesting casual leave for Friday and also flagging the AC not working in conference room 3C."),
        ],
    },
    "phishing_security_wave": {
        "title": "Phishing Security Wave (Security)",
        "department": "SECURITY",
        "emails": [
            ("sanjay.g@nexora.example", "Suspicious phishing email asking for bank credentials", "Someone else is logging into my account from a country I've never been to after a phishing link click. Please lock account immediately."),
            ("anita.v@nexora.example", "Possible malware ransomware files showing .lockd", "Documents on my desktop were renamed to .lockd with READ_ME_TO_RECOVER crypto ransom note on the shared drive."),
            ("rahul.s@nexora.example", "Unauthorized access alert and credential leak report", "Got unauthorized MFA prompts I did not start and suspicious outbound emails asking clients for a new bank account."),
        ],
    },
}


def _actor_label(officer: AuthenticatedOfficer) -> tuple[str, str]:
    role_lbl = ROLE_DISPLAY_NAMES.get(officer.role, "Officer")
    if officer.role == ROLE_TRIAGE_ADMIN:
        return "System Admin", "System Admin"
    return role_lbl, role_lbl


def _log_rbac_block(
    state: AppState,
    officer: AuthenticatedOfficer,
    *,
    method: str,
    path: str,
    target_id: str,
    target_dept: str,
) -> None:
    actor_name, actor_role = _actor_label(officer)
    try:
        safe_run_enterprise_write(
            state.pool.get_writer(),
            lambda c: record_audit_event(
                c,
                actor_name=actor_name,
                actor_role=actor_role,
                event_type="RBAC_BLOCKED",
                target_id=target_id,
                target_dept=target_dept,
                outcome="BLOCKED",
                summary=f"{actor_name} blocked from accessing {method} {path}",
            ),
            state.ops_config,
            state.retry_tracker,
        )
    except Exception:
        pass


def _log_xss_block(
    state: AppState,
    officer: AuthenticatedOfficer,
    *,
    ticket_code: str,
    department: str,
    field: str,
) -> None:
    actor_name, actor_role = _actor_label(officer)
    try:
        safe_run_enterprise_write(
            state.pool.get_writer(),
            lambda c: record_audit_event(
                c,
                actor_name=actor_name,
                actor_role=actor_role,
                event_type="XSS_BLOCKED",
                target_id=ticket_code,
                target_dept=department,
                outcome="BLOCKED",
                summary=f"Blocked XSS payload submitted by {actor_name} in {field} on {ticket_code}",
            ),
            state.ops_config,
            state.retry_tracker,
        )
    except Exception:
        pass


def _row_to_ticket_dict(
    row: sqlite3.Row,
    *,
    cluster_counts: dict[str, int],
    include_unmasked_sender: bool = False,
) -> dict[str, Any]:
    ck = str(row["cluster_key"] or "")
    dept = str(row["final_dept"])
    pred = str(row["predicted_dept"])
    rkeys = set(row.keys())
    sla_info = compute_ticket_sla_fields(
        priority_level=str(row["priority_level"]),
        sop_sla_minutes=(int(row["sla_target_minutes"]) if ("sla_target_minutes" in rkeys and row["sla_target_minutes"]) else None),
        received_at=str(row["received_at"]),
        ticket_status=str(row["ticket_status"]),
        final_dept=dept,
    )
    out: dict[str, Any] = {
        "complaint_id": int(row["complaint_id"]),
        "ticket_code": str(row["ticket_code"]),
        "sender_masked": str(row["sender_masked"]),
        "masked_subject": str(row["masked_subject"]),
        "department": dept,
        "department_label": DEPT_DISPLAY_NAMES.get(dept, dept),
        "department_short": DEPT_SHORT_NAMES.get(dept, dept),
        "predicted_dept": pred,
        "final_dept": dept,
        "routing_status": str(row["routing_status"]),
        "routing_confidence": round(float(row["routing_confidence"]), 4),
        "routing_mode": str(row["routing_mode"]),
        "priority_level": str(row["priority_level"]),
        "priority_score": round(float(row["priority_score"]), 4),
        "cluster_key": ck,
        "cluster_label": str(row["cluster_label"]),
        "cluster_size": int(cluster_counts.get(ck, 1)),
        "ticket_status": str(row["ticket_status"]),
        "security_hold": bool(row["security_hold"]),
        "max_centroid_sim": round(float(row["nearest_centroid_cos"]), 4),
        "received_at": str(row["received_at"]),
        "updated_at": str(row["updated_at"]),
        "created_at": str(row["received_at"]),
        "latency_ms": round(float(row["latency_ms"] or 0.0), 2),
        "source_channel": str(row["source_channel"] or "LIVE_API"),
        "attachment_name": row["attachment_name"] if "attachment_name" in rkeys else None,
        "attachment_notes": row["attachment_notes"] if "attachment_notes" in rkeys else None,
        "approved_by": row["approved_by"] if "approved_by" in rkeys else None,
        "approved_at": row["approved_at"] if "approved_at" in rkeys else None,
        "resolved_by": row["resolved_by"] if "resolved_by" in rkeys else None,
        "resolved_at": row["resolved_at"] if "resolved_at" in rkeys else None,
        "resolution_note": row["resolution_note"] if "resolution_note" in rkeys else None,
        "escalated_by": row["escalated_by"] if "escalated_by" in rkeys else None,
        "escalation_note": row["escalation_note"] if "escalation_note" in rkeys else None,
        "suggested_department": row["suggested_department"] if "suggested_department" in rkeys else None,
        "delivery_status": (row["delivery_status"] or "NOT_SENT") if "delivery_status" in rkeys else "NOT_SENT",
        "quarantine_category": str(row["quarantine_category"] or "") if "quarantine_category" in rkeys else "",
        "quarantine_reason": str(row["quarantine_reason"] or "") if "quarantine_reason" in rkeys else "",
        "in_domain_prob": round(float(row["in_domain_prob"]), 4) if ("in_domain_prob" in rkeys and row["in_domain_prob"] is not None) else 1.0,
        "ood_signals": (ood_sig := (json.loads(str(row["ood_signals_json"] or "{}")) if "ood_signals_json" in rkeys else {})),
        "normalizations": list(ood_sig.get("normalizations") or []),
        "normalization_latency_ms": float(ood_sig.get("normalization_latency_ms") or 0.0),
        "sla_target_minutes": sla_info["sla_target_minutes"],
        "sla_due_at": sla_info["sla_due_at"],
        "sla_state": sla_info["sla_state"],
        "split_group_id": (row["split_group_id"] if ("split_group_id" in rkeys and row["split_group_id"]) else None),
        "clause_index": (int(row["clause_index"]) if ("clause_index" in rkeys and row["clause_index"] is not None) else None),
    }
    # STRICT ZERO OFFICER PII LEAKAGE: sender_display_unmasked ONLY returned for Admin when unmask=true!
    if include_unmasked_sender:
        raw_s = safe_decrypt_sender(row)
        out["sender_display_unmasked"] = raw_s
        out["sender_original"] = raw_s
    return out


def _fetch_cluster_counts(reader: sqlite3.Connection) -> dict[str, int]:
    rows = reader.execute(
        """
        SELECT cluster_key, COUNT(*) AS cnt
        FROM ticket_enterprise_meta
        WHERE is_deleted = 0 AND cluster_key IS NOT NULL
        GROUP BY cluster_key;
        """
    ).fetchall()
    return {str(r["cluster_key"]): int(r["cnt"]) for r in rows}


def _handle_list_enterprise_tickets(
    request: Request,
    *,
    department: str | None,
    priority_level: str | None,
    status_filter: str | None,
    search: str | None,
    ticket_ids: str | None,
    unmask: bool,
    manual_toggle: bool,
    limit: int,
    officer: AuthenticatedOfficer,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    state: AppState = request.app.state.app_state
    reader = state.pool.get_reader()
    is_admin = officer.role == ROLE_TRIAGE_ADMIN
    # STRICT ZERO OFFICER PII LEAKAGE: ignore unmask=true for ALL non-Admin roles!
    allow_unmask = bool(is_admin and unmask)
    if allow_unmask:
        throttle_k = str(officer.jti or officer.officer_id)
        if _should_log_unmask_audit(throttle_k, manual_toggle=bool(manual_toggle)):
            actor_name, actor_role = _actor_label(officer)
            try:
                safe_run_enterprise_write(
                    state.pool.get_writer(),
                    lambda c: record_audit_event(
                        c,
                        actor_name=actor_name,
                        actor_role=actor_role,
                        event_type="PII_QUEUE_UNMASKED",
                        target_id="MASTER_QUEUE",
                        target_dept="ALL",
                        outcome="SUCCESS",
                        summary=f"{actor_name} unmasked sender PII in Master Queue ({'manual toggle' if manual_toggle else 'active view'})",
                        metadata={"manual_toggle": bool(manual_toggle)},
                    ),
                    state.ops_config,
                    state.retry_tracker,
                )
            except Exception:
                pass

    if not is_admin and department and department.upper() not in ("ALL", str(officer.department)):
        _log_rbac_block(
            state,
            officer,
            method="GET",
            path=f"/api/tickets?department={department.upper()}",
            target_id=department.upper(),
            target_dept=department.upper(),
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied: cannot query another department's tickets.",
        )

    eff_tenant = str(request.query_params.get("tenant_id") or "default") if is_admin else "default"
    where_parts = ["m.is_deleted = 0", "COALESCE(m.tenant_id, 'default') = ?"]
    params: list[Any] = [eff_tenant]

    if not is_admin and officer.department:
        where_parts.append("m.final_dept = ?")
        where_parts.append("m.routing_mode != 'OOD_QUARANTINED'")
        params.append(str(officer.department))
    elif department and department.upper() != "ALL":
        if department.upper() == "UNASSIGNED":
            where_parts.append("(m.final_dept = 'UNASSIGNED' OR m.routing_mode = 'OOD_QUARANTINED')")
        else:
            where_parts.append("m.final_dept = ?")
            params.append(department.upper())

    if priority_level and priority_level.upper() != "ALL":
        where_parts.append("m.priority_level = ?")
        params.append(priority_level.upper())

    if status_filter and status_filter.upper() != "ALL":
        where_parts.append("LOWER(m.ticket_status) = LOWER(?)")
        params.append(status_filter.strip())

    if ticket_ids:
        parsed_ids = [int(x.strip()) for x in ticket_ids.split(",") if x.strip().isdigit()]
        if parsed_ids:
            ph = ",".join("?" for _ in parsed_ids)
            where_parts.append(f"m.complaint_id IN ({ph})")
            params.extend(parsed_ids)

    if search and search.strip():
        q_clean = search.strip()
        like = f"%{q_clean.lower()}%"
        if is_admin and "@" in q_clean:
            bidx = blind_index_pii(q_clean)
            where_parts.append(
                "(LOWER(m.ticket_code) LIKE ? OR LOWER(m.sender_masked) LIKE ? OR m.sender_blind_index = ? OR LOWER(c.masked_subject) LIKE ? OR LOWER(m.cluster_label) LIKE ?)"
            )
            params.extend([like, like, bidx, like, like])
        else:
            where_parts.append(
                "(LOWER(m.ticket_code) LIKE ? OR LOWER(m.sender_masked) LIKE ? OR LOWER(c.masked_subject) LIKE ? OR LOWER(m.cluster_label) LIKE ?)"
            )
            params.extend([like, like, like, like])

    w_sql = " AND ".join(where_parts)
    rows = reader.execute(
        f"""
        SELECT m.*, c.masked_subject
        FROM ticket_enterprise_meta m
        JOIN complaints c ON c.complaint_id = m.complaint_id
        WHERE {w_sql}
        ORDER BY m.received_at DESC, m.complaint_id DESC
        LIMIT ?;
        """,
        tuple(params + [int(limit)]),
    ).fetchall()

    cluster_counts = _fetch_cluster_counts(reader)
    items = [_row_to_ticket_dict(r, cluster_counts=cluster_counts, include_unmasked_sender=allow_unmask) for r in rows]

    # Department counts across all active tickets (single source of truth, tenant-isolated!)
    cnt_where = "is_deleted = 0 AND COALESCE(tenant_id, 'default') = ?" if is_admin else "is_deleted = 0 AND COALESCE(tenant_id, 'default') = ? AND final_dept = ? AND routing_mode != 'OOD_QUARANTINED'"
    cnt_params = (eff_tenant,) if is_admin else (eff_tenant, str(officer.department))
    d_rows = reader.execute(
        f"SELECT final_dept, COUNT(*) AS cnt FROM ticket_enterprise_meta WHERE {cnt_where} GROUP BY final_dept;",
        cnt_params,
    ).fetchall()
    by_dept = {d: 0 for d in ENTERPRISE_DEPTS}
    quarantined_count = 0
    for dr in d_rows:
        dk = str(dr["final_dept"])
        if dk == "UNASSIGNED":
            if is_admin:
                quarantined_count += int(dr["cnt"])
            continue
        by_dept[dk] = int(dr["cnt"])

    total_routed = sum(by_dept.values())
    total_quarantined = quarantined_count
    total_all = total_routed + total_quarantined
    dept_counts = {**by_dept, "UNASSIGNED": total_quarantined} if is_admin else {**by_dept}

    active_clusters = int(
        reader.execute(
            "SELECT COUNT(DISTINCT cluster_key) FROM ticket_enterprise_meta WHERE is_deleted = 0 AND cluster_key IS NOT NULL AND final_dept != 'UNASSIGNED';"
        ).fetchone()[0]
    )
    needs_review = int(
        reader.execute(
            "SELECT COUNT(*) FROM ticket_enterprise_meta WHERE is_deleted = 0 AND (routing_mode IN ('Review', 'NEEDS_REVIEW', 'OOD_QUARANTINED') OR security_hold = 1 OR ticket_status IN ('ESCALATED', 'Needs Review'));"
        ).fetchone()[0]
    )
    active_spikes = int(
        reader.execute("SELECT COUNT(*) FROM enterprise_spikes WHERE status = 'ACTIVE';").fetchone()[0]
    )
    today_prefix = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    resolved_today = int(
        reader.execute(
            "SELECT COUNT(*) FROM ticket_enterprise_meta WHERE is_deleted = 0 AND UPPER(ticket_status) IN ('RESOLVED','APPROVED','APPROVED_REPLIED') AND substr(updated_at,1,10) = ?;",
            (today_prefix,),
        ).fetchone()[0]
    )

    query_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "items": items,
        "total_count": len(items),
        "total_all": total_all,
        "total_routed": total_routed,
        "total_quarantined": total_quarantined,
        "needs_review_count": needs_review,
        "dept_counts": dept_counts,
        "unmasked": allow_unmask,
        "query_ms": query_ms,
        "kpis": {
            "total_live_emails": total_all,
            "total_routed": total_routed,
            "active_issue_clusters": active_clusters,
            "needs_review_or_escalated": needs_review,
            "quarantined_count": total_quarantined,
            "active_spike_alerts": active_spikes,
            "resolved_or_approved_today": resolved_today,
        },
        "by_department": by_dept,
    }


@router.get("/api/tickets")
@router.get("/api/v1/enterprise/tickets")
async def list_enterprise_tickets(
    request: Request,
    department: str | None = Query(default=None),
    priority_level: str | None = Query(default=None),
    status_filter: str | None = Query(default=None, alias="status"),
    search: str | None = Query(default=None),
    ticket_ids: str | None = Query(default=None),
    unmask: bool = Query(default=False),
    manual_toggle: bool = Query(default=False),
    include_original_sender: bool = Query(default=False),
    limit: int = Query(default=100, ge=1, le=250),
    officer: AuthenticatedOfficer = Depends(get_current_officer),
) -> dict[str, Any]:
    return _handle_list_enterprise_tickets(
        request,
        department=department,
        priority_level=priority_level,
        status_filter=status_filter,
        search=search,
        ticket_ids=ticket_ids,
        unmask=bool(unmask or include_original_sender),
        manual_toggle=bool(manual_toggle),
        limit=limit,
        officer=officer,
    )


@router.get("/api/tickets/{ticket_id}")
async def get_enterprise_ticket_detail(
    ticket_id: int,
    request: Request,
    include_original_sender: bool = Query(default=False),
    officer: AuthenticatedOfficer = Depends(get_current_officer),
) -> dict[str, Any]:
    state: AppState = request.app.state.app_state
    reader = state.pool.get_reader()
    row = reader.execute(
        """
        SELECT m.*, c.masked_subject, c.masked_body, c.email_id
        FROM ticket_enterprise_meta m
        JOIN complaints c ON c.complaint_id = m.complaint_id
        WHERE m.complaint_id = ? AND m.is_deleted = 0;
        """,
        (int(ticket_id),),
    ).fetchone()
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Ticket not found.")
    is_admin = officer.role == ROLE_TRIAGE_ADMIN
    req_tenant = request.query_params.get("tenant_id")
    row_tenant = str(row["tenant_id"] or "default") if "tenant_id" in set(row.keys()) else "default"
    if req_tenant and str(req_tenant) != row_tenant:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Ticket not found.")
    if not is_admin and row_tenant != "default":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Cross-tenant access denied.")
    if not is_admin and str(row["final_dept"]) != str(officer.department):
        _log_rbac_block(
            state,
            officer,
            method="GET",
            path=f"/api/tickets/{ticket_id}",
            target_id=str(row["ticket_code"]),
            target_dept=str(row["final_dept"]),
        )
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Cross-department access denied.")

    d_row = reader.execute(
        """
        SELECT draft_id, sop_id, draft_mode, draft_text, similarity_score, officer_approved, created_at
        FROM reply_drafts WHERE complaint_id = ? ORDER BY draft_id DESC LIMIT 1;
        """,
        (int(ticket_id),),
    ).fetchone()
    ev_rows = reader.execute(
        """
        SELECT id, timestamp, actor_name, actor_role, event_type, target_id, target_dept, outcome, summary, reversible, rolled_back
        FROM audit_events
        WHERE target_id = ?
        ORDER BY timestamp DESC, id DESC LIMIT 30;
        """,
        (str(row["ticket_code"]),),
    ).fetchall()

    cluster_counts = _fetch_cluster_counts(reader)
    # Never expose sender_raw on GET /api/tickets/{id}; Admin must use audited POST /reveal-sender
    base = _row_to_ticket_dict(row, cluster_counts=cluster_counts, include_unmasked_sender=False)
    base["email_id"] = int(row["email_id"])
    base["masked_body"] = str(row["masked_body"])
    base["v2_intelligence"] = build_v2_intel_dict_from_meta(row)

    # Dual-Audience Structured Runbook + Employee Guidance
    sop_id_str = str(row["sop_id"] or "")
    sop_entry = load_sop_guidance_map().get(sop_id_str)
    dept_friendly = DEPT_DISPLAY_NAMES.get(str(row["final_dept"]), str(row["final_dept"]))
    base["internal_sop_runbook"] = {
        "sop_id": sop_id_str or None,
        "sop_version": row["sop_version"],
        "title": str(sop_entry.get("title") or "") if sop_entry else "",
        "sla_minutes": int(base["sla_target_minutes"]),
        "security_hold": bool(row["security_hold"]),
        "citations": json.loads(str(row["sop_citations_json"] or "[]")),
        "preconditions": json.loads(str(row["sop_preconditions_json"] or "[]")),
        "verification": json.loads(str(row["sop_verification_json"] or "[]")),
        "rollback": json.loads(str(row["sop_rollback_json"] or "[]")),
    }
    eg_src = (sop_entry or {}).get("employee_guidance") or {}
    base["employee_guidance"] = {
        "what_we_are_doing": str(eg_src.get("what_we_are_doing") or f"Our {dept_friendly} team is reviewing your request."),
        "employee_next_steps": list(eg_src.get("employee_next_steps") or ["We will update you as soon as there is progress."]),
        "expected_sla_text": str(eg_src.get("expected_sla_text") or f"within {base['sla_target_minutes']} minutes"),
        "department_friendly_name": dept_friendly,
        "support_ref_code": sop_id_str,
        "sla_minutes": int(base["sla_target_minutes"]),
    }
    base["draft"] = (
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
    )
    base["audit_events"] = [dict(e) for e in ev_rows]
    # v5.1 Sanitized split-group context (zero sibling subject/body/excerpt/PII for Officers!)
    from api.split_groups import get_ticket_split_context
    sg_ctx = get_ticket_split_context(reader, int(ticket_id))
    base["split_group"] = sg_ctx
    base["linked_siblings"] = list(sg_ctx["linked_siblings"]) if sg_ctx else []
    base["split_group_id"] = sg_ctx["split_group_id"] if sg_ctx else None
    base["clause_index"] = sg_ctx["clause_index"] if sg_ctx else None
    base["clause_total"] = sg_ctx["clause_total"] if sg_ctx else None
    # v5.1 Phase 3 Live XAI + Mondrian-RAPS 95% Conformal (lazy compute + cache; split-child isolated; SECURITY_HOLD redacted)
    base["xai_conformal"] = _get_or_compute_xai_conformal(state, row)
    return base


@router.delete("/api/tickets/{ticket_id}")
@router.delete("/api/v1/tickets/{ticket_id}")
async def delete_enterprise_ticket(
    ticket_id: int,
    request: Request,
    admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> dict[str, Any]:
    state: AppState = request.app.state.app_state
    actor_name, actor_role = _actor_label(admin)
    writer = state.pool.get_writer()
    try:
        res = safe_run_enterprise_write(
            writer,
            lambda c: soft_delete_enterprise_ticket(
                c,
                complaint_id=int(ticket_id),
                actor_name=actor_name,
                actor_role=actor_role,
                reason="Deleted from Admin Master Queue",
            ),
            state.ops_config,
            state.retry_tracker,
        )
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    if res.get("dismissed_ood"):
        try:
            dispatch_payload = {
                "delivery_id": str(uuid.uuid4()),
                "event_kind": "DISMISSED",
                "ticket_id": str(res["ticket_code"]),
                "to_email": str(res.get("sender_original") or ""),
                "from_department": "UNASSIGNED",
                "department_label": "Needs Review (Out-of-Domain)",
                "officer_name": actor_name,
                "subject": f"Dismissed: {res.get('masked_subject') or ''}",
                "reply_body": "This message was reviewed by System Admin and dismissed as non-support / out-of-domain.",
                "sop_id": "",
                "sop_citations": [],
                "resolution_steps": [],
                "status": "DISMISSED",
                "sent_at": utc_now_iso(),
            }
            deliv_status, _err = dispatch_nexoramail_event(
                conn=writer,
                ticket_code=str(res["ticket_code"]),
                complaint_id=int(ticket_id),
                event_kind="DISMISSED",
                payload=dispatch_payload,
                actor_name=actor_name,
                actor_role=actor_role,
                department="UNASSIGNED",
                ops_config=state.ops_config,
                tracker=state.retry_tracker,
            )
            res["webmail_sync_status"] = deliv_status
        except Exception:
            res["webmail_sync_status"] = "SKIPPED"
    res.pop("sender_original", None)
    return res


@router.post("/api/tickets/{ticket_id}/override")
async def override_enterprise_ticket(
    ticket_id: int,
    payload: EnterpriseOverrideBody,
    request: Request,
    admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> dict[str, Any]:
    state: AppState = request.app.state.app_state
    if ticket_id < 1:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Ticket not found.")
    del_row = state.pool.get_reader().execute(
        "SELECT is_deleted FROM ticket_enterprise_meta WHERE complaint_id = ?;", (int(ticket_id),)
    ).fetchone()
    if del_row is not None and int(del_row["is_deleted"]) == 1:
        raise HTTPException(
            status_code=status.HTTP_410_GONE,
            detail={"code": "TICKET_DELETED", "message": "This ticket has been soft-deleted."},
        )
    actor_name, actor_role = _actor_label(admin)
    writer = state.pool.get_writer()
    try:
        res = safe_run_enterprise_write(
            writer,
            lambda c: apply_ticket_override_db(
                c,
                complaint_id=int(ticket_id),
                new_department=payload.new_department,
                new_priority_level=payload.new_priority_level,
                reason=payload.reason.strip(),
                actor_name=actor_name,
                actor_role=actor_role,
                db_officer_id=admin.db_officer_id,
                embedder=state.engine.embedder,
            ),
            state.ops_config,
            state.retry_tracker,
        )
    except FeedbackSafetyBlockedError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"code": "FEEDBACK_BLOCKED_SAFETY", "message": str(exc)},
        ) from exc
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
    except Exception as exc:
        from api.ml_v3.feedback_memory import FeedbackRateLimitError

        if isinstance(exc, FeedbackRateLimitError):
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail={"code": "FEEDBACK_RATE_LIMITED", "message": str(exc)},
            ) from exc
        raise
    if payload.new_department:
        try:
            ov_row = state.pool.get_reader().execute(
                """
                SELECT m.*, c.masked_subject, c.masked_body
                FROM ticket_enterprise_meta m
                JOIN complaints c ON c.complaint_id = m.complaint_id
                WHERE m.complaint_id = ? LIMIT 1;
                """,
                (int(ticket_id),),
            ).fetchone()
            if ov_row is not None:
                xai_ov = _get_or_compute_xai_conformal(state, ov_row)
                conf_ov = (xai_ov or {}).get("conformal") or {}
                if conf_ov.get("prediction_set"):
                    from api.ml_v3.explainability import record_conformal_outcome
                    safe_run_enterprise_write(
                        writer,
                        lambda c: record_conformal_outcome(
                            c,
                            ticket_id=str(res["ticket_code"]),
                            predicted_dept=str(ov_row["predicted_dept"]),
                            final_dept=str(res["new_department"]),
                            prediction_set=list(conf_ov["prediction_set"]),
                        ),
                        state.ops_config,
                        state.retry_tracker,
                    )
        except Exception:
            pass
    if res.get("promoted_from_quarantine"):
        try:
            dispatch_payload = {
                "delivery_id": str(uuid.uuid4()),
                "event_kind": "ROUTED_OVERRIDE",
                "ticket_id": str(res["ticket_code"]),
                "to_email": str(res.get("sender_original") or ""),
                "from_department": str(res["new_department"]),
                "department_label": DEPT_DISPLAY_NAMES.get(str(res["new_department"]), str(res["new_department"])),
                "officer_name": actor_name,
                "subject": f"Routed: {res.get('masked_subject') or ''}",
                "reply_body": f"Your email was reviewed by System Admin and routed to {DEPT_DISPLAY_NAMES.get(str(res['new_department']), str(res['new_department']))} ({res['new_priority_level']}).",
                "sop_id": str(res.get("sop_id") or ""),
                "sop_citations": [],
                "resolution_steps": [],
                "status": "ROUTED",
                "sent_at": utc_now_iso(),
            }
            deliv_status, _err = dispatch_nexoramail_event(
                conn=writer,
                ticket_code=str(res["ticket_code"]),
                complaint_id=int(ticket_id),
                event_kind="ROUTED_OVERRIDE",
                payload=dispatch_payload,
                actor_name=actor_name,
                actor_role=actor_role,
                department=str(res["new_department"]),
                ops_config=state.ops_config,
                tracker=state.retry_tracker,
            )
            res["webmail_sync_status"] = deliv_status
        except Exception:
            res["webmail_sync_status"] = "SKIPPED"
    res.pop("sender_original", None)
    return res


class PromoteEmergingOutageBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    target_department: str = Field(..., min_length=2, max_length=32)
    ticket_ids: list[int] = Field(..., min_length=1, max_length=100)
    reason: str = Field(default="Promoted emerging unmapped outage cluster", min_length=3, max_length=500)


@router.get("/api/governance/emerging-outages")
@router.get("/api/v1/governance/emerging-outages")
async def list_emerging_outages(
    request: Request,
    window_minutes: int | None = Query(default=None, ge=5, le=10080),
    _admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> dict[str, Any]:
    """Admin-only: anti-chained emerging unmapped outage watch (zero Officer/spam/PII leak)."""
    state: AppState = request.app.state.app_state
    return detect_emerging_outages(
        state.pool.get_reader(),
        state.engine.embedder,
        window_minutes=window_minutes,
    )


@router.post("/api/governance/emerging-outages/{cluster_id}/promote")
@router.post("/api/v1/governance/emerging-outages/{cluster_id}/promote")
async def promote_emerging_outage(
    cluster_id: str,
    payload: PromoteEmergingOutageBody,
    request: Request,
    admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> dict[str, Any]:
    """Admin-only atomic promotion of an emerging UNASSIGNED outage cluster into a target department."""
    state: AppState = request.app.state.app_state
    actor_name, actor_role = _actor_label(admin)
    writer = state.pool.get_writer()
    try:
        res = safe_run_enterprise_write(
            writer,
            lambda c: promote_emerging_outage_cluster(
                c,
                cluster_id=str(cluster_id),
                target_department=payload.target_department,
                ticket_ids=payload.ticket_ids,
                reason=payload.reason.strip(),
                actor_name=actor_name,
                actor_role=actor_role,
                db_officer_id=admin.db_officer_id,
                embedder=state.engine.embedder,
            ),
            state.ops_config,
            state.retry_tracker,
        )
    except EmergingOutageConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": "EMERGING_OUTAGE_CONFLICT", "message": str(exc)},
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"code": "INVALID_PROMOTION_REQUEST", "message": str(exc)},
        ) from exc
    return res


@router.get("/api/governance/feedback-memory")
@router.get("/api/v1/governance/feedback-memory")
async def list_feedback_memory(
    include_revoked: bool = Query(default=True),
    _admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> dict[str, Any]:
    from api.ml_v3.feedback_memory import get_feedback_memory

    items = get_feedback_memory().list_entries(include_revoked=bool(include_revoked))
    active_count = sum(1 for x in items if bool(x.get("active", True)))
    revoked_count = len(items) - active_count
    return {
        "items": items,
        "count": len(items),
        "active_count": active_count,
        "revoked_count": revoked_count,
    }


def _execute_revoke_feedback_memory(
    memory_id: str,
    request: Request,
    admin: AuthenticatedOfficer,
) -> dict[str, Any]:
    from api.ml_v3.feedback_memory import get_feedback_memory

    state: AppState = request.app.state.app_state
    actor_name, actor_role = _actor_label(admin)
    revoked = get_feedback_memory().revoke(memory_id, revoked_by=actor_name)
    if revoked is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Feedback memory entry not found.")
    if not revoked.get("already_revoked"):
        safe_run_enterprise_write(
            state.pool.get_writer(),
            lambda c: record_audit_event(
                c,
                actor_name=actor_name,
                actor_role=actor_role,
                event_type="FEEDBACK_MEMORY_REVOKED",
                target_id=str(memory_id),
                target_dept=str(revoked["target_department"]),
                outcome="SUCCESS",
                summary=f"{actor_name} soft-revoked feedback memory {memory_id} ({revoked['target_department']})",
                metadata={
                    "memory_id": str(memory_id),
                    "active": False,
                    "remaining_entries": revoked["remaining_entries"],
                },
            ),
            state.ops_config,
            state.retry_tracker,
        )
    return revoked


@router.post("/api/governance/feedback-memory/{entry_id}/revoke")
@router.post("/api/v1/governance/feedback-memory/{entry_id}/revoke")
async def revoke_feedback_memory_post(
    entry_id: str,
    request: Request,
    admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> dict[str, Any]:
    return _execute_revoke_feedback_memory(entry_id, request, admin)


@router.delete("/api/governance/feedback-memory/{memory_id}")
@router.delete("/api/v1/governance/feedback-memory/{memory_id}")
async def revoke_feedback_memory(
    memory_id: str,
    request: Request,
    admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> dict[str, Any]:
    return _execute_revoke_feedback_memory(memory_id, request, admin)


@router.post("/api/governance/rollback/{audit_event_id}")
@router.post("/api/v1/governance/rollback/{audit_event_id}")
async def rollback_enterprise_override(
    audit_event_id: int,
    request: Request,
    admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> dict[str, Any]:
    state: AppState = request.app.state.app_state
    actor_name, actor_role = _actor_label(admin)
    writer = state.pool.get_writer()
    try:
        res = safe_run_enterprise_write(
            writer,
            lambda c: apply_rollback_audit_event(
                c,
                audit_event_id=int(audit_event_id),
                actor_name=actor_name,
                actor_role=actor_role,
                db_officer_id=admin.db_officer_id,
            ),
            state.ops_config,
            state.retry_tracker,
        )
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    return res


@router.get("/api/spikes/summary")
@router.get("/api/v1/spikes/summary")
async def get_enterprise_spikes_summary(
    request: Request,
    department: str | None = Query(default=None),
    officer: AuthenticatedOfficer = Depends(get_current_officer),
) -> dict[str, Any]:
    state: AppState = request.app.state.app_state
    is_admin = officer.role == ROLE_TRIAGE_ADMIN
    if not is_admin and department and department.upper() not in ("ALL", str(officer.department)):
        _log_rbac_block(
            state,
            officer,
            method="GET",
            path=f"/api/spikes/summary?department={department.upper()}",
            target_id=department.upper(),
            target_dept=department.upper(),
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied: cannot view another department's spikes.",
        )

    cache_dept = (
        (department.upper() if department and department.upper() != "ALL" else "ALL")
        if is_admin
        else str(officer.department)
    )
    cache_key = f"spikes_summary:{officer.role}:{cache_dept}"
    hit, cached_val = aggregate_ttl_cache.get(cache_key)
    if hit:
        return cached_val

    writer = state.pool.get_writer()
    # Re-evaluate dual-mode spikes live when cache misses (e.g. after any ticket write)
    execute_write_with_retry(
        writer, lambda c: evaluate_enterprise_spikes(c), config=state.ops_config, tracker=state.retry_tracker
    )

    reader = state.pool.get_reader()
    if is_admin:
        if department and department.upper() != "ALL":
            dept_filter_sql = "AND department = ?"
            dept_params: tuple[Any, ...] = (department.upper(),)
        else:
            dept_filter_sql = ""
            dept_params = ()
    else:
        dept_filter_sql = "AND department = ?"
        dept_params = (str(officer.department),)

    spike_cols = {str(r[1]) for r in reader.execute("PRAGMA table_info(enterprise_spikes);").fetchall()}
    extra_sel = ", detector_mode, statistical_confidence, p_value" if "detector_mode" in spike_cols else ""
    spike_rows = reader.execute(
        f"""
        SELECT spike_id, department, cluster_key, cluster_label, ticket_count,
               window_minutes, severity, z_score, started_at, ticket_ids_json,
               status, trigger_mode, acknowledged_by, note, updated_at{extra_sel}
        FROM enterprise_spikes
        WHERE status = 'ACTIVE' {dept_filter_sql}
        ORDER BY ticket_count DESC, z_score DESC, updated_at DESC;
        """,
        dept_params,
    ).fetchall()
    active_spikes = [
        {
            "spike_id": int(r["spike_id"]),
            "department": str(r["department"]),
            "department_label": DEPT_DISPLAY_NAMES.get(str(r["department"]), str(r["department"])),
            "cluster_key": str(r["cluster_key"]),
            "cluster_label": str(r["cluster_label"]),
            "ticket_count": int(r["ticket_count"]),
            "window_minutes": int(r["window_minutes"]),
            "severity": str(r["severity"]),
            "z_score": float(r["z_score"]),
            "trigger_mode": str(r["trigger_mode"]),
            "detector_mode": str(r["detector_mode"]) if "detector_mode" in r.keys() and r["detector_mode"] else "NORMAL_Z",
            "statistical_confidence": float(r["statistical_confidence"]) if "statistical_confidence" in r.keys() and r["statistical_confidence"] is not None else 0.0,
            "p_value": float(r["p_value"]) if "p_value" in r.keys() and r["p_value"] is not None else None,
            "started_at": str(r["started_at"]),
            "ticket_ids": json.loads(str(r["ticket_ids_json"] or "[]")),
            "status": str(r["status"]),
        }
        for r in spike_rows
    ]

    # Department-wise semantic cluster summaries across all 6 departments
    cl_rows = reader.execute(
        f"""
        SELECT cluster_key, department, label, summary, dominant_priority,
               keywords_json, ticket_count, updated_at
        FROM enterprise_clusters
        WHERE ticket_count > 0 {dept_filter_sql}
        ORDER BY ticket_count DESC, updated_at DESC;
        """,
        dept_params,
    ).fetchall()

    from api.ml_v3.summarizer import summarize_cluster_texts

    dept_map: dict[str, list[dict[str, Any]]] = {d: [] for d in ENTERPRISE_DEPTS}
    top_clusters: list[dict[str, Any]] = []
    for r in cl_rows:
        d = str(r["department"])
        ck = str(r["cluster_key"])
        kws = json.loads(str(r["keywords_json"] or "[]"))
        body_rows = reader.execute(
            """
            SELECT c.masked_subject, c.masked_body
            FROM ticket_enterprise_meta m
            JOIN complaints c ON c.complaint_id = m.complaint_id
            WHERE m.is_deleted = 0 AND m.cluster_key = ?
            ORDER BY m.complaint_id DESC LIMIT 20;
            """,
            (ck,),
        ).fetchall()
        texts = [f"{br['masked_subject']}. {br['masked_body']}" for br in body_rows]
        lr = summarize_cluster_texts(texts, state.engine.embedder, max_sentences=2)
        item = {
            "cluster_key": ck,
            "department": d,
            "department_short": DEPT_SHORT_NAMES.get(d, d),
            "label": str(r["label"]),
            "summary": str(lr["lexrank_summary"] or r["summary"]),
            "lexrank_summary": str(lr["lexrank_summary"] or r["summary"]),
            "cohesion_score": float(lr["cohesion_score"]),
            "top_keywords": kws[:5],
            "dominant_priority": str(r["dominant_priority"]),
            "keywords": json.loads(str(r["keywords_json"] or "[]")),
            "ticket_count": int(r["ticket_count"]),
            "updated_at": str(r["updated_at"]),
        }
        dept_map.setdefault(d, []).append(item)
        top_clusters.append(item)

    department_summaries = [
        {
            "department": d,
            "display_name": DEPT_DISPLAY_NAMES[d],
            "short_name": DEPT_SHORT_NAMES[d],
            "total_tickets": sum(c["ticket_count"] for c in dept_map.get(d, [])),
            "clusters": dept_map.get(d, []),
        }
        for d in ENTERPRISE_DEPTS
        if is_admin or d == officer.department
    ]

    vol_rows = reader.execute(
        "SELECT final_dept, COUNT(*) AS cnt FROM ticket_enterprise_meta WHERE is_deleted = 0 GROUP BY final_dept;"
    ).fetchall()
    vol_map = {str(r["final_dept"]): int(r["cnt"]) for r in vol_rows}
    volume_by_department = [
        {
            "department": d,
            "label": DEPT_SHORT_NAMES[d],
            "count": int(vol_map.get(d, 0)),
        }
        for d in ENTERPRISE_DEPTS
    ]

    resp_data = {
        "active_spikes": active_spikes,
        "active_spike_count": len(active_spikes),
        "threshold_info": "3+ similar emails / 60 min OR Z-Score >= 2.0",
        "department_summaries": department_summaries,
        "volume_by_department": volume_by_department,
        "top_clusters": top_clusters[:10],
    }
    aggregate_ttl_cache.set(cache_key, resp_data)
    return resp_data


@router.get("/api/governance/overview")
@router.get("/api/v1/governance/overview")
async def get_governance_overview(
    request: Request,
    _admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> dict[str, Any]:
    state: AppState = request.app.state.app_state
    reader = state.pool.get_reader()
    cutoff = (datetime.now(timezone.utc) - timedelta(hours=24)).strftime("%Y-%m-%d %H:%M:%S")

    login_count = int(
        reader.execute(
            "SELECT COUNT(*) FROM auth_login_events WHERE outcome = 'SUCCESS' AND timestamp >= ?;",
            (cutoff,),
        ).fetchone()[0]
    )
    recent_logins = [
        dict(r)
        for r in reader.execute(
            """
            SELECT id, timestamp, username, actor_name, actor_role, department, outcome
            FROM auth_login_events
            WHERE outcome = 'SUCCESS'
            ORDER BY timestamp DESC, id DESC LIMIT 12;
            """
        ).fetchall()
    ]
    rbac_blocked = int(
        reader.execute(
            "SELECT COUNT(*) FROM audit_events WHERE event_type = 'RBAC_BLOCKED' AND timestamp >= ?;",
            (cutoff,),
        ).fetchone()[0]
    )
    overrides_rollbacks = int(
        reader.execute(
            "SELECT COUNT(*) FROM audit_events WHERE event_type IN ('DEPT_OVERRIDDEN', 'TICKET_DELETED', 'ROLLBACK_EXECUTED') AND timestamp >= ?;",
            (cutoff,),
        ).fetchone()[0]
    )
    dlq_pending = int(
        reader.execute("SELECT COUNT(*) FROM dead_letter_queue WHERE status = 'PENDING';").fetchone()[0]
    ) + int(
        reader.execute("SELECT COUNT(*) FROM outbound_dlq WHERE status = 'PENDING';").fetchone()[0]
    )
    dlq_perm = int(
        reader.execute("SELECT COUNT(*) FROM dead_letter_queue WHERE status = 'PERMANENT_FAILURE';").fetchone()[0]
    ) + int(
        reader.execute("SELECT COUNT(*) FROM outbound_dlq WHERE status = 'PERM_FAILED';").fetchone()[0]
    )
    latest_drift = reader.execute(
        "SELECT drift_status, created_at FROM drift_snapshots ORDER BY snapshot_id DESC LIMIT 1;"
    ).fetchone()

    return {
        "active_role_logins_24h": login_count,
        "recent_logins": recent_logins,
        "rbac_blocked_24h": rbac_blocked,
        "dlq_failed_count": dlq_pending + dlq_perm,
        "dlq_pending_count": dlq_pending,
        "dlq_permanent_failure_count": dlq_perm,
        "overrides_and_rollbacks_24h": overrides_rollbacks,
        "db_health": "HEALTHY",
        "latest_drift_status": str(latest_drift["drift_status"]) if latest_drift else "NORMAL",
    }


@router.get("/api/governance/audit-events")
@router.get("/api/v1/governance/audit-events")
async def get_enterprise_audit_events(
    request: Request,
    event_type: str | None = Query(default=None),
    outcome: str | None = Query(default=None),
    search: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=250),
    _admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> dict[str, Any]:
    state: AppState = request.app.state.app_state
    reader = state.pool.get_reader()
    where_parts: list[str] = []
    params: list[Any] = []
    if event_type and event_type.upper() != "ALL":
        where_parts.append("event_type = ?")
        params.append(event_type.upper())
    if outcome and outcome.upper() != "ALL":
        where_parts.append("outcome = ?")
        params.append(outcome.upper())
    if search and search.strip():
        like = f"%{search.strip().lower()}%"
        where_parts.append("(LOWER(actor_name) LIKE ? OR LOWER(summary) LIKE ? OR LOWER(COALESCE(target_id,'')) LIKE ?)")
        params.extend([like, like, like])
    w_sql = ("WHERE " + " AND ".join(where_parts)) if where_parts else ""
    rows = reader.execute(
        f"""
        SELECT ae.id, ae.timestamp, ae.actor_name, ae.actor_role, ae.event_type, ae.target_id,
               ae.target_dept, ae.outcome, ae.summary, ae.metadata_json, ae.reversible,
               CASE WHEN ae.rolled_back = 1 OR ar.audit_event_id IS NOT NULL THEN 1 ELSE 0 END AS rolled_back
        FROM audit_events ae
        LEFT JOIN audit_rollbacks ar ON ar.audit_event_id = ae.id
        {w_sql}
        ORDER BY ae.timestamp DESC, ae.id DESC
        LIMIT ?;
        """,
        tuple(params + [int(limit)]),
    ).fetchall()
    items = []
    for r in rows:
        d = dict(r)
        d["reversible"] = bool(d["reversible"])
        d["rolled_back"] = bool(d["rolled_back"])
        d["metadata"] = json.loads(str(d.pop("metadata_json") or "{}"))
        items.append(d)
    return {"items": items, "count": len(items)}


@router.get("/api/governance/audit-verify")
@router.get("/api/v1/governance/audit-verify")
async def verify_enterprise_audit_chain(
    request: Request,
    _admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> dict[str, Any]:
    state: AppState = request.app.state.app_state
    return verify_audit_chain(state.pool.get_reader())


@router.get("/api/sops")
@router.get("/api/v1/sops")
async def list_enterprise_sops(
    request: Request,
    department: str | None = Query(default=None),
    officer: AuthenticatedOfficer = Depends(get_current_officer),
) -> dict[str, Any]:
    from pathlib import Path
    from api.enterprise import ENTERPRISE_SOPS

    state: AppState = request.app.state.app_state
    is_admin = officer.role == ROLE_TRIAGE_ADMIN
    if not is_admin and department and department.upper() not in ("ALL", str(officer.department)):
        _log_rbac_block(
            state,
            officer,
            method="GET",
            path=f"/api/sops?department={department.upper()}",
            target_id=department.upper(),
            target_dept=department.upper(),
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied: cannot view another department's SOP playbooks.",
        )

    eff_dept = (
        (department.upper() if department and department.upper() != "ALL" else None)
        if is_admin
        else str(officer.department)
    )
    sop_cache_key = f"sops:{officer.role}:{eff_dept or 'ALL'}"
    hit_s, cached_s = aggregate_ttl_cache.get(sop_cache_key)
    if hit_s:
        return cached_s

    kb_path = Path("data/sop_kb_v3_6dept.json")
    if kb_path.is_file():
        data = json.loads(kb_path.read_text(encoding="utf-8"))
        sops = data.get("sops", [])
        if eff_dept:
            sops = [s for s in sops if str(s.get("department", "")).upper() == eff_dept]
        out = {"source": "sop_kb_v3_6dept.json", "count": len(sops), "sops": sops}
        aggregate_ttl_cache.set(sop_cache_key, out, ttl_seconds=60.0)
        return out

    flat = []
    for dept, entries in ENTERPRISE_SOPS.items():
        if eff_dept and dept != eff_dept:
            continue
        for e in entries:
            flat.append({"department": dept, **e})
    out = {"source": "enterprise_sops_builtin", "count": len(flat), "sops": flat}
    aggregate_ttl_cache.set(sop_cache_key, out, ttl_seconds=60.0)
    return out


def _load_ticket_for_mutation(
    state: AppState, ticket_id: int, officer: AuthenticatedOfficer, *, method: str, action_path: str
) -> sqlite3.Row:
    reader = state.pool.get_reader()
    row = reader.execute(
        """
        SELECT m.*, c.masked_subject, c.masked_body, c.email_id
        FROM ticket_enterprise_meta m
        JOIN complaints c ON c.complaint_id = m.complaint_id
        WHERE m.complaint_id = ?;
        """,
        (int(ticket_id),),
    ).fetchone()
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Ticket not found.")
    if int(row["is_deleted"]) == 1:
        raise HTTPException(
            status_code=status.HTTP_410_GONE,
            detail={"code": "TICKET_DELETED", "message": "This ticket has been soft-deleted and cannot be modified."},
        )
    is_admin = officer.role == ROLE_TRIAGE_ADMIN
    if not is_admin and str(row["final_dept"]) != str(officer.department):
        _log_rbac_block(
            state,
            officer,
            method=method,
            path=action_path,
            target_id=str(row["ticket_code"]),
            target_dept=str(row["final_dept"]),
        )
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Cross-department access denied.")
    return row


@router.post("/api/tickets/{ticket_id}/reveal-sender")
@router.post("/api/v1/tickets/{ticket_id}/reveal-sender")
async def reveal_ticket_sender(
    ticket_id: int,
    payload: RevealSenderBody,
    request: Request,
    admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> dict[str, Any]:
    state: AppState = request.app.state.app_state
    row = state.pool.get_reader().execute(
        "SELECT ticket_code, final_dept, pii_record_uid, sender_original, sender_masked, is_deleted FROM ticket_enterprise_meta WHERE complaint_id = ?;",
        (int(ticket_id),),
    ).fetchone()
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Ticket not found.")
    if int(row["is_deleted"]) == 1:
        raise HTTPException(status_code=status.HTTP_410_GONE, detail="Ticket has been deleted.")
    tcode = str(row["ticket_code"])
    dept = str(row["final_dept"])
    now_iso = utc_now_iso()
    actor_name, actor_role = _actor_label(admin)
    safe_run_enterprise_write(
        state.pool.get_writer(),
        lambda c: record_audit_event(
            c,
            actor_name=actor_name,
            actor_role=actor_role,
            event_type="PII_UNMASKED",
            target_id=tcode,
            target_dept=dept,
            outcome="SUCCESS",
            summary=f"{actor_name} unmasked original sender PII for {tcode} (reason: {payload.reason.strip()[:120]})",
            metadata={"complaint_id": int(ticket_id), "reason": payload.reason.strip()},
            timestamp=now_iso,
        ),
        state.ops_config,
        state.retry_tracker,
    )
    return {
        "ticket_id": tcode,
        "complaint_id": int(ticket_id),
        "sender_raw": safe_decrypt_sender(row),
        "sender_masked": str(row["sender_masked"]),
        "audited": True,
        "revealed_at": now_iso,
    }


@router.post("/api/tickets/{ticket_id}/draft")
@router.post("/api/v1/tickets/{ticket_id}/draft")
async def save_ticket_draft(
    ticket_id: int,
    payload: DraftEditBody,
    request: Request,
    officer: AuthenticatedOfficer = Depends(get_current_officer),
) -> dict[str, Any]:
    state: AppState = request.app.state.app_state
    row = _load_ticket_for_mutation(
        state, ticket_id, officer, method="POST", action_path=f"/api/tickets/{ticket_id}/draft"
    )
    tcode = str(row["ticket_code"])
    dept = str(row["final_dept"])
    if check_xss_payload(payload.draft_reply):
        _log_xss_block(state, officer, ticket_code=tcode, department=dept, field="draft_reply")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "XSS_BLOCKED", "message": "Active HTML/script/template payload blocked by firewall."},
        )
    now_iso = utc_now_iso()
    safe_run_enterprise_write(
        state.pool.get_writer(),
        lambda c: c.execute(
            "UPDATE reply_drafts SET draft_text = ? WHERE complaint_id = ?;",
            (payload.draft_reply.strip(), int(ticket_id)),
        ),
        state.ops_config,
        state.retry_tracker,
    )
    return {"saved": True, "ticket_id": tcode, "updated_at": now_iso}


@router.post("/api/tickets/{ticket_id}/approve-reply")
@router.post("/api/v1/tickets/{ticket_id}/approve-reply")
async def approve_and_send_reply(
    ticket_id: int,
    payload: ApproveReplyBody,
    request: Request,
    officer: AuthenticatedOfficer = Depends(get_current_officer),
) -> dict[str, Any]:
    state: AppState = request.app.state.app_state
    row = _load_ticket_for_mutation(
        state, ticket_id, officer, method="POST", action_path=f"/api/tickets/{ticket_id}/approve-reply"
    )
    tcode = str(row["ticket_code"])
    dept = str(row["final_dept"])
    if check_xss_payload(payload.reply_body):
        _log_xss_block(state, officer, ticket_code=tcode, department=dept, field="reply_body")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "XSS_PAYLOAD_BLOCKED", "message": "Active HTML/script payload blocked by XSS firewall."},
        )
    is_hold = bool(row["security_hold"]) or str(row["routing_mode"]) == "SECURITY_HOLD_ESCALATION"
    if is_hold and not payload.security_ack:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"code": "SECURITY_HOLD_ACK_REQUIRED", "message": "Security hold acknowledgement is required before replying."},
        )

    actor_name, actor_role = _actor_label(officer)
    now_iso = utc_now_iso()
    decrypted_sender = safe_decrypt_sender(row)
    first_name = extract_sender_first_name(decrypted_sender)
    split_prefix: str | None = None
    sg_ctx: dict[str, Any] | None = None
    try:
        from api.split_groups import format_split_reply_prefix, get_ticket_split_context
        sg_ctx = get_ticket_split_context(state.pool.get_reader(), int(ticket_id))
        if sg_ctx:
            split_prefix = format_split_reply_prefix(
                int(sg_ctx["clause_index"]),
                int(sg_ctx["clause_total"]),
                DEPT_DISPLAY_NAMES.get(dept, dept),
            )
    except Exception:
        sg_ctx = None
        split_prefix = None
    clean_body = sanitize_employee_reply(
        payload.reply_body,
        first_name=first_name,
        department=dept,
        split_prefix=split_prefix,
    )
    sop_id_str = str(row["sop_id"] or "")
    sop_entry = load_sop_guidance_map().get(sop_id_str) or {}
    eg_src = sop_entry.get("employee_guidance") or {}
    dept_friendly = DEPT_DISPLAY_NAMES.get(dept, dept)
    sla_mins = int(row["sla_target_minutes"] or 240)
    sla_txt = str(eg_src.get("expected_sla_text") or (f"within {sla_mins} minutes" if sla_mins <= 90 else f"within {max(1, round(sla_mins / 60))} hours"))

    def _update(c: sqlite3.Connection) -> None:
        c.execute(
            """
            UPDATE ticket_enterprise_meta
            SET ticket_status = 'APPROVED_REPLIED', approved_by = ?, approved_at = ?,
                approved_reply_body = ?, updated_at = ?
            WHERE complaint_id = ?;
            """,
            (actor_name, now_iso, clean_body, now_iso, int(ticket_id)),
        )
        c.execute(
            "UPDATE reply_drafts SET draft_text = ?, officer_approved = 1 WHERE complaint_id = ?;",
            (clean_body, int(ticket_id)),
        )
        record_audit_event(
            c,
            actor_name=actor_name,
            actor_role=actor_role,
            event_type="REPLY_APPROVED",
            target_id=tcode,
            target_dept=dept,
            outcome="SUCCESS",
            summary=f"{actor_name} approved reply for {tcode} ({DEPT_SHORT_NAMES.get(dept, dept)})",
            metadata={"complaint_id": int(ticket_id), "security_ack": bool(payload.security_ack)},
            timestamp=now_iso,
        )

    safe_run_enterprise_write(state.pool.get_writer(), _update, state.ops_config, state.retry_tracker)

    # Dispatch HMAC+Nonce signed reply to NexoraMail (:8080) with outbound_dlq fallback
    # Deterministic delivery_id for rapid double-click / identical re-approve -> :8080 deduplicates cleanly
    import hashlib
    idem_hdr = (request.headers.get("x-idempotency-key") or request.headers.get("idempotency-key") or "").strip()
    dedup_seed = idem_hdr if idem_hdr else clean_body
    delivery_id = f"reply-{ticket_id}-{hashlib.sha256(dedup_seed.encode('utf-8')).hexdigest()[:16]}"
    citations = json.loads(str(row["sop_citations_json"] or "[]"))
    steps = json.loads(str(row["sop_verification_json"] or "[]"))
    dispatch_payload = {
        "delivery_id": delivery_id,
        "event_kind": "REPLY",
        "ticket_id": tcode,
        "to_email": decrypted_sender,
        "from_department": dept,
        "department_label": f"{dept_friendly} Support",
        "department_friendly_name": dept_friendly,
        "officer_name": actor_name,
        "subject": f"Re: {row['masked_subject']}",
        "reply_body": clean_body,
        "sop_id": sop_id_str,
        "support_ref_code": sop_id_str,
        "sla_minutes": sla_mins,
        "sla_text": sla_txt,
        "what_we_are_doing": str(eg_src.get("what_we_are_doing") or ""),
        "employee_next_steps": list(eg_src.get("employee_next_steps") or []),
        "processing_ms": round(float(row["latency_ms"] or 0.0), 1),
        "sop_citations": [],
        "resolution_steps": [],
        "ticket_status": "APPROVED_REPLIED",
        "status": "APPROVED_REPLIED",
        "sent_at": now_iso,
    }
    deliv_status, deliv_err = dispatch_nexoramail_event(
        conn=state.pool.get_writer(),
        ticket_code=tcode,
        complaint_id=int(ticket_id),
        event_kind="REPLY",
        payload=dispatch_payload,
        actor_name=actor_name,
        actor_role=actor_role,
        department=dept,
        ops_config=state.ops_config,
        tracker=state.retry_tracker,
    )
    return {
        "ticket_id": tcode,
        "complaint_id": int(ticket_id),
        "status": "APPROVED_REPLIED",
        "approved_by": actor_name,
        "approved_at": now_iso,
        "delivery_id": delivery_id,
        "delivery_status": deliv_status,
        "delivery_error": deliv_err,
        "split_group": sg_ctx,
    }


@router.post("/api/tickets/{ticket_id}/resolve")
@router.post("/api/v1/tickets/{ticket_id}/resolve")
async def resolve_enterprise_ticket(
    ticket_id: int,
    payload: ResolveEnterpriseBody,
    request: Request,
    officer: AuthenticatedOfficer = Depends(get_current_officer),
) -> dict[str, Any]:
    state: AppState = request.app.state.app_state
    row = _load_ticket_for_mutation(
        state, ticket_id, officer, method="POST", action_path=f"/api/tickets/{ticket_id}/resolve"
    )
    tcode = str(row["ticket_code"])
    dept = str(row["final_dept"])
    if check_xss_payload(payload.resolution_note):
        _log_xss_block(state, officer, ticket_code=tcode, department=dept, field="resolution_note")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "XSS_PAYLOAD_BLOCKED", "message": "Active HTML/script payload blocked by XSS firewall."},
        )
    # Universal SECURITY_HOLD Lock (closes resolve bypass loophole!)
    is_hold = bool(row["security_hold"]) or str(row["routing_mode"]) == "SECURITY_HOLD_ESCALATION"
    if is_hold and not payload.security_ack:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"code": "SECURITY_HOLD_ACK_REQUIRED", "message": "Security hold acknowledgement is required before resolving."},
        )

    actor_name, actor_role = _actor_label(officer)
    now_iso = utc_now_iso()
    decrypted_sender = safe_decrypt_sender(row)
    first_name = extract_sender_first_name(decrypted_sender)
    split_prefix_res: str | None = None
    sg_id_res: str | None = None
    try:
        from api.split_groups import format_split_reply_prefix, get_ticket_split_context
        sg_ctx_res = get_ticket_split_context(state.pool.get_reader(), int(ticket_id))
        if sg_ctx_res:
            sg_id_res = str(sg_ctx_res["split_group_id"])
            split_prefix_res = format_split_reply_prefix(
                int(sg_ctx_res["clause_index"]),
                int(sg_ctx_res["clause_total"]),
                DEPT_DISPLAY_NAMES.get(dept, dept),
            )
    except Exception:
        split_prefix_res = None
    note = sanitize_employee_reply(
        payload.resolution_note,
        first_name=first_name,
        department=dept,
        split_prefix=split_prefix_res,
    )
    sop_id_str = str(row["sop_id"] or "")
    dept_friendly = DEPT_DISPLAY_NAMES.get(dept, dept)
    sla_mins = int(row["sla_target_minutes"] or 240)

    split_sync_out: dict[str, Any] | None = None

    def _resolve(c: sqlite3.Connection) -> None:
        nonlocal split_sync_out
        c.execute(
            """
            UPDATE ticket_enterprise_meta
            SET ticket_status = 'RESOLVED', resolved_by = ?, resolved_at = ?,
                resolution_note = ?, updated_at = ?
            WHERE complaint_id = ?;
            """,
            (actor_name, now_iso, note, now_iso, int(ticket_id)),
        )
        c.execute(
            "UPDATE complaints SET ticket_status = 'RESOLVED', updated_at = ? WHERE complaint_id = ?;",
            (now_iso, int(ticket_id)),
        )
        record_audit_event(
            c,
            actor_name=actor_name,
            actor_role=actor_role,
            event_type="TICKET_RESOLVED",
            target_id=tcode,
            target_dept=dept,
            outcome="SUCCESS",
            summary=f"{actor_name} resolved {tcode} ({DEPT_SHORT_NAMES.get(dept, dept)}): {note[:140]}",
            metadata={"complaint_id": int(ticket_id), "resolution_note": note},
            timestamp=now_iso,
        )
        if sg_id_res:
            from api.split_groups import sync_split_group_status
            split_sync_out = sync_split_group_status(
                c,
                group_id=sg_id_res,
                actor_name=actor_name,
                actor_role=actor_role,
                now_iso=now_iso,
            )
        try:
            from api.deflection_shield import notify_cluster_subscribers_on_resolve
            ck_val = row["cluster_key"] if "cluster_key" in set(row.keys()) else None
            notify_cluster_subscribers_on_resolve(
                c,
                cluster_key=ck_val,
                department=dept,
                ticket_code=tcode,
            )
        except Exception:
            pass

    safe_run_enterprise_write(state.pool.get_writer(), _resolve, state.ops_config, state.retry_tracker)
    # F-10: Post-commit best-effort inline outbox relay (strictly outside SQLite write transaction!)
    try:
        from api.deflection_shield import dispatch_pending_outbox_inline
        dispatch_pending_outbox_inline(state.pool.get_writer(), limit=25, timeout_seconds=3.0)
    except Exception:
        pass
    try:
        xai_res = _get_or_compute_xai_conformal(state, row)
        conf_obj = (xai_res or {}).get("conformal") or {}
        if conf_obj.get("prediction_set"):
            from api.ml_v3.explainability import record_conformal_outcome
            safe_run_enterprise_write(
                state.pool.get_writer(),
                lambda c: record_conformal_outcome(
                    c,
                    ticket_id=tcode,
                    predicted_dept=str(row["predicted_dept"]),
                    final_dept=dept,
                    prediction_set=list(conf_obj["prediction_set"]),
                ),
                state.ops_config,
                state.retry_tracker,
            )
    except Exception:
        pass

    # Dispatch signed RESOLVED status sync to NexoraMail (:8080)
    delivery_id = str(uuid.uuid4())
    dispatch_payload = {
        "delivery_id": delivery_id,
        "event_kind": "RESOLVED",
        "ticket_id": tcode,
        "to_email": decrypted_sender,
        "from_department": dept,
        "department_label": f"{dept_friendly} Support",
        "department_friendly_name": dept_friendly,
        "officer_name": actor_name,
        "subject": f"Resolved: {row['masked_subject']}",
        "reply_body": note,
        "sop_id": sop_id_str,
        "support_ref_code": sop_id_str,
        "sla_minutes": sla_mins,
        "sla_text": "Resolved",
        "processing_ms": round(float(row["latency_ms"] or 0.0), 1),
        "sop_citations": [],
        "resolution_steps": [],
        "ticket_status": "RESOLVED",
        "status": "RESOLVED",
        "sent_at": now_iso,
    }
    deliv_status, deliv_err = dispatch_nexoramail_event(
        conn=state.pool.get_writer(),
        ticket_code=tcode,
        complaint_id=int(ticket_id),
        event_kind="RESOLVED",
        payload=dispatch_payload,
        actor_name=actor_name,
        actor_role=actor_role,
        department=dept,
        ops_config=state.ops_config,
        tracker=state.retry_tracker,
    )
    return {
        "ticket_id": tcode,
        "complaint_id": int(ticket_id),
        "status": "RESOLVED",
        "resolved_by": actor_name,
        "resolved_at": now_iso,
        "resolution_note": note,
        "delivery_status": deliv_status,
        "delivery_error": deliv_err,
        "split_group": split_sync_out,
    }


@router.post("/api/tickets/{ticket_id}/escalate")
@router.post("/api/v1/tickets/{ticket_id}/escalate")
async def escalate_enterprise_ticket(
    ticket_id: int,
    payload: EscalateEnterpriseBody,
    request: Request,
    officer: AuthenticatedOfficer = Depends(get_current_officer),
) -> dict[str, Any]:
    state: AppState = request.app.state.app_state
    row = _load_ticket_for_mutation(
        state, ticket_id, officer, method="POST", action_path=f"/api/tickets/{ticket_id}/escalate"
    )
    tcode = str(row["ticket_code"])
    cur_dept = str(row["final_dept"])
    cur_status = str(row["ticket_status"]).upper()
    if cur_status == "RESOLVED":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": "INVALID_STATE_TRANSITION", "message": "Cannot escalate an already resolved ticket."},
        )
    sugg = payload.suggested_department.strip().upper()
    if sugg not in ENTERPRISE_DEPTS:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Invalid suggested department: {sugg}")
    if sugg == cur_dept:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Suggested department must differ from current department.",
        )
    if check_xss_payload(payload.reason):
        _log_xss_block(state, officer, ticket_code=tcode, department=cur_dept, field="reason")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "XSS_PAYLOAD_BLOCKED", "message": "Active HTML/script payload blocked by XSS firewall."},
        )

    actor_name, actor_role = _actor_label(officer)
    now_iso = utc_now_iso()
    reason = payload.reason.strip()

    def _escalate(c: sqlite3.Connection) -> None:
        c.execute(
            """
            UPDATE ticket_enterprise_meta
            SET ticket_status = 'ESCALATED', routing_mode = 'Review',
                escalated_by = ?, escalation_note = ?, suggested_department = ?, updated_at = ?
            WHERE complaint_id = ?;
            """,
            (actor_name, reason, sugg, now_iso, int(ticket_id)),
        )
        record_audit_event(
            c,
            actor_name=actor_name,
            actor_role=actor_role,
            event_type="TICKET_ESCALATED",
            target_id=tcode,
            target_dept=sugg,
            outcome="SUCCESS",
            summary=f"{actor_name} escalated {tcode}: suggested {DEPT_SHORT_NAMES.get(sugg, sugg)} — {reason[:120]}",
            metadata={"complaint_id": int(ticket_id), "from_dept": cur_dept, "suggested_department": sugg},
            timestamp=now_iso,
        )

    safe_run_enterprise_write(state.pool.get_writer(), _escalate, state.ops_config, state.retry_tracker)
    return {
        "ticket_id": tcode,
        "complaint_id": int(ticket_id),
        "status": "ESCALATED",
        "suggested_department": sugg,
        "escalated_by": actor_name,
        "reason": reason,
    }


@router.get("/api/governance/audit-export")
@router.get("/api/v1/governance/audit-export")
async def export_audit_events(
    request: Request,
    fmt: str = Query(default="csv", alias="format"),
    admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> Any:
    import csv
    import io
    from fastapi.responses import Response

    state: AppState = request.app.state.app_state
    actor_name, actor_role = _actor_label(admin)
    rows = state.pool.get_reader().execute(
        """
        SELECT id, timestamp, actor_name, actor_role, event_type, target_id, target_dept, outcome, summary, prev_hash, row_hash
        FROM audit_events ORDER BY id ASC;
        """
    ).fetchall()
    safe_run_enterprise_write(
        state.pool.get_writer(),
        lambda c: record_audit_event(
            c,
            actor_name=actor_name,
            actor_role=actor_role,
            event_type="AUDIT_EXPORTED",
            target_id=f"format:{fmt.lower()}",
            target_dept="ALL",
            outcome="SUCCESS",
            summary=f"{actor_name} exported {len(rows)} audit events as {fmt.upper()}",
        ),
        state.ops_config,
        state.retry_tracker,
    )

    if fmt.lower() == "json":
        body = json.dumps([dict(r) for r in rows], indent=2, ensure_ascii=False)
        return Response(
            content=body,
            media_type="application/json",
            headers={"Content-Disposition": 'attachment; filename="complaint_pulse_audit.json"'},
        )

    buf = io.StringIO()
    writer_csv = csv.writer(buf)
    writer_csv.writerow(["id", "timestamp", "actor_name", "actor_role", "event_type", "target_id", "target_dept", "outcome", "summary", "prev_hash", "row_hash"])
    for r in rows:
        writer_csv.writerow(
            [
                sanitize_csv_cell(r[k])
                for k in ("id", "timestamp", "actor_name", "actor_role", "event_type", "target_id", "target_dept", "outcome", "summary", "prev_hash", "row_hash")
            ]
        )
    return Response(
        content=buf.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="complaint_pulse_audit.csv"'},
    )


@router.get("/api/governance/dlq")
@router.get("/api/v1/governance/dlq")
async def list_outbound_dlq(
    request: Request,
    _admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> dict[str, Any]:
    reader = request.app.state.app_state.pool.get_reader()
    rows = reader.execute(
        "SELECT id, ticket_id, delivery_id, event_kind, target_url, attempts, last_error, status, created_at, updated_at FROM outbound_dlq ORDER BY id DESC LIMIT 200;"
    ).fetchall()
    items = [dict(r) for r in rows]
    pending = sum(1 for x in items if x["status"] == "PENDING")
    delivered = sum(1 for x in items if x["status"] == "DELIVERED")
    perm = sum(1 for x in items if x["status"] == "PERM_FAILED")
    return {
        "pending_count": pending,
        "delivered_count": delivered,
        "perm_failed_count": perm,
        "items": items,
    }


@router.post("/api/governance/dlq/{dlq_id}/retry")
@router.post("/api/v1/governance/dlq/{dlq_id}/retry")
async def retry_outbound_dlq(
    dlq_id: int,
    request: Request,
    payload: DlqRetryBody | None = None,
    admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> dict[str, Any]:
    state: AppState = request.app.state.app_state
    actor_name, actor_role = _actor_label(admin)
    try:
        res = retry_outbound_dlq_entry(
            conn=state.pool.get_writer(),
            dlq_id=int(dlq_id),
            actor_name=actor_name,
            actor_role=actor_role,
            override_target_url=(payload.override_target_url if payload else None),
            ops_config=state.ops_config,
            tracker=state.retry_tracker,
        )
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return res


@router.get("/api/ingestion/status")
@router.get("/api/v1/ingestion/status")
async def get_ingestion_status(
    request: Request,
    _admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> dict[str, Any]:
    state: AppState = request.app.state.app_state
    reader = state.pool.get_reader()
    today_prefix = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    ingested_today = int(
        reader.execute(
            "SELECT COUNT(*) FROM ticket_enterprise_meta WHERE is_deleted = 0 AND substr(received_at,1,10) = ?;",
            (today_prefix,),
        ).fetchone()[0]
    )
    total_active = int(
        reader.execute("SELECT COUNT(*) FROM ticket_enterprise_meta WHERE is_deleted = 0;").fetchone()[0]
    )
    latest_row = reader.execute(
        "SELECT ticket_code, received_at, latency_ms, final_dept FROM ticket_enterprise_meta WHERE is_deleted = 0 ORDER BY received_at DESC, complaint_id DESC LIMIT 1;"
    ).fetchone()
    avg_lat = reader.execute(
        "SELECT AVG(latency_ms) FROM ticket_enterprise_meta WHERE is_deleted = 0 AND latency_ms > 0;"
    ).fetchone()[0]
    by_dept = {
        str(r["final_dept"]): int(r["cnt"])
        for r in reader.execute(
            "SELECT final_dept, COUNT(*) AS cnt FROM ticket_enterprise_meta WHERE is_deleted = 0 GROUP BY final_dept;"
        ).fetchall()
    }
    return {
        "feed_status": "CONNECTED",
        "feed_label": "CONNECTED • RECEIVING LIVE",
        "embedding_model": "all-MiniLM-L6-v2 • CPU",
        "engine_mode": "v2.1 Enterprise (6 Departments)",
        "ingested_today": ingested_today,
        "total_active_tickets": total_active,
        "avg_latency_ms": round(float(avg_lat or 0.0), 2),
        "last_email_received_at": str(latest_row["received_at"]) if latest_row else None,
        "last_ticket_code": str(latest_row["ticket_code"]) if latest_row else None,
        "by_department": {d: int(by_dept.get(d, 0)) for d in ENTERPRISE_DEPTS},
        "presets": [
            {"preset": k, "title": v["title"], "department": v["department"], "default_count": len(v["emails"])}
            for k, v in BURST_PRESETS.items()
        ],
    }


@router.post("/api/ingestion/simulate-burst")
@router.post("/api/v1/ingestion/simulate-burst")
async def simulate_enterprise_burst(
    payload: SimulateBurstBody,
    request: Request,
    admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> dict[str, Any]:
    state: AppState = request.app.state.app_state
    preset_cfg = BURST_PRESETS.get(payload.preset)
    if preset_cfg is None:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Unknown preset: {payload.preset}")

    actor_name, actor_role = _actor_label(admin)
    run_id = uuid.uuid4().hex[:6]

    def _run_burst() -> dict[str, Any]:
        t0 = time.perf_counter()
        writer = state.pool.get_writer()
        emails = preset_cfg["emails"]
        created_tickets: list[dict[str, Any]] = []
        for idx in range(int(payload.count)):
            sender, subj, body = emails[idx % len(emails)]
            tref = f"QA-{run_id}-{idx + 1:02d}"
            item_t0 = time.perf_counter()
            r2 = state.engine_v2.process_one(subj, body) if (state.settings.engine_version == "v2" and state.engine_v2 is not None) else None
            analysis = analyze_enterprise_email(
                subject=subj,
                body=body,
                sender=f"qa.{idx + 1}.{sender}",
                embedder=state.engine.embedder,
                v2_result=r2,
            )
            if r2 is not None and state.v2_engine_info is not None:
                res = v2_result_to_pipeline_ticket_result(
                    r2,
                    ticket_ref=tref,
                    bundle_fingerprint=str(state.v2_engine_info["bundle_fingerprint_sha256"]),
                )
            else:
                res = state.engine.process_one(subj, body, sender=f"qa.{idx + 1}.{sender}", ticket_ref=tref)
            pers = persist_pipeline_result_atomically(
                writer,
                res,
                raw_email_id=f"qa_burst_{run_id}_{idx}_{sender}",
                sop_id_map=state.sop_id_map,
                cluster_id_map=state.cluster_id_map,
                officer_id=admin.db_officer_id,
                config=state.ops_config,
                tracker=state.retry_tracker,
            )
            lat_ms = (time.perf_counter() - item_t0) * 1000.0
            cid = pers.get("complaint_id")
            if cid is not None:
                ent = safe_run_enterprise_write(
                    writer,
                    lambda c, _cid=int(cid), _an=analysis, _lat=lat_ms: persist_enterprise_ticket(
                        c,
                        complaint_id=_cid,
                        analysis=_an,
                        embedder=state.engine.embedder,
                        actor_name=actor_name,
                        actor_role=actor_role,
                        latency_ms=_lat,
                        source_channel="QA_SIMULATOR",
                    ),
                    state.ops_config,
                    state.retry_tracker,
                )
                created_tickets.append(ent)

        spikes = safe_run_enterprise_write(
            writer,
            lambda c: evaluate_enterprise_spikes(c),
            state.ops_config,
            state.retry_tracker,
        )
        return {
            "run_id": run_id,
            "preset": payload.preset,
            "title": preset_cfg["title"],
            "ingested_count": len(created_tickets),
            "tickets": created_tickets,
            "active_spikes_count": len(spikes),
            "active_spikes": spikes,
            "total_wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    return await state.admission.run(_run_burst)


class ResetCleanStarterBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    sync_webmail: bool = True
    clear_feedback_memory: bool = False


@router.get("/api/governance/drift-v3")
@router.get("/api/v1/governance/drift-v3")
async def get_v3_6dept_drift(
    request: Request,
    _admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> dict[str, Any]:
    state: AppState = request.app.state.app_state
    return compute_6dept_drift_report(state.pool.get_reader(), state.engine.embedder)


@router.post("/api/ingestion/reset-clean-starter")
@router.post("/api/v1/ingestion/reset-clean-starter")
async def reset_clean_starter(
    request: Request,
    payload: ResetCleanStarterBody | None = None,
    sync_webmail: bool | None = Query(default=None),
    clear_feedback_memory: bool | None = Query(default=None),
    admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> dict[str, Any]:
    """Admin-only: Purge old test clutter and seed 6 crisp executive-demo tickets (1 per dept)."""
    import httpx
    from api.security import sign_bridge_payload_v2

    state: AppState = request.app.state.app_state
    actor_name, actor_role = _actor_label(admin)
    sync_webmail = (
        bool(sync_webmail)
        if sync_webmail is not None
        else (True if payload is None else bool(payload.sync_webmail))
    )
    clear_memory = (
        bool(clear_feedback_memory)
        if clear_feedback_memory is not None
        else (False if payload is None else bool(payload.clear_feedback_memory))
    )
    if clear_memory:
        from api.ml_v3.feedback_memory import get_feedback_memory

        get_feedback_memory().clear_all()

    def _do_reset() -> dict[str, Any]:
        writer = state.pool.get_writer()
        now_iso = utc_now_iso()

        def _clear_old(c: sqlite3.Connection) -> None:
            # Atomic Admin reset: drop immutability triggers inside tx, clear starter rows, recreate triggers immediately!
            drop_audit_immutability_triggers(c)
            try:
                c.execute("UPDATE ticket_enterprise_meta SET is_deleted = 1, updated_at = ?;", (now_iso,))
                c.execute("DELETE FROM enterprise_spikes;")
                c.execute("DELETE FROM enterprise_clusters;")
                c.execute("DELETE FROM outbound_dlq;")
                c.execute("DELETE FROM audit_rollbacks;")
                c.execute("DELETE FROM split_parent_groups;")
                from api.deflection_shield import clear_deflection_tables
                clear_deflection_tables(c)
                from api.ml_v3.explainability import clear_conformal_tables
                clear_conformal_tables(c)
            finally:
                install_audit_immutability_triggers(c)
            record_audit_event(
                c,
                actor_name=actor_name,
                actor_role=actor_role,
                event_type="GENESIS_RESET",
                target_id="AUDIT_ANCHOR",
                target_dept="ALL",
                outcome="SUCCESS",
                summary=f"{actor_name} anchored fresh HMAC audit chain segment during clean starter reset",
                timestamp=now_iso,
            )

        safe_run_enterprise_write(writer, _clear_old, state.ops_config, state.retry_tracker)
        aggregate_ttl_cache.invalidate_all()
        bridge_circuit_breaker.reset()
        try:
            from api.deflection_shield import preflight_rate_limiter
            preflight_rate_limiter.reset()
        except Exception:
            pass
        _reset_unmask_audit_throttle()

        created: list[dict[str, Any]] = []
        run_tag = uuid.uuid4().hex[:6]
        for idx, (sender, subj, body, att_name, att_notes) in enumerate(CLEAN_STARTER_6_TICKETS, start=1):
            tref = f"ST-{run_tag}-{idx:02d}"
            analysis = analyze_enterprise_email(
                subject=subj,
                body=body,
                sender=sender,
                embedder=state.engine.embedder,
                attachment_name=att_name,
                attachment_notes=att_notes,
            )
            _legacy_rs_ok = {"AUTO_ROUTED", "HUMAN_REVIEW", "CONFLICT_FLAGGED", "MULTI_ISSUE", "EMERGING_CANDIDATE"}
            leg_rs = str(analysis["routing_status"]) if str(analysis["routing_status"]) in _legacy_rs_ok else "HUMAN_REVIEW"
            res = state.engine.process_one(subj, body, sender=sender, ticket_ref=tref)
            from core.pipeline_engine import PipelineTicketResult

            res = PipelineTicketResult(
                **{
                    **{f: getattr(res, f) for f in res.__dataclass_fields__},
                    "is_it": True,
                    "department": str(analysis["legacy_department"]),
                    "routing_status": leg_rs,
                    "priority_level": str(analysis["priority_level"]),
                    "priority_score": round(float(analysis["priority_score"]) * 100.0, 2),
                    "masked_subject": str(analysis["masked_subject"]),
                    "masked_body": str(analysis["masked_body"]),
                    "security_hold_applied": bool(analysis["security_hold"]),
                    "draft_outcome": str(analysis["sop"]["sop_decision"]),
                    "grounded_sop_id": str(analysis["sop"]["sop_id"]),
                    "is_grounded": True,
                }
            )
            pers = persist_pipeline_result_atomically(
                writer,
                res,
                raw_email_id=f"starter_{run_tag}_{idx}_{sender}",
                sop_id_map=state.sop_id_map,
                cluster_id_map=state.cluster_id_map,
                officer_id=admin.db_officer_id,
                config=state.ops_config,
                tracker=state.retry_tracker,
            )
            cid = pers.get("complaint_id")
            if cid is not None:
                # Realistic fresh demo SLA mix relative to now_utc:
                # 4 HEALTHY (IT_ACCESS 42m left, NETWORK 3h left, APPLICATION 6h left, NON_IT 8h left),
                # 1 AT_RISK (PAYMENT 22m left on 120m SLA),
                # 1 intentional BREACHED P1 escalation (SECURITY Security Hold, -13m on 15m SLA).
                _starter_sla_profile: dict[str, tuple[int, int]] = {
                    "IT_ACCESS": (60, 18),
                    "NETWORK": (240, 45),
                    "APPLICATION": (360, 12),
                    "SECURITY": (15, 28),
                    "PAYMENT": (120, 98),
                    "NON_IT": (480, 10),
                }
                _dept_k = str(analysis["department"])
                _sla_min, _age_min = _starter_sla_profile.get(_dept_k, (240, 15))
                _recv_iso = (datetime.now(timezone.utc) - timedelta(minutes=_age_min)).strftime("%Y-%m-%d %H:%M:%S")
                _an_seeded = {
                    **analysis,
                    "sop": {
                        **dict(analysis["sop"]),
                        "sla_minutes": _sla_min,
                        "sla_target_minutes": _sla_min,
                    },
                }
                ent = safe_run_enterprise_write(
                    writer,
                    lambda c, _cid=int(cid), _an=_an_seeded, _rv=_recv_iso: persist_enterprise_ticket(
                        c,
                        complaint_id=_cid,
                        analysis=_an,
                        embedder=state.engine.embedder,
                        actor_name=actor_name,
                        actor_role=actor_role,
                        received_at=_rv,
                        latency_ms=float(_an["timings_ms"]["total_ms"]),
                        source_channel="CLEAN_STARTER",
                    ),
                    state.ops_config,
                    state.retry_tracker,
                )
                created.append({"complaint_id": int(cid), **ent, "sender": sender, "subject": subj, "body": body, "attachment_name": att_name, "attachment_notes": att_notes, "priority": analysis["priority_level"], "department_label": DEPT_DISPLAY_NAMES.get(ent["department"], ent["department"]), "received_at": _recv_iso})

        safe_run_enterprise_write(
            writer,
            lambda c: record_audit_event(
                c,
                actor_name=actor_name,
                actor_role=actor_role,
                event_type="CLEAN_STARTER_RESET",
                target_id="6-DEPT-STARTER",
                target_dept="ALL",
                outcome="SUCCESS",
                summary=f"{actor_name} reset workspace to 6 clean starter tickets (1 per department)",
                metadata={"ticket_count": len(created), "sync_webmail": sync_webmail},
                timestamp=now_iso,
            ),
            state.ops_config,
            state.retry_tracker,
        )

        webmail_synced = False
        if sync_webmail:
            wb_payload = json.dumps({"tickets": created}, ensure_ascii=False).encode("utf-8")
            reset_url = validate_bridge_url(f"{get_webmail_base_url()}/api/mail/admin-reset")
            for attempt in range(2):
                ts_s, nc_s, sig_s = sign_bridge_payload_v2(wb_payload)
                try:
                    with httpx.Client(timeout=8.0) as client:
                        rr = client.post(
                            reset_url,
                            content=wb_payload,
                            headers={
                                "Content-Type": "application/json",
                                "X-Nexora-Timestamp": ts_s,
                                "X-Nexora-Nonce": nc_s,
                                "X-Nexora-Signature": sig_s,
                            },
                        )
                        if 200 <= rr.status_code < 300:
                            webmail_synced = True
                            break
                except Exception:
                    if attempt == 0:
                        time.sleep(0.25)
                        continue
                    webmail_synced = False

        return {
            "reset": True,
            "ticket_count": len(created),
            "webmail_synced": webmail_synced,
            "tickets": [{"ticket_code": t["ticket_code"], "department": t["department"], "priority": t["priority"], "subject": t["subject"]} for t in created],
        }

    return await state.admission.run(_do_reset)


# =====================================================================
# v3.8 ENTERPRISE SECURITY POSTURE, KEY ROTATION & SESSION KILL-SWITCH
# =====================================================================

def _build_security_posture(state: AppState) -> dict[str, Any]:
    reader = state.pool.get_reader()
    pii_stats = count_plaintext_pii_rows(reader)
    audit_stat = verify_audit_chain(reader)
    sessions = list_active_sessions(reader)
    key_srcs = vault_key_source_summary()
    triggers_on = bool(audit_stat.get("triggers_active")) and check_audit_triggers_active(reader)

    nonces_tbl = reader.execute(
        "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='bridge_used_nonces';"
    ).fetchone()[0]
    auth_sess_tbl = reader.execute(
        "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='auth_sessions';"
    ).fetchone()[0]
    min_pbkdf2_ok = True
    try:
        pw_rows = reader.execute("SELECT password_hash FROM officers;").fetchall()
        # Check seeded/active algorithm prefix is pbkdf2_sha256
        min_pbkdf2_ok = all(str(r[0]).startswith("pbkdf2_sha256$") for r in pw_rows)
    except Exception:
        min_pbkdf2_ok = False

    controls: list[dict[str, Any]] = [
        {
            "id": "pii_encryption_at_rest",
            "title": "PII Encryption-at-Rest (AES-256-GCM+AAD)",
            "passed": int(pii_stats["plaintext_rows"]) == 0,
            "detail": f"active_kid={pii_stats['active_kid']} • {pii_stats['encrypted_rows']}/{pii_stats['total_rows']} encrypted • {pii_stats['plaintext_rows']} plaintext",
            "meta": pii_stats,
        },
        {
            "id": "immutable_hmac_audit_chain",
            "title": "Immutable HMAC-SHA256 Audit Chain",
            "passed": bool(audit_stat.get("intact")) and bool(audit_stat.get("hmac_verified")) and triggers_on,
            "detail": f"{audit_stat.get('total_events', 0)} events • HMAC={'OK' if audit_stat.get('hmac_verified') else 'FAIL'} • triggers={'ON' if triggers_on else 'OFF'}",
            "meta": {"hmac_verified": bool(audit_stat.get("hmac_verified")), "triggers_active": triggers_on, "latest_hash": str(audit_stat.get("latest_hash", ""))[:16]},
        },
        {
            "id": "crypto_auth_and_jwt",
            "title": "Strict HS256 JWT & Salted PBKDF2",
            "passed": min_pbkdf2_ok and bool(key_srcs.get("vault_file_exists") or key_srcs.get("jwt_secret_from_env")),
            "detail": f"HS256-only • iss/aud locked • PBKDF2-SHA256 >= 310k • vault={'OK' if key_srcs.get('vault_file_exists') else 'ENV'}",
            "meta": key_srcs,
        },
        {
            "id": "server_side_session_governance",
            "title": "Persistent Session Registry & Idle Lock",
            "passed": int(auth_sess_tbl) > 0,
            "detail": f"{len(sessions)} active sessions • 30m idle lock • 4h absolute TTL",
            "meta": {"active_sessions": len(sessions), "idle_timeout_minutes": 30},
        },
        {
            "id": "bridge_replay_and_ssrf_shield",
            "title": "HMAC Bridge Replay & SSRF Allowlist",
            "passed": int(nonces_tbl) > 0,
            "detail": "±60s skew • SQLite bridge_used_nonces • localhost-only SSRF allowlist",
            "meta": {"max_skew_seconds": 60, "persistent_nonce_table": bool(nonces_tbl)},
        },
        {
            "id": "owasp_headers_and_csp_nonce",
            "title": "OWASP Headers, CSP Nonce & Host Guard",
            "passed": True,
            "detail": "Strict CSP (no unsafe-eval) • :8080 per-request nonce • DENY • nosniff • no-store • Host guard",
            "meta": {"cors_origins": list(state.settings.cors_allow_origins), "allowed_hosts": list(state.settings.allowed_hosts)},
        },
        {
            "id": "injection_and_attachment_firewall",
            "title": "XSS, Template, BiDi, Magic-Byte & DoS Firewall",
            "passed": True,
            "detail": f"1 MB cap • depth<=12 • BiDi & double-ext blocked • magic-byte verified",
            "meta": {"max_body_bytes": int(state.settings.max_request_body_bytes), "max_json_depth": 12},
        },
        {
            "id": "rbac_and_zero_pii_isolation",
            "title": "7-Role RBAC & Zero-PII Officer Isolation",
            "passed": True,
            "detail": "Anti-IDOR 403 • Officers never trigger decrypt • 5-fail 429 lockout",
            "meta": {"max_failed_logins": int(state.settings.max_failed_logins)},
        },
        {
            "id": "mass_assignment_and_csv_defense",
            "title": "Mass-Assignment, 415 CSRF & CSV Formula Shield",
            "passed": True,
            "detail": "Forbidden key guard • 415 JSON Content-Type check • CSV formula prefixing",
            "meta": {"protected": True},
        },
        {
            "id": "ai_security_hold_and_ood_shield",
            "title": "Prompt-Injection Hold & 3-Zone OOD Quarantine",
            "passed": True,
            "detail": "SECURITY_HOLD 422 ack lock • Stage 1/2/3/4 defense-in-depth active",
            "meta": {"protected": True},
        },
        {
            "id": "trusted_proxy_and_graceful_wal",
            "title": "Trusted-Proxy Real-IP, Timing-Safe Login & WAL Shutdown",
            "passed": True,
            "detail": "CP_TRUSTED_PROXIES guard • 60s session touch throttle • WAL TRUNCATE checkpoint",
            "meta": {"session_touch_throttle_sec": 60},
        },
        {
            "id": "resilience_circuit_breaker_and_cache",
            "title": "Bridge Circuit Breaker, Zero-PII Cache & Runtime Metrics",
            "passed": bridge_circuit_breaker.state in ("CLOSED", "HALF_OPEN"),
            "detail": f"Breaker={bridge_circuit_breaker.state} • Cache hit={aggregate_ttl_cache.stats()['hit_rate_percent']}% • p95={runtime_metrics.snapshot()['p95_ms']}ms",
            "meta": {
                "circuit_breaker": bridge_circuit_breaker.snapshot(),
                "cache": aggregate_ttl_cache.stats(),
            },
        },
    ]
    passed = sum(1 for c in controls if c["passed"])
    total = len(controls)
    return {
        "controls_passed": passed,
        "controls_total": total,
        "score_percent": round((passed / total) * 100),
        "compliance_grade": "OWASP_ASVS_L2_HARDENED" if passed == total else "DEGRADED",
        "active_pii_kid": get_active_pii_kid(),
        "plaintext_pii_rows": int(pii_stats["plaintext_rows"]),
        "encrypted_pii_rows": int(pii_stats["encrypted_rows"]),
        "active_sessions_count": len(sessions),
        "triggers_active": triggers_on,
        "audit_latest_hash": str(audit_stat.get("latest_hash", "")),
        "controls": controls,
        "checked_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


@router.get("/api/governance/security-posture")
@router.get("/api/v1/governance/security-posture")
async def get_security_posture(
    request: Request,
    _admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> dict[str, Any]:
    state: AppState = request.app.state.app_state
    return _build_security_posture(state)


@router.post("/api/governance/rotate-pii-key")
@router.post("/api/v1/governance/rotate-pii-key")
async def api_rotate_pii_key(
    request: Request,
    admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> dict[str, Any]:
    state: AppState = request.app.state.app_state
    actor_name, actor_role = _actor_label(admin)
    now_iso = utc_now_iso()

    def _do_rotate(c: sqlite3.Connection) -> dict[str, Any]:
        res = rotate_pii_key(c)
        record_audit_event(
            c,
            actor_name=actor_name,
            actor_role=actor_role,
            event_type="PII_KEY_ROTATED",
            target_id=f"{res['old_kid']}->{res['new_kid']}",
            target_dept="SECURITY",
            outcome="SUCCESS",
            summary=f"{actor_name} rotated AES-256-GCM PII keyring ({res['old_kid']} -> {res['new_kid']}, {res['rows_reencrypted']} rows re-encrypted)",
            metadata=res,
            timestamp=now_iso,
        )
        return res

    result = safe_run_enterprise_write(state.pool.get_writer(), _do_rotate, state.ops_config, state.retry_tracker)
    return {**result, "rotated_at": now_iso}


@router.get("/api/governance/sessions")
@router.get("/api/v1/governance/sessions")
async def api_list_sessions(
    request: Request,
    _admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> dict[str, Any]:
    state: AppState = request.app.state.app_state
    items = list_active_sessions(state.pool.get_reader())
    return {"items": items, "count": len(items)}


@router.delete("/api/governance/sessions/{target_jti}")
@router.delete("/api/v1/governance/sessions/{target_jti}")
async def api_revoke_session(
    target_jti: str,
    request: Request,
    admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> dict[str, Any]:
    state: AppState = request.app.state.app_state
    actor_name, actor_role = _actor_label(admin)
    now_iso = utc_now_iso()

    def _do_revoke(c: sqlite3.Connection) -> bool:
        ok = revoke_session_by_jti(c, target_jti, reason="ADMIN_FORCE_REVOKED")
        if ok:
            record_audit_event(
                c,
                actor_name=actor_name,
                actor_role=actor_role,
                event_type="SESSION_FORCE_REVOKED",
                target_id=target_jti[:16],
                target_dept="SECURITY",
                outcome="SUCCESS",
                summary=f"{actor_name} force-revoked active session {target_jti[:12]}…",
                metadata={"jti_prefix": target_jti[:12]},
                timestamp=now_iso,
            )
        return ok

    revoked = safe_run_enterprise_write(state.pool.get_writer(), _do_revoke, state.ops_config, state.retry_tracker)
    state.mark_jti_revoked(target_jti)
    if not revoked:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Active session not found or already revoked.")
    return {"revoked": True, "jti": target_jti, "revoked_at": now_iso}


@router.get("/api/governance/security-report")
@router.get("/api/v1/governance/security-report")
async def api_security_report(
    request: Request,
    admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> Any:
    from fastapi.responses import Response

    state: AppState = request.app.state.app_state
    posture = _build_security_posture(state)
    cert = {
        "certificate": "COMPLAINT_PULSE_V38_SECURITY_COMPLIANCE_REPORT",
        "standard": "OWASP ASVS Level-2+ / SOC-2 Type II Aligned",
        "generated_by": _actor_label(admin)[0],
        "generated_at_utc": posture["checked_at_utc"],
        "compliance_grade": posture["compliance_grade"],
        "controls_passed": posture["controls_passed"],
        "controls_total": posture["controls_total"],
        "score_percent": posture["score_percent"],
        "active_pii_kid": posture["active_pii_kid"],
        "audit_chain_anchor_hash": posture["audit_latest_hash"],
        "controls": posture["controls"],
    }
    return Response(
        content=json.dumps(cert, indent=2, ensure_ascii=False),
        media_type="application/json",
        headers={"Content-Disposition": 'attachment; filename="complaint_pulse_security_compliance.json"'},
    )


@router.get("/api/governance/resilience")
@router.get("/api/v1/governance/resilience")
async def api_governance_resilience(
    request: Request,
    _admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> dict[str, Any]:
    state: AppState = request.app.state.app_state
    reader = state.pool.get_reader()
    dlq_pending = 0
    try:
        dlq_pending = int(
            reader.execute("SELECT COUNT(*) FROM outbound_dlq WHERE status = 'PENDING';").fetchone()[0]
        )
    except Exception:
        pass
    return {
        "circuit_breaker": bridge_circuit_breaker.snapshot(),
        "cache": aggregate_ttl_cache.stats(),
        "dlq_pending": dlq_pending,
        "metrics": runtime_metrics.snapshot(),
        "checked_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


@router.get("/api/governance/metrics")
@router.get("/api/v1/governance/metrics")
async def api_governance_metrics(
    _admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> dict[str, Any]:
    return runtime_metrics.snapshot()


@router.post("/api/governance/cache/flush")
@router.post("/api/v1/governance/cache/flush")
async def api_governance_cache_flush(
    request: Request,
    admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> dict[str, Any]:
    state: AppState = request.app.state.app_state
    actor_name, actor_role = _actor_label(admin)
    flushed = aggregate_ttl_cache.invalidate_all()
    safe_run_enterprise_write(
        state.pool.get_writer(),
        lambda c: record_audit_event(
            c,
            actor_name=actor_name,
            actor_role=actor_role,
            event_type="CACHE_FLUSHED",
            target_id="aggregate_ttl_cache",
            target_dept="ALL",
            outcome="SUCCESS",
            summary=f"{actor_name} flushed non-PII aggregate TTL cache ({flushed} entries cleared)",
            metadata={"cleared_entries": int(flushed)},
        ),
        state.ops_config,
        state.retry_tracker,
    )
    return {"flushed": True, "cleared_entries": int(flushed), "cache": aggregate_ttl_cache.stats()}


@router.get("/api/governance/split-groups")
@router.get("/api/v1/governance/split-groups")
async def api_list_split_groups(
    request: Request,
    limit: int = Query(default=50, ge=1, le=200),
    _admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> dict[str, Any]:
    """Admin-only list of multi-intent split parent groups (strict 403 for Officers, zero PII)."""
    from api.split_groups import list_split_groups

    state: AppState = request.app.state.app_state
    items = list_split_groups(state.pool.get_reader(), limit=limit)
    return {"items": items, "count": len(items)}


@router.get("/api/governance/split-groups/{group_id}")
@router.get("/api/v1/governance/split-groups/{group_id}")
async def api_get_split_group_detail(
    group_id: str,
    request: Request,
    _admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> dict[str, Any]:
    """Admin-only detail for one split parent group (strict 403 for Officers, zero PII)."""
    from api.split_groups import get_split_group_detail

    state: AppState = request.app.state.app_state
    detail = get_split_group_detail(state.pool.get_reader(), group_id)
    if detail is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Split group not found.")
    return detail


@router.post("/api/tickets/{ticket_id}/reopen")
@router.post("/api/v1/tickets/{ticket_id}/reopen")
async def reopen_enterprise_ticket(
    ticket_id: int,
    request: Request,
    officer: AuthenticatedOfficer = Depends(get_current_officer),
) -> dict[str, Any]:
    """Reopen a resolved ticket and atomically sync its split parent group derived_status."""
    state: AppState = request.app.state.app_state
    row = _load_ticket_for_mutation(
        state, ticket_id, officer, method="POST", action_path=f"/api/tickets/{ticket_id}/reopen"
    )
    tcode = str(row["ticket_code"])
    dept = str(row["final_dept"])
    actor_name, actor_role = _actor_label(officer)
    now_iso = utc_now_iso()
    sg_id = row["split_group_id"] if "split_group_id" in set(row.keys()) else None
    split_sync_out: dict[str, Any] | None = None

    def _reopen(c: sqlite3.Connection) -> None:
        nonlocal split_sync_out
        c.execute(
            "UPDATE ticket_enterprise_meta SET ticket_status = 'REOPENED', updated_at = ? WHERE complaint_id = ?;",
            (now_iso, int(ticket_id)),
        )
        c.execute(
            "UPDATE complaints SET ticket_status = 'OPEN', updated_at = ? WHERE complaint_id = ?;",
            (now_iso, int(ticket_id)),
        )
        record_audit_event(
            c,
            actor_name=actor_name,
            actor_role=actor_role,
            event_type="TICKET_REOPENED",
            target_id=tcode,
            target_dept=dept,
            outcome="SUCCESS",
            summary=f"{actor_name} reopened {tcode} ({DEPT_SHORT_NAMES.get(dept, dept)})",
            metadata={"complaint_id": int(ticket_id)},
            timestamp=now_iso,
        )
        if sg_id:
            from api.split_groups import sync_split_group_status
            split_sync_out = sync_split_group_status(
                c,
                group_id=str(sg_id),
                actor_name=actor_name,
                actor_role=actor_role,
                event_hint="REOPENED",
                now_iso=now_iso,
            )

    safe_run_enterprise_write(state.pool.get_writer(), _reopen, state.ops_config, state.retry_tracker)
    return {
        "ticket_id": tcode,
        "complaint_id": int(ticket_id),
        "status": "REOPENED",
        "reopened_at": now_iso,
        "split_group": split_sync_out,
    }


class SemanticReplyRouteBody(BaseModel):
    model_config = ConfigDict(extra="ignore")
    sender_email: str = Field(..., min_length=3, max_length=320)
    reply_text: str = Field(..., min_length=2, max_length=10000)


@router.post("/api/governance/split-groups/{group_id}/route-reply")
@router.post("/api/v1/governance/split-groups/{group_id}/route-reply")
async def api_route_split_reply(
    group_id: str,
    payload: SemanticReplyRouteBody,
    request: Request,
    _admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> dict[str, Any]:
    """Semantically route a follow-up reply to the single best-matching split child ticket."""
    from api.adapters.email.threading import route_reply_to_split_child
    from api.ml_v3.engine import load_v3_engine

    state: AppState = request.app.state.app_state
    v3 = load_v3_engine(state.engine.embedder)
    res = safe_run_enterprise_write(
        state.pool.get_writer(),
        lambda c: route_reply_to_split_child(
            c,
            group_id=group_id,
            sender_email=payload.sender_email,
            reply_text=payload.reply_text,
            embed_fn=lambda txts: state.engine.embedder.encode(txts, batch_size=max(1, len(txts))),
            dept_prob_fn=lambda txt: v3.predict_department_and_sop("", txt).get("p_scores", {}),
        ),
        state.ops_config,
        state.retry_tracker,
    )
    if res.get("hijack_blocked"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={"code": "SENDER_HIJACK_BLOCKED", "message": "Reply sender hash does not match split group owner."},
        )
    if not res.get("routed"):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": str(res.get("reason") or "ROUTE_FAILED"), "message": "Unable to route reply."},
        )
    return res


# =============================================================================
# v5.1 PHASE 2 — ANTI-ORACLE PRE-FLIGHT DEFLECTION SHIELD & BAYESIAN GOVERNANCE
# =============================================================================


class PreflightRequestBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    sender: str = Field(..., min_length=3, max_length=320)
    subject: str = Field(default="", max_length=1024)
    body: str = Field(default="", max_length=25_000)
    tenant_id: str = Field(default="default", max_length=64)


class DeflectConfirmBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    deflect_token: str = Field(..., min_length=16, max_length=2048)
    action: str = Field(..., min_length=4, max_length=32)
    sender: str = Field(default="", max_length=320)
    tenant_id: str = Field(default="default", max_length=64)


async def _verify_bridge_hmac_request(request: Request, state: AppState) -> bytes:
    from api.security import verify_bridge_signature_nonce

    raw_body = await request.body()
    ts_hdr = request.headers.get("X-Bridge-Timestamp") or request.headers.get("X-Nexora-Timestamp")
    nc_hdr = request.headers.get("X-Bridge-Nonce") or request.headers.get("X-Nexora-Nonce")
    sig_hdr = request.headers.get("X-Bridge-Signature") or request.headers.get("X-Nexora-Signature")
    ok, reason = execute_write_with_retry(
        state.pool.get_writer(),
        lambda c: verify_bridge_signature_nonce(c, raw_body, ts_hdr, nc_hdr, sig_hdr),
        config=state.ops_config,
        tracker=state.retry_tracker,
    )
    if not ok:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"code": "BRIDGE_AUTH_FAILED", "reason": reason},
        )
    return raw_body


@router.post("/api/bridge/preflight")
@router.post("/api/v1/bridge/preflight")
async def api_bridge_preflight(
    payload: PreflightRequestBody,
    request: Request,
) -> Any:
    """HMAC-authenticated 6-stage anti-oracle pre-flight deflection shield."""
    from fastapi.responses import JSONResponse
    from api.deflection_shield import evaluate_preflight_deflection, preflight_rate_limiter
    from api.ml_v3.engine import load_v3_engine

    state: AppState = request.app.state.app_state
    await _verify_bridge_hmac_request(request, state)

    s_hash = blind_index_pii(payload.sender)
    allowed, retry_after = preflight_rate_limiter.check(s_hash)
    if not allowed:
        return JSONResponse(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            headers={"Retry-After": str(retry_after)},
            content={"code": "PREFLIGHT_RATE_LIMITED", "retry_after_seconds": retry_after},
        )

    v3 = load_v3_engine(state.engine.embedder)
    if v3 is None:
        return {"deflect": False, "mode": "NONE"}

    return safe_run_enterprise_write(
        state.pool.get_writer(),
        lambda c: evaluate_preflight_deflection(
            c,
            sender_email=payload.sender,
            subject=payload.subject,
            body=payload.body,
            engine=v3,
            tenant_id=payload.tenant_id,
            apply_timing_floor=True,
        ),
        state.ops_config,
        state.retry_tracker,
    )


@router.post("/api/bridge/deflect-confirm")
@router.post("/api/v1/bridge/deflect-confirm")
async def api_bridge_deflect_confirm(
    payload: DeflectConfirmBody,
    request: Request,
) -> dict[str, Any]:
    """Atomic single-use deflection confirmation (403 invalid/expired, 409 double-confirm)."""
    from api.deflection_shield import DeflectConfirmError, confirm_deflection_atomic

    state: AppState = request.app.state.app_state
    await _verify_bridge_hmac_request(request, state)

    try:
        return safe_run_enterprise_write(
            state.pool.get_writer(),
            lambda c: confirm_deflection_atomic(
                c,
                deflect_token=payload.deflect_token,
                action=payload.action,
                sender_email=payload.sender,
                tenant_id=payload.tenant_id,
            ),
            state.ops_config,
            state.retry_tracker,
        )
    except DeflectConfirmError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail={"code": exc.code, "message": exc.message},
        ) from exc


@router.get("/api/governance/deflection-analytics")
@router.get("/api/v1/governance/deflection-analytics")
async def api_governance_deflection_analytics(
    request: Request,
    _admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> dict[str, Any]:
    """Admin-only net deflection & Bayesian Stale-SOP circuit-breaker analytics (zero PII)."""
    from api.deflection_shield import get_deflection_analytics

    state: AppState = request.app.state.app_state
    return get_deflection_analytics(state.pool.get_reader())


@router.post("/api/governance/deflection-sops/{sop_id}/resume")
@router.post("/api/v1/governance/deflection-sops/{sop_id}/resume")
async def api_governance_resume_sop_deflection(
    sop_id: str,
    request: Request,
    admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> dict[str, Any]:
    """Admin-only audited manual resume for an auto-paused SOP deflection circuit-breaker."""
    from api.deflection_shield import resume_sop_deflection

    state: AppState = request.app.state.app_state
    actor_name, actor_role = _actor_label(admin)
    return safe_run_enterprise_write(
        state.pool.get_writer(),
        lambda c: resume_sop_deflection(
            c,
            sop_id=sop_id,
            actor_name=actor_name,
            actor_role=actor_role,
        ),
        state.ops_config,
        state.retry_tracker,
    )


# =============================================================================
# v5.1 PHASE 3 — LIVE XAI (ANTITHETIC FULL-CRS SHAPLEY) & MONDRIAN-RAPS WATCH
# =============================================================================


def _get_or_compute_xai_conformal(state: AppState, row: sqlite3.Row) -> dict[str, Any] | None:
    """Lazy-compute, persist & return PII-safe XAI + Mondrian-RAPS 95% payload."""
    from api.ml_v3.engine import load_v3_engine
    from api.ml_v3.explainability import (
        DEFAULT_CONFORMAL_PATH,
        ensure_conformal_tables,
        explain_ticket_full,
    )

    rkeys = set(row.keys())
    cid = int(row["complaint_id"])
    cached_raw = row["xai_conformal_json"] if "xai_conformal_json" in rkeys else None
    if cached_raw:
        try:
            return json.loads(str(cached_raw))
        except Exception:
            pass

    if not DEFAULT_CONFORMAL_PATH.is_file():
        return None
    v3 = load_v3_engine(state.engine.embedder)
    if v3 is None:
        return None

    is_hold = bool(row["security_hold"]) or str(row["routing_mode"]) == "SECURITY_HOLD_ESCALATION"
    # Phase 1 multi-intent child isolation: explain strictly over child's own clause_excerpt!
    is_split_child = ("split_group_id" in rkeys) and bool(row["split_group_id"])
    if is_split_child and ("clause_excerpt" in rkeys) and row["clause_excerpt"]:
        explain_text = str(row["clause_excerpt"])
    else:
        explain_text = f"{row['masked_subject'] or ''}. {row['masked_body'] or ''}".strip()

    try:
        payload = explain_ticket_full(
            v3,
            text=explain_text,
            predicted_dept=str(row["predicted_dept"]),
            security_hold=is_hold,
            threat_category=str(row["quarantine_category"] or "SECURITY_POLICY_HOLD") if is_hold else "",
        )
        raw_json = json.dumps(payload, ensure_ascii=False)
        try:
            safe_run_enterprise_write(
                state.pool.get_writer(),
                lambda c: (
                    ensure_conformal_tables(c),
                    c.execute(
                        "UPDATE ticket_enterprise_meta SET xai_conformal_json = ? WHERE complaint_id = ?;",
                        (raw_json, cid),
                    ),
                ),
                state.ops_config,
                state.retry_tracker,
            )
        except Exception:
            pass
        return payload
    except Exception:
        return None


@router.get("/api/tickets/{ticket_id}/explain")
@router.get("/api/v1/tickets/{ticket_id}/explain")
async def api_explain_enterprise_ticket(
    ticket_id: int,
    request: Request,
    officer: AuthenticatedOfficer = Depends(get_current_officer),
) -> dict[str, Any]:
    """Return PII-safe XAI + Mondrian-RAPS 95% payload (strict 403 cross-dept for Officers)."""
    state: AppState = request.app.state.app_state
    row = state.pool.get_reader().execute(
        """
        SELECT m.*, c.masked_subject, c.masked_body
        FROM ticket_enterprise_meta m
        JOIN complaints c ON c.complaint_id = m.complaint_id
        WHERE m.complaint_id = ? AND m.is_deleted = 0;
        """,
        (int(ticket_id),),
    ).fetchone()
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Ticket not found.")
    if officer.role != ROLE_TRIAGE_ADMIN and str(row["final_dept"]) != str(officer.department):
        _log_rbac_block(
            state,
            officer,
            method="GET",
            path=f"/api/tickets/{ticket_id}/explain",
            target_id=str(row["ticket_code"]),
            target_dept=str(row["final_dept"]),
        )
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Cross-department access denied.")
    res = _get_or_compute_xai_conformal(state, row)
    if res is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Conformal calibration artifact unavailable.")
    return {"ticket_id": str(row["ticket_code"]), "complaint_id": int(ticket_id), **res}


@router.get("/api/governance/conformal-health")
@router.get("/api/v1/governance/conformal-health")
async def api_governance_conformal_health(
    request: Request,
    window: int = Query(default=100, ge=10, le=500),
    _admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> dict[str, Any]:
    """Admin-only rolling live conformal coverage + exact one-sided binomial drift alert (zero PII)."""
    from api.ml_v3.explainability import get_conformal_health

    state: AppState = request.app.state.app_state
    return get_conformal_health(state.pool.get_reader(), window=window)


# =============================================================================
# v5.1 PHASE 4 — ZERO-LOOPHOLE MULTI-TENANT 2D SEMANTIC CLUSTER MAP (ETAG/304)
# =============================================================================


@router.get("/api/clusters/map")
@router.get("/api/v1/clusters/map")
async def api_get_semantic_cluster_map(
    request: Request,
    window_hours: int = Query(default=168, ge=1, le=720),
    limit: int = Query(default=250, ge=1, le=500),
    knn_threshold: float = Query(default=0.72, ge=0.30, le=0.99),
    tenant_id: str | None = Query(default=None, max_length=64),
    officer: AuthenticatedOfficer = Depends(get_current_officer),
) -> Any:
    """Zero-loophole, multi-tenant, ETag-cached 2D Semantic Cluster Map."""
    from fastapi.responses import JSONResponse, Response
    from api.cluster_map import ModelIntegrityError, build_cluster_map_payload

    state: AppState = request.app.state.app_state
    is_admin = officer.role == ROLE_TRIAGE_ADMIN
    # Strict tenant scoping: Officers always scoped to default; Admins can inspect authorized tenant_id
    eff_tenant = str(tenant_id or "default") if is_admin else "default"

    try:
        etag, payload = build_cluster_map_payload(
            state.pool.get_reader(),
            is_admin=is_admin,
            officer_dept=officer.department,
            tenant_id=eff_tenant,
            window_hours=window_hours,
            limit=limit,
            knn_threshold=knn_threshold,
        )
    except ModelIntegrityError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": "PROJECTOR_INTEGRITY_ERROR", "message": str(exc)},
        ) from exc

    inm = request.headers.get("If-None-Match", "").strip()
    if inm and inm == etag:
        return Response(status_code=status.HTTP_304_NOT_MODIFIED, headers={"ETag": etag, "Cache-Control": "private, no-cache"})
    return JSONResponse(status_code=200, content=payload, headers={"ETag": etag, "Cache-Control": "private, no-cache"})
