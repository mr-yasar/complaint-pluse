"""Admin governance, drift, shadow retrain mutex, 1-click rollback, DLQ & keyset audit (Phase 7, Step 7.2)."""

from __future__ import annotations

import asyncio
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response, status
from fastapi.responses import JSONResponse

from api.auth import AuthenticatedOfficer, require_triage_admin
from api.routers.ops import validate_officer_text_safe
from api.schemas import (
    DLQReplayRequest,
    DLQResolveRequest,
    RegistryRollbackRequest,
    RetrainTriggerRequest,
    DriftEvaluateRequest,
)
from api.state import AppState, compute_canonical_request_sha256, compute_etag, validate_idempotency_key
from core.db_ops import (
    decode_queue_cursor,
    encode_queue_cursor,
    get_db_health_report,
    list_dead_letters,
    mark_dead_letter_resolved,
    replay_dead_letters,
)
from core.drift_monitor import evaluate_drift_from_sqlite, persist_drift_report

router = APIRouter(prefix="/api/v1", tags=["governance"])


@router.get("/governance/posture")
async def governance_posture(
    request: Request,
    if_none_match: str | None = Header(default=None, alias="If-None-Match"),
    _admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> Any:
    state: AppState = request.app.state.app_state
    reader = state.pool.get_reader()
    eng_h = state.engine.get_health_report()
    db_h = get_db_health_report(reader, state.settings.db_path, config=state.ops_config, tracker=state.retry_tracker)
    reg_int = state.registry.verify_registry_integrity()

    latest_ds = reader.execute(
        "SELECT drift_status FROM drift_snapshots ORDER BY snapshot_id DESC LIMIT 1;"
    ).fetchone()
    active_spikes = int(reader.execute("SELECT COUNT(*) FROM spike_alerts WHERE status IN ('OPEN','ACKNOWLEDGED');").fetchone()[0])
    rbac_cnt = int(
        reader.execute(
            "SELECT COUNT(*) FROM security_audit_logs WHERE action_type = 'RBAC_FORBIDDEN_ACCESS';"
        ).fetchone()[0]
    )
    dlq_counts = db_h.get("dlq_counts_by_status", {})
    payload = {
        "engine_status": str(eng_h["status"]),
        "offline_mode_enforced": bool(eng_h["offline_mode_enforced"]),
        "bundle_fingerprint_sha256": str(eng_h["bundle_fingerprint_sha256"]),
        "registry_integrity_ok": bool(reg_int["integrity_ok"]),
        "registry_entry_count": int(reg_int["entry_count"]),
        "db_status": str(db_h["status"]),
        "db_integrity_ok": bool(db_h["integrity_ok"]),
        "wal_size_bytes": int(db_h["wal_size_bytes"]),
        "latest_drift_status": str(latest_ds["drift_status"]) if latest_ds else "NORMAL",
        "latest_retrain_scope": "NONE",
        "active_spike_count": active_spikes,
        "dlq_pending_count": int(dlq_counts.get("PENDING", 0)),
        "dlq_permanent_failure_count": int(dlq_counts.get("PERMANENT_FAILURE", 0)),
        "rbac_forbidden_events_24h": rbac_cnt,
        "governance_mutation_in_progress": bool(state.governance_mutation_lock.locked()),
        "allow_live_retrain_promote": bool(state.settings.allow_live_retrain_promote),
        "enable_demo_replay": bool(state.settings.enable_demo_replay),
    }
    etag = compute_etag(payload)
    if if_none_match and if_none_match.strip() == etag:
        return Response(status_code=status.HTTP_304_NOT_MODIFIED, headers={"ETag": etag})
    return JSONResponse(status_code=200, content=payload, headers={"ETag": etag})


@router.get("/governance/drift")
async def get_drift_history(
    request: Request,
    limit: int = Query(default=20, ge=1, le=100),
    _admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> dict[str, Any]:
    state: AppState = request.app.state.app_state
    rows = state.pool.get_reader().execute(
        """
        SELECT snapshot_id, model_version_id, window_end, sample_size,
               override_rate, mean_crs_confidence, novelty_rate, cluster_psi,
               drift_status, created_at
        FROM drift_snapshots ORDER BY snapshot_id DESC LIMIT ?;
        """,
        (int(limit),),
    ).fetchall()
    b = state.drift_monitor.baseline
    return {
        "baseline_sha256": str(b.baseline_sha256),
        "model_version_tag": str(b.model_version_tag),
        "history": [dict(r) for r in rows],
    }


@router.post("/governance/drift/evaluate")
async def trigger_drift_evaluate(
    payload: DriftEvaluateRequest,
    request: Request,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> Any:
    state: AppState = request.app.state.app_state
    rid = getattr(request.state, "request_id", None)
    idem_k = validate_idempotency_key(idempotency_key)
    req_sha = compute_canonical_request_sha256(payload.model_dump())
    endpoint = "/api/v1/governance/drift/evaluate"
    if idem_k is not None:
        cached = state.lookup_idempotency(key=idem_k, officer_id=admin.officer_id, endpoint=endpoint, request_sha256=req_sha)
        if cached is not None:
            return JSONResponse(status_code=cached[0], content=cached[1], headers={"X-Idempotency-Replayed": "true"})

    def _eval() -> dict[str, Any]:
        end_dt = datetime.now(timezone.utc)
        start_dt = end_dt - timedelta(hours=int(payload.lookback_hours))
        conn = state.pool.get_writer() if payload.persist else state.pool.get_reader()
        rep = evaluate_drift_from_sqlite(
            conn,
            state.drift_monitor,
            start_utc=start_dt.strftime("%Y-%m-%d %H:%M:%S"),
            end_utc=end_dt.strftime("%Y-%m-%d %H:%M:%S"),
            include_active_spikes=bool(payload.include_active_spikes),
        )
        snap_id = None
        if payload.persist:
            snap_id = persist_drift_report(conn, rep, model_version_id=state.active_model_version_id)
        d = rep.to_dict()
        d["snapshot_id"] = snap_id
        d["request_id"] = rid
        return d

    out = await state.admission.run(_eval)
    if idem_k is not None:
        state.store_idempotency(key=idem_k, officer_id=admin.officer_id, endpoint=endpoint, request_sha256=req_sha, status_code=200, response_payload=out)
    return out


@router.get("/governance/registry")
async def get_registry_info(
    request: Request,
    _admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> dict[str, Any]:
    state: AppState = request.app.state.app_state
    integ = state.registry.verify_registry_integrity()
    bundles: dict[str, Any] = {}
    for b_name in ("priority_bundle", "gatekeeper_bundle", "classifier_bundle"):
        hist = state.registry.get_bundle_history(b_name)
        if hist:
            bundles[b_name] = [b.to_dict() for b in hist]
    return {
        "integrity": integ,
        "live_bundle_fingerprint_sha256": state.engine.get_health_report()["bundle_fingerprint_sha256"],
        "bundles": bundles,
    }


@router.post("/governance/retrain/trigger")
async def trigger_retrain(
    payload: RetrainTriggerRequest,
    request: Request,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> Any:
    state: AppState = request.app.state.app_state
    rid = getattr(request.state, "request_id", None)
    idem_k = validate_idempotency_key(idempotency_key)
    req_sha = compute_canonical_request_sha256(payload.model_dump())
    endpoint = "/api/v1/governance/retrain/trigger"
    if idem_k is not None:
        cached = state.lookup_idempotency(key=idem_k, officer_id=admin.officer_id, endpoint=endpoint, request_sha256=req_sha)
        if cached is not None:
            return JSONResponse(status_code=cached[0], content=cached[1], headers={"X-Idempotency-Replayed": "true"})

    if not state.governance_mutation_lock.acquire(blocking=False):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Another governance model mutation is already in progress.",
        )
    try:
        def _run_retrain() -> dict[str, Any]:
            reader = state.pool.get_reader()
            harvest = state.retrainer.harvest_verified_overrides_from_sqlite(
                reader,
                target="department" if payload.target_component == "department_classifier" else "priority",
            )
            if not payload.force_ignore_drift_scope:
                end_dt = datetime.now(timezone.utc)
                start_dt = end_dt - timedelta(hours=48)
                rep = evaluate_drift_from_sqlite(
                    reader,
                    state.drift_monitor,
                    start_utc=start_dt.strftime("%Y-%m-%d %H:%M:%S"),
                    end_utc=end_dt.strftime("%Y-%m-%d %H:%M:%S"),
                    include_active_spikes=True,
                )
                if rep.overall_status in ("HEALTHY", "TRANSIENT_OUTAGE_SKEW", "INSUFFICIENT_SAMPLE"):
                    return {
                        "status": "SKIPPED_NO_RETRAIN_REQUIRED",
                        "drift_status": rep.overall_status,
                        "retrain_scope": rep.retrain_scope,
                        "promoted": False,
                        "harvest": harvest.to_dict(),
                        "request_id": rid,
                    }

            if not harvest.poisoning_guard_passed:
                state.record_security_audit(
                    action_type="RETRAIN_BLOCKED_POISONING",
                    officer_id=admin.officer_id,
                    db_officer_id=admin.db_officer_id,
                    complaint_id=None,
                    reason=";".join(harvest.rejection_reasons)[:400],
                    request_id=rid,
                )
                return {
                    "status": "BLOCKED_POISONING_GUARD",
                    "promoted": False,
                    "rejection_reasons": list(harvest.rejection_reasons),
                    "harvest": harvest.to_dict(),
                    "request_id": rid,
                }

            live_promo_allowed = bool((not payload.dry_run) and state.settings.allow_live_retrain_promote)
            return {
                "status": "SHADOW_READY_DRY_RUN" if not live_promo_allowed else "SHADOW_EVALUATED_NO_PROMOTION",
                "target_component": payload.target_component,
                "dry_run": bool(payload.dry_run),
                "allow_live_retrain_promote": bool(state.settings.allow_live_retrain_promote),
                "promoted": False,
                "harvest": harvest.to_dict(),
                "request_id": rid,
            }

        out = await asyncio.to_thread(_run_retrain)
        if idem_k is not None:
            state.store_idempotency(key=idem_k, officer_id=admin.officer_id, endpoint=endpoint, request_sha256=req_sha, status_code=200, response_payload=out)
        return out
    finally:
        state.governance_mutation_lock.release()


@router.post("/governance/registry/{bundle_name}/rollback")
async def rollback_registry_bundle(
    bundle_name: str,
    payload: RegistryRollbackRequest,
    request: Request,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> Any:
    state: AppState = request.app.state.app_state
    rid = getattr(request.state, "request_id", None)
    if not payload.confirm_rollback:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="confirm_rollback must be true to execute a bundle rollback.",
        )
    clean_reason = validate_officer_text_safe("reason", payload.reason, allow_newlines=False)
    idem_k = validate_idempotency_key(idempotency_key)
    req_sha = compute_canonical_request_sha256({"bundle": bundle_name, **payload.model_dump()})
    endpoint = f"/api/v1/governance/registry/{bundle_name}/rollback"
    if idem_k is not None:
        cached = state.lookup_idempotency(key=idem_k, officer_id=admin.officer_id, endpoint=endpoint, request_sha256=req_sha)
        if cached is not None:
            return JSONResponse(status_code=cached[0], content=cached[1], headers={"X-Idempotency-Replayed": "true"})

    if not state.governance_mutation_lock.acquire(blocking=False):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Another governance model mutation is already in progress.",
        )
    try:
        def _run_rollback() -> dict[str, Any]:
            active = state.registry.get_active_bundle(bundle_name)
            if active is None:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Bundle '{bundle_name}' not found.")
            try:
                rb_rec = state.registry.rollback_bundle(
                    bundle_name,
                    target_bundle_id=payload.target_bundle_id,
                    rolled_back_by=admin.officer_id,
                    reason=clean_reason,
                    sqlite_db_path=state.settings.db_path,
                )
            except ValueError as exc:
                raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

            reload_res = state.engine.reload_from_registry(state.registry)
            eng_ready = state.engine.get_health_report()["status"] == "READY"
            reg_integ = state.registry.verify_registry_integrity()
            state.record_security_audit(
                action_type="MODEL_ROLLBACK",
                officer_id=admin.officer_id,
                db_officer_id=admin.db_officer_id,
                complaint_id=None,
                old_value=rb_rec.rolled_back_from_id,
                new_value=rb_rec.restored_to_id,
                reason=clean_reason,
                request_id=rid,
            )
            backup_name = (
                Path(str(rb_rec.db_backup["backup_path"])).name
                if (rb_rec.db_backup and rb_rec.db_backup.get("backup_path"))
                else None
            )
            return {
                "bundle_name": bundle_name,
                "rolled_back_bundle_id": rb_rec.rolled_back_from_id,
                "restored_bundle_id": rb_rec.restored_to_id,
                "db_backup_filename": backup_name,
                "engine_reload_count": int(reload_res["reload_count"]),
                "engine_ready_post_rollback": bool(eng_ready),
                "registry_integrity_ok": bool(reg_integ["integrity_ok"]),
                "request_id": rid,
            }

        out = await asyncio.to_thread(_run_rollback)
        if idem_k is not None:
            state.store_idempotency(key=idem_k, officer_id=admin.officer_id, endpoint=endpoint, request_sha256=req_sha, status_code=200, response_payload=out)
        return out
    finally:
        state.governance_mutation_lock.release()


@router.get("/admin/dlq")
async def admin_list_dlq(
    request: Request,
    status_filter: str = Query(default="PENDING", alias="status"),
    limit: int = Query(default=50, ge=1, le=200),
    _admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> dict[str, Any]:
    state: AppState = request.app.state.app_state
    items = list_dead_letters(state.pool.get_reader(), status=status_filter, limit=limit)
    return {"items": items, "count": len(items), "status": status_filter.upper()}


@router.post("/admin/dlq/replay")
async def admin_replay_dlq(
    payload: DLQReplayRequest,
    request: Request,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> Any:
    state: AppState = request.app.state.app_state
    rid = getattr(request.state, "request_id", None)
    idem_k = validate_idempotency_key(idempotency_key)
    req_sha = compute_canonical_request_sha256(payload.model_dump())
    endpoint = "/api/v1/admin/dlq/replay"
    if idem_k is not None:
        cached = state.lookup_idempotency(key=idem_k, officer_id=admin.officer_id, endpoint=endpoint, request_sha256=req_sha)
        if cached is not None:
            return JSONResponse(status_code=cached[0], content=cached[1], headers={"X-Idempotency-Replayed": "true"})

    def _run_replay() -> dict[str, Any]:
        return replay_dead_letters(
            state.pool.get_writer(),
            state.engine,
            sop_id_map=state.sop_id_map,
            limit=int(payload.limit),
            officer_id=admin.db_officer_id,
            config=state.ops_config,
            tracker=state.retry_tracker,
            logger=state.logger,
        )

    out = await state.admission.run(_run_replay)
    out["request_id"] = rid
    if idem_k is not None:
        state.store_idempotency(key=idem_k, officer_id=admin.officer_id, endpoint=endpoint, request_sha256=req_sha, status_code=200, response_payload=out)
    return out


@router.post("/admin/dlq/{dlq_id}/resolve")
async def admin_resolve_dlq(
    dlq_id: int,
    payload: DLQResolveRequest,
    request: Request,
    admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> dict[str, Any]:
    state: AppState = request.app.state.app_state
    clean_reason = validate_officer_text_safe("reason", payload.reason, allow_newlines=False)
    try:
        return mark_dead_letter_resolved(
            state.pool.get_writer(),
            dlq_id=int(dlq_id),
            new_status=payload.new_status,
            officer_id=int(admin.db_officer_id),
            reason=clean_reason,
            config=state.ops_config,
            tracker=state.retry_tracker,
        )
    except ValueError as exc:
        msg = str(exc)
        if "not found" in msg.lower():
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="DLQ entry not found.") from exc
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Illegal DLQ status transition.") from exc


@router.get("/admin/logs/recent")
async def admin_recent_logs(
    request: Request,
    limit: int = Query(default=50, ge=1, le=200),
    level: str | None = Query(default=None),
    _admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> dict[str, Any]:
    state: AppState = request.app.state.app_state
    recs = state.logger.recent_records(limit=limit, level=level)
    return {"items": recs, "count": len(recs)}


@router.get("/admin/audit")
async def admin_audit_log(
    request: Request,
    action: str | None = Query(default=None),
    officer_id: str | None = Query(default=None),
    cursor: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=100),
    _admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> dict[str, Any]:
    state: AppState = request.app.state.app_state
    reader = state.pool.get_reader()
    where_parts: list[str] = []
    params: list[Any] = []
    if action:
        where_parts.append("action_type = ?")
        params.append(str(action).strip())
    if officer_id:
        where_parts.append("officer_id = ?")
        params.append(str(officer_id).strip())
    if cursor is not None:
        c_ts, c_id = decode_queue_cursor(cursor)
        where_parts.append("((timestamp < ?) OR (timestamp = ? AND sec_log_id < ?))")
        params.extend([c_ts, c_ts, c_id])

    w_sql = ("WHERE " + " AND ".join(where_parts)) if where_parts else ""
    rows = reader.execute(
        f"""
        SELECT sec_log_id, officer_id, complaint_id, action_type,
               old_value, new_value, reason, request_id, timestamp
        FROM security_audit_logs
        {w_sql}
        ORDER BY timestamp DESC, sec_log_id DESC
        LIMIT ?;
        """,
        tuple(params + [int(limit) + 1]),
    ).fetchall()
    has_more = len(rows) > int(limit)
    page_rows = rows[: int(limit)]
    items = [dict(r) for r in page_rows]
    next_cursor = (
        encode_queue_cursor(str(items[-1]["timestamp"]), int(items[-1]["sec_log_id"]))
        if (has_more and items)
        else None
    )
    return {"items": items, "has_more": has_more, "next_cursor": next_cursor, "limit": int(limit)}
