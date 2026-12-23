"""Complaint Pulse hardened FastAPI application factory & Step 7.1 endpoints."""

from __future__ import annotations

import asyncio
import hashlib
import json
import mimetypes
import time
import urllib.parse
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from api.auth import (
    DUMMY_PASSWORD_HASH,
    OFFICER_BY_USERNAME,
    ROLE_TRIAGE_ADMIN,
    AuthenticatedOfficer,
    create_hs256_jwt,
    enforce_department_access,
    get_current_officer,
    require_triage_admin,
    revoke_token_in_sqlite,
    verify_password_pbkdf2,
)
from api.config import APISettings
from api.middleware import (
    AppSecASGIMiddleware,
    SlidingWindowRateLimiter,
    register_exception_handlers,
)
from api.schemas import (
    AuditEntryResponse,
    BatchIntakeRequest,
    BatchIntakeResponse,
    DraftDetailResponse,
    EmailIntakeRequest,
    HealthResponse,
    IntakeEmailResponse,
    LoginRequest,
    OfficerProfile,
    QueueSummaryResponse,
    ReadinessResponse,
    TicketDetailResponse,
    TicketListResponse,
    TicketSummaryResponse,
    TokenResponse,
)
from api.state import (
    AppState,
    compute_canonical_request_sha256,
    compute_etag,
    ensure_api_runtime_tables,
    seed_model_version_and_clusters,
    seed_nexora_officers,
    validate_idempotency_key,
)
from api.routers import demo as demo_router
from api.routers import governance as governance_router
from api.routers import ops as ops_router
from config.settings import IT_DEPARTMENTS
from core.db import init_database
from core.db_ops import (
    SQLiteConnectionPool,
    SQLiteOpsConfig,
    ensure_production_indexes_and_dlq,
    get_db_health_report,
    persist_pipeline_batch_atomically,
    persist_pipeline_result_atomically,
    query_department_queue,
    run_wal_maintenance,
)
from core.observability import StructuredPIIFreeLogger
from core.pipeline_engine import ComplaintPulseEngine, EngineConfig, PipelineTicketResult
from core.sop_drafter import sync_sops_to_sqlite


def _build_intake_item_resp(
    res: PipelineTicketResult,
    pers: dict[str, Any],
    request_id: str | None,
) -> IntakeEmailResponse:
    return IntakeEmailResponse(
        ticket_ref=res.ticket_ref,
        email_id=int(pers["email_id"]),
        complaint_id=None if pers.get("complaint_id") is None else int(pers["complaint_id"]),
        content_sha256=res.content_sha256,
        deduplicated=bool(pers.get("deduplicated", False)),
        is_it=bool(res.is_it),
        gatekeeper_prob_it=float(res.gatekeeper_prob_it),
        department=res.department,
        routing_status=res.routing_status,
        priority_level=res.priority_level,
        priority_score=res.priority_score,
        sla_target_minutes=res.sla_target_minutes,
        is_novel=res.is_novel,
        draft_outcome=res.draft_outcome,
        grounded_sop_id=res.grounded_sop_id,
        db_approval_status=res.db_approval_status,
        pii_redaction_count=int(sum(res.pii_counts.values())),
        degraded=bool(res.degraded),
        degraded_stages=list(res.degraded_stages),
        request_id=request_id,
    )


def create_app(
    settings: APISettings | None = None,
    shared_engine: ComplaintPulseEngine | None = None,
) -> FastAPI:
    cfg = APISettings.from_env() if settings is None else settings

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        init_database(db_path=cfg.db_path, reset=False)
        ops_cfg = SQLiteOpsConfig()
        pool = SQLiteConnectionPool(cfg.db_path, ops_cfg)
        logger = StructuredPIIFreeLogger(cfg.log_path, component="fastapi_core")

        writer = pool.get_writer()
        ensure_production_indexes_and_dlq(writer, run_analyze=True)
        ensure_api_runtime_tables(writer)
        seed_nexora_officers(writer, hardened=cfg.hardened)

        engine = (
            shared_engine
            if shared_engine is not None
            else ComplaintPulseEngine(
                config=EngineConfig(enforce_offline_env=cfg.enforce_offline_env),
                prewarm=True,
            )
        )
        sop_id_map = sync_sops_to_sqlite(writer, engine._bundle.sop_drafter, embedder=engine.embedder)
        mv_id, cluster_id_map, cluster_dept_map = seed_model_version_and_clusters(writer, engine)
        writer.commit()

        now_epoch = int(time.time())
        revoked_rows = writer.execute(
            "SELECT jti FROM revoked_tokens WHERE expires_at > ?;", (now_epoch,)
        ).fetchall()
        revoked_jtis = {str(r["jti"]) for r in revoked_rows}

        state = AppState(
            settings=cfg,
            pool=pool,
            ops_config=ops_cfg,
            engine=engine,
            logger=logger,
            sop_id_map=sop_id_map,
            revoked_jtis=revoked_jtis,
            active_model_version_id=mv_id,
            cluster_id_map=cluster_id_map,
            cluster_dept_map=cluster_dept_map,
        )
        app.state.app_state = state
        logger.info("API_STARTUP_READY", db_path=cfg.db_path.name, revoked_count=len(revoked_jtis))

        try:
            yield
        finally:
            state.is_draining = True
            state.admission.shutdown()
            try:
                run_wal_maintenance(pool.get_writer(), checkpoint_mode="PASSIVE", run_optimize=True)
            except Exception as exc:
                logger.log_exception("shutdown_wal_maintenance_error", exc)
            pool.close_all()
            logger.info("API_SHUTDOWN_CLEAN")
            logger.close()

    app = FastAPI(
        title="Complaint Pulse API",
        version=cfg.api_version,
        docs_url="/docs" if cfg.enable_docs else None,
        redoc_url="/redoc" if cfg.enable_docs else None,
        openapi_url="/openapi.json" if cfg.enable_docs else None,
        lifespan=lifespan,
    )

    register_exception_handlers(app)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_allow_origins),
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "Idempotency-Key", "If-Match", "If-None-Match", "X-Request-ID"],
        expose_headers=["X-Request-ID", "ETag", "X-Idempotency-Replayed", "Retry-After", "X-RateLimit-Remaining"],
    )
    rl = SlidingWindowRateLimiter(cfg.rate_limit_requests, cfg.rate_limit_window_seconds)
    app.add_middleware(AppSecASGIMiddleware, settings=cfg, rate_limiter=rl)

    @app.get("/health", response_model=HealthResponse)
    async def health(request: Request) -> HealthResponse:
        state: AppState = request.app.state.app_state
        rid = getattr(request.state, "request_id", None)
        return HealthResponse(
            status="OK",
            api_version=cfg.api_version,
            uptime_seconds=round(time.monotonic() - state.started_monotonic, 3),
            is_draining=state.is_draining,
            request_id=rid,
        )

    @app.get("/ready", response_model=ReadinessResponse)
    async def ready(request: Request, response: Response) -> ReadinessResponse:
        state: AppState = request.app.state.app_state
        rid = getattr(request.state, "request_id", None)
        eng_h = state.engine.get_health_report()
        db_h = get_db_health_report(
            state.pool.get_reader(), cfg.db_path, config=state.ops_config, tracker=state.retry_tracker
        )
        ok = (
            not state.is_draining
            and eng_h["status"] == "READY"
            and bool(eng_h["offline_mode_enforced"])
            and bool(db_h["integrity_ok"])
            and db_h["journal_mode"] == "wal"
        )
        if not ok:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return ReadinessResponse(
            status="READY" if ok else "NOT_READY",
            is_draining=state.is_draining,
            engine_status=str(eng_h["status"]),
            offline_mode_enforced=bool(eng_h["offline_mode_enforced"]),
            artifact_count=int(eng_h["artifact_count"]),
            db_journal_mode=str(db_h["journal_mode"]),
            db_integrity_ok=bool(db_h["integrity_ok"]),
            admission=state.admission.stats(),
            request_id=rid,
        )

    @app.get("/metrics")
    async def metrics(
        request: Request,
        _admin: AuthenticatedOfficer = Depends(require_triage_admin),
    ) -> dict[str, Any]:
        state: AppState = request.app.state.app_state
        return {
            "engine": state.engine.get_health_report(),
            "admission": state.admission.stats(),
            "database": get_db_health_report(
                state.pool.get_reader(), cfg.db_path, config=state.ops_config, tracker=state.retry_tracker
            ),
        }

    @app.post("/api/v1/auth/login", response_model=TokenResponse)
    async def auth_login(payload: LoginRequest, request: Request) -> TokenResponse:
        state: AppState = request.app.state.app_state
        rid = getattr(request.state, "request_id", None)
        uname = payload.username.strip()

        locked, retry_after = state.login_tracker.check_locked(uname)
        spec = OFFICER_BY_USERNAME.get(uname)
        audit_actor = (
            spec["officer_code"]
            if spec is not None
            else f"unknown:{hashlib.sha256(uname.lower().encode('utf-8')).hexdigest()[:10]}"
        )
        if locked:
            state.record_security_audit(
                action_type="AUTH_ACCOUNT_LOCKED",
                officer_id=audit_actor,
                db_officer_id=None,
                complaint_id=None,
                reason=f"lockout_active_retry_{retry_after}s",
                request_id=rid,
            )
            raise HTTPException(
                status_code=status.HTTP_423_LOCKED,
                detail="Account temporarily locked due to repeated failed attempts.",
                headers={"Retry-After": str(retry_after)},
            )

        def _verify_login_sync() -> TokenResponse:
            db_row = state.pool.get_reader().execute(
                "SELECT officer_id, password_hash, is_active FROM officers WHERE username = ?;",
                (uname,),
            ).fetchone()

            # Constant-time anti-enumeration: ALWAYS execute PBKDF2 even for unknown usernames
            stored_hash = str(db_row["password_hash"]) if db_row is not None else DUMMY_PASSWORD_HASH
            pw_ok = verify_password_pbkdf2(payload.password, stored_hash)
            valid = bool(pw_ok and db_row is not None and spec is not None and int(db_row["is_active"]) == 1)

            if not valid:
                just_locked, lock_sec = state.login_tracker.record_failure(uname)
                act = "AUTH_ACCOUNT_LOCKED" if just_locked else "AUTH_LOGIN_FAILED"
                state.record_security_audit(
                    action_type=act,
                    officer_id=audit_actor,
                    db_officer_id=None,
                    complaint_id=None,
                    reason="invalid_credentials" if not just_locked else f"locked_for_{lock_sec}s",
                    request_id=rid,
                )
                if just_locked:
                    raise HTTPException(
                        status_code=status.HTTP_423_LOCKED,
                        detail="Account temporarily locked due to repeated failed attempts.",
                        headers={"Retry-After": str(lock_sec)},
                    )
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Invalid credentials.",
                )

            assert spec is not None and db_row is not None
            state.login_tracker.record_success(uname)
            db_oid = int(db_row["officer_id"])
            token, _jti, _exp = create_hs256_jwt(officer=spec, db_officer_id=db_oid, settings=cfg)
            state.record_security_audit(
                action_type="AUTH_LOGIN_SUCCESS",
                officer_id=spec["officer_code"],
                db_officer_id=db_oid,
                complaint_id=None,
                reason="login_ok",
                request_id=rid,
            )
            return TokenResponse(
                access_token=token,
                expires_in_seconds=cfg.jwt_ttl_minutes * 60,
                officer=OfficerProfile(
                    officer_id=spec["officer_code"],
                    db_officer_id=db_oid,
                    username=spec["username"],
                    full_name=spec["full_name"],
                    role=spec["role"],
                    department=spec["department"],
                ),
            )

        return await asyncio.to_thread(_verify_login_sync)

    @app.get("/api/v1/auth/me", response_model=OfficerProfile)
    async def auth_me(officer: AuthenticatedOfficer = Depends(get_current_officer)) -> OfficerProfile:
        return OfficerProfile(
            officer_id=officer.officer_id,
            db_officer_id=officer.db_officer_id,
            username=officer.username,
            full_name=officer.full_name,
            role=officer.role,
            department=officer.department,
        )

    @app.post("/api/v1/auth/logout")
    async def auth_logout(
        request: Request,
        officer: AuthenticatedOfficer = Depends(get_current_officer),
    ) -> dict[str, Any]:
        state: AppState = request.app.state.app_state
        rid = getattr(request.state, "request_id", None)
        revoke_token_in_sqlite(
            state.pool.get_writer(),
            jti=officer.jti,
            officer_id=officer.officer_id,
            expires_at=officer.exp,
        )
        state.mark_jti_revoked(officer.jti)
        state.record_security_audit(
            action_type="AUTH_LOGOUT",
            officer_id=officer.officer_id,
            db_officer_id=officer.db_officer_id,
            complaint_id=None,
            reason="logout_jti_revoked",
            request_id=rid,
        )
        return {"logged_out": True, "request_id": rid}

    @app.post("/api/v1/intake/email", response_model=IntakeEmailResponse)
    async def intake_email(
        payload: EmailIntakeRequest,
        request: Request,
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        admin: AuthenticatedOfficer = Depends(require_triage_admin),
    ) -> Any:
        state: AppState = request.app.state.app_state
        rid = getattr(request.state, "request_id", None)
        idem_k = validate_idempotency_key(idempotency_key)
        req_sha = compute_canonical_request_sha256(payload.model_dump())
        endpoint = "/api/v1/intake/email"

        idem_acquired = False
        if idem_k is not None:
            outcome, sc, body = await state.acquire_idempotency(
                key=idem_k, officer_id=admin.officer_id, endpoint=endpoint, request_sha256=req_sha
            )
            if outcome == "REPLAY" and body is not None:
                return JSONResponse(status_code=sc, content=body, headers={"X-Idempotency-Replayed": "true"})
            idem_acquired = outcome == "ACQUIRED"

        tref = payload.ticket_ref or f"TKT-{uuid.uuid4().hex[:8].upper()}"

        def _work() -> tuple[PipelineTicketResult, dict[str, Any]]:
            res = state.engine.process_one(
                payload.subject,
                payload.body,
                sender=payload.sender,
                ticket_ref=tref,
                active_spike_level=payload.active_spike_level,
            )
            writer = state.pool.get_writer()
            pers = persist_pipeline_result_atomically(
                writer,
                res,
                raw_email_id=payload.sender or tref,
                sop_id_map=state.sop_id_map,
                cluster_id_map=state.cluster_id_map,
                officer_id=admin.db_officer_id,
                config=state.ops_config,
                tracker=state.retry_tracker,
                logger=state.logger,
            )
            return res, pers

        try:
            res, pers = await state.admission.run(_work)
            resp_obj = _build_intake_item_resp(res, pers, rid)
            if idem_k is not None and idem_acquired:
                await asyncio.to_thread(
                    state.store_idempotency,
                    key=idem_k,
                    officer_id=admin.officer_id,
                    endpoint=endpoint,
                    request_sha256=req_sha,
                    status_code=200,
                    response_payload=resp_obj.model_dump(),
                )
            return resp_obj
        except BaseException:
            if idem_k is not None and idem_acquired:
                await asyncio.to_thread(
                    state.release_idempotency_inflight,
                    key=idem_k,
                    officer_id=admin.officer_id,
                    endpoint=endpoint,
                )
            raise

    @app.post("/api/v1/intake/batch", response_model=BatchIntakeResponse)
    async def intake_batch(
        payload: BatchIntakeRequest,
        request: Request,
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        admin: AuthenticatedOfficer = Depends(require_triage_admin),
    ) -> Any:
        state: AppState = request.app.state.app_state
        rid = getattr(request.state, "request_id", None)
        idem_k = validate_idempotency_key(idempotency_key)
        req_sha = compute_canonical_request_sha256(payload.model_dump())
        endpoint = "/api/v1/intake/batch"

        idem_acquired = False
        if idem_k is not None:
            outcome, sc, body = await state.acquire_idempotency(
                key=idem_k, officer_id=admin.officer_id, endpoint=endpoint, request_sha256=req_sha
            )
            if outcome == "REPLAY" and body is not None:
                return JSONResponse(status_code=sc, content=body, headers={"X-Idempotency-Replayed": "true"})
            idem_acquired = outcome == "ACQUIRED"

        def _work_batch() -> tuple[list[PipelineTicketResult], dict[str, Any]]:
            raw_list = [
                {
                    "ticket_ref": it.ticket_ref or f"BTK-{idx:03d}-{uuid.uuid4().hex[:6].upper()}",
                    "subject": it.subject,
                    "body": it.body,
                    "sender": it.sender,
                    "active_spike_level": it.active_spike_level,
                }
                for idx, it in enumerate(payload.items)
            ]
            results = state.engine.process_batch(raw_list)
            db_items = [
                (res, raw_list[i]["sender"] or res.ticket_ref, None)
                for i, res in enumerate(results)
            ]
            pers_summary = persist_pipeline_batch_atomically(
                state.pool.get_writer(),
                db_items,
                sop_id_map=state.sop_id_map,
                cluster_id_map=state.cluster_id_map,
                officer_id=admin.db_officer_id,
                config=state.ops_config,
                tracker=state.retry_tracker,
                logger=state.logger,
            )
            return results, pers_summary

        try:
            results, pers_summary = await state.admission.run(_work_batch)
            pers_items = pers_summary.get("items", [])
            item_resps: list[IntakeEmailResponse] = []
            for idx, res in enumerate(results):
                pers_item = pers_items[idx] if idx < len(pers_items) else {
                    "email_id": 0,
                    "complaint_id": None,
                    "deduplicated": False,
                }
                item_resps.append(_build_intake_item_resp(res, pers_item, rid))

            resp_obj = BatchIntakeResponse(
                total_items=len(results),
                committed_count=int(pers_summary["committed_count"]),
                deduplicated_count=int(pers_summary["deduplicated_count"]),
                quarantined_count=int(pers_summary["quarantined_count"]),
                used_fallback=bool(pers_summary["used_fallback"]),
                items=item_resps,
                request_id=rid,
            )
            if idem_k is not None and idem_acquired:
                await asyncio.to_thread(
                    state.store_idempotency,
                    key=idem_k,
                    officer_id=admin.officer_id,
                    endpoint=endpoint,
                    request_sha256=req_sha,
                    status_code=200,
                    response_payload=resp_obj.model_dump(),
                )
            return resp_obj
        except BaseException:
            if idem_k is not None and idem_acquired:
                await asyncio.to_thread(
                    state.release_idempotency_inflight,
                    key=idem_k,
                    officer_id=admin.officer_id,
                    endpoint=endpoint,
                )
            raise

    @app.get("/api/v1/tickets", response_model=TicketListResponse)
    async def list_tickets(
        request: Request,
        department: str | None = Query(default=None),
        routing_status: str | None = Query(default=None),
        priority_level: str | None = Query(default=None),
        cursor: str | None = Query(default=None),
        page: int = Query(default=1, ge=1),
        page_size: int = Query(default=25, ge=1, le=100),
        officer: AuthenticatedOfficer = Depends(get_current_officer),
    ) -> TicketListResponse:
        state: AppState = request.app.state.app_state
        rid = getattr(request.state, "request_id", None)

        if officer.role == ROLE_TRIAGE_ADMIN:
            eff_dept = department
            scope_lbl = department if department else "ALL"
        else:
            if department is not None:
                enforce_department_access(officer, department, state, rid, resource_ref="tickets_list")
            eff_dept = officer.department
            scope_lbl = str(officer.department)

        reader = state.pool.get_reader()
        q = query_department_queue(
            reader,
            department=eff_dept,
            routing_status=routing_status,
            priority_level=priority_level,
            page=page,
            page_size=page_size,
            cursor=cursor,
            use_keyset=bool(cursor is not None),
            config=state.ops_config,
        )
        return TicketListResponse(
            items=[TicketSummaryResponse(**it) for it in q["items"]],
            page_size=int(q["page_size"]),
            has_more=bool(q["has_more"]),
            next_cursor=q["next_cursor"],
            total_count=q["total_count"],
            pagination_mode=str(q["pagination_mode"]),
            query_ms=float(q["query_ms"]),
            department_scope=scope_lbl,
        )

    @app.get("/api/v1/tickets/{complaint_id}", response_model=TicketDetailResponse)
    async def get_ticket_detail(
        complaint_id: int,
        request: Request,
        if_none_match: str | None = Header(default=None, alias="If-None-Match"),
        officer: AuthenticatedOfficer = Depends(get_current_officer),
    ) -> Any:
        state: AppState = request.app.state.app_state
        rid = getattr(request.state, "request_id", None)
        if int(complaint_id) < 1 or int(complaint_id) > 9_223_372_036_854_775_807:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Ticket not found.")
        reader = state.pool.get_reader()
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
        if row is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Ticket not found.")

        eff_dept = str(row["final_dept"] or row["predicted_dept"])
        enforce_department_access(
            officer,
            eff_dept,
            state,
            rid,
            complaint_id=int(complaint_id),
            resource_ref=f"ticket:{complaint_id}",
        )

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
            d_status = ops_router._current_draft_status(
                reader, int(d_row["draft_id"]), int(complaint_id), int(d_row["officer_approved"])
            )
            draft_etag_val = ops_router._draft_etag(
                int(d_row["draft_id"]), str(d_row["draft_text"]), d_status
            )

        detail = TicketDetailResponse(
            complaint_id=int(row["complaint_id"]),
            email_id=int(row["email_id"]),
            masked_subject=str(row["masked_subject"]),
            masked_body=str(row["masked_body"]),
            predicted_dept=str(row["predicted_dept"]),
            final_dept=None if row["final_dept"] is None else str(row["final_dept"]),
            routing_status=str(row["routing_status"]),
            priority_level=str(row["priority_level"]),
            priority_score=float(row["priority_score"]),
            priority_breakdown=json.loads(str(row["priority_breakdown_json"] or "{}")),
            ticket_status=str(row["ticket_status"]),
            max_centroid_sim=float(row["max_centroid_sim"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
            draft=(
                None
                if d_row is None
                else DraftDetailResponse(
                    draft_id=int(d_row["draft_id"]),
                    sop_id=None if d_row["sop_id"] is None else int(d_row["sop_id"]),
                    draft_mode=str(d_row["draft_mode"]),
                    draft_text=str(d_row["draft_text"]),
                    similarity_score=float(d_row["similarity_score"]),
                    officer_approved=bool(d_row["officer_approved"]),
                    created_at=str(d_row["created_at"]),
                )
            ),
            draft_etag=draft_etag_val,
            audit_logs=[
                AuditEntryResponse(
                    log_id=int(a["log_id"]),
                    action_type=str(a["action_type"]),
                    old_value=a["old_value"],
                    new_value=a["new_value"],
                    reason=str(a["reason"]),
                    timestamp=str(a["timestamp"]),
                )
                for a in a_rows
            ],
        )
        etag = compute_etag(detail.model_dump())
        if if_none_match and if_none_match.strip() == etag:
            return Response(status_code=status.HTTP_304_NOT_MODIFIED, headers={"ETag": etag})
        return JSONResponse(status_code=200, content=detail.model_dump(), headers={"ETag": etag})

    @app.get("/api/v1/queue/summary", response_model=QueueSummaryResponse)
    async def queue_summary(
        request: Request,
        department: str | None = Query(default=None),
        if_none_match: str | None = Header(default=None, alias="If-None-Match"),
        officer: AuthenticatedOfficer = Depends(get_current_officer),
    ) -> Any:
        state: AppState = request.app.state.app_state
        rid = getattr(request.state, "request_id", None)
        if officer.role == ROLE_TRIAGE_ADMIN:
            eff_dept = department
            scope_lbl = department if department else "ALL"
        else:
            if department is not None:
                enforce_department_access(officer, department, state, rid, resource_ref="queue_summary")
            eff_dept = officer.department
            scope_lbl = str(officer.department)

        if eff_dept is not None and eff_dept not in IT_DEPARTMENTS:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid department filter.")

        reader = state.pool.get_reader()
        where_sql = "WHERE COALESCE(final_dept, predicted_dept) = ?" if eff_dept is not None else ""
        params = (eff_dept,) if eff_dept is not None else ()
        total = int(reader.execute(f"SELECT COUNT(*) FROM complaints {where_sql};", params).fetchone()[0])

        by_status = {
            str(r[0]): int(r[1])
            for r in reader.execute(
                f"SELECT routing_status, COUNT(*) FROM complaints {where_sql} GROUP BY routing_status;", params
            ).fetchall()
        }
        by_prio = {
            str(r[0]): int(r[1])
            for r in reader.execute(
                f"SELECT priority_level, COUNT(*) FROM complaints {where_sql} GROUP BY priority_level;", params
            ).fetchall()
        }
        if eff_dept is not None:
            pending_drafts = int(
                reader.execute(
                    """
                    SELECT COUNT(*) FROM reply_drafts d
                    JOIN complaints c ON c.complaint_id = d.complaint_id
                    WHERE d.officer_approved = 0 AND COALESCE(c.final_dept, c.predicted_dept) = ?;
                    """,
                    (eff_dept,),
                ).fetchone()[0]
            )
            open_spike_rows = reader.execute(
                "SELECT cluster_id FROM spike_alerts WHERE status = 'OPEN';"
            ).fetchall()
            active_spikes = sum(
                1
                for sr in open_spike_rows
                if state.cluster_dept_map.get(int(sr["cluster_id"]), "UNMAPPED") == eff_dept
            )
        else:
            pending_drafts = int(
                reader.execute("SELECT COUNT(*) FROM reply_drafts WHERE officer_approved = 0;").fetchone()[0]
            )
            active_spikes = int(
                reader.execute("SELECT COUNT(*) FROM spike_alerts WHERE status = 'OPEN';").fetchone()[0]
            )

        summary = QueueSummaryResponse(
            department_scope=scope_lbl,
            total_complaints=total,
            by_routing_status=by_status,
            by_priority_level=by_prio,
            pending_sop_drafts=pending_drafts,
            active_spike_alerts=active_spikes,
        )
        etag = compute_etag(summary.model_dump())
        if if_none_match and if_none_match.strip() == etag:
            return Response(status_code=status.HTTP_304_NOT_MODIFIED, headers={"ETag": etag})
        return JSONResponse(status_code=200, content=summary.model_dump(), headers={"ETag": etag})

    app.include_router(ops_router.router)
    app.include_router(governance_router.router)
    app.include_router(demo_router.router)

    # Register path-traversal-proof & symlink-proof single-origin SPA serving STRICTLY AFTER all API routes.
    _spa_mime_map: dict[str, str] = {
        ".js": "text/javascript; charset=utf-8",
        ".mjs": "text/javascript; charset=utf-8",
        ".css": "text/css; charset=utf-8",
        ".html": "text/html; charset=utf-8",
        ".json": "application/json",
        ".svg": "image/svg+xml",
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".ico": "image/x-icon",
        ".woff2": "font/woff2",
        ".woff": "font/woff",
        ".txt": "text/plain; charset=utf-8",
    }

    def _has_unsafe_segment(raw: str) -> bool:
        cur = raw
        for _ in range(5):
            low = cur.lower()
            if ".." in cur or "\\" in cur or "\x00" in cur or "%00" in low or ":" in cur:
                return True
            nxt = urllib.parse.unquote(cur)
            if nxt == cur:
                break
            cur = nxt
        return False

    if cfg.serve_frontend and cfg.frontend_dist_dir is not None:
        dist_root = Path(cfg.frontend_dist_dir).resolve()
        index_html = dist_root / "index.html"
        if index_html.is_file():

            @app.api_route(
                "/{full_path:path}",
                methods=["GET", "HEAD"],
                include_in_schema=False,
            )
            async def serve_spa(full_path: str, request: Request) -> Response:
                # Never hijack API or disabled docs/system paths with index.html
                norm = full_path.lstrip("/")
                if norm == "api" or norm.startswith("api/"):
                    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="API endpoint not found.")
                if not cfg.enable_docs and (
                    norm in ("docs", "redoc", "openapi.json")
                    or norm.startswith(("docs/", "redoc/"))
                ):
                    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found.")
                if request.method not in ("GET", "HEAD"):
                    raise HTTPException(status_code=status.HTTP_405_METHOD_NOT_ALLOWED, detail="Method not allowed.")
                if _has_unsafe_segment(full_path):
                    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Resource not found.")

                if norm != "":
                    rel_parts = [p for p in Path(norm).parts if p not in ("", ".")]
                    if any(p == ".." for p in rel_parts):
                        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Resource not found.")
                    cur = dist_root
                    for part in rel_parts:
                        cur = cur / part
                        if cur.is_symlink():
                            try:
                                sym_resolved = cur.resolve()
                            except OSError:
                                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Resource not found.")
                            if not sym_resolved.is_relative_to(dist_root):
                                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Resource not found.")
                    try:
                        resolved_target = (dist_root / Path(*rel_parts)).resolve()
                    except OSError:
                        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Resource not found.")
                    if not resolved_target.is_relative_to(dist_root):
                        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Resource not found.")
                    if resolved_target.is_file():
                        ext = resolved_target.suffix.lower()
                        mime = _spa_mime_map.get(ext) or mimetypes.guess_type(str(resolved_target))[0] or "application/octet-stream"
                        hdrs: dict[str, str] = {}
                        if norm.startswith("assets/"):
                            hdrs["Cache-Control"] = "public, max-age=31536000, immutable"
                        return FileResponse(str(resolved_target), media_type=mime, headers=hdrs)
                    # Missing static asset with a file extension MUST return 404, never index.html
                    if Path(rel_parts[-1]).suffix != "":
                        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Static asset not found.")

                if not index_html.resolve().is_relative_to(dist_root) or not index_html.is_file():
                    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Frontend build not available.")
                return FileResponse(
                    str(index_html),
                    media_type="text/html; charset=utf-8",
                    headers={"Cache-Control": "no-store"},
                )

    return app
