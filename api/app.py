"""Complaint Pulse hardened FastAPI application factory & Step 7.1 endpoints."""

from __future__ import annotations

import asyncio
import hashlib
import json
import mimetypes
import sqlite3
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
    hash_password_pbkdf2,
    password_hash_needs_upgrade,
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
    LiveIntakeResponse,
    LoginRequest,
    OfficerProfile,
    QueueSummaryResponse,
    ReadinessResponse,
    StageTimingsMs,
    TicketDetailResponse,
    TicketListResponse,
    TicketSummaryResponse,
    TokenResponse,
)
from api.security import (
    check_login_lockout_db,
    clear_failed_logins_db,
    extract_real_client_ip,
    record_failed_login_db,
    register_active_session,
    revoke_all_user_sessions,
    revoke_session_by_jti,
    validate_attachment_safety,
    verify_bridge_signature_nonce,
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
from api.routers import enterprise as enterprise_router
from api.routers import governance as governance_router
from api.routers import ops as ops_router
from api.routers import saas as saas_router
from api.enterprise import (
    DEPT_DISPLAY_NAMES,
    ROLE_DISPLAY_NAMES,
    analyze_enterprise_email,
    backfill_existing_complaints,
    build_v2_intel_dict_from_meta,
    ensure_enterprise_tables,
    format_ticket_code,
    persist_enterprise_ticket,
    record_audit_event,
    record_login_event,
    utc_now_iso,
)
from api.v2_adapter import (
    build_v2_intelligence_payload,
    load_and_verify_v2_engine,
    v2_result_to_pipeline_ticket_result,
)
from config.settings import IT_DEPARTMENTS
from core.db import init_database
from core.db_ops import (
    SQLiteConnectionPool,
    SQLiteOpsConfig,
    ensure_production_indexes_and_dlq,
    execute_write_with_retry,
    get_db_health_report,
    load_v2_intelligence,
    persist_pipeline_batch_atomically,
    persist_pipeline_result_atomically,
    persist_v2_intelligence,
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
    engine_version: str | None = None,
) -> FastAPI:
    cfg = APISettings.from_env() if settings is None else settings
    if engine_version is not None:
        ev = str(engine_version).strip().lower()
        if ev not in ("v1", "v2"):
            raise ValueError(f"engine_version must be 'v1' or 'v2', got {engine_version!r}")
        cfg = APISettings(
            **{
                **{f: getattr(cfg, f) for f in cfg.__dataclass_fields__},
                "engine_version": ev,
            }
        )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        init_database(db_path=cfg.db_path, reset=False)
        ops_cfg = SQLiteOpsConfig()
        pool = SQLiteConnectionPool(cfg.db_path, ops_cfg)
        logger = StructuredPIIFreeLogger(cfg.log_path, component="fastapi_core")

        writer = pool.get_writer()
        ensure_production_indexes_and_dlq(writer, run_analyze=True)
        ensure_api_runtime_tables(writer)
        ensure_enterprise_tables(writer)
        seed_nexora_officers(writer, hardened=cfg.hardened)

        active_emb_backend = "onnx"
        if shared_engine is not None:
            engine = shared_engine
            active_emb_backend = "onnx" if "onnx" in type(engine.embedder).__name__.lower() else "torch"
        else:
            from api.ml_v3.onnx_embedder import build_runtime_embedder, resolve_embedding_backend

            rt_embedder = build_runtime_embedder(local_files_only=cfg.enforce_offline_env)
            active_emb_backend = resolve_embedding_backend()
            engine = ComplaintPulseEngine(
                config=EngineConfig(enforce_offline_env=cfg.enforce_offline_env),
                embedder=rt_embedder,
                prewarm=True,
            )
            logger.info("EMBEDDING_BACKEND_ACTIVE", backend=active_emb_backend)
        app.state.active_embedding_backend = active_emb_backend
        engine_v2 = None
        v2_info: dict[str, Any] | None = None
        if cfg.engine_version == "v2":
            engine_v2, v2_info = load_and_verify_v2_engine(
                models_dir=cfg.v2_models_dir,
                manifest_path=cfg.v2_manifest_path,
                embedder=engine.embedder,
                enforce_offline=cfg.enforce_offline_env,
            )

        sop_id_map = sync_sops_to_sqlite(writer, engine._bundle.sop_drafter, embedder=engine.embedder)
        mv_id, cluster_id_map, cluster_dept_map = seed_model_version_and_clusters(writer, engine)
        writer.commit()
        try:
            from api.ml_v3.engine import load_v3_engine
            v3_eng = load_v3_engine(engine.embedder)
            app.state.v3_engine = v3_eng
            if v3_eng is not None:
                logger.info("V3_6DEPT_ENGINE_LOADED", sop_count=len(v3_eng.sops_all))
        except Exception as exc:
            app.state.v3_engine = None
            logger.warning("v3_6dept_load_skipped", reason=type(exc).__name__)
        try:
            backfill_existing_complaints(writer, engine.embedder)
        except Exception as exc:
            logger.warning("enterprise_backfill_skipped", reason=type(exc).__name__)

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
            engine_v2=engine_v2,
            v2_engine_info=v2_info,
        )
        app.state.app_state = state
        logger.info(
            "API_STARTUP_READY",
            db_path=cfg.db_path.name,
            revoked_count=len(revoked_jtis),
            engine_version=cfg.engine_version,
        )

        try:
            yield
        finally:
            state.is_draining = True
            state.admission.shutdown()
            try:
                writer_shutdown = pool.get_writer()
                writer_shutdown.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                run_wal_maintenance(writer_shutdown, checkpoint_mode="TRUNCATE", run_optimize=True)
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
        allow_headers=["Authorization", "Content-Type", "Idempotency-Key", "X-Idempotency-Key", "If-Match", "If-None-Match", "X-Request-ID", "X-Trace-ID"],
        expose_headers=["X-Request-ID", "X-Trace-ID", "ETag", "X-Idempotency-Replayed", "Retry-After", "X-RateLimit-Remaining"],
    )
    rl = SlidingWindowRateLimiter(cfg.rate_limit_requests, cfg.rate_limit_window_seconds)
    app.add_middleware(AppSecASGIMiddleware, settings=cfg, rate_limiter=rl)

    _FAVICON_SVG = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
        '<rect width="32" height="32" rx="7" fill="#1E3A8A"/>'
        '<path d="M7 17h4l2.5-6 5 11 2.5-5H25" fill="none" stroke="#FFFFFF" '
        'stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>'
        "</svg>"
    )

    @app.get("/favicon.ico", include_in_schema=False)
    @app.get("/favicon.svg", include_in_schema=False)
    async def favicon() -> Response:
        return Response(
            content=_FAVICON_SVG,
            media_type="image/svg+xml",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    @app.get("/health", response_model=HealthResponse)
    @app.get("/api/health", response_model=HealthResponse)
    @app.get("/api/v1/health", response_model=HealthResponse)
    @app.get("/api/health/live", response_model=HealthResponse)
    async def health(request: Request) -> HealthResponse:
        state: AppState = request.app.state.app_state
        rid = getattr(request.state, "request_id", None)
        db_status = "healthy"
        try:
            state.pool.get_reader().execute("SELECT 1;").fetchone()
        except Exception:
            db_status = "degraded"
        return HealthResponse(
            status="ok",
            service="complaint-pulse",
            engine="v3-6dept",
            db=db_status,
            session_ttl_minutes=int(cfg.jwt_ttl_minutes),
            api_version=cfg.api_version,
            uptime_seconds=round(time.monotonic() - state.started_monotonic, 3),
            is_draining=state.is_draining,
            request_id=rid,
            engine_version=cfg.engine_version,
            embedding_backend=str(getattr(request.app.state, "active_embedding_backend", "onnx")),
        )

    @app.get("/ready", response_model=ReadinessResponse)
    @app.get("/api/health/ready", response_model=ReadinessResponse)
    async def ready(request: Request, response: Response) -> ReadinessResponse:
        state: AppState = request.app.state.app_state
        rid = getattr(request.state, "request_id", None)
        eng_h = state.engine.get_health_report()
        db_h = get_db_health_report(
            state.pool.get_reader(), cfg.db_path, config=state.ops_config, tracker=state.retry_tracker
        )
        v2_ok = True if cfg.engine_version != "v2" else (state.engine_v2 is not None and bool(state.v2_engine_info))
        ok = (
            not state.is_draining
            and eng_h["status"] == "READY"
            and v2_ok
            and bool(eng_h["offline_mode_enforced"])
            and bool(db_h["integrity_ok"])
            and db_h["journal_mode"] == "wal"
        )
        if not ok:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        artifact_cnt = (
            int(state.v2_engine_info["artifact_count"])
            if (cfg.engine_version == "v2" and state.v2_engine_info is not None)
            else int(eng_h["artifact_count"])
        )
        return ReadinessResponse(
            status="READY" if ok else "NOT_READY",
            is_draining=state.is_draining,
            engine_status=str(eng_h["status"]) if v2_ok else "NOT_READY",
            offline_mode_enforced=bool(eng_h["offline_mode_enforced"]),
            artifact_count=artifact_cnt,
            db_journal_mode=str(db_h["journal_mode"]),
            db_integrity_ok=bool(db_h["integrity_ok"]),
            admission=state.admission.stats(),
            request_id=rid,
            engine_version=cfg.engine_version,
            embedding_backend=str(getattr(request.app.state, "active_embedding_backend", "onnx")),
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
    @app.post("/api/auth/login", response_model=TokenResponse)
    async def auth_login(payload: LoginRequest, request: Request) -> TokenResponse:
        state: AppState = request.app.state.app_state
        rid = getattr(request.state, "request_id", None)
        uname = payload.username.strip()
        peer_ip = str(request.client.host if request.client else "unknown")
        client_ip = extract_real_client_ip(peer_ip, request.headers)

        spec = OFFICER_BY_USERNAME.get(uname)
        audit_actor = (
            spec["officer_code"]
            if spec is not None
            else f"unknown:{hashlib.sha256(uname.lower().encode('utf-8')).hexdigest()[:10]}"
        )
        locked, retry_after = check_login_lockout_db(state.pool.get_reader(), uname, client_ip)
        if not locked:
            locked, retry_after = state.login_tracker.check_locked(uname)
        if locked:
            state.record_security_audit(
                action_type="AUTH_ACCOUNT_LOCKED",
                officer_id=audit_actor,
                db_officer_id=None,
                complaint_id=None,
                reason=f"lockout_active_retry_{retry_after}s",
                request_id=rid,
            )
            return JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                content={
                    "code": "ACCOUNT_LOCKED",
                    "detail": "Account temporarily locked due to repeated failed login attempts.",
                    "retry_after_seconds": int(retry_after),
                },
                headers={"Retry-After": str(retry_after)},
            )

        def _verify_login_sync() -> Any:
            db_row = state.pool.get_reader().execute(
                "SELECT officer_id, password_hash, is_active FROM officers WHERE username = ?;",
                (uname,),
            ).fetchone()

            # Constant-time anti-enumeration: ALWAYS execute PBKDF2 even for unknown usernames
            stored_hash = str(db_row["password_hash"]) if db_row is not None else DUMMY_PASSWORD_HASH
            pw_ok = verify_password_pbkdf2(payload.password, stored_hash)
            valid = bool(pw_ok and db_row is not None and spec is not None and int(db_row["is_active"]) == 1)

            if not valid:
                w_fail = state.pool.get_writer()
                just_locked_db, lock_sec_db = execute_write_with_retry(
                    w_fail,
                    lambda c: record_failed_login_db(c, uname, client_ip),
                    config=state.ops_config,
                    tracker=state.retry_tracker,
                )
                just_locked_mem, lock_sec_mem = state.login_tracker.record_failure(uname)
                just_locked = bool(just_locked_db or just_locked_mem)
                lock_sec = max(int(lock_sec_db), int(lock_sec_mem), 300 if just_locked else 0)
                act = "AUTH_ACCOUNT_LOCKED" if just_locked else "AUTH_LOGIN_FAILED"
                state.record_security_audit(
                    action_type=act,
                    officer_id=audit_actor,
                    db_officer_id=None,
                    complaint_id=None,
                    reason="invalid_credentials" if not just_locked else f"locked_for_{lock_sec}s",
                    request_id=rid,
                )
                try:
                    actor_disp = str(spec["full_name"]) if spec is not None else uname
                    role_disp = ROLE_DISPLAY_NAMES.get(str(spec["role"]), "Unknown") if spec is not None else "Unknown"
                    execute_write_with_retry(
                        w_fail,
                        lambda c: (
                            record_login_event(
                                c,
                                username=uname,
                                actor_name=actor_disp,
                                actor_role=role_disp,
                                department=spec["department"] if spec is not None else None,
                                outcome="LOCKED" if just_locked else "FAILED",
                                reason="account_locked" if just_locked else "invalid_credentials",
                            ),
                            record_audit_event(
                                c,
                                actor_name=actor_disp,
                                actor_role=role_disp,
                                event_type="LOGIN_FAILED",
                                target_id=uname,
                                target_dept=(spec["department"] if spec is not None else None) or "ALL",
                                outcome="FAILED",
                                summary=f"Failed sign-in attempt for {uname} from {client_ip}",
                            ),
                            record_audit_event(
                                c,
                                actor_name=actor_disp,
                                actor_role=role_disp,
                                event_type="ACCOUNT_LOCKED",
                                target_id=uname,
                                target_dept=(spec["department"] if spec is not None else None) or "ALL",
                                outcome="BLOCKED",
                                summary=f"Account {uname} locked for {lock_sec}s after 5 consecutive failed attempts",
                            ) if just_locked else None,
                        ),
                        config=state.ops_config,
                        tracker=state.retry_tracker,
                    )
                except Exception:
                    pass
                if just_locked:
                    return JSONResponse(
                        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                        content={
                            "code": "ACCOUNT_LOCKED",
                            "detail": "Account temporarily locked due to repeated failed login attempts.",
                            "retry_after_seconds": int(lock_sec),
                        },
                        headers={"Retry-After": str(lock_sec)},
                    )
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Invalid credentials.",
                )

            assert spec is not None and db_row is not None
            state.login_tracker.record_success(uname)
            db_oid = int(db_row["officer_id"])
            # Transparently upgrade legacy < 310k-iteration PBKDF2 hashes on successful login
            if password_hash_needs_upgrade(str(db_row["password_hash"])):
                try:
                    new_hash = hash_password_pbkdf2(payload.password)
                    execute_write_with_retry(
                        state.pool.get_writer(),
                        lambda c: c.execute(
                            "UPDATE officers SET password_hash = ? WHERE officer_id = ?;",
                            (new_hash, db_oid),
                        ),
                        config=state.ops_config,
                        tracker=state.retry_tracker,
                    )
                except Exception:
                    pass
            user_agent = str(request.headers.get("User-Agent", ""))[:200]
            token, token_jti, token_exp = create_hs256_jwt(officer=spec, db_officer_id=db_oid, settings=cfg)
            state.record_security_audit(
                action_type="AUTH_LOGIN_SUCCESS",
                officer_id=spec["officer_code"],
                db_officer_id=db_oid,
                complaint_id=None,
                reason="login_ok",
                request_id=rid,
            )
            try:
                role_lbl = ROLE_DISPLAY_NAMES.get(str(spec["role"]), str(spec["full_name"]))
                w_ent = state.pool.get_writer()
                execute_write_with_retry(
                    w_ent,
                    lambda c: (
                        clear_failed_logins_db(c, uname, client_ip),
                        register_active_session(
                            c,
                            jti=token_jti,
                            username=spec["username"],
                            officer_id=spec["officer_code"],
                            expires_at=token_exp,
                            role=str(spec["role"]),
                            client_ip=client_ip,
                            user_agent=user_agent,
                        ),
                        record_login_event(
                            c,
                            username=spec["username"],
                            actor_name=str(spec["full_name"]),
                            actor_role=role_lbl,
                            department=spec["department"],
                            outcome="SUCCESS",
                            reason="login_ok",
                        ),
                        record_audit_event(
                            c,
                            actor_name=str(spec["full_name"]),
                            actor_role=role_lbl,
                            event_type="LOGIN_SUCCESS",
                            target_id=spec["username"],
                            target_dept=spec["department"] or "ALL",
                            outcome="SUCCESS",
                            summary=f"{spec['full_name']} signed in successfully (4h session)",
                        ),
                    ),
                    config=state.ops_config,
                    tracker=state.retry_tracker,
                )
            except Exception:
                pass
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
    @app.get("/api/auth/me", response_model=OfficerProfile)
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
    @app.post("/api/auth/logout")
    async def auth_logout(
        request: Request,
        officer: AuthenticatedOfficer = Depends(get_current_officer),
    ) -> dict[str, Any]:
        state: AppState = request.app.state.app_state
        rid = getattr(request.state, "request_id", None)
        w = state.pool.get_writer()
        revoke_token_in_sqlite(
            w,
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
        try:
            role_lbl = ROLE_DISPLAY_NAMES.get(officer.role, officer.full_name)
            execute_write_with_retry(
                w,
                lambda c: (
                    revoke_session_by_jti(c, officer.jti, reason="USER_LOGOUT"),
                    c.execute("DELETE FROM active_sessions WHERE jti = ?;", (officer.jti,)),
                    record_audit_event(
                        c,
                        actor_name=officer.full_name,
                        actor_role=role_lbl,
                        event_type="LOGOUT",
                        target_id=officer.username,
                        target_dept=officer.department or "ALL",
                        outcome="SUCCESS",
                        summary=f"{officer.full_name} signed out and session token was revoked",
                    ),
                ),
                config=state.ops_config,
                tracker=state.retry_tracker,
            )
        except Exception:
            pass
        return {"logged_out": True, "request_id": rid}

    @app.post("/api/v1/auth/logout-all")
    @app.post("/api/auth/logout-all")
    async def auth_logout_all(
        request: Request,
        officer: AuthenticatedOfficer = Depends(get_current_officer),
    ) -> dict[str, Any]:
        state: AppState = request.app.state.app_state
        rid = getattr(request.state, "request_id", None)
        w = state.pool.get_writer()
        revoked_count = execute_write_with_retry(
            w,
            lambda c: revoke_all_user_sessions(c, officer.username, reason="LOGOUT_ALL"),
            config=state.ops_config,
            tracker=state.retry_tracker,
        )
        state.mark_jti_revoked(officer.jti)
        try:
            role_lbl = ROLE_DISPLAY_NAMES.get(officer.role, officer.full_name)
            execute_write_with_retry(
                w,
                lambda c: (
                    c.execute("DELETE FROM active_sessions WHERE username = ?;", (officer.username,)),
                    record_audit_event(
                        c,
                        actor_name=officer.full_name,
                        actor_role=role_lbl,
                        event_type="ALL_SESSIONS_REVOKED",
                        target_id=officer.username,
                        target_dept=officer.department or "ALL",
                        outcome="SUCCESS",
                        summary=f"{officer.full_name} revoked all active sessions ({revoked_count} terminated)",
                        metadata={"revoked_count": int(revoked_count)},
                    ),
                ),
                config=state.ops_config,
                tracker=state.retry_tracker,
            )
        except Exception:
            pass
        return {"logged_out_all": True, "revoked_count": int(revoked_count), "request_id": rid}

    @app.post("/api/v1/intake/email", response_model=LiveIntakeResponse)
    @app.post("/api/intake/email", response_model=LiveIntakeResponse)
    @app.post("/api/intake", response_model=LiveIntakeResponse)
    async def intake_email(
        payload: EmailIntakeRequest,
        request: Request,
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        x_nexora_timestamp: str | None = Header(default=None, alias="X-Nexora-Timestamp"),
        x_nexora_nonce: str | None = Header(default=None, alias="X-Nexora-Nonce"),
        x_nexora_signature: str | None = Header(default=None, alias="X-Nexora-Signature"),
        x_bridge_timestamp: str | None = Header(default=None, alias="X-Bridge-Timestamp"),
        x_bridge_nonce: str | None = Header(default=None, alias="X-Bridge-Nonce"),
        x_bridge_signature: str | None = Header(default=None, alias="X-Bridge-Signature"),
    ) -> Any:
        state: AppState = request.app.state.app_state
        rid = getattr(request.state, "request_id", None)
        raw_body = await request.body()
        eff_ts = x_bridge_timestamp or x_nexora_timestamp
        eff_nc = x_bridge_nonce or x_nexora_nonce
        eff_sig = x_bridge_signature or x_nexora_signature

        # Dual authentication: valid Admin Bearer JWT OR valid HMAC-SHA256 NexoraMail bridge signature
        auth_actor_name = "NexoraMail Bridge"
        auth_actor_role = "Bridge"
        auth_officer_id = "bridge:nexoramail"
        auth_db_officer_id: int | None = None
        auth_hdr = request.headers.get("Authorization", "")
        if auth_hdr.startswith("Bearer ") or request.cookies.get("cp_access_token"):
            try:
                caller = get_current_officer(request)
                if caller.role != ROLE_TRIAGE_ADMIN:
                    raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Admin role required for intake.")
                auth_actor_name = caller.full_name
                auth_actor_role = ROLE_DISPLAY_NAMES.get(caller.role, "System Admin")
                auth_officer_id = caller.officer_id
                auth_db_officer_id = caller.db_officer_id
            except HTTPException:
                # Fall through to HMAC check only if Authorization wasn't explicitly wrong
                if auth_hdr.startswith("Bearer "):
                    try:
                        execute_write_with_retry(
                            state.pool.get_writer(),
                            lambda c: record_audit_event(
                                c,
                                actor_name="Unknown Caller",
                                actor_role="External",
                                event_type="BRIDGE_AUTH_FAILED",
                                target_id="/api/v1/intake/email",
                                target_dept="SECURITY",
                                outcome="BLOCKED",
                                summary="Rejected intake call with invalid or revoked Bearer token",
                            ),
                            config=state.ops_config,
                            tracker=state.retry_tracker,
                        )
                    except Exception:
                        pass
                    raise
        else:
            hmac_ok, hmac_reason = execute_write_with_retry(
                state.pool.get_writer(),
                lambda c: verify_bridge_signature_nonce(
                    c, raw_body, eff_ts, eff_nc, eff_sig
                ),
                config=state.ops_config,
                tracker=state.retry_tracker,
            )
            if not hmac_ok:
                try:
                    execute_write_with_retry(
                        state.pool.get_writer(),
                        lambda c: record_audit_event(
                            c,
                            actor_name="Untrusted Bridge Caller",
                            actor_role="External",
                            event_type="BRIDGE_AUTH_FAILED",
                            target_id="/api/v1/intake/email",
                            target_dept="SECURITY",
                            outcome="BLOCKED",
                            summary=f"Rejected unsigned/invalid intake bridge request ({hmac_reason})",
                        ),
                        config=state.ops_config,
                        tracker=state.retry_tracker,
                    )
                except Exception:
                    pass
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail={"code": "BRIDGE_AUTH_FAILED", "reason": hmac_reason},
                )
            # Lookup default admin officer_id for FK audit compatibility
            adm_row = state.pool.get_reader().execute(
                "SELECT officer_id FROM officers WHERE username = 'triage_admin' LIMIT 1;"
            ).fetchone()
            auth_db_officer_id = int(adm_row["officer_id"]) if adm_row is not None else 1

        idem_k = validate_idempotency_key(idempotency_key)
        req_sha = compute_canonical_request_sha256(payload.model_dump())
        # Strict attachment, path-traversal, BiDi spoofing, double-ext & magic-byte firewall
        if payload.attachment_name or payload.attachment_content_b64:
            import base64 as _b64

            raw_att_bytes: bytes | None = None
            if payload.attachment_content_b64:
                try:
                    raw_att_bytes = _b64.b64decode(payload.attachment_content_b64.encode("ascii"), validate=True)
                except Exception:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail={"code": "UNSAFE_ATTACHMENT", "message": "Malformed base64 attachment payload."},
                    )
            att_ok, att_reason, _att_clean = validate_attachment_safety(payload.attachment_name, raw_att_bytes)
            if not att_ok:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail={"code": "UNSAFE_ATTACHMENT", "message": att_reason},
                )

        endpoint = "/api/v1/intake/email"

        idem_acquired = False
        if idem_k is not None:
            outcome, sc, body = await state.acquire_idempotency(
                key=idem_k, officer_id=auth_officer_id, endpoint=endpoint, request_sha256=req_sha
            )
            if outcome == "REPLAY" and body is not None:
                return JSONResponse(status_code=sc, content=body, headers={"X-Idempotency-Replayed": "true"})
            idem_acquired = outcome == "ACQUIRED"

        tref = payload.ticket_ref or f"TKT-{uuid.uuid4().hex[:8].upper()}"

        def _work() -> LiveIntakeResponse:
            writer = state.pool.get_writer()
            # v5.1 Multi-Intent Idempotency Check + 5-Stage DP+JSD+Entropy Segmentation
            from api.ml_v3.engine import load_v3_engine
            from api.ml_v3.multi_intent import analyze_multi_intent
            from api.split_groups import (
                attach_child_to_split_group,
                find_existing_split_group,
                insert_split_group_header,
            )
            from api.crypto_vault import blind_index_pii, build_sender_aad, encrypt_pii

            eff_tenant = str(payload.tenant_id or "default")
            eff_msgid = (payload.rfc_message_id or "").strip() or None
            existing_sg = find_existing_split_group(
                writer,
                tenant_id=eff_tenant,
                rfc_message_id=eff_msgid,
                idempotency_key=idem_k,
            )
            if existing_sg is not None:
                first_ch = (existing_sg.get("children") or [{}])[0]
                ch_dept = str(first_ch.get("department") or "IT_ACCESS")
                return LiveIntakeResponse(
                    ticket_id=str(first_ch.get("ticket_id") or ""),
                    complaint_id=int(first_ch.get("complaint_id") or 0),
                    department=ch_dept,
                    routed_to=ch_dept,
                    department_label=DEPT_DISPLAY_NAMES.get(ch_dept, ch_dept),
                    priority="P3",
                    priority_level="P3",
                    routing_confidence=1.0,
                    routing_mode="MULTI_INTENT_DEDUP",
                    routing_status="AUTO_ROUTED",
                    cluster_id=None,
                    cluster_label="Duplicate Multi-Intent Group",
                    sop_grounded=True,
                    sop_id=None,
                    sop_citations=[],
                    pii_spans_masked=0,
                    pii_redaction_count=0,
                    sender_masked="[REDACTED]",
                    status=str(first_ch.get("status") or "OPEN"),
                    received_at=utc_now_iso(),
                    timings_ms=StageTimingsMs(pii_ms=0.0, embed_ms=0.0, route_ms=0.0, cluster_ms=0.0, sop_ms=0.0, total_ms=0.0),
                    ticket_ref=tref,
                    deduplicated=True,
                    is_split=True,
                    duplicate=True,
                    split_group_id=str(existing_sg["group_id"]),
                    child_ticket_ids=list(existing_sg["child_ticket_ids"]),
                    child_complaint_ids=list(existing_sg["child_complaint_ids"]),
                    split_telemetry=dict(existing_sg.get("telemetry") or {}),
                    request_id=rid,
                )

            v3_eng_mi = load_v3_engine(state.engine.embedder)
            mi_res = analyze_multi_intent(
                subject=str(payload.subject or ""),
                body=str(payload.body or ""),
                engine=v3_eng_mi,
            )
            if mi_res.get("should_split") and len(mi_res.get("segments") or []) >= 2:
                segs = list(mi_res["segments"])
                now_iso_mi = utc_now_iso()
                raw_sender_mi = str(payload.sender or "unknown@nexora.example")
                pii_uid_mi = uuid.uuid4().hex
                enc_sender_mi = encrypt_pii(raw_sender_mi, build_sender_aad(pii_uid_mi))
                bidx_mi = blind_index_pii(raw_sender_mi)
                sg_telemetry = {
                    "d_js": float(mi_res.get("d_js_min", 0.0)),
                    "delta_h": float(mi_res.get("delta_h", 0.0)),
                    "h_whole": float(mi_res.get("h_whole", 0.0)),
                    "h_mean_children": float(mi_res.get("h_mean_children", 0.0)),
                    "runner_aligned": bool(mi_res.get("runner_aligned", False)),
                    "k_selected": len(segs),
                    "truncated_intents": int(mi_res.get("truncated_intents", 0)),
                    "latency_ms": float(mi_res.get("latency_ms", 0.0)),
                }

                try:
                    gid = execute_write_with_retry(
                        writer,
                        lambda c: insert_split_group_header(
                            c,
                            tenant_id=eff_tenant,
                            rfc_message_id=eff_msgid,
                            idempotency_key=idem_k,
                            subject_masked=str(payload.subject or ""),
                            sender_enc=enc_sender_mi,
                            sender_hash=bidx_mi,
                            pii_record_uid=pii_uid_mi,
                            child_count=len(segs),
                            telemetry=sg_telemetry,
                            now_iso=now_iso_mi,
                        ),
                        config=state.ops_config,
                        tracker=state.retry_tracker,
                    )
                except sqlite3.IntegrityError:
                    dup_sg = find_existing_split_group(
                        writer,
                        tenant_id=eff_tenant,
                        rfc_message_id=eff_msgid,
                        idempotency_key=idem_k,
                    )
                    if dup_sg is not None:
                        fc = (dup_sg.get("children") or [{}])[0]
                        cd = str(fc.get("department") or "IT_ACCESS")
                        return LiveIntakeResponse(
                            ticket_id=str(fc.get("ticket_id") or ""),
                            complaint_id=int(fc.get("complaint_id") or 0),
                            department=cd,
                            routed_to=cd,
                            department_label=DEPT_DISPLAY_NAMES.get(cd, cd),
                            priority="P3",
                            priority_level="P3",
                            routing_confidence=1.0,
                            routing_mode="MULTI_INTENT_DEDUP",
                            routing_status="AUTO_ROUTED",
                            cluster_id=None,
                            cluster_label="Duplicate Multi-Intent Group",
                            sop_grounded=True,
                            sop_id=None,
                            sop_citations=[],
                            pii_spans_masked=0,
                            pii_redaction_count=0,
                            sender_masked="[REDACTED]",
                            status=str(fc.get("status") or "OPEN"),
                            received_at=now_iso_mi,
                            timings_ms=StageTimingsMs(pii_ms=0.0, embed_ms=0.0, route_ms=0.0, cluster_ms=0.0, sop_ms=0.0, total_ms=0.0),
                            ticket_ref=tref,
                            deduplicated=True,
                            is_split=True,
                            duplicate=True,
                            split_group_id=str(dup_sg["group_id"]),
                            child_ticket_ids=list(dup_sg["child_ticket_ids"]),
                            child_complaint_ids=list(dup_sg["child_complaint_ids"]),
                            split_telemetry=dict(dup_sg.get("telemetry") or {}),
                            request_id=rid,
                        )
                    raise

                child_codes: list[str] = []
                child_cids: list[int] = []
                primary_payload: dict[str, Any] | None = None
                for seg in segs:
                    k_idx = int(seg["clause_index"])
                    seg_tref = f"{tref}-P{k_idx}"
                    seg_subj = f"{str(payload.subject or 'Request').strip()} [Part {k_idx}/{len(segs)}]"
                    seg_body = str(seg["raw_text"])
                    seg_an = analyze_enterprise_email(
                        subject=seg_subj,
                        body=seg_body,
                        sender=raw_sender_mi,
                        embedder=state.engine.embedder,
                    )
                    seg_sop = seg_an["sop"]
                    seg_res_base = state.engine.process_one(
                        seg_subj,
                        seg_body,
                        sender=raw_sender_mi,
                        ticket_ref=seg_tref,
                        active_spike_level=payload.active_spike_level,
                    )
                    seg_res = PipelineTicketResult(
                        **{
                            **{f: getattr(seg_res_base, f) for f in seg_res_base.__dataclass_fields__},
                            "is_it": True,
                            "department": str(seg_an["legacy_department"]),
                            "routing_status": "AUTO_ROUTED",
                            "priority_level": str(seg_an["priority_level"]),
                            "priority_score": round(float(seg_an["priority_score"]) * 100.0, 2),
                            "masked_subject": str(seg_an["masked_subject"]),
                            "masked_body": str(seg_an["masked_body"]),
                            "pii_counts": {"PII_TOTAL": int(seg_an["pii_redaction_count"])} if seg_an["pii_redaction_count"] else {},
                            "security_hold_applied": bool(seg_an["security_hold"]),
                            "draft_outcome": str(seg_sop["sop_decision"]),
                            "grounded_sop_id": seg_sop.get("sop_id"),
                            "is_grounded": bool(seg_sop.get("sop_id")),
                        }
                    )
                    seg_pers = persist_pipeline_result_atomically(
                        writer,
                        seg_res,
                        raw_email_id=f"{raw_sender_mi}#{gid}#{k_idx}",
                        sop_id_map=state.sop_id_map,
                        cluster_id_map=state.cluster_id_map,
                        officer_id=auth_db_officer_id or 1,
                        config=state.ops_config,
                        tracker=state.retry_tracker,
                        logger=state.logger,
                    )
                    scid = int(seg_pers.get("complaint_id") or 0)
                    if scid > 0:
                        ent_s = execute_write_with_retry(
                            writer,
                            lambda c, _scid=scid, _san=seg_an, _k=k_idx, _exc=str(seg["clause_excerpt"]): (
                                persist_enterprise_ticket(
                                    c,
                                    complaint_id=_scid,
                                    analysis=_san,
                                    embedder=state.engine.embedder,
                                    actor_name=auth_actor_name,
                                    actor_role=auth_actor_role,
                                    received_at=now_iso_mi,
                                    latency_ms=float(_san["timings_ms"]["total_ms"]),
                                    source_channel="NEXORAMAIL_LIVE" if auth_actor_name == "NexoraMail Bridge" else "ADMIN_LIVE_INTAKE",
                                    tenant_id=eff_tenant,
                                ),
                                attach_child_to_split_group(
                                    c,
                                    complaint_id=_scid,
                                    split_group_id=gid,
                                    clause_index=_k,
                                    clause_excerpt=_exc,
                                ),
                            )[0],
                            config=state.ops_config,
                            tracker=state.retry_tracker,
                        )
                        tcode_s = str(ent_s.get("ticket_code") or format_ticket_code(scid))
                        child_codes.append(tcode_s)
                        child_cids.append(scid)
                        if primary_payload is None:
                            primary_payload = {
                                "ticket_code": tcode_s,
                                "complaint_id": scid,
                                "analysis": seg_an,
                                "ent": ent_s,
                                "email_id": int(seg_pers.get("email_id") or 0),
                            }

                execute_write_with_retry(
                    writer,
                    lambda c: record_audit_event(
                        c,
                        actor_name=auth_actor_name,
                        actor_role=auth_actor_role,
                        event_type="MULTI_INTENT_SPLIT",
                        target_id=gid,
                        target_dept="ALL",
                        outcome="SUCCESS",
                        summary=f"Split multi-intent email into {len(child_codes)} tickets ({', '.join(child_codes)}) | D_JS={sg_telemetry['d_js']:.3f}, dH={sg_telemetry['delta_h']:.3f}",
                        metadata={"group_id": gid, "children": child_codes, "telemetry": sg_telemetry},
                        timestamp=now_iso_mi,
                    ),
                    config=state.ops_config,
                    tracker=state.retry_tracker,
                )

                if primary_payload is not None:
                    pan = primary_payload["analysis"]
                    psop = pan["sop"]
                    pt = pan["timings_ms"]
                    pdept = str(pan["department"])
                    return LiveIntakeResponse(
                        ticket_id=str(primary_payload["ticket_code"]),
                        complaint_id=int(primary_payload["complaint_id"]),
                        department=pdept,
                        routed_to=pdept,
                        department_label=DEPT_DISPLAY_NAMES.get(pdept, pdept),
                        priority=str(pan["priority_level"]),
                        priority_level=str(pan["priority_level"]),
                        routing_confidence=float(pan["routing_confidence"]),
                        routing_mode=str(pan["routing_mode"]),
                        routing_status=str(pan["routing_status"]),
                        cluster_id=primary_payload["ent"].get("cluster_key"),
                        cluster_label=str(primary_payload["ent"].get("cluster_label") or "Multi-Intent Sub-Ticket"),
                        sop_grounded=bool(psop.get("sop_id")),
                        sop_id=psop.get("sop_id"),
                        sop_citations=list(psop.get("sop_citations") or []),
                        pii_spans_masked=int(pan["pii_redaction_count"]),
                        pii_redaction_count=int(pan["pii_redaction_count"]),
                        sender_masked=str(pan["sender_masked"]),
                        attachment_name=pan.get("attachment_name"),
                        attachment_notes=pan.get("attachment_notes"),
                        status="Draft Ready",
                        received_at=now_iso_mi,
                        timings_ms=StageTimingsMs(
                            pii_ms=float(pt["pii_ms"]),
                            embed_ms=float(pt["embed_ms"]),
                            route_ms=float(pt["route_ms"]),
                            cluster_ms=float(pt["cluster_ms"]),
                            sop_ms=float(pt["sop_ms"]),
                            total_ms=round(float(pt["total_ms"]) + float(sg_telemetry["latency_ms"]), 2),
                        ),
                        ticket_ref=tref,
                        email_id=int(primary_payload["email_id"]),
                        is_it=True,
                        deduplicated=False,
                        grounded_sop_id=psop.get("sop_id"),
                        draft_outcome=str(psop.get("sop_decision") or ""),
                        request_id=rid,
                        is_split=True,
                        duplicate=False,
                        split_group_id=gid,
                        child_ticket_ids=child_codes,
                        child_complaint_ids=child_cids,
                        split_telemetry=sg_telemetry,
                    )

            r2 = None
            if state.settings.engine_version == "v2" and state.engine_v2 is not None and state.v2_engine_info is not None:
                r2 = state.engine_v2.process_one(payload.subject, payload.body)
                res = v2_result_to_pipeline_ticket_result(
                    r2,
                    ticket_ref=tref,
                    bundle_fingerprint=str(state.v2_engine_info["bundle_fingerprint_sha256"]),
                    active_spike_level=payload.active_spike_level,
                )
            else:
                res = state.engine.process_one(
                    payload.subject,
                    payload.body,
                    sender=payload.sender,
                    ticket_ref=tref,
                    active_spike_level=payload.active_spike_level,
                )

            analysis = analyze_enterprise_email(
                subject=payload.subject,
                body=payload.body,
                sender=payload.sender,
                embedder=state.engine.embedder,
                v2_result=r2,
                attachment_name=payload.attachment_name,
                attachment_notes=payload.attachment_notes,
            )
            _legacy_rs_ok = {
                "AUTO_ROUTED", "HUMAN_REVIEW", "CONFLICT_FLAGGED",
                "MULTI_ISSUE", "EMERGING_CANDIDATE",
                "SECURITY_HOLD_ESCALATION", "OOD_QUARANTINED",
            }
            legacy_rs = (
                str(analysis["routing_status"])
                if str(analysis["routing_status"]) in _legacy_rs_ok
                else "HUMAN_REVIEW"
            )
            is_quarantined = (
                str(analysis["department"]) == "UNASSIGNED"
                or str(analysis["routing_mode"]) == "OOD_QUARANTINED"
            )
            sop_obj_pre = analysis["sop"]
            res = PipelineTicketResult(
                **{
                    **{f: getattr(res, f) for f in res.__dataclass_fields__},
                    "is_it": True,
                    "department": str(analysis["legacy_department"]),
                    "routing_status": legacy_rs,
                    "priority_level": str(analysis["priority_level"]),
                    "priority_score": round(float(analysis["priority_score"]) * 100.0, 2),
                    "masked_subject": str(analysis["masked_subject"]),
                    "masked_body": str(analysis["masked_body"]),
                    "pii_counts": {"PII_TOTAL": int(analysis["pii_redaction_count"])} if analysis["pii_redaction_count"] else {},
                    "security_hold_applied": bool(analysis["security_hold"]),
                    "draft_outcome": str(sop_obj_pre["sop_decision"]),
                    "grounded_sop_id": sop_obj_pre.get("sop_id"),
                    "is_grounded": bool(not is_quarantined and sop_obj_pre.get("sop_id")),
                }
            )
            pers = persist_pipeline_result_atomically(
                writer,
                res,
                raw_email_id=payload.sender or tref,
                sop_id_map=state.sop_id_map,
                cluster_id_map=state.cluster_id_map,
                officer_id=auth_db_officer_id or 1,
                config=state.ops_config,
                tracker=state.retry_tracker,
                logger=state.logger,
            )
            cid_val = int(pers["complaint_id"]) if pers.get("complaint_id") is not None else 0
            now_iso = utc_now_iso()
            ent_info: dict[str, Any] = {}
            if cid_val > 0:
                if r2 is not None and state.engine_v2 is not None:
                    v2_payload = build_v2_intelligence_payload(r2, state.engine_v2)
                    v2_payload.update(
                        {
                            "active_weights": analysis["active_weights"],
                            "p_scores": analysis["p_scores"],
                            "s_scores": analysis["s_scores"],
                            "r_scores": analysis["r_scores"],
                            "crs_scores": analysis["crs_scores"],
                            "ood_score": analysis["ood_score"],
                            "nearest_centroid_cos": analysis["nearest_centroid_cos"],
                            "hard_floor_applied": bool(analysis["security_hold"]) or analysis["priority_level"] == "P1",
                            "sop_id": analysis["sop"]["sop_id"],
                            "sop_version": analysis["sop"]["sop_version"],
                            "sop_decision": analysis["sop"]["sop_decision"],
                            "sla_target_minutes": int(analysis["sop"]["sla_target_minutes"]),
                            "sop_preconditions": analysis["sop"]["sop_preconditions"],
                            "sop_verification_steps": analysis["sop"]["sop_verification_steps"],
                            "sop_rollback_steps": analysis["sop"]["sop_rollback_steps"],
                            "sop_citations": analysis["sop"]["sop_citations"],
                            "sop_grounding_verified": bool(not is_quarantined and analysis["sop"].get("sop_id")),
                        }
                    )
                    persist_v2_intelligence(writer, cid_val, v2_payload)
                ent_info = execute_write_with_retry(
                    writer,
                    lambda c: persist_enterprise_ticket(
                        c,
                        complaint_id=cid_val,
                        analysis=analysis,
                        embedder=state.engine.embedder,
                        actor_name=auth_actor_name,
                        actor_role=auth_actor_role,
                        received_at=now_iso,
                        latency_ms=float(analysis["timings_ms"]["total_ms"]),
                        source_channel="NEXORAMAIL_LIVE" if auth_actor_name == "NexoraMail Bridge" else "ADMIN_LIVE_INTAKE",
                        tenant_id=eff_tenant,
                    ),
                    config=state.ops_config,
                    tracker=state.retry_tracker,
                )

            t_dict = analysis["timings_ms"]
            dept_val = str(analysis["department"])
            sop_obj = analysis["sop"]
            tcode = str(ent_info.get("ticket_code") or format_ticket_code(cid_val or 0))
            is_q = (dept_val == "UNASSIGNED") or (str(analysis["routing_mode"]) == "OOD_QUARANTINED")
            ticket_st = (
                "Needs Review"
                if is_q
                else ("Security Hold" if sop_obj.get("security_hold") else "Draft Ready")
            )
            return LiveIntakeResponse(
                ticket_id=tcode,
                complaint_id=cid_val,
                department=dept_val,
                routed_to=dept_val,
                department_label=DEPT_DISPLAY_NAMES.get(dept_val, dept_val),
                priority=str(analysis["priority_level"]),
                priority_level=str(analysis["priority_level"]),
                routing_confidence=float(analysis["routing_confidence"]),
                routing_mode=str(analysis["routing_mode"]),
                routing_status=str(analysis["routing_status"]),
                cluster_id=ent_info.get("cluster_key"),
                cluster_label=str(ent_info.get("cluster_label") or ("Quarantined • Out-of-Domain" if is_q else "General Issue")),
                sop_grounded=bool(not is_q and sop_obj.get("sop_id")),
                sop_id=sop_obj.get("sop_id"),
                sop_citations=list(sop_obj.get("sop_citations") or []),
                pii_spans_masked=int(analysis["pii_redaction_count"]),
                pii_redaction_count=int(analysis["pii_redaction_count"]),
                sender_masked=str(analysis["sender_masked"]),
                attachment_name=analysis.get("attachment_name"),
                attachment_notes=analysis.get("attachment_notes"),
                status=ticket_st,
                received_at=now_iso,
                timings_ms=StageTimingsMs(
                    pii_ms=float(t_dict["pii_ms"]),
                    embed_ms=float(t_dict["embed_ms"]),
                    route_ms=float(t_dict["route_ms"]),
                    cluster_ms=float(t_dict["cluster_ms"]),
                    sop_ms=float(t_dict["sop_ms"]),
                    total_ms=float(t_dict["total_ms"]),
                ),
                injection_flagged=bool(analysis.get("injection_flagged", False)),
                quarantine_category=str(analysis.get("quarantine_category") or ""),
                quarantine_reason=str(analysis.get("quarantine_reason") or ""),
                in_domain_prob=float(analysis.get("in_domain_prob", 1.0)),
                zone=str((analysis.get("ood_signals") or {}).get("zone") or ""),
                normalizer_corrections=list((analysis.get("ood_signals") or {}).get("normalizer_corrections") or []),
                normalizations=list((analysis.get("ood_signals") or {}).get("normalizations") or []),
                normalization_latency_ms=float((analysis.get("ood_signals") or {}).get("normalization_latency_ms") or 0.0),
                winning_clause=(analysis.get("ood_signals") or {}).get("winning_clause"),
                feedback_memory_match=bool((analysis.get("ood_signals") or {}).get("feedback_memory_match", False)),
                feedback_memory_sim=(analysis.get("ood_signals") or {}).get("feedback_memory_sim"),
                feedback_memory_dept=(analysis.get("ood_signals") or {}).get("feedback_memory_dept"),
                ticket_ref=tref,
                email_id=int(pers.get("email_id") or 0),
                is_it=not is_q,
                deduplicated=bool(pers.get("deduplicated", False)),
                grounded_sop_id=sop_obj.get("sop_id"),
                draft_outcome=str(sop_obj.get("sop_decision") or ""),
                request_id=rid,
            )

        try:
            resp_obj = await state.admission.run(_work)
            if idem_k is not None and idem_acquired:
                await asyncio.to_thread(
                    state.store_idempotency,
                    key=idem_k,
                    officer_id=auth_officer_id,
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
                    officer_id=auth_officer_id,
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
            writer = state.pool.get_writer()
            v2_raw_results: list[Any] | None = None
            if state.settings.engine_version == "v2" and state.engine_v2 is not None and state.v2_engine_info is not None:
                fp = str(state.v2_engine_info["bundle_fingerprint_sha256"])
                v2_raw_results = [
                    state.engine_v2.process_one(it["subject"], it["body"]) for it in raw_list
                ]
                results = [
                    v2_result_to_pipeline_ticket_result(
                        r2,
                        ticket_ref=raw_list[i]["ticket_ref"],
                        bundle_fingerprint=fp,
                        active_spike_level=raw_list[i]["active_spike_level"],
                    )
                    for i, r2 in enumerate(v2_raw_results)
                ]
            else:
                results = state.engine.process_batch(raw_list)
            db_items = [
                (res, raw_list[i]["sender"] or res.ticket_ref, None)
                for i, res in enumerate(results)
            ]
            pers_summary = persist_pipeline_batch_atomically(
                writer,
                db_items,
                sop_id_map=state.sop_id_map,
                cluster_id_map=state.cluster_id_map,
                officer_id=admin.db_officer_id,
                config=state.ops_config,
                tracker=state.retry_tracker,
                logger=state.logger,
            )
            if v2_raw_results is not None and state.engine_v2 is not None:
                pers_items_local = pers_summary.get("items", [])
                wrote_any = False
                for i, r2 in enumerate(v2_raw_results):
                    if i < len(pers_items_local) and pers_items_local[i].get("complaint_id") is not None:
                        v2_payload = build_v2_intelligence_payload(r2, state.engine_v2)
                        persist_v2_intelligence(writer, int(pers_items_local[i]["complaint_id"]), v2_payload)
                        wrote_any = True
                if wrote_any:
                    writer.commit()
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

        ent_row = reader.execute(
            "SELECT * FROM ticket_enterprise_meta WHERE complaint_id = ? AND is_deleted = 0;",
            (int(complaint_id),),
        ).fetchone()
        eff_dept = (
            str(ent_row["final_dept"] or ent_row["predicted_dept"])
            if ent_row is not None
            else str(row["final_dept"] or row["predicted_dept"])
        )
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

        v2_intel_obj = load_v2_intelligence(reader, int(complaint_id))
        if ent_row is not None:
            v2_intel_obj = build_v2_intel_dict_from_meta(ent_row)
        detail = TicketDetailResponse(
            complaint_id=int(row["complaint_id"]),
            email_id=int(row["email_id"]),
            masked_subject=str(row["masked_subject"]),
            masked_body=str(row["masked_body"]),
            predicted_dept=str(ent_row["predicted_dept"]) if ent_row is not None else str(row["predicted_dept"]),
            final_dept=str(ent_row["final_dept"]) if ent_row is not None else (None if row["final_dept"] is None else str(row["final_dept"])),
            routing_status=str(ent_row["routing_status"]) if ent_row is not None else str(row["routing_status"]),
            priority_level=str(ent_row["priority_level"]) if ent_row is not None else str(row["priority_level"]),
            priority_score=float(row["priority_score"]),
            priority_breakdown=json.loads(str(row["priority_breakdown_json"] or "{}")),
            ticket_status=str(ent_row["ticket_status"]) if ent_row is not None else str(row["ticket_status"]),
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
            v2_intelligence=v2_intel_obj,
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
    app.include_router(enterprise_router.router)
    app.include_router(saas_router.router)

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
                    raise HTTPException(
                        status_code=status.HTTP_404_NOT_FOUND,
                        detail={"code": "NOT_FOUND", "path": norm},
                    )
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


# Module-level ASGI entrypoint for `uvicorn api.app:app` (Docker / production)
app = create_app()
