"""v5.0 SaaS Router: Secure SSE (Zero JWT in URL), Dynamic Dept/SOP CRUD, Zero-Retrain ONNX Routing,
Single-Use CSAT & SaaS Analytics KPIs.
"""

from __future__ import annotations

import asyncio
import html
import json
from datetime import datetime, timezone
from typing import Any

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from api.auth import (
    AuthenticatedOfficer,
    get_current_officer,
    require_triage_admin,
    verify_hs256_jwt,
)
from api.csat import (
    CsatReplayError,
    CsatSignatureError,
    CsatValidationError,
    compute_csat_and_mttr_kpis,
    verify_and_consume_csat_token,
)
from api.repositories.sqlite_repo import ensure_saas_sqlite_tables
from api.sse import StreamPrincipal, get_sse_broker, get_stream_ticket_store
from api.state import AppState
from core.embedder import deserialize_vector_blob, serialize_vector_blob

router = APIRouter(tags=["v5-saas"])


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _tenant_from_officer(officer: AuthenticatedOfficer) -> str:
    return str(getattr(officer, "tenant_id", None) or "default")


# =============================================================================
# 1. SECURE SSE (ZERO JWT IN URL QUERY STRING!)
# =============================================================================


@router.post("/api/events/ticket")
@router.post("/api/v1/events/ticket")
async def mint_sse_stream_ticket(
    officer: AuthenticatedOfficer = Depends(get_current_officer),
) -> dict[str, Any]:
    """Mint a 30-second, single-use opaque CSPRNG stream ticket bound to (tenant, user, role, dept)."""
    principal = StreamPrincipal(
        tenant_id=_tenant_from_officer(officer),
        user_id=str(officer.officer_id),
        role=str(officer.role),
        department=str(officer.department) if officer.department else None,
    )
    ticket, ttl = get_stream_ticket_store().mint(principal)
    return {"ticket": ticket, "expires_in_seconds": ttl, "single_use": True}


@router.get("/api/events/stream")
@router.get("/api/v1/events/stream")
async def sse_event_stream(
    request: Request,
    ticket: str | None = Query(default=None),
    token: str | None = Query(default=None),
) -> StreamingResponse:
    """RBAC-scoped SSE stream. Strictly FORBIDS `?token=<jwt>` in URL query strings!"""
    if token is not None or "token" in request.query_params:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"code": "JWT_IN_URL_FORBIDDEN", "message": "JWT in URL query string is forbidden. Use Authorization Bearer or POST /api/events/ticket."},
        )

    principal: StreamPrincipal | None = None
    if ticket:
        principal = get_stream_ticket_store().consume(ticket)
        if principal is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail={"code": "INVALID_STREAM_TICKET", "message": "Stream ticket invalid, expired, or already used."},
            )
    else:
        auth_hdr = request.headers.get("authorization", "")
        if not auth_hdr.lower().startswith("bearer "):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail={"code": "UNAUTHORIZED", "message": "Missing Bearer token or single-use stream ticket."},
            )
        state: AppState = request.app.state.app_state
        raw_jwt = auth_hdr.split(" ", 1)[1].strip()
        try:
            claims = verify_hs256_jwt(raw_jwt, state.settings)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail={"code": "INVALID_TOKEN", "message": str(exc)},
            ) from exc
        if str(claims.get("jti") or "") in state.revoked_jtis:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail={"code": "TOKEN_REVOKED", "message": "Token has been revoked."},
            )
        principal = StreamPrincipal(
            tenant_id=str(claims.get("tid") or "default"),
            user_id=str(claims.get("sub") or ""),
            role=str(claims.get("role") or ""),
            department=str(claims.get("department")) if claims.get("department") else None,
        )

    broker = get_sse_broker()
    sid, queue = broker.subscribe(principal)

    async def _event_gen():
        try:
            yield f": connected tenant={principal.tenant_id}\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    msg = await asyncio.wait_for(queue.get(), timeout=20.0)
                    yield msg
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            broker.unsubscribe(sid)

    return StreamingResponse(
        _event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# =============================================================================
# 2. MULTI-TENANT DYNAMIC DEPARTMENT & SOP CRUD (ZERO-RETRAIN COLD START)
# =============================================================================


class TenantDeptBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    dept_code: str = Field(..., min_length=2, max_length=40, pattern=r"^[A-Z0-9_]+$")
    display_name: str = Field(..., min_length=2, max_length=120)
    description: str = Field(default="", max_length=1000)
    seed_examples: list[str] = Field(default_factory=list, max_length=25)
    sla_minutes: int = Field(default=240, ge=5, le=10080)


class TenantDeptPatchBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    display_name: str | None = Field(default=None, min_length=2, max_length=120)
    description: str | None = Field(default=None, max_length=1000)
    seed_examples: list[str] | None = Field(default=None, max_length=25)
    sla_minutes: int | None = Field(default=None, ge=5, le=10080)


class TenantSopBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    sop_code: str = Field(..., min_length=2, max_length=48)
    dept_code: str = Field(..., min_length=2, max_length=40)
    title: str = Field(..., min_length=3, max_length=180)
    body_text: str = Field(..., min_length=5, max_length=8000)
    sla_minutes: int = Field(default=240, ge=5, le=10080)
    version: str = Field(default="v1.0", max_length=24)


class RoutePreviewBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    text: str = Field(..., min_length=3, max_length=4000)
    tenant_id: str | None = Field(default=None, max_length=64)


def _compute_dept_centroid(embedder: Any, name: str, desc: str, seeds: list[str]) -> bytes | None:
    chunks = [f"{name}. {desc}".strip()] + [str(s).strip() for s in seeds if str(s).strip()]
    chunks = [c for c in chunks if c]
    if not chunks:
        return None
    vecs = np.asarray(embedder.encode(chunks), dtype=np.float32)
    mean_v = np.mean(vecs, axis=0)
    n = float(np.linalg.norm(mean_v))
    if n < 1e-6:
        return None
    return serialize_vector_blob((mean_v / n).astype(np.float32))


@router.get("/api/tenants/departments")
async def list_tenant_departments(
    request: Request,
    admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> dict[str, Any]:
    state: AppState = request.app.state.app_state
    tid = _tenant_from_officer(admin)
    writer = state.pool.get_writer()
    ensure_saas_sqlite_tables(writer)
    rows = writer.execute(
        "SELECT id, tenant_id, dept_code, display_name, description, seed_examples, sla_minutes, approved_tickets, created_at, updated_at FROM tenant_departments WHERE tenant_id = ? ORDER BY dept_code ASC;",
        (tid,),
    ).fetchall()
    items = [
        {**dict(r), "seed_examples": json.loads(str(r["seed_examples"] or "[]"))}
        for r in rows
    ]
    total_approved = sum(int(x["approved_tickets"] or 0) for x in items)
    depts_with_data = sum(1 for x in items if int(x["approved_tickets"] or 0) > 0)
    return {
        "tenant_id": tid,
        "items": items,
        "count": len(items),
        "retrain_ready": bool(total_approved >= 100 and depts_with_data >= 2),
    }


@router.post("/api/tenants/departments", status_code=201)
async def create_tenant_department(
    payload: TenantDeptBody,
    request: Request,
    admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> dict[str, Any]:
    state: AppState = request.app.state.app_state
    tid = _tenant_from_officer(admin)
    writer = state.pool.get_writer()
    ensure_saas_sqlite_tables(writer)
    now_s = _utc_now()
    blob = _compute_dept_centroid(state.engine.embedder, payload.display_name, payload.description, payload.seed_examples)
    try:
        cur = writer.execute(
            """
            INSERT INTO tenant_departments (tenant_id, dept_code, display_name, description, seed_examples, centroid_blob, sla_minutes, approved_tickets, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?);
            """,
            (tid, payload.dept_code, payload.display_name, payload.description, json.dumps(payload.seed_examples), blob, payload.sla_minutes, now_s, now_s),
        )
        writer.commit()
    except Exception as exc:
        raise HTTPException(status_code=409, detail=f"Department '{payload.dept_code}' already exists for tenant.") from exc
    return {
        "id": int(cur.lastrowid),
        "tenant_id": tid,
        "dept_code": payload.dept_code,
        "display_name": payload.display_name,
        "centroid_ready": blob is not None,
    }


@router.patch("/api/tenants/departments/{dept_code}")
async def patch_tenant_department(
    dept_code: str,
    payload: TenantDeptPatchBody,
    request: Request,
    admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> dict[str, Any]:
    state: AppState = request.app.state.app_state
    tid = _tenant_from_officer(admin)
    writer = state.pool.get_writer()
    ensure_saas_sqlite_tables(writer)
    row = writer.execute(
        "SELECT * FROM tenant_departments WHERE tenant_id = ? AND dept_code = ?;",
        (tid, dept_code.upper()),
    ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Department not found.")
    new_name = payload.display_name if payload.display_name is not None else str(row["display_name"])
    new_desc = payload.description if payload.description is not None else str(row["description"])
    new_seeds = payload.seed_examples if payload.seed_examples is not None else json.loads(str(row["seed_examples"] or "[]"))
    new_sla = payload.sla_minutes if payload.sla_minutes is not None else int(row["sla_minutes"])
    blob = _compute_dept_centroid(state.engine.embedder, new_name, new_desc, new_seeds)
    writer.execute(
        """
        UPDATE tenant_departments
        SET display_name = ?, description = ?, seed_examples = ?, centroid_blob = ?, sla_minutes = ?, updated_at = ?
        WHERE tenant_id = ? AND dept_code = ?;
        """,
        (new_name, new_desc, json.dumps(new_seeds), blob, new_sla, _utc_now(), tid, dept_code.upper()),
    )
    writer.commit()
    return {"updated": True, "dept_code": dept_code.upper(), "centroid_ready": blob is not None}


@router.delete("/api/tenants/departments/{dept_code}")
async def delete_tenant_department(
    dept_code: str,
    request: Request,
    admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> dict[str, Any]:
    state: AppState = request.app.state.app_state
    tid = _tenant_from_officer(admin)
    writer = state.pool.get_writer()
    ensure_saas_sqlite_tables(writer)
    cur = writer.execute(
        "DELETE FROM tenant_departments WHERE tenant_id = ? AND dept_code = ?;",
        (tid, dept_code.upper()),
    )
    writer.commit()
    if cur.rowcount == 0:
        raise HTTPException(status_code=404, detail="Department not found.")
    return {"deleted": True, "dept_code": dept_code.upper()}


@router.get("/api/tenants/sops")
async def list_tenant_sops(
    request: Request,
    admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> dict[str, Any]:
    state: AppState = request.app.state.app_state
    tid = _tenant_from_officer(admin)
    writer = state.pool.get_writer()
    ensure_saas_sqlite_tables(writer)
    rows = writer.execute(
        "SELECT id, tenant_id, sop_code, dept_code, title, body_text, sla_minutes, version, created_at, updated_at FROM tenant_sops WHERE tenant_id = ? ORDER BY sop_code ASC;",
        (tid,),
    ).fetchall()
    return {"tenant_id": tid, "items": [dict(r) for r in rows], "count": len(rows)}


@router.post("/api/tenants/sops", status_code=201)
async def create_tenant_sop(
    payload: TenantSopBody,
    request: Request,
    admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> dict[str, Any]:
    state: AppState = request.app.state.app_state
    tid = _tenant_from_officer(admin)
    writer = state.pool.get_writer()
    ensure_saas_sqlite_tables(writer)
    now_s = _utc_now()
    cur = writer.execute(
        """
        INSERT INTO tenant_sops (tenant_id, sop_code, dept_code, title, body_text, sla_minutes, version, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(tenant_id, sop_code) DO UPDATE SET
            dept_code = excluded.dept_code, title = excluded.title, body_text = excluded.body_text,
            sla_minutes = excluded.sla_minutes, version = excluded.version, updated_at = excluded.updated_at;
        """,
        (tid, payload.sop_code, payload.dept_code.upper(), payload.title, payload.body_text, payload.sla_minutes, payload.version, now_s, now_s),
    )
    # Refresh dept centroid incorporating SOP text immediately
    drow = writer.execute(
        "SELECT display_name, description, seed_examples FROM tenant_departments WHERE tenant_id = ? AND dept_code = ?;",
        (tid, payload.dept_code.upper()),
    ).fetchone()
    if drow is not None:
        seeds = json.loads(str(drow["seed_examples"] or "[]")) + [f"{payload.title}. {payload.body_text[:240]}"]
        blob = _compute_dept_centroid(state.engine.embedder, str(drow["display_name"]), str(drow["description"]), seeds)
        writer.execute(
            "UPDATE tenant_departments SET centroid_blob = ?, updated_at = ? WHERE tenant_id = ? AND dept_code = ?;",
            (blob, now_s, tid, payload.dept_code.upper()),
        )
    writer.commit()
    return {"id": int(cur.lastrowid or 0), "sop_code": payload.sop_code, "dept_code": payload.dept_code.upper()}


@router.delete("/api/tenants/sops/{sop_code}")
async def delete_tenant_sop(
    sop_code: str,
    request: Request,
    admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> dict[str, Any]:
    state: AppState = request.app.state.app_state
    tid = _tenant_from_officer(admin)
    writer = state.pool.get_writer()
    ensure_saas_sqlite_tables(writer)
    cur = writer.execute("DELETE FROM tenant_sops WHERE tenant_id = ? AND sop_code = ?;", (tid, sop_code))
    writer.commit()
    if cur.rowcount == 0:
        raise HTTPException(status_code=404, detail="SOP not found.")
    return {"deleted": True, "sop_code": sop_code}


@router.post("/api/tenants/route-preview")
async def preview_dynamic_dept_routing(
    payload: RoutePreviewBody,
    request: Request,
    admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> dict[str, Any]:
    """Instant zero-retrain cold-start routing via ONNX MiniLM centroid cosine similarity S(d)."""
    state: AppState = request.app.state.app_state
    tid = _tenant_from_officer(admin)
    if payload.tenant_id and payload.tenant_id != tid:
        raise HTTPException(status_code=403, detail="Cross-tenant routing preview forbidden.")
    writer = state.pool.get_writer()
    ensure_saas_sqlite_tables(writer)
    rows = writer.execute(
        "SELECT dept_code, display_name, centroid_blob FROM tenant_departments WHERE tenant_id = ? AND centroid_blob IS NOT NULL;",
        (tid,),
    ).fetchall()
    if not rows:
        raise HTTPException(status_code=404, detail="No custom departments with centroids exist for tenant.")
    vec = np.asarray(state.engine.embedder.encode([payload.text])[0], dtype=np.float32)
    vn = float(np.linalg.norm(vec))
    vec = vec / vn if vn > 1e-8 else vec
    scored = []
    for r in rows:
        cent = deserialize_vector_blob(r["centroid_blob"])
        sim = float(np.dot(vec, cent))
        scored.append({"dept_code": str(r["dept_code"]), "display_name": str(r["display_name"]), "cosine_sim": round(sim, 4)})
    scored.sort(key=lambda x: -x["cosine_sim"])
    return {"tenant_id": tid, "routed_dept": scored[0]["dept_code"], "scores": scored}


# =============================================================================
# 3. SINGLE-USE HMAC-SIGNED CSAT & SAAS ANALYTICS KPIs
# =============================================================================


@router.get("/api/csat/respond", response_class=HTMLResponse)
async def respond_csat(
    request: Request,
    token: str = Query(..., min_length=10),
) -> HTMLResponse:
    state: AppState = request.app.state.app_state
    writer = state.pool.get_writer()
    try:
        res = verify_and_consume_csat_token(writer, token)
    except CsatReplayError as exc:
        raise HTTPException(status_code=409, detail={"code": "CSAT_ALREADY_USED", "message": str(exc)}) from exc
    except CsatSignatureError as exc:
        raise HTTPException(status_code=403, detail={"code": "CSAT_INVALID_SIGNATURE", "message": str(exc)}) from exc
    except CsatValidationError as exc:
        raise HTTPException(status_code=400, detail={"code": "CSAT_INVALID_TOKEN", "message": str(exc)}) from exc
    tid_safe = html.escape(str(res["ticket_id"]))
    return HTMLResponse(
        content=(
            "<!doctype html><html><head><meta charset='utf-8'><title>Feedback Recorded</title>"
            "<style>body{font-family:system-ui,sans-serif;background:#F7F8FA;color:#111827;display:grid;place-items:center;min-height:100vh;margin:0}"
            ".card{background:#fff;border:1px solid #E5E7EB;border-radius:12px;padding:32px 40px;max-width:420px;text-align:center}"
            "h1{font-size:18px;margin:0 0 8px;color:#1E3A8A}p{font-size:14px;color:#4B5563;margin:0}</style></head>"
            f"<body><div class='card'><h1>Thank you for rating {tid_safe}</h1>"
            f"<p>Your rating of <strong>{res['rating']}/5</strong> has been securely recorded.</p></div></body></html>"
        ),
        status_code=200,
    )


@router.get("/api/analytics/saas-kpis")
async def get_saas_kpis(
    request: Request,
    admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> dict[str, Any]:
    state: AppState = request.app.state.app_state
    tid = _tenant_from_officer(admin)
    writer = state.pool.get_writer()
    return {"tenant_id": tid, **compute_csat_and_mttr_kpis(writer, tenant_id=tid)}
