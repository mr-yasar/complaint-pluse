"""v5.0 SaaS — HMAC-SHA256 Signed Single-Use 1-Click CSAT Engine.

Security Invariants:
  - Token carries (tid, ticket_id, rating, nonce, exp) signed with HMAC-SHA256.
  - Constant-time hmac.compare_digest signature verification.
  - Atomic single-use consumption via SQLite UNIQUE(nonce) constraint -> HTTP 409 on replay.
  - Tampered signature -> 403; malformed/expired -> 400.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import sqlite3
import time
from datetime import datetime, timezone
from typing import Any

from api.crypto_vault import get_audit_hmac_key
from api.repositories.sqlite_repo import ensure_saas_sqlite_tables


class CsatValidationError(ValueError):
    """Malformed or expired CSAT token (HTTP 400)."""


class CsatSignatureError(PermissionError):
    """Tampered CSAT signature (HTTP 403)."""


class CsatReplayError(RuntimeError):
    """Already-consumed single-use CSAT nonce (HTTP 409)."""


def _b64u_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64u_decode(s: str) -> bytes:
    pad = "=" * (-len(s) % 4)
    return base64.urlsafe_b64decode((s + pad).encode("ascii"))


def _csat_key() -> bytes:
    return hashlib.sha256(get_audit_hmac_key() + b"|csat-v1").digest()


def mint_csat_token(
    *,
    tenant_id: str,
    ticket_id: str,
    rating: int,
    exp_seconds: int = 7 * 86400,
    nonce: str | None = None,
) -> str:
    r_int = int(rating)
    if r_int < 1 or r_int > 5:
        raise ValueError("CSAT rating must be between 1 and 5.")
    payload = {
        "tid": str(tenant_id),
        "ticket_id": str(ticket_id),
        "rating": r_int,
        "nonce": nonce or secrets.token_hex(16),
        "exp": int(time.time()) + max(60, int(exp_seconds)),
    }
    body = _b64u_encode(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    sig = _b64u_encode(hmac.new(_csat_key(), body.encode("ascii"), hashlib.sha256).digest())
    return f"{body}.{sig}"


def build_csat_footer_links(base_url: str, *, tenant_id: str, ticket_id: str) -> dict[int, str]:
    base = base_url.rstrip("/")
    return {
        rating: f"{base}/api/csat/respond?token={mint_csat_token(tenant_id=tenant_id, ticket_id=ticket_id, rating=rating)}"
        for rating in (1, 2, 3, 4, 5)
    }


def verify_and_consume_csat_token(conn: sqlite3.Connection, token: str) -> dict[str, Any]:
    ensure_saas_sqlite_tables(conn)
    raw = str(token or "").strip()
    if "." not in raw:
        raise CsatValidationError("Malformed CSAT token.")
    body, sig = raw.split(".", 1)
    expected_sig = _b64u_encode(hmac.new(_csat_key(), body.encode("ascii"), hashlib.sha256).digest())
    if not hmac.compare_digest(sig, expected_sig):
        raise CsatSignatureError("Invalid CSAT token signature.")
    try:
        data = json.loads(_b64u_decode(body).decode("utf-8"))
    except Exception as exc:
        raise CsatValidationError("Corrupted CSAT token payload.") from exc

    exp = int(data.get("exp") or 0)
    if exp <= int(time.time()):
        raise CsatValidationError("CSAT link has expired.")

    tid = str(data.get("tid") or "")
    ticket_id = str(data.get("ticket_id") or "")
    rating = int(data.get("rating") or 0)
    nonce = str(data.get("nonce") or "")
    if not (tid and ticket_id and nonce and 1 <= rating <= 5):
        raise CsatValidationError("Incomplete CSAT token claims.")

    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    try:
        conn.execute(
            "INSERT INTO csat_responses (tenant_id, ticket_id, rating, nonce, created_at) VALUES (?, ?, ?, ?, ?);",
            (tid, ticket_id, rating, nonce, now_iso),
        )
        conn.commit()
    except sqlite3.IntegrityError as exc:
        raise CsatReplayError("CSAT link has already been used.") from exc

    return {
        "recorded": True,
        "tenant_id": tid,
        "ticket_id": ticket_id,
        "rating": rating,
        "recorded_at": now_iso,
    }


def compute_csat_and_mttr_kpis(conn: sqlite3.Connection, *, tenant_id: str | None = None) -> dict[str, Any]:
    ensure_saas_sqlite_tables(conn)
    if tenant_id:
        rows = conn.execute(
            "SELECT rating FROM csat_responses WHERE tenant_id = ?;", (tenant_id,)
        ).fetchall()
    else:
        rows = conn.execute("SELECT rating FROM csat_responses;").fetchall()
    n = len(rows)
    if n == 0:
        csat_pct = None
        avg_rating = None
    else:
        ratings = [int(r["rating"]) for r in rows]
        csat_pct = round((sum(1 for r in ratings if r >= 4) / n) * 100.0, 2)
        avg_rating = round(sum(ratings) / n, 2)

    # Business-Hours MTTR from resolved tickets when available
    mttr_min: float | None = None
    try:
        from api.sla_calendar import BusinessCalendar, elapsed_business_minutes

        cal = BusinessCalendar()
        res_rows = conn.execute(
            """
            SELECT received_at, resolved_at
            FROM ticket_enterprise_meta
            WHERE is_deleted = 0 AND resolved_at IS NOT NULL AND received_at IS NOT NULL
            LIMIT 200;
            """
        ).fetchall()
        vals = []
        for rr in res_rows:
            try:
                s_dt = datetime.strptime(str(rr["received_at"])[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
                e_dt = datetime.strptime(str(rr["resolved_at"])[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
                vals.append(elapsed_business_minutes(s_dt, e_dt, cal))
            except Exception:
                continue
        if vals:
            mttr_min = round(sum(vals) / len(vals), 2)
    except Exception:
        mttr_min = None

    return {
        "csat_responses": n,
        "csat_pct": csat_pct,
        "avg_rating": avg_rating,
        "business_hours_mttr_minutes": mttr_min,
    }
