"""Constant-time PBKDF2-HMAC-SHA256, strict HS256 JWT, lockout, revocation & hard RBAC (Phase 7, Step 7.1)."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from fastapi import Depends, HTTPException, Request, status

from api.config import APISettings
from core.db_ops import execute_write_with_retry

ROLE_IT_ACCESS: str = "ROLE_IT_ACCESS"
ROLE_NETWORK: str = "ROLE_NETWORK"
ROLE_APPLICATION: str = "ROLE_APPLICATION"
ROLE_SECURITY: str = "ROLE_SECURITY"
ROLE_PAYMENT: str = "ROLE_PAYMENT"
ROLE_NON_IT: str = "ROLE_NON_IT"
ROLE_TRIAGE_ADMIN: str = "ROLE_TRIAGE_ADMIN"

PBKDF2_ITERATIONS: int = 310_000
_PBKDF2_PREFIX: str = "pbkdf2_sha256"


def password_hash_needs_upgrade(stored_hash: str) -> bool:
    try:
        prefix, iter_s, _salt_hex, _dk_hex = str(stored_hash).split("$", 3)
        return prefix != _PBKDF2_PREFIX or int(iter_s) < PBKDF2_ITERATIONS
    except Exception:
        return True

# Seeded Nexora officer definitions (7 accounts: 1 Admin + 6 Native Department Officers)
SEEDED_OFFICERS: tuple[dict[str, Any], ...] = (
    {
        "officer_code": "OFF-ACC-01",
        "username": "acc_officer",
        "password_env": "CP_ACC_OFFICER_PASSWORD",
        "default_password": "Nexora!Access2026",
        "full_name": "IT Access Officer",
        "db_role": "OFFICER",
        "role": ROLE_IT_ACCESS,
        "db_department": "IT_ACCESS",
        "department": "IT_ACCESS",
    },
    {
        "officer_code": "OFF-NET-01",
        "username": "net_officer",
        "password_env": "CP_NET_OFFICER_PASSWORD",
        "default_password": "Nexora!Network2026",
        "full_name": "Network Officer",
        "db_role": "OFFICER",
        "role": ROLE_NETWORK,
        "db_department": "NETWORK",
        "department": "NETWORK",
    },
    {
        "officer_code": "OFF-APP-01",
        "username": "app_officer",
        "password_env": "CP_APP_OFFICER_PASSWORD",
        "default_password": "Nexora!App2026",
        "full_name": "Application Officer",
        "db_role": "OFFICER",
        "role": ROLE_APPLICATION,
        "db_department": "APPLICATION",
        "department": "APPLICATION",
    },
    {
        "officer_code": "OFF-SEC-01",
        "username": "sec_officer",
        "password_env": "CP_SEC_OFFICER_PASSWORD",
        "default_password": "Nexora!Security2026",
        "full_name": "Security Officer",
        "db_role": "OFFICER",
        "role": ROLE_SECURITY,
        "db_department": "SECURITY",
        "department": "SECURITY",
    },
    {
        "officer_code": "OFF-PAY-01",
        "username": "pay_officer",
        "password_env": "CP_PAY_OFFICER_PASSWORD",
        "default_password": "Nexora!Payment2026",
        "full_name": "Payment Officer",
        "db_role": "OFFICER",
        "role": ROLE_PAYMENT,
        "db_department": "PAYMENT",
        "department": "PAYMENT",
    },
    {
        "officer_code": "OFF-NIT-01",
        "username": "nonit_officer",
        "password_env": "CP_NONIT_OFFICER_PASSWORD",
        "default_password": "Nexora!NonIT2026",
        "full_name": "Non-IT Officer",
        "db_role": "OFFICER",
        "role": ROLE_NON_IT,
        "db_department": "NON_IT",
        "department": "NON_IT",
    },
    {
        "officer_code": "OFF-ADM-01",
        "username": "triage_admin",
        "password_env": "CP_TRIAGE_ADMIN_PASSWORD",
        "default_password": "Nexora!Admin2026",
        "full_name": "System Admin",
        "db_role": "ADMIN",
        "role": ROLE_TRIAGE_ADMIN,
        "db_department": "ALL",
        "department": None,
    },
)

OFFICER_BY_USERNAME: dict[str, dict[str, Any]] = {o["username"]: o for o in SEEDED_OFFICERS}


@dataclass(frozen=True)
class AuthenticatedOfficer:
    officer_id: str
    db_officer_id: int
    username: str
    full_name: str
    role: str
    department: str | None
    jti: str
    exp: int


def hash_password_pbkdf2(password: str, iterations: int = PBKDF2_ITERATIONS) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, int(iterations))
    return f"{_PBKDF2_PREFIX}${int(iterations)}${salt.hex()}${dk.hex()}"


def verify_password_pbkdf2(password: str, stored_hash: str) -> bool:
    try:
        prefix, iter_s, salt_hex, dk_hex = str(stored_hash).split("$", 3)
        if prefix != _PBKDF2_PREFIX:
            return False
        iters = int(iter_s)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(dk_hex)
    except (ValueError, TypeError):
        return False
    actual = hashlib.pbkdf2_hmac("sha256", str(password).encode("utf-8"), salt, iters)
    return hmac.compare_digest(actual, expected)


# Precomputed once at import for constant-time anti-enumeration login on unknown usernames
DUMMY_PASSWORD_HASH: str = hash_password_pbkdf2(secrets.token_hex(24))


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _b64url_decode(segment: str) -> bytes:
    if not isinstance(segment, str) or not segment:
        raise ValueError("Empty JWT segment.")
    pad = "=" * ((4 - (len(segment) % 4)) % 4)
    return base64.urlsafe_b64decode((segment + pad).encode("ascii"))


def create_hs256_jwt(
    *,
    officer: dict[str, Any],
    db_officer_id: int,
    settings: APISettings,
    jti: str | None = None,
    now_ts: int | None = None,
) -> tuple[str, str, int]:
    now = int(time.time()) if now_ts is None else int(now_ts)
    exp = now + int(settings.jwt_ttl_minutes) * 60
    token_jti = str(uuid.uuid4()) if jti is None else str(jti)
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "iss": settings.jwt_issuer,
        "aud": settings.jwt_audience,
        "sub": str(officer["username"]),
        "officer_id": str(officer["officer_code"]),
        "db_officer_id": int(db_officer_id),
        "full_name": str(officer["full_name"]),
        "role": str(officer["role"]),
        "department": officer["department"],
        "jti": token_jti,
        "iat": now,
        "nbf": now,
        "exp": exp,
    }
    h_b64 = _b64url_encode(json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    p_b64 = _b64url_encode(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{h_b64}.{p_b64}".encode("ascii")
    sig = hmac.new(settings.jwt_secret_key.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{h_b64}.{p_b64}.{_b64url_encode(sig)}", token_jti, exp


def verify_hs256_jwt(
    token: str,
    settings: APISettings,
    *,
    now_ts: int | None = None,
) -> dict[str, Any]:
    if not isinstance(token, str) or token.count(".") != 2:
        raise ValueError("Malformed JWT structure.")
    h_b64, p_b64, s_b64 = token.split(".")
    try:
        header = json.loads(_b64url_decode(h_b64).decode("utf-8"))
        payload = json.loads(_b64url_decode(p_b64).decode("utf-8"))
        actual_sig = _b64url_decode(s_b64)
    except Exception as exc:
        raise ValueError("Malformed JWT encoding.") from exc

    if not isinstance(header, dict) or header.get("alg") != "HS256" or header.get("typ") != "JWT":
        raise ValueError("Invalid JWT header algorithm or type.")

    signing_input = f"{h_b64}.{p_b64}".encode("ascii")
    expected_sig = hmac.new(settings.jwt_secret_key.encode("utf-8"), signing_input, hashlib.sha256).digest()
    if not hmac.compare_digest(actual_sig, expected_sig):
        raise ValueError("Invalid JWT signature.")

    if not isinstance(payload, dict):
        raise ValueError("Invalid JWT payload.")
    required = ("iss", "aud", "sub", "jti", "role", "iat", "nbf", "exp", "officer_id", "db_officer_id")
    if any(k not in payload for k in required):
        raise ValueError("JWT missing required claims.")
    if payload["iss"] != settings.jwt_issuer:
        raise ValueError("Invalid JWT issuer.")
    if payload["aud"] != settings.jwt_audience:
        raise ValueError("Invalid JWT audience.")

    now = int(time.time()) if now_ts is None else int(now_ts)
    skew = int(settings.jwt_clock_skew_seconds)
    iat = int(payload["iat"])
    nbf = int(payload["nbf"])
    exp = int(payload["exp"])
    if iat > now + 30:
        raise ValueError("JWT iat is in the future.")
    if now + skew < nbf:
        raise ValueError("JWT not yet valid.")
    if now - skew >= exp:
        raise ValueError("JWT expired.")
    return payload


class LoginAttemptTracker:
    """Thread-safe per-username brute-force lockout guard with bounded TTL eviction."""

    def __init__(self, max_failures: int = 5, lockout_seconds: int = 300, max_tracked_keys: int = 4096) -> None:
        self.max_failures: int = int(max_failures)
        self.lockout_seconds: int = int(lockout_seconds)
        self.max_tracked_keys: int = max(16, int(max_tracked_keys))
        self._lock = threading.Lock()
        self._failures: dict[str, int] = {}
        self._locked_until: dict[str, float] = {}
        self._last_seen: dict[str, float] = {}

    def _prune_unlocked(self, now: float) -> None:
        cutoff = now - float(max(self.lockout_seconds, 60))
        expired_locks = [k for k, u in self._locked_until.items() if now >= u]
        for k in expired_locks:
            self._locked_until.pop(k, None)
            self._failures.pop(k, None)
            self._last_seen.pop(k, None)
        stale_keys = [k for k, ts in self._last_seen.items() if ts <= cutoff and k not in self._locked_until]
        for k in stale_keys:
            self._failures.pop(k, None)
            self._last_seen.pop(k, None)
        if len(self._last_seen) > self.max_tracked_keys:
            overflow = len(self._last_seen) - self.max_tracked_keys
            oldest = sorted(self._last_seen.items(), key=lambda kv: kv[1])[:overflow]
            for k, _ in oldest:
                self._failures.pop(k, None)
                self._locked_until.pop(k, None)
                self._last_seen.pop(k, None)

    def check_locked(self, username: str) -> tuple[bool, int]:
        key = str(username).strip().lower()
        now = time.monotonic()
        with self._lock:
            self._prune_unlocked(now)
            until = self._locked_until.get(key)
            if until is None:
                return False, 0
            if now >= until:
                self._locked_until.pop(key, None)
                self._failures.pop(key, None)
                self._last_seen.pop(key, None)
                return False, 0
            return True, max(1, int(until - now) + 1)

    def record_failure(self, username: str) -> tuple[bool, int]:
        key = str(username).strip().lower()
        now = time.monotonic()
        with self._lock:
            self._prune_unlocked(now)
            cnt = self._failures.get(key, 0) + 1
            self._failures[key] = cnt
            self._last_seen[key] = now
            self._prune_unlocked(now)
            if cnt >= self.max_failures:
                until = now + float(self.lockout_seconds)
                self._locked_until[key] = until
                return True, self.lockout_seconds
            return False, 0

    def record_success(self, username: str) -> None:
        key = str(username).strip().lower()
        with self._lock:
            self._failures.pop(key, None)
            self._locked_until.pop(key, None)
            self._last_seen.pop(key, None)


def revoke_token_in_sqlite(
    conn: sqlite3.Connection,
    *,
    jti: str,
    officer_id: str,
    expires_at: int,
) -> None:
    now_s = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    execute_write_with_retry(
        conn,
        lambda c: c.execute(
            """
            INSERT OR REPLACE INTO revoked_tokens (jti, officer_id, revoked_at, expires_at)
            VALUES (?, ?, ?, ?);
            """,
            (str(jti), str(officer_id), now_s, int(expires_at)),
        ),
    )


def get_current_officer(request: Request) -> AuthenticatedOfficer:
    state = request.app.state.app_state
    # Reject JWTs passed via URL query string (OWASP ASVS V3.5.3)
    if request.query_params.get("token") or request.query_params.get("access_token"):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Query-string tokens are forbidden; use Authorization Bearer header.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    auth_header = request.headers.get("Authorization", "")
    if not auth_header.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    raw_token = auth_header[7:].strip()
    try:
        claims = verify_hs256_jwt(raw_token, state.settings)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    jti = str(claims["jti"])
    if state.is_jti_revoked(jti):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token has been revoked.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # Check 30-min idle timeout & refresh last_activity_at inside SQLite active_sessions
    try:
        from api.security import check_and_touch_session

        idle_sec = int(getattr(state.settings, "idle_timeout_minutes", 30)) * 60
        sess_ok, sess_reason = execute_write_with_retry(
            state.pool.get_writer(),
            lambda c: check_and_touch_session(c, jti=jti, idle_timeout_seconds=idle_sec),
            config=state.ops_config,
            tracker=state.retry_tracker,
        )
        if not sess_ok:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail={"code": sess_reason, "message": "Session expired due to inactivity. Please sign in again."},
                headers={"WWW-Authenticate": "Bearer"},
            )
    except HTTPException:
        raise
    except Exception:
        pass

    return AuthenticatedOfficer(
        officer_id=str(claims["officer_id"]),
        db_officer_id=int(claims["db_officer_id"]),
        username=str(claims["sub"]),
        full_name=str(claims.get("full_name", claims["sub"])),
        role=str(claims["role"]),
        department=None if claims.get("department") is None else str(claims["department"]),
        jti=jti,
        exp=int(claims["exp"]),
    )


def require_triage_admin(
    officer: AuthenticatedOfficer = Depends(get_current_officer),
    request: Request = None,  # type: ignore[assignment]
) -> AuthenticatedOfficer:
    if officer.role != ROLE_TRIAGE_ADMIN:
        if request is not None:
            state = request.app.state.app_state
            rid = getattr(request.state, "request_id", None)
            state.record_security_audit(
                action_type="RBAC_FORBIDDEN_ACCESS",
                officer_id=officer.officer_id,
                db_officer_id=officer.db_officer_id,
                complaint_id=None,
                reason=f"admin_route_denied:{request.url.path}",
                request_id=rid,
            )
            if hasattr(state, "record_enterprise_rbac_block"):
                state.record_enterprise_rbac_block(
                    actor_name=officer.full_name,
                    actor_role=officer.role,
                    target_id=request.url.path,
                    target_dept="ADMIN",
                    reason=f"{officer.full_name} blocked from restricted route {request.url.path}",
                )
            state.logger.warning(
                "rbac_forbidden_admin",
                officer_id=officer.officer_id,
                role=officer.role,
                path=request.url.path,
            )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied: administrator privilege required.",
        )
    return officer


def enforce_department_access(
    officer: AuthenticatedOfficer,
    target_department: str,
    state: Any,
    request_id: str | None = None,
    *,
    complaint_id: int | None = None,
    resource_ref: str | None = None,
) -> None:
    if officer.role == ROLE_TRIAGE_ADMIN:
        return
    if target_department != officer.department:
        reason = f"cross_dept_denied:{officer.department}->target:{resource_ref or target_department}"
        state.record_security_audit(
            action_type="RBAC_FORBIDDEN_ACCESS",
            officer_id=officer.officer_id,
            db_officer_id=officer.db_officer_id,
            complaint_id=complaint_id,
            old_value=officer.department,
            new_value=target_department,
            reason=reason,
            request_id=request_id,
        )
        if hasattr(state, "record_enterprise_rbac_block"):
            state.record_enterprise_rbac_block(
                actor_name=officer.full_name,
                actor_role=officer.role,
                target_id=f"#CP-{complaint_id:03d}" if complaint_id is not None else (resource_ref or target_department),
                target_dept=target_department,
                reason=f"{officer.full_name} blocked from cross-department access ({officer.department} -> {target_department})",
            )
        state.logger.warning(
            "rbac_forbidden_cross_dept",
            officer_id=officer.officer_id,
            officer_dept=officer.department,
            target_dept=target_department,
            complaint_id=complaint_id,
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied: cross-department access is prohibited.",
        )
