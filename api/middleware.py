"""OWASP AppSec ASGI middleware, sliding-window rate limiter & scrubbed exception handlers (Phase 7, Step 7.1)."""

from __future__ import annotations

import json
import re
import threading
import time
import urllib.parse
import uuid
from collections import deque
from typing import Any

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from api.config import APISettings
from api.resilience import runtime_metrics
from api.security import check_mass_assignment, extract_real_client_ip, validate_json_structure
from core.observability import correlation_context, scrub_pii_recursive

_SAFE_REQ_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")

_COMMON_SECURITY_HEADERS: tuple[tuple[bytes, bytes], ...] = (
    (b"x-content-type-options", b"nosniff"),
    (b"x-frame-options", b"DENY"),
    (b"referrer-policy", b"no-referrer"),
    (b"cross-origin-opener-policy", b"same-origin"),
    (b"cross-origin-resource-policy", b"same-origin"),
    (b"permissions-policy", b"camera=(), microphone=(), geolocation=(), payment=(), usb=()"),
    (b"server", b"nexora-gateway"),
)

API_SECURITY_HEADERS: tuple[tuple[bytes, bytes], ...] = (
    *_COMMON_SECURITY_HEADERS,
    (b"cache-control", b"no-store, no-cache, must-revalidate, max-age=0"),
    (b"pragma", b"no-cache"),
    (
        b"content-security-policy",
        b"default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
        b"img-src 'self' data: blob:; font-src 'self' data:; connect-src 'self'; "
        b"object-src 'none'; base-uri 'self'; frame-ancestors 'none'; form-action 'self'",
    ),
)

SPA_HTML_SECURITY_HEADERS: tuple[tuple[bytes, bytes], ...] = (
    *_COMMON_SECURITY_HEADERS,
    (b"cache-control", b"no-store"),
    (
        b"content-security-policy",
        b"default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
        b"img-src 'self' data: blob:; font-src 'self' data:; connect-src 'self'; "
        b"object-src 'none'; base-uri 'self'; frame-ancestors 'none'; form-action 'self'",
    ),
)

SPA_ASSET_SECURITY_HEADERS: tuple[tuple[bytes, bytes], ...] = (
    *_COMMON_SECURITY_HEADERS,
    (b"cache-control", b"public, max-age=31536000, immutable"),
)

_MASS_ASSIGN_PROTECTED_PREFIXES: tuple[str, ...] = (
    "/api/auth/login",
    "/api/v1/auth/login",
    "/api/intake",
    "/api/v1/intake",
    "/api/tickets/",
    "/api/v1/tickets/",
)

# Backward-compatible export for existing tests/callers expecting OWASP_SECURITY_HEADERS
OWASP_SECURITY_HEADERS: tuple[tuple[bytes, bytes], ...] = API_SECURITY_HEADERS


def _extract_hostname(host_header: str) -> str:
    h = host_header.strip().lower()
    if not h:
        return ""
    if any(ch in h for ch in ("/", "\\", "@", " ", "\r", "\n", "\x00")):
        return ""
    if h.startswith("["):
        end_idx = h.find("]")
        if end_idx == -1:
            return ""
        return h[1:end_idx]
    if h.count(":") > 1:
        return ""
    return h.split(":", 1)[0].strip()


def _has_traversal_token(raw_path: str) -> bool:
    cur = raw_path
    for _ in range(5):
        low = cur.lower()
        if ".." in cur or "\\" in cur or "\x00" in cur or "%00" in low or ":" in cur:
            return True
        nxt = urllib.parse.unquote(cur)
        if nxt == cur:
            break
        cur = nxt
    return False


def _select_header_profile(path: str) -> tuple[tuple[bytes, bytes], ...]:
    if path.startswith("/api/") or path in ("/api", "/health", "/ready", "/metrics", "/openapi.json"):
        return API_SECURITY_HEADERS
    if path.startswith("/assets/"):
        return SPA_ASSET_SECURITY_HEADERS
    return SPA_HTML_SECURITY_HEADERS


class SlidingWindowRateLimiter:
    """Thread-safe per-client sliding-window rate limiter with bounded TTL eviction."""

    def __init__(self, max_requests: int = 120, window_seconds: int = 60, max_tracked_clients: int = 4096) -> None:
        self.max_requests: int = int(max_requests)
        self.window_seconds: float = float(window_seconds)
        self.max_tracked_clients: int = max(16, int(max_tracked_clients))
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}

    def _prune_unlocked(self, cutoff: float) -> None:
        stale = [k for k, dq in self._buckets.items() if not dq or dq[-1] <= cutoff]
        for k in stale:
            self._buckets.pop(k, None)
        if len(self._buckets) > self.max_tracked_clients:
            overflow = len(self._buckets) - self.max_tracked_clients
            oldest = sorted(
                self._buckets.items(),
                key=lambda kv: kv[1][-1] if kv[1] else 0.0,
            )[:overflow]
            for k, _ in oldest:
                self._buckets.pop(k, None)

    def allow(self, client_key: str) -> tuple[bool, int, int]:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            if len(self._buckets) >= self.max_tracked_clients or client_key not in self._buckets:
                self._prune_unlocked(cutoff)
            dq = self._buckets.get(client_key)
            if dq is None:
                dq = deque()
                self._buckets[client_key] = dq
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= self.max_requests:
                retry_after = max(1, int(self.window_seconds - (now - dq[0])) + 1)
                return False, 0, retry_after
            dq.append(now)
            if len(self._buckets) > self.max_tracked_clients:
                self._prune_unlocked(cutoff)
            remaining = max(0, self.max_requests - len(dq))
            return True, remaining, 0


def _error_json(status_code: int, error_code: str, message: str, request_id: str, extra_headers: dict[str, str] | None = None) -> JSONResponse:
    body = scrub_pii_recursive(
        {
            "code": str(error_code),
            "error_code": str(error_code),
            "message": str(message),
            "request_id": str(request_id),
        }
    )
    headers = dict(extra_headers or {})
    headers["X-Request-ID"] = str(request_id)
    for k, v in OWASP_SECURITY_HEADERS:
        headers[k.decode("ascii")] = v.decode("ascii")
    return JSONResponse(status_code=int(status_code), content=body, headers=headers)


class AppSecASGIMiddleware:
    """Pure ASGI defense-in-depth middleware: host allowlist, traversal guard, request-ID, drain, 415, streaming 413, 429 & split OWASP headers."""

    def __init__(self, app: Any, settings: APISettings, rate_limiter: SlidingWindowRateLimiter) -> None:
        self.app = app
        self.settings = settings
        self.rate_limiter = rate_limiter
        self.bridge_rate_limiter = SlidingWindowRateLimiter(
            max(360, int(settings.rate_limit_requests) * 2),
            int(settings.rate_limit_window_seconds),
        )
        self._allowed_hosts: frozenset[str] = frozenset(settings.allowed_hosts)
        self._allow_any_host: bool = "*" in self._allowed_hosts

    async def _send_json_error(
        self,
        send: Any,
        status_code: int,
        error_code: str,
        message: str,
        request_id: str,
        extra_headers: list[tuple[bytes, bytes]] | None = None,
    ) -> None:
        payload = json.dumps(
            scrub_pii_recursive(
                {"code": error_code, "error_code": error_code, "message": message, "request_id": request_id}
            ),
            separators=(",", ":"),
        ).encode("utf-8")
        headers: list[tuple[bytes, bytes]] = [
            (b"content-type", b"application/json"),
            (b"x-request-id", request_id.encode("ascii", errors="ignore")),
            (b"x-correlation-id", request_id.encode("ascii", errors="ignore")),
            *API_SECURITY_HEADERS,
            *(extra_headers or []),
        ]
        await send({"type": "http.response.start", "status": status_code, "headers": headers})
        await send({"type": "http.response.body", "body": payload})

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        t0 = time.perf_counter()
        raw_header_list = list(scope.get("headers", []))
        raw_headers = {k.lower(): v.decode("latin-1") for k, v in raw_header_list}
        inbound_rid = (raw_headers.get(b"x-trace-id", "") or raw_headers.get(b"x-request-id", "")).strip()
        request_id = inbound_rid if _SAFE_REQ_ID_RE.match(inbound_rid) else uuid.uuid4().hex[:16]
        scope.setdefault("state", {})["request_id"] = request_id
        scope["state"]["trace_id"] = request_id

        auth_header_count = sum(1 for k, _ in raw_header_list if k.lower() == b"authorization")
        if auth_header_count > 1:
            await self._send_json_error(
                send,
                status.HTTP_400_BAD_REQUEST,
                "DUPLICATE_AUTH_HEADER",
                "Multiple Authorization headers are forbidden.",
                request_id,
            )
            return

        method = str(scope.get("method", "GET")).upper()
        path = str(scope.get("path", "/"))
        raw_path_bytes = scope.get("raw_path")
        raw_path = raw_path_bytes.decode("latin-1", errors="ignore") if isinstance(raw_path_bytes, (bytes, bytearray)) else path
        raw_path_only = raw_path.split("?", 1)[0]

        # 0. Strict Trusted-Host validation (blocks Host header injection, OWASP WSTG-INPV-17)
        if not self._allow_any_host:
            host_val = _extract_hostname(raw_headers.get(b"host", ""))
            if not host_val or host_val not in self._allowed_hosts:
                await self._send_json_error(
                    send,
                    status.HTTP_400_BAD_REQUEST,
                    "INVALID_HOST_HEADER",
                    "Invalid Host header.",
                    request_id,
                )
                return

        # 0b. Block raw/double-encoded path traversal, null bytes, backslashes, and drive colons early
        if _has_traversal_token(raw_path_only) or _has_traversal_token(path):
            await self._send_json_error(
                send,
                status.HTTP_404_NOT_FOUND,
                "NOT_FOUND",
                "Resource not found.",
                request_id,
            )
            return

        app_obj = scope.get("app")
        app_state = getattr(getattr(app_obj, "state", None), "app_state", None) if app_obj is not None else None

        # 1. Graceful Shutdown Drain Guard (keep /health alive for orchestrators)
        if app_state is not None and app_state.is_draining and path != "/health":
            await self._send_json_error(
                send,
                status.HTTP_503_SERVICE_UNAVAILABLE,
                "SERVICE_DRAINING",
                "Service is draining for shutdown. Please retry shortly.",
                request_id,
                [(b"retry-after", b"5")],
            )
            return

        # 2. Real-IP sliding-window rate limiting (skip /health liveness; higher budget for signed bridge intake;
        # allow verified ROLE_TRIAGE_ADMIN JWT on /reset-clean-starter so post-burst maintenance resets never self-throttle)
        rl_remaining: int | None = None
        is_verified_admin_reset = False
        if path in ("/api/ingestion/reset-clean-starter", "/api/v1/ingestion/reset-clean-starter"):
            auth_hdr = raw_headers.get(b"authorization", "").strip()
            if auth_hdr.lower().startswith("bearer "):
                try:
                    from api.auth import ROLE_TRIAGE_ADMIN, verify_hs256_jwt

                    claims = verify_hs256_jwt(auth_hdr[7:].strip(), self.settings)
                    is_verified_admin_reset = claims.get("role") == ROLE_TRIAGE_ADMIN
                except Exception:
                    is_verified_admin_reset = False
        if (
            self.settings.enable_rate_limit
            and not path.startswith("/health")
            and not path.startswith("/api/health")
            and not is_verified_admin_reset
        ):
            peer_ip = str((scope.get("client") or ("local", 0))[0])
            hdr_str_map = {k.decode("latin-1"): v for k, v in raw_headers.items()}
            real_ip = extract_real_client_ip(peer_ip, hdr_str_map)
            is_bridge_signed = bool(
                raw_headers.get(b"x-bridge-signature") or raw_headers.get(b"x-nexora-signature")
            )
            limiter = self.bridge_rate_limiter if is_bridge_signed else self.rate_limiter
            allowed, rem, retry_after = limiter.allow(f"{'bridge' if is_bridge_signed else 'ip'}:{real_ip}")
            rl_remaining = rem
            if not allowed:
                await self._send_json_error(
                    send,
                    status.HTTP_429_TOO_MANY_REQUESTS,
                    "RATE_LIMIT_EXCEEDED",
                    "Too many requests. Please slow down.",
                    request_id,
                    [
                        (b"retry-after", str(retry_after).encode("ascii")),
                        (b"x-ratelimit-remaining", b"0"),
                    ],
                )
                return

        # 3. Hard Content-Length check (413)
        cl_raw = raw_headers.get(b"content-length")
        if cl_raw is not None:
            try:
                cl_val = int(cl_raw.strip())
            except ValueError:
                await self._send_json_error(
                    send, status.HTTP_400_BAD_REQUEST, "INVALID_CONTENT_LENGTH", "Invalid Content-Length header.", request_id
                )
                return
            if cl_val > self.settings.max_request_body_bytes:
                await self._send_json_error(
                    send,
                    status.HTTP_413_CONTENT_TOO_LARGE,
                    "PAYLOAD_TOO_LARGE",
                    f"Request body exceeds {self.settings.max_request_body_bytes} byte limit.",
                    request_id,
                )
                return

        # 4. Strict Content-Type CSRF guard for mutating API requests carrying a non-empty body
        # Empty-body POST routes (logout, reset-clean-starter, cache/flush) are explicitly allowed!
        has_body = (cl_raw is not None and cl_raw.strip() not in ("", "0")) or (
            raw_headers.get(b"transfer-encoding", "").strip() != ""
        )
        if method in ("POST", "PUT", "PATCH") and (path.startswith("/api/v1/") or path.startswith("/api/")) and has_body:
            ct = raw_headers.get(b"content-type", "").split(";", 1)[0].strip().lower()
            if ct != "application/json" and not ct.startswith("multipart/form-data"):
                await self._send_json_error(
                    send,
                    status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                    "UNSUPPORTED_MEDIA_TYPE",
                    "Content-Type must be application/json.",
                    request_id,
                )
                return

        # 5. Streaming byte-cap guard (catches chunked/spoofed Content-Length payloads!)
        replay_messages: list[dict[str, Any]] = []
        if method in ("POST", "PUT", "PATCH"):
            total_bytes = 0
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return
                chunk = message.get("body", b"")
                total_bytes += len(chunk)
                if total_bytes > self.settings.max_request_body_bytes:
                    await self._send_json_error(
                        send,
                        status.HTTP_413_CONTENT_TOO_LARGE,
                        "PAYLOAD_TOO_LARGE",
                        f"Streamed request body exceeds {self.settings.max_request_body_bytes} byte limit.",
                        request_id,
                    )
                    return
                replay_messages.append(message)
                if not message.get("more_body", False):
                    break

            # 5b. JSON nesting-depth / array-length DoS bomb guard & mass-assignment firewall
            ct_val = raw_headers.get(b"content-type", "").split(";", 1)[0].strip().lower()
            full_raw = b"".join(m.get("body", b"") for m in replay_messages)
            if ct_val == "application/json" and full_raw.strip():
                try:
                    parsed_json = json.loads(full_raw.decode("utf-8"))
                except Exception:
                    parsed_json = None
                if parsed_json is not None:
                    struct_ok, struct_reason = validate_json_structure(parsed_json, max_depth=12, max_array_len=500)
                    if not struct_ok:
                        await self._send_json_error(
                            send,
                            status.HTTP_400_BAD_REQUEST,
                            "JSON_STRUCTURE_LIMIT",
                            struct_reason,
                            request_id,
                        )
                        return
                    if any(path.startswith(pfx) for pfx in _MASS_ASSIGN_PROTECTED_PREFIXES):
                        bad_key = check_mass_assignment(parsed_json)
                        if bad_key is not None:
                            await self._send_json_error(
                                send,
                                status.HTTP_400_BAD_REQUEST,
                                "MASS_ASSIGNMENT_BLOCKED",
                                f"Forbidden privilege/integrity field '{bad_key}' rejected.",
                                request_id,
                            )
                            return

            msg_idx = 0

            async def _replay_receive() -> dict[str, Any]:
                nonlocal msg_idx
                if msg_idx < len(replay_messages):
                    m = replay_messages[msg_idx]
                    msg_idx += 1
                    return m
                return {"type": "http.request", "body": b"", "more_body": False}

            next_receive = _replay_receive
        else:
            next_receive = receive

        header_profile = _select_header_profile(path)
        captured_status = 500

        async def _wrapped_send(message: dict[str, Any]) -> None:
            nonlocal captured_status
            if message["type"] == "http.response.start":
                captured_status = int(message.get("status", 500))
                # Suppress Server fingerprinting banner on all responses
                hdrs = [(k, v) for k, v in message.get("headers", []) if k.lower() != b"server"]
                existing_keys = {k.lower() for k, _ in hdrs}
                if b"x-request-id" not in existing_keys:
                    hdrs.append((b"x-request-id", request_id.encode("ascii", errors="ignore")))
                if b"x-correlation-id" not in existing_keys:
                    hdrs.append((b"x-correlation-id", request_id.encode("ascii", errors="ignore")))
                if b"x-trace-id" not in existing_keys:
                    hdrs.append((b"x-trace-id", request_id.encode("ascii", errors="ignore")))
                for hk, hv in header_profile:
                    if hk not in existing_keys:
                        hdrs.append((hk, hv))
                if rl_remaining is not None and b"x-ratelimit-remaining" not in existing_keys:
                    hdrs.append((b"x-ratelimit-remaining", str(rl_remaining).encode("ascii")))
                message = {**message, "headers": hdrs}
            await send(message)

        with correlation_context(request_id):
            await self.app(scope, next_receive, _wrapped_send)

        lat_ms = (time.perf_counter() - t0) * 1000.0
        runtime_metrics.record(captured_status, lat_ms)
        if app_state is not None and path != "/health":
            app_state.logger.info(
                "http_access",
                method=method,
                path=path,
                status_code=captured_status,
                latency_ms=round(lat_ms, 3),
            )


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(HTTPException)
    async def _http_exc_handler(request: Request, exc: HTTPException) -> JSONResponse:
        rid = getattr(request.state, "request_id", "unknown")
        hdrs = dict(exc.headers or {})
        code_map = {
            400: "BAD_REQUEST",
            401: "UNAUTHORIZED",
            403: "FORBIDDEN",
            404: "NOT_FOUND",
            409: "CONFLICT",
            413: "PAYLOAD_TOO_LARGE",
            415: "UNSUPPORTED_MEDIA_TYPE",
            423: "ACCOUNT_LOCKED",
            429: "RATE_LIMIT_EXCEEDED",
            503: "SERVICE_UNAVAILABLE",
        }
        return _error_json(
            exc.status_code,
            code_map.get(exc.status_code, f"HTTP_{exc.status_code}"),
            str(exc.detail),
            rid,
            extra_headers=hdrs,
        )

    @app.exception_handler(RequestValidationError)
    async def _val_exc_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        import asyncio
        import os
        import time

        rid = getattr(request.state, "request_id", "unknown")
        # Timing-safe 422 floor pacing on anti-oracle pre-flight endpoints!
        req_path = str(request.url.path or "")
        if req_path.endswith("/bridge/preflight") or req_path.endswith("/bridge/preflight-deflect"):
            try:
                floor_ms = float(os.environ.get("CP_PREFLIGHT_MIN_FLOOR_MS", "25").strip())
            except Exception:
                floor_ms = 25.0
            if floor_ms > 0:
                await asyncio.sleep(floor_ms / 1000.0)
        # Never echo raw rejected input values (could contain PII)
        fields = [
            ".".join(str(p) for p in err.get("loc", []))
            for err in exc.errors()[:5]
        ]
        msg = f"Invalid request payload (fields: {', '.join(fields) or 'body'})."
        return _error_json(status.HTTP_422_UNPROCESSABLE_CONTENT, "VALIDATION_ERROR", msg, rid)

    @app.exception_handler(OverflowError)
    async def _overflow_exc_handler(request: Request, exc: OverflowError) -> JSONResponse:
        rid = getattr(request.state, "request_id", "unknown")
        return _error_json(status.HTTP_400_BAD_REQUEST, "BAD_REQUEST", "Integer parameter out of range.", rid)

    @app.exception_handler(ValueError)
    async def _value_exc_handler(request: Request, exc: ValueError) -> JSONResponse:
        rid = getattr(request.state, "request_id", "unknown")
        return _error_json(status.HTTP_400_BAD_REQUEST, "BAD_REQUEST", "Invalid request parameter.", rid)

    @app.exception_handler(Exception)
    async def _unhandled_exc_handler(request: Request, exc: Exception) -> JSONResponse:
        rid = getattr(request.state, "request_id", "unknown")
        app_state = getattr(request.app.state, "app_state", None)
        if app_state is not None:
            app_state.logger.log_exception("unhandled_api_error", exc, path=request.url.path)
        return _error_json(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            "INTERNAL_ERROR",
            "An internal error occurred.",
            rid,
        )
