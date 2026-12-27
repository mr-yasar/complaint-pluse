"""v5.0 SaaS — Secure Real-Time Push (SSE) with ZERO JWT in URLs.

Security Invariants:
  - Strictly forbids `?token=<jwt>` in URL query strings (rejected with HTTP 401).
  - Supports either Authorization: Bearer <jwt> (fetch ReadableStream) OR a 30-second,
    single-use, opaque CSPRNG stream ticket minted via authenticated `POST /api/events/ticket`.
  - RBAC-scoped event delivery filtered by (tenant_id, role, department).
  - Emits `: keepalive\n\n` every 20 seconds with X-Accel-Buffering: no.
"""

from __future__ import annotations

import asyncio
import json
import secrets
import threading
import time
from dataclasses import dataclass
from typing import Any

ADMIN_ROLE = "ROLE_TRIAGE_ADMIN"


@dataclass(frozen=True)
class StreamPrincipal:
    tenant_id: str
    user_id: str
    role: str
    department: str | None


class StreamTicketStore:
    """Thread-safe 30-second, single-use opaque CSPRNG stream ticket registry."""

    def __init__(self, ttl_seconds: float = 30.0) -> None:
        self.ttl_seconds = float(ttl_seconds)
        self._lock = threading.Lock()
        self._tickets: dict[str, tuple[float, StreamPrincipal]] = {}

    def _prune_unlocked(self, now: float) -> None:
        expired = [k for k, (exp, _) in self._tickets.items() if exp <= now]
        for k in expired:
            self._tickets.pop(k, None)

    def mint(self, principal: StreamPrincipal) -> tuple[str, int]:
        now = time.monotonic()
        ticket = "st_" + secrets.token_urlsafe(32)
        with self._lock:
            self._prune_unlocked(now)
            self._tickets[ticket] = (now + self.ttl_seconds, principal)
        return ticket, int(self.ttl_seconds)

    def consume(self, ticket: str) -> StreamPrincipal | None:
        """Atomically validate & delete ticket (single-use; replay returns None!)."""
        tok = str(ticket or "").strip()
        if not tok or not tok.startswith("st_"):
            return None
        now = time.monotonic()
        with self._lock:
            self._prune_unlocked(now)
            entry = self._tickets.pop(tok, None)
            if entry is None:
                return None
            exp, principal = entry
            return principal if exp > now else None


class SseBroker:
    """In-memory multi-tenant RBAC-filtered SSE broadcast broker."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subs: dict[int, tuple[StreamPrincipal, asyncio.Queue[str], asyncio.AbstractEventLoop]] = {}
        self._next_id = 1

    def subscribe(self, principal: StreamPrincipal) -> tuple[int, asyncio.Queue[str]]:
        q: asyncio.Queue[str] = asyncio.Queue(maxsize=128)
        loop = asyncio.get_running_loop()
        with self._lock:
            sid = self._next_id
            self._next_id += 1
            self._subs[sid] = (principal, q, loop)
        return sid, q

    def unsubscribe(self, sid: int) -> None:
        with self._lock:
            self._subs.pop(sid, None)

    @staticmethod
    def _is_permitted(sub: StreamPrincipal, *, tenant_id: str, department: str | None, event_type: str) -> bool:
        if sub.tenant_id != tenant_id:
            return False
        if sub.role == ADMIN_ROLE:
            return True
        if event_type == "outage.emerging":
            return False
        if department and sub.department and str(sub.department).upper() != str(department).upper():
            return False
        return True

    def publish(
        self,
        *,
        event_type: str,
        tenant_id: str,
        payload: dict[str, Any],
        department: str | None = None,
        trace_id: str | None = None,
    ) -> int:
        envelope = {
            "event": event_type,
            "tenant_id": tenant_id,
            "department": department,
            "trace_id": trace_id or "",
            "data": payload,
        }
        frame = f"event: {event_type}\ndata: {json.dumps(envelope, ensure_ascii=False)}\n\n"
        delivered = 0
        with self._lock:
            subs = list(self._subs.values())
        for principal, q, loop in subs:
            if not self._is_permitted(principal, tenant_id=tenant_id, department=department, event_type=event_type):
                continue

            def _put(queue: asyncio.Queue[str] = q, msg: str = frame) -> None:
                if not queue.full():
                    queue.put_nowait(msg)

            try:
                loop.call_soon_threadsafe(_put)
                delivered += 1
            except RuntimeError:
                pass
        return delivered


_GLOBAL_TICKETS = StreamTicketStore(ttl_seconds=30.0)
_GLOBAL_BROKER = SseBroker()


def get_stream_ticket_store() -> StreamTicketStore:
    return _GLOBAL_TICKETS


def get_sse_broker() -> SseBroker:
    return _GLOBAL_BROKER
