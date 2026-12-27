"""Async Postgres + pgvector Repository with strict SET LOCAL per-transaction RLS isolation.

ANTI-LEAK CONNECTION-POOL RULE:
  Every tenant query MUST execute inside `async with repo.tenant_tx(tenant_id) as conn:` which runs:
      SET LOCAL app.current_tenant_id = :tid
  NEVER session-level `SET` — guarantees pooled asyncpg connections cannot bleed tenant state!
"""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any


class PostgresRepository:
    backend_name = "postgres"

    def __init__(self, dsn: str | None = None) -> None:
        self.dsn = dsn or os.environ.get("CP_POSTGRES_DSN", "")
        self._engine: Any = None

    def _get_engine(self) -> Any:
        if self._engine is None:
            if not self.dsn:
                raise RuntimeError("CP_POSTGRES_DSN is required when CP_DB_BACKEND=postgres.")
            from sqlalchemy.ext.asyncio import create_async_engine

            self._engine = create_async_engine(self.dsn, pool_pre_ping=True, pool_size=10, max_overflow=10)
        return self._engine

    @asynccontextmanager
    async def tenant_tx(self, tenant_id: str) -> AsyncIterator[Any]:
        """Open an atomic transaction scoped strictly with SET LOCAL app.current_tenant_id."""
        tid = str(tenant_id or "").strip()
        if not tid:
            raise ValueError("tenant_id must be non-empty for RLS-scoped Postgres transactions.")
        from sqlalchemy import text

        engine = self._get_engine()
        async with engine.begin() as conn:
            # Strict transaction-scoped RLS variable (NEVER session-level SET!)
            await conn.execute(
                text("SELECT set_config('app.current_tenant_id', :tid, true);"),
                {"tid": tid},
            )
            await conn.execute(text("SET LOCAL app.current_tenant_id = :tid"), {"tid": tid})
            yield conn

    def ensure_schema(self) -> None:
        # Schema managed via Alembic migrations/versions/0001_v5_saas_rls.py
        return None

    def enqueue_outbox(
        self,
        *,
        tenant_id: str,
        delivery_id: str,
        event_type: str,
        payload: dict[str, Any],
        trace_id: str,
    ) -> int:
        # Sync stub is disallowed for async Postgres; callers use enqueue_outbox_async inside tenant_tx.
        raise RuntimeError("Use await repo.enqueue_outbox_async(...) inside tenant_tx for PostgresRepository.")

    async def enqueue_outbox_async(
        self,
        *,
        tenant_id: str,
        delivery_id: str,
        event_type: str,
        payload: dict[str, Any],
        trace_id: str,
        max_attempts: int = 3,
    ) -> None:
        from sqlalchemy import text

        async with self.tenant_tx(tenant_id) as conn:
            await conn.execute(
                text(
                    """
                    INSERT INTO outbox_events (tenant_id, delivery_id, event_type, payload_json, trace_id, status, attempts, max_attempts)
                    VALUES (:tid, :did, :etype, :pjson, :tr, 'PENDING', 0, :ma)
                    ON CONFLICT (delivery_id) DO NOTHING;
                    """
                ),
                {
                    "tid": tenant_id,
                    "did": delivery_id,
                    "etype": event_type,
                    "pjson": json.dumps(payload, ensure_ascii=False),
                    "tr": trace_id,
                    "ma": max(1, int(max_attempts)),
                },
            )

    def list_pending_outbox(self, *, limit: int = 25) -> list[dict[str, Any]]:
        raise RuntimeError("Use await repo.list_pending_outbox_async(...) for PostgresRepository.")

    async def list_pending_outbox_async(self, tenant_id: str, *, limit: int = 25) -> list[dict[str, Any]]:
        from sqlalchemy import text

        async with self.tenant_tx(tenant_id) as conn:
            res = await conn.execute(
                text(
                    """
                    SELECT id, tenant_id, delivery_id, event_type, payload_json, trace_id, status, attempts, max_attempts
                    FROM outbox_events
                    WHERE status = 'PENDING' AND next_attempt_at <= NOW()
                    ORDER BY id ASC LIMIT :lim
                    FOR UPDATE SKIP LOCKED;
                    """
                ),
                {"lim": max(1, int(limit))},
            )
            return [dict(r._mapping) for r in res.fetchall()]
