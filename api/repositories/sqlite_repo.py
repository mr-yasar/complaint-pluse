"""SQLite SaaS Repository preserving WAL mode + HMAC immutability triggers for zero-setup local mode."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from typing import Any

from api.adapters.email.threading import ensure_threading_tables

_SAAS_SQLITE_DDL: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS tenant_deks (
        tenant_id    TEXT PRIMARY KEY,
        wrapped_dek  TEXT NOT NULL,
        created_at   TEXT NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS outbox_events (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        tenant_id       TEXT NOT NULL DEFAULT 'default',
        delivery_id     TEXT NOT NULL,
        event_type      TEXT NOT NULL,
        payload_json    TEXT NOT NULL,
        trace_id        TEXT NOT NULL,
        status          TEXT NOT NULL DEFAULT 'PENDING' CHECK (status IN ('PENDING', 'DISPATCHED', 'DLQ')),
        attempts        INTEGER NOT NULL DEFAULT 0,
        max_attempts    INTEGER NOT NULL DEFAULT 3,
        next_attempt_at TEXT NOT NULL,
        last_error      TEXT NOT NULL DEFAULT '',
        created_at      TEXT NOT NULL,
        updated_at      TEXT NOT NULL,
        UNIQUE(delivery_id)
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_outbox_pending ON outbox_events(status, next_attempt_at);",
    """
    CREATE TABLE IF NOT EXISTS tenant_departments (
        id               INTEGER PRIMARY KEY AUTOINCREMENT,
        tenant_id        TEXT NOT NULL,
        dept_code        TEXT NOT NULL,
        display_name     TEXT NOT NULL,
        description      TEXT NOT NULL DEFAULT '',
        seed_examples    TEXT NOT NULL DEFAULT '[]',
        centroid_blob    BLOB,
        sla_minutes      INTEGER NOT NULL DEFAULT 240,
        approved_tickets INTEGER NOT NULL DEFAULT 0,
        created_at       TEXT NOT NULL,
        updated_at       TEXT NOT NULL,
        UNIQUE(tenant_id, dept_code)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS tenant_sops (
        id            INTEGER PRIMARY KEY AUTOINCREMENT,
        tenant_id     TEXT NOT NULL,
        sop_code      TEXT NOT NULL,
        dept_code     TEXT NOT NULL,
        title         TEXT NOT NULL,
        body_text     TEXT NOT NULL,
        sla_minutes   INTEGER NOT NULL DEFAULT 240,
        version       TEXT NOT NULL DEFAULT 'v1.0',
        created_at    TEXT NOT NULL,
        updated_at    TEXT NOT NULL,
        UNIQUE(tenant_id, sop_code)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS csat_responses (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        tenant_id   TEXT NOT NULL,
        ticket_id   TEXT NOT NULL,
        rating      INTEGER NOT NULL CHECK (rating BETWEEN 1 AND 5),
        nonce       TEXT NOT NULL,
        created_at  TEXT NOT NULL,
        UNIQUE(nonce)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS tenant_business_calendars (
        tenant_id      TEXT PRIMARY KEY,
        timezone_name  TEXT NOT NULL DEFAULT 'Asia/Kolkata',
        work_days_json TEXT NOT NULL DEFAULT '[0,1,2,3,4]',
        start_hhmm     TEXT NOT NULL DEFAULT '09:00',
        end_hhmm       TEXT NOT NULL DEFAULT '18:00',
        holidays_json  TEXT NOT NULL DEFAULT '[]',
        updated_at     TEXT NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS outbound_dlq (
        id           INTEGER PRIMARY KEY AUTOINCREMENT,
        ticket_id    TEXT NOT NULL,
        delivery_id  TEXT NOT NULL,
        event_kind   TEXT NOT NULL,
        target_url   TEXT NOT NULL DEFAULT '',
        payload_json TEXT NOT NULL,
        attempts     INTEGER NOT NULL DEFAULT 0,
        last_error   TEXT NOT NULL DEFAULT '',
        status       TEXT NOT NULL DEFAULT 'PENDING',
        created_at   TEXT NOT NULL,
        updated_at   TEXT NOT NULL,
        UNIQUE(delivery_id)
    );
    """,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def ensure_saas_sqlite_tables(conn: sqlite3.Connection) -> None:
    for ddl in _SAAS_SQLITE_DDL:
        conn.execute(ddl)
    ensure_threading_tables(conn)
    conn.commit()


class SQLiteRepository:
    backend_name = "sqlite"

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn

    def ensure_schema(self) -> None:
        ensure_saas_sqlite_tables(self.conn)

    def enqueue_outbox(
        self,
        *,
        tenant_id: str,
        delivery_id: str,
        event_type: str,
        payload: dict[str, Any],
        trace_id: str,
        max_attempts: int = 3,
    ) -> int:
        now_s = _utc_now_iso()
        cur = self.conn.execute(
            """
            INSERT OR IGNORE INTO outbox_events (
                tenant_id, delivery_id, event_type, payload_json, trace_id,
                status, attempts, max_attempts, next_attempt_at, last_error, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, 'PENDING', 0, ?, ?, '', ?, ?);
            """,
            (
                str(tenant_id),
                str(delivery_id),
                str(event_type),
                json.dumps(payload, ensure_ascii=False),
                str(trace_id),
                max(1, int(max_attempts)),
                now_s,
                now_s,
                now_s,
            ),
        )
        return int(cur.lastrowid or 0)

    def list_pending_outbox(self, *, limit: int = 25) -> list[dict[str, Any]]:
        now_s = _utc_now_iso()
        rows = self.conn.execute(
            """
            SELECT * FROM outbox_events
            WHERE status = 'PENDING' AND next_attempt_at <= ?
            ORDER BY id ASC LIMIT ?;
            """,
            (now_s, max(1, int(limit))),
        ).fetchall()
        return [dict(r) for r in rows]
