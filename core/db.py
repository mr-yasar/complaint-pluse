"""SQLite connection manager, session context manager, and idempotent schema initializer."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from config.settings import DB_PATH, SCHEMA_PATH
from core.guards import assert_read_allowed

EXPECTED_TABLES: tuple[str, ...] = (
    "officers",
    "intake_queue",
    "emails_ingested",
    "model_versions",
    "clusters",
    "complaints",
    "routing_decisions",
    "spike_alerts",
    "sops",
    "reply_drafts",
    "audit_logs",
    "feedback_queue",
    "drift_snapshots",
)


def _resolve_db_path(db_path: Path | str | None) -> Path:
    """Resolve target database path and enforce the locked_test firewall."""
    target = Path(db_path) if db_path is not None else DB_PATH
    return assert_read_allowed(target, allow_locked_test=False)


def get_connection(db_path: Path | str | None = None) -> sqlite3.Connection:
    """Open a SQLite connection with Row factory, WAL mode, and foreign keys enforced."""
    target = _resolve_db_path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    return conn


@contextmanager
def db_session(db_path: Path | str | None = None) -> Iterator[sqlite3.Connection]:
    """Context manager that commits on success, rolls back on error, and closes connection."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def get_schema_counts(db_path: Path | str | None = None) -> dict[str, int]:
    """Return counts of user tables, triggers, and custom indexes in the SQLite database."""
    with db_session(db_path) as conn:
        tables = conn.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
        ).fetchone()[0]
        triggers = conn.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='trigger';"
        ).fetchone()[0]
        indexes = conn.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='index' AND name NOT LIKE 'sqlite_autoindex_%';"
        ).fetchone()[0]
    return {
        "tables": int(tables),
        "triggers": int(triggers),
        "indexes": int(indexes),
    }


def init_database(
    db_path: Path | str | None = None,
    schema_path: Path | None = None,
    reset: bool = False,
) -> Path:
    """Initialize SQLite schema idempotently, optionally resetting existing DB files."""
    target = _resolve_db_path(db_path)
    sql_file = Path(schema_path) if schema_path is not None else SCHEMA_PATH
    if not sql_file.exists():
        raise FileNotFoundError(f"Schema SQL file not found: {sql_file}")

    if reset:
        for candidate in (target, Path(f"{target}-wal"), Path(f"{target}-shm")):
            if candidate.exists():
                candidate.unlink()

    with db_session(target) as conn:
        existing_tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
            ).fetchall()
        }
        if not existing_tables:
            schema_sql = sql_file.read_text(encoding="utf-8")
            conn.executescript(schema_sql)
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA journal_mode = WAL;")
        else:
            missing_tables = [t for t in EXPECTED_TABLES if t not in existing_tables]
            if missing_tables:
                raise RuntimeError(
                    f"Database {target} is partially initialized; missing tables: {missing_tables}"
                )

    return target
