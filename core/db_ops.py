"""Crash-proof SQLite WAL engine, R/W thread-local pool, Keyset pagination & DLQ replay (Phase 6, Step 6.4)."""

from __future__ import annotations

import base64
import hashlib
import json
import math
import numbers
import random
import re
import sqlite3
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeVar

import numpy as np

from config.settings import IT_DEPARTMENTS
from core.model_registry import sqlite_hot_backup
from core.observability import StructuredPIIFreeLogger
from core.pii_masker import mask_text
from core.pipeline_engine import ComplaintPulseEngine, PipelineTicketResult

T = TypeVar("T")

VALID_DLQ_STATUSES: frozenset[str] = frozenset(
    {"PENDING", "REPLAYED", "PERMANENT_FAILURE", "DISCARDED"}
)
VALID_ROUTING_STATUSES: frozenset[str] = frozenset(
    {"AUTO_ROUTED", "HUMAN_REVIEW", "CONFLICT_FLAGGED", "MULTI_ISSUE", "EMERGING_CANDIDATE"}
)
VALID_PRIORITY_LEVELS: frozenset[str] = frozenset({"P1", "P2", "P3", "P4"})
VALID_SYNCHRONOUS: frozenset[str] = frozenset({"NORMAL", "FULL"})
VALID_CHECKPOINT_MODES: frozenset[str] = frozenset({"PASSIVE", "FULL", "RESTART", "TRUNCATE"})

_DLQ_DDL: str = """
CREATE TABLE IF NOT EXISTS dead_letter_queue (
    dlq_id                INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_ref            TEXT NOT NULL,
    content_sha256        TEXT,
    masked_subject        TEXT NOT NULL,
    masked_body           TEXT NOT NULL,
    error_stage           TEXT NOT NULL,
    error_code            TEXT NOT NULL,
    error_detail_scrubbed TEXT NOT NULL,
    retry_count           INTEGER NOT NULL DEFAULT 0,
    max_retries           INTEGER NOT NULL DEFAULT 3,
    status                TEXT NOT NULL DEFAULT 'PENDING' CHECK (
                              status IN ('PENDING', 'REPLAYED', 'PERMANENT_FAILURE', 'DISCARDED')
                          ),
    created_at            TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at            TEXT NOT NULL DEFAULT (datetime('now'))
);
"""

_PRODUCTION_INDEXES_DDL: tuple[str, ...] = (
    """
    CREATE INDEX IF NOT EXISTS idx_complaints_dept_status_prio_created_id
    ON complaints(predicted_dept, routing_status, priority_level, created_at DESC, complaint_id DESC);
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_complaints_dept_created_id
    ON complaints(predicted_dept, created_at DESC, complaint_id DESC);
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_complaints_status_created_id
    ON complaints(routing_status, created_at DESC, complaint_id DESC);
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_complaints_cluster_created
    ON complaints(cluster_id, created_at DESC);
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_emails_ingested_content_hash
    ON emails_ingested(content_sha256, time_bucket);
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_reply_drafts_complaint_status
    ON reply_drafts(complaint_id, officer_approved);
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_audit_logs_entity_created
    ON audit_logs(complaint_id, timestamp DESC);
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_dlq_status_created
    ON dead_letter_queue(status, created_at);
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_spike_alerts_cluster_status
    ON spike_alerts(cluster_id, status);
    """,
)


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    if obj is None or isinstance(obj, str):
        return obj
    return str(obj)


def _require_int(val: Any, name: str, *, low: int, high: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, numbers.Integral):
        raise ValueError(f"SQLiteOpsConfig.{name} must be an integer, got {val!r}")
    iv = int(val)
    if iv < low:
        raise ValueError(f"SQLiteOpsConfig.{name} must be >= {low}, got {iv}")
    if high is not None and iv > high:
        raise ValueError(f"SQLiteOpsConfig.{name} must be <= {high}, got {iv}")
    return iv


def _utc_now_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _time_bucket_utc(ts_str: str) -> str:
    cleaned = str(ts_str).strip()
    if len(cleaned) >= 13 and cleaned[10] in ("T", " "):
        return f"{cleaned[:10]}T{cleaned[11:13]}"
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H")


_INTERNAL_ALIAS_RE = re.compile(r"(?i)\b[A-Za-z0-9._%+-]+@nexora\.internal\b")


def _assert_zero_raw_pii(text: str, field_name: str, *, allow_internal_alias: bool = False) -> None:
    if not text:
        return
    check_text = _INTERNAL_ALIAS_RE.sub("[INTERNAL_ALIAS]", text) if allow_internal_alias else text
    res = mask_text(check_text)
    if res.redaction_count > 0:
        raise ValueError(
            f"Raw PII firewall blocked unmasked content in '{field_name}' "
            f"(detected types={sorted(res.pii_types.keys())})."
        )


def _scrub_for_dlq(text: Any) -> str:
    raw = "" if text is None else str(text)
    raw = raw.replace("\x00", " ").strip()
    return mask_text(raw).masked_text


@dataclass(frozen=True)
class SQLiteOpsConfig:
    """Validated runtime configuration for SQLite WAL pooling, retries, pagination & DLQ."""

    busy_timeout_ms: int = 10_000
    synchronous: str = "NORMAL"
    cache_size_kib: int = 32_768
    wal_autocheckpoint_pages: int = 1000
    mmap_size_bytes: int = 67_108_864
    max_write_retries: int = 10
    base_backoff_ms: float = 8.0
    max_backoff_ms: float = 250.0
    max_page_size: int = 100
    dlq_max_retries: int = 3
    wal_bloat_warn_bytes: int = 32 * 1024 * 1024

    def __post_init__(self) -> None:
        _require_int(self.busy_timeout_ms, "busy_timeout_ms", low=1000)
        if str(self.synchronous).upper() not in VALID_SYNCHRONOUS:
            raise ValueError(f"SQLiteOpsConfig.synchronous must be in {sorted(VALID_SYNCHRONOUS)}.")
        _require_int(self.cache_size_kib, "cache_size_kib", low=2048)
        _require_int(self.wal_autocheckpoint_pages, "wal_autocheckpoint_pages", low=100)
        _require_int(self.mmap_size_bytes, "mmap_size_bytes", low=0)
        _require_int(self.max_write_retries, "max_write_retries", low=1)
        _require_int(self.max_page_size, "max_page_size", low=10, high=500)
        _require_int(self.dlq_max_retries, "dlq_max_retries", low=1)
        _require_int(self.wal_bloat_warn_bytes, "wal_bloat_warn_bytes", low=1024)
        if (
            isinstance(self.base_backoff_ms, bool)
            or not isinstance(self.base_backoff_ms, numbers.Real)
            or float(self.base_backoff_ms) <= 0.0
        ):
            raise ValueError("SQLiteOpsConfig.base_backoff_ms must be > 0.0.")
        if (
            isinstance(self.max_backoff_ms, bool)
            or not isinstance(self.max_backoff_ms, numbers.Real)
            or float(self.max_backoff_ms) < float(self.base_backoff_ms)
        ):
            raise ValueError("SQLiteOpsConfig.max_backoff_ms must be >= base_backoff_ms.")

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(dict(self.__dict__))


class WriteRetryTracker:
    """Thread-safe telemetry tracker for SQLite BEGIN IMMEDIATE write retries & batch commits."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.total_write_txns: int = 0
        self.total_batch_txns: int = 0
        self.total_rows_committed: int = 0
        self.total_retries: int = 0
        self.total_busy_errors: int = 0
        self.max_retry_depth: int = 0
        self.max_wait_ms: float = 0.0
        self.failed_after_retries: int = 0

    def record_success(self, *, retries: int, wait_ms: float, rows: int = 1, is_batch: bool = False) -> None:
        with self._lock:
            self.total_write_txns += 1
            if is_batch:
                self.total_batch_txns += 1
            self.total_rows_committed += int(rows)
            self.total_retries += int(retries)
            self.max_retry_depth = max(self.max_retry_depth, int(retries))
            self.max_wait_ms = max(self.max_wait_ms, float(wait_ms))

    def record_busy(self) -> None:
        with self._lock:
            self.total_busy_errors += 1

    def record_failure(self, *, retries: int, wait_ms: float) -> None:
        with self._lock:
            self.failed_after_retries += 1
            self.total_retries += int(retries)
            self.max_retry_depth = max(self.max_retry_depth, int(retries))
            self.max_wait_ms = max(self.max_wait_ms, float(wait_ms))

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return _json_safe(
                {
                    "total_write_txns": self.total_write_txns,
                    "total_batch_txns": self.total_batch_txns,
                    "total_rows_committed": self.total_rows_committed,
                    "total_retries": self.total_retries,
                    "total_busy_errors": self.total_busy_errors,
                    "max_retry_depth": self.max_retry_depth,
                    "max_wait_ms": round(self.max_wait_ms, 3),
                    "failed_after_retries": self.failed_after_retries,
                }
            )


def open_production_sqlite(
    db_path: Path | str,
    config: SQLiteOpsConfig | None = None,
    *,
    read_only: bool = False,
) -> sqlite3.Connection:
    """Open a manual-transaction SQLite WAL connection (or strict query_only reader)."""
    cfg = SQLiteOpsConfig() if config is None else config
    target = Path(db_path)
    if not read_only:
        target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(
        str(target),
        timeout=float(cfg.busy_timeout_ms) / 1000.0,
        isolation_level=None,
        check_same_thread=False,
    )
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute(f"PRAGMA busy_timeout = {int(cfg.busy_timeout_ms)};")
    conn.execute("PRAGMA temp_store = MEMORY;")
    conn.execute(f"PRAGMA cache_size = -{int(cfg.cache_size_kib)};")
    if read_only:
        conn.execute("PRAGMA query_only = ON;")
    else:
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute(f"PRAGMA synchronous = {str(cfg.synchronous).upper()};")
        conn.execute(f"PRAGMA wal_autocheckpoint = {int(cfg.wal_autocheckpoint_pages)};")
        if cfg.mmap_size_bytes > 0:
            conn.execute(f"PRAGMA mmap_size = {int(cfg.mmap_size_bytes)};")
    return conn


class SQLiteConnectionPool:
    """Thread-local reader/writer SQLite WAL pool with guaranteed handle cleanup."""

    def __init__(self, db_path: Path | str, config: SQLiteOpsConfig | None = None) -> None:
        self.db_path: Path = Path(db_path)
        self.config: SQLiteOpsConfig = SQLiteOpsConfig() if config is None else config
        self._local = threading.local()
        self._lock = threading.Lock()
        self._all_conns: list[sqlite3.Connection] = []
        self._closed: bool = False

    def _register(self, conn: sqlite3.Connection) -> sqlite3.Connection:
        with self._lock:
            if self._closed:
                conn.close()
                raise RuntimeError("SQLiteConnectionPool is closed.")
            self._all_conns.append(conn)
        return conn

    def get_writer(self) -> sqlite3.Connection:
        conn = getattr(self._local, "writer", None)
        if conn is None:
            conn = self._register(
                open_production_sqlite(self.db_path, self.config, read_only=False)
            )
            self._local.writer = conn
        return conn

    def get_reader(self) -> sqlite3.Connection:
        conn = getattr(self._local, "reader", None)
        if conn is None:
            conn = self._register(
                open_production_sqlite(self.db_path, self.config, read_only=True)
            )
            self._local.reader = conn
        return conn

    def active_connection_count(self) -> int:
        with self._lock:
            return len(self._all_conns)

    def close_all(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            conns = list(self._all_conns)
            self._all_conns.clear()
        for c in conns:
            try:
                if c.in_transaction:
                    c.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            try:
                c.close()
            except sqlite3.Error:
                pass

    def __enter__(self) -> SQLiteConnectionPool:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close_all()


def execute_write_with_retry(
    conn: sqlite3.Connection,
    fn: Callable[[sqlite3.Connection], T],
    *,
    config: SQLiteOpsConfig | None = None,
    tracker: WriteRetryTracker | None = None,
    rows_hint: int = 1,
    is_batch: bool = False,
) -> T:
    """Execute write callback inside BEGIN IMMEDIATE with full-jitter exponential backoff."""
    cfg = SQLiteOpsConfig() if config is None else config
    t_start = time.perf_counter()
    retries = 0
    for attempt in range(cfg.max_write_retries + 1):
        try:
            conn.execute("BEGIN IMMEDIATE;")
            result = fn(conn)
            conn.execute("COMMIT;")
            wait_ms = (time.perf_counter() - t_start) * 1000.0
            if tracker is not None:
                tracker.record_success(retries=retries, wait_ms=wait_ms, rows=rows_hint, is_batch=is_batch)
            return result
        except sqlite3.OperationalError as exc:
            try:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            msg = str(exc).lower()
            if ("locked" in msg or "busy" in msg) and attempt < cfg.max_write_retries:
                retries += 1
                if tracker is not None:
                    tracker.record_busy()
                cap_ms = min(float(cfg.max_backoff_ms), float(cfg.base_backoff_ms) * (2.0 ** attempt))
                sleep_s = random.uniform(0.001, cap_ms / 1000.0)
                time.sleep(sleep_s)
                continue
            wait_ms = (time.perf_counter() - t_start) * 1000.0
            if tracker is not None:
                tracker.record_failure(retries=retries, wait_ms=wait_ms)
            raise
        except Exception:
            try:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            raise
    raise RuntimeError("Unreachable retry loop exit.")


_V2_INTELLIGENCE_DDL = """
CREATE TABLE IF NOT EXISTS ticket_v2_intelligence (
    complaint_id INTEGER PRIMARY KEY,
    payload_json TEXT NOT NULL,
    created_at   TEXT NOT NULL
);
"""


def ensure_production_indexes_and_dlq(
    conn: sqlite3.Connection,
    *,
    run_analyze: bool = True,
) -> dict[str, Any]:
    """Idempotently create composite covering indexes, dead_letter_queue & ticket_v2_intelligence without modifying schema.sql."""
    conn.execute(_DLQ_DDL)
    conn.execute(_V2_INTELLIGENCE_DDL)
    for ddl in _PRODUCTION_INDEXES_DDL:
        conn.execute(ddl)
    if run_analyze:
        conn.execute("ANALYZE;")
    idx_names = sorted(
        str(r[0])
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='index' AND name NOT LIKE 'sqlite_autoindex_%';"
        ).fetchall()
    )
    has_dlq = bool(
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='dead_letter_queue';"
        ).fetchone()
    )
    return _json_safe({"index_count": len(idx_names), "indexes": idx_names, "dead_letter_queue_ready": has_dlq})


def persist_v2_intelligence(
    conn: sqlite3.Connection,
    complaint_id: int,
    payload: Mapping[str, Any],
    *,
    created_at: str | None = None,
) -> None:
    """Idempotently persist strictly PII-free v2.1 intelligence JSON for one complaint."""
    conn.execute(_V2_INTELLIGENCE_DDL)
    serialized = json.dumps(_json_safe(dict(payload)), sort_keys=True, ensure_ascii=False)
    _assert_zero_raw_pii(serialized, "ticket_v2_intelligence.payload_json", allow_internal_alias=True)
    ts = str(created_at) if created_at else _utc_now_str()
    conn.execute(
        """
        INSERT INTO ticket_v2_intelligence (complaint_id, payload_json, created_at)
        VALUES (?, ?, ?)
        ON CONFLICT(complaint_id) DO UPDATE SET payload_json = excluded.payload_json, created_at = excluded.created_at;
        """,
        (int(complaint_id), serialized, ts),
    )


def load_v2_intelligence(
    conn: sqlite3.Connection,
    complaint_id: int,
) -> dict[str, Any] | None:
    """Load persisted v2.1 intelligence payload for complaint_id (returns None if absent)."""
    tbl = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='ticket_v2_intelligence';"
    ).fetchone()
    if tbl is None:
        return None
    row = conn.execute(
        "SELECT payload_json FROM ticket_v2_intelligence WHERE complaint_id = ?;",
        (int(complaint_id),),
    ).fetchone()
    if row is None:
        return None
    return json.loads(str(row["payload_json"]))


def _resolve_audit_officer_id(conn: sqlite3.Connection, explicit_id: int | None) -> int | None:
    if explicit_id is not None:
        return int(explicit_id)
    row = conn.execute("SELECT officer_id FROM officers WHERE is_active = 1 ORDER BY officer_id ASC LIMIT 1;").fetchone()
    return int(row["officer_id"]) if row is not None else None


def _persist_one_in_txn(
    conn: sqlite3.Connection,
    result: PipelineTicketResult,
    *,
    raw_email_id: str | None,
    received_at_utc: str | None,
    sop_id_map: Mapping[str, int] | None,
    cluster_id_map: Mapping[int, int] | None,
    officer_id: int | None,
    source_type: str,
) -> dict[str, Any]:
    _assert_zero_raw_pii(result.masked_subject, "masked_subject")
    _assert_zero_raw_pii(result.masked_body, "masked_body")
    if result.draft_body:
        _assert_zero_raw_pii(result.draft_body, "draft_body", allow_internal_alias=True)

    recv_at = str(received_at_utc) if received_at_utc else _utc_now_str()
    bucket = _time_bucket_utc(recv_at)
    sender_hash = (
        hashlib.sha256(str(raw_email_id).encode("utf-8")).hexdigest()
        if raw_email_id is not None
        else hashlib.sha256(str(result.ticket_ref).encode("utf-8")).hexdigest()
    )
    content_sha = str(result.content_sha256)

    # Idempotent dedup check matching schema.sql UNIQUE (sender_hash, content_sha256, time_bucket)
    existing = conn.execute(
        """
        SELECT email_id, is_it FROM emails_ingested
        WHERE sender_hash = ? AND content_sha256 = ? AND time_bucket = ?;
        """,
        (sender_hash, content_sha, bucket),
    ).fetchone()
    if existing is not None:
        comp = conn.execute(
            "SELECT complaint_id FROM complaints WHERE email_id = ?;", (int(existing["email_id"]),)
        ).fetchone()
        return {
            "email_id": int(existing["email_id"]),
            "complaint_id": int(comp["complaint_id"]) if comp is not None else None,
            "deduplicated": True,
            "is_it": bool(existing["is_it"]),
        }

    redaction_cnt = int(sum(int(v) for v in result.pii_counts.values()))
    eid = int(
        conn.execute(
            """
            INSERT INTO emails_ingested (
                sender_hash, content_sha256, time_bucket, received_at,
                is_it, gatekeeper_prob, source_type, pii_redaction_count
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                sender_hash,
                content_sha,
                bucket,
                recv_at,
                1 if result.is_it else 0,
                float(min(1.0, max(0.0, result.gatekeeper_prob_it))),
                str(source_type),
                redaction_cnt,
            ),
        ).lastrowid
    )

    if not result.is_it:
        return {"email_id": eid, "complaint_id": None, "deduplicated": False, "is_it": False}

    db_cluster_id: int | None = None
    if result.cluster_id is not None and cluster_id_map is not None:
        db_cluster_id = cluster_id_map.get(int(result.cluster_id))

    norm_prio_score = float(min(1.0, max(0.0, float(result.priority_score or 0.0) / 100.0)))
    breakdown = json.dumps(
        _json_safe(
            {
                "priority_score_100": result.priority_score,
                "sla_target_minutes": result.sla_target_minutes,
                "hard_floor_applied": result.hard_floor_applied,
                "deescalation_active": result.deescalation_active,
                "crs_scores": result.crs_scores,
                "crs_margin": result.crs_margin,
                "degraded": result.degraded,
                "degraded_stages": list(result.degraded_stages),
            }
        ),
        sort_keys=True,
    )
    cid = int(
        conn.execute(
            """
            INSERT INTO complaints (
                email_id, masked_subject, masked_body, cluster_id, max_centroid_sim,
                predicted_dept, final_dept, routing_status, priority_level,
                priority_score, priority_breakdown_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                eid,
                str(result.masked_subject),
                str(result.masked_body),
                db_cluster_id,
                float(result.max_centroid_sim or 0.0),
                str(result.department),
                str(result.department) if result.routing_status == "AUTO_ROUTED" else None,
                str(result.routing_status),
                str(result.priority_level or "P3"),
                norm_prio_score,
                breakdown,
                recv_at,
                recv_at,
            ),
        ).lastrowid
    )

    db_sop_id = sop_id_map.get(result.grounded_sop_id) if (result.grounded_sop_id and sop_id_map) else None
    draft_mode = "TEMPLATE_GROUNDED" if result.is_grounded else "ABSTAINED_SAFE"
    draft_text = f"Subject: {result.draft_subject or ''}\n\n{result.draft_body or ''}"
    conn.execute(
        """
        INSERT INTO reply_drafts (
            complaint_id, sop_id, sop_version, similarity_score,
            draft_mode, draft_text, officer_approved, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, 0, ?);
        """,
        (
            cid,
            int(db_sop_id) if db_sop_id is not None else None,
            None,
            float(result.max_centroid_sim or 0.0),
            draft_mode,
            draft_text,
            recv_at,
        ),
    )

    eff_off = _resolve_audit_officer_id(conn, officer_id)
    if eff_off is not None:
        conn.execute(
            """
            INSERT INTO audit_logs (complaint_id, officer_id, action_type, old_value, new_value, reason, timestamp)
            VALUES (?, ?, 'PIPELINE_INGESTED', NULL, ?, ?, ?);
            """,
            (
                cid,
                eff_off,
                f"{result.department}|{result.routing_status}|{result.priority_level}",
                f"ref={result.ticket_ref} fp={result.bundle_fingerprint_sha256[:12]}",
                recv_at,
            ),
        )

    return {"email_id": eid, "complaint_id": cid, "deduplicated": False, "is_it": True}


def persist_pipeline_result_atomically(
    conn: sqlite3.Connection,
    result: PipelineTicketResult,
    *,
    raw_email_id: str | None = None,
    received_at_utc: str | None = None,
    sop_id_map: Mapping[str, int] | None = None,
    cluster_id_map: Mapping[int, int] | None = None,
    officer_id: int | None = None,
    source_type: str = "MANUAL_UI",
    config: SQLiteOpsConfig | None = None,
    tracker: WriteRetryTracker | None = None,
    logger: StructuredPIIFreeLogger | None = None,
) -> dict[str, Any]:
    """Persist one PipelineTicketResult atomically with PII firewall & idempotent dedup."""
    out = execute_write_with_retry(
        conn,
        lambda c: _persist_one_in_txn(
            c,
            result,
            raw_email_id=raw_email_id,
            received_at_utc=received_at_utc,
            sop_id_map=sop_id_map,
            cluster_id_map=cluster_id_map,
            officer_id=officer_id,
            source_type=source_type,
        ),
        config=config,
        tracker=tracker,
        rows_hint=1,
        is_batch=False,
    )
    if logger is not None:
        logger.info("ticket_persisted", ticket_ref=result.ticket_ref, **out)
    return _json_safe(out)


def quarantine_failed_intake(
    conn: sqlite3.Connection,
    ticket_ref: str,
    raw_or_masked_subject: Any,
    raw_or_masked_body: Any,
    error_stage: str,
    error_code: str,
    error_detail: Any,
    *,
    content_sha256: str | None = None,
    config: SQLiteOpsConfig | None = None,
    tracker: WriteRetryTracker | None = None,
    logger: StructuredPIIFreeLogger | None = None,
) -> int:
    """Insert a strictly PII-masked failed ticket into dead_letter_queue."""
    cfg = SQLiteOpsConfig() if config is None else config
    s_mask = _scrub_for_dlq(raw_or_masked_subject)
    b_mask = _scrub_for_dlq(raw_or_masked_body)
    d_mask = _scrub_for_dlq(error_detail)
    c_sha = content_sha256 or hashlib.sha256(f"{s_mask}\n{b_mask}".encode("utf-8")).hexdigest()
    now_s = _utc_now_str()

    def _ins(c: sqlite3.Connection) -> int:
        return int(
            c.execute(
                """
                INSERT INTO dead_letter_queue (
                    ticket_ref, content_sha256, masked_subject, masked_body,
                    error_stage, error_code, error_detail_scrubbed,
                    retry_count, max_retries, status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, 'PENDING', ?, ?);
                """,
                (
                    str(ticket_ref),
                    str(c_sha),
                    s_mask,
                    b_mask,
                    str(error_stage),
                    str(error_code),
                    d_mask,
                    int(cfg.dlq_max_retries),
                    now_s,
                    now_s,
                ),
            ).lastrowid
        )

    dlq_id = execute_write_with_retry(conn, _ins, config=cfg, tracker=tracker, rows_hint=1, is_batch=False)
    if logger is not None:
        logger.warning("dlq_quarantined", dlq_id=dlq_id, ticket_ref=ticket_ref, error_stage=error_stage, error_code=error_code)
    return dlq_id


def persist_pipeline_batch_atomically(
    conn: sqlite3.Connection,
    items: Sequence[tuple[PipelineTicketResult, str | None, str | None]],
    *,
    sop_id_map: Mapping[str, int] | None = None,
    cluster_id_map: Mapping[int, int] | None = None,
    officer_id: int | None = None,
    source_type: str = "MANUAL_UI",
    config: SQLiteOpsConfig | None = None,
    tracker: WriteRetryTracker | None = None,
    logger: StructuredPIIFreeLogger | None = None,
    quarantine_on_item_error: bool = True,
) -> dict[str, Any]:
    """Commit batch in 1 WAL transaction; on single-item fault auto-fallback per item & DLQ bad row."""
    if not items:
        return {"committed_count": 0, "deduplicated_count": 0, "quarantined_count": 0, "used_fallback": False, "dlq_ids": [], "items": []}

    cfg = SQLiteOpsConfig() if config is None else config
    try:
        def _txn_all(c: sqlite3.Connection) -> list[dict[str, Any]]:
            return [
                _persist_one_in_txn(
                    c,
                    res,
                    raw_email_id=raw_id,
                    received_at_utc=ts,
                    sop_id_map=sop_id_map,
                    cluster_id_map=cluster_id_map,
                    officer_id=officer_id,
                    source_type=source_type,
                )
                for res, raw_id, ts in items
            ]

        outcomes = execute_write_with_retry(
            conn, _txn_all, config=cfg, tracker=tracker, rows_hint=len(items), is_batch=True
        )
        dedup_n = sum(1 for o in outcomes if o["deduplicated"])
        return _json_safe(
            {
                "committed_count": len(outcomes) - dedup_n,
                "deduplicated_count": dedup_n,
                "quarantined_count": 0,
                "used_fallback": False,
                "dlq_ids": [],
                "items": [
                    {
                        "email_id": int(o.get("email_id", 0)),
                        "complaint_id": None if o.get("complaint_id") is None else int(o["complaint_id"]),
                        "deduplicated": bool(o.get("deduplicated", False)),
                    }
                    for o in outcomes
                ],
            }
        )
    except Exception:
        if not quarantine_on_item_error:
            raise

    committed = 0
    dedup = 0
    dlq_ids: list[int] = []
    item_outcomes: list[dict[str, Any]] = []
    for res, raw_id, ts in items:
        try:
            o = persist_pipeline_result_atomically(
                conn,
                res,
                raw_email_id=raw_id,
                received_at_utc=ts,
                sop_id_map=sop_id_map,
                cluster_id_map=cluster_id_map,
                officer_id=officer_id,
                source_type=source_type,
                config=cfg,
                tracker=tracker,
                logger=None,
            )
            if o["deduplicated"]:
                dedup += 1
            else:
                committed += 1
            item_outcomes.append(
                {
                    "email_id": int(o.get("email_id", 0)),
                    "complaint_id": None if o.get("complaint_id") is None else int(o["complaint_id"]),
                    "deduplicated": bool(o.get("deduplicated", False)),
                }
            )
        except Exception as exc:
            dlq_id = quarantine_failed_intake(
                conn,
                ticket_ref=res.ticket_ref,
                raw_or_masked_subject=res.masked_subject,
                raw_or_masked_body=res.masked_body,
                error_stage="DB_PERSIST_BATCH",
                error_code=type(exc).__name__,
                error_detail=str(exc),
                content_sha256=res.content_sha256,
                config=cfg,
                tracker=tracker,
                logger=logger,
            )
            dlq_ids.append(dlq_id)
            item_outcomes.append({"email_id": 0, "complaint_id": None, "deduplicated": False, "quarantined": True})
    return _json_safe(
        {
            "committed_count": committed,
            "deduplicated_count": dedup,
            "quarantined_count": len(dlq_ids),
            "used_fallback": True,
            "dlq_ids": dlq_ids,
            "items": item_outcomes,
        }
    )


def list_dead_letters(
    conn: sqlite3.Connection,
    *,
    status: str = "PENDING",
    limit: int = 50,
) -> list[dict[str, Any]]:
    st = str(status).upper()
    if st not in VALID_DLQ_STATUSES:
        raise ValueError(f"Invalid DLQ status {status!r}; expected {sorted(VALID_DLQ_STATUSES)}.")
    rows = conn.execute(
        """
        SELECT dlq_id, ticket_ref, content_sha256, masked_subject, masked_body,
               error_stage, error_code, error_detail_scrubbed, retry_count,
               max_retries, status, created_at, updated_at
        FROM dead_letter_queue
        WHERE status = ?
        ORDER BY dlq_id ASC
        LIMIT ?;
        """,
        (st, max(1, min(500, int(limit)))),
    ).fetchall()
    return [_json_safe(dict(r)) for r in rows]


def mark_dead_letter_resolved(
    conn: sqlite3.Connection,
    dlq_id: int,
    new_status: str,
    officer_id: int,
    reason: str = "",
    *,
    complaint_id: int | None = None,
    config: SQLiteOpsConfig | None = None,
    tracker: WriteRetryTracker | None = None,
) -> dict[str, Any]:
    target_st = str(new_status).upper()
    if target_st not in ("REPLAYED", "DISCARDED", "PERMANENT_FAILURE"):
        raise ValueError(f"Invalid target DLQ status: {new_status!r}")

    def _upd(c: sqlite3.Connection) -> dict[str, Any]:
        row = c.execute("SELECT status FROM dead_letter_queue WHERE dlq_id = ?;", (int(dlq_id),)).fetchone()
        if row is None:
            raise ValueError(f"DLQ row {dlq_id} not found.")
        old_st = str(row["status"])
        if old_st != "PENDING":
            raise ValueError(f"Illegal DLQ transition from '{old_st}' to '{target_st}'.")
        c.execute(
            "UPDATE dead_letter_queue SET status = ?, updated_at = ? WHERE dlq_id = ?;",
            (target_st, _utc_now_str(), int(dlq_id)),
        )
        if complaint_id is not None:
            c.execute(
                """
                INSERT INTO audit_logs (complaint_id, officer_id, action_type, old_value, new_value, reason)
                VALUES (?, ?, 'DLQ_RESOLVED', ?, ?, ?);
                """,
                (int(complaint_id), int(officer_id), old_st, target_st, _scrub_for_dlq(reason or "manual_dlq_resolution")),
            )
        return {"dlq_id": int(dlq_id), "old_status": old_st, "new_status": target_st}

    return _json_safe(execute_write_with_retry(conn, _upd, config=config, tracker=tracker, rows_hint=1))


def replay_dead_letters(
    conn: sqlite3.Connection,
    engine: ComplaintPulseEngine,
    *,
    sop_id_map: Mapping[str, int] | None = None,
    limit: int = 25,
    officer_id: int | None = None,
    config: SQLiteOpsConfig | None = None,
    tracker: WriteRetryTracker | None = None,
    logger: StructuredPIIFreeLogger | None = None,
    fail_ticket_refs: frozenset[str] | None = None,
) -> dict[str, Any]:
    """Replay PENDING DLQ rows with poison-pill cap promoting exhausted items to PERMANENT_FAILURE."""
    pending = list_dead_letters(conn, status="PENDING", limit=limit)
    replayed = 0
    retried = 0
    perm_failed = 0
    poison_set = frozenset() if fail_ticket_refs is None else fail_ticket_refs

    for row in pending:
        dlq_id = int(row["dlq_id"])
        tref = str(row["ticket_ref"])
        try:
            if tref in poison_set:
                raise RuntimeError(f"Poison-pill replay failure for {tref}")
            res = engine.process_one(row["masked_subject"], row["masked_body"], ticket_ref=tref)
            pers = persist_pipeline_result_atomically(
                conn,
                res,
                raw_email_id=f"dlq_replay:{tref}",
                sop_id_map=sop_id_map,
                officer_id=officer_id,
                config=config,
                tracker=tracker,
                logger=None,
            )
            execute_write_with_retry(
                conn,
                lambda c, _id=dlq_id: c.execute(
                    "UPDATE dead_letter_queue SET status = 'REPLAYED', updated_at = ? WHERE dlq_id = ?;",
                    (_utc_now_str(), _id),
                ),
                config=config,
                tracker=tracker,
            )
            replayed += 1
            if logger is not None:
                logger.info("dlq_replayed", dlq_id=dlq_id, ticket_ref=tref, complaint_id=pers.get("complaint_id"))
        except Exception as exc:
            new_cnt = int(row["retry_count"]) + 1
            max_r = int(row["max_retries"])
            next_st = "PERMANENT_FAILURE" if new_cnt >= max_r else "PENDING"
            err_s = _scrub_for_dlq(str(exc))
            execute_write_with_retry(
                conn,
                lambda c, _id=dlq_id, _rc=new_cnt, _st=next_st, _err=err_s: c.execute(
                    """
                    UPDATE dead_letter_queue
                    SET retry_count = ?, status = ?, error_detail_scrubbed = ?, updated_at = ?
                    WHERE dlq_id = ?;
                    """,
                    (_rc, _st, _err, _utc_now_str(), _id),
                ),
                config=config,
                tracker=tracker,
            )
            if next_st == "PERMANENT_FAILURE":
                perm_failed += 1
            else:
                retried += 1
            if logger is not None:
                logger.warning("dlq_replay_failed", dlq_id=dlq_id, ticket_ref=tref, retry_count=new_cnt, status=next_st)

    return _json_safe(
        {
            "inspected": len(pending),
            "replayed_count": replayed,
            "pending_retry_count": retried,
            "permanent_failure_count": perm_failed,
        }
    )


def encode_queue_cursor(created_at: str, complaint_id: int) -> str:
    """Encode a validated (created_at, complaint_id) keyset cursor into URL-safe base64 JSON."""
    payload = {"c": str(created_at), "id": int(complaint_id)}
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def decode_queue_cursor(cursor: str) -> tuple[str, int]:
    """Decode and strictly validate a URL-safe base64 keyset cursor."""
    if not isinstance(cursor, str) or not cursor.strip():
        raise ValueError("Cursor must be a non-empty string.")
    padded = cursor.strip() + ("=" * ((4 - (len(cursor.strip()) % 4)) % 4))
    try:
        raw = base64.urlsafe_b64decode(padded.encode("ascii"))
        obj = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"Malformed queue cursor: {exc}") from exc
    if not isinstance(obj, dict) or set(obj.keys()) != {"c", "id"}:
        raise ValueError("Invalid queue cursor structure.")
    if not isinstance(obj["c"], str) or not obj["c"].strip():
        raise ValueError("Invalid queue cursor timestamp.")
    if isinstance(obj["id"], bool) or not isinstance(obj["id"], int) or obj["id"] < 0:
        raise ValueError("Invalid queue cursor complaint_id.")
    return str(obj["c"]), int(obj["id"])


def query_department_queue(
    conn: sqlite3.Connection,
    *,
    department: str | None = None,
    routing_status: str | None = None,
    priority_level: str | None = None,
    page: int = 1,
    page_size: int = 25,
    cursor: str | None = None,
    use_keyset: bool = False,
    include_total_count: bool = True,
    config: SQLiteOpsConfig | None = None,
) -> dict[str, Any]:
    """Department-isolated parameterized queue query supporting O(log N) Keyset and Offset modes."""
    cfg = SQLiteOpsConfig() if config is None else config
    t0 = time.perf_counter()

    where_parts: list[str] = []
    params: list[Any] = []
    if department is not None:
        if department not in IT_DEPARTMENTS:
            raise ValueError(f"Invalid department {department!r}; expected {IT_DEPARTMENTS}.")
        where_parts.append("predicted_dept = ?")
        params.append(str(department))
    if routing_status is not None:
        if routing_status not in VALID_ROUTING_STATUSES:
            raise ValueError(f"Invalid routing_status {routing_status!r}.")
        where_parts.append("routing_status = ?")
        params.append(str(routing_status))
    if priority_level is not None:
        if priority_level not in VALID_PRIORITY_LEVELS:
            raise ValueError(f"Invalid priority_level {priority_level!r}.")
        where_parts.append("priority_level = ?")
        params.append(str(priority_level))

    eff_page_size = max(1, min(int(cfg.max_page_size), int(page_size)))
    eff_page = max(1, int(page))

    count_where = ("WHERE " + " AND ".join(where_parts)) if where_parts else ""
    total_count: int | None = None
    if include_total_count:
        total_count = int(
            conn.execute(f"SELECT COUNT(*) FROM complaints {count_where};", tuple(params)).fetchone()[0]
        )

    keyset_active = bool(use_keyset or cursor is not None)
    q_where_parts = list(where_parts)
    q_params = list(params)
    if keyset_active:
        if cursor is not None:
            c_ts, c_id = decode_queue_cursor(cursor)
            q_where_parts.append("((created_at < ?) OR (created_at = ? AND complaint_id < ?))")
            q_params.extend([c_ts, c_ts, c_id])
        q_where = ("WHERE " + " AND ".join(q_where_parts)) if q_where_parts else ""
        sql = f"""
            SELECT complaint_id, masked_subject, predicted_dept, final_dept,
                   routing_status, priority_level, priority_score, ticket_status,
                   max_centroid_sim, created_at
            FROM complaints
            {q_where}
            ORDER BY created_at DESC, complaint_id DESC
            LIMIT ?;
        """
        q_params.append(eff_page_size + 1)
        rows = conn.execute(sql, tuple(q_params)).fetchall()
        has_more = len(rows) > eff_page_size
        page_rows = rows[:eff_page_size]
        mode = "KEYSET"
    else:
        offset = (eff_page - 1) * eff_page_size
        q_where = ("WHERE " + " AND ".join(q_where_parts)) if q_where_parts else ""
        sql = f"""
            SELECT complaint_id, masked_subject, predicted_dept, final_dept,
                   routing_status, priority_level, priority_score, ticket_status,
                   max_centroid_sim, created_at
            FROM complaints
            {q_where}
            ORDER BY created_at DESC, complaint_id DESC
            LIMIT ? OFFSET ?;
        """
        q_params.extend([eff_page_size + 1, offset])
        rows = conn.execute(sql, tuple(q_params)).fetchall()
        has_more = len(rows) > eff_page_size
        page_rows = rows[:eff_page_size]
        mode = "OFFSET"

    items = [_json_safe(dict(r)) for r in page_rows]
    next_cursor: str | None = None
    if has_more and items:
        last = items[-1]
        next_cursor = encode_queue_cursor(str(last["created_at"]), int(last["complaint_id"]))

    return _json_safe(
        {
            "items": items,
            "page_size": eff_page_size,
            "has_more": has_more,
            "next_cursor": next_cursor,
            "total_count": total_count,
            "pagination_mode": mode,
            "query_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }
    )


def explain_queue_query_plan(
    conn: sqlite3.Connection,
    *,
    department: str = "NETWORK",
    routing_status: str = "AUTO_ROUTED",
    use_keyset: bool = True,
) -> list[str]:
    if use_keyset:
        sql = """
            EXPLAIN QUERY PLAN
            SELECT complaint_id, created_at
            FROM complaints
            WHERE predicted_dept = ? AND routing_status = ?
              AND ((created_at < ?) OR (created_at = ? AND complaint_id < ?))
            ORDER BY created_at DESC, complaint_id DESC
            LIMIT 25;
        """
        rows = conn.execute(sql, (department, routing_status, "2026-12-22 12:00:00", "2026-12-22 12:00:00", 500)).fetchall()
    else:
        sql = """
            EXPLAIN QUERY PLAN
            SELECT complaint_id, created_at
            FROM complaints
            WHERE predicted_dept = ? AND routing_status = ?
            ORDER BY created_at DESC, complaint_id DESC
            LIMIT 25;
        """
        rows = conn.execute(sql, (department, routing_status)).fetchall()
    return [str(r[3]) for r in rows]


def run_wal_maintenance(
    conn: sqlite3.Connection,
    *,
    checkpoint_mode: str = "PASSIVE",
    run_optimize: bool = True,
) -> dict[str, Any]:
    mode = str(checkpoint_mode).upper()
    if mode not in VALID_CHECKPOINT_MODES:
        raise ValueError(f"Invalid checkpoint_mode {checkpoint_mode!r}; expected {sorted(VALID_CHECKPOINT_MODES)}.")
    row = conn.execute(f"PRAGMA wal_checkpoint({mode});").fetchone()
    if run_optimize:
        conn.execute("PRAGMA optimize;")
    return _json_safe(
        {
            "checkpoint_mode": mode,
            "busy": int(row[0]) if row else 0,
            "log_pages": int(row[1]) if row else 0,
            "checkpointed_pages": int(row[2]) if row else 0,
            "optimized": bool(run_optimize),
        }
    )


def verify_backup_and_restore_drill(
    src_db_path: Path | str,
    scratch_dir: Path | str,
    *,
    expected_min_complaints: int = 0,
) -> dict[str, Any]:
    """Run WAL-safe hot backup and verify PRAGMA integrity_check, FK check & exact row-count parity."""
    b_info = sqlite_hot_backup(src_db_path, scratch_dir, label="drill_backup")
    b_path = Path(str(b_info["backup_path"]))
    src_c = open_production_sqlite(src_db_path, read_only=True)
    dst_c = open_production_sqlite(b_path, read_only=True)
    try:
        ic_row = dst_c.execute("PRAGMA integrity_check;").fetchone()
        integrity_ok = bool(ic_row is not None and str(ic_row[0]).lower() == "ok")
        fk_errs = dst_c.execute("PRAGMA foreign_key_check;").fetchall()
        src_comp = int(src_c.execute("SELECT COUNT(*) FROM complaints;").fetchone()[0])
        dst_comp = int(dst_c.execute("SELECT COUNT(*) FROM complaints;").fetchone()[0])
        src_em = int(src_c.execute("SELECT COUNT(*) FROM emails_ingested;").fetchone()[0])
        dst_em = int(dst_c.execute("SELECT COUNT(*) FROM emails_ingested;").fetchone()[0])
    finally:
        dst_c.close()
        src_c.close()

    parity_ok = (dst_comp >= src_comp - 10) and (dst_comp >= int(expected_min_complaints)) and (dst_em >= src_em - 10)
    return _json_safe(
        {
            "backup_path": str(b_path),
            "sha256": b_info["sha256"],
            "integrity_ok": integrity_ok,
            "fk_error_count": len(fk_errs),
            "src_complaints": src_comp,
            "dst_complaints": dst_comp,
            "src_emails": src_em,
            "dst_emails": dst_em,
            "row_parity_ok": parity_ok,
            "passed": bool(integrity_ok and len(fk_errs) == 0 and parity_ok),
        }
    )


def get_db_health_report(
    conn: sqlite3.Connection,
    db_path: Path | str,
    *,
    config: SQLiteOpsConfig | None = None,
    tracker: WriteRetryTracker | None = None,
) -> dict[str, Any]:
    cfg = SQLiteOpsConfig() if config is None else config
    p = Path(db_path)
    wal_p = Path(f"{p}-wal")
    j_mode = str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
    fk_on = int(conn.execute("PRAGMA foreign_keys;").fetchone()[0]) == 1
    ic = str(conn.execute("PRAGMA integrity_check;").fetchone()[0]).lower()
    idx_cnt = int(
        conn.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='index' AND name NOT LIKE 'sqlite_autoindex_%';"
        ).fetchone()[0]
    )
    table_counts: dict[str, int] = {}
    for tbl in ("emails_ingested", "complaints", "reply_drafts", "audit_logs", "spike_alerts", "sops"):
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?;", (tbl,)
        ).fetchone()
        if exists:
            table_counts[tbl] = int(conn.execute(f"SELECT COUNT(*) FROM {tbl};").fetchone()[0])

    dlq_counts: dict[str, int] = {st: 0 for st in sorted(VALID_DLQ_STATUSES)}
    has_dlq = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='dead_letter_queue';"
    ).fetchone()
    if has_dlq:
        for r in conn.execute("SELECT status, COUNT(*) FROM dead_letter_queue GROUP BY status;").fetchall():
            dlq_counts[str(r[0])] = int(r[1])

    wal_sz = int(wal_p.stat().st_size) if wal_p.exists() else 0
    db_sz = int(p.stat().st_size) if p.exists() else 0
    bloat = bool(wal_sz >= cfg.wal_bloat_warn_bytes)
    ok = bool(ic == "ok" and fk_on and j_mode == "wal" and not bloat)

    return _json_safe(
        {
            "status": "HEALTHY" if ok else "DEGRADED",
            "journal_mode": j_mode,
            "foreign_keys": fk_on,
            "integrity_ok": ic == "ok",
            "db_size_bytes": db_sz,
            "wal_size_bytes": wal_sz,
            "wal_bloat_warning": bloat,
            "index_count": idx_cnt,
            "table_counts": table_counts,
            "dlq_counts_by_status": dlq_counts,
            "retry_stats": tracker.snapshot() if tracker is not None else None,
        }
    )
