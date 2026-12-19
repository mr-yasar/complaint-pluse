"""Crash-recoverable, spike-safe worker bridging intake_queue to emails_ingested."""

from __future__ import annotations

import hashlib
import math
import numbers
import os
import sqlite3
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone

_STALE_ERROR_HASH: str = hashlib.sha256(b"StaleProcessingTimeout:intake_worker").hexdigest()[:16]


@dataclass(frozen=True)
class WorkerBatchResult:
    """Telemetry summary returned after processing one intake_queue batch."""

    reclaimed_stale: int
    polled: int
    ingested: int
    quarantined_non_it: int
    duplicates_skipped: int
    retried: int
    failed: int


def compute_content_sha256(masked_subject: str, masked_body: str) -> str:
    """Compute deterministic lowercase SHA-256 hex digest of masked subject and body."""
    subj = "" if masked_subject is None else str(masked_subject).strip()
    body = "" if masked_body is None else str(masked_body).strip()
    payload = f"{subj}\n{body}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def compute_time_bucket(timestamp: str | datetime | None = None) -> str:
    """Normalize timestamp (ISO, SQLite UTC string, offset string, or None) to UTC 'YYYY-MM-DDTHH'."""
    if timestamp is None:
        dt = datetime.now(timezone.utc)
    elif isinstance(timestamp, datetime):
        dt = timestamp.replace(tzinfo=timezone.utc) if timestamp.tzinfo is None else timestamp.astimezone(timezone.utc)
    elif isinstance(timestamp, str):
        raw = timestamp.strip()
        if not raw:
            raise ValueError("timestamp string cannot be empty")
        if raw.endswith(("Z", "z")):
            raw = raw[:-1] + "+00:00"
        parsed = datetime.fromisoformat(raw)
        dt = parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)
    else:
        raise TypeError(f"Unsupported timestamp type: {type(timestamp).__name__}")
    return dt.strftime("%Y-%m-%dT%H")


def sanitize_exception(exc: BaseException) -> tuple[str, str]:
    """Return (error_class, 16-char error_hash) without ever inspecting str(exc) or exc.args."""
    error_class = type(exc).__name__
    frames = traceback.extract_tb(exc.__traceback__) if exc.__traceback__ is not None else []
    if frames:
        deepest = frames[-1]
        basename = os.path.basename(deepest.filename)
        lineno = int(deepest.lineno or 0)
    else:
        basename = "unknown"
        lineno = 0
    error_hash = hashlib.sha256(f"{error_class}:{basename}:{lineno}".encode("utf-8")).hexdigest()[:16]
    return error_class, error_hash


def reclaim_stale_processing_rows(
    conn: sqlite3.Connection,
    stale_after_minutes: int = 15,
    max_retries: int = 3,
) -> int:
    """Recover rows stuck in PROCESSING beyond stale_after_minutes UTC."""
    cutoff_modifier = f"-{int(stale_after_minutes)} minutes"
    cursor = conn.execute(
        """
        UPDATE intake_queue
        SET retry_count = retry_count + 1,
            error_class = 'StaleProcessingTimeout',
            error_hash = ?,
            last_error_at = datetime('now'),
            status = CASE WHEN retry_count + 1 >= ? THEN 'FAILED' ELSE 'PENDING' END
        WHERE status = 'PROCESSING'
          AND datetime(COALESCE(last_error_at, created_at)) <= datetime('now', ?);
        """,
        (_STALE_ERROR_HASH, int(max_retries), cutoff_modifier),
    )
    conn.commit()
    return int(cursor.rowcount)


def _validate_gatekeeper_output(raw_is_it: object, raw_prob: object) -> tuple[int, float]:
    """Validate gatekeeper output strictly: is_it in {0, 1}, prob finite in [0.0, 1.0]."""
    if isinstance(raw_is_it, bool):
        is_it = int(raw_is_it)
    elif isinstance(raw_is_it, numbers.Integral):
        val = int(raw_is_it)
        if val not in (0, 1):
            raise ValueError("gatekeeper is_it must be 0 or 1")
        is_it = val
    else:
        raise ValueError("gatekeeper is_it must be int or bool 0/1")

    if isinstance(raw_prob, bool) or not isinstance(raw_prob, numbers.Real):
        raise ValueError("gatekeeper probability must be a real float")
    prob = float(raw_prob)
    if not math.isfinite(prob) or prob < 0.0 or prob > 1.0:
        raise ValueError("gatekeeper probability must be finite and in [0.0, 1.0]")

    return is_it, prob


def process_intake_batch(
    conn: sqlite3.Connection,
    gatekeeper_fn: Callable[[str, str], tuple[int, float]],
    batch_size: int = 50,
    max_retries: int = 3,
    reclaim_stale_minutes: int | None = 15,
) -> WorkerBatchResult:
    """Poll PENDING rows from intake_queue, classify, deduplicate, and ingest into emails_ingested."""
    reclaimed_stale = (
        reclaim_stale_processing_rows(
            conn,
            stale_after_minutes=reclaim_stale_minutes,
            max_retries=max_retries,
        )
        if reclaim_stale_minutes is not None
        else 0
    )

    rows = conn.execute(
        """
        SELECT queue_id, sender_hash, masked_subject, masked_body,
               pii_redaction_count, source_type, retry_count, created_at
        FROM intake_queue
        WHERE status = 'PENDING' AND retry_count < ?
        ORDER BY created_at ASC, queue_id ASC
        LIMIT ?;
        """,
        (int(max_retries), int(batch_size)),
    ).fetchall()

    polled = 0
    ingested = 0
    quarantined_non_it = 0
    duplicates_skipped = 0
    retried = 0
    failed = 0

    for row in rows:
        queue_id = int(row["queue_id"])
        claim_cur = conn.execute(
            "UPDATE intake_queue SET status = 'PROCESSING' WHERE queue_id = ? AND status = 'PENDING';",
            (queue_id,),
        )
        conn.commit()
        if claim_cur.rowcount == 0:
            continue

        polled += 1
        try:
            raw_is_it, raw_prob = gatekeeper_fn(row["masked_subject"], row["masked_body"])
            is_it, prob = _validate_gatekeeper_output(raw_is_it, raw_prob)
            content_sha256 = compute_content_sha256(row["masked_subject"], row["masked_body"])
            time_bucket = compute_time_bucket(row["created_at"])
            received_at = str(row["created_at"])

            try:
                conn.execute(
                    """
                    INSERT INTO emails_ingested (
                        queue_id, sender_hash, content_sha256, time_bucket, received_at,
                        is_it, gatekeeper_prob, source_type, pii_redaction_count
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        queue_id,
                        row["sender_hash"],
                        content_sha256,
                        time_bucket,
                        received_at,
                        is_it,
                        prob,
                        row["source_type"],
                        int(row["pii_redaction_count"]),
                    ),
                )
            except sqlite3.IntegrityError:
                dup = conn.execute(
                    """
                    SELECT 1 FROM emails_ingested
                    WHERE sender_hash = ? AND content_sha256 = ? AND time_bucket = ?;
                    """,
                    (row["sender_hash"], content_sha256, time_bucket),
                ).fetchone()
                if dup is None:
                    raise
                conn.execute(
                    "UPDATE intake_queue SET status = 'DONE', processed_at = datetime('now') WHERE queue_id = ?;",
                    (queue_id,),
                )
                conn.commit()
                duplicates_skipped += 1
                continue

            conn.execute(
                "UPDATE intake_queue SET status = 'DONE', processed_at = datetime('now') WHERE queue_id = ?;",
                (queue_id,),
            )
            conn.commit()
            ingested += 1
            if is_it == 0:
                quarantined_non_it += 1
        except Exception as exc:
            conn.rollback()
            error_class, error_hash = sanitize_exception(exc)
            new_retry = int(row["retry_count"]) + 1
            new_status = "FAILED" if new_retry >= max_retries else "PENDING"
            conn.execute(
                """
                UPDATE intake_queue
                SET status = ?,
                    retry_count = ?,
                    error_class = ?,
                    error_hash = ?,
                    last_error_at = datetime('now')
                WHERE queue_id = ?;
                """,
                (new_status, new_retry, error_class, error_hash, queue_id),
            )
            conn.commit()
            if new_status == "FAILED":
                failed += 1
            else:
                retried += 1

    return WorkerBatchResult(
        reclaimed_stale=reclaimed_stale,
        polled=polled,
        ingested=ingested,
        quarantined_non_it=quarantined_non_it,
        duplicates_skipped=duplicates_skipped,
        retried=retried,
        failed=failed,
    )
