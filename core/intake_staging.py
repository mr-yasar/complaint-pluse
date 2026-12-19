"""RAM-only privacy staging boundary for SQLite intake_queue."""

from __future__ import annotations

import csv
import json
import math
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from config.settings import SOURCE_TYPES, get_hmac_secret
from core.cleaner import clean_subject_and_body
from core.guards import assert_read_allowed
from core.pii_masker import hash_sender, mask_email

MAX_SUBJECT_CHARS: int = 500
MAX_BODY_CHARS: int = 50_000


@dataclass(frozen=True)
class BatchRowError:
    """Privacy-safe error record for a single failed batch row (no raw text)."""

    row_index: int
    error_class: str


@dataclass(frozen=True)
class BatchStageSummary:
    """Summary returned after streaming a temporary CSV/JSON upload into intake_queue."""

    staged_count: int
    failed_rows: int
    total_redactions: int
    temp_file_deleted: bool
    row_errors: tuple[BatchRowError, ...]


def _stage_single_email_internal(
    conn: sqlite3.Connection,
    sender_raw: str,
    subject_raw: str | None,
    body_raw: str | None,
    source_type: str = "MANUAL_UI",
    *,
    commit: bool = True,
) -> tuple[int, int]:
    """Clean, mask, and stage a single email in RAM, returning (queue_id, redaction_count)."""
    if source_type not in SOURCE_TYPES:
        raise ValueError(f"Invalid source_type '{source_type}'; expected one of {SOURCE_TYPES}.")

    sender_hash = hash_sender(sender_raw)

    bounded_subj_raw = (
        None if subject_raw is None else str(subject_raw)[: MAX_SUBJECT_CHARS * 4]
    )
    bounded_body_raw = (
        None if body_raw is None else str(body_raw)[: MAX_BODY_CHARS * 2]
    )
    clean_subj, clean_body = clean_subject_and_body(bounded_subj_raw, bounded_body_raw)

    if clean_subj == "" and clean_body == "":
        raise ValueError("Email subject and body cannot both be empty after cleaning")

    masked_subj, masked_body, redaction_count, pii_types = mask_email(clean_subj, clean_body)
    final_subj = masked_subj[:MAX_SUBJECT_CHARS]
    final_body = masked_body[:MAX_BODY_CHARS]

    cursor = conn.execute(
        """
        INSERT INTO intake_queue (
            sender_hash,
            masked_subject,
            masked_body,
            pii_redaction_count,
            pii_types_json,
            source_type,
            status
        )
        VALUES (?, ?, ?, ?, ?, ?, 'PENDING');
        """,
        (
            sender_hash,
            final_subj,
            final_body,
            int(redaction_count),
            json.dumps(pii_types, sort_keys=True),
            source_type,
        ),
    )
    if commit:
        conn.commit()
    return int(cursor.lastrowid), int(redaction_count)


def stage_single_email(
    conn: sqlite3.Connection,
    sender_raw: str,
    subject_raw: str | None,
    body_raw: str | None,
    source_type: str = "MANUAL_UI",
    *,
    commit: bool = True,
) -> int:
    """Clean, mask, HMAC-hash, and stage a single email into intake_queue."""
    queue_id, _ = _stage_single_email_internal(
        conn=conn,
        sender_raw=sender_raw,
        subject_raw=subject_raw,
        body_raw=body_raw,
        source_type=source_type,
        commit=commit,
    )
    return queue_id


def _is_missing_or_nan(val: Any) -> bool:
    return val is None or (isinstance(val, float) and math.isnan(val))


def _coerce_optional_text(val: Any) -> str | None:
    if _is_missing_or_nan(val):
        return None
    return str(val)


def _extract_sender(row: dict[str, Any]) -> str:
    """Extract sender string from 'sender_raw' or fallback 'sender' key."""
    primary = row.get("sender_raw")
    if not _is_missing_or_nan(primary) and str(primary).strip() != "":
        return str(primary)
    fallback = row.get("sender")
    if not _is_missing_or_nan(fallback):
        return str(fallback)
    return ""


def ingest_batch_file(
    temp_upload_path: Path | str,
    conn: sqlite3.Connection,
    source_type: str = "PUBLIC_ANONYMIZED",
    allow_locked_test: bool = False,
    *,
    locked_dir: Path | None = None,
) -> BatchStageSummary:
    """Stream a temporary CSV/JSON upload into intake_queue and always unlink the temp file."""
    path = Path(temp_upload_path)
    assert_read_allowed(path, allow_locked_test=allow_locked_test, locked_dir=locked_dir)

    if not path.exists():
        raise FileNotFoundError(f"Batch upload file not found: {path}")

    get_hmac_secret()

    staged_count = 0
    total_redactions = 0
    row_errors: list[BatchRowError] = []

    try:
        if source_type not in SOURCE_TYPES:
            raise ValueError(
                f"Invalid source_type '{source_type}'; expected one of {SOURCE_TYPES}."
            )

        suffix = path.suffix.lower()
        if suffix not in {".csv", ".json"}:
            raise ValueError(f"Unsupported batch upload suffix '{suffix}'; expected .csv or .json.")

        if suffix == ".csv":
            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                rows_iter = list(reader)
        else:
            with path.open("r", encoding="utf-8-sig") as handle:
                payload = json.load(handle)
            if not isinstance(payload, list):
                raise ValueError("JSON batch upload must contain a top-level list of records.")
            rows_iter = payload

        for idx, row in enumerate(rows_iter, start=1):
            conn.execute("SAVEPOINT sp_row;")
            try:
                if not isinstance(row, dict):
                    raise TypeError("Batch row must be a JSON object/dictionary.")
                sender_val = _extract_sender(row)
                subject_val = row.get("subject")
                body_val = row.get("body")
                _, redactions = _stage_single_email_internal(
                    conn=conn,
                    sender_raw=sender_val,
                    subject_raw=_coerce_optional_text(subject_val),
                    body_raw=_coerce_optional_text(body_val),
                    source_type=source_type,
                    commit=False,
                )
                conn.execute("RELEASE SAVEPOINT sp_row;")
                staged_count += 1
                total_redactions += redactions
            except Exception as exc:
                conn.execute("ROLLBACK TO SAVEPOINT sp_row;")
                conn.execute("RELEASE SAVEPOINT sp_row;")
                row_errors.append(BatchRowError(row_index=idx, error_class=type(exc).__name__))

        conn.commit()
    finally:
        if path.exists():
            os.unlink(path)

    return BatchStageSummary(
        staged_count=staged_count,
        failed_rows=len(row_errors),
        total_redactions=total_redactions,
        temp_file_deleted=not path.exists(),
        row_errors=tuple(row_errors),
    )
