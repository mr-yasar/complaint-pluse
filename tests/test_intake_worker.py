"""Adversarial unit tests for crash-recoverable, spike-safe intake worker."""

from __future__ import annotations

from pathlib import Path

import pytest

from core.db import db_session, get_connection, init_database
from core.intake_staging import stage_single_email
from core.intake_worker import (
    compute_time_bucket,
    process_intake_batch,
    reclaim_stale_processing_rows,
)


def _always_it(_subj: str, _body: str) -> tuple[int, float]:
    return 1, 0.96


def test_50_sender_vpn_outage_spike_all_preserved(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """50 distinct senders reporting identical 'VPN is down' in the same UTC hour all ingest."""
    monkeypatch.setenv("CP_HMAC_SECRET", "0123456789abcdef0123456789abcdef")
    db_path = tmp_path / "spike50.db"
    init_database(db_path=db_path, reset=True)

    with db_session(db_path) as conn:
        for idx in range(50):
            stage_single_email(
                conn,
                sender_raw=f"employee{idx}@nexora.in",
                subject_raw="VPN is down",
                body_raw="Cannot connect to corporate VPN gateway.",
                source_type="MANUAL_UI",
                commit=False,
            )
        conn.execute("UPDATE intake_queue SET created_at = '2026-12-18 14:05:00';")

    with db_session(db_path) as conn:
        result = process_intake_batch(conn, gatekeeper_fn=_always_it, batch_size=100)
        assert result.polled == 50
        assert result.ingested == 50
        assert result.duplicates_skipped == 0
        assert result.failed == 0
        total_emails = conn.execute("SELECT COUNT(*) FROM emails_ingested;").fetchone()[0]
        assert total_emails == 50


def test_same_sender_double_submit_gracefully_deduplicated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Same sender submitting identical text in the same UTC hour skips duplicate cleanly."""
    monkeypatch.setenv("CP_HMAC_SECRET", "0123456789abcdef0123456789abcdef")
    db_path = tmp_path / "double_submit.db"
    init_database(db_path=db_path, reset=True)

    with db_session(db_path) as conn:
        for _ in range(2):
            stage_single_email(
                conn,
                sender_raw="alice@nexora.in",
                subject_raw="VPN is down",
                body_raw="VPN tunnel refuses connection.",
                source_type="MANUAL_UI",
                commit=False,
            )
        conn.execute("UPDATE intake_queue SET created_at = '2026-12-18 10:15:00';")

    with db_session(db_path) as conn:
        result = process_intake_batch(conn, gatekeeper_fn=_always_it, batch_size=10)
        assert result.ingested == 1
        assert result.duplicates_skipped == 1
        assert result.failed == 0
        assert result.retried == 0
        statuses = [
            r["status"]
            for r in conn.execute("SELECT status FROM intake_queue ORDER BY queue_id;").fetchall()
        ]
        assert statuses == ["DONE", "DONE"]


def test_same_sender_different_hour_bucket_both_ingested(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Same sender submitting identical text in different UTC hours ingests both rows."""
    monkeypatch.setenv("CP_HMAC_SECRET", "0123456789abcdef0123456789abcdef")
    db_path = tmp_path / "two_hours.db"
    init_database(db_path=db_path, reset=True)

    with db_session(db_path) as conn:
        q1 = stage_single_email(conn, "alice@nexora.in", "VPN is down", "Tunnel down.", commit=False)
        q2 = stage_single_email(conn, "alice@nexora.in", "VPN is down", "Tunnel down.", commit=False)
        conn.execute("UPDATE intake_queue SET created_at = '2026-12-18 10:15:00' WHERE queue_id = ?;", (q1,))
        conn.execute("UPDATE intake_queue SET created_at = '2026-12-18 11:15:00' WHERE queue_id = ?;", (q2,))

    with db_session(db_path) as conn:
        result = process_intake_batch(conn, gatekeeper_fn=_always_it, batch_size=10)
        assert result.ingested == 2
        assert result.duplicates_skipped == 0
        buckets = [
            r["time_bucket"]
            for r in conn.execute("SELECT time_bucket FROM emails_ingested ORDER BY email_id;").fetchall()
        ]
        assert buckets == ["2026-12-18T10", "2026-12-18T11"]


def test_time_bucket_utc_conversion_from_ist_offset() -> None:
    """IST (+05:30) and SQLite UTC timestamps both normalize accurately to UTC 'YYYY-MM-DDTHH'."""
    assert compute_time_bucket("2026-12-18T20:05:10+05:30") == "2026-12-18T14"
    assert compute_time_bucket("2026-12-18 14:35:10") == "2026-12-18T14"
    assert compute_time_bucket("2026-12-18T14:35:10Z") == "2026-12-18T14"


def test_sanitized_error_never_leaks_exception_message_to_disk(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RuntimeError message secrets never touch intake_queue or raw SQLite/WAL bytes."""
    monkeypatch.setenv("CP_HMAC_SECRET", "0123456789abcdef0123456789abcdef")
    db_path = tmp_path / "sanitized_err.db"
    init_database(db_path=db_path, reset=True)

    with db_session(db_path) as conn:
        stage_single_email(conn, "alice@nexora.in", "Okta", "MFA timeout", commit=False)

    def _exploding_gatekeeper(_subj: str, _body: str) -> tuple[int, float]:
        raise RuntimeError("LEAK_CANARY_PASSWORD_998877")

    conn = get_connection(db_path)
    try:
        res = process_intake_batch(conn, gatekeeper_fn=_exploding_gatekeeper, batch_size=10)
        assert res.retried == 1
        assert res.failed == 0
        row = conn.execute("SELECT status, error_class, error_hash FROM intake_queue;").fetchone()
        assert row["status"] == "PENDING"
        assert row["error_class"] == "RuntimeError"
        assert len(row["error_hash"]) == 16
    finally:
        conn.close()

    disk_bytes = bytearray()
    for candidate in (db_path, Path(f"{db_path}-wal"), Path(f"{db_path}-shm")):
        if candidate.exists():
            disk_bytes.extend(candidate.read_bytes())

    assert b"LEAK_CANARY_PASSWORD_998877" not in disk_bytes


def test_retry_exhaustion_transitions_pending_to_failed_at_3(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Row retries at 1 and 2, transitions to FAILED at 3, and is skipped on run 4."""
    monkeypatch.setenv("CP_HMAC_SECRET", "0123456789abcdef0123456789abcdef")
    db_path = tmp_path / "retries.db"
    init_database(db_path=db_path, reset=True)

    with db_session(db_path) as conn:
        stage_single_email(conn, "alice@nexora.in", "App crash", "HTTP 500 error", commit=False)

    def _bad_gatekeeper(_subj: str, _body: str) -> tuple[int, float]:
        raise ValueError("secret_never_logged")

    with db_session(db_path) as conn:
        r1 = process_intake_batch(conn, gatekeeper_fn=_bad_gatekeeper, max_retries=3)
        assert (r1.retried, r1.failed) == (1, 0)
        row1 = conn.execute("SELECT status, retry_count FROM intake_queue;").fetchone()
        assert (row1["status"], row1["retry_count"]) == ("PENDING", 1)

        r2 = process_intake_batch(conn, gatekeeper_fn=_bad_gatekeeper, max_retries=3)
        assert (r2.retried, r2.failed) == (1, 0)
        row2 = conn.execute("SELECT status, retry_count FROM intake_queue;").fetchone()
        assert (row2["status"], row2["retry_count"]) == ("PENDING", 2)

        r3 = process_intake_batch(conn, gatekeeper_fn=_bad_gatekeeper, max_retries=3)
        assert (r3.retried, r3.failed) == (0, 1)
        row3 = conn.execute("SELECT status, retry_count FROM intake_queue;").fetchone()
        assert (row3["status"], row3["retry_count"]) == ("FAILED", 3)

        r4 = process_intake_batch(conn, gatekeeper_fn=_bad_gatekeeper, max_retries=3)
        assert r4.polled == 0


def test_invalid_gatekeeper_probability_triggers_sanitized_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Out-of-range or NaN gatekeeper probability triggers ValueError and sanitized retry."""
    monkeypatch.setenv("CP_HMAC_SECRET", "0123456789abcdef0123456789abcdef")
    db_path = tmp_path / "bad_prob.db"
    init_database(db_path=db_path, reset=True)

    with db_session(db_path) as conn:
        stage_single_email(conn, "a@nexora.in", "Sub 1", "Body 1", commit=False)
        stage_single_email(conn, "b@nexora.in", "Sub 2", "Body 2", commit=False)

    outputs = iter([(1, 1.5), (1, float("nan"))])
    with db_session(db_path) as conn:
        res = process_intake_batch(conn, gatekeeper_fn=lambda _s, _b: next(outputs))
        assert res.retried == 2
        assert res.ingested == 0
        classes = [r["error_class"] for r in conn.execute("SELECT error_class FROM intake_queue;").fetchall()]
        assert classes == ["ValueError", "ValueError"]


def test_non_it_quarantine_tracked_accurately(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """2 IT + 3 Non-IT rows yield ingested=5, quarantined_non_it=3, and exact DB flags."""
    monkeypatch.setenv("CP_HMAC_SECRET", "0123456789abcdef0123456789abcdef")
    db_path = tmp_path / "quarantine.db"
    init_database(db_path=db_path, reset=True)

    with db_session(db_path) as conn:
        for idx, subj in enumerate(["IT VPN", "IT MFA", "Invoice 1", "Invoice 2", "Training"]):
            stage_single_email(conn, f"u{idx}@nexora.in", subj, f"Details for {subj}", commit=False)

    def _gk(subj: str, _body: str) -> tuple[int, float]:
        return (1, 0.92) if subj.startswith("IT ") else (0, 0.12)

    with db_session(db_path) as conn:
        res = process_intake_batch(conn, gatekeeper_fn=_gk)
        assert res.ingested == 5
        assert res.quarantined_non_it == 3
        it_count = conn.execute("SELECT COUNT(*) FROM emails_ingested WHERE is_it = 1;").fetchone()[0]
        non_it_count = conn.execute("SELECT COUNT(*) FROM emails_ingested WHERE is_it = 0;").fetchone()[0]
        assert it_count == 2
        assert non_it_count == 3


def test_reclaim_stale_processing_rows_recovers_crashed_worker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stale PROCESSING row is reclaimed to PENDING and ingested on the next batch."""
    monkeypatch.setenv("CP_HMAC_SECRET", "0123456789abcdef0123456789abcdef")
    db_path = tmp_path / "stale_recover.db"
    init_database(db_path=db_path, reset=True)

    with db_session(db_path) as conn:
        qid = stage_single_email(conn, "alice@nexora.in", "DNS down", "Cannot resolve host", commit=False)
        conn.execute(
            """
            UPDATE intake_queue
            SET status = 'PROCESSING',
                created_at = datetime('now', '-30 minutes')
            WHERE queue_id = ?;
            """,
            (qid,),
        )

    with db_session(db_path) as conn:
        reclaimed = reclaim_stale_processing_rows(conn, stale_after_minutes=15, max_retries=3)
        assert reclaimed == 1
        row = conn.execute("SELECT status, retry_count, error_class FROM intake_queue WHERE queue_id = ?;", (qid,)).fetchone()
        assert (row["status"], row["retry_count"], row["error_class"]) == (
            "PENDING",
            1,
            "StaleProcessingTimeout",
        )

        res = process_intake_batch(conn, gatekeeper_fn=_always_it)
        assert res.ingested == 1
        assert conn.execute("SELECT status FROM intake_queue WHERE queue_id = ?;", (qid,)).fetchone()["status"] == "DONE"


def test_batch_size_limit_and_fifo_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """batch_size=4 processes exact first 4 FIFO rows and leaves 6 PENDING."""
    monkeypatch.setenv("CP_HMAC_SECRET", "0123456789abcdef0123456789abcdef")
    db_path = tmp_path / "fifo_limit.db"
    init_database(db_path=db_path, reset=True)

    with db_session(db_path) as conn:
        for idx in range(10):
            qid = stage_single_email(
                conn,
                f"u{idx}@nexora.in",
                f"Ticket {idx:02d}",
                f"Body {idx:02d}",
                commit=False,
            )
            conn.execute(
                "UPDATE intake_queue SET created_at = datetime('2026-12-18 10:00:00', ?) WHERE queue_id = ?;",
                (f"+{idx} minutes", qid),
            )

    with db_session(db_path) as conn:
        res = process_intake_batch(conn, gatekeeper_fn=_always_it, batch_size=4)
        assert res.polled == 4
        assert res.ingested == 4

        done_ids = [
            r["queue_id"]
            for r in conn.execute("SELECT queue_id FROM intake_queue WHERE status = 'DONE' ORDER BY queue_id;").fetchall()
        ]
        pending_count = conn.execute("SELECT COUNT(*) FROM intake_queue WHERE status = 'PENDING';").fetchone()[0]
        assert done_ids == [1, 2, 3, 4]
        assert pending_count == 6
