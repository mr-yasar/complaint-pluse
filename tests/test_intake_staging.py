"""Adversarial tests for RAM-only intake staging, disk-byte PII audit, and temp cleanup."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from core.db import db_session, get_connection, init_database
from core.intake_staging import ingest_batch_file, stage_single_email


def test_stage_single_email_zero_raw_pii_on_disk_bytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Raw canary PII secrets must never appear anywhere in SQLite DB/WAL/SHM disk bytes."""
    monkeypatch.setenv("CP_HMAC_SECRET", "0123456789abcdef0123456789abcdef")
    db_path = tmp_path / "staging_audit.db"
    init_database(db_path=db_path, reset=True)

    canary_sender = "canary.alice@nexora.in"
    canary_email = "reply.bob@nexora.in"
    canary_jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJjYW5hcnkifQ.sigCanary9988"
    canary_pwd = "CanaryPass#88!"
    canary_ip = "10.99.88.77"
    canary_emp = "EMP-77889"
    canary_phone = "+91 98765 11223"

    conn = get_connection(db_path)
    try:
        queue_id = stage_single_email(
            conn=conn,
            sender_raw=canary_sender,
            subject_raw=f"Urgent token issue for {canary_emp}",
            body_raw=(
                f"<p>Token {canary_jwt} failed. Temporary password is {canary_pwd}. "
                f"Contact {canary_email} from host {canary_ip}:8443, callback {canary_phone}.</p>"
            ),
            source_type="MANUAL_UI",
        )
        assert queue_id >= 1
        row = conn.execute("SELECT * FROM intake_queue WHERE queue_id = ?;", (queue_id,)).fetchone()
        assert row["status"] == "PENDING"
        assert row["pii_redaction_count"] == 6
        assert "[IP_ADDR]:8443" in row["masked_body"]
    finally:
        conn.close()

    disk_bytes = bytearray()
    for candidate in (db_path, Path(f"{db_path}-wal"), Path(f"{db_path}-shm")):
        if candidate.exists():
            disk_bytes.extend(candidate.read_bytes())

    for secret in (
        canary_sender,
        canary_email,
        canary_jwt,
        canary_pwd,
        canary_ip,
        canary_emp,
        canary_phone,
    ):
        assert secret.encode("utf-8") not in disk_bytes
        assert secret.lower().encode("utf-8") not in disk_bytes


def test_batch_csv_utf8_bom_and_partial_bad_row_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """UTF-8 BOM CSV stages valid rows, isolates bad rows via savepoints, and unlinks temp CSV."""
    monkeypatch.setenv("CP_HMAC_SECRET", "0123456789abcdef0123456789abcdef")
    db_path = tmp_path / "batch_csv.db"
    init_database(db_path=db_path, reset=True)

    csv_path = tmp_path / "upload_bom.csv"
    csv_content = (
        "sender_raw,subject,body\n"
        "a@nexora.in,VPN drop,Disconnects from 10.1.2.3\n"
        ",Missing sender,Secret body text\n"
        "b@nexora.in,   ,   \n"
        "c@nexora.in,Okta MFA,Reset requested for EMP-12345\n"
        "d@nexora.in,ERP 500,Call +91 98765 43210\n"
    )
    csv_path.write_bytes(b"\xef\xbb\xbf" + csv_content.encode("utf-8"))

    with db_session(db_path) as conn:
        summary = ingest_batch_file(csv_path, conn=conn, source_type="PUBLIC_ANONYMIZED")

    assert summary.staged_count == 3
    assert summary.failed_rows == 2
    assert summary.total_redactions == 3
    assert summary.temp_file_deleted is True
    assert not csv_path.exists()
    assert len(summary.row_errors) == 2
    assert [err.row_index for err in summary.row_errors] == [2, 3]
    assert all(err.error_class == "ValueError" for err in summary.row_errors)

    with db_session(db_path) as conn:
        count = conn.execute("SELECT COUNT(*) FROM intake_queue;").fetchone()[0]
        assert count == 3


def test_batch_json_staging_and_temp_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Valid JSON list batch stages all rows and deletes the temporary upload file."""
    monkeypatch.setenv("CP_HMAC_SECRET", "0123456789abcdef0123456789abcdef")
    db_path = tmp_path / "batch_json.db"
    init_database(db_path=db_path, reset=True)

    json_path = tmp_path / "upload.json"
    json_path.write_text(
        json.dumps(
            [
                {
                    "sender": "u1@nexora.in",
                    "subject": "SSO login fail",
                    "body": "Contact u1@nexora.in on 10.2.3.4",
                },
                {
                    "sender_raw": "u2@nexora.in",
                    "subject": "DNS timeout",
                    "body": "Internal resolver failed.",
                },
            ]
        ),
        encoding="utf-8",
    )

    with db_session(db_path) as conn:
        summary = ingest_batch_file(json_path, conn=conn, source_type="SYNTHETIC_CONTROLLED")

    assert summary.staged_count == 2
    assert summary.failed_rows == 0
    assert summary.total_redactions == 2
    assert summary.temp_file_deleted is True
    assert not json_path.exists()


def test_corrupted_json_still_deletes_temp_file_in_finally(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Malformed JSON raises JSONDecodeError AND still deletes the temp file via finally."""
    monkeypatch.setenv("CP_HMAC_SECRET", "0123456789abcdef0123456789abcdef")
    db_path = tmp_path / "bad_json.db"
    init_database(db_path=db_path, reset=True)

    bad_json = tmp_path / "corrupt.json"
    bad_json.write_text("{not valid json [", encoding="utf-8")

    with db_session(db_path) as conn:
        with pytest.raises(json.JSONDecodeError):
            ingest_batch_file(bad_json, conn=conn, source_type="MANUAL_UI")

    assert not bad_json.exists()


def test_locked_test_path_raises_permission_error_and_does_not_delete_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Firewall rejects locked_test path with PermissionError without deleting the file."""
    monkeypatch.setenv("CP_HMAC_SECRET", "0123456789abcdef0123456789abcdef")
    db_path = tmp_path / "locked_guard.db"
    init_database(db_path=db_path, reset=True)

    locked_dir = tmp_path / "data" / "locked_test"
    locked_dir.mkdir(parents=True)
    sealed_csv = locked_dir / "test_balanced.csv"
    sealed_csv.write_text("sender_raw,subject,body\na@b.com,Sub,Body\n", encoding="utf-8")

    with db_session(db_path) as conn:
        with pytest.raises(PermissionError):
            ingest_batch_file(
                sealed_csv,
                conn=conn,
                source_type="PUBLIC_ANONYMIZED",
                allow_locked_test=False,
                locked_dir=locked_dir,
            )

    assert sealed_csv.exists()


def test_invalid_source_type_and_empty_email_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unknown source_type and empty cleaned subject+body raise ValueError."""
    monkeypatch.setenv("CP_HMAC_SECRET", "0123456789abcdef0123456789abcdef")
    db_path = tmp_path / "invalid_inputs.db"
    init_database(db_path=db_path, reset=True)

    with db_session(db_path) as conn:
        with pytest.raises(ValueError, match="Invalid source_type"):
            stage_single_email(conn, "u@nexora.in", "Sub", "Body", source_type="UNKNOWN_SOURCE")

        with pytest.raises(ValueError, match="cannot both be empty"):
            stage_single_email(conn, "u@nexora.in", "   ", "<div>   </div>", source_type="MANUAL_UI")


def test_missing_hmac_secret_fails_fast_without_inserting_row(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing CP_HMAC_SECRET raises RuntimeError immediately and leaves intake_queue empty."""
    monkeypatch.delenv("CP_HMAC_SECRET", raising=False)
    db_path = tmp_path / "no_secret.db"
    init_database(db_path=db_path, reset=True)

    with db_session(db_path) as conn:
        with pytest.raises(RuntimeError, match="CP_HMAC_SECRET must be set"):
            stage_single_email(conn, "u@nexora.in", "VPN", "VPN down", source_type="MANUAL_UI")

    with db_session(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM intake_queue;").fetchone()[0] == 0


def test_stage_single_email_works_inside_db_session_context_manager(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """stage_single_email(..., commit=False) commits cleanly via db_session() and rolls back on error."""
    monkeypatch.setenv("CP_HMAC_SECRET", "0123456789abcdef0123456789abcdef")
    db_path = tmp_path / "session_tx.db"
    init_database(db_path=db_path, reset=True)

    with db_session(db_path) as conn:
        qid = stage_single_email(
            conn,
            "alice@nexora.in",
            "App crash",
            "Error HTTP 500 on 10.1.1.10",
            source_type="MANUAL_UI",
            commit=False,
        )
        assert qid == 1

    with pytest.raises(RuntimeError, match="simulated failure"):
        with db_session(db_path) as conn:
            stage_single_email(
                conn,
                "bob@nexora.in",
                "Rollback test",
                "Should roll back",
                source_type="MANUAL_UI",
                commit=False,
            )
            raise RuntimeError("simulated failure")

    with db_session(db_path) as conn:
        rows = conn.execute("SELECT COUNT(*) FROM intake_queue;").fetchone()[0]
        assert rows == 1
