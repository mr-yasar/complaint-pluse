"""Unit tests for SQLite schema constraints, triggers, dedup key, and idempotency."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from core.db import get_connection, get_schema_counts, init_database


def _seed_officer_and_email(
    conn: sqlite3.Connection,
    *,
    sender_hash: str = "sender_hash_1",
    content_sha256: str = "sha_abc",
    time_bucket: str = "2026-12-18T10",
) -> tuple[int, int]:
    """Insert a minimal officer and ingested email row for FK-dependent tests."""
    existing_officer = conn.execute(
        "SELECT officer_id FROM officers WHERE username = 'officer1';"
    ).fetchone()
    if existing_officer is None:
        cur = conn.execute(
            """
            INSERT INTO officers (username, password_hash, full_name, role, department)
            VALUES ('officer1', 'pbkdf2_hash_placeholder', 'Officer One', 'OFFICER', 'IT_ACCESS');
            """
        )
        officer_id = int(cur.lastrowid)
    else:
        officer_id = int(existing_officer[0])

    cur_email = conn.execute(
        """
        INSERT INTO emails_ingested (
            sender_hash, content_sha256, time_bucket, received_at,
            is_it, gatekeeper_prob, source_type, pii_redaction_count
        )
        VALUES (?, ?, ?, '2026-12-18T10:05:00Z', 1, 0.95, 'PUBLIC_ANONYMIZED', 0);
        """,
        (sender_hash, content_sha256, time_bucket),
    )
    email_id = int(cur_email.lastrowid)
    conn.commit()
    return officer_id, email_id


def test_table_trigger_index_counts(tmp_path: Path) -> None:
    """Schema must create 13 tables, 2 triggers, 4 custom indexes and support idempotent re-init."""
    db_path = tmp_path / "test_pulse.db"
    init_database(db_path=db_path, reset=True)
    counts = get_schema_counts(db_path)
    assert counts["tables"] == 13
    assert counts["triggers"] == 2
    assert counts["indexes"] == 5

    # Idempotent re-initialization with reset=False must not fail
    init_database(db_path=db_path, reset=False)
    counts_after = get_schema_counts(db_path)
    assert counts_after == counts

    conn = get_connection(db_path)
    try:
        fk_enabled = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
        journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert fk_enabled == 1
        assert str(journal_mode).lower() == "wal"
    finally:
        conn.close()


def test_fk_rejects_orphan(tmp_path: Path) -> None:
    """Inserting into complaints with nonexistent email_id raises sqlite3.IntegrityError."""
    db_path = tmp_path / "fk_test.db"
    init_database(db_path=db_path)
    conn = get_connection(db_path)
    try:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO complaints (
                    email_id, masked_subject, masked_body, max_centroid_sim,
                    predicted_dept, routing_status, priority_level,
                    priority_score, priority_breakdown_json
                )
                VALUES (999999, 'Sub', 'Body', 0.85, 'IT_ACCESS', 'AUTO_ROUTED', 'P2', 0.70, '{}');
                """
            )
    finally:
        conn.close()


def test_model_version_weight_sum_check(tmp_path: Path) -> None:
    """Inserting model_versions with alpha+beta+gamma != 1.0 raises sqlite3.IntegrityError."""
    db_path = tmp_path / "weights_test.db"
    init_database(db_path=db_path)
    conn = get_connection(db_path)
    try:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO model_versions (
                    version_tag, embedding_model, classifier_type, calibrator_type,
                    clustering_k, alpha, beta, gamma,
                    tau_high, tau_margin, tau_multi, tau_conflict, tau_sop, tau_novelty,
                    rule_version, val_macro_f1, val_aurc, val_ece
                )
                VALUES (
                    'v1_bad', 'all-MiniLM-L6-v2', 'LogisticRegression', 'TemperatureScaling',
                    12, 0.5, 0.5, 0.5,
                    0.75, 0.15, 0.55, 0.35, 0.65, 0.45,
                    'rules_v1', 0.88, 0.05, 0.03
                );
                """
            )
    finally:
        conn.close()


def test_composite_dedup_allows_multi_sender_spike(tmp_path: Path) -> None:
    """4 distinct senders with identical content+hour succeed; duplicate same-sender fails."""
    db_path = tmp_path / "dedup_spike.db"
    init_database(db_path=db_path)
    conn = get_connection(db_path)
    try:
        for idx in range(1, 5):
            conn.execute(
                """
                INSERT INTO emails_ingested (
                    sender_hash, content_sha256, time_bucket, received_at,
                    is_it, gatekeeper_prob, source_type, pii_redaction_count
                )
                VALUES (?, 'vpn_is_down_sha256', '2026-12-18T14', '2026-12-18T14:10:00Z', 1, 0.99, 'MANUAL_UI', 0);
                """,
                (f"sender_{idx}",),
            )
        conn.commit()

        count = conn.execute("SELECT COUNT(*) FROM emails_ingested;").fetchone()[0]
        assert count == 4

        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO emails_ingested (
                    sender_hash, content_sha256, time_bucket, received_at,
                    is_it, gatekeeper_prob, source_type, pii_redaction_count
                )
                VALUES ('sender_1', 'vpn_is_down_sha256', '2026-12-18T14', '2026-12-18T14:20:00Z', 1, 0.99, 'MANUAL_UI', 0);
                """
            )
    finally:
        conn.close()


def test_audit_logs_immutable(tmp_path: Path) -> None:
    """Both UPDATE and DELETE on audit_logs abort with sqlite3.IntegrityError."""
    db_path = tmp_path / "audit_test.db"
    init_database(db_path=db_path)
    conn = get_connection(db_path)
    try:
        officer_id, email_id = _seed_officer_and_email(conn)
        cur_comp = conn.execute(
            """
            INSERT INTO complaints (
                email_id, masked_subject, masked_body, max_centroid_sim,
                predicted_dept, routing_status, priority_level,
                priority_score, priority_breakdown_json
            )
            VALUES (?, 'VPN error', 'VPN disconnects', 0.91, 'NETWORK', 'AUTO_ROUTED', 'P1', 0.92, '{}');
            """,
            (email_id,),
        )
        complaint_id = int(cur_comp.lastrowid)
        cur_log = conn.execute(
            """
            INSERT INTO audit_logs (
                complaint_id, officer_id, action_type, old_value, new_value, reason
            )
            VALUES (?, ?, 'OVERRIDE_DEPT', 'APPLICATION', 'NETWORK', 'Root cause is DNS');
            """,
            (complaint_id, officer_id),
        )
        log_id = int(cur_log.lastrowid)
        conn.commit()

        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute(
                "UPDATE audit_logs SET reason = 'tampered' WHERE log_id = ?;",
                (log_id,),
            )

        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute(
                "DELETE FROM audit_logs WHERE log_id = ?;",
                (log_id,),
            )
    finally:
        conn.close()
