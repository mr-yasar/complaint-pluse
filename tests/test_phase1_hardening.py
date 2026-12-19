"""Deep stress, lifecycle, firewall, and subprocess CLI hardening tests for Phase 1."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from config.settings import ALL_CLASSES, PROJECT_ROOT
from core.data_validator import (
    validate_canonical_df,
    validate_pii_entities_column,
    validate_sop_gold_pairs,
)
from core.db import db_session, get_schema_counts, init_database
from core.guards import assert_read_allowed, is_under_locked_test, safe_read_csv


@pytest.fixture(autouse=True)
def _restore_readonly_permissions(tmp_path: Path):
    """Ensure any 0o444 sealed files in tmp_path become writable before pytest teardown."""
    yield
    if tmp_path.exists():
        for path in tmp_path.rglob("*"):
            if path.is_file():
                os.chmod(path, 0o666)


def _canonical_row(
    idx: int,
    *,
    department: str = "IT_ACCESS",
    priority_level: str = "P2",
    is_multi_issue: int = 0,
    is_hard_negative: int = 0,
    source_type: str = "PUBLIC_ANONYMIZED",
    generation_method: str = "REAL_PUBLIC",
    template_id: str = "",
    sub_issue_id: str = "",
    novelty_split_tag: str = "KNOWN",
    subject: str | None = None,
    body: str | None = None,
) -> dict:
    """Build one valid canonical row."""
    return {
        "email_id": f"HRD_{idx:04d}",
        "sender_raw": f"user{idx}@example.edu",
        "subject": subject or f"Ticket {idx} {department}",
        "body": body or f"Detailed support issue {idx} for {department}.",
        "department": department,
        "priority_level": priority_level,
        "is_multi_issue": is_multi_issue,
        "is_hard_negative": is_hard_negative,
        "source_type": source_type,
        "generation_method": generation_method,
        "template_id": template_id,
        "sub_issue_id": sub_issue_id,
        "novelty_split_tag": novelty_split_tag,
    }


def test_full_13_table_downstream_lifecycle_roundtrip(tmp_path: Path) -> None:
    """Exercise all 13 tables, 384-D float32 BLOB roundtrips, NULL FKs, JSON payloads, and triggers."""
    db_path = tmp_path / "lifecycle.db"
    init_database(db_path=db_path, reset=True)
    counts = get_schema_counts(db_path)
    assert counts == {"tables": 13, "triggers": 2, "indexes": 5}

    centroid_vec = np.linspace(-1.0, 1.0, 384, dtype=np.float32)
    sop_vec = np.linspace(0.5, -0.5, 384, dtype=np.float32)

    with db_session(db_path) as conn:
        # 1. officers
        officer_id = int(
            conn.execute(
                """
                INSERT INTO officers (username, password_hash, full_name, role, department)
                VALUES ('admin_1', 'scrypt_hash_val', 'Admin User', 'ADMIN', 'ALL');
                """
            ).lastrowid
        )

        # 2. intake_queue (masked only)
        queue_id_1 = int(
            conn.execute(
                """
                INSERT INTO intake_queue (
                    sender_hash, masked_subject, masked_body,
                    pii_redaction_count, pii_types_json, source_type, status
                )
                VALUES ('hmac_sender_a', 'Okta MFA lock', 'Token for [EMP_ID] rejected', 1, '{"EMP_ID": 1}', 'MANUAL_UI', 'DONE');
                """
            ).lastrowid
        )
        queue_id_2 = int(
            conn.execute(
                """
                INSERT INTO intake_queue (
                    sender_hash, masked_subject, masked_body,
                    pii_redaction_count, pii_types_json, source_type, status
                )
                VALUES ('hmac_sender_b', 'Novel XR headset auth', 'Unseen SSO error on headset', 0, '{}', 'SYNTHETIC_CONTROLLED', 'DONE');
                """
            ).lastrowid
        )

        # 3. emails_ingested
        email_id_1 = int(
            conn.execute(
                """
                INSERT INTO emails_ingested (
                    queue_id, sender_hash, content_sha256, time_bucket, received_at,
                    is_it, gatekeeper_prob, source_type, pii_redaction_count
                )
                VALUES (?, 'hmac_sender_a', 'sha_a', '2026-12-18T12', '2026-12-18T12:05:00Z', 1, 0.98, 'MANUAL_UI', 1);
                """,
                (queue_id_1,),
            ).lastrowid
        )
        email_id_2 = int(
            conn.execute(
                """
                INSERT INTO emails_ingested (
                    queue_id, sender_hash, content_sha256, time_bucket, received_at,
                    is_it, gatekeeper_prob, source_type, pii_redaction_count
                )
                VALUES (?, 'hmac_sender_b', 'sha_b', '2026-12-18T12', '2026-12-18T12:06:00Z', 1, 0.91, 'SYNTHETIC_CONTROLLED', 0);
                """,
                (queue_id_2,),
            ).lastrowid
        )

        # 4. model_versions
        model_version_id = int(
            conn.execute(
                """
                INSERT INTO model_versions (
                    version_tag, embedding_model, classifier_type, calibrator_type,
                    clustering_k, alpha, beta, gamma,
                    tau_high, tau_margin, tau_multi, tau_conflict, tau_sop, tau_novelty,
                    rule_version, val_macro_f1, val_aurc, val_ece, is_active, approved_by_officer_id
                )
                VALUES (
                    'v1.0.0', 'all-MiniLM-L6-v2', 'LogisticRegression', 'TemperatureScaling',
                    12, 0.55, 0.25, 0.20,
                    0.75, 0.15, 0.55, 0.35, 0.65, 0.45,
                    'rules_v1', 0.89, 0.04, 0.02, 1, ?
                );
                """,
                (officer_id,),
            ).lastrowid
        )

        # 5. clusters (384-D float32 centroid_blob)
        cluster_id = int(
            conn.execute(
                """
                INSERT INTO clusters (
                    model_version_id, cluster_index, label_name, status,
                    dept_dist_json, member_count, centroid_blob
                )
                VALUES (?, 0, 'MFA_LOCKOUT', 'VALIDATED', '{"IT_ACCESS": 0.95}', 42, ?);
                """,
                (model_version_id, sqlite3.Binary(centroid_vec.tobytes())),
            ).lastrowid
        )

        # 6. complaints (AUTO_ROUTED with cluster + EMERGING_CANDIDATE with cluster_id=NULL)
        comp_id_1 = int(
            conn.execute(
                """
                INSERT INTO complaints (
                    email_id, masked_subject, masked_body, cluster_id, max_centroid_sim,
                    predicted_dept, final_dept, routing_status, priority_level,
                    priority_score, priority_breakdown_json, assigned_officer_id
                )
                VALUES (?, 'Okta MFA lock', 'Token for [EMP_ID] rejected', ?, 0.89,
                        'IT_ACCESS', 'IT_ACCESS', 'AUTO_ROUTED', 'P2', 0.72,
                        '{"impact": 3, "urgency": 3, "affected": 2}', ?);
                """,
                (email_id_1, cluster_id, officer_id),
            ).lastrowid
        )
        comp_id_2 = int(
            conn.execute(
                """
                INSERT INTO complaints (
                    email_id, masked_subject, masked_body, cluster_id, max_centroid_sim,
                    predicted_dept, routing_status, priority_level,
                    priority_score, priority_breakdown_json
                )
                VALUES (?, 'Novel XR headset auth', 'Unseen SSO error on headset', NULL, 0.31,
                        'IT_ACCESS', 'EMERGING_CANDIDATE', 'P3', 0.45,
                        '{"impact": 2, "urgency": 2, "affected": 1}');
                """,
                (email_id_2,),
            ).lastrowid
        )

        # 7. routing_decisions
        conn.execute(
            """
            INSERT INTO routing_decisions (
                complaint_id, model_version_id, p_scores_json, s_scores_json,
                r_scores_json, rule_hits_json, crs_scores_json, triggered_gate, routing_reason
            )
            VALUES (
                ?, ?, '{"IT_ACCESS": 0.91}', '{"IT_ACCESS": 0.88}',
                '{"IT_ACCESS": 0.80}', '["R_MFA_LOCK"]', '{"IT_ACCESS": 0.88}',
                'HIGH_CONFIDENCE_AUTO', 'CRS >= tau_high and margin >= tau_margin'
            );
            """,
            (comp_id_1, model_version_id),
        )

        # 8. spike_alerts
        conn.execute(
            """
            INSERT INTO spike_alerts (
                cluster_id, window_start, window_end, unique_sender_count,
                raw_email_count, baseline_mean, baseline_std, z_score, status, acknowledged_by_officer_id
            )
            VALUES (?, '2026-12-18T11:00:00Z', '2026-12-18T12:00:00Z', 8, 10, 1.5, 0.8, 3.75, 'ACKNOWLEDGED', ?);
            """,
            (cluster_id, officer_id),
        )

        # 9. sops (active + expired)
        sop_id_active = int(
            conn.execute(
                """
                INSERT INTO sops (
                    department, title, content, version, effective_date, expiry_date, is_approved, embedding_blob
                )
                VALUES ('IT_ACCESS', 'Okta MFA Reset', 'Verify identity then reset factor.', '1.0',
                        '2026-01-01', '2027-12-31', 1, ?);
                """,
                (sqlite3.Binary(sop_vec.tobytes()),),
            ).lastrowid
        )
        conn.execute(
            """
            INSERT INTO sops (
                department, title, content, version, effective_date, expiry_date, is_approved, embedding_blob
            )
            VALUES ('NETWORK', 'Legacy VPN Client', 'Deprecated profile steps.', '0.9',
                    '2024-01-01', '2025-01-01', 0, ?);
            """,
            (sqlite3.Binary(sop_vec.tobytes()),),
        )

        # 10. reply_drafts (TEMPLATE_GROUNDED with sop_id AND ABSTAINED_SAFE with sop_id=NULL)
        conn.execute(
            """
            INSERT INTO reply_drafts (
                complaint_id, sop_id, sop_version, similarity_score,
                draft_mode, draft_text, officer_approved, approved_by_officer_id
            )
            VALUES (?, ?, '1.0', 0.84, 'TEMPLATE_GROUNDED', 'Please reset your MFA token.', 1, ?);
            """,
            (comp_id_1, sop_id_active, officer_id),
        )
        conn.execute(
            """
            INSERT INTO reply_drafts (
                complaint_id, sop_id, sop_version, similarity_score,
                draft_mode, draft_text, officer_approved
            )
            VALUES (?, NULL, NULL, 0.28, 'ABSTAINED_SAFE', 'Escalated to specialist team.', 0);
            """,
            (comp_id_2,),
        )

        # 11. audit_logs
        log_id = int(
            conn.execute(
                """
                INSERT INTO audit_logs (
                    complaint_id, officer_id, action_type, old_value, new_value, reason
                )
                VALUES (?, ?, 'APPROVE_DRAFT', 'PENDING', 'APPROVED', 'Matched Okta SOP');
                """,
                (comp_id_1, officer_id),
            ).lastrowid
        )

        # 12. feedback_queue
        conn.execute(
            """
            INSERT INTO feedback_queue (
                complaint_id, officer_id, corrected_dept, corrected_priority, used_for_retraining, retrained_model_version_id
            )
            VALUES (?, ?, 'IT_ACCESS', 'P2', 0, NULL);
            """,
            (comp_id_2, officer_id),
        )

        # 13. drift_snapshots
        conn.execute(
            """
            INSERT INTO drift_snapshots (
                model_version_id, window_end, sample_size, override_rate,
                mean_crs_confidence, novelty_rate, cluster_psi, drift_status
            )
            VALUES (?, '2026-12-18T12:00:00Z', 100, 0.04, 0.83, 0.03, 0.08, 'NORMAL');
            """,
            (model_version_id,),
        )

    # Read back in a fresh session and verify BLOB roundtrip, JSON parsing, NULL FKs, and audit triggers
    with db_session(db_path) as conn:
        row_c = conn.execute("SELECT centroid_blob FROM clusters WHERE cluster_id = ?;", (cluster_id,)).fetchone()
        restored_centroid = np.frombuffer(row_c["centroid_blob"], dtype=np.float32)
        assert restored_centroid.shape == (384,)
        assert np.array_equal(restored_centroid, centroid_vec)

        row_s = conn.execute("SELECT embedding_blob FROM sops WHERE sop_id = ?;", (sop_id_active,)).fetchone()
        restored_sop = np.frombuffer(row_s["embedding_blob"], dtype=np.float32)
        assert restored_sop.shape == (384,)
        assert np.array_equal(restored_sop, sop_vec)

        emerging = conn.execute(
            "SELECT cluster_id, routing_status FROM complaints WHERE complaint_id = ?;", (comp_id_2,)
        ).fetchone()
        assert emerging["cluster_id"] is None
        assert emerging["routing_status"] == "EMERGING_CANDIDATE"

        abstained = conn.execute(
            "SELECT sop_id, draft_mode FROM reply_drafts WHERE complaint_id = ?;", (comp_id_2,)
        ).fetchone()
        assert abstained["sop_id"] is None
        assert abstained["draft_mode"] == "ABSTAINED_SAFE"

        decision = conn.execute(
            "SELECT crs_scores_json FROM routing_decisions WHERE complaint_id = ?;", (comp_id_1,)
        ).fetchone()
        assert json.loads(decision["crs_scores_json"])["IT_ACCESS"] == 0.88

        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute("UPDATE audit_logs SET reason = 'edit' WHERE log_id = ?;", (log_id,))
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute("DELETE FROM audit_logs WHERE log_id = ?;", (log_id,))


def test_single_active_model_version_and_unique_cluster_index_enforced(tmp_path: Path) -> None:
    """Only one model_versions row may have is_active=1; duplicate (model_version_id, cluster_index) fails."""
    db_path = tmp_path / "active_model.db"
    init_database(db_path=db_path, reset=True)

    with db_session(db_path) as conn:
        mv1 = int(
            conn.execute(
                """
                INSERT INTO model_versions (
                    version_tag, embedding_model, classifier_type, calibrator_type,
                    clustering_k, alpha, beta, gamma,
                    tau_high, tau_margin, tau_multi, tau_conflict, tau_sop, tau_novelty,
                    rule_version, val_macro_f1, val_aurc, val_ece, is_active
                )
                VALUES ('v1', 'all-MiniLM-L6-v2', 'LR', 'Temp', 10, 0.5, 0.3, 0.2,
                        0.75, 0.15, 0.55, 0.35, 0.65, 0.45, 'rules_v1', 0.85, 0.05, 0.03, 1);
                """
            ).lastrowid
        )
        # Archived versions (is_active = 0) may coexist freely
        for tag in ("v0_arch1", "v0_arch2"):
            conn.execute(
                """
                INSERT INTO model_versions (
                    version_tag, embedding_model, classifier_type, calibrator_type,
                    clustering_k, alpha, beta, gamma,
                    tau_high, tau_margin, tau_multi, tau_conflict, tau_sop, tau_novelty,
                    rule_version, val_macro_f1, val_aurc, val_ece, is_active
                )
                VALUES (?, 'all-MiniLM-L6-v2', 'LR', 'Temp', 10, 0.5, 0.3, 0.2,
                        0.75, 0.15, 0.55, 0.35, 0.65, 0.45, 'rules_v1', 0.82, 0.06, 0.04, 0);
                """,
                (tag,),
            )

        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO model_versions (
                    version_tag, embedding_model, classifier_type, calibrator_type,
                    clustering_k, alpha, beta, gamma,
                    tau_high, tau_margin, tau_multi, tau_conflict, tau_sop, tau_novelty,
                    rule_version, val_macro_f1, val_aurc, val_ece, is_active
                )
                VALUES ('v2_conflict', 'all-MiniLM-L6-v2', 'LR', 'Temp', 10, 0.5, 0.3, 0.2,
                        0.75, 0.15, 0.55, 0.35, 0.65, 0.45, 'rules_v1', 0.88, 0.04, 0.02, 1);
                """
            )

        blob = sqlite3.Binary(np.zeros(384, dtype=np.float32).tobytes())
        conn.execute(
            """
            INSERT INTO clusters (
                model_version_id, cluster_index, label_name, status, dept_dist_json, member_count, centroid_blob
            )
            VALUES (?, 0, 'CLUSTER_0', 'VALIDATED', '{}', 5, ?);
            """,
            (mv1, blob),
        )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO clusters (
                    model_version_id, cluster_index, label_name, status, dept_dist_json, member_count, centroid_blob
                )
                VALUES (?, 0, 'CLUSTER_0_DUP', 'VALIDATED', '{}', 3, ?);
                """,
                (mv1, blob),
            )


def test_sop_expiry_before_effective_rejected(tmp_path: Path) -> None:
    """Inserting an SOP with expiry_date < effective_date raises sqlite3.IntegrityError."""
    db_path = tmp_path / "sop_check.db"
    init_database(db_path=db_path, reset=True)
    blob = sqlite3.Binary(np.ones(384, dtype=np.float32).tobytes())

    with db_session(db_path) as conn:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO sops (
                    department, title, content, version, effective_date, expiry_date, is_approved, embedding_blob
                )
                VALUES ('APPLICATION', 'Bad Dates', 'Content here', '1.0', '2026-12-01', '2026-01-01', 1, ?);
                """,
                (blob,),
            )


def test_locked_test_firewall_blocks_direct_and_traversal_paths(tmp_path: Path) -> None:
    """Firewall blocks both direct locked_test paths and '../locked_test' traversal unless allowed."""
    locked_dir = tmp_path / "data" / "locked_test"
    splits_dir = tmp_path / "data" / "splits"
    locked_dir.mkdir(parents=True)
    splits_dir.mkdir(parents=True)

    target_csv = locked_dir / "test_balanced.csv"
    pd.DataFrame([{"email_id": "E1"}]).to_csv(target_csv, index=False)
    traversal_path = splits_dir / ".." / "locked_test" / "test_balanced.csv"

    assert is_under_locked_test(target_csv, locked_dir=locked_dir) is True
    assert is_under_locked_test(traversal_path, locked_dir=locked_dir) is True

    with pytest.raises(PermissionError):
        assert_read_allowed(target_csv, allow_locked_test=False, locked_dir=locked_dir)
    with pytest.raises(PermissionError):
        safe_read_csv(traversal_path, allow_locked_test=False, locked_dir=locked_dir)

    allowed_df = safe_read_csv(traversal_path, allow_locked_test=True, locked_dir=locked_dir)
    assert len(allowed_df) == 1


def test_pii_validator_rejects_phantom_entity_and_invalid_tag() -> None:
    """PII validator rejects entity tags outside PII_ENTITY_TYPES and values absent from text."""
    phantom_df = pd.DataFrame(
        [
            {
                **_canonical_row(1, body="My account is locked today."),
                "pii_entities_json": json.dumps([{"type": "EMAIL", "value": "ghost@example.edu"}]),
            }
        ]
    )
    errs_phantom, _ = validate_pii_entities_column(phantom_df, "test_pii")
    assert any("do not appear in subject or body" in e for e in errs_phantom)

    bad_tag_df = pd.DataFrame(
        [
            {
                **_canonical_row(2, body="My SSN is 123-45-6789."),
                "pii_entities_json": json.dumps([{"type": "SSN", "value": "123-45-6789"}]),
            }
        ]
    )
    errs_tag, _ = validate_pii_entities_column(bad_tag_df, "test_pii")
    assert any("invalid type" in e for e in errs_tag)


def test_validator_rejects_non_it_unseen_and_non_it_multi_issue() -> None:
    """NON_IT rows cannot carry VAL_UNSEEN/TEST_UNSEEN tags or is_multi_issue=1."""
    bad_df = pd.DataFrame(
        [
            _canonical_row(
                1,
                department="NON_IT",
                priority_level="P4",
                novelty_split_tag="VAL_UNSEEN",
                is_multi_issue=1,
            )
        ]
    )
    report = validate_canonical_df(bad_df, "bad_non_it")
    assert report.passed is False
    assert any("unseen novelty applies strictly to IT departments" in e for e in report.errors)
    assert any("is_multi_issue=1" in e for e in report.errors)


def test_sop_gold_pairs_validator() -> None:
    """SOP gold pairs validator accepts clean val/test pairs and catches abstention/overlap errors."""
    valid_df = pd.DataFrame(
        [
            {
                "query_id": "Q1",
                "subject": "Okta push timeout",
                "body": "My Okta verify push notification never arrives on mobile.",
                "expected_department": "IT_ACCESS",
                "expected_sop_id": "SOP_01",
                "expected_mode": "TEMPLATE_GROUNDED",
                "split": "val",
            },
            {
                "query_id": "Q2",
                "subject": "Custom quantum compiler panic",
                "body": "Internal experimental compiler segfaults with unknown opcode.",
                "expected_department": "APPLICATION",
                "expected_sop_id": "",
                "expected_mode": "ABSTAINED_SAFE",
                "split": "test",
            },
        ]
    )
    assert validate_sop_gold_pairs(valid_df).passed is True

    bad_df = pd.DataFrame(
        [
            {
                "query_id": "Q1",
                "subject": "Okta push timeout",
                "body": "My Okta verify push notification never arrives on mobile.",
                "expected_department": "IT_ACCESS",
                "expected_sop_id": "SOP_01",
                "expected_mode": "ABSTAINED_SAFE",
                "split": "val",
            },
            {
                "query_id": "Q2",
                "subject": "Okta push timeout",
                "body": "My Okta verify push notification never arrives on mobile.",
                "expected_department": "IT_ACCESS",
                "expected_sop_id": "SOP_01",
                "expected_mode": "TEMPLATE_GROUNDED",
                "split": "test",
            },
        ]
    )
    bad_report = validate_sop_gold_pairs(bad_df)
    assert bad_report.passed is False
    assert any("ABSTAINED_SAFE" in e for e in bad_report.errors)
    assert any("overlap" in e.lower() for e in bad_report.errors)


def test_cli_end_to_end_subprocess_with_spaces_in_path(tmp_path: Path) -> None:
    """Invoke all Phase 1 CLIs via subprocess in paths with spaces and verify deterministic outputs."""
    work_dir = tmp_path / "space path workspace"
    raw_dir = work_dir / "raw"
    processed_dir = work_dir / "processed"
    tables_dir = work_dir / "tables"
    raw_dir.mkdir(parents=True)

    # Build a clean multi-class dataset in raw_dir
    core_rows: list[dict] = []
    idx = 1
    for dept in ALL_CLASSES:
        for offset in range(16):
            tag = "KNOWN"
            tpl = ""
            sub = ""
            src = "PUBLIC_ANONYMIZED"
            gen = "REAL_PUBLIC"
            subj = f"Public {dept} ticket {offset} topic_{dept}_{offset}"
            body = f"Distinct complaint text pub_{dept}_{offset} regarding module_{dept}_{offset}."
            if dept != "NON_IT" and offset in (14, 15):
                tag = "VAL_UNSEEN" if offset == 14 else "TEST_UNSEEN"
                src = "SYNTHETIC_CONTROLLED"
                gen = "TEMPLATE_CONTROLLED"
                tpl = f"TPL_{tag}_{dept}"
                sub = f"SUB_{tag}_{dept}"
                subj = f"Unseen {tag} {dept} anomaly {offset}"
                body = f"Distinct unseen anomaly signature {tag.lower()}_{dept.lower()}_{offset} detected."
            core_rows.append(
                _canonical_row(
                    idx,
                    department=dept,
                    priority_level="P4" if dept == "NON_IT" else f"P{(offset % 4) + 1}",
                    is_hard_negative=1 if (dept == "NON_IT" and offset < 4) else 0,
                    source_type=src,
                    generation_method=gen,
                    template_id=tpl,
                    sub_issue_id=sub,
                    novelty_split_tag=tag,
                    subject=subj,
                    body=body,
                )
            )
            idx += 1

    # Add 1 exact duplicate to exercise deduplicate_corpus.py
    dup_row = dict(core_rows[0])
    dup_row["email_id"] = "HRD_9999"
    dup_row["subject"] = f"<b>{dup_row['subject']}</b>"
    raw_csv = raw_dir / "curated_raw.csv"
    pd.DataFrame(core_rows + [dup_row]).to_csv(raw_csv, index=False)

    skewed_rows = [
        _canonical_row(
            1000 + i,
            department=dept,
            priority_level="P4" if dept == "NON_IT" else "P2",
            subject=f"Skewed arrival {dept} item {i}",
            body=f"Unique skewed complaint skew_{dept}_{i} in operations queue.",
        )
        for i, dept in enumerate(ALL_CLASSES * 3)
    ]
    skewed_csv = work_dir / "skewed.csv"
    pd.DataFrame(skewed_rows).to_csv(skewed_csv, index=False)

    pii_rows = [
        {
            **_canonical_row(
                2000 + i,
                department="IT_ACCESS",
                priority_level="P2",
                source_type="SYNTHETIC_CONTROLLED" if i < 6 else "PUBLIC_ANONYMIZED",
                generation_method="HAND_AUTHORED" if i < 6 else "REAL_PUBLIC",
                template_id=f"TPL_PII_{i}" if i < 6 else "",
                sub_issue_id=f"SUB_PII_{i}" if i < 6 else "",
                subject=f"Account access issue {i}",
                body=f"Reset token requested for pii_user_{i}@example.edu on workstation.",
            ),
            "pii_entities_json": json.dumps([{"type": "EMAIL", "value": f"pii_user_{i}@example.edu"}]),
        }
        for i in range(12)
    ]
    pii_csv = work_dir / "pii.csv"
    pd.DataFrame(pii_rows).to_csv(pii_csv, index=False)

    def _run(cmd: list[str], expect_rc: int = 0) -> subprocess.CompletedProcess[str]:
        proc = subprocess.run(
            cmd,
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == expect_rc, (
            f"Command {cmd} exited {proc.returncode} (expected {expect_rc}).\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
        return proc

    # 1. init_db.py
    db_path = work_dir / "pulse test.db"
    proc_db = _run([sys.executable, str(PROJECT_ROOT / "scripts" / "init_db.py"), "--db-path", str(db_path), "--reset"])
    assert "13 tables, 2 triggers, 5 indexes" in proc_db.stdout

    # 2. inspect_raw_datasets.py
    proc_insp = _run([sys.executable, str(PROJECT_ROOT / "scripts" / "inspect_raw_datasets.py"), "--raw-dir", str(raw_dir)])
    assert "curated_raw.csv" in proc_insp.stdout

    # 3. deduplicate_corpus.py
    clean_core_csv = processed_dir / "core_clean.csv"
    _run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "deduplicate_corpus.py"),
            "--input", str(raw_csv),
            "--output", str(clean_core_csv),
            "--dropped-log", str(tables_dir / "dropped.csv"),
        ]
    )

    # 4. validate_curated_data.py (must fail strict count=2000 because fixture has 64 rows)
    _run([sys.executable, str(PROJECT_ROOT / "scripts" / "validate_curated_data.py"), "--core", str(clean_core_csv)], expect_rc=1)

    # 5. export_dual_annotation.py + compute_kappa.py
    _run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "export_dual_annotation.py"),
            "--input", str(clean_core_csv),
            "--out-dir", str(processed_dir),
            "--pilot-size", "8",
            "--dept-size", "20",
            "--priority-size", "9",
        ]
    )
    key_df = pd.read_csv(processed_dir / "_dual_annotation_key.csv", dtype=str)
    blind_dept = pd.read_csv(processed_dir / "blind_400_dept.csv", dtype=str).merge(
        key_df[["email_id", "department"]], on="email_id", how="left"
    )
    blind_dept["annotator2_department"] = blind_dept["department"]
    blind_dept.drop(columns=["department"]).to_csv(processed_dir / "blind_400_dept.csv", index=False)

    blind_prio = pd.read_csv(processed_dir / "blind_80_priority.csv", dtype=str).merge(
        key_df[["email_id", "priority_level"]], on="email_id", how="left"
    )
    blind_prio["annotator2_priority"] = blind_prio["priority_level"]
    blind_prio.drop(columns=["priority_level"]).to_csv(processed_dir / "blind_80_priority.csv", index=False)

    _run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "compute_kappa.py"),
            "--primary-key", str(processed_dir / "_dual_annotation_key.csv"),
            "--annotator2-dept", str(processed_dir / "blind_400_dept.csv"),
            "--annotator2-priority", str(processed_dir / "blind_80_priority.csv"),
            "--out-dir", str(tables_dir),
        ]
    )

    # 6 & 7. prepare_splits.py (run twice in separate dirs to prove byte-for-byte determinism) + check_leakage.py
    run1_dir = work_dir / "run_one"
    run2_dir = work_dir / "run_two"
    for r_dir in (run1_dir, run2_dir):
        _run(
            [
                sys.executable,
                str(PROJECT_ROOT / "scripts" / "prepare_splits.py"),
                "--core", str(clean_core_csv),
                "--skewed", str(skewed_csv),
                "--pii", str(pii_csv),
                "--splits-dir", str(r_dir / "splits"),
                "--pii-eval-dir", str(r_dir / "pii_eval"),
                "--locked-dir", str(r_dir / "locked_test"),
                "--results-dir", str(r_dir / "results"),
                "--seed", "42",
                "--skip-suite-counts",
                "--lock-readonly",
            ]
        )

    assert (run1_dir / "splits" / "train.csv").read_bytes() == (run2_dir / "splits" / "train.csv").read_bytes()
    assert (run1_dir / "splits" / "val.csv").read_bytes() == (run2_dir / "splits" / "val.csv").read_bytes()
    assert (run1_dir / "locked_test" / "MANIFEST.sha256").read_bytes() == (
        run2_dir / "locked_test" / "MANIFEST.sha256"
    ).read_bytes()

    _run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "check_leakage.py"),
            "--splits-dir", str(run1_dir / "splits"),
            "--pii-eval-dir", str(run1_dir / "pii_eval"),
            "--locked-dir", str(run1_dir / "locked_test"),
            "--out-report", str(run1_dir / "results" / "leakage_audit_report.json"),
        ]
    )

    # Extra unlisted file in locked_test must cause check_leakage.py to exit 1
    (run1_dir / "locked_test" / "rogue.csv").write_text("x\n1\n", encoding="utf-8")
    _run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "check_leakage.py"),
            "--splits-dir", str(run1_dir / "splits"),
            "--pii-eval-dir", str(run1_dir / "pii_eval"),
            "--locked-dir", str(run1_dir / "locked_test"),
            "--out-report", str(run1_dir / "results" / "leakage_audit_fail.json"),
        ],
        expect_rc=1,
    )
