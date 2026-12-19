"""End-to-end Phase 2 integration, privacy disk-byte, crash recovery, and contract tests."""

from __future__ import annotations

import csv
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from config.settings import ALL_CLASSES, PROJECT_ROOT
from core.db import db_session, get_connection, init_database
from core.embedder import (
    EMBEDDING_DIM,
    MiniLMEmbedder,
    deserialize_vector_blob,
    serialize_vector_blob,
)
from core.gatekeeper import GatekeeperModel
from core.intake_staging import ingest_batch_file, stage_single_email
from core.intake_worker import process_intake_batch


def _train_realistic_gatekeeper(seed: int = 42) -> GatekeeperModel:
    """Train a TF-IDF GatekeeperModel on IT vs Non-IT (including hard negatives)."""
    it_texts = [
        "Okta MFA locked out\nAuthenticator push timed out during SSO login.",
        "VPN tunnel down across OMR floor 3\nCorporate VPN disconnects and loses DNS.",
        "Active Directory account locked\nPassword expired and reset portal throws HTTP 500.",
        "ERP payroll export crash\nApplication throws HTTP 500.12 in v3.14.2 on INC-55210.",
        "Campus Wi-Fi DNS failure\nInternal hostnames fail to resolve on branch gateway.",
        "Outlook ribbon crash\nCalendar add-in freezes desktop client after update.",
    ]
    non_it_texts = [
        "Vendor software license invoice PO-9012\nApprove quarterly SaaS billing remittance.",
        "HR laptop procurement notice\nNew hire hardware purchase order requires finance sign-off.",
        "Annual IT budget variance review\nSubmit Q4 cost center allocation spreadsheet.",
        "Mandatory compliance training reminder\nComplete annual security awareness course.",
        "Townhall catering menu\nConfirm lunch headcount for Friday office event.",
        "Facilities parking renewal\nUpdate employee vehicle sticker for basement slot.",
    ]
    return GatekeeperModel(backend="tfidf", seed=seed).fit(
        it_texts + non_it_texts,
        [1] * len(it_texts) + [0] * len(non_it_texts),
    )


def test_full_phase2_pipeline_zero_raw_pii_bytes_on_disk_and_spike_preservation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Full pipeline: batch CSV -> RAM mask -> worker -> SQLite, 0 raw PII on disk, 12-sender spike intact."""
    monkeypatch.setenv("CP_HMAC_SECRET", "0123456789abcdef0123456789abcdef")
    db_path = tmp_path / "phase2_e2e.db"
    init_database(db_path=db_path, reset=True)
    gk = _train_realistic_gatekeeper(seed=42)

    canary_sender = "canary.yasar@nexora.in"
    canary_jwt = "eyJhbGciOiJIUzI1NiJ9.eyJjYW5hcnkiOiJ6ZXJvIn0.CanarySig99887766"
    canary_pwd = "CanarySecretPwd#2026"
    canary_ip = "10.77.66.55"
    canary_emp = "EMP-99441"
    canary_phone = "+91 98765 99441"

    rows: list[dict[str, str]] = [
        # 3 IT emails with canary PII + preserved diagnostic tokens
        {
            "sender_raw": canary_sender,
            "subject": f"Re: ERP HTTP 500.12 for {canary_emp}",
            "body": (
                f"<p>Client v3.14.2 on INC-55210 failed with token {canary_jwt}.</p>"
                f"<p>Temporary password is {canary_pwd}. Host {canary_ip}:8443.</p>"
            ),
        },
        {
            "sender_raw": "priya.nair@nexora.in",
            "subject": "Okta MFA token lock on INC-55210",
            "body": f"Callback {canary_phone} or host {canary_ip}:8443; error HTTP 500.12 in v3.14.2.",
        },
        {
            "sender_raw": "arun.kumar@nexora.in",
            "subject": "App crash v3.14.2",
            "body": f"User {canary_emp} hit HTTP 500.12 on INC-55210 using password is {canary_pwd}.",
        },
    ]

    # 12 distinct senders submitting identical VPN outage in the same UTC hour
    for idx in range(12):
        rows.append(
            {
                "sender_raw": f"vpn.user.{idx}@nexora.in",
                "subject": "VPN tunnel down across OMR floor 3",
                "body": "VPN tunnel down across OMR floor 3 since 10:00 AM.",
            }
        )

    # 1 same-sender duplicate of the VPN outage
    rows.append(
        {
            "sender_raw": "vpn.user.0@nexora.in",
            "subject": "VPN tunnel down across OMR floor 3",
            "body": "VPN tunnel down across OMR floor 3 since 10:00 AM.",
        }
    )

    # 2 Non-IT hard negatives
    rows.extend(
        [
            {
                "sender_raw": "finance.vendor@nexora.in",
                "subject": "Vendor software license invoice PO-9012",
                "body": "Please process quarterly SaaS billing invoice for license renewal.",
            },
            {
                "sender_raw": "hr.onboarding@nexora.in",
                "subject": "HR laptop procurement notice",
                "body": "Approve purchase order for new hire onboarding laptop equipment.",
            },
        ]
    )

    batch_csv = tmp_path / "batch_upload.csv"
    with batch_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["sender_raw", "subject", "body"])
        writer.writeheader()
        writer.writerows(rows)

    with db_session(db_path) as conn:
        stage_summary = ingest_batch_file(batch_csv, conn=conn, source_type="PUBLIC_ANONYMIZED")
        assert stage_summary.staged_count == 18
        assert stage_summary.failed_rows == 0
        assert stage_summary.temp_file_deleted is True
        assert not batch_csv.exists()

        worker_res = process_intake_batch(conn, gatekeeper_fn=gk.predict_one, batch_size=50)
        assert worker_res.ingested == 17
        assert worker_res.duplicates_skipped == 1
        assert worker_res.failed == 0
        assert worker_res.retried == 0
        assert worker_res.quarantined_non_it == 2

        total_emails = conn.execute("SELECT COUNT(*) FROM emails_ingested;").fetchone()[0]
        assert total_emails == 17
        non_it_rows = conn.execute("SELECT COUNT(*) FROM emails_ingested WHERE is_it = 0;").fetchone()[0]
        assert non_it_rows == 2

        first_row = conn.execute(
            "SELECT masked_subject, masked_body FROM intake_queue WHERE queue_id = 1;"
        ).fetchone()
        combined_first = f"{first_row['masked_subject']}\n{first_row['masked_body']}"
        for diag in ("HTTP 500.12", "v3.14.2", "INC-55210", ":8443"):
            assert diag in combined_first

    # Raw binary disk-byte audit across DB, WAL, and SHM
    disk_bytes = bytearray()
    for candidate in (db_path, Path(f"{db_path}-wal"), Path(f"{db_path}-shm")):
        if candidate.exists():
            disk_bytes.extend(candidate.read_bytes())

    for secret in (
        canary_sender,
        canary_jwt,
        canary_pwd,
        canary_ip,
        canary_emp,
        canary_phone,
        "vpn.user.0@nexora.in",
        "finance.vendor@nexora.in",
    ):
        assert secret.encode("utf-8") not in disk_bytes
        assert secret.lower().encode("utf-8") not in disk_bytes


def test_crash_recovery_plus_sanitized_exception_zero_leak_bytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stale PROCESSING row recovers cleanly; RuntimeError secret never hits SQLite disk bytes."""
    monkeypatch.setenv("CP_HMAC_SECRET", "0123456789abcdef0123456789abcdef")
    db_path = tmp_path / "crash_recovery.db"
    init_database(db_path=db_path, reset=True)

    with db_session(db_path) as conn:
        q1 = stage_single_email(conn, "u1@nexora.in", "VPN error", "VPN drops", commit=False)
        stage_single_email(conn, "u2@nexora.in", "MFA error", "Okta push timeout", commit=False)
        conn.execute(
            "UPDATE intake_queue SET status = 'PROCESSING', created_at = datetime('now', '-30 minutes') WHERE queue_id = ?;",
            (q1,),
        )

    def _failing_gk(_subj: str, _body: str) -> tuple[int, float]:
        raise RuntimeError("CANARY_TRACE_SECRET_554433")

    with db_session(db_path) as conn:
        # Run 1 reclaims q1 (retry_count=1) and processes both rows once -> retry_count becomes 2 (q1) and 1 (q2)
        r1 = process_intake_batch(conn, gatekeeper_fn=_failing_gk, max_retries=3, reclaim_stale_minutes=15)
        assert r1.reclaimed_stale == 1
        assert r1.retried == 2
        assert r1.failed == 0

        # Run 2 advances q1 to retry_count=3 (FAILED) and q2 to retry_count=2 (PENDING)
        r2 = process_intake_batch(conn, gatekeeper_fn=_failing_gk, max_retries=3, reclaim_stale_minutes=None)
        assert r2.failed == 1
        assert r2.retried == 1

        # Run 3 advances q2 to retry_count=3 (FAILED)
        r3 = process_intake_batch(conn, gatekeeper_fn=_failing_gk, max_retries=3, reclaim_stale_minutes=None)
        assert r3.failed == 1

        statuses = [
            (r["status"], r["retry_count"], r["error_class"])
            for r in conn.execute("SELECT status, retry_count, error_class FROM intake_queue ORDER BY queue_id;").fetchall()
        ]
        assert statuses == [("FAILED", 3, "RuntimeError"), ("FAILED", 3, "RuntimeError")]

    disk_bytes = bytearray()
    for candidate in (db_path, Path(f"{db_path}-wal"), Path(f"{db_path}-shm")):
        if candidate.exists():
            disk_bytes.extend(candidate.read_bytes())
    assert b"CANARY_TRACE_SECRET_554433" not in disk_bytes


def test_real_minilm_gatekeeper_save_load_into_intake_worker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real MiniLM GatekeeperModel saves, reloads with fresh embedder, and drives intake_worker."""
    monkeypatch.setenv("CP_HMAC_SECRET", "0123456789abcdef0123456789abcdef")
    db_path = tmp_path / "minilm_worker.db"
    init_database(db_path=db_path, reset=True)

    it_texts = [
        "Okta MFA push timed out during SSO login.",
        "Corporate VPN disconnects and loses DNS.",
        "Active Directory account locked after password reset.",
        "ERP payroll export throws HTTP 500 error.",
        "Campus Wi-Fi drops packets on branch subnet.",
        "Outlook add-in crashes on startup.",
    ]
    non_it_texts = [
        "Quarterly software vendor invoice approval.",
        "HR laptop procurement purchase order.",
        "Annual department budget variance spreadsheet.",
        "Mandatory security compliance training reminder.",
        "Townhall catering menu headcount.",
        "Facilities parking garage badge renewal.",
    ]

    emb1 = MiniLMEmbedder(cache_dir=tmp_path / "emb_cache")
    gk = GatekeeperModel(backend="minilm", seed=42, embedder=emb1).fit(
        it_texts + non_it_texts,
        [1] * 6 + [0] * 6,
    )
    artifact = gk.save(tmp_path / "minilm_gk.joblib")

    emb2 = MiniLMEmbedder(cache_dir=tmp_path / "emb_cache")
    loaded = GatekeeperModel.load(artifact, embedder=emb2)

    with db_session(db_path) as conn:
        stage_single_email(conn, "a@nexora.in", "VPN drops", "Corporate VPN loses DNS.", commit=False)
        stage_single_email(conn, "b@nexora.in", "Okta MFA", "Authenticator push failed.", commit=False)
        stage_single_email(conn, "c@nexora.in", "Catering menu", "Lunch count for Friday.", commit=False)

    with db_session(db_path) as conn:
        res = process_intake_batch(conn, gatekeeper_fn=loaded.predict_one, batch_size=10)
        assert res.polled == 3
        assert res.ingested == 3
        assert res.failed == 0
        assert conn.execute("SELECT COUNT(*) FROM emails_ingested;").fetchone()[0] == 3


def test_e1_cli_subprocess_in_space_path_firewall_and_zero_leak(tmp_path: Path) -> None:
    """Subprocess CLI run from workspace-with-spaces passes val, blocks test, and leaks zero secrets."""
    splits_dir = tmp_path / "splits"
    pii_dir = tmp_path / "pii_eval"
    locked_dir = tmp_path / "locked_test"
    out_dir = tmp_path / "results"
    cache_dir = tmp_path / "cache"
    splits_dir.mkdir()
    pii_dir.mkdir()
    locked_dir.mkdir()

    def _rows(prefix: str, n_per_class: int) -> pd.DataFrame:
        out = []
        idx = 1
        for dept in ALL_CLASSES:
            for i in range(n_per_class):
                is_hn = 1 if (dept == "NON_IT" and i < 2) else 0
                subj = f"Vendor invoice PO-{i}" if is_hn else f"{dept} ticket {i}"
                body = f"Approve SaaS invoice #{i}." if is_hn else f"Issue details {dept} case {i}."
                out.append(
                    {
                        "email_id": f"{prefix}_{idx:03d}",
                        "subject": subj,
                        "body": body,
                        "department": dept,
                        "priority_level": "P4" if dept == "NON_IT" else "P2",
                        "is_hard_negative": is_hn,
                    }
                )
                idx += 1
        return pd.DataFrame(out)

    _rows("TR", 6).to_csv(splits_dir / "train.csv", index=False)
    _rows("VA", 4).to_csv(splits_dir / "val.csv", index=False)

    canary_val = "SubprocCanarySecret#9191"
    pd.DataFrame(
        [
            {
                "email_id": "P_01",
                "subject": "Secret leak probe",
                "body": f"Temporary password is {canary_val} on host 10.1.2.3.",
                "pii_entities_json": json.dumps(
                    [
                        {"type": "PASSWORD", "value": canary_val},
                        {"type": "IP_ADDR", "value": "10.1.2.3"},
                    ]
                ),
            },
            {
                "email_id": "P_02",
                "subject": "Obfuscated secret",
                "body": "My p a s s = HiddenCanary44 here.",
                "pii_entities_json": json.dumps(
                    [{"type": "PASSWORD", "value": "HiddenCanary44"}]
                ),
            },
        ]
    ).to_csv(pii_dir / "pii_dev_100.csv", index=False)

    script_path = PROJECT_ROOT / "experiments" / "exp_e1_gatekeeper_pii.py"
    proc_ok = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--split", "val",
            "--splits-dir", str(splits_dir),
            "--pii-eval-dir", str(pii_dir),
            "--locked-dir", str(locked_dir),
            "--out-dir", str(out_dir),
            "--cache-dir", str(cache_dir),
            "--seeds", "42", "101",
            "--skip-minilm",
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ok.returncode == 0, proc_ok.stderr

    expected_files = [
        out_dir / "e1_gatekeeper_per_seed_val.csv",
        out_dir / "e1_gatekeeper_summary_val.csv",
        out_dir / "e1_pii_metrics_val.csv",
        out_dir / "e1_pii_fn_catalog_val.csv",
        out_dir / "e1_summary_val.md",
        out_dir / "e1_run_metadata_val.json",
    ]
    for path in expected_files:
        assert path.exists()
        content = path.read_text(encoding="utf-8")
        assert canary_val not in content
        assert "HiddenCanary44" not in content

    proc_blocked = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--split", "test",
            "--splits-dir", str(splits_dir),
            "--pii-eval-dir", str(pii_dir),
            "--locked-dir", str(locked_dir),
            "--out-dir", str(out_dir),
            "--seeds", "42",
            "--skip-minilm",
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_blocked.returncode != 0


def test_phase1_phase2_contract_consistency(tmp_path: Path) -> None:
    """Embedder 1536-byte BLOBs roundtrip cleanly through SQLite clusters and sops tables."""
    db_path = tmp_path / "contract_roundtrip.db"
    init_database(db_path=db_path, reset=True)

    vec_cluster = np.linspace(0.1, 1.0, EMBEDDING_DIM, dtype=np.float32)
    vec_cluster = (vec_cluster / np.linalg.norm(vec_cluster)).astype(np.float32)
    vec_sop = np.linspace(-1.0, 0.2, EMBEDDING_DIM, dtype=np.float32)
    vec_sop = (vec_sop / np.linalg.norm(vec_sop)).astype(np.float32)

    blob_cluster = serialize_vector_blob(vec_cluster)
    blob_sop = serialize_vector_blob(vec_sop)

    with db_session(db_path) as conn:
        mv_id = int(
            conn.execute(
                """
                INSERT INTO model_versions (
                    version_tag, embedding_model, classifier_type, calibrator_type,
                    clustering_k, alpha, beta, gamma,
                    tau_high, tau_margin, tau_multi, tau_conflict, tau_sop, tau_novelty,
                    rule_version, val_macro_f1, val_aurc, val_ece, is_active
                )
                VALUES (
                    'v1_contract', 'sentence-transformers/all-MiniLM-L6-v2', 'LR', 'Temp',
                    10, 0.5, 0.3, 0.2,
                    0.75, 0.15, 0.55, 0.35, 0.65, 0.45,
                    'rules_v1', 0.88, 0.04, 0.02, 1
                );
                """
            ).lastrowid
        )
        cid = int(
            conn.execute(
                """
                INSERT INTO clusters (
                    model_version_id, cluster_index, label_name, status, dept_dist_json, member_count, centroid_blob
                )
                VALUES (?, 0, 'VPN_DROPS', 'VALIDATED', '{"NETWORK": 1.0}', 15, ?);
                """,
                (mv_id, sqlite3.Binary(blob_cluster)),
            ).lastrowid
        )
        sid = int(
            conn.execute(
                """
                INSERT INTO sops (
                    department, title, content, version, effective_date, expiry_date, is_approved, embedding_blob
                )
                VALUES ('NETWORK', 'VPN DNS Fix', 'Flush DNS and reconnect.', '1.0', '2026-01-01', '2027-01-01', 1, ?);
                """,
                (sqlite3.Binary(blob_sop),),
            ).lastrowid
        )

    with db_session(db_path) as conn:
        c_blob = bytes(conn.execute("SELECT centroid_blob FROM clusters WHERE cluster_id = ?;", (cid,)).fetchone()["centroid_blob"])
        s_blob = bytes(conn.execute("SELECT embedding_blob FROM sops WHERE sop_id = ?;", (sid,)).fetchone()["embedding_blob"])

    assert np.array_equal(deserialize_vector_blob(c_blob), vec_cluster)
    assert np.array_equal(deserialize_vector_blob(s_blob), vec_sop)
