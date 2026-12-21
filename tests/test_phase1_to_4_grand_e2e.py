"""Permanent unbroken Phase 1-to-4 grand end-to-end verification tests (zero mocks)."""

from __future__ import annotations

import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from config.settings import LOCKED_TEST_DIR, PII_EVAL_DIR, PROJECT_ROOT, RESULTS_FIGURES_DIR, SPLITS_DIR
from core.classifier import ITDepartmentClassifier
from core.clustering import SphericalKMeansClusterer
from core.db import db_session, init_database
from core.embedder import EMBEDDING_MODEL_NAME, MiniLMEmbedder
from core.gatekeeper import GatekeeperModel
from core.intake_staging import stage_single_email
from core.intake_worker import process_intake_batch
from core.novelty import NoveltyGate
from core.router import CompositeRouter, RoutingConfig
from core.rules import RuleEngine
from scripts.audit_phase1_to_4 import EXPECTED_FIGURES, MODEL_CONFIG_PATHS, run_forensic_audit
from scripts.check_leakage import run_leakage_audit


def test_saved_models_unbroken_phase1_to_phase4_sqlite_and_sql_injection_safety(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Saved E1/E2/E5/E4 artifacts flow unbroken into SQLite and resist SQL injection + PII leak."""
    monkeypatch.setenv("CP_HMAC_SECRET", "grand_e2e_test_hmac_secret_2026_ok")
    artifacts = dict(MODEL_CONFIG_PATHS)

    embedder = MiniLMEmbedder(cache_dir=tmp_path / "emb_cache")
    gk = GatekeeperModel.load(artifacts["e1_gatekeeper"], embedder=embedder)
    clf = ITDepartmentClassifier.load(artifacts["e2_classifier"], embedder=embedder)
    clu = SphericalKMeansClusterer.load(artifacts["e5_clusterer"])
    nov = NoveltyGate.load_json(artifacts["e5_novelty_gate"], centroids=clu.centroids_)
    cfg = RoutingConfig.load_json(artifacts["e4_routing_config"])
    router = CompositeRouter(clf, clu, RuleEngine(), config=cfg)

    canary_pass = "UltraSecretPass!7744"
    canary_token = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJncmFuZGUyZSJ9.sigGrandE2E99"
    canary_email = "grand.victim@nexora.in"

    db_path = tmp_path / "grand_e2e.db"
    init_database(db_path=db_path, reset=True)
    with db_session(db_path) as conn:
        mv_id = int(
            conn.execute(
                """
                INSERT INTO model_versions (
                    version_tag, embedding_model, classifier_type, calibrator_type,
                    clustering_k, alpha, beta, gamma, tau_high, tau_margin,
                    tau_multi, tau_conflict, tau_sop, tau_novelty, rule_version,
                    val_macro_f1, val_aurc, val_ece, is_active
                ) VALUES ('ge2e_v1', ?, 'LINEAR_SVM', 'PLATT_SIGMOID_CV5', ?, ?, ?, ?, ?, ?, ?, ?, 0.65, ?, '1.0.0', 0.90, 0.023, 0.070, 1)
                """,
                (
                    EMBEDDING_MODEL_NAME,
                    clu.n_clusters,
                    cfg.alpha,
                    cfg.beta,
                    cfg.gamma,
                    cfg.tau_conf,
                    cfg.tau_margin,
                    cfg.tau_multi_margin,
                    cfg.tau_disagree_override_conf,
                    nov.tau_nov,
                ),
            ).lastrowid
        )
        c_ids = clu.save_clusters_to_db(conn, model_version_id=mv_id, commit=False)
        c_map = {idx: cid for idx, cid in enumerate(c_ids)}

        # Email 1: PII-laden IT ticket
        q1 = stage_single_email(
            conn,
            sender_raw=canary_email,
            subject_raw="Re: Okta password expired",
            body_raw=f"Password is {canary_pass}. Token Bearer {canary_token} failed on AD login.",
            source_type="MANUAL_UI",
            commit=True,
        )
        # Email 2: SQL injection payload
        q2 = stage_single_email(
            conn,
            sender_raw="sqli@nexora.in",
            subject_raw="VPN down '; DROP TABLE complaints; --",
            body_raw="Cisco AnyConnect fails on 10.1.2.3:8443 OR 1=1; DROP TABLE emails_ingested; --",
            source_type="MANUAL_UI",
            commit=True,
        )
        _ = process_intake_batch(conn, gatekeeper_fn=gk.predict_one, batch_size=10)

        for qid in (q1, q2):
            erow = conn.execute("SELECT email_id, is_it FROM emails_ingested WHERE queue_id = ?", (qid,)).fetchone()
            qrow = conn.execute("SELECT masked_subject, masked_body FROM intake_queue WHERE queue_id = ?", (qid,)).fetchone()
            assert erow is not None and qrow is not None
            dec = router.route_email_text(str(qrow["masked_subject"]), str(qrow["masked_body"]), embedder=embedder)
            fields = dec.to_db_complaint_fields(cluster_id_map=c_map)
            conn.execute(
                """
                INSERT INTO complaints (
                    email_id, masked_subject, masked_body, cluster_id,
                    max_centroid_sim, predicted_dept, final_dept, routing_status,
                    priority_level, priority_score, priority_breakdown_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'P2', 0.50, '{}')
                """,
                (
                    int(erow["email_id"]),
                    str(qrow["masked_subject"]),
                    str(qrow["masked_body"]),
                    fields["cluster_id"],
                    fields["max_centroid_sim"],
                    fields["predicted_dept"],
                    fields["final_dept"],
                    fields["routing_status"],
                ),
            )
            conn.commit()

        assert conn.execute("SELECT COUNT(*) FROM emails_ingested").fetchone()[0] == 2
        assert conn.execute("SELECT COUNT(*) FROM complaints").fetchone()[0] == 2

    # Raw-byte canary check across DB + WAL + SHM
    for suffix in ("", "-wal", "-shm"):
        fp = Path(str(db_path) + suffix)
        if fp.exists():
            raw = fp.read_bytes()
            for secret in (canary_pass, canary_token, canary_email):
                assert secret.encode("utf-8") not in raw
                assert secret.lower().encode("utf-8") not in raw.lower()


def test_all_phase1_to_4_artifacts_under_200kb_and_reload_bit_identically() -> None:
    """Every saved Phase 1-4 model/config exists, is <200 KB, and reloads deterministically."""
    artifacts = dict(MODEL_CONFIG_PATHS)
    for name, path in artifacts.items():
        assert path.exists(), f"Missing artifact: {name} ({path})"
        assert path.stat().st_size < 200 * 1024, f"Artifact exceeds 200 KB: {name}"

    gk1 = GatekeeperModel.load(artifacts["e1_gatekeeper"])
    gk2 = GatekeeperModel.load(artifacts["e1_gatekeeper"])
    assert gk1.threshold == pytest.approx(gk2.threshold, abs=1e-12)
    assert gk1.backend == gk2.backend

    clf1 = ITDepartmentClassifier.load(artifacts["e2_classifier"])
    clf2 = ITDepartmentClassifier.load(artifacts["e2_classifier"])
    assert clf1.model_type == clf2.model_type
    assert clf1.metadata["embedding_model_name"] == EMBEDDING_MODEL_NAME

    clu1 = SphericalKMeansClusterer.load(artifacts["e5_clusterer"])
    clu2 = SphericalKMeansClusterer.load(artifacts["e5_clusterer"])
    assert clu1.n_clusters == clu2.n_clusters
    assert (clu1.centroids_ == clu2.centroids_).all()

    nov1 = NoveltyGate.load_json(artifacts["e5_novelty_gate"], centroids=clu1.centroids_)
    assert nov1.tau_nov == pytest.approx(0.41, abs=1e-6)

    cfg = RoutingConfig.load_json(artifacts["e4_routing_config"])
    assert abs((cfg.alpha + cfg.beta + cfg.gamma) - 1.0) < 1e-6


def test_all_eight_300dpi_figures_valid_png_headers_and_width_ge_1500() -> None:
    """All 8 Phase 3/4 publication figures exist, have valid PNG headers, and width >= 1500 px."""
    for fname in EXPECTED_FIGURES:
        fp = RESULTS_FIGURES_DIR / fname
        assert fp.exists(), f"Missing figure: {fp}"
        data = fp.read_bytes()
        assert data[:8] == b"\x89PNG\r\n\x1a\n", f"Invalid PNG header: {fname}"
        width, height = struct.unpack(">II", data[16:24])
        assert width >= 1500 and height >= 900, f"Undersized PNG {fname}: {width}x{height}"


def test_locked_test_manifest_intact_and_zero_test_peeking(tmp_path: Path) -> None:
    """Sealed data/locked_test/ passes all 6 leakage checks and SHA-256 manifest verification."""
    report = run_leakage_audit(
        splits_dir=SPLITS_DIR,
        pii_eval_dir=PII_EVAL_DIR,
        locked_dir=LOCKED_TEST_DIR,
        out_report=tmp_path / "leakage_audit_report.json",
    )
    assert report["status"] == "PASS"
    assert len(report["checks"]) == 6
    for check_name, check_data in report["checks"].items():
        assert check_data["passed"] is True, f"Leakage check failed: {check_name}"

    manifest_path = LOCKED_TEST_DIR / "MANIFEST.sha256"
    assert manifest_path.exists()
    for line in manifest_path.read_text(encoding="utf-8").strip().splitlines():
        expected_hash, rel_name = line.split(None, 1)
        rel_name = rel_name.strip().lstrip("*")
        target = LOCKED_TEST_DIR / rel_name
        assert target.exists()
        actual_hash = hashlib.sha256(target.read_bytes()).hexdigest()
        assert actual_hash == expected_hash


def test_audit_script_cli_generates_zero_pii_json_and_md_dossier(tmp_path: Path) -> None:
    """scripts/audit_phase1_to_4.py runs cleanly via CLI and produces zero-PII JSON + MD."""
    out_dir = tmp_path / "audit_out"
    proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "audit_phase1_to_4.py"), "--out-dir", str(out_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
    json_path = out_dir / "phase1_to_4_forensic_audit.json"
    md_path = out_dir / "phase1_to_4_forensic_audit.md"
    assert json_path.exists() and md_path.exists()
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["label_shuffle_sanity_check"]["collapsed_below_0_50"] is True
    assert payload["red_team_12_probes"]["db_raw_pii_canary_leaks"] == 0
    assert payload["red_team_12_probes"]["report_raw_pii_canary_leaks"] == 0
    assert payload["red_team_12_probes"]["sqli_table_intact"] is True
    assert len(payload["red_team_12_probes"]["probes"]) == 12
