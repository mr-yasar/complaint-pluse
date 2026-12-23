"""Grand end-to-end Phase 1-to-5 integration verification using REAL saved artifacts (8 tests)."""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from config.settings import (
    LOCKED_TEST_DIR,
    PII_EVAL_DIR,
    PROJECT_ROOT,
    RESULTS_FIGURES_DIR,
    RESULTS_TABLES_DIR,
    SPLITS_DIR,
)
from core.classifier import ITDepartmentClassifier
from core.clustering import SphericalKMeansClusterer
from core.db import db_session, init_database
from core.drift_monitor import (
    DRIFT_STATUS_OUTAGE_SKEW,
    DriftBaseline,
    DriftMonitor,
    evaluate_drift_from_sqlite,
    persist_drift_report,
)
from core.embedder import EMBEDDING_MODEL_NAME, MiniLMEmbedder, format_email_for_embedding
from core.gatekeeper import GatekeeperModel
from core.intake_staging import stage_single_email
from core.intake_worker import process_intake_batch
from core.priority import PriorityEngine, PriorityThresholds, SemanticPriorityScorer
from core.router import CompositeRouter, RoutingConfig
from core.rules import RuleEngine
from core.sop_drafter import (
    GroundedSOPDrafter,
    assert_zero_raw_pii_in_draft,
    persist_reply_draft,
    sync_sops_to_sqlite,
    transition_draft_approval,
)
from core.spike_detector import (
    get_active_spike_levels_from_sqlite,
    persist_spike_alerts,
    scan_sqlite_complaints,
)
from core.summarizer import LexRankSummarizer
from experiments.exp_e6_ops_intelligence import (
    MIN_FIGURE_WIDTH_PX,
    read_png_dimensions,
    run_static_anti_cheat_scan,
)
from scripts.check_leakage import run_leakage_audit

MODELS_DIR: Path = PROJECT_ROOT / "results" / "models"
MANIFEST_PATH: Path = MODELS_DIR / "PHASE1_TO_5_ARTIFACT_MANIFEST.json"


def _load_real_stack() -> dict:
    embedder = MiniLMEmbedder(cache_dir=PROJECT_ROOT / "data" / "processed" / "embedding_cache")
    gk = GatekeeperModel.load(MODELS_DIR / "e1_gatekeeper.joblib", embedder=embedder)
    clf = ITDepartmentClassifier.load(MODELS_DIR / "e2_winner_classifier.joblib", embedder=embedder)
    cl = SphericalKMeansClusterer.load(MODELS_DIR / "e5_clusterer.joblib")
    rc = RoutingConfig.load_json(MODELS_DIR / "e4_routing_config.json")
    rules = RuleEngine(rules_path=PROJECT_ROOT / "config" / "rules_v1.json")
    router = CompositeRouter(classifier=clf, clusterer=cl, rule_engine=rules, config=rc)
    prio_scorer = SemanticPriorityScorer.load(MODELS_DIR / "e6_priority_scorer.joblib")
    prio_th = PriorityThresholds.load_json(MODELS_DIR / "e6_priority_config.json")
    prio = PriorityEngine(
        config_path=PROJECT_ROOT / "config" / "priority_v1.json",
        semantic_scorer=prio_scorer,
        thresholds_override=prio_th,
    )
    sop = GroundedSOPDrafter(sops_path=PROJECT_ROOT / "data" / "sops" / "nexora_sops_v1.json", embedder=embedder)
    drift_base = DriftBaseline.load_json(MODELS_DIR / "e6_drift_baseline.json")
    drift = DriftMonitor(drift_base)
    return {
        "embedder": embedder,
        "gk": gk,
        "clf": clf,
        "cl": cl,
        "router": router,
        "prio": prio,
        "sop": sop,
        "drift": drift,
    }


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_unbroken_phase1_to_phase5_full_sqlite_lifecycle_all_tables_and_zero_pii(tmp_path: Path) -> None:
    stack = _load_real_stack()
    canaries = [
        "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiJncmFuZCJ9.grandSig999",
        "GrandP@ssw0rd!77",
        "ceo.secret" + "@" + "nexora.in",
        "10.88.44.19",
        "EMP-77654",
        "+91 98111 22334",
    ]
    prev = os.environ.get("CP_HMAC_SECRET")
    os.environ["CP_HMAC_SECRET"] = "grand-e2e-hmac-secret-at-least-32-chars-long"
    db_path = tmp_path / "grand_p1_to_p5.db"
    try:
        init_database(db_path=db_path, reset=True)
        with db_session(db_path) as conn:
            oid = int(
                conn.execute(
                    "INSERT INTO officers (username, password_hash, full_name, role, department) VALUES ('ops_lead', 'h', 'Ops Lead', 'ADMIN', 'ALL')"
                ).lastrowid
            )
            mv_id = int(
                conn.execute(
                    """
                    INSERT INTO model_versions (
                        version_tag, embedding_model, classifier_type, calibrator_type,
                        clustering_k, alpha, beta, gamma, tau_high, tau_margin,
                        tau_multi, tau_conflict, tau_sop, tau_novelty, rule_version,
                        val_macro_f1, val_aurc, val_ece, is_active
                    ) VALUES ('grand_v1', ?, 'LINEAR_SVM', 'PLATT_SIGMOID_CV5', ?, ?, ?, ?, ?, ?, ?, ?, 0.42, ?, '1.0.0', 0.90, 0.02, 0.07, 1)
                    """,
                    (
                        EMBEDDING_MODEL_NAME,
                        stack["cl"].n_clusters,
                        stack["router"].config.alpha,
                        stack["router"].config.beta,
                        stack["router"].config.gamma,
                        stack["router"].config.tau_conf,
                        stack["router"].config.tau_margin,
                        stack["router"].config.tau_multi_margin,
                        stack["router"].config.tau_disagree_override_conf,
                        stack["router"].config.tau_nov,
                    ),
                ).lastrowid
            )
            db_cids = stack["cl"].save_clusters_to_db(conn, model_version_id=mv_id, commit=True)
            c_map = {i: int(db_cids[i]) for i in range(len(db_cids))}
            sop_map = sync_sops_to_sqlite(conn, stack["sop"], embedder=stack["embedder"], as_of_date="2026-12-22")

            tickets = [
                (canaries[2], "VPN outage SQLi '; DROP TABLE complaints; --", f"Bearer {canaries[0]} password: {canaries[1]} email {canaries[2]} ip {canaries[3]} id {canaries[4]} phone {canaries[5]} Cisco AnyConnect VPN disconnects DNS timeout."),
                ("acc@nexora.in", "AD Password Expired", "My corporate Active Directory password expired and account is locked out."),
                ("app@nexora.in", "Oracle ORA-01017", "Production billing app failing with ORA-01017 invalid username password error."),
                ("zero@nexora.in", "Quantum FIDO2 enclave error", "Unseen biometric TPM enclave attestation failure code ZX-991."),
                ("sec@nexora.in", "Ransomware alert", "Unauthorized access ransomware detected compromised credential on payroll host."),
                ("fin@nexora.in", "Q4 Vendor Invoice", "Attached vendor catering invoice for conference lunch reimbursement approval."),
            ]
            for snd, sj, bd in tickets:
                stage_single_email(conn, snd, sj, bd, source_type="MANUAL_UI")
            wr = process_intake_batch(conn, stack["gk"].predict_one, batch_size=20)
            assert wr.polled == 6 and wr.ingested >= 4

            ing_rows = conn.execute(
                """
                SELECT e.email_id, e.is_it, q.masked_subject, q.masked_body
                FROM emails_ingested e
                JOIN intake_queue q ON q.sender_hash = e.sender_hash
                GROUP BY e.email_id
                """
            ).fetchall()
            first_comp_id = 0
            for er in ing_rows:
                ms, mb = str(er["masked_subject"]), str(er["masked_body"])
                vec = stack["embedder"].encode([format_email_for_embedding(ms, mb)])[0]
                rd = stack["router"].route_vector(vec, ms, mb)
                pa = stack["prio"].score_email(ms, mb, embedding=vec, routing_decision=rd)
                cf = rd.to_db_complaint_fields(cluster_id_map=c_map)
                pf = pa.to_db_fields()
                comp_id = int(
                    conn.execute(
                        """
                        INSERT INTO complaints (
                            email_id, masked_subject, masked_body, cluster_id, max_centroid_sim,
                            predicted_dept, final_dept, routing_status, priority_level,
                            priority_score, priority_breakdown_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            int(er["email_id"]), ms, mb, cf["cluster_id"], cf["max_centroid_sim"],
                            cf["predicted_dept"], cf["final_dept"], cf["routing_status"],
                            pf["priority_level"], pf["priority_score"], pf["priority_breakdown_json"],
                        ),
                    ).lastrowid
                )
                if first_comp_id == 0:
                    first_comp_id = comp_id
                rf = rd.to_db_routing_decision_fields()
                conn.execute(
                    """
                    INSERT INTO routing_decisions (
                        complaint_id, model_version_id, p_scores_json, s_scores_json,
                        r_scores_json, rule_hits_json, crs_scores_json, triggered_gate, routing_reason
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        comp_id, mv_id, rf["p_scores_json"], rf["s_scores_json"], rf["r_scores_json"],
                        rf["rule_hits_json"], rf["crs_scores_json"], rf["triggered_gate"], rf["routing_reason"],
                    ),
                )
                dr = stack["sop"].draft_reply(
                    ticket_ref=f"G-{comp_id}",
                    masked_subject=ms,
                    masked_body=mb,
                    department=rd.routed_dept,
                    routing_status=rd.routing_status,
                    priority_level=pa.priority_level,
                    sla_target_minutes=pa.sla_target_minutes,
                    embedder=stack["embedder"],
                    query_embedding=vec,
                    as_of_date="2026-12-22",
                )
                d_id = persist_reply_draft(conn, comp_id, dr, sop_id_map=sop_map)
                if comp_id == first_comp_id:
                    transition_draft_approval(conn, d_id, "APPROVED", oid, reason="Grand E2E verified")
            conn.commit()
            assert conn.execute("SELECT COUNT(*) FROM complaints").fetchone()[0] >= 4
            assert conn.execute("SELECT COUNT(*) FROM routing_decisions").fetchone()[0] >= 4
            assert conn.execute("SELECT COUNT(*) FROM reply_drafts").fetchone()[0] >= 4
            assert conn.execute("SELECT COUNT(*) FROM sops").fetchone()[0] == 24
            assert conn.execute("SELECT COUNT(*) FROM audit_logs").fetchone()[0] >= 1

        for suffix in ("", "-wal", "-shm"):
            fp = Path(str(db_path) + suffix)
            if fp.exists():
                raw = fp.read_bytes()
                for c in canaries:
                    assert c.encode("utf-8") not in raw, f"Canary leaked in {fp.name}"
    finally:
        if prev is None:
            os.environ.pop("CP_HMAC_SECRET", None)
        else:
            os.environ["CP_HMAC_SECRET"] = prev


def test_coupled_outage_cascade_priority_sop_summarizer_and_drift_in_live_sqlite(tmp_path: Path) -> None:
    stack = _load_real_stack()
    db_path = tmp_path / "cascade_grand.db"
    init_database(db_path=db_path, reset=True)
    with db_session(db_path) as conn:
        oid = int(
            conn.execute(
                "INSERT INTO officers (username, password_hash, full_name, role, department) VALUES ('adm', 'h', 'Admin', 'ADMIN', 'ALL')"
            ).lastrowid
        )
        mv_id = int(
            conn.execute(
                """
                INSERT INTO model_versions (
                    version_tag, embedding_model, classifier_type, calibrator_type,
                    clustering_k, alpha, beta, gamma, tau_high, tau_margin,
                    tau_multi, tau_conflict, tau_sop, tau_novelty, rule_version,
                    val_macro_f1, val_aurc, val_ece, is_active
                ) VALUES ('cas_v1', ?, 'LINEAR_SVM', 'PLATT_SIGMOID_CV5', ?, ?, ?, ?, ?, ?, ?, ?, 0.42, ?, '1.0.0', 0.90, 0.02, 0.07, 1)
                """,
                (
                    EMBEDDING_MODEL_NAME,
                    stack["cl"].n_clusters,
                    stack["router"].config.alpha,
                    stack["router"].config.beta,
                    stack["router"].config.gamma,
                    stack["router"].config.tau_conf,
                    stack["router"].config.tau_margin,
                    stack["router"].config.tau_multi_margin,
                    stack["router"].config.tau_disagree_override_conf,
                    stack["router"].config.tau_nov,
                ),
            ).lastrowid
        )
        cids = stack["cl"].save_clusters_to_db(conn, model_version_id=mv_id, commit=True)
        vec = stack["embedder"].encode(["Cisco AnyConnect VPN disconnects DNS timeout"])[0]
        rd = stack["router"].route_vector(vec, "VPN down", "Cisco AnyConnect VPN disconnects DNS timeout")
        target_idx = int(rd.nearest_cluster_index)
        target_cid = int(cids[target_idx])
        from config.settings import IT_DEPARTMENTS

        b_ref = stack["drift"].baseline
        sk = b_ref.sim_quantile_sketch
        other_idxs = [i for i in range(len(cids)) if i != target_idx]
        ref_dt = datetime(2026, 12, 22, 14, 0, 0, tzinfo=timezone.utc)
        for h in range(18, 0, -1):
            ts = (ref_dt - timedelta(hours=h)).strftime("%Y-%m-%dT%H:10:00Z")
            tb = (ref_dt - timedelta(hours=h)).strftime("%Y-%m-%dT%H")
            for ci_i, c_pk in enumerate(cids):
                eid = int(conn.execute("INSERT INTO emails_ingested (sender_hash, content_sha256, time_bucket, received_at, is_it, gatekeeper_prob, source_type, pii_redaction_count) VALUES (?, ?, ?, ?, 1, 0.9, 'MANUAL_UI', 0)", (f"s{h}_{ci_i}", f"c{h}_{ci_i}", tb, ts)).lastrowid)
                d_val = IT_DEPARTMENTS[(h + ci_i) % len(IT_DEPARTMENTS)]
                s_val = float(sk[min(len(sk) - 1, int(((h * 7 + ci_i * 13) % 100) * len(sk) / 100))])
                conn.execute("INSERT INTO complaints (email_id, masked_subject, masked_body, cluster_id, max_centroid_sim, predicted_dept, final_dept, routing_status, priority_level, priority_score, priority_breakdown_json) VALUES (?, 'Normal', 'Routine check.', ?, ?, ?, ?, 'AUTO_ROUTED', 'P3', 0.3, '{}')", (eid, c_pk, s_val, d_val, d_val))
        burst_ts = ref_dt.strftime("%Y-%m-%dT%H:20:00Z")
        burst_tb = ref_dt.strftime("%Y-%m-%dT%H")
        burst_docs = []
        first_comp = 0
        for b in range(24):
            eid = int(conn.execute("INSERT INTO emails_ingested (sender_hash, content_sha256, time_bucket, received_at, is_it, gatekeeper_prob, source_type, pii_redaction_count) VALUES (?, ?, ?, ?, 1, 0.98, 'MANUAL_UI', 0)", (f"bs{b}", f"bc{b}", burst_tb, burst_ts)).lastrowid)
            s_b = float(sk[min(len(sk) - 1, int(b * len(sk) / 24))])
            cid_comp = int(conn.execute("INSERT INTO complaints (email_id, masked_subject, masked_body, cluster_id, max_centroid_sim, predicted_dept, final_dept, routing_status, priority_level, priority_score, priority_breakdown_json) VALUES (?, 'VPN down', 'Cisco AnyConnect disconnects DNS timeout.', ?, ?, 'NETWORK', 'NETWORK', 'AUTO_ROUTED', 'P2', 0.6, '{}')", (eid, target_cid, s_b)).lastrowid)
            first_comp = first_comp or cid_comp
            burst_docs.append({"email_id": str(cid_comp), "masked_subject": "VPN down", "masked_body": "Cisco AnyConnect disconnects DNS timeout."})
        for k, ci_pick in enumerate(other_idxs):
            sim_val = float(sk[min(len(sk) - 1, int((k * 19 + 10) % 100 * len(sk) / 100))])
            d_val = IT_DEPARTMENTS[k % len(IT_DEPARTMENTS)]
            eid = int(conn.execute("INSERT INTO emails_ingested (sender_hash, content_sha256, time_bucket, received_at, is_it, gatekeeper_prob, source_type, pii_redaction_count) VALUES (?, ?, ?, ?, 1, 0.95, 'MANUAL_UI', 0)", (f"os{k}", f"oc{k}", burst_tb, burst_ts)).lastrowid)
            conn.execute("INSERT INTO complaints (email_id, masked_subject, masked_body, cluster_id, max_centroid_sim, predicted_dept, final_dept, routing_status, priority_level, priority_score, priority_breakdown_json) VALUES (?, 'Routine', 'Normal IT ticket.', ?, ?, ?, ?, 'AUTO_ROUTED', 'P3', 0.3, '{}')", (eid, cids[ci_pick], sim_val, d_val, d_val))
        conn.commit()
        alerts = scan_sqlite_complaints(conn, reference_utc=burst_ts, lookback_hours=24, include_global_rollup=False)
        persist_spike_alerts(conn, alerts)
        lvl = get_active_spike_levels_from_sqlite(conn, reference_utc=burst_ts, active_window_hours=3).get(target_cid, "NONE")
        assert lvl == "CRITICAL_OUTAGE"
        pa = stack["prio"].score_email("VPN down", "Cisco AnyConnect disconnects DNS timeout.", embedding=vec, routing_decision=rd, active_spike_level=lvl)
        dr = stack["sop"].draft_reply("C-1", "VPN down", "Cisco AnyConnect disconnects DNS timeout.", department=rd.routed_dept, routing_status="AUTO_ROUTED", priority_level=pa.priority_level, active_spike_level=lvl, embedder=stack["embedder"], query_embedding=vec, as_of_date="2026-12-22")
        sr = LexRankSummarizer().summarize_emails(burst_docs, embedder=stack["embedder"], external_centroid=stack["cl"].centroids_[target_idx])
        drep = evaluate_drift_from_sqlite(conn, stack["drift"], (ref_dt - timedelta(hours=6)).strftime("%Y-%m-%dT%H:00:00Z"), ref_dt.strftime("%Y-%m-%dT%H:59:59Z"))
        snap_id = persist_drift_report(conn, drep, model_version_id=mv_id, officer_id=oid, complaint_id=first_comp)
        assert pa.priority_level == "P1" and dr.outage_override_applied is True and sr.extractive_faithfulness == 1.0
        assert drep.overall_status == DRIFT_STATUS_OUTAGE_SKEW and snap_id > 0


def test_all_eleven_phase1_to_5_artifacts_under_200kb_and_manifest_sha256_verified() -> None:
    assert MANIFEST_PATH.exists(), f"Missing manifest: {MANIFEST_PATH}"
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["artifact_count"] == 11
    for entry in manifest["artifacts"]:
        fp = PROJECT_ROOT / entry["path"]
        assert fp.exists(), f"Missing artifact: {fp}"
        assert fp.stat().st_size < 200 * 1024, f"Artifact >= 200KB: {fp}"
        assert _sha256_file(fp) == entry["sha256"], f"SHA-256 mismatch: {fp}"


def test_all_fourteen_300dpi_figures_valid_png_headers_and_width_ge_1500() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["figure_count"] == 14
    for entry in manifest["figures"]:
        fp = PROJECT_ROOT / entry["path"]
        assert fp.exists(), f"Missing figure: {fp}"
        w, h = read_png_dimensions(fp)
        assert w >= MIN_FIGURE_WIDTH_PX and h >= 800, f"Low res figure {fp.name}: {w}x{h}"
        assert _sha256_file(fp) == entry["sha256"]


def test_locked_test_manifest_intact_and_zero_test_peeking(tmp_path: Path) -> None:
    report = run_leakage_audit(
        SPLITS_DIR,
        PII_EVAL_DIR,
        LOCKED_TEST_DIR,
        tmp_path / "leakage_check.json",
    )
    assert report["status"] == "PASS", report


def test_phase5_officer_approval_audit_chain_and_post_edit_pii_block(tmp_path: Path) -> None:
    stack = _load_real_stack()
    db_path = tmp_path / "approval.db"
    init_database(db_path=db_path, reset=True)
    with db_session(db_path) as conn:
        oid = int(conn.execute("INSERT INTO officers (username, password_hash, full_name, role, department) VALUES ('off1', 'h', 'Off 1', 'OFFICER', 'NETWORK')").lastrowid)
        eid = int(conn.execute("INSERT INTO emails_ingested (sender_hash, content_sha256, time_bucket, received_at, is_it, gatekeeper_prob, source_type, pii_redaction_count) VALUES ('s1', 'c1', '2026-12-22T10', '2026-12-22T10:15:00Z', 1, 0.99, 'MANUAL_UI', 0)").lastrowid)
        comp_id = int(conn.execute("INSERT INTO complaints (email_id, masked_subject, masked_body, max_centroid_sim, predicted_dept, final_dept, routing_status, priority_level, priority_score, priority_breakdown_json) VALUES (?, 'VPN', 'AnyConnect disconnects.', 0.7, 'NETWORK', 'NETWORK', 'AUTO_ROUTED', 'P2', 0.6, '{}')", (eid,)).lastrowid)
        sop_map = sync_sops_to_sqlite(conn, stack["sop"], embedder=stack["embedder"], as_of_date="2026-12-22")
        dr = stack["sop"].draft_reply("APP-1", "VPN", "AnyConnect disconnects.", department="NETWORK", as_of_date="2026-12-22")
        did = persist_reply_draft(conn, comp_id, dr, sop_id_map=sop_map)
        with pytest.raises(ValueError):
            transition_draft_approval(conn, did, "EDITED_APPROVED", oid, edited_body="Use temp password: " + "BadPass123!")
        with pytest.raises(ValueError):
            assert_zero_raw_pii_in_draft("Reply to " + "secret" + "@" + "nexora.in")
        res = transition_draft_approval(conn, did, "APPROVED", oid, reason="Verified clean")
        assert res["audit_action"] == "DRAFT_APPROVED"
        with pytest.raises(ValueError):
            transition_draft_approval(conn, did, "REJECTED", oid, reason="Should fail replay")


def test_static_codebase_anti_cheat_zero_stubs_mocks_or_skipped_tests() -> None:
    scan = run_static_anti_cheat_scan(PROJECT_ROOT)
    assert scan["passed"] is True, f"Static anti-cheat violations: {scan['hits']}"


def test_requirements_txt_covers_every_phase1_to_5_import() -> None:
    req_txt = (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    expected_pkgs = (
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "sentence-transformers",
        "matplotlib",
        "joblib",
        "flask",
        "pytest",
        "python-dotenv",
    )
    for pkg in expected_pkgs:
        assert pkg in req_txt, f"Missing dependency in requirements.txt: {pkg}"
    banned = ("dbscan", "openai", "gemini", "ollama", "groq", "langchain", "supabase", "postgresql", "redis", "kafka", "celery")
    for b in banned:
        assert re.search(rf"\b{b}\b", req_txt) is None, f"Banned dependency found in requirements.txt: {b}"
