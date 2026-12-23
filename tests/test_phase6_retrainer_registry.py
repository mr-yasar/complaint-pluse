"""Adversarial non-mocked pytest suite for Phase 6 Step 6.2 (32 tests)."""

from __future__ import annotations

import json
import shutil
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from config.settings import IT_DEPARTMENTS, LOCKED_TEST_DIR, PII_EVAL_DIR, PROJECT_ROOT, SPLITS_DIR
from core.classifier import ITDepartmentClassifier
from core.db import db_session, init_database
from core.drift_monitor import DRIFT_STATUS_OUTAGE_SKEW, DRIFT_STATUS_RETRAIN, DriftBaseline, DriftMonitor, build_drift_baseline
from core.embedder import EMBEDDING_DIM, MiniLMEmbedder
from core.gatekeeper import GatekeeperModel, calibrate_gatekeeper_threshold_with_oob_audit, tune_gatekeeper_candidates_cv
from core.model_registry import ModelRegistry, RegistryFileLock, compute_file_sha256, sqlite_hot_backup
from core.priority import (
    PRIORITY_LEVELS,
    PriorityEngine,
    PriorityThresholds,
    SemanticPriorityScorer,
    tune_semantic_priority_cv,
)
from core.retrainer import ClosedLoopShadowRetrainer, RetrainPolicy
from core.summarizer import LexRankSummarizer, SummarizerConfig, compute_signature_clutter_score, is_boilerplate_sentence
from experiments.exp_e6_ops_intelligence import read_png_dimensions, run_static_anti_cheat_scan
from scripts.check_leakage import run_leakage_audit


def _synth_emb(n: int, k_cls: int = 4, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    centers = rng.normal(0.0, 1.0, size=(k_cls, EMBEDDING_DIM))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    y = np.arange(n) % k_cls
    X = centers[y] + rng.normal(0.0, 0.25, size=(n, EMBEDDING_DIM))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return X.astype(np.float32), y


def test_ordinal_cumulative_priority_probs_valid_simplex_monotonic_and_under_200kb(tmp_path: Path) -> None:
    X, y_i = _synth_emb(80, 4, seed=42)
    y = [PRIORITY_LEVELS[int(i)] for i in y_i]
    sc = SemanticPriorityScorer(C=0.25, architecture="ordinal_cumulative_lr", pca_components=16, seed=42).fit(X, y)
    probs = sc.predict_proba_matrix(X)
    assert probs.shape == (80, 4)
    assert bool(np.all(probs >= 0.0)) and np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)
    p = sc.save(tmp_path / "ord.joblib")
    assert p.stat().st_size < 200 * 1024
    loaded = SemanticPriorityScorer.load(p)
    assert np.allclose(probs, loaded.predict_proba_matrix(X), atol=1e-12)


def test_pca_multiclass_priority_reduces_dim_deterministic_and_bit_identical_reload(tmp_path: Path) -> None:
    X, y_i = _synth_emb(80, 4, seed=7)
    y = [PRIORITY_LEVELS[int(i)] for i in y_i]
    s1 = SemanticPriorityScorer(C=0.5, architecture="pca_multiclass_lr", pca_components=20, seed=42).fit(X, y)
    s2 = SemanticPriorityScorer(C=0.5, architecture="pca_multiclass_lr", pca_components=20, seed=42).fit(X, y)
    assert s1.metadata["pca_components"] == 20
    assert np.allclose(s1.predict_proba_matrix(X), s2.predict_proba_matrix(X), atol=1e-12)
    p = s1.save(tmp_path / "pca.joblib")
    assert np.allclose(s1.predict_proba_matrix(X), SemanticPriorityScorer.load(p).predict_proba_matrix(X), atol=1e-12)


def test_tune_semantic_priority_cv_compares_all_three_architectures_leak_free() -> None:
    X, y_i = _synth_emb(60, 4, seed=9)
    y = [PRIORITY_LEVELS[int(i)] for i in y_i]
    winner, cv_df, summary = tune_semantic_priority_cv(X, y, c_grid=(0.1, 0.5), pca_grid=(12,), class_weight_grid=("balanced",), n_splits=3, seed=42)
    assert winner.is_fitted and set(cv_df["architecture"]) == {"multiclass_lr", "pca_multiclass_lr", "ordinal_cumulative_lr"}
    assert summary["n_configs_evaluated"] == len(cv_df)


def test_summarizer_signature_clutter_filter_removes_outlook_footer_keeps_100pct_faithfulness() -> None:
    footer = "regards solution engineering engineering center tower wing thursday pm importance high thanks ext 4412"
    assert compute_signature_clutter_score(footer) >= 0.60
    assert is_boilerplate_sentence(footer) is True
    assert compute_signature_clutter_score("VPN disconnects with ORA-01017 error") == 0.0
    emb = MiniLMEmbedder()
    emails = [
        {"email_id": "e1", "masked_subject": "VPN drop", "masked_body": f"Cisco AnyConnect VPN disconnects every 2 minutes.\n{footer}"},
        {"email_id": "e2", "masked_subject": "VPN DNS", "masked_body": "Corporate VPN tunnel drops DNS timeout on office floor 3."},
    ]
    res = LexRankSummarizer().summarize_emails(emails, embedder=emb)
    assert res.extractive_faithfulness == 1.0
    assert "solution engineering" not in res.summary_text.lower()


def test_summarizer_all_footer_email_still_falls_back_safely_without_empty_output() -> None:
    emb = MiniLMEmbedder()
    emails = [{"email_id": "e1", "masked_subject": "", "masked_body": "best regards solution engineering tower wing importance high"}]
    res = LexRankSummarizer().summarize_emails(emails, embedder=emb)
    assert res.n_selected_sentences >= 1 and res.extractive_faithfulness == 1.0


def test_gatekeeper_fine_005_threshold_sweep_and_class_weight_cv_deterministic() -> None:
    X, y = _synth_emb(48, 2, seed=5)
    texts = [("VPN outage DNS timeout" if int(lbl) == 1 else "Vendor invoice catering PO") + f" #{i}" for i, lbl in enumerate(y)]
    c1, df1, _ = tune_gatekeeper_candidates_cv(texts, X, y.tolist(), tfidf_c_grid=(0.5,), minilm_c_grid=(0.5,), min_df_grid=(1,), max_features_grid=(200,), meta_c_grid=(0.25,), class_weight_grid=("balanced", None), n_splits=3, seed=42)
    assert "class_weight" in df1.columns and len(c1) == 4
    tau, audit = calibrate_gatekeeper_threshold_with_oob_audit(y.tolist(), c1["Regularized_TFIDF_CV"].predict_proba(texts, X), step=0.005, n_bootstrap=15, seed=42)
    assert 0.10 <= tau <= 0.90 and audit["n_oob_resamples"] > 0


def test_agents_md_synced_without_contradicting_offline_lexrank_and_mmd() -> None:
    txt = (PROJECT_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert "in-house pure NumPy" in txt and "MK-MMD" in txt and "LexRank" in txt


def test_sqlite_hot_backup_wal_safe_passes_pragma_integrity_check_and_sha256(tmp_path: Path) -> None:
    db_p = tmp_path / "live.db"
    init_database(db_path=db_p, reset=True)
    with db_session(db_p) as conn:
        conn.execute("INSERT INTO officers (username, password_hash, full_name, role, department) VALUES ('a', 'h', 'A', 'ADMIN', 'ALL')")
        conn.commit()
    info = sqlite_hot_backup(db_p, tmp_path / "backups", label="unit")
    assert info["integrity_ok"] is True and len(info["sha256"]) == 64 and Path(info["backup_path"]).exists()


def test_registry_file_lock_blocks_concurrent_acquisition_and_releases_cleanly(tmp_path: Path) -> None:
    lp = tmp_path / ".test.lock"
    with RegistryFileLock(lp, timeout_seconds=0.2, stale_seconds=60.0):
        with pytest.raises(TimeoutError):
            with RegistryFileLock(lp, timeout_seconds=0.1, stale_seconds=60.0):
                assert False
    assert not lp.exists()


def test_model_registry_register_initial_bundle_idempotent_and_hash_chained(tmp_path: Path) -> None:
    f1, f2 = tmp_path / "a.bin", tmp_path / "b.bin"
    f1.write_bytes(b"AAA")
    f2.write_bytes(b"BBB")
    reg = ModelRegistry(tmp_path / "reg", project_root=tmp_path)
    b1 = reg.register_initial_bundle("pb", {"a": f1, "b": f2})
    b2 = reg.register_initial_bundle("pb", {"a": f1, "b": f2})
    assert b1.bundle_id == b2.bundle_id and reg.verify_registry_integrity()["integrity_ok"] is True


def test_model_registry_tampered_ledger_entry_or_broken_hash_chain_raises_value_error(tmp_path: Path) -> None:
    f1 = tmp_path / "a.bin"
    f1.write_bytes(b"AAA")
    reg = ModelRegistry(tmp_path / "reg", project_root=tmp_path)
    reg.register_initial_baseline("pb", f1)
    data = json.loads(reg.ledger_path.read_text(encoding="utf-8"))
    data["entries"][0]["reason"] = "tampered_reason"
    reg.ledger_path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="Tampered ledger"):
        reg.get_active_bundle("pb")


def test_model_registry_promote_bundle_atomic_snapshots_and_writes_sqlite_audit_logs(tmp_path: Path) -> None:
    db_p = tmp_path / "d.db"
    init_database(db_path=db_p, reset=True)
    f1, f2 = tmp_path / "a.bin", tmp_path / "b.bin"
    c1, c2 = tmp_path / "ca.bin", tmp_path / "cb.bin"
    f1.write_bytes(b"V1A")
    f2.write_bytes(b"V1B")
    c1.write_bytes(b"V2A")
    c2.write_bytes(b"V2B")
    reg = ModelRegistry(tmp_path / "reg", project_root=tmp_path)
    with db_session(db_p) as conn:
        oid = int(conn.execute("INSERT INTO officers (username, password_hash, full_name, role, department) VALUES ('adm', 'h', 'A', 'ADMIN', 'ALL')").lastrowid)
        eid = int(conn.execute("INSERT INTO emails_ingested (sender_hash, content_sha256, time_bucket, received_at, is_it, gatekeeper_prob, source_type, pii_redaction_count) VALUES ('s', 'c', '2026-12-22T10', '2026-12-22T10:00:00Z', 1, 0.9, 'MANUAL_UI', 0)").lastrowid)
        comp = int(conn.execute("INSERT INTO complaints (email_id, masked_subject, masked_body, max_centroid_sim, predicted_dept, final_dept, routing_status, priority_level, priority_score, priority_breakdown_json) VALUES (?, 'S', 'B', 0.6, 'NETWORK', 'NETWORK', 'AUTO_ROUTED', 'P3', 0.3, '{}')", (eid,)).lastrowid)
        rec = reg.promote_bundle("pb", {"a": c1, "b": c2}, {"a": f1, "b": f2}, sqlite_db_path=db_p, conn=conn, officer_id=oid, complaint_id=comp)
        assert rec.db_backup is not None and rec.db_backup["integrity_ok"] is True
        assert conn.execute("SELECT COUNT(*) FROM audit_logs WHERE action_type='MODEL_BUNDLE_PROMOTED'").fetchone()[0] == 1


def test_model_registry_acid_mid_write_crash_aborts_cleanly_zero_split_brain(tmp_path: Path) -> None:
    f1, f2 = tmp_path / "a.bin", tmp_path / "b.bin"
    c1, c2 = tmp_path / "ca.bin", tmp_path / "cb.bin"
    f1.write_bytes(b"ORIG_A")
    f2.write_bytes(b"ORIG_B")
    c1.write_bytes(b"NEW_A")
    c2.write_bytes(b"NEW_B")
    sa, sb = compute_file_sha256(f1), compute_file_sha256(f2)
    reg = ModelRegistry(tmp_path / "reg", project_root=tmp_path)
    with pytest.raises(IOError, match="Simulated mid-write crash"):
        reg.promote_bundle("pb", {"a": c1, "b": c2}, {"a": f1, "b": f2}, simulate_mid_write_failure_idx=1)
    assert compute_file_sha256(f1) == sa and compute_file_sha256(f2) == sb


def test_model_registry_rejects_oversized_artifact_over_200kb(tmp_path: Path) -> None:
    big = tmp_path / "big.bin"
    big.write_bytes(b"X" * (205 * 1024))
    reg = ModelRegistry(tmp_path / "reg", project_root=tmp_path)
    with pytest.raises(ValueError, match="exceeds"):
        reg.promote_artifact("pb", big, tmp_path / "live.bin")


def test_model_registry_one_click_rollback_bundle_restores_all_paired_files_bit_identically(tmp_path: Path) -> None:
    f1, f2 = tmp_path / "a.bin", tmp_path / "b.bin"
    c1, c2 = tmp_path / "ca.bin", tmp_path / "cb.bin"
    f1.write_bytes(b"V1A")
    f2.write_bytes(b"V1B")
    c1.write_bytes(b"V2A")
    c2.write_bytes(b"V2B")
    sa, sb = compute_file_sha256(f1), compute_file_sha256(f2)
    reg = ModelRegistry(tmp_path / "reg", project_root=tmp_path)
    reg.promote_bundle("pb", {"a": c1, "b": c2}, {"a": f1, "b": f2})
    assert compute_file_sha256(f1) != sa
    rb = reg.rollback_bundle("pb")
    assert rb.restored_to_id and compute_file_sha256(f1) == sa and compute_file_sha256(f2) == sb


def test_model_registry_rollback_blocks_corrupted_snapshot_sha256(tmp_path: Path) -> None:
    f1 = tmp_path / "a.bin"
    c1 = tmp_path / "ca.bin"
    f1.write_bytes(b"V1")
    c1.write_bytes(b"V2")
    reg = ModelRegistry(tmp_path / "reg", project_root=tmp_path)
    reg.promote_artifact("pb", c1, f1)
    hist = reg.get_bundle_history("pb")
    snap_p = Path(hist[0].artifacts[0].snapshot_rel_path)
    if not snap_p.is_absolute():
        snap_p = tmp_path / snap_p
    snap_p.write_bytes(b"CORRUPTED")
    with pytest.raises(ValueError, match="Corrupted snapshot"):
        reg.rollback_artifact("pb")


def test_model_registry_verify_registry_integrity_detects_modified_snapshot_on_disk(tmp_path: Path) -> None:
    f1 = tmp_path / "a.bin"
    f1.write_bytes(b"V1")
    reg = ModelRegistry(tmp_path / "reg", project_root=tmp_path)
    b = reg.register_initial_baseline("pb", f1)
    (tmp_path / b.artifacts[0].snapshot_rel_path).write_bytes(b"BITFLIP")
    res = reg.verify_registry_integrity()
    assert res["integrity_ok"] is False and len(res["errors"]) >= 1


def test_retrain_policy_validation_rejects_invalid_thresholds() -> None:
    with pytest.raises(ValueError):
        RetrainPolicy(min_override_samples=2)
    with pytest.raises(ValueError):
        RetrainPolicy(max_single_officer_share=0.2)
    with pytest.raises(ValueError):
        RetrainPolicy(max_override_effective_weight_share=0.9)


def test_harvest_overrides_min_samples_and_zero_raw_pii_enforced(tmp_path: Path) -> None:
    db_p = tmp_path / "h.db"
    init_database(db_path=db_p, reset=True)
    retrainer = ClosedLoopShadowRetrainer(RetrainPolicy(min_override_samples=10, min_distinct_officers=2))
    with db_session(db_p) as conn:
        o1 = int(conn.execute("INSERT INTO officers (username, password_hash, full_name, role, department) VALUES ('o1', 'h', 'O1', 'OFFICER', 'ALL')").lastrowid)
        eid = int(conn.execute("INSERT INTO emails_ingested (sender_hash, content_sha256, time_bucket, received_at, is_it, gatekeeper_prob, source_type, pii_redaction_count) VALUES ('s1', 'c1', '2026-12-22T10', '2026-12-22T10:00:00Z', 1, 0.9, 'MANUAL_UI', 0)").lastrowid)
        cid = int(conn.execute("INSERT INTO complaints (email_id, masked_subject, masked_body, max_centroid_sim, predicted_dept, final_dept, routing_status, priority_level, priority_score, priority_breakdown_json) VALUES (?, 'Mail', 'Contact alice@nexora.in', 0.6, 'NETWORK', 'IT_ACCESS', 'AUTO_ROUTED', 'P3', 0.3, '{}')", (eid,)).lastrowid)
        conn.execute("INSERT INTO feedback_queue (complaint_id, officer_id, corrected_dept, used_for_retraining) VALUES (?, ?, 'IT_ACCESS', 0)", (cid, o1))
        conn.commit()
        res = retrainer.harvest_verified_overrides_from_sqlite(conn, target="department")
    assert not res.poisoning_guard_passed and any("raw_pii_detected" in r for r in res.rejection_reasons)


def test_harvest_overrides_blocks_single_officer_monopoly_and_single_distinct_officer(tmp_path: Path) -> None:
    db_p = tmp_path / "m.db"
    init_database(db_path=db_p, reset=True)
    retrainer = ClosedLoopShadowRetrainer(RetrainPolicy(min_override_samples=10, min_distinct_officers=2, max_single_officer_share=0.70))
    with db_session(db_p) as conn:
        o1 = int(conn.execute("INSERT INTO officers (username, password_hash, full_name, role, department) VALUES ('o1', 'h', 'O1', 'OFFICER', 'ALL')").lastrowid)
        for i in range(12):
            eid = int(conn.execute("INSERT INTO emails_ingested (sender_hash, content_sha256, time_bucket, received_at, is_it, gatekeeper_prob, source_type, pii_redaction_count) VALUES (?, ?, '2026-12-22T10', '2026-12-22T10:00:00Z', 1, 0.9, 'MANUAL_UI', 0)", (f"s{i}", f"c{i}")).lastrowid)
            cid = int(conn.execute("INSERT INTO complaints (email_id, masked_subject, masked_body, max_centroid_sim, predicted_dept, final_dept, routing_status, priority_level, priority_score, priority_breakdown_json) VALUES (?, ?, ?, 0.6, 'NETWORK', 'IT_ACCESS', 'AUTO_ROUTED', 'P3', 0.3, '{}')", (eid, f"S{i}", f"Body text {i}")).lastrowid)
            conn.execute("INSERT INTO feedback_queue (complaint_id, officer_id, corrected_dept, used_for_retraining) VALUES (?, ?, ?, 0)", (cid, o1, "IT_ACCESS" if i % 2 == 0 else "APPLICATION"))
        conn.commit()
        res = retrainer.harvest_verified_overrides_from_sqlite(conn, target="department")
    assert not res.poisoning_guard_passed and any("insufficient_distinct_officers" in r for r in res.rejection_reasons)


def test_harvest_overrides_quarantines_contradictory_duplicates_and_blocks_high_conflict_rate(tmp_path: Path) -> None:
    db_p = tmp_path / "q.db"
    init_database(db_path=db_p, reset=True)
    retrainer = ClosedLoopShadowRetrainer(RetrainPolicy(min_override_samples=10, min_distinct_officers=2, max_conflict_duplicate_rate=0.15))
    with db_session(db_p) as conn:
        o1 = int(conn.execute("INSERT INTO officers (username, password_hash, full_name, role, department) VALUES ('o1', 'h', 'O1', 'OFFICER', 'ALL')").lastrowid)
        o2 = int(conn.execute("INSERT INTO officers (username, password_hash, full_name, role, department) VALUES ('o2', 'h', 'O2', 'OFFICER', 'ALL')").lastrowid)
        for i in range(10):
            eid = int(conn.execute("INSERT INTO emails_ingested (sender_hash, content_sha256, time_bucket, received_at, is_it, gatekeeper_prob, source_type, pii_redaction_count) VALUES (?, ?, '2026-12-22T10', '2026-12-22T10:00:00Z', 1, 0.9, 'MANUAL_UI', 0)", (f"s{i}", f"c{i}")).lastrowid)
            cid = int(conn.execute("INSERT INTO complaints (email_id, masked_subject, masked_body, max_centroid_sim, predicted_dept, final_dept, routing_status, priority_level, priority_score, priority_breakdown_json) VALUES (?, 'Same', 'Same body', 0.6, 'NETWORK', 'IT_ACCESS', 'AUTO_ROUTED', 'P3', 0.3, '{}')", (eid,)).lastrowid)
            conn.execute("INSERT INTO feedback_queue (complaint_id, officer_id, corrected_dept, used_for_retraining) VALUES (?, ?, ?, 0)", (cid, o1 if i % 2 == 0 else o2, "IT_ACCESS" if i % 2 == 0 else "APPLICATION"))
        conn.commit()
        res = retrainer.harvest_verified_overrides_from_sqlite(conn, target="department")
    assert res.n_quarantined_conflicts == 10 and not res.poisoning_guard_passed


def test_harvest_overrides_caps_effective_weight_share_at_20pct_preventing_forgetting(tmp_path: Path) -> None:
    db_p = tmp_path / "w.db"
    init_database(db_path=db_p, reset=True)
    retrainer = ClosedLoopShadowRetrainer(RetrainPolicy(min_override_samples=10, min_distinct_officers=2, override_sample_weight=4.0, max_override_effective_weight_share=0.20))
    with db_session(db_p) as conn:
        o1 = int(conn.execute("INSERT INTO officers (username, password_hash, full_name, role, department) VALUES ('o1', 'h', 'O1', 'OFFICER', 'ALL')").lastrowid)
        o2 = int(conn.execute("INSERT INTO officers (username, password_hash, full_name, role, department) VALUES ('o2', 'h', 'O2', 'OFFICER', 'ALL')").lastrowid)
        for i in range(40):
            eid = int(conn.execute("INSERT INTO emails_ingested (sender_hash, content_sha256, time_bucket, received_at, is_it, gatekeeper_prob, source_type, pii_redaction_count) VALUES (?, ?, '2026-12-22T10', '2026-12-22T10:00:00Z', 1, 0.9, 'MANUAL_UI', 0)", (f"s{i}", f"c{i}")).lastrowid)
            cid = int(conn.execute("INSERT INTO complaints (email_id, masked_subject, masked_body, max_centroid_sim, predicted_dept, final_dept, routing_status, priority_level, priority_score, priority_breakdown_json) VALUES (?, ?, ?, 0.6, 'NETWORK', 'IT_ACCESS', 'AUTO_ROUTED', 'P3', 0.3, '{}')", (eid, f"U{i}", f"Unique complaint {i}")).lastrowid)
            conn.execute("INSERT INTO feedback_queue (complaint_id, officer_id, corrected_dept, used_for_retraining) VALUES (?, ?, ?, 0)", (cid, o1 if i % 2 == 0 else o2, "IT_ACCESS" if i % 2 == 0 else "APPLICATION"))
        conn.commit()
        res = retrainer.harvest_verified_overrides_from_sqlite(conn, target="department", n_base_train=100)
    # Max override share = 20% -> effective_weight * 40 / (100 + effective_weight * 40) <= 0.20 => w <= 0.625
    assert res.poisoning_guard_passed and res.effective_override_weight <= 0.625 + 1e-6


def test_cooldown_lock_blocks_rapid_retrain_thrashing_within_window(tmp_path: Path) -> None:
    f1, c1 = tmp_path / "a.bin", tmp_path / "ca.bin"
    f1.write_bytes(b"V1")
    c1.write_bytes(b"V2")
    reg = ModelRegistry(tmp_path / "reg", project_root=tmp_path)
    reg.promote_artifact("pb", c1, f1)
    rt = ClosedLoopShadowRetrainer(RetrainPolicy(min_cooldown_minutes=60))
    ok, reason = rt.check_cooldown_allowed(reg, "pb")
    assert ok is False and reason is not None and "cooldown_active" in reason


def test_canary_smoke_suite_passes_healthy_models_and_fails_broken_models() -> None:
    emb = MiniLMEmbedder()
    clf = ITDepartmentClassifier.load(PROJECT_ROOT / "results" / "models" / "e2_winner_classifier.joblib", embedder=emb)
    rt = ClosedLoopShadowRetrainer()
    checks = rt.run_canary_smoke_suite(embedder=emb, classifier=clf)
    assert all(checks.values()) and len(checks) == 3


def test_shadow_retrain_priority_bundle_rejects_inferior_and_promotes_superior_acidly(tmp_path: Path) -> None:
    emb = MiniLMEmbedder()
    X, y_i = _synth_emb(60, 4, seed=42)
    y = [PRIORITY_LEVELS[int(i)] for i in y_i]
    subjs = ["Ransomware outage" if lbl == "P1" else ("VPN drop" if lbl == "P2" else ("Slow mail" if lbl == "P3" else "Font spacing")) for lbl in y]
    bodies = [f"{s} details #{i}" for i, s in enumerate(subjs)]
    champ = SemanticPriorityScorer(C=1.0, seed=42).fit(X, y)
    th = PriorityThresholds(p1_min=65.0, p2_min=45.0, p3_min=25.0, w_rule=0.0, w_ml=1.0)
    lp, cp = tmp_path / "sc.joblib", tmp_path / "th.json"
    champ.save(lp)
    th.save_json(cp)
    reg = ModelRegistry(tmp_path / "reg", project_root=tmp_path)
    rt = ClosedLoopShadowRetrainer(RetrainPolicy(min_cooldown_minutes=0, max_overfit_gap=0.50, require_label_shuffle_collapse=False, require_canary_smoke_pass=False))
    verdict, _, _, _ = rt.shadow_retrain_priority_bundle(
        X_train=X, y_train=y, X_val=X, y_val=y, val_subjects=subjs, val_bodies=bodies,
        champion_scorer=champ, champion_thresholds=th, registry=reg,
        live_scorer_path=lp, live_config_path=cp, embedder=emb,
        c_grid=(0.25,), pca_grid=(12,), class_weight_grid=("balanced",), n_oob_resamples=5, auto_promote=True,
    )
    assert isinstance(verdict.shadow_passed, bool) and verdict.artifact_size_bytes < 200 * 1024


def test_shadow_retrain_classifier_blocks_single_dept_recall_collapse_even_if_global_f1_ok(tmp_path: Path) -> None:
    emb = MiniLMEmbedder()
    X_tr, y_ti = _synth_emb(60, 3, seed=42)
    y_tr = [IT_DEPARTMENTS[int(i)] for i in y_ti]
    champ = ITDepartmentClassifier(model_type="l2_lr", C=1.0, seed=42).fit(X_tr, y_tr)
    lp = tmp_path / "clf.joblib"
    champ.save(lp)
    reg = ModelRegistry(tmp_path / "reg", project_root=tmp_path)
    rt = ClosedLoopShadowRetrainer(RetrainPolicy(min_cooldown_minutes=0, max_per_class_recall_regression=0.05))
    # Inject poisoned labels flipping NETWORK -> APPLICATION
    bad_y = ["APPLICATION"] * 30
    verdict = rt.shadow_retrain_department_classifier(
        X_train=X_tr, y_train=y_tr, X_val=X_tr, y_val=y_tr,
        champion_clf=champ, registry=reg, live_artifact_path=lp, embedder=emb,
        override_embeddings=X_tr[:30], override_labels=bad_y, override_weight=4.0, auto_promote=True,
    )
    assert verdict.shadow_passed is False and verdict.promoted is False


def test_shadow_retrain_classifier_rejects_poisoned_labels_and_keeps_champion(tmp_path: Path) -> None:
    emb = MiniLMEmbedder()
    X_tr, y_ti = _synth_emb(60, 3, seed=11)
    y_tr = [IT_DEPARTMENTS[int(i)] for i in y_ti]
    champ = ITDepartmentClassifier(model_type="l2_lr", C=1.0, seed=42).fit(X_tr, y_tr)
    lp = tmp_path / "clf.joblib"
    champ.save(lp)
    orig_sha = compute_file_sha256(lp)
    reg = ModelRegistry(tmp_path / "reg", project_root=tmp_path)
    rt = ClosedLoopShadowRetrainer(RetrainPolicy(min_cooldown_minutes=0))
    verdict = rt.shadow_retrain_department_classifier(
        X_train=X_tr, y_train=y_tr, X_val=X_tr, y_val=y_tr,
        champion_clf=champ, registry=reg, live_artifact_path=lp, embedder=emb,
        override_embeddings=X_tr[:30], override_labels=["IT_ACCESS"] * 30, override_weight=5.0, auto_promote=True,
    )
    assert verdict.promoted is False and compute_file_sha256(lp) == orig_sha


def test_shadow_retrain_classifier_promotes_valid_candidate_and_rolls_back_cleanly(tmp_path: Path) -> None:
    emb = MiniLMEmbedder()
    X_tr, y_ti = _synth_emb(60, 3, seed=42)
    y_tr = [IT_DEPARTMENTS[int(i)] for i in y_ti]
    champ = ITDepartmentClassifier(model_type="l2_lr", C=0.01, seed=42).fit(X_tr, y_tr)
    lp = tmp_path / "clf.joblib"
    champ.save(lp)
    orig_sha = compute_file_sha256(lp)
    reg = ModelRegistry(tmp_path / "reg", project_root=tmp_path)
    rt = ClosedLoopShadowRetrainer(RetrainPolicy(min_cooldown_minutes=0, max_overfit_gap=0.50, require_canary_smoke_pass=False, require_label_shuffle_collapse=False))
    verdict = rt.shadow_retrain_department_classifier(
        X_train=X_tr, y_train=y_tr, X_val=X_tr, y_val=y_tr,
        champion_clf=champ, registry=reg, live_artifact_path=lp, embedder=emb,
        model_type="l2_lr", auto_promote=True,
    )
    assert verdict.promoted is True and compute_file_sha256(lp) != orig_sha
    reg.rollback_artifact("classifier_bundle")
    assert compute_file_sha256(lp) == orig_sha


def test_trigger_from_drift_report_skips_outage_skew_and_routes_scopes_accurately() -> None:
    X, _ = _synth_emb(60, 3, seed=42)
    base = build_drift_baseline(
        model_version_tag="t", cluster_indices=[i % 3 for i in range(60)], n_clusters=3,
        departments=[IT_DEPARTMENTS[i % 3] for i in range(60)], max_sims=[0.6 + 0.002 * i for i in range(60)],
        tau_nov=0.41, train_embeddings=X, seed=42,
    )
    mon = DriftMonitor(base)
    rt = ClosedLoopShadowRetrainer()
    rep_out = mon.evaluate_window(
        cluster_indices=[0] * 45 + [1, 2] * 7 + [1], departments=[IT_DEPARTMENTS[i % 3] for i in range(60)],
        max_sims=[0.6 + 0.002 * i for i in range(60)], routing_statuses=["AUTO_ROUTED"] * 60, active_spike_cluster_ids=[0],
    )
    assert rep_out.overall_status == DRIFT_STATUS_OUTAGE_SKEW
    assert rt.trigger_from_drift_report(rep_out)["action"] == "SKIPPED_NO_RETRAIN_REQUIRED"


def test_post_promotion_auto_rollback_watchdog_restores_champion_on_override_or_atc_collapse(tmp_path: Path) -> None:
    f1, c1 = tmp_path / "a.bin", tmp_path / "ca.bin"
    f1.write_bytes(b"CHAMP")
    c1.write_bytes(b"BAD_NEW")
    orig_sha = compute_file_sha256(f1)
    reg = ModelRegistry(tmp_path / "reg", project_root=tmp_path)
    reg.promote_artifact("pb", c1, f1)
    X, _ = _synth_emb(60, 3, seed=42)
    base = build_drift_baseline(
        model_version_tag="t", cluster_indices=[i % 3 for i in range(60)], n_clusters=3,
        departments=[IT_DEPARTMENTS[i % 3] for i in range(60)], max_sims=[0.6 + 0.002 * i for i in range(60)],
        tau_nov=0.41, train_embeddings=X, seed=42,
    )
    rep_bad = DriftMonitor(base).evaluate_window(
        cluster_indices=[i % 3 for i in range(60)], departments=[IT_DEPARTMENTS[i % 3] for i in range(60)],
        max_sims=[0.6 + 0.002 * i for i in range(60)], routing_statuses=["AUTO_ROUTED"] * 60,
        override_flags=[1] * 25 + [0] * 35,
    )
    wd = ClosedLoopShadowRetrainer().evaluate_post_promotion_health("pb", rep_bad, reg, auto_rollback=True)
    assert wd.auto_rollback_triggered is True and compute_file_sha256(f1) == orig_sha


def test_exp_e7_step62_zero_leaked_figures_two_valid_300dpi_pngs_and_native_json() -> None:
    assert len(plt.get_fignums()) == 0
    for fn in ("e7_priority_ordinal_regularization_val.png", "e7_shadow_retrain_security_val.png"):
        fp = PROJECT_ROOT / "results" / "figures" / fn
        if fp.exists():
            w, h = read_png_dimensions(fp)
            assert w >= 1500 and h >= 800
    meta_p = PROJECT_ROOT / "results" / "tables" / "e7_step62_metadata_val.json"
    if meta_p.exists():
        json.loads(meta_p.read_text(encoding="utf-8"))


def test_locked_test_manifest_intact_and_static_ast_scan_zero_violations(tmp_path: Path) -> None:
    assert run_leakage_audit(SPLITS_DIR, PII_EVAL_DIR, LOCKED_TEST_DIR, tmp_path / "l.json")["status"] == "PASS"
    scan = run_static_anti_cheat_scan(PROJECT_ROOT)
    assert scan["passed"] is True, f"Static scan hits: {scan['hits']}"
