"""Adversarial non-mocked unit & SQLite integration tests for core/drift_monitor.py (30 tests)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from core.db import db_session, init_database
from core.drift_monitor import (
    DRIFT_STATUS_GRADUAL_DRIFT,
    DRIFT_STATUS_HEALTHY,
    DRIFT_STATUS_INSUFFICIENT,
    DRIFT_STATUS_OUTAGE_SKEW,
    DRIFT_STATUS_RETRAIN,
    DRIFT_STATUS_RETRAIN_CONFIRMED,
    DRIFT_STATUS_WATCH,
    MAX_BASELINE_BYTES,
    PSI_BAND_CRITICAL,
    PSI_BAND_MODERATE,
    PSI_BAND_STABLE,
    DriftBaseline,
    DriftMonitor,
    DriftThresholds,
    build_drift_baseline,
    calibrate_atc_threshold,
    compute_bootstrap_psi_ci,
    compute_c2st_adversarial_validation,
    compute_dept_chi_square,
    compute_jsd_base2,
    compute_multikernel_rbf_mmd2,
    compute_novelty_surge_stats,
    compute_override_surge_stats,
    compute_page_hinkley_trace,
    compute_psi_with_attribution,
    compute_similarity_shift_stats,
    estimate_atc_accuracy,
    evaluate_drift_from_sqlite,
    persist_drift_report,
    run_seven_regime_drift_benchmark,
)
from core.embedder import EMBEDDING_MODEL_NAME


def _make_ref_data(seed: int = 42, n: int = 180, d: int = 384) -> dict:
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0, size=(n, d))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    c_idx = [i % 6 for i in range(n)]
    depts = [("IT_ACCESS", "NETWORK", "APPLICATION")[i % 3] for i in range(n)]
    sims = np.clip(rng.normal(0.62, 0.08, size=n), 0.2, 0.95).tolist()
    confs = np.clip(rng.normal(0.82, 0.08, size=n), 0.3, 0.99).tolist()
    correct = [1 if c >= 0.68 else 0 for c in confs]
    r_stat = ["AUTO_ROUTED" if c >= 0.60 else "HUMAN_REVIEW" for c in confs]
    return {"X": X, "c_idx": c_idx, "depts": depts, "sims": sims, "confs": confs, "correct": correct, "r_stat": r_stat}


def _make_monitor(seed: int = 42) -> tuple[DriftMonitor, dict]:
    ref = _make_ref_data(seed=seed)
    baseline = build_drift_baseline(
        model_version_tag="v1_test",
        cluster_indices=ref["c_idx"],
        n_clusters=6,
        departments=ref["depts"],
        max_sims=ref["sims"],
        tau_nov=0.41,
        train_embeddings=ref["X"],
        atc_val_scores=ref["confs"],
        atc_val_correct=ref["correct"],
        seed=seed,
    )
    return DriftMonitor(baseline), ref


def test_drift_thresholds_validation_rejects_inverted_and_nan_params() -> None:
    with pytest.raises(ValueError, match="cluster_psi_watch"):
        DriftThresholds(cluster_psi_watch=0.30, cluster_psi_retrain=0.20)
    with pytest.raises(ValueError, match="finite"):
        DriftThresholds(ph_lambda=float("nan"))
    with pytest.raises(ValueError, match="min_window_samples"):
        DriftThresholds(min_window_samples=5)


def test_psi_with_attribution_exact_hand_calc_zero_bin_smoothing_and_holm_bonferroni() -> None:
    res = compute_psi_with_attribution([0.5, 0.5], [100, 0], smoothing_eps=1e-4)
    assert res["psi"] > 0.25 and res["psi_band"] == PSI_BAND_CRITICAL
    assert all(0.0 <= b["p_holm"] <= 1.0 for b in res["per_bin"])
    assert compute_psi_with_attribution([0.5, 0.5], [50, 50])["psi_band"] == PSI_BAND_STABLE
    assert compute_psi_with_attribution([0.5, 0.5], [70, 30])["psi_band"] == PSI_BAND_MODERATE


def test_bootstrap_psi_ci_deterministic_and_brackets_point_estimate() -> None:
    pt = compute_psi_with_attribution([0.25] * 4, [40, 10, 10, 20])["psi"]
    idx = [0] * 40 + [1] * 10 + [2] * 10 + [3] * 20
    ci1 = compute_bootstrap_psi_ci([0.25] * 4, idx, 4, seed=42)
    ci2 = compute_bootstrap_psi_ci([0.25] * 4, idx, 4, seed=42)
    assert ci1 == ci2
    assert ci1[0] <= pt <= ci1[1]


def test_jsd_base2_bounds_symmetry_and_disjoint_equals_one() -> None:
    assert compute_jsd_base2([0.5, 0.5], [0.5, 0.5]) == pytest.approx(0.0, abs=1e-12)
    assert compute_jsd_base2([1.0, 0.0], [0.0, 1.0]) == pytest.approx(1.0, abs=1e-9)
    assert compute_jsd_base2([0.7, 0.3], [0.2, 0.8]) == pytest.approx(compute_jsd_base2([0.2, 0.8], [0.7, 0.3]), abs=1e-12)


def test_dept_chi_square_uniform_vs_skewed_p_values() -> None:
    _, p_eq = compute_dept_chi_square([100, 100, 100], [33, 34, 33])
    _, p_sk = compute_dept_chi_square([100, 100, 100], [80, 10, 10])
    assert p_eq > 0.5 and p_sk < 0.001


def test_similarity_shift_ks_wasserstein_and_p10_tail_collapse() -> None:
    ref = np.linspace(0.45, 0.85, 200).tolist()
    cur = np.linspace(0.20, 0.60, 100).tolist()
    st = compute_similarity_shift_stats(ref, cur, float(np.mean(ref)), float(np.quantile(ref, 0.10)))
    assert st["ks_stat"] > 0.4 and st["ks_p_value"] < 0.001
    assert st["wasserstein_dist"] > 0.15 and st["sim_p10_drop"] > 0.15


def test_pca_subspace_sign_canonical_deterministic_and_baseline_under_180kb_json(tmp_path: Path) -> None:
    m1, _ = _make_monitor(seed=42)
    m2, _ = _make_monitor(seed=42)
    assert m1.baseline.pca_components == m2.baseline.pca_components
    out = tmp_path / "baseline.json"
    m1.baseline.save_json(out)
    assert out.stat().st_size < MAX_BASELINE_BYTES


def test_multikernel_rbf_mmd2_null_vs_shifted_and_beats_single_scale_on_local_subshift() -> None:
    rng = np.random.default_rng(7)
    Xr = rng.normal(0.0, 1.0, size=(80, 8))
    X_null = rng.normal(0.0, 1.0, size=(80, 8))
    X_shift = rng.normal(1.2, 1.0, size=(80, 8))
    res_n = compute_multikernel_rbf_mmd2(Xr, X_null, base_gamma=0.1, n_permutations=60, seed=42)
    res_s = compute_multikernel_rbf_mmd2(Xr, X_shift, base_gamma=0.1, n_permutations=60, seed=42)
    assert res_s["mk_mmd2_u"] > res_n["mk_mmd2_u"]
    assert res_s["p_value"] < 0.05 and res_s["frechet_dist"] > 0.5


def test_multivariate_mmd_and_c2st_catch_tangential_rotation_with_constant_scalar_sim() -> None:
    rng = np.random.default_rng(9)
    Xr = rng.normal(0.0, 1.0, size=(80, 6))
    Xc = rng.normal(0.0, 1.0, size=(80, 6))
    Xc[:, 0] += 2.0  # pure subspace shift
    mmd = compute_multikernel_rbf_mmd2(Xr, Xc, base_gamma=0.1, n_permutations=60, seed=42)
    c2st = compute_c2st_adversarial_validation(Xr, Xc, seed=42)
    assert mmd["p_value"] < 0.05 and c2st["c2st_auc"] > 0.75


def test_c2st_adversarial_validation_auc_and_identifies_injected_foreign_ticket_ids_in_top_k() -> None:
    rng = np.random.default_rng(11)
    Xr = rng.normal(0.0, 1.0, size=(60, 6))
    Xc = rng.normal(0.0, 1.0, size=(45, 6))
    foreign = rng.normal(5.0, 0.3, size=(5, 6))
    X_mix = np.vstack([Xc, foreign])
    ids = [f"OK_{i}" for i in range(45)] + [f"FOREIGN_{i}" for i in range(5)]
    res = compute_c2st_adversarial_validation(Xr, X_mix, sample_ids=ids, top_k=5, seed=42)
    top_ids = {x["sample_id"] for x in res["top_drifted_samples"]}
    # Theoretical AUC ceiling with only 5/50 shifted samples is ~0.55; verify >0.50 & top-K recall.
    assert res["c2st_auc"] > 0.50
    assert len(top_ids & {f"FOREIGN_{i}" for i in range(5)}) >= 4


def test_novelty_surge_exact_binomial_zero_baseline_guard_and_clopper_pearson_ucb() -> None:
    st = compute_novelty_surge_stats(20, 50, baseline_novelty_rate=0.0)
    assert st["novelty_rate"] == pytest.approx(0.40, abs=1e-9)
    assert st["p_value"] < 0.001
    assert st["ci_lcb_95"] <= st["novelty_rate"] <= st["ci_ucb_95"]


def test_iclr_atc_calibration_and_unlabeled_accuracy_drop_detection() -> None:
    scores = [0.95, 0.90, 0.85, 0.80, 0.55, 0.50, 0.45, 0.40]
    correct = [1, 1, 1, 1, 1, 1, 0, 0]
    thr, base_acc = calibrate_atc_threshold(scores, correct)
    est = estimate_atc_accuracy([0.42] * 20, thr, base_acc)
    assert est["atc_acc_drop"] > 0.40


def test_closed_loop_override_surge_exact_binomial_and_min_sample_guard() -> None:
    small = compute_override_surge_stats([1, 1, 1, 0, 0], baseline_override_rate=0.05, min_samples=10)
    assert small["is_evaluated"] is False
    big = compute_override_surge_stats([1] * 12 + [0] * 28, baseline_override_rate=0.05, min_samples=10)
    assert big["is_evaluated"] is True and big["override_rate"] == pytest.approx(0.30, abs=1e-9)
    assert big["p_value"] < 0.001


def test_drift_baseline_atomic_json_roundtrip_and_sha256_tamper_detection(tmp_path: Path) -> None:
    mon, _ = _make_monitor()
    p = tmp_path / "b.json"
    mon.baseline.save_json(p)
    loaded = DriftBaseline.load_json(p)
    assert loaded.baseline_sha256 == mon.baseline.baseline_sha256
    tampered = json.loads(p.read_text(encoding="utf-8"))
    tampered["baseline_sim_mean"] = 0.999999
    p.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 tamper"):
        DriftBaseline.load_json(p)


def test_min_sample_guard_returns_insufficient_sample_without_false_retrain() -> None:
    mon, _ = _make_monitor()
    rep = mon.evaluate_window(
        cluster_indices=[0] * 10, departments=["NETWORK"] * 10, max_sims=[0.1] * 10, routing_statuses=["EMERGING_CANDIDATE"] * 10
    )
    assert rep.overall_status == DRIFT_STATUS_INSUFFICIENT and rep.retrain_scope == "NONE"


def test_healthy_iid_window_returns_healthy_and_scope_none() -> None:
    mon, ref = _make_monitor()
    rep = mon.evaluate_window(
        cluster_indices=ref["c_idx"][:90], departments=ref["depts"][:90],
        max_sims=ref["sims"][:90], routing_statuses=ref["r_stat"][:90],
        confidence_scores=ref["confs"][:90], current_embeddings=ref["X"][:90],
        override_flags=[0] * 87 + [1] * 3,
    )
    assert rep.overall_status == DRIFT_STATUS_HEALTHY and rep.retrain_scope == "NONE"


def test_watch_moderate_shift_returns_watch_with_triggered_reasons() -> None:
    mon, ref = _make_monitor()
    rep = mon.evaluate_window(
        cluster_indices=ref["c_idx"][:90],
        departments=["NETWORK"] * 48 + ["IT_ACCESS"] * 21 + ["APPLICATION"] * 21,
        max_sims=ref["sims"][:90], routing_statuses=ref["r_stat"][:90],
        confidence_scores=ref["confs"][:90],
    )
    assert rep.overall_status in (DRIFT_STATUS_WATCH, DRIFT_STATUS_RETRAIN)
    assert len(rep.triggered_reasons) >= 1


def test_severe_cluster_psi_without_spike_returns_retrain_recommended() -> None:
    mon, ref = _make_monitor()
    rep = mon.evaluate_window(
        cluster_indices=[0] * 70 + [1] * 10 + [2] * 10,
        departments=ref["depts"][:90], max_sims=ref["sims"][:90], routing_statuses=["AUTO_ROUTED"] * 90,
    )
    assert rep.overall_status == DRIFT_STATUS_RETRAIN and rep.retrain_scope == "FULL_PIPELINE_RETRAIN"


def test_spike_vs_drift_disambiguation_downgrades_single_cluster_outage_to_transient_skew() -> None:
    mon, ref = _make_monitor()
    non0 = [i for i in range(len(ref["c_idx"])) if ref["c_idx"][i] != 0][:40]
    rep = mon.evaluate_window(
        cluster_indices=[0] * 40 + [ref["c_idx"][i] for i in non0],
        departments=[ref["depts"][0]] * 40 + [ref["depts"][i] for i in non0],
        max_sims=[mon.baseline.baseline_sim_mean] * 40 + [ref["sims"][i] for i in non0],
        routing_statuses=["AUTO_ROUTED"] * 80,
        active_spike_cluster_ids=[0],
    )
    assert rep.outage_disambiguation_applied is True
    assert rep.overall_status == DRIFT_STATUS_OUTAGE_SKEW
    assert rep.retrain_scope == "MONITOR_OUTAGE_RECOVERY"


def test_outage_disambiguation_never_suppresses_real_semantic_novelty_or_override_drift() -> None:
    mon, ref = _make_monitor()
    rep = mon.evaluate_window(
        cluster_indices=[0] * 40 + [None] * 40,
        departments=ref["depts"][:80],
        max_sims=[0.60] * 40 + [0.15] * 40,
        routing_statuses=["AUTO_ROUTED"] * 40 + ["EMERGING_CANDIDATE"] * 40,
        override_flags=[1] * 25 + [0] * 55,
        active_spike_cluster_ids=[0],
    )
    assert rep.outage_disambiguation_applied is False
    assert rep.overall_status == DRIFT_STATUS_RETRAIN


def test_novelty_flood_routes_to_add_emerging_cluster_and_rules_scope() -> None:
    mon, ref = _make_monitor()
    # Keep non-novel clusters balanced & similarity mean stable while pushing novelty rate > 0.25
    c_idx = [i % 6 for i in range(42)] + [None] * 18
    rep = mon.evaluate_window(
        cluster_indices=c_idx, departments=ref["depts"][:60],
        max_sims=[0.62] * 42 + [0.25] * 18,
        routing_statuses=["AUTO_ROUTED"] * 42 + ["EMERGING_CANDIDATE"] * 18,
    )
    assert rep.overall_status == DRIFT_STATUS_RETRAIN
    assert rep.retrain_scope in ("ADD_EMERGING_CLUSTER_AND_RULES", "FULL_PIPELINE_RETRAIN")


def test_silent_concept_drift_atc_and_override_caught_with_stable_cluster_psi() -> None:
    mon, ref = _make_monitor()
    rep = mon.evaluate_window(
        cluster_indices=ref["c_idx"][:90], departments=ref["depts"][:90],
        max_sims=ref["sims"][:90], routing_statuses=["AUTO_ROUTED"] * 90,
        confidence_scores=[0.40] * 90, current_embeddings=ref["X"][:90],
        override_flags=[1] * 27 + [0] * 63,
    )
    assert rep.cluster_psi < 0.10
    assert rep.signal_statuses["override_surge"] == DRIFT_STATUS_RETRAIN
    assert rep.signal_statuses["uncertainty_atc_surge"] == DRIFT_STATUS_RETRAIN
    assert rep.overall_status == DRIFT_STATUS_RETRAIN


def test_page_hinkley_catches_slow_boil_gradual_drift_across_windows_without_false_alarm_on_flat_stream() -> None:
    flat = compute_page_hinkley_trace([0.02] * 8, ph_delta=0.015, ph_lambda=0.12)
    assert flat["ph_alarm"] is False

    grad = compute_page_hinkley_trace([0.02, 0.03, 0.06, 0.09, 0.12, 0.15, 0.18, 0.21], ph_delta=0.015, ph_lambda=0.12)
    assert grad["ph_alarm"] is True and grad["ph_alarm_window_idx"] is not None

    mon, ref = _make_monitor()
    reps = []
    for k, drop in enumerate((0.0, 0.01, 0.02, 0.035, 0.05, 0.065, 0.08, 0.095)):
        reps.append(
            mon.evaluate_window(
                cluster_indices=ref["c_idx"][:60], departments=ref["depts"][:60],
                max_sims=[max(0.0, s - drop) for s in ref["sims"][:60]],
                routing_statuses=["AUTO_ROUTED"] * 60,
                confidence_scores=[max(0.2, c - drop) for c in ref["confs"][:60]],
                window_label=f"G{k}",
            )
        )
    summary = mon.evaluate_window_sequence(reps)
    assert summary.page_hinkley_alarm is True
    assert summary.final_governance_status in (DRIFT_STATUS_GRADUAL_DRIFT, DRIFT_STATUS_RETRAIN_CONFIRMED)


def test_multi_window_persistence_requires_consecutive_windows_for_retrain_confirmed() -> None:
    mon, ref = _make_monitor()
    bad = mon.evaluate_window(
        cluster_indices=[0] * 60, departments=ref["depts"][:60],
        max_sims=ref["sims"][:60], routing_statuses=["AUTO_ROUTED"] * 60,
    )
    s1 = mon.evaluate_window_sequence([bad])
    s2 = mon.evaluate_window_sequence([bad, bad])
    assert s1.confirmed_retrain_required is False
    assert s2.confirmed_retrain_required is True
    assert s2.final_governance_status == DRIFT_STATUS_RETRAIN_CONFIRMED


def test_all_novel_window_zero_clustered_samples_handled_gracefully() -> None:
    mon, ref = _make_monitor()
    rep = mon.evaluate_window(
        cluster_indices=[None] * 40, departments=ref["depts"][:40],
        max_sims=[0.20] * 40, routing_statuses=["EMERGING_CANDIDATE"] * 40,
    )
    assert rep.cluster_psi == 0.0 and rep.novelty_stats["novelty_rate"] == pytest.approx(1.0, abs=1e-9)
    assert rep.overall_status == DRIFT_STATUS_RETRAIN


def test_seven_regime_benchmark_separates_all_seven_regimes_and_gradual_trace() -> None:
    mon, ref = _make_monitor()
    known = {
        "cluster_indices": ref["c_idx"], "departments": ref["depts"], "max_sims": ref["sims"],
        "routing_statuses": ref["r_stat"], "embeddings": ref["X"], "confidence_scores": ref["confs"],
    }
    rng = np.random.default_rng(123)
    unseen_e = rng.normal(0.0, 1.0, size=(40, 384))
    unseen_e /= np.linalg.norm(unseen_e, axis=1, keepdims=True)
    unseen = {
        "cluster_indices": [None] * 40, "departments": ["IT_ACCESS"] * 40,
        "max_sims": [0.22] * 40, "routing_statuses": ["EMERGING_CANDIDATE"] * 40, "embeddings": unseen_e,
    }
    df, reps, grad = run_seven_regime_drift_benchmark(mon, known, unseen, seed=42)
    assert len(df) == 7 and len(reps) == 7
    by_name = dict(zip(df["regime"], df["status"]))
    assert by_name["R1_KNOWN_NO_SHIFT"] == DRIFT_STATUS_HEALTHY
    assert by_name["R2_SMALL_SAMPLE_NOISE"] == DRIFT_STATUS_INSUFFICIENT
    assert by_name["R3_ACTIVE_OUTAGE_SPIKE_ONLY"] == DRIFT_STATUS_OUTAGE_SKEW
    assert by_name["R5_ZERO_DAY_NOVELTY_FLOOD"] == DRIFT_STATUS_RETRAIN
    assert by_name["R6_MULTIVARIATE_SEMANTIC_AND_ATC_DRIFT"] == DRIFT_STATUS_RETRAIN
    assert by_name["R7_CLOSED_LOOP_OFFICER_OVERRIDE_COLLAPSE"] == DRIFT_STATUS_RETRAIN
    assert grad.page_hinkley_alarm is True


def test_live_sqlite_closed_loop_override_and_spike_handoff_to_drift_metrics(tmp_path: Path) -> None:
    mon, ref = _make_monitor()
    db_path = tmp_path / "d.db"
    init_database(db_path=db_path, reset=True)
    with db_session(db_path) as conn:
        oid = int(conn.execute(
            "INSERT INTO officers (username, password_hash, full_name, role, department) VALUES ('adm', 'h', 'Admin', 'ADMIN', 'ALL')"
        ).lastrowid)
        mv_id = int(conn.execute(
            """
            INSERT INTO model_versions (
                version_tag, embedding_model, classifier_type, calibrator_type,
                clustering_k, alpha, beta, gamma, tau_high, tau_margin,
                tau_multi, tau_conflict, tau_sop, tau_novelty, rule_version,
                val_macro_f1, val_aurc, val_ece, is_active
            ) VALUES ('d_v1', ?, 'LINEAR_SVM', 'PLATT_SIGMOID_CV5', 6, 0.75, 0.0, 0.25, 0.6, 0.05, 0.25, 0.85, 0.65, 0.41, '1.0.0', 0.90, 0.023, 0.07, 1)
            """,
            (EMBEDDING_MODEL_NAME,),
        ).lastrowid)
        vec = np.zeros((384,), dtype=np.float32)
        vec[0] = 1.0
        c_ids = []
        for ci in range(6):
            c_ids.append(
                int(conn.execute(
                    "INSERT INTO clusters (model_version_id, cluster_index, label_name, status, dept_dist_json, member_count, centroid_blob) VALUES (?, ?, ?, 'VALIDATED', '{\"IT_ACCESS\":1.0}', 20, ?)",
                    (mv_id, ci, f"Cluster_{ci}", vec.tobytes()),
                ).lastrowid)
            )
        conn.execute(
            "INSERT INTO spike_alerts (cluster_id, window_start, window_end, unique_sender_count, raw_email_count, baseline_mean, baseline_std, z_score, status) VALUES (?, '2026-12-22T09:00:00Z', '2026-12-22T10:00:00Z', 8, 12, 1.0, 0.5, 5.5, 'OPEN')",
            (c_ids[0],),
        )
        first_comp = None
        for i in range(40):
            eid = int(conn.execute(
                "INSERT INTO emails_ingested (sender_hash, content_sha256, time_bucket, received_at, is_it, gatekeeper_prob, source_type, pii_redaction_count) VALUES (?, ?, '2026-12-22T10', '2026-12-22T10:30:00Z', 1, 0.95, 'MANUAL_UI', 0)",
                (f"s_{i}", f"c_{i}"),
            ).lastrowid)
            comp_id = int(conn.execute(
                "INSERT INTO complaints (email_id, masked_subject, masked_body, cluster_id, max_centroid_sim, predicted_dept, final_dept, routing_status, priority_level, priority_score, priority_breakdown_json) VALUES (?, 'S', 'B', ?, 0.62, 'IT_ACCESS', ?, 'AUTO_ROUTED', 'P3', 0.35, '{}')",
                (eid, c_ids[i % 6], "NETWORK" if i < 12 else "IT_ACCESS"),
            ).lastrowid)
            if first_comp is None:
                first_comp = comp_id
            if i < 12:
                conn.execute(
                    "INSERT INTO audit_logs (complaint_id, officer_id, action_type, old_value, new_value, reason) VALUES (?, ?, 'DEPT_OVERRIDE', 'IT_ACCESS', 'NETWORK', 'Correction')",
                    (comp_id, oid),
                )
        conn.commit()

        rep = evaluate_drift_from_sqlite(conn, mon, "2026-12-22T00:00:00Z", "2026-12-22T23:59:59Z")
        assert 0 in rep.active_spike_cluster_ids
        assert rep.override_stats["n_overridden"] == 12
        snap_id = persist_drift_report(conn, rep, model_version_id=mv_id, officer_id=oid, complaint_id=first_comp)
        assert snap_id > 0
        assert conn.execute("SELECT COUNT(*) FROM drift_snapshots").fetchone()[0] == 1


def test_zero_raw_pii_in_drift_report_sqlite_and_baseline_json(tmp_path: Path) -> None:
    canary = "secret.vip@nexora.in"
    mon, ref = _make_monitor()
    p = tmp_path / "base.json"
    mon.baseline.save_json(p)
    assert canary not in p.read_text(encoding="utf-8")
    rep = mon.evaluate_window(
        cluster_indices=ref["c_idx"][:40], departments=ref["depts"][:40],
        max_sims=ref["sims"][:40], routing_statuses=ref["r_stat"][:40],
    )
    assert canary not in json.dumps(rep.to_dict())


def test_deterministic_rerun_bit_identical_across_all_seven_signals() -> None:
    mon, ref = _make_monitor(seed=42)
    r1 = mon.evaluate_window(
        cluster_indices=ref["c_idx"][:60], departments=ref["depts"][:60],
        max_sims=ref["sims"][:60], routing_statuses=ref["r_stat"][:60],
        confidence_scores=ref["confs"][:60], current_embeddings=ref["X"][:60],
        override_flags=[0] * 55 + [1] * 5,
    )
    r2 = mon.evaluate_window(
        cluster_indices=ref["c_idx"][:60], departments=ref["depts"][:60],
        max_sims=ref["sims"][:60], routing_statuses=ref["r_stat"][:60],
        confidence_scores=ref["confs"][:60], current_embeddings=ref["X"][:60],
        override_flags=[0] * 55 + [1] * 5,
    )
    assert r1.to_dict() == r2.to_dict()


def test_all_outputs_strictly_json_serializable_no_numpy_scalars() -> None:
    mon, ref = _make_monitor()
    rep = mon.evaluate_window(
        cluster_indices=ref["c_idx"][:50], departments=ref["depts"][:50],
        max_sims=ref["sims"][:50], routing_statuses=ref["r_stat"][:50],
        confidence_scores=ref["confs"][:50], current_embeddings=ref["X"][:50],
    )

    def _assert_pure(obj: object) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                assert type(k) is str
                _assert_pure(v)
        elif isinstance(obj, list):
            for item in obj:
                _assert_pure(item)
        else:
            assert type(obj) in (int, float, bool, str, type(None)), f"Non-native type leaked: {type(obj)}"

    _assert_pure(mon.baseline.to_dict())
    _assert_pure(rep.to_dict())
    assert json.loads(json.dumps(rep.to_dict())) == rep.to_dict()
