"""Adversarial test suite for core/novelty.py."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core.clustering import SphericalKMeansClusterer
from core.embedder import EMBEDDING_DIM
from core.novelty import (
    SUB_ISSUE_RECALL_COLUMNS,
    NoveltyGate,
    bootstrap_novelty_cis,
    compute_max_centroid_similarities,
    compute_per_sub_issue_unseen_recall,
    evaluate_novelty_at_threshold,
    tune_tau_nov,
    verify_disjoint_unseen_sub_issues,
)


def _make_unit_matrix(rows: int, dim: int = EMBEDDING_DIM, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mat = rng.normal(size=(rows, dim)).astype(np.float64)
    mat /= np.linalg.norm(mat, axis=1, keepdims=True)
    return mat.astype(np.float32)


def test_tune_tau_nov_perfectly_separated_distributions_exact_66_grid() -> None:
    """Perfectly separated known/unseen similarities hit 1.0 F1/AUROC/PR-AUC on 66-point grid."""
    known = np.linspace(0.70, 0.92, 40)
    unseen = np.linspace(0.22, 0.48, 15)
    res = tune_tau_nov(known, unseen)

    assert len(res.grid_df) == 66
    assert not res.used_fallback
    assert res.fallback_reason is None
    assert res.best_eval.novelty_f1 == 1.0
    assert res.best_eval.unseen_recall == 1.0
    assert res.best_eval.known_false_reject_rate == 0.0
    assert res.best_eval.novelty_auroc == 1.0
    assert res.best_eval.novelty_pr_auc == 1.0
    assert res.best_eval.sim_separation_gap > 0.35


def test_tune_tau_nov_enforces_reject_cap_on_overlapping_distributions() -> None:
    """Constrained optimizer rejects higher-F1 thresholds that violate <= 0.10 known reject cap."""
    # Construct 20 known and 30 unseen such that unrestricted max F1 sits around tau=0.60
    # where 5/20 known (0.25 FRR) are rejected, violating 0.10 cap (max 2/20 allowed).
    known = np.array(
        [0.45, 0.48, 0.52, 0.55, 0.58] + [0.75 + 0.01 * i for i in range(15)],
        dtype=np.float64,
    )
    unseen = np.array(
        [0.25 + 0.01 * i for i in range(10)] + [0.51 + 0.004 * i for i in range(20)],
        dtype=np.float64,
    )
    unconstrained = tune_tau_nov(known, unseen, max_known_reject_rate=1.0)
    assert unconstrained.best_eval.known_false_reject_rate > 0.10

    constrained = tune_tau_nov(known, unseen, max_known_reject_rate=0.10)
    assert not constrained.used_fallback
    assert constrained.best_eval.known_false_reject_rate <= 0.10 + 1e-12
    assert constrained.tau_nov < unconstrained.tau_nov


def test_sensitivity_table_monotonicity_across_5_10_15_caps() -> None:
    """Sensitivity table reports 0.05/0.10/0.15 caps with non-decreasing tau_nov & recall."""
    known = np.linspace(0.40, 0.85, 40)
    unseen = np.linspace(0.25, 0.65, 25)
    res = tune_tau_nov(known, unseen)

    sens = res.sensitivity_df
    assert len(sens) == 3
    assert sens["max_known_reject_rate"].tolist() == [0.05, 0.10, 0.15]
    taus = sens["tau_nov"].tolist()
    recalls = sens["unseen_recall"].tolist()
    assert taus[0] <= taus[1] <= taus[2]
    assert recalls[0] <= recalls[1] <= recalls[2]


def test_tune_tau_nov_fallback_when_no_unseen_samples() -> None:
    """Empty unseen array triggers 5th-percentile fallback and NaN AUROC/PR-AUC."""
    known = np.linspace(0.30, 0.90, 50)
    res = tune_tau_nov(known, [])

    expected_tau = float(np.clip(np.percentile(known, 5.0), 0.20, 0.85))
    assert res.used_fallback
    assert res.fallback_reason == "NO_VAL_UNSEEN_SAMPLES"
    assert np.isclose(res.tau_nov, expected_tau, atol=1e-12)
    assert math.isnan(res.best_eval.novelty_auroc)
    assert math.isnan(res.best_eval.novelty_pr_auc)


def test_tune_tau_nov_fallback_when_no_grid_point_feasible() -> None:
    """Known similarities strictly below grid_min yield zero feasible points -> clipped p05."""
    known = np.linspace(0.05, 0.15, 20)
    unseen = np.linspace(0.01, 0.04, 10)
    res = tune_tau_nov(known, unseen, max_known_reject_rate=0.10)

    assert res.used_fallback
    assert res.fallback_reason == "NO_FEASIBLE_GRID_POINT_UNDER_REJECT_CAP"
    assert res.tau_nov == 0.20


def test_strict_less_than_boundary_semantics_exact_equality_not_novel() -> None:
    """Exact equality m(x) == tau_nov must evaluate as known (not novel)."""
    tau = 0.50
    report_eq = evaluate_novelty_at_threshold(known_sims=[0.50], unseen_sims=[0.50], tau_nov=tau)
    assert report_eq.fp_known_rejected == 0
    assert report_eq.tp_unseen_detected == 0

    report_below = evaluate_novelty_at_threshold(
        known_sims=[tau - 1e-9], unseen_sims=[tau - 1e-9], tau_nov=tau
    )
    assert report_below.fp_known_rejected == 1
    assert report_below.tp_unseen_detected == 1

    centroids = _make_unit_matrix(4, seed=11)
    gate = NoveltyGate(centroids=centroids, tau_nov=1.0)
    # Vector equal to centroid 0 has max_sim == 1.0 == tau_nov -> NOT novel
    _, is_nov_eq = gate.score_vector(centroids[0])
    assert not is_nov_eq

    gate_above = NoveltyGate(centroids=centroids, tau_nov=0.50)
    vec = centroids[0]
    sim_val, _ = gate_above.score_vector(vec)
    gate_exact = NoveltyGate(centroids=centroids, tau_nov=sim_val)
    assert not gate_exact.is_novel(vec)
    gate_slightly_higher = NoveltyGate(centroids=centroids, tau_nov=min(1.0, sim_val + 1e-9))
    # Only test strict < if sim_val < 1.0
    if sim_val < 1.0:
        assert gate_slightly_higher.is_novel(vec)


def test_auroc_and_pr_auc_orientation_lower_sim_means_higher_novelty() -> None:
    """Verify AUROC/PR-AUC equal 1.0 when unseen < known and 0.0 when inverted."""
    good = evaluate_novelty_at_threshold(
        known_sims=[0.80, 0.85, 0.90],
        unseen_sims=[0.20, 0.30, 0.35],
        tau_nov=0.50,
    )
    assert good.novelty_auroc == 1.0
    assert good.novelty_pr_auc == 1.0

    inverted = evaluate_novelty_at_threshold(
        known_sims=[0.20, 0.25, 0.30],
        unseen_sims=[0.80, 0.85, 0.90],
        tau_nov=0.50,
    )
    assert inverted.novelty_auroc == 0.0


def test_bootstrap_novelty_cis_determinism_and_bracket_bounds() -> None:
    """Stratified bootstrap is deterministic by seed and brackets point estimates cleanly."""
    known = np.array([0.45, 0.55] + np.linspace(0.70, 0.95, 38).tolist())
    unseen = np.array(np.linspace(0.25, 0.48, 18).tolist() + [0.62, 0.65])

    cis_a = bootstrap_novelty_cis(known, unseen, tau_nov=0.50, n_bootstrap=200, seed=42)
    cis_b = bootstrap_novelty_cis(known, unseen, tau_nov=0.50, n_bootstrap=200, seed=42)
    assert cis_a == cis_b

    expected_keys = {
        "novelty_f1",
        "unseen_recall",
        "unseen_precision",
        "known_false_reject_rate",
        "novelty_auroc",
    }
    assert set(cis_a.keys()) == expected_keys
    for ci in cis_a.values():
        assert 0.0 <= ci.ci_lower_95 <= ci.point_estimate <= ci.ci_upper_95 <= 1.0


def test_bootstrap_handles_empty_unseen_without_crash() -> None:
    """Bootstrap with empty unseen_sims produces valid FRR CI and NaNs for unseen metrics."""
    known = np.linspace(0.35, 0.90, 30)
    cis = bootstrap_novelty_cis(known, [], tau_nov=0.45, n_bootstrap=100, seed=42)
    frr_ci = cis["known_false_reject_rate"]
    assert 0.0 <= frr_ci.ci_lower_95 <= frr_ci.point_estimate <= frr_ci.ci_upper_95 <= 1.0
    assert math.isnan(cis["novelty_f1"].point_estimate)
    assert math.isnan(cis["novelty_auroc"].ci_lower_95)


def test_verify_disjoint_unseen_sub_issues_passes_clean_and_blocks_all_6_leaks() -> None:
    """Clean disjoint splits pass; all 6 unseen sub_issue leakage vectors fail fast."""
    train_df = pd.DataFrame(
        [
            {"department": "IT_ACCESS", "novelty_split_tag": "KNOWN", "sub_issue_id": "SUB_A"},
            {"department": "NETWORK", "novelty_split_tag": "KNOWN", "sub_issue_id": "SUB_B"},
            {"department": "NON_IT", "novelty_split_tag": "KNOWN", "sub_issue_id": ""},
        ]
    )
    val_df = pd.DataFrame(
        [
            {"department": "IT_ACCESS", "novelty_split_tag": "KNOWN", "sub_issue_id": "SUB_A"},
            {"department": "NETWORK", "novelty_split_tag": "VAL_UNSEEN", "sub_issue_id": "UNSEEN_V1"},
        ]
    )
    test_df = pd.DataFrame(
        [
            {"department": "APPLICATION", "novelty_split_tag": "KNOWN", "sub_issue_id": "SUB_C"},
            {"department": "APPLICATION", "novelty_split_tag": "TEST_UNSEEN", "sub_issue_id": "UNSEEN_T1"},
        ]
    )

    clean = verify_disjoint_unseen_sub_issues(train_df, val_df, test_df)
    assert clean["val_unseen_sub_issues"] == ["UNSEEN_V1"]
    assert clean["test_unseen_sub_issues"] == ["UNSEEN_T1"]

    # Leak 1: VAL_UNSEEN inside train_df
    tr_bad = train_df.copy()
    tr_bad.loc[0, "novelty_split_tag"] = "VAL_UNSEEN"
    with pytest.raises(ValueError, match="train_df"):
        verify_disjoint_unseen_sub_issues(tr_bad, val_df, test_df)

    # Leak 2: TEST_UNSEEN misplaced in val_df
    va_bad_tag = val_df.copy()
    va_bad_tag.loc[1, "novelty_split_tag"] = "TEST_UNSEEN"
    with pytest.raises(ValueError, match="TEST_UNSEEN"):
        verify_disjoint_unseen_sub_issues(train_df, va_bad_tag, test_df)

    # Leak 3: NON_IT row tagged VAL_UNSEEN
    va_non_it = val_df.copy()
    va_non_it.loc[1, "department"] = "NON_IT"
    with pytest.raises(ValueError, match="non-IT"):
        verify_disjoint_unseen_sub_issues(train_df, va_non_it, test_df)

    # Leak 4: blank sub_issue_id on unseen row
    va_blank = val_df.copy()
    va_blank.loc[1, "sub_issue_id"] = "   "
    with pytest.raises(ValueError, match="blank sub_issue_id"):
        verify_disjoint_unseen_sub_issues(train_df, va_blank, test_df)

    # Leak 5: VAL_UNSEEN sub_issue_id also in KNOWN
    tr_overlap = train_df.copy()
    tr_overlap.loc[0, "sub_issue_id"] = "UNSEEN_V1"
    with pytest.raises(ValueError, match="KNOWN"):
        verify_disjoint_unseen_sub_issues(tr_overlap, val_df, test_df)

    # Leak 6: VAL_UNSEEN and TEST_UNSEEN share sub_issue_id
    te_overlap = test_df.copy()
    te_overlap.loc[1, "sub_issue_id"] = "UNSEEN_V1"
    with pytest.raises(ValueError, match="Disjointness violation"):
        verify_disjoint_unseen_sub_issues(train_df, val_df, te_overlap)


def test_per_sub_issue_unseen_recall_exact_counts_and_empty_handling() -> None:
    """Verify exact per-sub_issue unseen recall and empty-array schema."""
    df = compute_per_sub_issue_unseen_recall(
        unseen_sims=[0.30, 0.40, 0.25, 0.45, 0.70],
        unseen_sub_issue_ids=["SUB_X", "SUB_X", "SUB_X", "SUB_Y", "SUB_Y"],
        tau_nov=0.50,
    )
    assert df.columns.tolist() == SUB_ISSUE_RECALL_COLUMNS
    assert len(df) == 2
    row_x = df.loc[df["sub_issue_id"] == "SUB_X"].iloc[0]
    row_y = df.loc[df["sub_issue_id"] == "SUB_Y"].iloc[0]
    assert int(row_x["n_detected"]) == 3 and np.isclose(row_x["unseen_recall"], 1.0)
    assert int(row_y["n_detected"]) == 1 and np.isclose(row_y["unseen_recall"], 0.5)

    empty_df = compute_per_sub_issue_unseen_recall([], [], tau_nov=0.50)
    assert empty_df.empty
    assert empty_df.columns.tolist() == SUB_ISSUE_RECALL_COLUMNS


def test_compute_max_centroid_similarities_bit_identical_to_clusterer() -> None:
    """compute_max_centroid_similarities matches SphericalKMeansClusterer max sims."""
    rng = np.random.default_rng(123)
    anchors = np.eye(3, EMBEDDING_DIM, dtype=np.float64)
    vecs = []
    labels = []
    depts = ["IT_ACCESS", "NETWORK", "APPLICATION"]
    for idx in range(3):
        for _ in range(10):
            v = anchors[idx] + rng.normal(scale=0.05, size=EMBEDDING_DIM)
            v /= np.linalg.norm(v)
            vecs.append(v.astype(np.float32))
            labels.append(depts[idx])
    X = np.vstack(vecs).astype(np.float32)

    clusterer = SphericalKMeansClusterer(n_clusters=3, n_init=5, seed=42).fit(X, labels)
    assert clusterer.centroids_ is not None
    sims_fn = compute_max_centroid_similarities(X, clusterer.centroids_)
    _, sims_cls = clusterer.predict_cluster_and_max_sim(X)
    assert np.allclose(sims_fn, sims_cls, atol=1e-12)


def test_novelty_gate_1d_2d_batch_and_atomic_json_roundtrip(tmp_path: Path) -> None:
    """NoveltyGate scores 1D/2D/batch vectors consistently and round-trips via JSON."""
    centroids = np.eye(4, EMBEDDING_DIM, dtype=np.float32)
    gate = NoveltyGate(centroids=centroids, tau_nov=0.45, metadata={"split": "val"})

    v_known = centroids[0]
    v_2d = centroids[1].reshape(1, -1)
    v_novel = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    v_novel[10] = 1.0

    assert not gate.is_novel(v_known)
    assert not gate.score_vector(v_2d)[1]
    assert gate.is_novel(v_novel)

    sims, mask = gate.score_batch(np.vstack([v_known, v_novel]))
    assert mask.tolist() == [False, True]
    assert np.isclose(sims[0], 1.0)
    assert np.isclose(sims[1], 0.0)

    json_path = tmp_path / "novelty_gate.json"
    gate.save_json(json_path)
    reloaded = NoveltyGate.load_json(json_path, centroids=centroids)
    assert reloaded.tau_nov == gate.tau_nov
    assert reloaded.metadata == {"split": "val"}
    assert reloaded.score_vector(v_novel) == gate.score_vector(v_novel)


def test_novelty_gate_load_rejects_cluster_count_or_schema_mismatch(tmp_path: Path) -> None:
    """load_json rejects mismatched centroid count or tampered schema_version."""
    centroids_6 = np.eye(6, EMBEDDING_DIM, dtype=np.float32)
    centroids_9 = np.eye(9, EMBEDDING_DIM, dtype=np.float32)

    gate = NoveltyGate(centroids=centroids_6, tau_nov=0.42)
    json_path = tmp_path / "gate_k6.json"
    gate.save_json(json_path)

    with pytest.raises(ValueError, match="Cluster count mismatch"):
        NoveltyGate.load_json(json_path, centroids=centroids_9)

    raw = json.loads(json_path.read_text(encoding="utf-8"))
    raw["schema_version"] = "bad_schema_v99"
    bad_path = tmp_path / "gate_bad_schema.json"
    bad_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        NoveltyGate.load_json(bad_path, centroids=centroids_6)


def test_invalid_similarities_nans_out_of_range_and_empty_known_raise_value_error() -> None:
    """Empty known_sims, NaNs, and out-of-range similarities raise ValueError."""
    with pytest.raises(ValueError):
        evaluate_novelty_at_threshold([], [0.2], tau_nov=0.5)
    with pytest.raises(ValueError, match="NaN or Inf"):
        evaluate_novelty_at_threshold([0.5, np.nan], [0.2], tau_nov=0.5)
    with pytest.raises(ValueError, match="out of cosine similarity range"):
        evaluate_novelty_at_threshold([0.5, 1.5], [0.2], tau_nov=0.5)
    with pytest.raises(ValueError, match="boolean"):
        evaluate_novelty_at_threshold([True, False], [0.2], tau_nov=0.5)  # type: ignore[list-item]


def test_invalid_tau_and_grid_params_raise_value_error() -> None:
    """Out-of-bounds tau_nov and invalid grid search args raise ValueError."""
    known = [0.6, 0.7, 0.8]
    unseen = [0.2, 0.3]

    with pytest.raises(ValueError):
        evaluate_novelty_at_threshold(known, unseen, tau_nov=1.5)
    with pytest.raises(ValueError):
        evaluate_novelty_at_threshold(known, unseen, tau_nov=float("nan"))
    with pytest.raises(ValueError):
        tune_tau_nov(known, unseen, grid_min=0.80, grid_max=0.40)
    with pytest.raises(ValueError):
        tune_tau_nov(known, unseen, grid_step=0.0)
    with pytest.raises(ValueError):
        tune_tau_nov(known, unseen, max_known_reject_rate=1.5)
    with pytest.raises(ValueError):
        bootstrap_novelty_cis(known, unseen, tau_nov=0.5, n_bootstrap=10)
