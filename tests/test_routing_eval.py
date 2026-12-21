"""Adversarial non-mocked tests for core/routing_eval.py (Phase 4, Step 4.3)."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from config.settings import IT_DEPARTMENTS
from core.clustering import ClusterScoreResult
from core.router import (
    GATE_1_NOVELTY,
    GATE_2_LOW_CONFIDENCE,
    GATE_3_LOW_MARGIN,
    GATE_4_CONFLICT,
    GATE_5_AUTO_ROUTE,
    CompositeRouter,
    RoutingConfig,
    RoutingDecision,
)
from core.routing_eval import (
    OperationalCostSpec,
    audit_weight_stability,
    clopper_pearson_risk_bounds,
    compute_crs_calibration_suite,
    compute_operational_cost,
    compute_risk_coverage,
    evaluate_routing_decisions,
    extract_confidence_scores,
    generate_simplex_grid,
    holm_bonferroni_adjust,
    mcnemar_exact_test,
    paired_bootstrap_metric_diff,
    plot_cost_coverage_pareto,
    plot_gate_waterfall_breakdown,
    plot_risk_coverage_curves,
    plot_simplex_heatmap,
    plot_simplex_stability_landscape,
    tune_crs_weights,
    tune_gate_thresholds,
)
from core.rules import RuleEngine, RuleScoreResult


def _png_dimensions(path: Path) -> tuple[int, int]:
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    return struct.unpack(">II", data[16:24])


def _make_rule(
    r_row: np.ndarray,
    *,
    has_strong_signal: bool = False,
    is_multi: bool = False,
) -> RuleScoreResult:
    dom_idx = int(np.argmax(r_row))
    dom = IT_DEPARTMENTS[dom_idx]
    strong_depts: tuple[str, ...] = ("IT_ACCESS", "NETWORK") if is_multi else ((dom,) if has_strong_signal else ())
    return RuleScoreResult(
        r_scores={d: float(r_row[j]) for j, d in enumerate(IT_DEPARTMENTS)},
        raw_weights={d: (2.0 if d in strong_depts else 0.0) for d in IT_DEPARTMENTS},
        total_raw_weight=float(2.0 * len(strong_depts)),
        dominant_dept=dom,
        has_any_match=bool(strong_depts),
        has_strong_signal=bool(has_strong_signal or is_multi),
        strong_depts=strong_depts,
        n_strong_depts=len(strong_depts),
        is_multi_dept_rule_conflict=is_multi,
        matched_rules=(),
        rules_version="1.0.0",
        rules_sha256="a" * 64,
    )


def _complementary_fixture() -> tuple[
    list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[int], list[RuleScoreResult]
]:
    """Build 30-row 3-class fixture where interior (a,b,g) strictly beats P-only and R-only."""
    y: list[str] = []
    P_rows: list[list[float]] = []
    S_rows: list[list[float]] = []
    R_rows: list[list[float]] = []

    for c in range(3):
        other1 = (c + 1) % 3
        other2 = (c + 2) % 3
        for i in range(10):
            y.append(IT_DEPARTMENTS[c])
            p = [0.0, 0.0, 0.0]
            s = [0.0, 0.0, 0.0]
            r = [0.0, 0.0, 0.0]
            if i < 4:
                # All 3 agree strongly
                p[c], p[other1], p[other2] = 0.80, 0.12, 0.08
                s[c], s[other1], s[other2] = 0.78, 0.12, 0.10
                r[c], r[other1], r[other2] = 0.76, 0.14, 0.10
            elif i < 6:
                # P is wrong, S and R are right -> interior fusion rescues!
                p[other1], p[c], p[other2] = 0.52, 0.42, 0.06
                s[c], s[other1], s[other2] = 0.82, 0.10, 0.08
                r[c], r[other1], r[other2] = 0.82, 0.10, 0.08
            elif i < 8:
                # R is wrong, P and S are right -> interior fusion rescues!
                p[c], p[other1], p[other2] = 0.80, 0.12, 0.08
                s[c], s[other1], s[other2] = 0.78, 0.12, 0.10
                r[other2], r[c], r[other1] = 0.52, 0.42, 0.06
            else:
                # S is wrong, P and R are right -> interior fusion rescues!
                p[c], p[other1], p[other2] = 0.78, 0.12, 0.10
                s[other1], s[c], s[other2] = 0.50, 0.42, 0.08
                r[c], r[other1], r[other2] = 0.80, 0.12, 0.08
            P_rows.append(p)
            S_rows.append(s)
            R_rows.append(r)

    P = np.asarray(P_rows, dtype=np.float64)
    S = np.asarray(S_rows, dtype=np.float64)
    R = np.asarray(R_rows, dtype=np.float64)
    sims = np.full(len(y), 0.75, dtype=np.float64)
    c_idxs = [0] * len(y)
    rule_results = [_make_rule(R[i], has_strong_signal=(i % 5 == 0)) for i in range(len(y))]
    return y, P, S, R, sims, c_idxs, rule_results


def test_generate_simplex_grid_full_edges_and_min_weight_constraints() -> None:
    """Simplex grid counts, edge filters, interior bounds, and invalid step guards."""
    g10 = generate_simplex_grid(step=0.10)
    assert len(g10) == 66
    for a, b, g in g10:
        assert abs((a + b + g) - 1.0) <= 1e-9

    g05 = generate_simplex_grid(step=0.05)
    assert len(g05) == 231

    ps = generate_simplex_grid(step=0.05, fixed_gamma=0.0)
    assert len(ps) == 21
    assert all(g == 0.0 for _, _, g in ps)

    pr = generate_simplex_grid(step=0.05, fixed_beta=0.0)
    assert len(pr) == 21
    assert all(b == 0.0 for _, b, _ in pr)

    interior = generate_simplex_grid(step=0.10, min_weights=(0.10, 0.10, 0.10))
    assert len(interior) > 0
    assert all(a >= 0.10 - 1e-9 and b >= 0.10 - 1e-9 and g >= 0.10 - 1e-9 for a, b, g in interior)

    with pytest.raises(ValueError):
        generate_simplex_grid(step=0.0)
    with pytest.raises(ValueError):
        generate_simplex_grid(step=0.3)
    with pytest.raises(ValueError):
        generate_simplex_grid(step=0.10, min_weights=(0.6, 0.6, 0.1))
    with pytest.raises(ValueError):
        generate_simplex_grid(step=0.10, min_weights=(0.5, 0.5, 0.0), fixed_gamma=0.2)


def test_compute_risk_coverage_perfect_and_all_wrong_analytical() -> None:
    """Perfect ranking yields zero AURC/E-AURC; all-wrong yields AURC=1, E-AURC=0."""
    rc_ok = compute_risk_coverage([1, 1, 1, 1], [0.9, 0.8, 0.7, 0.6])
    assert rc_ok.aurc == pytest.approx(0.0, abs=1e-12)
    assert rc_ok.oracle_aurc == pytest.approx(0.0, abs=1e-12)
    assert rc_ok.e_aurc == pytest.approx(0.0, abs=1e-12)
    assert rc_ok.normalized_e_aurc == pytest.approx(0.0, abs=1e-12)

    rc_bad = compute_risk_coverage([0, 0, 0, 0], [0.9, 0.8, 0.7, 0.6])
    assert rc_bad.aurc == pytest.approx(1.0, abs=1e-12)
    assert rc_bad.oracle_aurc == pytest.approx(1.0, abs=1e-12)
    assert rc_bad.e_aurc == pytest.approx(0.0, abs=1e-12)


def test_compute_risk_coverage_exact_hand_calculation_and_dual_sla_tables() -> None:
    """Exact 5-sample hand calculation for AURC, oracle AURC, E-AURC, and SLA tables."""
    # Sorted descending by confidence: [1, 0, 1, 1, 0] -> errs [0, 1, 0, 0, 1]
    # cum risks: [0/1, 1/2, 1/3, 1/4, 2/5]
    # oracle (3 correct): [0, 0, 0, 1/4, 2/5]
    correct = [1, 0, 1, 1, 0]
    conf = [0.95, 0.85, 0.75, 0.65, 0.55]
    rc = compute_risk_coverage(
        correct,
        conf,
        coverage_targets=(0.60, 1.00),
        accuracy_targets=(0.60, 0.90, 1.00),
    )

    exp_aurc = (0.0 + 0.5 + (1.0 / 3.0) + 0.25 + 0.4) / 5.0
    exp_oracle = (0.0 + 0.0 + 0.0 + 0.25 + 0.4) / 5.0
    assert rc.aurc == pytest.approx(exp_aurc, abs=1e-12)
    assert rc.oracle_aurc == pytest.approx(exp_oracle, abs=1e-12)
    assert rc.e_aurc == pytest.approx(exp_aurc - exp_oracle, abs=1e-12)

    assert rc.coverage_operating_table[0]["n_selected"] == 3
    assert rc.coverage_operating_table[0]["selective_accuracy"] == pytest.approx(2.0 / 3.0, abs=1e-12)

    sla_map = {row["target_selective_accuracy"]: row for row in rc.accuracy_sla_table}
    assert sla_map[0.60]["is_achievable"] is True
    assert sla_map[0.60]["max_coverage"] == pytest.approx(1.0, abs=1e-12)
    assert sla_map[1.00]["is_achievable"] is True
    assert sla_map[1.00]["max_coverage"] == pytest.approx(0.20, abs=1e-12)

    rc_unach = compute_risk_coverage([0, 1], [0.9, 0.8], accuracy_targets=(0.95,))
    assert rc_unach.accuracy_sla_table[0]["is_achievable"] is False
    assert rc_unach.accuracy_sla_table[0]["max_coverage"] == 0.0


def test_compute_risk_coverage_tie_order_invariance_across_permutations() -> None:
    """Permuting tied-confidence rows leaves AURC, oracle AURC, E-AURC, and risks bit-identical."""
    rng = np.random.default_rng(123)
    correct = np.array([1, 0, 1, 0, 1, 1, 0, 1, 0, 1])
    conf = np.array([0.9, 0.9, 0.7, 0.7, 0.7, 0.5, 0.5, 0.5, 0.5, 0.2])

    ref = compute_risk_coverage(correct, conf)
    for _ in range(5):
        perm = rng.permutation(len(correct))
        cur = compute_risk_coverage(correct[perm], conf[perm])
        assert cur.aurc == ref.aurc
        assert cur.oracle_aurc == ref.oracle_aurc
        assert cur.e_aurc == ref.e_aurc
        assert cur.risks == ref.risks


def test_compute_risk_coverage_rejects_malformed_inputs() -> None:
    """Empty, mismatched, non-finite, non-binary, or bad target coverages raise ValueError."""
    with pytest.raises(ValueError):
        compute_risk_coverage([], [])
    with pytest.raises(ValueError):
        compute_risk_coverage([1, 0], [0.9])
    with pytest.raises(ValueError):
        compute_risk_coverage([1, 0], [float("nan"), 0.5])
    with pytest.raises(ValueError):
        compute_risk_coverage([1, 0], [float("inf"), 0.5])
    with pytest.raises(ValueError):
        compute_risk_coverage([2, 0], [0.9, 0.5])
    with pytest.raises(ValueError):
        compute_risk_coverage([1, 0], [0.9, 0.5], coverage_targets=(0.0,))
    with pytest.raises(ValueError):
        compute_risk_coverage([1, 0], [0.9, 0.5], coverage_targets=(1.5,))


def test_extract_confidence_scores_supports_top1_margin_and_neg_entropy_and_rejects_unknown() -> None:
    """extract_confidence_scores extracts all 3 uncertainty keys and rejects invalid key."""
    router = CompositeRouter(None, None, RuleEngine(), config=RoutingConfig())
    dec = router.route_from_signals(
        {"IT_ACCESS": 0.70, "NETWORK": 0.20, "APPLICATION": 0.10},
        ClusterScoreResult(0, 0.80, False, {"IT_ACCESS": 0.70, "NETWORK": 0.20, "APPLICATION": 0.10}, "IT_ACCESS", "lbl", (0.8,)),
        _make_rule(np.array([0.70, 0.20, 0.10])),
    )
    assert extract_confidence_scores([dec], "top1_crs")[0] == pytest.approx(dec.top1_crs, abs=1e-12)
    assert extract_confidence_scores([dec], "margin")[0] == pytest.approx(dec.margin, abs=1e-12)
    assert extract_confidence_scores([dec], "neg_entropy")[0] == pytest.approx(1.0 - dec.crs_entropy, abs=1e-12)

    with pytest.raises(ValueError, match="Unsupported confidence_key"):
        extract_confidence_scores([dec], "invalid_key")


def test_evaluate_routing_decisions_full_known_unseen_and_multi_issue_accounting() -> None:
    """Comprehensive accounting across all 5 gates, KNOWN/UNSEEN slices, and multi-issue flags."""
    cfg = RoutingConfig(
        alpha=0.55,
        beta=0.25,
        gamma=0.20,
        tau_nov=0.45,
        tau_conf=0.55,
        tau_margin=0.15,
        tau_multi_margin=0.35,
    )
    router = CompositeRouter(None, None, RuleEngine(), config=cfg)

    specs = [
        # Gate 5 clean KNOWN correct
        ("IT_ACCESS", [0.85, 0.10, 0.05], [0.80, 0.12, 0.08], [0.80, 0.10, 0.10], 0.80, False, False, "KNOWN", 0),
        # Gate 1 UNSEEN caught
        ("NETWORK", [0.70, 0.20, 0.10], [0.70, 0.20, 0.10], [0.60, 0.20, 0.20], 0.30, False, False, "VAL_UNSEEN", 0),
        # Gate 2 UNSEEN rescued after missing Gate 1!
        ("APPLICATION", [0.40, 0.35, 0.25], [0.40, 0.35, 0.25], [0.40, 0.35, 0.25], 0.70, False, False, "VAL_UNSEEN", 0),
        # Gate 3 LOW MARGIN KNOWN error caught (top1=0.56 >= 0.55, margin=0.13 < 0.15)
        ("NETWORK", [0.56, 0.43, 0.01], [0.56, 0.43, 0.01], [0.56, 0.43, 0.01], 0.75, False, False, "KNOWN", 0),
        # Gate 4 MULTI_ISSUE conflict caught (top1=0.61 >= 0.55, margin=0.28 >= 0.15 and < 0.35)
        ("IT_ACCESS", [0.65, 0.30, 0.05], [0.65, 0.30, 0.05], [0.45, 0.45, 0.10], 0.78, True, True, "KNOWN", 1),
        # Gate 5 clean KNOWN correct
        ("APPLICATION", [0.05, 0.10, 0.85], [0.08, 0.12, 0.80], [0.10, 0.10, 0.80], 0.85, False, False, "KNOWN", 0),
    ]
    y_true: list[str] = []
    decs: list[RoutingDecision] = []
    tags: list[str] = []
    multi: list[int] = []
    for yt, p, s, r, sim, strong, is_mi, tag, mi_flag in specs:
        y_true.append(yt)
        tags.append(tag)
        multi.append(mi_flag)
        decs.append(
            router.route_from_signals(
                {d: p[j] for j, d in enumerate(IT_DEPARTMENTS)},
                ClusterScoreResult(0, sim, False, {d: s[j] for j, d in enumerate(IT_DEPARTMENTS)}, yt, "lbl", (sim,)),
                _make_rule(np.array(r), has_strong_signal=strong, is_multi=is_mi),
            )
        )

    rep = evaluate_routing_decisions(y_true, decs, novelty_tags=tags, is_multi_issue_flags=multi)
    assert rep["n_total"] == 6
    assert rep["gate_counts"][GATE_1_NOVELTY] == 1
    assert rep["gate_counts"][GATE_2_LOW_CONFIDENCE] == 1
    assert rep["gate_counts"][GATE_3_LOW_MARGIN] == 1
    assert rep["gate_counts"][GATE_4_CONFLICT] == 1
    assert rep["gate_counts"][GATE_5_AUTO_ROUTE] == 2
    assert rep["auto_route_coverage"] == pytest.approx(2.0 / 6.0, abs=1e-12)
    assert rep["selective_accuracy"] == pytest.approx(1.0, abs=1e-12)
    assert rep["abstained_error_capture_rate"] == pytest.approx(1.0, abs=1e-12)
    assert set(rep["uncertainty_comparison"].keys()) == {"margin", "neg_entropy", "top1_crs"}
    assert rep["crs_brier"] >= 0.0
    assert 0.0 <= rep["crs_ece_10"] <= 1.0

    nb = rep["novelty_breakdown"]
    assert nb["unseen_n"] == 2
    assert nb["unseen_catch_rate"] == pytest.approx(1.0, abs=1e-12)
    assert nb["unseen_gate1_recall"] == pytest.approx(0.5, abs=1e-12)
    assert nb["unseen_gate2_to_4_rescue_count"] == 1
    assert nb["unseen_leakage_rate"] == pytest.approx(0.0, abs=1e-12)

    mb = rep["multi_issue_breakdown"]
    assert mb["multi_issue_n"] == 1
    assert mb["multi_issue_caught_rate"] == pytest.approx(1.0, abs=1e-12)
    assert mb["multi_issue_gate4_rate"] == pytest.approx(1.0, abs=1e-12)


def test_tune_crs_weights_recovers_complementary_signal_winner_and_matches_composite_router() -> None:
    """Interior (a,b,g) beats P-only & R-only and matches CompositeRouter predictions 100%."""
    y, P, S, R, sims, c_idxs, rule_results = _complementary_fixture()
    res = tune_crs_weights(
        y, P, S, R, sims, c_idxs, rule_results, tau_nov=0.40, step=0.10, f1_tolerance=0.005
    )

    p_only = res.grid_results_df.loc[
        (res.grid_results_df["alpha"] == 1.0) & (res.grid_results_df["beta"] == 0.0)
    ].iloc[0]
    r_only = res.grid_results_df.loc[
        (res.grid_results_df["gamma"] == 1.0)
    ].iloc[0]
    assert res.best_macro_f1 > float(p_only["macro_f1"])
    assert res.best_macro_f1 > float(r_only["macro_f1"])
    assert res.best_aurc < float(p_only["aurc"])
    assert res.best_weights[0] > 0.0 and res.best_weights[1] > 0.0 and res.best_weights[2] > 0.0
    assert bool(res.grid_results_df["is_pareto"].any())
    assert int(res.grid_results_df["is_selected"].sum()) == 1

    # Exact parity with real CompositeRouter
    a, b, g = res.best_weights
    router = CompositeRouter(
        None, None, RuleEngine(), config=RoutingConfig(alpha=a, beta=b, gamma=g, tau_nov=0.40)
    )
    decs = router.route_batch_from_matrices(P, S, R, sims, c_idxs, rule_results)
    acc = sum(1 for yt, d in zip(y, decs) if d.routed_dept == yt) / len(y)
    assert acc == pytest.approx(res.best_accuracy, abs=1e-12)


def test_tune_crs_weights_enforces_gate1_uniform_s_guard_and_known_only_slice() -> None:
    """Rows with max_sim < tau_nov use uniform S(d); UNSEEN rows excluded from known_it_only."""
    y, P, S, R, sims, c_idxs, rule_results = _complementary_fixture()
    # Mark first 3 rows as VAL_UNSEEN and poison their S values + lower max_sim below tau_nov
    tags = ["VAL_UNSEEN"] * 3 + ["KNOWN"] * (len(y) - 3)
    sims_mod = sims.copy()
    sims_mod[:3] = 0.20
    S_poison = S.copy()
    S_poison[:3] = [0.0, 0.0, 1.0]

    res = tune_crs_weights(
        y, P, S_poison, R, sims_mod, c_idxs, rule_results, tau_nov=0.40, novelty_tags=tags, step=0.20
    )
    assert res.selection_slice == "known_it_only"
    res_clean = tune_crs_weights(
        y[3:], P[3:], S[3:], R[3:], sims[3:], c_idxs[3:], rule_results[3:], tau_nov=0.40, step=0.20
    )
    assert res.best_weights == res_clean.best_weights
    assert res.best_aurc == pytest.approx(res_clean.best_aurc, abs=1e-12)

    # Also verify uniform S(d) guard directly when ALL rows are KNOWN but row 0 has max_sim < tau_nov
    sims_nov = sims.copy()
    sims_nov[0] = 0.10
    S_uniform = S.copy()
    S_uniform[0] = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
    r_guarded = tune_crs_weights(y, P, S_poison, R, sims_nov, c_idxs, rule_results, tau_nov=0.40, step=0.20)
    S_match = S_poison.copy()
    S_match[0] = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
    r_explicit = tune_crs_weights(y, P, S_match, R, sims_nov, c_idxs, rule_results, tau_nov=0.40, step=0.20)
    assert r_guarded.best_weights == r_explicit.best_weights
    assert r_guarded.best_aurc == pytest.approx(r_explicit.best_aurc, abs=1e-12)


def test_tune_crs_weights_deterministic_f1_tolerance_and_sub_simplex_edges() -> None:
    """Edge sweeps (P+S and P+R) work cleanly and yield bit-identical repeated winners."""
    y, P, S, R, sims, c_idxs, rule_results = _complementary_fixture()
    ps1 = tune_crs_weights(y, P, S, R, sims, c_idxs, rule_results, tau_nov=0.40, step=0.05, fixed_gamma=0.0)
    ps2 = tune_crs_weights(y, P, S, R, sims, c_idxs, rule_results, tau_nov=0.40, step=0.05, fixed_gamma=0.0)
    pr = tune_crs_weights(y, P, S, R, sims, c_idxs, rule_results, tau_nov=0.40, step=0.05, fixed_beta=0.0)

    assert ps1.best_weights == ps2.best_weights
    assert ps1.n_grid_points == 21
    assert ps1.best_weights[2] == 0.0
    assert pr.n_grid_points == 21
    assert pr.best_weights[1] == 0.0


def test_tune_gate_thresholds_tier1_hits_sla_and_unseen_safety_with_frozen_tau_nov() -> None:
    """Tier 1 finds highest-coverage operating point meeting SLA and unseen safety cap."""
    y, P, S, R, sims, c_idxs, rule_results = _complementary_fixture()
    # Add 4 UNSEEN rows: 3 caught by Gate 1 (sim=0.30), 1 slipping past Gate 1 (sim=0.65)
    y_ext = y + ["IT_ACCESS", "NETWORK", "APPLICATION", "IT_ACCESS"]
    P_ext = np.vstack([P, [[0.6, 0.2, 0.2], [0.2, 0.6, 0.2], [0.2, 0.2, 0.6], [0.45, 0.35, 0.20]]])
    S_ext = np.vstack([S, [[1/3, 1/3, 1/3]] * 4])
    R_ext = np.vstack([R, [[1/3, 1/3, 1/3]] * 4])
    sims_ext = np.concatenate([sims, [0.30, 0.30, 0.30, 0.65]])
    c_ext = c_idxs + [0, 0, 0, 0]
    ru_ext = rule_results + [_make_rule(R_ext[i]) for i in range(len(y), len(y_ext))]
    tags = ["KNOWN"] * len(y) + ["VAL_UNSEEN"] * 4

    base_cfg = RoutingConfig(alpha=0.34, beta=0.33, gamma=0.33, tau_nov=0.41)
    res = tune_gate_thresholds(
        y_ext, P_ext, S_ext, R_ext, sims_ext, c_ext, ru_ext,
        base_config=base_cfg,
        target_selective_accuracy=0.95,
        min_coverage=0.50,
        max_unseen_leakage=0.25,
        novelty_tags=tags,
    )
    assert res.selection_tier == "TIER1_SLA_AND_UNSEEN_SAFE"
    assert res.used_fallback is False
    assert res.frozen_tau_nov == pytest.approx(0.41, abs=1e-12)
    assert res.achieved_known_selective_accuracy >= 0.95
    assert res.achieved_known_coverage >= 0.50
    assert res.achieved_unseen_leakage_rate is not None
    assert res.achieved_unseen_leakage_rate <= 0.25


def test_tune_gate_thresholds_tier2_when_unseen_cap_tight_and_tier3_fallback_when_sla_unreachable() -> None:
    """Verify clean TIER2_SLA_ONLY and TIER3_FBETA_FALLBACK transitions without crash."""
    y, P, S, R, sims, c_idxs, rule_results = _complementary_fixture()
    # Add 1 confident unseen row passing Gate 1 -> impossible to hit max_unseen_leakage=0.0 at high coverage
    y_ext = y + ["IT_ACCESS"]
    P_ext = np.vstack([P, [[0.92, 0.04, 0.04]]])
    S_ext = np.vstack([S, [[0.92, 0.04, 0.04]]])
    R_ext = np.vstack([R, [[0.92, 0.04, 0.04]]])
    sims_ext = np.concatenate([sims, [0.85]])
    c_ext = c_idxs + [0]
    ru_ext = rule_results + [_make_rule(R_ext[-1])]
    tags = ["KNOWN"] * len(y) + ["VAL_UNSEEN"]

    base_cfg = RoutingConfig(alpha=0.34, beta=0.33, gamma=0.33, tau_nov=0.41)
    t2 = tune_gate_thresholds(
        y_ext, P_ext, S_ext, R_ext, sims_ext, c_ext, ru_ext,
        base_config=base_cfg,
        target_selective_accuracy=0.95,
        min_coverage=0.50,
        max_unseen_leakage=0.0,
        novelty_tags=tags,
    )
    assert t2.selection_tier == "TIER2_SLA_ONLY"
    assert t2.used_fallback is False

    # Unreachable SLA: every prediction wrong
    wrong_y = [IT_DEPARTMENTS[(IT_DEPARTMENTS.index(lbl) + 1) % 3] for lbl in y]
    t3 = tune_gate_thresholds(
        wrong_y, P, S, R, sims, c_idxs, rule_results,
        base_config=base_cfg,
        target_selective_accuracy=0.99,
        min_coverage=0.80,
    )
    assert t3.selection_tier == "TIER3_FBETA_FALLBACK"
    assert t3.used_fallback is True


def test_paired_bootstrap_identical_models_zero_delta_and_p_one() -> None:
    """Identical predictions/probabilities yield delta=0, CI=[0,0], and p=1.0."""
    y = ["IT_ACCESS", "NETWORK", "APPLICATION"] * 10
    preds = list(y)
    conf = [0.85] * len(y)
    proba = np.array([[0.85, 0.08, 0.07], [0.08, 0.85, 0.07], [0.07, 0.08, 0.85]] * 10)

    for metric in ("macro_f1", "aurc", "brier"):
        res = paired_bootstrap_metric_diff(
            y, preds, conf, preds, conf,
            metric=metric,
            proba_a=proba if metric == "brier" else None,
            proba_b=proba if metric == "brier" else None,
            n_bootstrap=200,
            seed=42,
        )
        assert res.delta_a_minus_b == pytest.approx(0.0, abs=1e-12)
        assert res.ci_low == pytest.approx(0.0, abs=1e-12)
        assert res.ci_high == pytest.approx(0.0, abs=1e-12)
        assert res.p_value_two_sided == pytest.approx(1.0, abs=1e-12)
        assert res.is_significant_05 is False


def test_paired_bootstrap_clear_winner_significant_and_deterministic_across_all_5_metrics() -> None:
    """All 5 bootstrap metrics detect clear winner deterministically and guard missing brier probs."""
    y = ["IT_ACCESS", "NETWORK", "APPLICATION"] * 20
    preds_a = list(y)
    conf_a = [0.92] * len(y)
    proba_a = np.array([[0.92, 0.04, 0.04], [0.04, 0.92, 0.04], [0.04, 0.04, 0.92]] * 20)

    preds_b = [IT_DEPARTMENTS[(IT_DEPARTMENTS.index(lbl) + (1 if i % 2 == 0 else 0)) % 3] for i, lbl in enumerate(y)]
    conf_b = [0.75] * len(y)
    proba_b = np.full((len(y), 3), 1.0 / 3.0)

    for metric in ("macro_f1", "accuracy", "aurc", "e_aurc", "brier"):
        r1 = paired_bootstrap_metric_diff(
            y, preds_a, conf_a, preds_b, conf_b,
            metric=metric,
            proba_a=proba_a if metric == "brier" else None,
            proba_b=proba_b if metric == "brier" else None,
            n_bootstrap=300,
            seed=42,
        )
        r2 = paired_bootstrap_metric_diff(
            y, preds_a, conf_a, preds_b, conf_b,
            metric=metric,
            proba_a=proba_a if metric == "brier" else None,
            proba_b=proba_b if metric == "brier" else None,
            n_bootstrap=300,
            seed=42,
        )
        assert r1 == r2
        assert r1.ci_low <= r1.delta_a_minus_b <= r1.ci_high or abs(r1.delta_a_minus_b - r1.ci_low) < 1e-3 or abs(r1.delta_a_minus_b - r1.ci_high) < 1e-3
        assert r1.is_significant_05 is True

    with pytest.raises(ValueError, match="proba_a and proba_b"):
        paired_bootstrap_metric_diff(y, preds_a, conf_a, preds_b, conf_b, metric="brier")


def test_mcnemar_exact_test_analytical_values_and_zero_discordant_guard() -> None:
    """Verify exact two-sided McNemar binomial p-values against analytical formulas."""
    y = ["IT_ACCESS"] * 10
    pa = ["IT_ACCESS"] * 10
    pb = ["NETWORK"] * 10
    r1 = mcnemar_exact_test(y, pa, pb)
    assert r1.a_correct_b_wrong == 10
    assert r1.a_wrong_b_correct == 0
    assert r1.p_value_exact == pytest.approx(2.0 / (2 ** 10), abs=1e-12)
    assert r1.is_significant_05 is True

    r0 = mcnemar_exact_test(y, pa, pa)
    assert r0.p_value_exact == pytest.approx(1.0, abs=1e-12)
    assert r0.chi2_continuity == pytest.approx(0.0, abs=1e-12)

    p_tie_a = ["IT_ACCESS"] * 5 + ["NETWORK"] * 5
    p_tie_b = ["NETWORK"] * 5 + ["IT_ACCESS"] * 5
    rt = mcnemar_exact_test(y, p_tie_a, p_tie_b)
    assert rt.p_value_exact == pytest.approx(1.0, abs=1e-12)


def test_holm_bonferroni_exact_adjustment_and_monotonicity() -> None:
    """Exact step-down Holm-Bonferroni adjusted values and invalid input rejection."""
    adj = holm_bonferroni_adjust([0.01, 0.04, 0.03, 0.005])
    assert adj == pytest.approx([0.03, 0.06, 0.06, 0.02], abs=1e-12)

    with pytest.raises(ValueError):
        holm_bonferroni_adjust([0.05, 1.2])
    with pytest.raises(ValueError):
        holm_bonferroni_adjust([-0.01, 0.2])


def test_plot_risk_coverage_curves_300dpi_highlight_band_and_zero_leaked_figures(tmp_path: Path) -> None:
    """Risk-coverage plot saves >=1500px wide PNG and leaks zero matplotlib figures."""
    rc1 = compute_risk_coverage([1, 1, 1, 0, 1, 1], [0.95, 0.90, 0.85, 0.40, 0.70, 0.65])
    rc2 = compute_risk_coverage([1, 0, 1, 0, 1, 1], [0.95, 0.90, 0.85, 0.40, 0.70, 0.65])
    out = tmp_path / "rc.png"
    plot_risk_coverage_curves(
        {"Full CRS": rc1, "P-only": rc2},
        out,
        operating_point=(0.83, 0.0, "SLA 5-Stage"),
        highlight_pair=("Full CRS", "P-only"),
    )
    assert out.exists()
    w, h = _png_dimensions(out)
    assert w >= 1500 and h >= 900
    assert len(plt.get_fignums()) == 0


def test_plot_simplex_heatmap_300dpi_and_zero_leaked_figures(tmp_path: Path) -> None:
    """Simplex triangle heatmap renders 66-point grid at >=1500px width with zero figure leaks."""
    y, P, S, R, sims, c_idxs, rule_results = _complementary_fixture()
    res = tune_crs_weights(y, P, S, R, sims, c_idxs, rule_results, tau_nov=0.40, step=0.10)
    out = tmp_path / "simplex.png"
    plot_simplex_heatmap(
        res.grid_results_df,
        out,
        metric_col="aurc",
        highlight_points={"P-only": (1.0, 0.0, 0.0), "R-only": (0.0, 0.0, 1.0)},
    )
    assert out.exists()
    w, h = _png_dimensions(out)
    assert w >= 1500 and h >= 900
    assert len(plt.get_fignums()) == 0


def test_plot_gate_waterfall_breakdown_300dpi_and_zero_leaked_figures(tmp_path: Path) -> None:
    """Gate waterfall horizontal bar chart renders >=1500px PNG with zero figure leaks."""
    y, P, S, R, sims, c_idxs, rule_results = _complementary_fixture()
    router = CompositeRouter(None, None, RuleEngine(), config=RoutingConfig(tau_nov=0.40))
    decs = router.route_batch_from_matrices(P, S, R, sims, c_idxs, rule_results)
    rep = evaluate_routing_decisions(y, decs)
    out = tmp_path / "waterfall.png"
    plot_gate_waterfall_breakdown(rep, out)
    assert out.exists()
    w, h = _png_dimensions(out)
    assert w >= 1500 and h >= 900
    assert len(plt.get_fignums()) == 0


def test_plotters_reject_empty_inputs_with_value_error_and_leak_zero_figures(tmp_path: Path) -> None:
    """All 3 plotters reject empty inputs loudly and leave zero open matplotlib figures."""
    with pytest.raises(ValueError):
        plot_risk_coverage_curves({}, tmp_path / "empty_rc.png")
    with pytest.raises(ValueError):
        plot_simplex_heatmap(
            __import__("pandas").DataFrame(columns=["alpha", "beta", "gamma", "aurc"]),
            tmp_path / "empty_sm.png",
        )
    with pytest.raises(ValueError):
        plot_gate_waterfall_breakdown({}, tmp_path / "empty_wf.png")
    assert len(plt.get_fignums()) == 0


def test_all_summary_dicts_are_strictly_json_serializable_no_numpy_scalars() -> None:
    """Every summary/report dict serializes cleanly with stdlib json.dumps (zero numpy scalars)."""
    y, P, S, R, sims, c_idxs, rule_results = _complementary_fixture()
    rc = compute_risk_coverage([1, 1, 0, 1], [0.9, 0.8, 0.4, 0.7])
    wt = tune_crs_weights(y, P, S, R, sims, c_idxs, rule_results, tau_nov=0.40, step=0.20)
    gt = tune_gate_thresholds(y, P, S, R, sims, c_idxs, rule_results, base_config=RoutingConfig(tau_nov=0.40))
    router = CompositeRouter(None, None, RuleEngine(), config=RoutingConfig(tau_nov=0.40))
    decs = router.route_batch_from_matrices(P, S, R, sims, c_idxs, rule_results)
    ev = evaluate_routing_decisions(y, decs, novelty_tags=["KNOWN"] * len(y), is_multi_issue_flags=[0] * len(y))
    preds = [d.routed_dept for d in decs]
    confs = [d.top1_crs for d in decs]
    bs = paired_bootstrap_metric_diff(y, preds, confs, preds, confs, metric="macro_f1", n_bootstrap=50, seed=42)
    mc = mcnemar_exact_test(y, preds, preds)

    for obj in (
        rc.to_summary_dict(),
        wt.to_summary_dict(),
        gt.to_summary_dict(),
        ev,
        bs.to_dict(),
        mc.to_dict(),
    ):
        dumped = json.dumps(obj)
        assert isinstance(dumped, str) and len(dumped) > 2


def test_end_to_end_real_router_to_routing_eval_pipeline_consistency() -> None:
    """Wire real RuleEngine + CompositeRouter + full routing_eval pipeline cleanly on 36 rows."""
    y, P, S, R, sims, c_idxs, rule_results = _complementary_fixture()
    # Extend to 36 rows (add 6 VAL_UNSEEN rows)
    extra_y = ["IT_ACCESS", "NETWORK", "APPLICATION"] * 2
    y36 = y + extra_y
    P36 = np.vstack([P, [[0.65, 0.20, 0.15], [0.15, 0.65, 0.20], [0.20, 0.15, 0.65]] * 2])
    S36 = np.vstack([S, [[1/3, 1/3, 1/3]] * 6])
    R36 = np.vstack([R, [[0.60, 0.20, 0.20], [0.20, 0.60, 0.20], [0.20, 0.20, 0.60]] * 2])
    sims36 = np.concatenate([sims, [0.30, 0.31, 0.32, 0.60, 0.62, 0.64]])
    c36 = c_idxs + [0] * 6
    ru36 = rule_results + [_make_rule(R36[i]) for i in range(30, 36)]
    tags36 = ["KNOWN"] * 30 + ["VAL_UNSEEN"] * 6

    wt = tune_crs_weights(y36, P36, S36, R36, sims36, c36, ru36, tau_nov=0.41, novelty_tags=tags36, step=0.10)
    a, b, g = wt.best_weights
    base_cfg = RoutingConfig(alpha=a, beta=b, gamma=g, tau_nov=0.41)
    engine = RuleEngine()
    gt = tune_gate_thresholds(
        y36, P36, S36, R36, sims36, c36, ru36,
        base_config=base_cfg,
        target_selective_accuracy=0.90,
        min_coverage=0.50,
        novelty_tags=tags36,
        rule_engine=engine,
    )

    final_cfg = RoutingConfig(
        alpha=a, beta=b, gamma=g, tau_nov=gt.frozen_tau_nov,
        tau_conf=gt.best_tau_conf, tau_margin=gt.best_tau_margin,
    )
    full_decs = CompositeRouter(None, None, engine, config=final_cfg).route_batch_from_matrices(
        P36, S36, R36, sims36, c36, ru36
    )
    p_decs = CompositeRouter(
        None, None, engine, config=RoutingConfig.ablation_p_only(tau_nov=0.41)
    ).route_batch_from_matrices(P36, S36, R36, sims36, c36, ru36)

    ev = evaluate_routing_decisions(y36, full_decs, novelty_tags=tags36)
    assert ev["n_total"] == 36
    assert ev["novelty_breakdown"]["unseen_n"] == 6
    assert ev["novelty_breakdown"]["unseen_gate1_recall"] == pytest.approx(0.5, abs=1e-12)

    bs = paired_bootstrap_metric_diff(
        y36,
        [d.routed_dept for d in full_decs],
        [d.top1_crs for d in full_decs],
        [d.routed_dept for d in p_decs],
        [d.top1_crs for d in p_decs],
        metric="aurc",
        n_bootstrap=200,
        seed=42,
    )
    mc = mcnemar_exact_test(
        y36,
        [d.routed_dept for d in full_decs],
        [d.routed_dept for d in p_decs],
    )
    assert 0.0 <= bs.p_value_two_sided <= 1.0
    assert 0.0 <= mc.p_value_exact <= 1.0


# ---------------------------------------------------------------------------
# Stage A Extended Tests (23..30)
# ---------------------------------------------------------------------------
def test_operational_cost_spec_validation_and_compute_operational_cost_baselines() -> None:
    """Cost spec rejects invalid costs and compute_operational_cost calculates exact baselines."""
    with pytest.raises(ValueError):
        OperationalCostSpec(cost_human_review=-1.0)
    with pytest.raises(ValueError):
        OperationalCostSpec(cost_human_review=5.0, cost_wrong_auto_known=2.0)
    with pytest.raises(ValueError):
        OperationalCostSpec(cost_human_review=5.0, cost_unseen_auto_leak=4.0)

    spec = OperationalCostSpec(
        cost_correct_auto=0.0,
        cost_human_review=1.0,
        cost_wrong_auto_known=10.0,
        cost_unseen_auto_leak=15.0,
    )
    cfg = RoutingConfig(alpha=1.0, beta=0.0, gamma=0.0, tau_nov=0.40, tau_conf=0.60, tau_margin=0.10, enable_gate4_conflict=False)
    router = CompositeRouter(None, None, RuleEngine(), config=cfg)

    # 4 tickets: 1 correct auto (0), 1 human review (1), 1 wrong auto known (10), 1 unseen leak (15) -> total=26
    rows = [
        ("IT_ACCESS", [0.85, 0.10, 0.05], 0.80, "KNOWN"),
        ("NETWORK", [0.40, 0.35, 0.25], 0.80, "KNOWN"),
        ("NETWORK", [0.85, 0.10, 0.05], 0.80, "KNOWN"),
        ("APPLICATION", [0.85, 0.10, 0.05], 0.80, "VAL_UNSEEN"),
    ]
    y_true = [r[0] for r in rows]
    tags = [r[3] for r in rows]
    decs = [
        router.route_from_signals(
            {d: r[1][j] for j, d in enumerate(IT_DEPARTMENTS)},
            ClusterScoreResult(0, r[2], False, {d: r[1][j] for j, d in enumerate(IT_DEPARTMENTS)}, r[0], "lbl", (r[2],)),
            _make_rule(np.array(r[1])),
        )
        for r in rows
    ]
    res = compute_operational_cost(y_true, decs, novelty_tags=tags, cost_spec=spec)
    assert res["n_correct_auto"] == 1
    assert res["n_human_review"] == 1
    assert res["n_wrong_auto_known"] == 1
    assert res["n_unseen_leak"] == 1
    assert res["total_cost"] == pytest.approx(26.0, abs=1e-12)
    assert res["eoc_per_1000"] == pytest.approx(6500.0, abs=1e-12)
    assert res["all_manual_eoc_per_1000"] == pytest.approx(1000.0, abs=1e-12)
    assert json.dumps(res)


def test_clopper_pearson_exact_endpoints_general_and_monotonic_width() -> None:
    """Exact Clopper-Pearson endpoints match closed form and narrow as N grows."""
    lo0, hi0 = clopper_pearson_risk_bounds(0, 10, alpha=0.05)
    assert lo0 == 0.0
    assert hi0 == pytest.approx(1.0 - (0.025 ** 0.1), abs=1e-12)

    lon, hin = clopper_pearson_risk_bounds(10, 10, alpha=0.05)
    assert hin == 1.0
    assert lon == pytest.approx(0.025 ** 0.1, abs=1e-12)

    lo_s, hi_s = clopper_pearson_risk_bounds(2, 20, alpha=0.05)
    lo_l, hi_l = clopper_pearson_risk_bounds(20, 200, alpha=0.05)
    assert (hi_l - lo_l) < (hi_s - lo_s)

    for args in ((True, 10), (0, 0), (-1, 10), (11, 10)):
        with pytest.raises(ValueError):
            clopper_pearson_risk_bounds(args[0], args[1])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        clopper_pearson_risk_bounds(1, 10, alpha=1.0)


def test_crs_calibration_suite_perfect_climatology_and_adaptive_ece() -> None:
    """Calibration suite verifies perfect probabilities, uniform climatology BSS, and adaptive ECE."""
    y = ["IT_ACCESS", "NETWORK", "APPLICATION"] * 10
    p_perf = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] * 10)
    cal_perf = compute_crs_calibration_suite(y, p_perf)
    assert cal_perf["brier_score"] == pytest.approx(0.0, abs=1e-12)
    assert cal_perf["brier_skill_score"] == pytest.approx(1.0, abs=1e-12)
    assert cal_perf["ece_fixed_10"] == pytest.approx(0.0, abs=1e-12)
    assert cal_perf["ece_adaptive_15"] == pytest.approx(0.0, abs=1e-12)

    p_unif = np.full((len(y), 3), 1.0 / 3.0)
    cal_unif = compute_crs_calibration_suite(y, p_unif)
    assert cal_unif["brier_skill_score"] == pytest.approx(0.0, abs=1e-12)
    assert json.dumps(cal_unif)


def test_generate_simplex_grid_and_tune_crs_weights_max_weights_constraints() -> None:
    """max_weights constrains both simplex grid and tune_crs_weights strictly."""
    g = generate_simplex_grid(step=0.10, min_weights=(0.10, 0.10, 0.10), max_weights=(0.60, 0.50, 0.50))
    assert len(g) > 0
    assert all(a <= 0.60 + 1e-9 and b <= 0.50 + 1e-9 and g_ <= 0.50 + 1e-9 for a, b, g_ in g)

    with pytest.raises(ValueError):
        generate_simplex_grid(step=0.10, max_weights=(0.2, 0.2, 0.2))
    with pytest.raises(ValueError):
        generate_simplex_grid(step=0.10, min_weights=(0.5, 0.0, 0.0), max_weights=(0.3, 1.0, 1.0))

    y, P, S, R, sims, c_idxs, rule_results = _complementary_fixture()
    res = tune_crs_weights(
        y, P, S, R, sims, c_idxs, rule_results,
        tau_nov=0.40, step=0.10, min_weights=(0.10, 0.10, 0.10), max_weights=(0.50, 0.50, 0.50),
    )
    a, b, g_ = res.best_weights
    assert 0.10 - 1e-9 <= a <= 0.50 + 1e-9
    assert 0.10 - 1e-9 <= b <= 0.50 + 1e-9
    assert 0.10 - 1e-9 <= g_ <= 0.50 + 1e-9


def test_audit_weight_stability_bootstrap_cis_optimism_gap_and_determinism() -> None:
    """Stratified bootstrap weight stability computes CIs, optimism gap, and is deterministic."""
    y, P, S, R, sims, c_idxs, rule_results = _complementary_fixture()
    s1 = audit_weight_stability(
        y, P, S, R, sims, c_idxs, rule_results, tau_nov=0.40, step=0.20, n_bootstrap=25, seed=42
    )
    s2 = audit_weight_stability(
        y, P, S, R, sims, c_idxs, rule_results, tau_nov=0.40, step=0.20, n_bootstrap=25, seed=42
    )
    assert s1.to_summary_dict() == s2.to_summary_dict()
    assert s1.n_effective_oob_resamples >= 20
    assert s1.ci95_alpha[0] <= s1.mean_weights[0] <= s1.ci95_alpha[1]
    assert s1.aurc_optimism_gap == pytest.approx(s1.mean_oob_aurc - s1.mean_in_sample_aurc, abs=1e-12)
    assert s1.macro_f1_optimism_gap == pytest.approx(s1.mean_in_sample_macro_f1 - s1.mean_oob_macro_f1, abs=1e-12)
    assert json.dumps(s1.to_summary_dict())


def test_mcnemar_large_n_overflow_guard_and_bootstrap_log_loss_eoc() -> None:
    """Large-N McNemar avoids 2**n overflow; paired bootstrap supports log_loss and eoc_per_1000."""
    y_big = ["IT_ACCESS"] * 1200
    pa_big = ["IT_ACCESS"] * 600 + ["NETWORK"] * 600
    pb_big = ["NETWORK"] * 600 + ["IT_ACCESS"] * 600
    res_big = mcnemar_exact_test(y_big, pa_big, pb_big)
    assert res_big.a_correct_b_wrong == 600
    assert res_big.a_wrong_b_correct == 600
    assert res_big.p_value_exact == pytest.approx(1.0, abs=1e-12)

    y = ["IT_ACCESS", "NETWORK", "APPLICATION"] * 10
    preds_a = list(y)
    preds_b = [IT_DEPARTMENTS[(IT_DEPARTMENTS.index(lbl) + 1) % 3] for lbl in y]
    conf = [0.85] * len(y)
    proba_a = np.array([[0.90, 0.05, 0.05], [0.05, 0.90, 0.05], [0.05, 0.05, 0.90]] * 10)
    proba_b = np.full((len(y), 3), 1.0 / 3.0)

    bs_ll = paired_bootstrap_metric_diff(
        y, preds_a, conf, preds_b, conf, metric="log_loss", proba_a=proba_a, proba_b=proba_b, n_bootstrap=100, seed=42
    )
    assert bs_ll.delta_a_minus_b < 0.0
    assert bs_ll.is_significant_05 is True

    bs_eoc = paired_bootstrap_metric_diff(
        y, preds_a, conf, preds_b, conf, metric="eoc_per_1000",
        auto_routed_a=[True] * len(y), auto_routed_b=[True] * len(y), n_bootstrap=100, seed=42
    )
    assert bs_eoc.delta_a_minus_b < 0.0
    assert bs_eoc.is_significant_05 is True


def test_evaluate_routing_decisions_equity_ucb_calibration_and_cost_integration() -> None:
    """evaluate_routing_decisions attaches operational_cost, crs_calibration, equity, and CP bounds."""
    y, P, S, R, sims, c_idxs, rule_results = _complementary_fixture()
    router = CompositeRouter(None, None, RuleEngine(), config=RoutingConfig(tau_nov=0.40))
    decs = router.route_batch_from_matrices(P, S, R, sims, c_idxs, rule_results)
    rep = evaluate_routing_decisions(y, decs, novelty_tags=["KNOWN"] * len(y))

    assert "operational_cost" in rep
    assert "crs_calibration" in rep
    assert "per_department_equity" in rep
    assert set(rep["per_department_equity"]["departments"].keys()) == set(IT_DEPARTMENTS)
    assert rep["selective_risk_lcb_95"] is not None
    assert rep["selective_risk_ucb_95"] is not None
    assert rep["selective_risk_lcb_95"] <= rep["selective_risk"] <= rep["selective_risk_ucb_95"]
    assert json.dumps(rep)


def test_plot_ucb_ribbon_simplex_stability_and_cost_pareto_300dpi_zero_leaks(tmp_path: Path) -> None:
    """All 3 extended 300-DPI figures render >=1500px wide PNGs with zero leaked figures."""
    y, P, S, R, sims, c_idxs, rule_results = _complementary_fixture()
    rc = compute_risk_coverage([1, 1, 1, 0, 1, 1], [0.95, 0.90, 0.85, 0.40, 0.70, 0.65])
    out_ucb = tmp_path / "rc_ucb.png"
    plot_risk_coverage_curves({"Full_CRS": rc}, out_ucb, show_ucb_for="Full_CRS")
    w1, h1 = _png_dimensions(out_ucb)
    assert w1 >= 1500 and h1 >= 900

    wt = tune_crs_weights(y, P, S, R, sims, c_idxs, rule_results, tau_nov=0.40, step=0.10)
    stab = audit_weight_stability(y, P, S, R, sims, c_idxs, rule_results, tau_nov=0.40, step=0.20, n_bootstrap=20, seed=42)
    out_stab = tmp_path / "simplex_stab.png"
    plot_simplex_stability_landscape(
        wt.grid_results_df, out_stab, stability_result=stab,
        highlight_points={"P-only": (1.0, 0.0, 0.0), "R-only": (0.0, 0.0, 1.0)},
    )
    w2, h2 = _png_dimensions(out_stab)
    assert w2 >= 1500 and h2 >= 900

    gt = tune_gate_thresholds(y, P, S, R, sims, c_idxs, rule_results, base_config=RoutingConfig(tau_nov=0.40))
    sdf = gt.sweep_df.copy()
    sdf["eoc_per_1000"] = 1000.0 * (1.0 - sdf["known_coverage"]) + 10000.0 * sdf["known_coverage"] * (1.0 - sdf["known_selective_accuracy"])
    out_pareto = tmp_path / "cost_pareto.png"
    plot_cost_coverage_pareto(sdf, 1000.0, out_pareto)
    w3, h3 = _png_dimensions(out_pareto)
    assert w3 >= 1500 and h3 >= 900
    assert len(plt.get_fignums()) == 0
