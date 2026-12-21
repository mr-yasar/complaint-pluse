"""Adversarial non-mocked tests for core/router.py (Phase 4, Step 4.2)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from config.settings import IT_DEPARTMENTS
from core.classifier import ITDepartmentClassifier
from core.cleaner import clean_subject_and_body
from core.clustering import ClusterScoreResult, SphericalKMeansClusterer
from core.db import db_session, init_database
from core.embedder import MiniLMEmbedder, format_email_for_embedding
from core.pii_masker import mask_email
from core.router import (
    GATE_1_NOVELTY,
    GATE_2_LOW_CONFIDENCE,
    GATE_3_LOW_MARGIN,
    GATE_4_CONFLICT,
    GATE_5_AUTO_ROUTE,
    STATUS_AUTO_ROUTED,
    STATUS_EMERGING_CANDIDATE,
    STATUS_MANUAL_REVIEW,
    CompositeRouter,
    RoutingConfig,
)
from core.rules import RuleEngine, RuleScoreResult


def _make_cluster(
    *,
    cluster_index: int = 0,
    max_centroid_sim: float = 0.72,
    is_novel: bool = False,
    s_scores: dict[str, float] | None = None,
    dominant_dept: str = "IT_ACCESS",
    cluster_label: str = "IT_ACCESS :: mfa / okta / sso",
) -> ClusterScoreResult:
    """Helper constructing a deterministic ClusterScoreResult."""
    scores = (
        {"IT_ACCESS": 0.60, "NETWORK": 0.25, "APPLICATION": 0.15}
        if s_scores is None
        else s_scores
    )
    return ClusterScoreResult(
        cluster_index=cluster_index,
        max_centroid_sim=max_centroid_sim,
        is_novel=is_novel,
        s_scores=scores,
        dominant_dept=dominant_dept,
        cluster_label=cluster_label,
        all_centroid_sims=(max_centroid_sim, 0.2, 0.1),
    )


def _make_rule(
    r_scores: dict[str, float],
    *,
    dominant_dept: str | None = "IT_ACCESS",
    has_strong_signal: bool = False,
    is_multi_dept_rule_conflict: bool = False,
) -> RuleScoreResult:
    """Helper constructing a deterministic RuleScoreResult for boundary tests."""
    strong_depts: tuple[str, ...]
    if is_multi_dept_rule_conflict:
        strong_depts = ("IT_ACCESS", "NETWORK")
    elif has_strong_signal and dominant_dept is not None:
        strong_depts = (dominant_dept,)
    else:
        strong_depts = ()
    return RuleScoreResult(
        r_scores=r_scores,
        raw_weights={d: (2.0 if d in strong_depts else 0.0) for d in IT_DEPARTMENTS},
        total_raw_weight=float(2.0 * len(strong_depts)),
        dominant_dept=dominant_dept,
        has_any_match=bool(strong_depts),
        has_strong_signal=bool(has_strong_signal or is_multi_dept_rule_conflict),
        strong_depts=strong_depts,
        n_strong_depts=len(strong_depts),
        is_multi_dept_rule_conflict=is_multi_dept_rule_conflict,
        matched_rules=(),
        rules_version="1.0.0",
        rules_sha256="0" * 64,
    )


def test_routing_config_validates_simplex_sum_and_threshold_bounds(tmp_path: Path) -> None:
    """RoutingConfig rejects invalid weights/thresholds and round-trips atomically via JSON."""
    with pytest.raises(ValueError, match="alpha \\+ beta \\+ gamma"):
        RoutingConfig(alpha=0.5, beta=0.5, gamma=0.5)
    with pytest.raises(ValueError, match="alpha"):
        RoutingConfig(alpha=-0.1, beta=0.6, gamma=0.5)
    with pytest.raises(ValueError, match="tau_conf"):
        RoutingConfig(tau_conf=1.2)
    with pytest.raises(ValueError, match="tau_nov"):
        RoutingConfig(tau_nov=-1.2)
    with pytest.raises(ValueError, match="finite"):
        RoutingConfig(tau_margin=float("nan"))

    cfg = RoutingConfig(
        alpha=0.50,
        beta=0.30,
        gamma=0.20,
        tau_nov=0.42,
        tau_conf=0.62,
        tau_margin=0.14,
        config_version="test_cfg_v1",
    )
    out = tmp_path / "routing_cfg.json"
    cfg.save_json(out)
    reloaded = RoutingConfig.load_json(out)
    assert reloaded == cfg


def test_crs_exact_analytical_hand_calculation_and_simplex_conservation() -> None:
    """Verify exact CRS, margin, and normalized entropy against hand calculations."""
    cfg = RoutingConfig(alpha=0.55, beta=0.25, gamma=0.20, tau_nov=0.40, tau_conf=0.50, tau_margin=0.10)
    router = CompositeRouter(None, None, RuleEngine(), config=cfg)

    p = {"IT_ACCESS": 0.70, "NETWORK": 0.20, "APPLICATION": 0.10}
    s = {"IT_ACCESS": 0.60, "NETWORK": 0.25, "APPLICATION": 0.15}
    r = {"IT_ACCESS": 0.50, "NETWORK": 0.30, "APPLICATION": 0.20}

    dec = router.route_from_signals(p, _make_cluster(s_scores=s, max_centroid_sim=0.75), _make_rule(r))

    exp_acc = 0.55 * 0.70 + 0.25 * 0.60 + 0.20 * 0.50
    exp_net = 0.55 * 0.20 + 0.25 * 0.25 + 0.20 * 0.30
    exp_app = 0.55 * 0.10 + 0.25 * 0.15 + 0.20 * 0.20
    exp_ent = -(
        exp_acc * math.log(exp_acc)
        + exp_net * math.log(exp_net)
        + exp_app * math.log(exp_app)
    ) / math.log(3.0)

    assert dec.crs_scores["IT_ACCESS"] == pytest.approx(exp_acc, abs=1e-12)
    assert dec.crs_scores["NETWORK"] == pytest.approx(exp_net, abs=1e-12)
    assert dec.crs_scores["APPLICATION"] == pytest.approx(exp_app, abs=1e-12)
    assert sum(dec.crs_scores.values()) == pytest.approx(1.0, abs=1e-12)
    assert dec.margin == pytest.approx(exp_acc - exp_net, abs=1e-12)
    assert dec.crs_entropy == pytest.approx(exp_ent, abs=1e-12)


def test_gate1_novelty_strict_boundary_forces_uniform_s_and_null_cluster() -> None:
    """m(x) < tau_nov triggers EMERGING_CANDIDATE, null cluster, and uniform S(d); == passes."""
    cfg = RoutingConfig(alpha=0.55, beta=0.25, gamma=0.20, tau_nov=0.41, tau_conf=0.50, tau_margin=0.10)
    router = CompositeRouter(None, None, RuleEngine(), config=cfg)

    p = {"IT_ACCESS": 0.85, "NETWORK": 0.10, "APPLICATION": 0.05}
    non_uniform_s = {"IT_ACCESS": 0.90, "NETWORK": 0.05, "APPLICATION": 0.05}
    r = {"IT_ACCESS": 0.80, "NETWORK": 0.10, "APPLICATION": 0.10}

    novel = router.route_from_signals(
        p, _make_cluster(cluster_index=2, max_centroid_sim=0.41 - 1e-6, s_scores=non_uniform_s), _make_rule(r)
    )
    assert novel.gate_stage == GATE_1_NOVELTY
    assert novel.routing_status == STATUS_EMERGING_CANDIDATE
    assert novel.review_reason == "NOVEL_OUT_OF_DISTRIBUTION"
    assert novel.is_novel is True
    assert novel.assigned_cluster_index is None
    assert novel.is_auto_routed is False
    assert novel.needs_human_review is True
    for dept in IT_DEPARTMENTS:
        assert novel.s_scores[dept] == pytest.approx(1.0 / 3.0, abs=1e-12)

    boundary = router.route_from_signals(
        p, _make_cluster(cluster_index=2, max_centroid_sim=0.41, s_scores=non_uniform_s), _make_rule(r)
    )
    assert boundary.gate_stage == GATE_5_AUTO_ROUTE
    assert boundary.is_novel is False
    assert boundary.assigned_cluster_index == 2
    assert boundary.s_scores["IT_ACCESS"] == pytest.approx(0.90, abs=1e-12)


def test_gate2_low_confidence_strict_boundary() -> None:
    """top1_crs < tau_conf triggers Gate 2 HUMAN_REVIEW; exact equality passes."""
    cfg = RoutingConfig(alpha=1.0, beta=0.0, gamma=0.0, tau_nov=0.20, tau_conf=0.60, tau_margin=0.05, enable_gate4_conflict=False)
    router = CompositeRouter(None, None, RuleEngine(), config=cfg)
    u = {d: 1.0 / 3.0 for d in IT_DEPARTMENTS}

    below = router.route_from_signals(
        {"IT_ACCESS": 0.60 - 1e-6, "NETWORK": 0.30, "APPLICATION": 0.10 + 1e-6},
        _make_cluster(max_centroid_sim=0.80),
        _make_rule(u),
    )
    assert below.gate_stage == GATE_2_LOW_CONFIDENCE
    assert below.routing_status == STATUS_MANUAL_REVIEW
    assert below.review_reason == "LOW_CONFIDENCE"

    exact = router.route_from_signals(
        {"IT_ACCESS": 0.60, "NETWORK": 0.30, "APPLICATION": 0.10},
        _make_cluster(max_centroid_sim=0.80),
        _make_rule(u),
    )
    assert exact.gate_stage == GATE_5_AUTO_ROUTE
    assert exact.routing_status == STATUS_AUTO_ROUTED


def test_gate3_low_margin_strict_boundary() -> None:
    """margin < tau_margin triggers Gate 3 HUMAN_REVIEW; exact equality passes."""
    cfg = RoutingConfig(alpha=1.0, beta=0.0, gamma=0.0, tau_nov=0.20, tau_conf=0.50, tau_margin=0.15, enable_gate4_conflict=False)
    router = CompositeRouter(None, None, RuleEngine(), config=cfg)
    u = {d: 1.0 / 3.0 for d in IT_DEPARTMENTS}

    below = router.route_from_signals(
        {"IT_ACCESS": 0.55, "NETWORK": 0.40 + 1e-6, "APPLICATION": 0.05 - 1e-6},
        _make_cluster(max_centroid_sim=0.80),
        _make_rule(u),
    )
    assert below.gate_stage == GATE_3_LOW_MARGIN
    assert below.routing_status == STATUS_MANUAL_REVIEW
    assert below.review_reason == "LOW_MARGIN"

    exact = router.route_from_signals(
        {"IT_ACCESS": 0.55, "NETWORK": 0.40, "APPLICATION": 0.05},
        _make_cluster(max_centroid_sim=0.80),
        _make_rule(u),
    )
    assert exact.gate_stage == GATE_5_AUTO_ROUTE


def test_gate4_multi_issue_conflict_triggers_and_high_margin_escapes() -> None:
    """Multi-dept rule conflict flags Gate 4 when margin < tau_multi_margin, escapes otherwise."""
    cfg = RoutingConfig(
        alpha=0.60,
        beta=0.20,
        gamma=0.20,
        tau_nov=0.20,
        tau_conf=0.50,
        tau_margin=0.10,
        tau_multi_margin=0.25,
    )
    router = CompositeRouter(None, None, RuleEngine(), config=cfg)
    conflict_rule = _make_rule(
        {"IT_ACCESS": 0.45, "NETWORK": 0.45, "APPLICATION": 0.10},
        dominant_dept="IT_ACCESS",
        has_strong_signal=True,
        is_multi_dept_rule_conflict=True,
    )

    caught = router.route_from_signals(
        {"IT_ACCESS": 0.55, "NETWORK": 0.35, "APPLICATION": 0.10},
        _make_cluster(s_scores={"IT_ACCESS": 0.55, "NETWORK": 0.35, "APPLICATION": 0.10}, max_centroid_sim=0.75),
        conflict_rule,
    )
    assert caught.gate_stage == GATE_4_CONFLICT
    assert caught.routing_status == STATUS_MANUAL_REVIEW
    assert caught.review_reason == "MULTI_ISSUE_CONFLICT"
    assert caught.is_multi_issue_detected is True

    escaped = router.route_from_signals(
        {"IT_ACCESS": 0.90, "NETWORK": 0.05, "APPLICATION": 0.05},
        _make_cluster(s_scores={"IT_ACCESS": 0.90, "NETWORK": 0.05, "APPLICATION": 0.05}, max_centroid_sim=0.75),
        conflict_rule,
    )
    assert escaped.gate_stage == GATE_5_AUTO_ROUTE
    assert escaped.margin >= cfg.tau_multi_margin


def test_gate4_classifier_vs_strong_rule_disagreement_and_override_ceiling() -> None:
    """Strong rule disagreeing with argmax(P) flags Gate 4 unless top1_crs >= override ceiling."""
    cfg = RoutingConfig(
        alpha=0.85,
        beta=0.10,
        gamma=0.05,
        tau_nov=0.20,
        tau_conf=0.50,
        tau_margin=0.10,
        tau_disagree_override_conf=0.85,
    )
    router = CompositeRouter(None, None, RuleEngine(), config=cfg)
    net_rule = _make_rule(
        {"IT_ACCESS": 0.10, "NETWORK": 0.80, "APPLICATION": 0.10},
        dominant_dept="NETWORK",
        has_strong_signal=True,
        is_multi_dept_rule_conflict=False,
    )

    flagged = router.route_from_signals(
        {"IT_ACCESS": 0.80, "NETWORK": 0.15, "APPLICATION": 0.05},
        _make_cluster(s_scores={"IT_ACCESS": 0.80, "NETWORK": 0.15, "APPLICATION": 0.05}, max_centroid_sim=0.75),
        net_rule,
    )
    assert flagged.gate_stage == GATE_4_CONFLICT
    assert flagged.review_reason == "SIGNAL_DISAGREEMENT"
    assert flagged.routing_status == STATUS_MANUAL_REVIEW

    overridden = router.route_from_signals(
        {"IT_ACCESS": 0.96, "NETWORK": 0.02, "APPLICATION": 0.02},
        _make_cluster(s_scores={"IT_ACCESS": 0.95, "NETWORK": 0.03, "APPLICATION": 0.02}, max_centroid_sim=0.75),
        net_rule,
    )
    assert overridden.top1_crs >= cfg.tau_disagree_override_conf
    assert overridden.gate_stage == GATE_5_AUTO_ROUTE


def test_gate5_auto_route_clean_high_confidence_consensus() -> None:
    """High-confidence consensus ticket passes Gates 1-4 and auto-routes cleanly."""
    router = CompositeRouter(None, None, RuleEngine(), config=RoutingConfig())
    dec = router.route_from_signals(
        {"IT_ACCESS": 0.88, "NETWORK": 0.07, "APPLICATION": 0.05},
        _make_cluster(cluster_index=1, max_centroid_sim=0.81, s_scores={"IT_ACCESS": 0.82, "NETWORK": 0.10, "APPLICATION": 0.08}),
        _make_rule({"IT_ACCESS": 0.80, "NETWORK": 0.10, "APPLICATION": 0.10}, dominant_dept="IT_ACCESS", has_strong_signal=True),
    )
    assert dec.gate_stage == GATE_5_AUTO_ROUTE
    assert dec.routing_status == STATUS_AUTO_ROUTED
    assert dec.routed_dept == "IT_ACCESS"
    assert dec.is_auto_routed is True
    assert dec.needs_human_review is False
    assert dec.review_reason is None
    assert dec.assigned_cluster_index == 1


def test_gate_waterfall_priority_order_novelty_beats_low_conf_beats_low_margin_beats_conflict() -> None:
    """Strict 1 -> 2 -> 3 -> 4 precedence when multiple gates are simultaneously violated."""
    cfg = RoutingConfig(
        alpha=0.60,
        beta=0.20,
        gamma=0.20,
        tau_nov=0.50,
        tau_conf=0.70,
        tau_margin=0.20,
        tau_multi_margin=0.40,
    )
    router = CompositeRouter(None, None, RuleEngine(), config=cfg)
    conflict = _make_rule(
        {"IT_ACCESS": 0.45, "NETWORK": 0.45, "APPLICATION": 0.10},
        dominant_dept="IT_ACCESS",
        has_strong_signal=True,
        is_multi_dept_rule_conflict=True,
    )

    # Violates 1, 2, 3, 4 -> Gate 1 wins
    d1 = router.route_from_signals(
        {"IT_ACCESS": 0.40, "NETWORK": 0.35, "APPLICATION": 0.25},
        _make_cluster(max_centroid_sim=0.30, s_scores={"IT_ACCESS": 0.40, "NETWORK": 0.35, "APPLICATION": 0.25}),
        conflict,
    )
    assert d1.gate_stage == GATE_1_NOVELTY

    # Violates 2, 3, 4 -> Gate 2 wins
    d2 = router.route_from_signals(
        {"IT_ACCESS": 0.40, "NETWORK": 0.35, "APPLICATION": 0.25},
        _make_cluster(max_centroid_sim=0.80, s_scores={"IT_ACCESS": 0.40, "NETWORK": 0.35, "APPLICATION": 0.25}),
        conflict,
    )
    assert d2.gate_stage == GATE_2_LOW_CONFIDENCE

    # Violates 3, 4 (top1 >= 0.70 impossible with 3 classes summing to 1 and margin < 0.20?
    # Use tau_conf=0.50, tau_margin=0.20 so top1=0.55, top2=0.40 -> margin=0.15 < 0.20!)
    cfg34 = RoutingConfig(
        alpha=0.80,
        beta=0.10,
        gamma=0.10,
        tau_nov=0.20,
        tau_conf=0.50,
        tau_margin=0.20,
        tau_multi_margin=0.40,
    )
    router34 = CompositeRouter(None, None, RuleEngine(), config=cfg34)
    d3 = router34.route_from_signals(
        {"IT_ACCESS": 0.56, "NETWORK": 0.40, "APPLICATION": 0.04},
        _make_cluster(max_centroid_sim=0.80, s_scores={"IT_ACCESS": 0.56, "NETWORK": 0.40, "APPLICATION": 0.04}),
        conflict,
    )
    assert d3.top1_crs >= cfg34.tau_conf
    assert d3.margin < cfg34.tau_margin
    assert d3.gate_stage == GATE_3_LOW_MARGIN


def test_ablation_presets_p_only_r_only_p_plus_s_p_plus_r_exact_weights() -> None:
    """Ablation presets satisfy simplex validation and isolate P-only / R-only exactly."""
    p = {"IT_ACCESS": 0.70, "NETWORK": 0.20, "APPLICATION": 0.10}
    s = {"IT_ACCESS": 0.40, "NETWORK": 0.40, "APPLICATION": 0.20}
    r = {"IT_ACCESS": 0.10, "NETWORK": 0.20, "APPLICATION": 0.70}
    cl = _make_cluster(s_scores=s, max_centroid_sim=0.80)
    ru = _make_rule(r)

    rp = CompositeRouter(None, None, RuleEngine(), config=RoutingConfig.ablation_p_only())
    rr = CompositeRouter(None, None, RuleEngine(), config=RoutingConfig.ablation_r_only())
    dps = RoutingConfig.ablation_p_plus_s()
    dpr = RoutingConfig.ablation_p_plus_r()

    assert dps.gamma == 0.0
    assert dpr.beta == 0.0

    dp = rp.route_from_signals(p, cl, ru)
    dr = rr.route_from_signals(p, cl, ru)
    for d in IT_DEPARTMENTS:
        assert dp.crs_scores[d] == pytest.approx(p[d], abs=1e-12)
        assert dr.crs_scores[d] == pytest.approx(r[d], abs=1e-12)


def test_deterministic_canonical_tie_break_on_exact_crs_tie() -> None:
    """Exact 3-way tie selects IT_ACCESS deterministically with zero margin and Gate 2."""
    router = CompositeRouter(None, None, RuleEngine(), config=RoutingConfig())
    u = {d: 1.0 / 3.0 for d in IT_DEPARTMENTS}
    dec = router.route_from_signals(u, _make_cluster(s_scores=u, max_centroid_sim=0.75), _make_rule(u, dominant_dept=None))

    assert dec.routed_dept == "IT_ACCESS"
    assert dec.runner_up_dept == "NETWORK"
    assert dec.margin == pytest.approx(0.0, abs=1e-12)
    assert dec.gate_stage == GATE_2_LOW_CONFIDENCE


def test_batch_routing_matches_single_signal_routing_100_percent() -> None:
    """Batch matrix routing produces bit-identical decisions to single route_from_signals."""
    rng = np.random.default_rng(42)
    router = CompositeRouter(None, None, RuleEngine(), config=RoutingConfig())

    P_mat = rng.dirichlet(np.ones(3), size=20)
    S_mat = rng.dirichlet(np.ones(3), size=20)
    R_mat = rng.dirichlet(np.ones(3), size=20)
    max_sims = rng.uniform(0.25, 0.90, size=20)
    c_idxs = rng.integers(0, 6, size=20)

    rule_results = [
        _make_rule(
            {d: float(R_mat[i, j]) for j, d in enumerate(IT_DEPARTMENTS)},
            dominant_dept=IT_DEPARTMENTS[int(np.argmax(R_mat[i]))],
            has_strong_signal=bool(i % 3 == 0),
            is_multi_dept_rule_conflict=bool(i % 7 == 0),
        )
        for i in range(20)
    ]
    labels = [f"cluster_{int(c)}" for c in c_idxs]

    batch_decs = router.route_batch_from_matrices(
        P_mat, S_mat, R_mat, max_sims, c_idxs, rule_results, cluster_labels=labels
    )
    for i in range(20):
        single = router.route_from_signals(
            {d: float(P_mat[i, j]) for j, d in enumerate(IT_DEPARTMENTS)},
            _make_cluster(
                cluster_index=int(c_idxs[i]),
                max_centroid_sim=float(max_sims[i]),
                s_scores={d: float(S_mat[i, j]) for j, d in enumerate(IT_DEPARTMENTS)},
                cluster_label=labels[i],
            ),
            rule_results[i],
        )
        assert batch_decs[i].routed_dept == single.routed_dept
        assert batch_decs[i].routing_status == single.routing_status
        assert batch_decs[i].gate_stage == single.gate_stage
        assert batch_decs[i].top1_crs == single.top1_crs
        assert batch_decs[i].margin == single.margin
        assert batch_decs[i].assigned_cluster_index == single.assigned_cluster_index


def test_malformed_signal_dicts_rejected_with_value_error() -> None:
    """Wrong keys, NaN, negative entries, or non-unit sums fail loudly with ValueError."""
    router = CompositeRouter(None, None, RuleEngine(), config=RoutingConfig())
    cl = _make_cluster()
    ru = _make_rule({d: 1.0 / 3.0 for d in IT_DEPARTMENTS})

    bad_inputs = [
        {"IT_ACCESS": 0.5, "NETWORK": 0.5},  # missing key
        {"IT_ACCESS": float("nan"), "NETWORK": 0.5, "APPLICATION": 0.5},
        {"IT_ACCESS": -0.1, "NETWORK": 0.6, "APPLICATION": 0.5},
        {"IT_ACCESS": 0.6, "NETWORK": 0.6, "APPLICATION": 0.1},
    ]
    for bad in bad_inputs:
        with pytest.raises(ValueError):
            router.route_from_signals(bad, cl, ru)


def test_unfitted_classifier_or_clusterer_raises_runtime_error() -> None:
    """CompositeRouter refuses unfitted classifier or clusterer at construction."""
    rules = RuleEngine()
    with pytest.raises(RuntimeError, match=r"(?i)classifier"):
        CompositeRouter(ITDepartmentClassifier(), None, rules)
    with pytest.raises(RuntimeError, match=r"(?i)clusterer"):
        CompositeRouter(None, SphericalKMeansClusterer(n_clusters=3), rules)


def test_real_minilm_end_to_end_live_routing_and_sqlite_complaints_insert(tmp_path: Path) -> None:
    """Real CPU MiniLM + classifier + clusterer + RuleEngine persist cleanly into SQLite."""
    embedder = MiniLMEmbedder()
    texts = [
        "Reset AD password and Okta MFA push failed",
        "Account locked out after wrong OTP code",
        "Request RBAC permission upgrade for shared mailbox",
        "Cannot login SSO SAML assertion invalid",
        "AnyConnect VPN tunnel drops with packet loss",
        "Office Wi-Fi SSID disconnects with high latency",
        "Internal DNS returns NXDOMAIN on branch subnet",
        "Firewall port 443 blocked causing ping timeout",
        "SAP ERP billing portal throws HTTP 500 error",
        "Database ORA-01017 deadlock on batch posting",
        "Jira board crash with unhandled exception",
        "Excel macro workbook freezes on save",
    ]
    labels = ["IT_ACCESS"] * 4 + ["NETWORK"] * 4 + ["APPLICATION"] * 4
    X = embedder.encode(texts)

    clf = ITDepartmentClassifier(model_type="linear_svm_platt", cv_folds=2, seed=42).fit(X, labels)
    clu = SphericalKMeansClusterer(n_clusters=3, n_init=5, seed=42).fit(X, labels, masked_texts=texts)
    rules = RuleEngine()

    db_path = tmp_path / "router_e2e.db"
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
                ) VALUES (
                    'test_v1', 'sentence-transformers/all-MiniLM-L6-v2', 'LINEAR_SVM',
                    'PLATT_SIGMOID_CV5', 3, 0.55, 0.25, 0.20, 0.50, 0.10,
                    0.25, 0.85, 0.65, 0.35, '1.0.0', 0.90, 0.08, 0.07, 1
                )
                """
            ).lastrowid
        )
        cluster_ids = clu.save_clusters_to_db(conn, model_version_id=mv_id, commit=False)
        cluster_id_map = {idx: cid for idx, cid in enumerate(cluster_ids)}

        # Case 1: Clean IT ticket
        router_normal = CompositeRouter(
            clf, clu, rules,
            config=RoutingConfig(tau_nov=0.35, tau_conf=0.45, tau_margin=0.05),
        )
        d_clean = router_normal.route_email_text(
            "Okta MFA blocked",
            "My Active Directory password is expired and MFA push fails.",
            embedder=embedder,
        )

        # Case 2: Forced novel ticket (tau_nov=0.9999)
        router_novel = CompositeRouter(
            clf, clu, rules,
            config=RoutingConfig(tau_nov=0.9999, tau_conf=0.50, tau_margin=0.10),
        )
        d_novel = router_novel.route_email_text(
            "Exotic quantum badge issue",
            "Holographic token emitter malfunction in lab 9.",
            embedder=embedder,
        )
        assert d_novel.routing_status == STATUS_EMERGING_CANDIDATE
        assert d_novel.assigned_cluster_index is None

        for i, (subj, body, dec) in enumerate(
            [
                ("Okta MFA blocked", "My Active Directory password is expired and MFA push fails.", d_clean),
                ("Exotic quantum badge issue", "Holographic token emitter malfunction in lab 9.", d_novel),
            ],
            1,
        ):
            email_id = int(
                conn.execute(
                    """
                    INSERT INTO emails_ingested (
                        sender_hash, content_sha256, time_bucket, received_at,
                        is_it, gatekeeper_prob, source_type, pii_redaction_count
                    ) VALUES (?, ?, '2026-12-21T10', '2026-12-21T10:00:00Z', 1, 0.95, 'MANUAL_UI', 0)
                    """,
                    (f"sender_{i:02d}", f"sha_{i:02d}"),
                ).lastrowid
            )
            c_fields = dec.to_db_complaint_fields(cluster_id_map=cluster_id_map)
            complaint_id = int(
                conn.execute(
                    """
                    INSERT INTO complaints (
                        email_id, masked_subject, masked_body, cluster_id,
                        max_centroid_sim, predicted_dept, final_dept, routing_status,
                        priority_level, priority_score, priority_breakdown_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'P2', 0.65, '{}')
                    """,
                    (
                        email_id,
                        subj,
                        body,
                        c_fields["cluster_id"],
                        c_fields["max_centroid_sim"],
                        c_fields["predicted_dept"],
                        c_fields["final_dept"],
                        c_fields["routing_status"],
                    ),
                ).lastrowid
            )
            rd_fields = dec.to_db_routing_decision_fields()
            conn.execute(
                """
                INSERT INTO routing_decisions (
                    complaint_id, model_version_id, p_scores_json, s_scores_json,
                    r_scores_json, rule_hits_json, crs_scores_json, triggered_gate, routing_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    complaint_id,
                    mv_id,
                    rd_fields["p_scores_json"],
                    rd_fields["s_scores_json"],
                    rd_fields["r_scores_json"],
                    rd_fields["rule_hits_json"],
                    rd_fields["crs_scores_json"],
                    rd_fields["triggered_gate"],
                    rd_fields["routing_reason"],
                ),
            )

        rows = conn.execute("SELECT routing_status, cluster_id FROM complaints ORDER BY complaint_id ASC").fetchall()
        assert len(rows) == 2
        assert rows[1]["routing_status"] == STATUS_EMERGING_CANDIDATE
        assert rows[1]["cluster_id"] is None


def test_explanation_json_and_text_contain_zero_raw_pii() -> None:
    """Routing explanations derived from masked emails leak zero raw canary secrets."""
    raw_secret_pwd = "UltraSecretPass#991"
    raw_secret_email = "canary.victim@nexora.example"
    raw_secret_phone = "+91-98765-43210"
    raw_body = (
        f"AnyConnect VPN drops from 198.51.100.42:8443. "
        f"Temporary password is {raw_secret_pwd}. "
        f"Contact {raw_secret_email} or {raw_secret_phone}."
    )
    clean_subj, clean_body = clean_subject_and_body("VPN alert", raw_body)
    masked_subj, masked_body, _, _ = mask_email(clean_subj, clean_body)
    _ = format_email_for_embedding(masked_subj, masked_body)

    rules = RuleEngine()
    rule_res = rules.score_email(masked_subj, masked_body)
    router = CompositeRouter(None, None, rules, config=RoutingConfig())
    dec = router.route_from_signals(
        {"IT_ACCESS": 0.10, "NETWORK": 0.80, "APPLICATION": 0.10},
        _make_cluster(dominant_dept="NETWORK", s_scores={"IT_ACCESS": 0.10, "NETWORK": 0.80, "APPLICATION": 0.10}),
        rule_res,
    )

    exp_json = dec.to_explanation_json()
    parsed = json.loads(exp_json)
    assert parsed["gate_stage"] == GATE_5_AUTO_ROUTE
    for canary in (raw_secret_pwd, raw_secret_email, raw_secret_phone, "198.51.100.42"):
        assert canary not in dec.explanation_text
        assert canary not in exp_json
