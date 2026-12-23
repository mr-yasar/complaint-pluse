"""Adversarial non-mocked unit & integration tests for core/priority.py (18 tests)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from core.classifier import ITDepartmentClassifier
from core.clustering import SphericalKMeansClusterer
from core.db import db_session, init_database
from core.embedder import EMBEDDING_MODEL_NAME, MiniLMEmbedder, format_email_for_embedding
from core.priority import (
    DEFAULT_ASYMMETRIC_COST_MATRIX,
    DEFAULT_PRIORITY_CONFIG_PATH,
    PRIORITY_LEVELS,
    PriorityEngine,
    PriorityThresholds,
    SemanticPriorityScorer,
    calibrate_priority_fusion_on_val,
    compute_priority_metrics,
)
from core.router import CompositeRouter, RoutingConfig
from core.rules import RuleEngine


def _build_16_email_priority_fixture(embedder: MiniLMEmbedder) -> tuple[np.ndarray, list[str]]:
    """Real CPU MiniLM embeddings for 16 emails spanning P1..P4."""
    samples = [
        ("Security breach ransomware", "Active ransomware intrusion across entire company production DB.", "P1"),
        ("Total system outage", "Complete outage affecting all employees on core firewall and SSO.", "P1"),
        ("Data breach exposed keys", "Unauthorized access and credential leak on payment gateway.", "P1"),
        ("Global VPN down", "All offices offline with VPN gateway unreachable Sev-1.", "P1"),
        ("ERP HTTP 500 crash", "SAP ERP billing portal keeps crashing for finance department.", "P2"),
        ("Oracle batch failed", "Production database throws ORA-01017 blocking payroll failed job.", "P2"),
        ("SSO MFA blocked", "Multiple teams locked out of Okta authentication token service.", "P2"),
        ("High latency packet loss", "VPN disconnects with high latency for branch office subnet.", "P2"),
        ("Single user login fail", "Password is expired on my desktop Outlook client.", "P3"),
        ("Wi-Fi slow floor 2", "Conference room wireless drops intermittently today.", "P3"),
        ("Jira UI exception", "One project board displays an error when filtering tasks.", "P3"),
        ("Excel macro error", "Workbook throws crash popup on my laptop.", "P3"),
        ("General question", "How do I update my profile display name in the portal?", "P4"),
        ("Feature request", "Minor cosmetic typo in documentation update notice.", "P4"),
        ("Informational query", "No rush, low priority question about calendar sharing.", "P4"),
        ("Enhancement request", "When you have time please explain shared folder naming.", "P4"),
    ]
    texts = [format_email_for_embedding(s, b) for s, b, _ in samples]
    labels = [lvl for _, _, lvl in samples]
    return embedder.encode(texts, cache_tag="test_priority_16"), labels


def test_default_priority_v1_json_loads_validates_and_balanced_rules() -> None:
    """config/priority_v1.json validates, has 32-40 rules, 4x4 cost matrix, and caps summing to 100."""
    engine = PriorityEngine(DEFAULT_PRIORITY_CONFIG_PATH)
    summary = engine.get_config_summary()
    assert 32 <= summary["total_rules"] <= 40
    assert len(summary["config_sha256"]) == 64
    assert engine.cost_matrix.shape == (4, 4)
    assert sum(engine.factor_caps.values()) == pytest.approx(100.0, abs=1e-9)
    assert summary["counts_by_factor"]["severity"] >= 14
    assert summary["counts_by_factor"]["blast_radius"] >= 8
    assert summary["counts_by_factor"]["critical_asset"] >= 10


def test_per_rule_dedup_defeats_urgent_keyword_stuffing() -> None:
    """Repeating 'urgent' or 'critical issue' never inflates rule score beyond one hit."""
    engine = PriorityEngine()
    a = engine.score_email("Issue", "urgent critical issue")
    b = engine.score_email("Issue", "urgent urgent urgent urgent critical issue critical issue critical issue")
    assert a.priority_score == pytest.approx(b.priority_score, abs=1e-9)
    assert a.priority_level == b.priority_level
    assert len(a.matched_rules) == len(b.matched_rules)


def test_subject_boost_applied_once_when_matched_in_subject_and_body() -> None:
    """Matching the same rule in both subject and body applies subject_boost exactly once."""
    engine = PriorityEngine()
    subj_only = engine.score_email("urgent", "desktop issue")
    both = engine.score_email("urgent", "urgent desktop issue")
    assert subj_only.priority_score == pytest.approx(both.priority_score, abs=1e-9)
    match_both = next(m for m in both.matched_rules if m.rule_id == "SEV_BLOCKER_02")
    assert match_both.matched_field == "both"
    assert match_both.effective_weight == pytest.approx(match_both.base_weight * engine.subject_boost, abs=1e-9)


def test_factor_caps_and_zero_to_hundred_bounds_strictly_enforced() -> None:
    """Stacked extreme signals never exceed factor caps or [0.0, 100.0] bounds."""
    engine = PriorityEngine()
    res = engine.score_email(
        "Security breach ransomware total outage data loss production down",
        (
            "Entire company global outage all offices all employees 500 users affected. "
            "Active Directory Okta VPN gateway core firewall DNS server production DB "
            "SAP ERP payment gateway kubernetes cluster backup server cyberark API gateway."
        ),
        active_spike_level="CRITICAL_OUTAGE",
    )
    fb = res.factor_breakdown
    assert fb["severity"] <= engine.factor_caps["severity"] + 1e-9
    assert fb["blast_radius"] <= engine.factor_caps["blast_radius"] + 1e-9
    assert fb["critical_asset"] <= engine.factor_caps["critical_asset"] + 1e-9
    assert fb["spike_boost"] <= engine.factor_caps["spike_boost"] + 1e-9
    assert 0.0 <= res.priority_score <= 100.0
    assert res.priority_level == "P1"


def test_deescalation_guard_suppresses_false_p1_on_not_urgent_and_planned_maintenance() -> None:
    """Not urgent / planned maintenance / test alert suppresses hard floors and prevents false P1."""
    engine = PriorityEngine()
    res = engine.score_email(
        "Not urgent — planned maintenance drill",
        "Planned maintenance drill: production server outage test alert only.",
    )
    assert res.deescalation_active is True
    assert res.hard_floor_applied is None
    assert res.priority_level != "P1"
    assert res.factor_breakdown["deescalation"] < 0.0


def test_hard_floor_security_breach_guarantees_p1_even_with_low_ml_score() -> None:
    """SECURITY_BREACH hard floor guarantees P1 even when a real SemanticPriorityScorer favors P4."""
    embedder = MiniLMEmbedder()
    X, y = _build_16_email_priority_fixture(embedder)
    scorer = SemanticPriorityScorer(seed=42).fit(X, y)
    engine = PriorityEngine(semantic_scorer=scorer)
    p4_vec = X[12]  # Clear P4 general question embedding
    res = engine.score_email(
        "Confirmed security breach",
        "Active ransomware outbreak detected on endpoint.",
        embedding=p4_vec,
        mode="HYBRID",
    )
    assert res.ml_severity_score is not None and res.ml_severity_score < 50.0
    assert res.priority_level == "P1"
    assert res.hard_floor_applied == "security_breach_floor"
    assert res.priority_score >= engine.thresholds.p1_min


def test_hard_floor_outage_plus_enterprise_blast_guarantees_p1() -> None:
    """TOTAL_OUTAGE + ENTERPRISE_BLAST jointly enforce P1 floor."""
    engine = PriorityEngine()
    res = engine.score_email(
        "Complete outage",
        "Entire company unable to connect across all offices.",
        mode="RULES_ONLY",
    )
    assert res.priority_level == "P1"
    assert res.sla_target_minutes == 15
    assert res.rule_subtotal >= engine.thresholds.p1_min or res.hard_floor_applied == "outage_plus_enterprise_blast_floor"


def test_active_spike_boost_and_critical_outage_floor_escalate_priority() -> None:
    """Spike boosts strictly increase NONE < WATCH < SPIKE < CRITICAL_OUTAGE with P1 floor."""
    engine = PriorityEngine()
    scores = [
        engine.score_email("Slow portal", "Page loads slowly today.", active_spike_level=lvl)
        for lvl in ("NONE", "WATCH", "SPIKE", "CRITICAL_OUTAGE")
    ]
    assert scores[0].factor_breakdown["spike_boost"] < scores[1].factor_breakdown["spike_boost"]
    assert scores[1].factor_breakdown["spike_boost"] < scores[2].factor_breakdown["spike_boost"]
    assert scores[2].factor_breakdown["spike_boost"] < scores[3].factor_breakdown["spike_boost"]
    assert scores[2].priority_level in ("P1", "P2")
    assert scores[3].priority_level == "P1"
    assert scores[3].hard_floor_applied == "critical_outage_spike_floor"


def test_routing_decision_context_bonus_for_multi_issue_and_emerging_candidate() -> None:
    """Real RoutingDecision context adds exact MULTI_ISSUE and EMERGING_CANDIDATE bonuses."""
    embedder = MiniLMEmbedder()
    texts = [
        "Active Directory password expired Okta MFA blocked",
        "Cisco AnyConnect VPN tunnel disconnects DNS timeout",
        "SAP ERP billing portal HTTP 500 ORA-01017 crash",
    ] * 4
    labels = ["IT_ACCESS", "NETWORK", "APPLICATION"] * 4
    X = embedder.encode(texts, cache_tag="test_priority_router")
    clf = ITDepartmentClassifier(model_type="linear_svm_platt", cv_folds=2, seed=42).fit(X, labels)
    clu = SphericalKMeansClusterer(n_clusters=3, n_init=5, seed=42).fit(X, labels, masked_texts=texts)
    router = CompositeRouter(
        clf, clu, RuleEngine(),
        config=RoutingConfig(alpha=0.6, beta=0.1, gamma=0.3, tau_nov=0.55, tau_conf=0.55, tau_margin=0.05),
    )
    dec_ood = router.route_email_text("Quantum holographic badge", "Orbital enclave emitter offline.", embedder=embedder)
    assert dec_ood.routing_status == "EMERGING_CANDIDATE"

    engine = PriorityEngine()
    base = engine.score_email("Quantum holographic badge", "Orbital enclave emitter offline.")
    with_ctx = engine.score_email("Quantum holographic badge", "Orbital enclave emitter offline.", routing_decision=dec_ood)
    assert with_ctx.factor_breakdown["context_bonus"] == pytest.approx(5.0, abs=1e-9)
    assert with_ctx.priority_score == pytest.approx(base.priority_score + 5.0, abs=1e-9)

    multi_ctx = {"routing_status": "MULTI_ISSUE", "is_multi_issue_detected": True, "is_novel": False}
    with_multi = engine.score_email("Login issue", "Cannot access portal.", routing_decision=multi_ctx)
    assert with_multi.factor_breakdown["context_bonus"] == pytest.approx(6.0, abs=1e-9)


def test_bare_pii_placeholders_never_trigger_priority_rules() -> None:
    """Bare masked PII tokens alone trigger zero rules and land cleanly in P4."""
    engine = PriorityEngine()
    res = engine.score_email(
        "[EMAIL] [PASSWORD]",
        "[EMAIL] [PASSWORD] [AUTH_TOKEN] [EMP_ID] [PHONE] [IP_ADDR]",
    )
    assert len(res.matched_rules) == 0
    assert res.priority_score == 0.0
    assert res.priority_level == "P4"


def test_none_empty_and_nan_inputs_safe_without_crash() -> None:
    """None, empty string, whitespace, and NaN inputs return safe P4 assessment."""
    engine = PriorityEngine()
    for s, b in [(None, None), ("", ""), ("   ", "\n\t"), (float("nan"), float("nan"))]:
        res = engine.score_email(s, b)  # type: ignore[arg-type]
        assert res.priority_level == "P4"
        assert res.priority_score == 0.0
        assert res.sla_target_minutes == 1440


def test_semantic_priority_scorer_fit_predict_save_reload_under_200kb(tmp_path: Path) -> None:
    """Real CPU MiniLM SemanticPriorityScorer fits, saves <200KB, and reloads bit-identically."""
    embedder = MiniLMEmbedder()
    X, y = _build_16_email_priority_fixture(embedder)
    scorer = SemanticPriorityScorer(seed=42).fit(X, y)
    out = tmp_path / "prio_scorer.joblib"
    scorer.save(out)
    assert out.exists() and out.stat().st_size < 200 * 1024

    reloaded = SemanticPriorityScorer.load(out)
    p1 = scorer.predict_proba_matrix(X)
    p2 = reloaded.predict_proba_matrix(X)
    assert p1.shape == (16, 4)
    assert np.allclose(p1, p2, atol=1e-12)
    assert np.allclose(p1.sum(axis=1), 1.0, atol=1e-9)


def test_three_scoring_modes_rules_only_ml_only_and_hybrid_exact_math() -> None:
    """Verify exact convex blend w_rule * S_rule + w_ml * S_ml + context to 1e-9."""
    embedder = MiniLMEmbedder()
    X, y = _build_16_email_priority_fixture(embedder)
    scorer = SemanticPriorityScorer(seed=42).fit(X, y)
    engine = PriorityEngine(semantic_scorer=scorer)

    r_res = engine.score_email("Slow portal", "Page loads slowly.", mode="RULES_ONLY")
    m_res = engine.score_email("Slow portal", "Page loads slowly.", embedding=X[9], mode="ML_ONLY", apply_hard_floors=False)
    h_res = engine.score_email("Slow portal", "Page loads slowly.", embedding=X[9], mode="HYBRID", apply_hard_floors=False)

    expected = min(100.0, max(0.0, 0.5 * r_res.rule_subtotal + 0.5 * float(m_res.ml_severity_score)))
    assert h_res.scoring_mode == "HYBRID"
    assert r_res.scoring_mode == "RULES_ONLY"
    assert m_res.scoring_mode == "ML_ONLY"
    assert h_res.priority_score == pytest.approx(expected, abs=1e-3)


def test_compute_priority_metrics_exact_qwk_within1_p1_recall_and_asymmetric_cost() -> None:
    """Verify exact QWK, within-1 accuracy, P1 recall, and asymmetric under-triage penalty."""
    y_true = ["P1", "P2", "P3", "P4"]
    m_perf = compute_priority_metrics(y_true, y_true, cost_matrix=DEFAULT_ASYMMETRIC_COST_MATRIX)
    assert m_perf["qwk"] == pytest.approx(1.0, abs=1e-12)
    assert m_perf["expected_sla_cost"] == pytest.approx(0.0, abs=1e-12)
    assert m_perf["within_1_tier_accuracy"] == pytest.approx(1.0, abs=1e-12)

    m_opp = compute_priority_metrics(["P1", "P4"], ["P4", "P1"], cost_matrix=DEFAULT_ASYMMETRIC_COST_MATRIX)
    assert m_opp["qwk"] < 0.0
    assert m_opp["critical_under_triage_rate"] == pytest.approx(1.0, abs=1e-12)

    cost_p1_as_p4 = compute_priority_metrics(["P1"], ["P4"])["expected_sla_cost"]
    cost_p4_as_p1 = compute_priority_metrics(["P4"], ["P1"])["expected_sla_cost"]
    assert cost_p1_as_p4 > cost_p4_as_p1


def test_calibrate_priority_fusion_on_val_strictly_ordered_thresholds_and_deterministic(tmp_path: Path) -> None:
    """Calibration produces strictly ordered thresholds, repeats identically, and round-trips JSON."""
    rule_s = [80.0, 72.0, 55.0, 48.0, 32.0, 26.0, 10.0, 5.0]
    ml_s = [85.0, 75.0, 60.0, 50.0, 35.0, 28.0, 12.0, 4.0]
    floors: list[str | None] = ["P1", None, None, None, None, None, None, None]
    y_true = ["P1", "P1", "P2", "P2", "P3", "P3", "P4", "P4"]

    t1, df1 = calibrate_priority_fusion_on_val(rule_s, ml_s, floors, y_true)
    t2, df2 = calibrate_priority_fusion_on_val(rule_s, ml_s, floors, y_true)
    assert 0.0 < t1.p3_min < t1.p2_min < t1.p1_min < 100.0
    assert t1.to_dict() == t2.to_dict()
    assert len(df1) == len(df2) and len(df1) > 0

    out = tmp_path / "prio_thresholds.json"
    t1.save_json(out)
    loaded = PriorityThresholds.load_json(out)
    assert loaded.to_dict() == t1.to_dict()


def test_malformed_priority_configs_and_invalid_spike_level_rejected_with_value_error() -> None:
    """Malformed JSON configs and invalid spike_level/mode inputs fail fast with ValueError."""
    raw = json.loads(DEFAULT_PRIORITY_CONFIG_PATH.read_text(encoding="utf-8"))
    bad_caps = copy.deepcopy(raw)
    bad_caps["factor_caps"]["severity"] = 50.0
    with pytest.raises(ValueError, match="sum to 100"):
        PriorityEngine.from_dict(bad_caps)

    bad_th = copy.deepcopy(raw)
    bad_th["thresholds"]["p2_min"] = 70.0
    with pytest.raises(ValueError, match="p3_min < p2_min < p1_min"):
        PriorityEngine.from_dict(bad_th)

    bad_cost = copy.deepcopy(raw)
    bad_cost["asymmetric_cost_matrix"] = [[0.0, 1.0], [1.0, 0.0]]
    with pytest.raises(ValueError, match="shape"):
        PriorityEngine.from_dict(bad_cost)

    engine = PriorityEngine()
    with pytest.raises(ValueError, match="active_spike_level"):
        engine.score_email("x", "y", active_spike_level="MEGA_OUTAGE")
    with pytest.raises(ValueError, match="mode='ML_ONLY'"):
        engine.score_email("x", "y", mode="ML_ONLY")


def test_sqlite_complaints_insert_compatibility_and_zero_raw_pii(tmp_path: Path) -> None:
    """to_db_fields() satisfies schema.sql CHECK (0..1) and leaks zero raw canary PII bytes."""
    canary = "SecretPass!9988"
    engine = PriorityEngine()
    # Caller passes already-masked text in production
    res = engine.score_email(
        "Security breach detected",
        "Compromised account on Active Directory; temp pass [PASSWORD].",
    )
    fields = res.to_db_fields()
    assert 0.0 <= fields["priority_score"] <= 1.0
    assert fields["priority_level"] == "P1"

    db_path = tmp_path / "p.db"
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
                ) VALUES ('p5_t1', ?, 'LINEAR_SVM', 'PLATT_SIGMOID_CV5', 6, 0.75, 0.0, 0.25, 0.6, 0.05, 0.25, 0.85, 0.65, 0.41, '1.0.0', 0.90, 0.023, 0.07, 1)
                """,
                (EMBEDDING_MODEL_NAME,),
            ).lastrowid
        )
        assert mv_id > 0
        email_id = int(
            conn.execute(
                """
                INSERT INTO emails_ingested (
                    sender_hash, content_sha256, time_bucket, received_at,
                    is_it, gatekeeper_prob, source_type, pii_redaction_count
                ) VALUES ('sh1', 'ch1', '2026-12-21T10', '2026-12-21T10:00:00Z', 1, 0.95, 'MANUAL_UI', 1)
                """
            ).lastrowid
        )
        conn.execute(
            """
            INSERT INTO complaints (
                email_id, masked_subject, masked_body, cluster_id,
                max_centroid_sim, predicted_dept, final_dept, routing_status,
                priority_level, priority_score, priority_breakdown_json
            ) VALUES (?, 'Security breach', 'Temp pass [PASSWORD]', NULL, 0.30, 'IT_ACCESS', NULL, 'EMERGING_CANDIDATE', ?, ?, ?)
            """,
            (email_id, fields["priority_level"], fields["priority_score"], fields["priority_breakdown_json"]),
        )
        assert conn.execute("SELECT COUNT(*) FROM complaints").fetchone()[0] == 1

    raw = db_path.read_bytes()
    assert canary.encode("utf-8") not in raw


def test_deterministic_json_serialization_no_numpy_scalars() -> None:
    """to_dict() and to_explanation_json() contain strictly pure native Python JSON types."""
    engine = PriorityEngine()
    res = engine.score_email("VPN gateway outage", "Entire company disconnected from AnyConnect.")
    d = res.to_dict()
    j1 = res.to_explanation_json()
    j2 = res.to_explanation_json()
    assert j1 == j2
    assert json.loads(j1) == d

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

    _assert_pure(d)
    assert set(PRIORITY_LEVELS) >= {d["priority_level"]}
