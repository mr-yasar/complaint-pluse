"""Adversarial unit tests for config/rules_v1.json and core/rules.py (Phase 4, Step 4.1)."""

from __future__ import annotations

import copy
import json
from typing import Any

import numpy as np
import pytest

from config.settings import IT_DEPARTMENTS
from core.rules import DEFAULT_RULES_PATH, RuleEngine


def _minimal_config(
    *,
    rules: list[dict[str, Any]] | None = None,
    smoothing_epsilon: float = 0.5,
    subject_boost: float = 1.25,
    max_dept_raw_weight: float = 10.0,
    strong_dept_weight_threshold: float = 1.5,
    schema_version: str = "rules_v1",
) -> dict[str, Any]:
    """Construct a clean minimal RuleEngine configuration dictionary for isolated unit tests."""
    default_rules = [
        {
            "rule_id": "R_ACC_1",
            "department": "IT_ACCESS",
            "tier": "STRONG",
            "weight": 2.0,
            "pattern": r"\bmfa\b",
            "exclude_pattern": None,
            "description": "MFA signal",
        },
        {
            "rule_id": "R_NET_1",
            "department": "NETWORK",
            "tier": "STRONG",
            "weight": 2.0,
            "pattern": r"\bvpn\b",
            "exclude_pattern": r"\bvpn\s+installer\b",
            "description": "VPN signal",
        },
        {
            "rule_id": "R_APP_1",
            "department": "APPLICATION",
            "tier": "MODERATE",
            "weight": 1.0,
            "pattern": r"\bora-\d{4,5}\b",
            "exclude_pattern": None,
            "description": "Oracle SQL signal",
        },
    ]
    return {
        "schema_version": schema_version,
        "version": "test_1.0",
        "smoothing_epsilon": smoothing_epsilon,
        "subject_boost": subject_boost,
        "max_dept_raw_weight": max_dept_raw_weight,
        "strong_dept_weight_threshold": strong_dept_weight_threshold,
        "departments": list(IT_DEPARTMENTS),
        "rules": default_rules if rules is None else rules,
    }


def test_default_rules_v1_json_loads_validates_and_balanced_coverage() -> None:
    """Default config/rules_v1.json validates, balances 12-15 rules/dept, and digests cleanly."""
    assert DEFAULT_RULES_PATH.exists()
    engine = RuleEngine()
    summary = engine.get_rule_catalog_summary()

    assert summary["schema_version"] == "rules_v1"
    assert summary["version"] == "1.0.0"
    assert len(summary["rules_sha256"]) == 64
    int(summary["rules_sha256"], 16)

    assert 36 <= summary["total_rules"] <= 45
    for dept in IT_DEPARTMENTS:
        assert 12 <= summary["counts_by_department"][dept] <= 15


def test_zero_match_returns_exact_uniform_one_third_and_no_dominant_dept() -> None:
    """Neutral non-matching text continuously yields exact 1/3 simplex and no conflict."""
    engine = RuleEngine()
    res = engine.score_email("Weekly note", "Please check the attached note from Tuesday.")

    assert res.has_any_match is False
    assert res.has_strong_signal is False
    assert res.dominant_dept is None
    assert res.strong_depts == ()
    assert res.n_strong_depts == 0
    assert res.is_multi_dept_rule_conflict is False
    assert res.total_raw_weight == 0.0
    assert res.matched_rules == ()
    for dept in IT_DEPARTMENTS:
        assert res.r_scores[dept] == pytest.approx(1.0 / 3.0, abs=1e-12)


def test_exact_dirichlet_smoothing_hand_calculation_and_simplex_sum() -> None:
    """Hand-verify R(d) = (w_d + eps) / (sum_w + 3*eps) on single, subject-boosted, and multi-dept hits."""
    engine = RuleEngine.from_dict(_minimal_config(smoothing_epsilon=0.5, subject_boost=1.25))

    # Case A: Single-dept body hit -> w = (0, 2.0, 0), denom = 3.5
    res_a = engine.score_email("Connection issue", "The vpn dropped twice.")
    assert res_a.raw_weights == {"IT_ACCESS": 0.0, "NETWORK": 2.0, "APPLICATION": 0.0}
    assert res_a.r_scores["NETWORK"] == pytest.approx((2.0 + 0.5) / 3.5, abs=1e-12)
    assert res_a.r_scores["IT_ACCESS"] == pytest.approx(0.5 / 3.5, abs=1e-12)
    assert res_a.r_scores["APPLICATION"] == pytest.approx(0.5 / 3.5, abs=1e-12)
    assert sum(res_a.r_scores.values()) == pytest.approx(1.0, abs=1e-12)

    # Case B: Subject-boosted hit (weight=2.0 * 1.25 = 2.5) + Application body hit (1.0)
    # w = (2.5, 0, 1.0), sum_w = 3.5, denom = 5.0
    res_b = engine.score_email("MFA prompt stuck", "Saw ORA-01017 after retry.")
    assert res_b.raw_weights == {"IT_ACCESS": 2.5, "NETWORK": 0.0, "APPLICATION": 1.0}
    assert res_b.r_scores["IT_ACCESS"] == pytest.approx((2.5 + 0.5) / 5.0, abs=1e-12)
    assert res_b.r_scores["NETWORK"] == pytest.approx(0.5 / 5.0, abs=1e-12)
    assert res_b.r_scores["APPLICATION"] == pytest.approx((1.0 + 0.5) / 5.0, abs=1e-12)
    assert sum(res_b.r_scores.values()) == pytest.approx(1.0, abs=1e-12)


def test_per_rule_deduplication_prevents_keyword_repetition_hijack() -> None:
    """Repeating the same keyword many times must match once per rule_id."""
    engine = RuleEngine()
    res_once = engine.score_email("Help needed", "My vpn keeps dropping today.")
    res_spam = engine.score_email("Help needed", "vpn vpn vpn vpn vpn vpn vpn vpn")

    assert res_once.raw_weights["NETWORK"] == pytest.approx(res_spam.raw_weights["NETWORK"], abs=1e-12)
    assert res_once.r_scores["NETWORK"] == pytest.approx(res_spam.r_scores["NETWORK"], abs=1e-12)


def test_subject_boost_applied_once_when_in_both_subject_and_body() -> None:
    """Matching in both subject and body sets matched_field='both' and counts once boosted."""
    engine = RuleEngine.from_dict(_minimal_config(smoothing_epsilon=0.5, subject_boost=1.25))
    res = engine.score_email("VPN down", "My VPN dropped again.")

    assert len(res.matched_rules) == 1
    hit = res.matched_rules[0]
    assert hit.rule_id == "R_NET_1"
    assert hit.matched_field == "both"
    assert hit.effective_weight == pytest.approx(2.0 * 1.25, abs=1e-12)
    assert res.raw_weights["NETWORK"] == pytest.approx(2.5, abs=1e-12)


def test_max_dept_raw_weight_cap_enforced() -> None:
    """Firing many rules within one department respects max_dept_raw_weight ceiling."""
    many_acc_rules = [
        {
            "rule_id": f"ACC_CAP_{i}",
            "department": "IT_ACCESS",
            "tier": "STRONG",
            "weight": 2.0,
            "pattern": rf"\btok{i}\b",
            "exclude_pattern": None,
            "description": f"Token {i}",
        }
        for i in range(6)
    ]
    engine = RuleEngine.from_dict(
        _minimal_config(rules=many_acc_rules, max_dept_raw_weight=5.0)
    )
    res = engine.score_email("Urgent", "tok0 tok1 tok2 tok3 tok4 tok5")

    assert res.raw_weights["IT_ACCESS"] == pytest.approx(5.0, abs=1e-12)
    assert res.total_raw_weight == pytest.approx(5.0, abs=1e-12)


def test_exclude_pattern_suppresses_false_positive_match() -> None:
    """Rule exclude_pattern blocks firing when an excluding context phrase is present."""
    engine = RuleEngine.from_dict(_minimal_config())
    suppressed = engine.score_email("Install error", "The vpn installer crashed mid-setup.")
    assert suppressed.has_any_match is False
    assert suppressed.raw_weights["NETWORK"] == 0.0

    # Also test production config rule exclusions (e.g. sql login vs IT_ACCESS login rule)
    prod_engine = RuleEngine()
    db_only = prod_engine.score_email("DB alert", "ORA-01017 database login failed during batch.")
    assert db_only.dominant_dept == "APPLICATION"
    assert all(m.rule_id != "ACC_06_LOGIN_AUTH_FAILURE" for m in db_only.matched_rules)


def test_three_clean_department_cases_with_masked_diagnostic_tokens() -> None:
    """Verify clean IT_ACCESS, NETWORK ([IP_ADDR]:8443), and APPLICATION masked emails."""
    engine = RuleEngine()

    acc = engine.score_email(
        "Login failure",
        "AD password is expired and Okta MFA push failed for [EMAIL].",
    )
    assert acc.dominant_dept == "IT_ACCESS"
    assert acc.has_strong_signal is True
    assert acc.is_multi_dept_rule_conflict is False

    net = engine.score_email(
        "Tunnel instability",
        "AnyConnect VPN drops on [IP_ADDR]:8443 with high latency every ten minutes.",
    )
    assert net.dominant_dept == "NETWORK"
    assert net.has_strong_signal is True
    assert net.is_multi_dept_rule_conflict is False
    assert any(m.rule_id == "NET_10_IP_PORT_DIAGNOSTIC" for m in net.matched_rules)

    app = engine.score_email(
        "Billing crash",
        "SAP ERP billing portal throws ORA-01017 and HTTP 503 after submit.",
    )
    assert app.dominant_dept == "APPLICATION"
    assert app.has_strong_signal is True
    assert app.is_multi_dept_rule_conflict is False


def test_multi_issue_email_triggers_multi_dept_rule_conflict() -> None:
    """Simultaneous strong faults across departments trigger multi-dept rule conflict."""
    engine = RuleEngine()
    res = engine.score_email(
        "Blocked on everything",
        "Locked out of Active Directory MFA after Cisco AnyConnect VPN dropped and Jira throws HTTP 500.",
    )

    assert res.n_strong_depts >= 2
    assert res.is_multi_dept_rule_conflict is True
    assert "IT_ACCESS" in res.strong_depts
    assert "NETWORK" in res.strong_depts
    assert "APPLICATION" in res.strong_depts
    assert res.r_scores[res.dominant_dept or "IT_ACCESS"] < 0.70


def test_pii_placeholders_alone_never_trigger_department_rules() -> None:
    """Bare masked PII tokens without diagnostic ports or IT fault words yield zero matches."""
    engine = RuleEngine()
    res = engine.score_email(
        "[EMAIL] [EMP_ID]",
        "[EMAIL] [PASSWORD] [AUTH_TOKEN] [EMP_ID] [PHONE] [IP_ADDR]",
    )

    assert res.has_any_match is False
    assert res.matched_rules == ()
    for dept in IT_DEPARTMENTS:
        assert res.r_scores[dept] == pytest.approx(1.0 / 3.0, abs=1e-12)


def test_none_empty_and_nan_inputs_safe_without_crash() -> None:
    """None, blank whitespace, and float/pandas NaN values degrade safely to uniform 1/3."""
    engine = RuleEngine()
    for subj, body in ((None, None), ("", "   "), (float("nan"), float("nan"))):
        res = engine.score_email(subj, body)
        assert res.has_any_match is False
        assert res.total_raw_weight == 0.0
        for dept in IT_DEPARTMENTS:
            assert res.r_scores[dept] == pytest.approx(1.0 / 3.0, abs=1e-12)


def test_score_matrix_matches_score_email_row_for_row_and_canonical_order() -> None:
    """score_matrix returns (N, 3) float64 matrix matching score_email column-for-column."""
    engine = RuleEngine()
    subjects = [
        "Password reset needed",
        "Office Wi-Fi down",
        "SAP ERP crash",
        "General memo",
    ]
    bodies = [
        "Account is locked out after MFA failure.",
        "Packet loss and DNS timeout on floor three.",
        "Throws HTTP 500 Internal Server Error and ORA-00942.",
        "Please bring printed flyers to room B.",
    ]

    mat = engine.score_matrix(subjects, bodies)
    assert mat.shape == (4, 3)
    assert mat.dtype == np.float64
    assert np.allclose(mat.sum(axis=1), 1.0, atol=1e-12)

    single_results = [engine.score_email(s, b) for s, b in zip(subjects, bodies)]
    for row_idx, res in enumerate(single_results):
        for col_idx, dept in enumerate(IT_DEPARTMENTS):
            assert mat[row_idx, col_idx] == pytest.approx(res.r_scores[dept], abs=1e-12)

    with pytest.raises(ValueError, match="Length mismatch"):
        engine.score_matrix(["only one"], ["one", "two"])


def test_malformed_configs_rejected_with_value_error() -> None:
    """Every invalid schema field, regex error, duplicate ID, or bad weight raises ValueError."""
    base = _minimal_config()

    # Bad schema version
    bad_schema = copy.deepcopy(base)
    bad_schema["schema_version"] = "rules_v999"
    with pytest.raises(ValueError, match="schema_version"):
        RuleEngine.from_dict(bad_schema)

    # Non-positive smoothing_epsilon
    bad_eps = copy.deepcopy(base)
    bad_eps["smoothing_epsilon"] = 0.0
    with pytest.raises(ValueError, match="smoothing_epsilon"):
        RuleEngine.from_dict(bad_eps)

    # Duplicate rule_id
    dup_id = copy.deepcopy(base)
    dup_id["rules"].append(copy.deepcopy(dup_id["rules"][0]))
    with pytest.raises(ValueError, match="Duplicate rule_id"):
        RuleEngine.from_dict(dup_id)

    # Disallowed department (NON_IT)
    bad_dept = copy.deepcopy(base)
    bad_dept["rules"][0]["department"] = "NON_IT"
    with pytest.raises(ValueError, match="invalid department"):
        RuleEngine.from_dict(bad_dept)

    # Invalid regex pattern
    bad_regex = copy.deepcopy(base)
    bad_regex["rules"][0]["pattern"] = r"[unclosed"
    with pytest.raises(ValueError, match="Invalid regex pattern"):
        RuleEngine.from_dict(bad_regex)

    # Non-positive rule weight
    bad_weight = copy.deepcopy(base)
    bad_weight["rules"][0]["weight"] = -1.5
    with pytest.raises(ValueError, match="weight"):
        RuleEngine.from_dict(bad_weight)


def test_deterministic_ordering_and_json_serializable_audit_dict() -> None:
    """Repeated scoring calls are bit-identical and audit dicts serialize cleanly to JSON."""
    engine = RuleEngine()
    subj = "Urgent VPN and Okta issue"
    body = "AnyConnect VPN timed out and Okta MFA push failed while SAP threw HTTP 502."

    r1 = engine.score_email(subj, body)
    r2 = engine.score_email(subj, body)
    assert r1 == r2

    weights = [m.effective_weight for m in r1.matched_rules]
    assert weights == sorted(weights, reverse=True)
    for m in r1.matched_rules:
        assert len(m.matched_excerpt) <= 60

    serialized = json.dumps(r1.to_audit_dict(), sort_keys=True)
    parsed = json.loads(serialized)
    assert parsed["rules_version"] == "1.0.0"
    assert parsed["r_scores"] == r1.r_scores
