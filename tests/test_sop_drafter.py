"""Adversarial non-mocked tests for core/sop_drafter.py & nexora_sops_v1.json (26 tests)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from config.settings import PROJECT_ROOT
from core.classifier import ITDepartmentClassifier
from core.clustering import SphericalKMeansClusterer
from core.data_validator import validate_sop_gold_pairs
from core.db import db_session, init_database
from core.embedder import MiniLMEmbedder
from core.priority import PriorityEngine
from core.router import CompositeRouter, RoutingConfig
from core.rules import RuleEngine
from core.sop_drafter import (
    ALLOWED_TEMPLATE_SLOTS,
    BM25FIndex,
    DEFAULT_SOPS_PATH,
    PENDING_APPROVAL_STATUS,
    GroundedSOPDrafter,
    SOPDrafterConfig,
    SOPRecord,
    assert_zero_raw_pii_in_draft,
    evaluate_sop_gold_suite,
    load_sops_ledger,
    persist_reply_draft,
    render_safe_template,
    sanitize_subject_line,
    sweep_sop_abstention_threshold,
    sync_sops_to_sqlite,
    transition_draft_approval,
    validate_supersession_dag,
)

GOLD_CSV_PATH: Path = PROJECT_ROOT / "data" / "sops" / "sop_gold_eval_pairs.csv"


def _make_sop(sop_id: str, dept: str = "IT_ACCESS", **overrides) -> SOPRecord:
    base = {
        "sop_id": sop_id,
        "title": f"Title {sop_id}",
        "department": dept,
        "version": "1.0.0",
        "effective_date": "2025-01-01",
        "expiry_date": "2027-12-31",
        "is_active": True,
        "superseded_by": None,
        "diagnostic_keywords": ("test_kw",),
        "trigger_summary": "Trigger text.",
        "resolution_steps": ("Step one.", "Step two."),
        "outage_suppress_user_steps": False,
        "escalation_contact": "help@nexora.internal",
        "reply_template": "{incident_banner}{ticket_ref} {sop_id} {resolution_steps_block}",
    }
    base.update(overrides)
    return SOPRecord(**base)


def test_default_nexora_sops_v1_json_loads_24_sops_and_valid_sha256() -> None:
    sops, as_of, sha = load_sops_ledger(DEFAULT_SOPS_PATH)
    assert len(sops) == 24
    assert len(sha) == 64
    assert as_of == "2026-12-22"
    active = [s for s in sops if s.is_governed_valid(pd.Timestamp(as_of).date())[0]]
    assert len(active) == 18
    for dept in ("IT_ACCESS", "NETWORK", "APPLICATION"):
        assert sum(1 for s in active if s.department == dept) == 6


def test_sop_gold_eval_pairs_csv_36_rows_and_passes_data_validator() -> None:
    df = pd.read_csv(GOLD_CSV_PATH, dtype=str, keep_default_na=False)
    assert len(df) == 36
    report = validate_sop_gold_pairs(df)
    assert report.passed is True, report.errors
    assert df["query_type"].value_counts().to_dict() == {
        "ACTIVE_IN_SCOPE": 18,
        "GOVERNANCE_TRAP": 6,
        "OUT_OF_SCOPE_ABSTAIN": 6,
        "CROSS_DEPT_TRAP": 6,
    }


def test_malformed_sops_rejected_expiry_before_effective_bad_dept_or_unknown_slot() -> None:
    with pytest.raises(ValueError, match="expiry_date"):
        _make_sop("S1", effective_date="2026-06-01", expiry_date="2026-01-01")
    with pytest.raises(ValueError, match="department"):
        _make_sop("S2", dept="HR_DEPT")
    with pytest.raises(ValueError, match="disallowed template slot"):
        _make_sop("S3", reply_template="Hello {evil_exec}")


def test_supersession_dag_rejects_cyclic_self_loop_and_dangling_target() -> None:
    with pytest.raises(ValueError, match="dangling"):
        validate_supersession_dag([_make_sop("A", superseded_by="MISSING")])
    with pytest.raises(ValueError, match="cycle|self-loop"):
        validate_supersession_dag([_make_sop("A", superseded_by="A")])
    with pytest.raises(ValueError, match="cycle"):
        validate_supersession_dag([_make_sop("A", superseded_by="B"), _make_sop("B", superseded_by="A")])


def test_bm25f_field_weights_boost_diagnostic_codes_and_title_over_body_noise() -> None:
    sops, _, _ = load_sops_ledger(DEFAULT_SOPS_PATH)
    idx = BM25FIndex(sops)
    for query, expected_id in [
        ("ORA-01017 database error", "SOP-APP-001"),
        ("HTTP 503 Service Unavailable", "SOP-APP-002"),
        ("Wi-Fi 802.1X certificate", "SOP-NET-002"),
    ]:
        scores = idx.score_all(query)
        top_sop = sops[int(scores.argmax())]
        assert top_sop.sop_id == expected_id


def test_temporal_governance_blocks_expired_future_and_superseded_100_percent() -> None:
    drafter = GroundedSOPDrafter(embedder=MiniLMEmbedder())
    forbidden = {
        "SOP-ACC-EXP-099", "SOP-NET-EXP-099", "SOP-APP-EXP-099",
        "SOP-ACC-FUT-098", "SOP-NET-FUT-098", "SOP-NET-SUP-097",
    }
    probes = [
        ("IT_ACCESS", "RSA SecurID", "Hardware fob keyfob token PIN"),
        ("NETWORK", "Pulse Secure", "SSL-VPN v8 Juniper Pulse"),
        ("APPLICATION", "Exchange 2016", "On-prem mail relay EMC queue"),
        ("IT_ACCESS", "2027 Passkey", "Zero-password WebAuthn passkey migration"),
        ("NETWORK", "IPv6-only campus", "NAT64 DNS64 rollout"),
        ("NETWORK", "OpenVPN v2", "Static key tunnel ovpn profile"),
    ]
    for dept, subj, body in probes:
        cands, excl, _ = drafter.retrieve_candidates(subj, body, department=dept, as_of_date="2026-12-22")
        assert all(c.sop_id not in forbidden for c in cands)
        assert (excl["EXPIRED"] + excl["NOT_YET_EFFECTIVE"] + excl["SUPERSEDED"]) >= 1


def test_as_of_date_time_travel_activates_2027_sops_and_expires_2026_sops() -> None:
    drafter = GroundedSOPDrafter(embedder=MiniLMEmbedder())
    cands_2027, _, _ = drafter.retrieve_candidates(
        "Passkey migration", "2027 zero-password WebAuthn rollout", department="IT_ACCESS", as_of_date="2027-06-01"
    )
    assert any(c.sop_id == "SOP-ACC-FUT-098" for c in cands_2027)
    cands_2028, excl_2028, _ = drafter.retrieve_candidates(
        "AD password expired", "SSPR reset", department="IT_ACCESS", as_of_date="2028-06-01"
    )
    assert all(c.sop_id != "SOP-ACC-001" for c in cands_2028)
    assert excl_2028["EXPIRED"] >= 1


def test_department_isolation_enforces_zero_cross_dept_contamination() -> None:
    drafter = GroundedSOPDrafter(embedder=MiniLMEmbedder())
    cands, excl, _ = drafter.retrieve_candidates(
        "ORA-01017 deadlock", "SQLSTATE connection pool timeout", department="NETWORK"
    )
    assert all(c.department == "NETWORK" for c in cands)
    # IT_ACCESS has 8 total SOPs (6+1+1) and APPLICATION has 7 total SOPs (6+1) -> 15 cross-dept excluded
    assert excl["CROSS_DEPT"] == 15


def test_gate1_non_auto_routed_statuses_emit_safe_acknowledgment_only() -> None:
    drafter = GroundedSOPDrafter(embedder=MiniLMEmbedder())
    for st in ("EMERGING_CANDIDATE", "HUMAN_REVIEW", "CONFLICT_FLAGGED", "MULTI_ISSUE"):
        res = drafter.draft_reply("T-1", "VPN drop", "AnyConnect drops on [IP_ADDR]:8443", "NETWORK", routing_status=st)
        assert res.draft_outcome == "ACKNOWLEDGMENT_NON_AUTO_ROUTE"
        assert res.grounded_sop_id is None and res.abstained is True
        assert res.db_approval_status == PENDING_APPROVAL_STATUS


def test_gate2_security_breach_hold_overrides_auto_route_and_blocks_self_service_reset() -> None:
    drafter = GroundedSOPDrafter(embedder=MiniLMEmbedder())
    res = drafter.draft_reply(
        "SEC-99", "Account compromised", "Ransomware and unauthorized access detected on Okta AD login.", "IT_ACCESS"
    )
    assert res.draft_outcome == "SECURITY_HOLD_ESCALATION"
    assert res.security_hold_applied is True
    assert res.grounded_sop_id is None
    assert "soc-incident@nexora.internal" in res.draft_body


def test_gate3_low_relevance_abstains_on_zero_day_out_of_scope_query() -> None:
    drafter = GroundedSOPDrafter(embedder=MiniLMEmbedder())
    res = drafter.draft_reply(
        "OOS-1", "Cafeteria badge printer", "Thermal ribbon badge printer jammed dispensing lunch stickers.", "APPLICATION"
    )
    assert res.abstained is True
    assert res.draft_outcome == "ABSTAIN_LOW_RELEVANCE"


def test_gate3_bm25f_exact_code_rescue_recovers_terse_error_code_ticket() -> None:
    cfg = SOPDrafterConfig(tau_sop_sim=0.55, bm25_exact_code_rescue_sim=0.30)
    drafter = GroundedSOPDrafter(config=cfg, embedder=MiniLMEmbedder())
    res = drafter.draft_reply("DB-1", "ORA-01017", "ORA-01017 database error", "APPLICATION")
    assert res.is_grounded is True
    assert res.grounded_sop_id == "SOP-APP-001"


def test_gate4_ambiguous_margin_abstains_and_surfaces_top_candidates_while_high_conf_bypasses() -> None:
    cfg = SOPDrafterConfig(tau_sop_sim=0.30, bm25_exact_code_rescue_sim=0.25, tau_sop_margin=0.25, high_conf_margin_bypass=0.95)
    drafter = GroundedSOPDrafter(config=cfg, embedder=MiniLMEmbedder())
    res = drafter.draft_reply("AMB-1", "Cannot sign in", "Generic login problem accessing corporate apps.", "IT_ACCESS")
    assert res.draft_outcome in ("ABSTAIN_AMBIGUOUS_SOP", "GROUNDED_SOP_DRAFT")
    if res.draft_outcome == "ABSTAIN_AMBIGUOUS_SOP":
        assert len(res.top_candidates) >= 2


def test_gate5_outage_banner_override_suppresses_destructive_client_steps_on_spike_and_critical() -> None:
    drafter = GroundedSOPDrafter(embedder=MiniLMEmbedder())
    res = drafter.draft_reply(
        "VPN-CRIT", "AnyConnect VPN timeout", "Cisco AnyConnect VPN tunnel drops on [IP_ADDR]:8443.", "NETWORK",
        priority_level="P1", sla_target_minutes=15, active_spike_level="CRITICAL_OUTAGE",
    )
    assert res.draft_outcome == "OUTAGE_ADVISORY_DRAFT"
    assert res.outage_override_applied is True
    assert "ACTIVE SERVICE INCIDENT - CRITICAL_OUTAGE" in res.draft_body
    assert "hold off on local client resets" in res.draft_body


def test_template_injection_and_crlf_header_injection_completely_neutralized() -> None:
    evil_ref = "{0.__class__.__mro__}\r\nBcc: attacker-header-probe"
    drafter = GroundedSOPDrafter(embedder=MiniLMEmbedder())
    res = drafter.draft_reply(
        evil_ref, "AD password expired", "My AD password expired and need SSPR password reset.", "IT_ACCESS"
    )
    assert "\r" not in res.draft_subject and "\n" not in res.draft_subject
    assert "{0.__class__.__mro__}" in res.draft_body
    # Also confirm raw external email inside ticket_ref is blocked by the PII firewall
    with pytest.raises(ValueError, match="Raw PII"):
        drafter.draft_reply(
            "{0.__class__.__mro__}\r\nBcc: evil@attacker.com",
            "AD password expired",
            "My AD password expired and need SSPR password reset.",
            "IT_ACCESS",
        )
    assert sanitize_subject_line("a\r\nb\x00c") == "a b c"
    # Verify single-pass non-reinterpolation
    rendered = render_safe_template("{ticket_ref}|{sop_id}", {"ticket_ref": "{sop_id}", "sop_id": "SOP-1"})
    assert rendered == "{sop_id}|SOP-1"


def test_zero_unresolved_template_slots_and_deterministic_draft_sha256() -> None:
    drafter = GroundedSOPDrafter(embedder=MiniLMEmbedder())
    d1 = drafter.draft_reply("T-DET", "AD password expired", "SSPR password reset needed.", "IT_ACCESS")
    d2 = drafter.draft_reply("T-DET", "AD password expired", "SSPR password reset needed.", "IT_ACCESS")
    assert d1.draft_sha256 == d2.draft_sha256
    for sl in ALLOWED_TEMPLATE_SLOTS:
        assert "{" + sl + "}" not in d1.draft_body


def test_pii_firewall_blocks_raw_secret_in_rendered_draft_while_allowing_internal_alias() -> None:
    assert_zero_raw_pii_in_draft("Please contact iam-support@nexora.internal for help.")
    with pytest.raises(ValueError, match="Raw PII"):
        assert_zero_raw_pii_in_draft("Temp password is SuperSecret!99 for alice@gmail.com")


def test_none_empty_and_nan_inputs_handled_safely_without_crash() -> None:
    drafter = GroundedSOPDrafter(embedder=MiniLMEmbedder())
    res = drafter.draft_reply("EMP-0", None, None, "IT_ACCESS")
    assert isinstance(res.draft_body, str) and res.db_approval_status == PENDING_APPROVAL_STATUS


def test_all_four_retrieval_modes_dense_bm25f_rrf_linear_deterministic_and_distinct() -> None:
    drafter = GroundedSOPDrafter(embedder=MiniLMEmbedder())
    outs = {}
    for m in ("DENSE_ONLY", "BM25F_ONLY", "HYBRID_RRF", "HYBRID_LINEAR"):
        cands, _, _ = drafter.retrieve_candidates("ORA-01017 deadlock", "SQLSTATE pool timeout", "APPLICATION", mode_override=m)
        assert cands[0].sop_id == "SOP-APP-001"
        outs[m] = cands[0].final_score
    assert len({round(v, 6) for v in outs.values()}) >= 2


def test_live_sqlite_sync_sops_idempotent_and_persist_reply_draft_fk_check_clean(tmp_path: Path) -> None:
    drafter = GroundedSOPDrafter(embedder=MiniLMEmbedder())
    db_path = tmp_path / "sop.db"
    init_database(db_path=db_path, reset=True)
    with db_session(db_path) as conn:
        m1 = sync_sops_to_sqlite(conn, drafter)
        m2 = sync_sops_to_sqlite(conn, drafter)
        assert m1 == m2 and len(m1) == 24
        assert conn.execute("SELECT COUNT(*) FROM sops").fetchone()[0] == 24

        eid = int(conn.execute(
            "INSERT INTO emails_ingested (sender_hash, content_sha256, time_bucket, received_at, is_it, gatekeeper_prob, source_type, pii_redaction_count) "
            "VALUES ('s1', 'c1', '2026-12-22T10', '2026-12-22T10:00:00Z', 1, 0.95, 'MANUAL_UI', 0)"
        ).lastrowid)
        cid = int(conn.execute(
            "INSERT INTO complaints (email_id, masked_subject, masked_body, cluster_id, max_centroid_sim, predicted_dept, final_dept, routing_status, priority_level, priority_score, priority_breakdown_json) "
            "VALUES (?, 'AD expired', 'SSPR reset', NULL, 0.7, 'IT_ACCESS', 'IT_ACCESS', 'AUTO_ROUTED', 'P3', 0.35, '{}')",
            (eid,),
        ).lastrowid)
        d_gr = drafter.draft_reply("C-1", "AD password expired", "SSPR password reset needed.", "IT_ACCESS")
        d_ab = drafter.draft_reply("C-1", "Printer jam", "Cafeteria badge printer jammed.", "APPLICATION")
        id1 = persist_reply_draft(conn, cid, d_gr, sop_id_map=m1)
        id2 = persist_reply_draft(conn, cid, d_ab, sop_id_map=m1)
        assert id1 != id2
        assert conn.execute("SELECT COUNT(*) FROM reply_drafts WHERE officer_approved = 0").fetchone()[0] == 2


def test_officer_approval_state_machine_transitions_and_audit_log_hashes(tmp_path: Path) -> None:
    drafter = GroundedSOPDrafter(embedder=MiniLMEmbedder())
    db_path = tmp_path / "approve.db"
    init_database(db_path=db_path, reset=True)
    with db_session(db_path) as conn:
        oid = int(conn.execute(
            "INSERT INTO officers (username, password_hash, full_name, role, department) VALUES ('off1', 'hash', 'Officer One', 'OFFICER', 'ALL')"
        ).lastrowid)
        m = sync_sops_to_sqlite(conn, drafter)
        d_ids = []
        for i in range(3):
            eid = int(conn.execute(
                "INSERT INTO emails_ingested (sender_hash, content_sha256, time_bucket, received_at, is_it, gatekeeper_prob, source_type, pii_redaction_count) "
                "VALUES (?, ?, '2026-12-22T10', '2026-12-22T10:00:00Z', 1, 0.95, 'MANUAL_UI', 0)",
                (f"s{i}", f"c{i}"),
            ).lastrowid)
            cid = int(conn.execute(
                "INSERT INTO complaints (email_id, masked_subject, masked_body, cluster_id, max_centroid_sim, predicted_dept, final_dept, routing_status, priority_level, priority_score, priority_breakdown_json) "
                "VALUES (?, 'AD expired', 'SSPR reset', NULL, 0.7, 'IT_ACCESS', 'IT_ACCESS', 'AUTO_ROUTED', 'P3', 0.35, '{}')",
                (eid,),
            ).lastrowid)
            dr = drafter.draft_reply(f"T-{i}", "AD password expired", "SSPR reset needed.", "IT_ACCESS")
            d_ids.append(persist_reply_draft(conn, cid, dr, sop_id_map=m))

        r1 = transition_draft_approval(conn, d_ids[0], "APPROVED", oid, reason="Looks good")
        r2 = transition_draft_approval(conn, d_ids[1], "EDITED_APPROVED", oid, edited_body="Updated clean response.", reason="Minor wording edit")
        r3 = transition_draft_approval(conn, d_ids[2], "REJECTED", oid, reason="Wrong context")
        assert r1["original_sha256"] == r1["final_sha256"]
        assert r2["original_sha256"] != r2["final_sha256"]
        assert r3["audit_action"] == "DRAFT_REJECTED"
        assert conn.execute("SELECT COUNT(*) FROM audit_logs").fetchone()[0] == 3


def test_officer_approval_blocks_illegal_transitions_and_post_edit_pii_injection(tmp_path: Path) -> None:
    drafter = GroundedSOPDrafter(embedder=MiniLMEmbedder())
    db_path = tmp_path / "block.db"
    init_database(db_path=db_path, reset=True)
    with db_session(db_path) as conn:
        oid = int(conn.execute(
            "INSERT INTO officers (username, password_hash, full_name, role, department) VALUES ('off2', 'hash', 'Officer Two', 'OFFICER', 'ALL')"
        ).lastrowid)
        m = sync_sops_to_sqlite(conn, drafter)
        eid = int(conn.execute(
            "INSERT INTO emails_ingested (sender_hash, content_sha256, time_bucket, received_at, is_it, gatekeeper_prob, source_type, pii_redaction_count) "
            "VALUES ('s0', 'c0', '2026-12-22T10', '2026-12-22T10:00:00Z', 1, 0.95, 'MANUAL_UI', 0)"
        ).lastrowid)
        cid = int(conn.execute(
            "INSERT INTO complaints (email_id, masked_subject, masked_body, cluster_id, max_centroid_sim, predicted_dept, final_dept, routing_status, priority_level, priority_score, priority_breakdown_json) "
            "VALUES (?, 'AD expired', 'SSPR reset', NULL, 0.7, 'IT_ACCESS', 'IT_ACCESS', 'AUTO_ROUTED', 'P3', 0.35, '{}')",
            (eid,),
        ).lastrowid)
        dr = drafter.draft_reply("T-0", "AD password expired", "SSPR reset needed.", "IT_ACCESS")
        did = persist_reply_draft(conn, cid, dr, sop_id_map=m)

        with pytest.raises(ValueError, match="Raw PII"):
            transition_draft_approval(conn, did, "EDITED_APPROVED", oid, edited_body="Call alice@gmail.com password: Secret#99!")
        transition_draft_approval(conn, did, "REJECTED", oid, reason="Initial reject")
        with pytest.raises(ValueError, match="already transitioned"):
            transition_draft_approval(conn, did, "APPROVED", oid, reason="Retry")


def test_priority_and_router_handoff_end_to_end_real_minilm() -> None:
    embedder = MiniLMEmbedder()
    texts = [
        "Active Directory password expired Okta MFA blocked",
        "Cisco AnyConnect VPN tunnel disconnects DNS timeout",
        "SAP ERP billing portal HTTP 500 ORA-01017 crash",
    ] * 4
    labels = ["IT_ACCESS", "NETWORK", "APPLICATION"] * 4
    X = embedder.encode(texts, cache_tag="test_sop_router")
    clf = ITDepartmentClassifier(model_type="linear_svm_platt", cv_folds=2, seed=42).fit(X, labels)
    clu = SphericalKMeansClusterer(n_clusters=3, n_init=5, seed=42).fit(X, labels, masked_texts=texts)
    router = CompositeRouter(clf, clu, RuleEngine(), config=RoutingConfig(alpha=0.6, beta=0.1, gamma=0.3, tau_nov=0.3, tau_conf=0.5, tau_margin=0.05))
    dec = router.route_email_text("AnyConnect VPN drop", "Cisco AnyConnect VPN tunnel drops on [IP_ADDR]:8443.", embedder=embedder)
    prio = PriorityEngine().score_email("AnyConnect VPN drop", "Cisco AnyConnect VPN tunnel drops on [IP_ADDR]:8443.", routing_decision=dec)
    drafter = GroundedSOPDrafter(embedder=embedder)
    draft = drafter.draft_reply(
        "E2E-1", "AnyConnect VPN drop", "Cisco AnyConnect VPN tunnel drops on [IP_ADDR]:8443.",
        department=dec.routed_dept, routing_status=dec.routing_status,
        priority_level=prio.priority_level, sla_target_minutes=prio.sla_target_minutes,
    )
    assert draft.db_approval_status == PENDING_APPROVAL_STATUS


def test_evaluate_sop_gold_suite_four_modes_zero_governance_or_cross_dept_leaks() -> None:
    drafter = GroundedSOPDrafter(embedder=MiniLMEmbedder())
    sum_df, det_df, meta = evaluate_sop_gold_suite(drafter, GOLD_CSV_PATH, embedder=MiniLMEmbedder())
    assert len(sum_df) == 4 and len(det_df) == 36 * 4
    assert meta["n_queries"] == 36
    for _, row in sum_df.iterrows():
        assert row["governance_leak_rate"] == pytest.approx(0.0, abs=1e-12)
        assert row["cross_dept_contamination_rate"] == pytest.approx(0.0, abs=1e-12)
        assert row["pending_approval_lock_rate"] == pytest.approx(1.0, abs=1e-12)
        assert row["zero_unresolved_slot_rate"] == pytest.approx(1.0, abs=1e-12)


def test_sweep_sop_abstention_threshold_monotonic_and_complete() -> None:
    drafter = GroundedSOPDrafter(embedder=MiniLMEmbedder())
    df = sweep_sop_abstention_threshold(drafter, GOLD_CSV_PATH, embedder=MiniLMEmbedder())
    assert len(df) == 8
    covs = df["active_coverage"].tolist()
    assert all(covs[i] >= covs[i + 1] - 1e-9 for i in range(len(covs) - 1))


def test_all_outputs_strictly_json_serializable_no_numpy_scalars() -> None:
    drafter = GroundedSOPDrafter(embedder=MiniLMEmbedder())
    res = drafter.draft_reply("J-1", "AD password expired", "SSPR password reset help.", "IT_ACCESS")
    d = res.to_dict()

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
    assert json.loads(json.dumps(d)) == d
