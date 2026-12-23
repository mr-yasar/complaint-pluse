"""Adversarial non-mocked unit & SQLite integration tests for core/summarizer.py (22 tests)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from core.cleaner import clean_subject_and_body
from core.db import db_session, init_database
from core.embedder import EMBEDDING_MODEL_NAME, MiniLMEmbedder
from core.pii_masker import mask_email
from core.summarizer import (
    LexRankSummarizer,
    SentenceUnit,
    SummarizerConfig,
    benchmark_summarization_methods,
    compute_composite_sentence_relevance,
    compute_email_balanced_centroid,
    compute_personalized_lexrank,
    extract_candidate_sentences,
    extract_diagnostic_tokens,
    is_boilerplate_sentence,
    select_submodular_mmr_sentences,
    split_it_safe_sentences,
    summarize_cluster_from_sqlite,
)


def _vpn_burst_emails() -> list[dict[str, str]]:
    return [
        {"email_id": "e1", "masked_subject": "VPN outage", "masked_body": "Hi team. Cisco AnyConnect VPN gateway disconnects every 5 minutes on [IP_ADDR]:8443. Thanks."},
        {"email_id": "e2", "masked_subject": "VPN drops", "masked_body": "Cisco AnyConnect VPN gateway disconnects every 5 minutes on [IP_ADDR]:8443. DNS lookup throws ERR-4012."},
        {"email_id": "e3", "masked_subject": "VPN tunnel", "masked_body": "Cisco AnyConnect VPN gateway disconnects every 5 minutes. Client build v10.0.19045.1 crashes with vpn.log error."},
        {"email_id": "e4", "masked_subject": "Network fail", "masked_body": "Branch office cannot reach internal ERP portal because VPN gateway certificate expired."},
        {"email_id": "e5", "masked_subject": "Remote access", "masked_body": "Over 120 remote employees are blocked from billing portal due to AnyConnect timeout."},
        {"email_id": "e6", "masked_subject": "VPN error", "masked_body": "Cisco AnyConnect VPN gateway disconnects every 5 minutes. Incident INC-44210 opened for firewall team."},
        {"email_id": "e7", "masked_subject": "AnyConnect down", "masked_body": "TLS handshake fails with TLS-5040 on remote concentrator after last night patch."},
        {"email_id": "e8", "masked_subject": "Connectivity", "masked_body": "Cisco AnyConnect VPN gateway disconnects every 5 minutes. Best regards."},
    ]


def test_summarizer_config_validation_and_atomic_json_roundtrip(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="max_sentences"):
        SummarizerConfig(max_sentences=0)
    with pytest.raises(ValueError, match="damping"):
        SummarizerConfig(damping=1.0)
    with pytest.raises(ValueError, match="mmr_lambda"):
        SummarizerConfig(mmr_lambda=0.0)
    with pytest.raises(ValueError, match="dedup_cos_threshold"):
        SummarizerConfig(dedup_cos_threshold=1.5)

    cfg = SummarizerConfig(max_sentences=4, max_summary_chars=500, mmr_lambda=0.7)
    p = tmp_path / "sum_cfg.json"
    cfg.save_json(p)
    assert SummarizerConfig.load_json(p).to_dict() == cfg.to_dict()


def test_it_safe_splitter_preserves_versions_ports_files_abbreviations_and_exact_offsets() -> None:
    text = (
        "Client v10.0.19045.1 hit HTTP 500.12 on [IP_ADDR]:8443 using outlook.pst, e.g. Node.js API at api.nexora.internal. "
        "ORA-01017 then fired."
    )
    units = split_it_safe_sentences(text, email_id="m1", email_order=0, source_field="body")
    assert len(units) == 2
    for u in units:
        assert text[u.char_start:u.char_end] == u.text
    assert "v10.0.19045.1" in units[0].text
    assert "outlook.pst" in units[0].text
    assert "api.nexora.internal" in units[0].text
    assert "ORA-01017" in units[1].text


def test_extract_diagnostic_tokens_captures_all_five_token_classes() -> None:
    toks = extract_diagnostic_tokens(
        "ORA-01017 on [IP_ADDR]:8443 build v5.7.1 ref INC-90231 file outlook.pst"
    )
    assert "ora-01017" in toks
    assert "[ip_addr]:8443" in toks
    assert "v5.7.1" in toks
    assert "inc-90231" in toks
    assert "outlook.pst" in toks


def test_boilerplate_filter_removes_pleasantries_and_safely_falls_back_when_all_boilerplate() -> None:
    assert is_boilerplate_sentence("Hi team.") is True
    assert is_boilerplate_sentence("Dear Customer Support Team,") is True
    assert is_boilerplate_sentence("Best regards.") is True
    assert is_boilerplate_sentence("Hi team, ORA-01017 crashed server.") is False

    cfg = SummarizerConfig(strip_boilerplate_sentences=True)
    emails = [{"email_id": "b1", "masked_subject": "", "masked_body": "Hi team.\nBest regards."}]
    cands, _, _ = extract_candidate_sentences(emails, cfg)
    assert len(cands) >= 1  # fallback retained non-empty sentences


def test_same_email_repetition_cannot_inflate_corroboration_while_cross_email_does() -> None:
    cfg = SummarizerConfig(min_sentence_chars=10)
    repeated = "VPN gateway dropped connection on remote subnet."
    one_email = [{"email_id": "e1", "masked_subject": "", "masked_body": "\n".join([repeated] * 8)}]
    c1, _, _ = extract_candidate_sentences(one_email, cfg)
    assert len(c1) == 1 and c1[0].corroboration_count == 1

    five_emails = [{"email_id": f"e{i}", "masked_subject": "", "masked_body": repeated} for i in range(5)]
    c5, _, _ = extract_candidate_sentences(five_emails, cfg)
    assert len(c5) == 1 and c5[0].corroboration_count == 5


def test_per_email_verbosity_cap_and_email_balanced_centroid_resist_log_dump_hijack() -> None:
    cfg = SummarizerConfig(max_sentences_per_email=12, min_sentence_chars=10)
    noisy_body = "\n".join([f"Off-topic cafeteria menu announcement item number {i} today." for i in range(25)])
    emails = [{"email_id": "noise", "masked_subject": "", "masked_body": noisy_body}]
    for i in range(5):
        emails.append({"email_id": f"vpn{i}", "masked_subject": "", "masked_body": f"VPN gateway error code {i} blocked.\nAnyConnect failed."})
    cands, _, _ = extract_candidate_sentences(emails, cfg)
    noise_count = sum(1 for c in cands if c.email_id == "noise")
    assert noise_count <= 12

    # Construct orthogonal vectors: dim 0 = noise, dim 1 = VPN
    embs = np.zeros((len(cands), 4), dtype=np.float64)
    for i, c in enumerate(cands):
        embs[i, 0 if c.email_id == "noise" else 1] = 1.0
    bal = compute_email_balanced_centroid(embs, cands)
    naive = np.mean(embs, axis=0)
    naive /= np.linalg.norm(naive)
    assert bal[1] > naive[1]  # balanced centroid aligns strictly closer to 5 concise VPN emails!


def test_personalized_lexrank_stochasticity_convergence_and_dangling_node_safety() -> None:
    embs = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [0.95, 0.31, 0.0],
            [0.92, 0.39, 0.0],
            [0.0, 0.0, 1.0],  # completely isolated dangling node!
        ],
        dtype=np.float64,
    )
    r, iters, conv, resid = compute_personalized_lexrank(embs, sim_threshold=0.5)
    assert conv is True and iters >= 1
    assert resid < 1e-7
    assert np.all(np.isfinite(r)) and np.all(r >= 0.0)
    assert float(np.sum(r)) == pytest.approx(1.0, abs=1e-9)


def test_centroid_personalization_beats_uniform_lexrank_against_outlier_clique() -> None:
    # 4 coherent outage sentences along dim 0 vs 2 identical outlier spam sentences along dim 1
    embs = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [0.99, 0.14, 0.0],
            [0.98, 0.20, 0.0],
            [0.97, 0.24, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    units = [SentenceUnit(i, f"e{i}", i, 0, "body", f"Sentence {i} placeholder text.", 0, 25) for i in range(6)]
    r_pers, _, _, _ = compute_personalized_lexrank(embs, sentences=units, use_centroid_personalization=True, sim_threshold=0.5)
    assert float(np.mean(r_pers[:4])) > float(np.mean(r_pers[4:]))


def test_continuous_vs_binary_edge_weights_both_converge_and_preserve_simplex() -> None:
    embs = np.asarray([[1.0, 0.0], [0.8, 0.6], [0.6, 0.8], [0.0, 1.0]], dtype=np.float64)
    rc, _, conv_c, _ = compute_personalized_lexrank(embs, use_continuous_edge_weights=True, sim_threshold=0.3)
    rb, _, conv_b, _ = compute_personalized_lexrank(embs, use_continuous_edge_weights=False, sim_threshold=0.3)
    assert conv_c and conv_b
    assert float(rc.sum()) == pytest.approx(1.0, abs=1e-9)
    assert float(rb.sum()) == pytest.approx(1.0, abs=1e-9)


def test_diagnostic_and_corroboration_boosts_lift_technical_root_cause_sentence() -> None:
    cfg = SummarizerConfig(diagnostic_boost_weight=0.20, corroboration_boost_weight=0.15)
    units = [
        SentenceUnit(0, "e0", 0, 0, "body", "General complaint about slowdown.", 0, 31, 1, ("e0",), ()),
        SentenceUnit(1, "e1", 1, 0, "body", "ORA-01017 on [IP_ADDR]:8443.", 0, 28, 5, ("e1", "e2", "e3", "e4", "e5"), ("ora-01017", "[ip_addr]:8443")),
    ]
    rel = compute_composite_sentence_relevance(np.asarray([0.5, 0.5]), units, cfg)
    assert rel[1] > rel[0]


def test_submodular_mmr_beats_naive_topk_on_redundancy_and_coverage_in_burst() -> None:
    # 6 near-duplicate symptoms (dim 0) + 2 distinct root-cause/impact vectors (dims 1 & 2)
    embs = np.asarray(
        [
            [1.00, 0.00, 0.00],
            [0.99, 0.05, 0.00],
            [0.99, 0.04, 0.02],
            [0.98, 0.03, 0.03],
            [0.98, 0.02, 0.04],
            [0.99, 0.00, 0.05],
            [0.05, 0.99, 0.00],
            [0.05, 0.00, 0.99],
        ],
        dtype=np.float64,
    )
    units = [SentenceUnit(i, f"e{i}", i, 0, "body", f"Incident angle description {i} text.", 0, 32) for i in range(8)]
    smap = {f"e{i}": {"subject": "", "body": f"Incident angle description {i} text."} for i in range(8)}
    res = LexRankSummarizer(SummarizerConfig(max_sentences=3, dedup_cos_threshold=0.90)).summarize_from_embeddings(
        units, embs, smap, n_input_emails=8
    )
    assert res.mmr_mean_pairwise_redundancy < res.naive_topk_redundancy
    assert res.mmr_centroid_coverage >= res.naive_topk_centroid_coverage


def test_hard_dedup_cosine_veto_blocks_near_identical_sentences() -> None:
    embs = np.asarray([[1.0, 0.0], [0.999, 0.04], [0.0, 1.0]], dtype=np.float64)
    units = [SentenceUnit(i, f"e{i}", i, 0, "body", f"Sentence content number {i}.", 0, 26) for i in range(3)]
    sel = select_submodular_mmr_sentences(
        np.asarray([1.0, 0.99, 0.5]), embs, units, SummarizerConfig(max_sentences=2, dedup_cos_threshold=0.88)
    )
    assert 0 in sel and 2 in sel and 1 not in sel


def test_max_summary_chars_whole_sentence_budget_and_top1_oversize_fallback() -> None:
    long_sent = "X" * 120 + " outage details."
    embs = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    units = [
        SentenceUnit(0, "e0", 0, 0, "body", long_sent, 0, len(long_sent)),
        SentenceUnit(1, "e1", 1, 0, "body", "Secondary impact details here.", 0, 30),
    ]
    sel = select_submodular_mmr_sentences(
        np.asarray([0.9, 0.7]), embs, units, SummarizerConfig(max_sentences=2, max_summary_chars=80)
    )
    assert sel == [0]  # top-1 retained intact even though it alone exceeds 80 chars!


def test_novel_email_bonus_improves_multi_email_spread() -> None:
    embs = np.asarray([[1.0, 0.0], [0.3, 0.95], [0.3, 0.95]], dtype=np.float64)
    units = [
        SentenceUnit(0, "e0", 0, 0, "body", "Primary outage symptom line.", 0, 28),
        SentenceUnit(1, "e0", 0, 1, "body", "Followup note from same email.", 0, 30),
        SentenceUnit(2, "e1", 1, 0, "body", "Corroborating note from user two.", 0, 33),
    ]
    sel = select_submodular_mmr_sentences(
        np.asarray([0.9, 0.7, 0.7]), embs, units, SummarizerConfig(max_sentences=2, novel_email_bonus=0.10, dedup_cos_threshold=0.99)
    )
    assert sel == [0, 2]


def test_verbatim_extractive_faithfulness_is_exactly_one_point_zero() -> None:
    embedder = MiniLMEmbedder()
    emails = _vpn_burst_emails()
    res = LexRankSummarizer().summarize_emails(emails, embedder=embedder)
    assert res.extractive_faithfulness == pytest.approx(1.0, abs=1e-12)
    by_id = {e["email_id"]: e for e in emails}
    for u in res.selected_sentences:
        src = by_id[u.email_id]["masked_subject"] if u.source_field == "subject" else by_id[u.email_id]["masked_body"]
        assert src[u.char_start:u.char_end] == u.text


def test_empty_single_sentence_and_nan_inputs_handled_without_crash() -> None:
    embedder = MiniLMEmbedder()
    s = LexRankSummarizer()
    assert s.summarize_emails([], embedder=embedder).summary_text == ""
    nan_res = s.summarize_emails([{"email_id": "n1", "masked_subject": float("nan"), "masked_body": None}], embedder=embedder)
    assert nan_res.summary_text == "" and nan_res.extractive_faithfulness == 1.0
    one = s.summarize_emails([{"email_id": "o1", "masked_subject": "VPN fail", "masked_body": "Single sentence VPN outage error."}], embedder=embedder)
    assert one.n_selected_sentences == 1 and one.extractive_faithfulness == 1.0


def test_malformed_embeddings_shape_or_nan_raises_value_error() -> None:
    with pytest.raises(ValueError):
        compute_personalized_lexrank(np.asarray([1.0, 2.0]))
    with pytest.raises(ValueError):
        compute_personalized_lexrank(np.asarray([[1.0, float("nan")], [0.0, 1.0]]))


def test_real_minilm_end_to_end_vpn_outage_burst_deterministic_and_fast() -> None:
    embedder = MiniLMEmbedder()
    emails = _vpn_burst_emails()
    s = LexRankSummarizer()
    r1 = s.summarize_emails(emails, embedder=embedder)
    r2 = s.summarize_emails(emails, embedder=embedder)
    assert r1.summary_text == r2.summary_text
    assert r1.extractive_faithfulness == pytest.approx(1.0, abs=1e-12)
    assert r1.converged is True
    assert r1.diagnostic_token_recall is not None and r1.diagnostic_token_recall > 0.0
    assert r1.n_selected_sentences <= 3


def test_four_way_benchmark_helper_returns_all_four_methods_cleanly() -> None:
    embedder = MiniLMEmbedder()
    res = benchmark_summarization_methods(_vpn_burst_emails(), embedder=embedder, max_sentences=3)
    assert set(res.keys()) == {
        "lead_k", "uniform_lexrank_topk", "personalized_lexrank_topk", "personalized_lexrank_submod_mmr"
    }
    for m_data in res.values():
        assert m_data["extractive_faithfulness"] == pytest.approx(1.0, abs=1e-12)
        assert m_data["n_selected"] >= 1


def test_live_sqlite_summarize_cluster_loads_centroid_blob_and_respects_lookback(tmp_path: Path) -> None:
    embedder = MiniLMEmbedder()
    db_path = tmp_path / "sum.db"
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
                ) VALUES ('sum_v1', ?, 'LINEAR_SVM', 'PLATT_SIGMOID_CV5', 2, 0.75, 0.0, 0.25, 0.6, 0.05, 0.25, 0.85, 0.65, 0.41, '1.0.0', 0.90, 0.023, 0.07, 1)
                """,
                (EMBEDDING_MODEL_NAME,),
            ).lastrowid
        )
        vec = np.zeros((384,), dtype=np.float32)
        vec[0] = 1.0
        cid = int(
            conn.execute(
                """
                INSERT INTO clusters (
                    model_version_id, cluster_index, label_name, status,
                    dept_dist_json, member_count, centroid_blob
                ) VALUES (?, 0, 'NETWORK :: vpn', 'VALIDATED', '{"NETWORK": 1.0}', 5, ?)
                """,
                (mv_id, vec.tobytes()),
            ).lastrowid
        )
        empty_cid = int(
            conn.execute(
                """
                INSERT INTO clusters (
                    model_version_id, cluster_index, label_name, status,
                    dept_dist_json, member_count, centroid_blob
                ) VALUES (?, 1, 'APPLICATION :: empty', 'VALIDATED', '{"APPLICATION": 1.0}', 0, ?)
                """,
                (mv_id, vec.tobytes()),
            ).lastrowid
        )
        for i, em in enumerate(_vpn_burst_emails()[:4]):
            ts = "2026-12-20T12:00:00Z" if i < 3 else "2026-12-10T12:00:00Z"
            eid = int(
                conn.execute(
                    """
                    INSERT INTO emails_ingested (
                        sender_hash, content_sha256, time_bucket, received_at,
                        is_it, gatekeeper_prob, source_type, pii_redaction_count
                    ) VALUES (?, ?, ?, ?, 1, 0.95, 'MANUAL_UI', 0)
                    """,
                    (f"sh_{i}", f"ch_{i}", ts[:13], ts),
                ).lastrowid
            )
            conn.execute(
                """
                INSERT INTO complaints (
                    email_id, masked_subject, masked_body, cluster_id,
                    max_centroid_sim, predicted_dept, final_dept, routing_status,
                    priority_level, priority_score, priority_breakdown_json
                ) VALUES (?, ?, ?, ?, 0.72, 'NETWORK', 'NETWORK', 'AUTO_ROUTED', 'P2', 0.6, '{}')
                """,
                (eid, em["masked_subject"], em["masked_body"], cid),
            )
        conn.commit()

        res = summarize_cluster_from_sqlite(
            conn, cid, embedder=embedder, lookback_hours=6, reference_utc="2026-12-20T13:00:00Z"
        )
        assert res.n_input_emails == 3
        assert res.extractive_faithfulness == pytest.approx(1.0, abs=1e-12)

        empty_res = summarize_cluster_from_sqlite(conn, empty_cid, embedder=embedder)
        assert empty_res.n_input_emails == 0 and empty_res.summary_text == ""


def test_zero_raw_pii_in_summary_output_and_json() -> None:
    canaries = ("CanaryPass!4455", "alice.secret@nexora.in", "10.88.44.22", "EMP-55667")
    raw_body = (
        f"VPN outage for {canaries[3]} from {canaries[2]}:8443. "
        f"Temp pass: {canaries[0]}. Contact {canaries[1]}."
    )
    cs, cb = clean_subject_and_body("VPN outage", raw_body)
    ms, mb, _, _ = mask_email(cs, cb)
    res = LexRankSummarizer().summarize_emails(
        [{"email_id": "p1", "masked_subject": ms, "masked_body": mb}], embedder=MiniLMEmbedder()
    )
    blob = res.summary_text + "\n" + json.dumps(res.to_dict())
    for c in canaries:
        assert c not in blob and c.lower() not in blob.lower()


def test_all_outputs_strictly_json_serializable_no_numpy_scalars() -> None:
    res = LexRankSummarizer().summarize_emails(_vpn_burst_emails()[:4], embedder=MiniLMEmbedder())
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
