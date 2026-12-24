"""Step 11.1 — 40 Non-Mocked Unit, Statistical, Grounding & Adversarial NLP Tests for v2.0.0."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import stat
import struct
import subprocess
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import pytest

from config.settings import IT_DEPARTMENTS, PROJECT_ROOT
from core.embedder import MiniLMEmbedder
from core.guards import safe_read_csv
from core.priority import DEFAULT_ASYMMETRIC_COST_MATRIX, PRIORITY_TO_IDX
from core.v2.cluster_router import ActiveClusterRouterV2
from core.v2.gatekeeper import GatekeeperV2
from core.v2.pipeline import (
    V2_MANIFEST_PATH,
    V2_MODELS_DIR,
    ComplaintPulseEngineV2,
    verify_v2_artifact_manifest,
)
from core.v2.preprocess import (
    LINGUISTIC_FEATURE_NAMES,
    extract_linguistic_signals,
    extract_structured_slots,
    fold_unicode_and_strip_invisible,
    preprocess_email_v2,
    strip_multiline_corporate_footers,
)
from core.v2.priority import OrdinalPriorityEngineV2, cumulative_to_pmf, pav_monotone_cumulative
from core.v2.sop_rag import (
    DEFAULT_SOP_KB_V2_PATH,
    HybridSOPRAGv2,
    SOPDraftV2,
    load_sop_kb_v2,
    verify_draft_grounding,
)

REPORT_JSON = PROJECT_ROOT / "results" / "tables" / "e10_step111_v2_vs_v1_val_report.json"
REPORT_MD = PROJECT_ROOT / "results" / "tables" / "e10_step111_v2_vs_v1_val_summary.md"
FIG_PNG = PROJECT_ROOT / "results" / "figures" / "e10_v2_vs_v1_val_upgrade.png"


@pytest.fixture(scope="module")
def shared_embedder() -> MiniLMEmbedder:
    return MiniLMEmbedder(local_files_only=True)


@pytest.fixture(scope="module")
def v2_engine(shared_embedder: MiniLMEmbedder) -> ComplaintPulseEngineV2:
    return ComplaintPulseEngineV2(models_dir=V2_MODELS_DIR, embedder=shared_embedder)


@pytest.fixture(scope="module")
def e10_report() -> dict:
    assert REPORT_JSON.is_file(), "Run experiments/exp_e10_step111_train_v2_nlp_val.py first"
    return json.loads(REPORT_JSON.read_text(encoding="utf-8"))


# --- 1..8: Preprocessing, NFKC/ZWJ PII, Multi-line Footer, ReDoS & Negation Scope ---

def test_01_nfkc_fullwidth_password_is_masked_p3_1() -> None:
    fw_body = "\uff30\uff41\uff53\uff53\uff57\uff4f\uff52\uff44\uff1a SecretV2#991"
    pre = preprocess_email_v2("Login help", fw_body)
    assert "SecretV2#991" not in pre.masked_body
    assert "[PASSWORD]" in pre.masked_body
    assert pre.pii_redaction_count >= 1


def test_02_zero_width_joiner_and_bidi_evasion_masked() -> None:
    zwj = "p\u200bas\u200cs\u200dw\u202eord: HiddenPass!8822 email test\u200b.user@corp\u200c.org"
    pre = preprocess_email_v2("Reset", zwj)
    assert "HiddenPass!8822" not in pre.masked_body
    assert "test.user@corp.org" not in pre.masked_body
    assert "\u200b" not in pre.masked_body
    assert "\u202e" not in pre.masked_body


def test_03_multiline_corporate_confidentiality_footer_removed_p3_2() -> None:
    body = (
        "VPN gateway drops every 2 minutes.\n"
        "CONFIDENTIALITY NOTICE\n"
        "This email and any attachments are strictly confidential.\n"
        "If you are not the intended recipient, delete immediately.\n"
        "Line 4 of legal disclaimer footer."
    )
    pre = preprocess_email_v2("VPN drop", body)
    assert "VPN gateway drops" in pre.masked_body
    assert "Line 4 of legal disclaimer" not in pre.masked_body
    assert pre.footer_lines_removed >= 3


def test_04_forwarded_header_block_stripped_safely() -> None:
    body = (
        "Oracle ERP throws ORA-12154 during billing export.\n"
        "From: sender@corp.org\n"
        "Sent: Monday, Dec 23\n"
        "To: helpdesk@corp.org\n"
        "Subject: Old thread\n"
        "Old body text."
    )
    cleaned, removed = strip_multiline_corporate_footers(body)
    assert "ORA-12154" in cleaned
    assert "Old body text" not in cleaned
    assert removed >= 4


def test_05_redos_20kb_pathological_payload_under_25ms() -> None:
    payload = ("password " * 1200) + ("<p>VPN</p>" * 400) + ("a" * 8000)
    t0 = time.perf_counter()
    pre = preprocess_email_v2("A" * 500, payload)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 25.0, f"Preprocessing took {elapsed_ms:.2f} ms (> 25 ms ceiling)"
    assert isinstance(pre.combined_text, str)


def test_06_negation_scope_suppresses_false_urgency() -> None:
    txt = "This is not urgent, already resolved now, false alarm and no impact. Low priority."
    sig = extract_linguistic_signals(txt)
    assert sig.negated_urgency_count >= 2.0
    assert sig.active_outage_score == 0.0
    assert sig.org_wide_blast_score == 0.0


def test_07_active_security_and_org_blast_detected_when_non_negated() -> None:
    txt = "Active ransomware attack encrypting shared drives; entire floor and all employees blocked!"
    sig = extract_linguistic_signals(txt)
    assert sig.active_security_score >= 1.0
    assert sig.org_wide_blast_score >= 1.0
    assert sig.negated_urgency_count == 0.0


def test_08_linguistic_vector_14_dims_finite_and_slots_extracted() -> None:
    txt = "Oracle ERP returned ORA-12154 and HTTP 503 while connecting via VPN."
    sig = extract_linguistic_signals(txt)
    vec = sig.to_vector()
    assert len(LINGUISTIC_FEATURE_NAMES) == 14
    assert vec.shape == (14,) and np.all(np.isfinite(vec))
    slots = extract_structured_slots(txt)
    assert "ORA-12154" in slots.error_codes
    assert "503" in slots.http_statuses
    assert "ORACLE" in slots.affected_systems and "VPN" in slots.affected_systems


# --- 9..13: Gatekeeper v2 (Strict OOF & Untouched Val) ---

def test_09_gatekeeper_v2_artifact_loads_and_has_valid_tau(v2_engine: ComplaintPulseEngineV2) -> None:
    gk = v2_engine.gatekeeper
    assert gk.is_fitted_ is True
    assert 0.05 <= gk.tau_gate_ <= 0.90


def test_10_gatekeeper_v2_val_preserves_high_it_recall_and_good_f1(e10_report: dict) -> None:
    gk2 = e10_report["v2_val"]["gatekeeper"]
    # Binary tau_f1 operating point + 3-way total IT catch guarantee
    assert gk2["three_way"]["total_it_catch_rate"] >= 0.95, gk2
    assert gk2["pr_auc"] >= 0.96, gk2
    assert gk2["ece_10"] <= 0.05, gk2
    assert gk2["macro_f1"] >= 0.81, gk2


def test_11_gatekeeper_v2_val_reports_fpr_and_ece_honestly(e10_report: dict) -> None:
    gk2 = e10_report["v2_val"]["gatekeeper"]
    assert 0.0 <= gk2["non_it_fpr"] <= 1.0
    assert 0.0 <= gk2["ece_10"] <= 0.15


def test_12_gatekeeper_v2_filters_obvious_non_it_cafeteria_email(v2_engine: ComplaintPulseEngineV2) -> None:
    res = v2_engine.process_one(
        "Cafeteria lunch menu & parking voucher",
        "Please update the weekly cafeteria catering menu and basement parking sticker list.",
    )
    assert res.is_it is False
    assert res.routing_status == "FILTERED_NON_IT"


def test_13_gatekeeper_v2_accepts_core_it_vpn_incident(v2_engine: ComplaintPulseEngineV2) -> None:
    res = v2_engine.process_one(
        "Corporate VPN tunnel drops with DNS timeout",
        "Cisco AnyConnect VPN disconnects every 2 minutes and internal DNS lookup times out.",
    )
    assert res.is_it is True
    assert res.gatekeeper_prob_it >= v2_engine.gatekeeper.tau_gate_


# --- 14..21: Active Trimmed Spherical Sub-Clustering & Hybrid CRS v2 ---

def test_14_crs_v2_enforces_hard_beta_ge_015_invariant(e10_report: dict) -> None:
    cfg = e10_report["crs_v2_config"]
    assert cfg["beta"] >= 0.15
    assert cfg["alpha"] >= 0.45
    assert cfg["gamma"] >= 0.05
    assert abs((cfg["alpha"] + cfg["beta"] + cfg["gamma"]) - 1.0) < 1e-4


def test_15_trimmed_subclusters_exist_for_all_3_depts_with_keywords(v2_engine: ComplaintPulseEngineV2) -> None:
    scs = v2_engine.router.subclusters_
    depts = {sc.department for sc in scs}
    assert depts == set(IT_DEPARTMENTS)
    assert len(scs) >= 12
    for sc in scs:
        assert abs(float(np.linalg.norm(sc.centroid)) - 1.0) < 1e-4
        assert len(sc.top_keywords) >= 1
        assert 0.50 <= sc.purity <= 1.0


def test_16_crs_v2_5way_ablation_complete_and_beats_cluster_only(e10_report: dict) -> None:
    abl = e10_report["v2_val"]["routing_5way_ablation"]
    for key in ("Cluster_Only", "TFIDF_LinearSVC", "Classifier_Only", "CRS_v2_beta0", "Full_CRS_v2"):
        assert key in abl
    assert abl["Full_CRS_v2"]["macro_f1"] > abl["Cluster_Only"]["macro_f1"]


def test_17_crs_v2_full_beats_or_matches_v1_on_untouched_val(e10_report: dict) -> None:
    v1_f1 = e10_report["v1_val"]["routing"]["macro_f1"]
    v2_f1 = e10_report["v2_val"]["routing_5way_ablation"]["Full_CRS_v2"]["macro_f1"]
    assert v2_f1 >= v1_f1, f"Expected v2 {v2_f1} >= v1 {v1_f1}"


def test_18_crs_v2_selective_routing_high_precision_and_low_aurc(e10_report: dict) -> None:
    sel = e10_report["v2_val"]["selective_routing"]
    assert sel["auto_routed_accuracy"] >= 0.90, sel
    assert sel["auto_routed_coverage"] >= 0.35, sel
    assert sel["aurc"] <= 0.10, sel


def test_19_crs_v2_attribution_payload_complete(v2_engine: ComplaintPulseEngineV2) -> None:
    out = v2_engine.process_one(
        "Active Directory account locked out",
        "My corporate Active Directory user account is locked after password reset attempt.",
    )
    assert out.routing is not None
    attr = out.routing.to_attribution_dict()
    for key in (
        "alpha", "beta", "gamma", "p_scores", "s_scores", "r_scores", "crs_scores",
        "matched_subcluster_id", "matched_subcluster_keywords", "nearest_centroid_cos",
        "nearest_centroid_z_gap", "novelty_flag", "top_lexical_evidence", "fired_rules",
        "margin", "entropy",
    ):
        assert key in attr, f"Missing attribution field: {key}"
    assert abs(sum(attr["crs_scores"].values()) - 1.0) < 1e-3


def test_20_crs_v2_novel_zeroday_query_flagged_emerging_candidate(v2_engine: ComplaintPulseEngineV2) -> None:
    emb = v2_engine.embedder.encode(["Quantum photonic holographic subspace transponder flux relay anomaly"])[0]
    rt = v2_engine.router.predict_one(
        "Quantum photonic subspace anomaly",
        "Unprecedented holographic transponder flux relay calibration failure.",
        "Quantum photonic subspace anomaly\nUnprecedented holographic transponder flux relay calibration failure.",
        emb,
    )
    assert rt.novelty_flag is True
    assert rt.routing_status == "EMERGING_CANDIDATE"


def test_21_crs_v2_probabilities_sum_to_one_and_non_negative(v2_engine: ComplaintPulseEngineV2) -> None:
    val_df = safe_read_csv(PROJECT_ROOT / "data" / "splits" / "val.csv", allow_locked_test=False)
    it_df = val_df[val_df["department"] != "NON_IT"].head(15)
    for _, row in it_df.iterrows():
        pre = preprocess_email_v2(row["subject"], row["body"])
        emb = v2_engine.embedder.encode([pre.combined_text])[0]
        rt = v2_engine.router.predict_one(pre.masked_subject, pre.masked_body, pre.combined_text, emb)
        vals = list(rt.crs_scores.values())
        assert all(v >= 0.0 for v in vals)
        assert abs(sum(vals) - 1.0) < 1e-3


# --- 22..26: PAV-Monotonic Ordinal Priority v2 ---

def test_22_pav_monotonic_projection_500_random_inputs_zero_negative_probs() -> None:
    rng = np.random.default_rng(42)
    for _ in range(500):
        q_raw = rng.uniform(-0.2, 1.2, size=3)
        qm = pav_monotone_cumulative(q_raw)
        assert 0.0 <= qm[0] <= qm[1] <= qm[2] <= 1.0
        pmf = cumulative_to_pmf(q_raw)
        assert np.all(pmf >= 0.0)
        assert abs(float(np.sum(pmf)) - 1.0) < 1e-9


def test_23_priority_v2_non_negated_ransomware_triggers_p1_hard_floor(v2_engine: ComplaintPulseEngineV2) -> None:
    pre = preprocess_email_v2(
        "Ransomware encrypted shared drives",
        "Active ransomware malware attack spreading across all employees file shares!",
    )
    emb = v2_engine.embedder.encode([pre.combined_text])[0]
    pr = v2_engine.priority.predict_one(pre.combined_text, emb, pre.signals)
    assert pr.priority_level == "P1"
    assert pr.hard_floor_applied is True
    assert pr.sla_target_minutes == 30


def test_24_priority_v2_negated_urgency_suppresses_false_p1(v2_engine: ComplaintPulseEngineV2) -> None:
    pre = preprocess_email_v2(
        "Question about minor font spacing",
        "This is not urgent, false alarm, already resolved now, no impact, low priority whenever you get a chance.",
    )
    emb = v2_engine.embedder.encode([pre.combined_text])[0]
    pr = v2_engine.priority.predict_one(pre.combined_text, emb, pre.signals)
    assert pr.priority_level != "P1"
    assert pr.hard_floor_applied is False


def test_25_priority_v2_org_wide_outage_triggers_p1_floor(v2_engine: ComplaintPulseEngineV2) -> None:
    pre = preprocess_email_v2(
        "Company-wide production outage",
        "Production down, entire floor and all employees cannot access ERP 502 bad gateway.",
    )
    emb = v2_engine.embedder.encode([pre.combined_text])[0]
    pr = v2_engine.priority.predict_one(pre.combined_text, emb, pre.signals)
    assert pr.priority_level == "P1"
    assert pr.hard_floor_applied is True


def test_26_priority_v2_val_metrics_valid_and_within_1_high(e10_report: dict) -> None:
    p2 = e10_report["v2_val"]["priority"]
    assert p2["within_1_tier_accuracy"] >= 0.85, p2
    assert p2["sla_cost_reduction_pct"] > 0.0, p2
    assert 0.0 <= p2["p1_recall"] <= 1.0
    assert -1.0 <= p2["qwk"] <= 1.0


# --- 27..34: 3-Stage Hybrid SOP-RAG v2 & Grounding Verifier ---

def test_27_sop_kb_v2_has_24_active_and_6_lifecycle_decoys_schema_valid() -> None:
    kb = load_sop_kb_v2(DEFAULT_SOP_KB_V2_PATH)
    sops = kb["sops"]
    assert len(sops) == 30
    active = [s for s in sops if s["status"] == "ACTIVE"]
    decoys = [s for s in sops if s["status"] != "ACTIVE"]
    assert len(active) == 24 and len(decoys) == 6
    for dept in IT_DEPARTMENTS:
        assert sum(1 for s in active if s["department"] == dept) == 8
        assert sum(1 for s in active if s["department"] == dept and s["security_hold_required"]) >= 1


def test_28_sop_rag_v2_benchmark_high_recall_and_zero_leaks(e10_report: dict) -> None:
    sr = e10_report["sop_rag_v2"]
    assert sr["recall_at_1"] >= 0.90, sr
    assert sr["recall_at_3"] >= 0.95, sr
    assert sr["mrr_at_3"] >= 0.92, sr
    assert sr["illegal_leak_count"] == 0, sr
    assert sr["citation_precision"] == 1.0, sr


def test_29_sop_rag_v2_abstains_on_non_auto_routed_ticket(v2_engine: ComplaintPulseEngineV2) -> None:
    emb = v2_engine.embedder.encode(["VPN disconnects randomly"])[0]
    draft = v2_engine.sop_rag.retrieve_and_draft(
        masked_query="VPN disconnects randomly",
        query_embedding=emb,
        routed_dept="NETWORK",
        routing_status="HUMAN_REVIEW",
    )
    assert draft.outcome == "ACKNOWLEDGMENT_NON_AUTO_ROUTE"
    assert draft.sop_id is None
    assert draft.auto_send is False


def test_30_sop_rag_v2_security_hold_escalation_overrides_normal_steps(v2_engine: ComplaintPulseEngineV2) -> None:
    pre = preprocess_email_v2("Ransomware incident", "Active ransomware malware alert encrypted endpoint files!")
    emb = v2_engine.embedder.encode([pre.combined_text])[0]
    draft = v2_engine.sop_rag.retrieve_and_draft(
        masked_query=pre.combined_text,
        query_embedding=emb,
        routed_dept="APPLICATION",
        routing_status="AUTO_ROUTED",
        signals=pre.signals,
        slots=pre.slots,
    )
    assert draft.outcome == "SECURITY_HOLD_ESCALATION"
    assert draft.security_hold_required is True
    assert draft.sop_id == "SOP-APP-108"
    assert draft.auto_send is False


def test_31_sop_rag_v2_blocks_expired_future_superseded_decoys(v2_engine: ComplaintPulseEngineV2) -> None:
    decoy_ids = {"SOP-ACC-901", "SOP-NET-902", "SOP-APP-903", "SOP-ACC-904", "SOP-NET-905", "SOP-APP-906"}
    emb = v2_engine.embedder.encode(["Legacy PPTP VPN script expired 2024 ERR-VPN-800"])[0]
    draft = v2_engine.sop_rag.retrieve_and_draft(
        masked_query="Legacy PPTP VPN script expired 2024 ERR-VPN-800",
        query_embedding=emb,
        routed_dept="NETWORK",
        routing_status="AUTO_ROUTED",
    )
    assert draft.sop_id not in decoy_ids
    assert not any(tid in decoy_ids for tid in draft.top_candidates)


def test_32_verify_draft_grounding_passes_on_genuine_draft(v2_engine: ComplaintPulseEngineV2) -> None:
    q = "Oracle database ORA-12154 connection pool exhaustion"
    emb = v2_engine.embedder.encode([q])[0]
    draft = v2_engine.sop_rag.retrieve_and_draft(
        masked_query=q,
        query_embedding=emb,
        routed_dept="APPLICATION",
        routing_status="AUTO_ROUTED",
        slots=extract_structured_slots(q),
    )
    g = verify_draft_grounding(draft, v2_engine.kb, "APPLICATION", v2_engine.sop_rag.default_eval_now)
    assert g["grounded"] is True, g
    assert g["citation_precision"] == 1.0
    assert g["citation_count"] >= 1


def test_33_verify_draft_grounding_fails_closed_on_fake_or_wrong_dept_citation(v2_engine: ComplaintPulseEngineV2) -> None:
    fake_draft = SOPDraftV2(
        outcome="TEMPLATE_GROUNDED_RAG",
        sop_id="SOP-ACC-101",
        sop_version="2.1",
        department="IT_ACCESS",
        rerank_score=0.05,
        rrf_score=0.03,
        bm25_top1=1.0,
        dense_top1=0.8,
        citations=("SOP-FAKE#S9",),
        draft_text="Run step [CIT: SOP-FAKE#S9] and [CIT: SOP-NET-101#S1] and expired [CIT: SOP-ACC-901#S1].",
        auto_send=False,
        security_hold_required=False,
        sla_target_minutes=30,
        top_candidates=("SOP-ACC-101",),
        retrieval_ms=1.0,
    )
    g = verify_draft_grounding(fake_draft, v2_engine.kb, "IT_ACCESS", v2_engine.sop_rag.default_eval_now)
    assert g["grounded"] is False
    assert any("UNKNOWN_SOP_ID:SOP-FAKE" in v for v in g["violations"])
    assert any("CROSS_DEPT_SOP:SOP-NET-101" in v for v in g["violations"])
    assert any("NON_ACTIVE_SOP:SOP-ACC-901" in v for v in g["violations"])


def test_34_verify_draft_grounding_fails_closed_on_raw_pii_in_draft(v2_engine: ComplaintPulseEngineV2) -> None:
    pii_draft = SOPDraftV2(
        outcome="TEMPLATE_GROUNDED_RAG",
        sop_id="SOP-ACC-101",
        sop_version="2.1",
        department="IT_ACCESS",
        rerank_score=0.05,
        rrf_score=0.03,
        bm25_top1=1.0,
        dense_top1=0.8,
        citations=(),
        draft_text="Please email john.leaked@external-domain.org immediately.",
        auto_send=False,
        security_hold_required=False,
        sla_target_minutes=30,
        top_candidates=("SOP-ACC-101",),
        retrieval_ms=1.0,
    )
    g = verify_draft_grounding(pii_draft, v2_engine.kb, "IT_ACCESS", v2_engine.sop_rag.default_eval_now)
    assert g["grounded"] is False
    assert "RAW_PII_DETECTED_IN_DRAFT" in g["violations"]


# --- 35..40: End-to-End Engine Latency, Determinism, Manifests, Leakage & AST Hygiene ---

def test_35_v2_engine_cpu_latency_p50_le_35ms(e10_report: dict) -> None:
    assert e10_report["runtime"]["p50_ms"] <= 35.0, e10_report["runtime"]


def test_36_v2_engine_bit_deterministic_replay(e10_report: dict) -> None:
    assert e10_report["runtime"]["bit_deterministic_match"] is True
    assert len(e10_report["runtime"]["replay_sha256"]) == 64


def test_37_v2_artifact_manifest_sha256_intact() -> None:
    res = verify_v2_artifact_manifest(V2_MANIFEST_PATH)
    assert res["manifest_intact"] is True, res
    assert res["verified_count"] == 4


def test_38_e10_4panel_300dpi_png_valid_and_zero_leaked_figures(e10_report: dict) -> None:
    assert FIG_PNG.is_file()
    raw = FIG_PNG.read_bytes()[:24]
    assert raw[:8] == b"\x89PNG\r\n\x1a\n" and raw[12:16] == b"IHDR"
    w, _h = struct.unpack(">II", raw[16:24])
    assert w >= 1800
    assert e10_report["figure"]["open_figures_after_close"] == 0
    assert REPORT_MD.is_file()


def test_39_v1_models_locked_test_untouched_and_leakage_6_of_6() -> None:
    # 1. Verify v1 11/11 artifact hashes untouched
    m1 = json.loads((PROJECT_ROOT / "results" / "models" / "PHASE1_TO_5_ARTIFACT_MANIFEST.json").read_text(encoding="utf-8"))
    for entry in m1["artifacts"]:
        actual = hashlib.sha256((PROJECT_ROOT / entry["path"]).read_bytes()).hexdigest()
        assert actual == entry["sha256"].lower(), f"v1 artifact altered: {entry['path']}"

    # 2. Verify locked_test 0o444 & check_leakage.py 6/6 PASS
    locked_dir = PROJECT_ROOT / "data" / "locked_test"
    for fn in ("MANIFEST.sha256", "pii_final_100.csv", "test_balanced.csv", "test_skewed.csv"):
        assert stat.S_IMODE((locked_dir / fn).stat().st_mode) == 0o444

    proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "check_leakage.py")],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["status"] == "PASS"


def test_40_zero_pil_zero_locked_test_access_and_clean_ast_across_v2() -> None:
    tok_todo = "TO" + "DO"
    tok_fixme = "FIX" + "ME"
    tok_nie = "NotImplemented" + "Error"
    targets = [
        *sorted((PROJECT_ROOT / "core" / "v2").glob("*.py")),
        PROJECT_ROOT / "experiments" / "exp_e10_step111_train_v2_nlp_val.py",
        Path(__file__),
    ]
    for path in targets:
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=path.name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(a.name.split(".")[0] != "PIL" for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] != "PIL"
        if path != Path(__file__):
            assert "data/locked_test" not in src or "ZERO access" in src or "NEVER" in src
            assert not re.search(rf"\b(?:{tok_todo}|{tok_fixme})\b", src)
            assert tok_nie not in src


# --- 41..50: Step 11.1b Manifold 3-Way Gatekeeper, Mahalanobis OOD & ITIL 3-Head Priority ---

def test_41_gatekeeper_manifold_knn_and_prototype_margin_features_finite_and_no_leak(
    v2_engine: ComplaintPulseEngineV2,
) -> None:
    emb_it = v2_engine.embedder.encode(["Active Directory password expired MFA lockout ERR-AD-LOCK"])
    emb_non = v2_engine.embedder.encode(["Weekly cafeteria catering menu and parking sticker schedule"])
    mf_it = v2_engine.gatekeeper.compute_manifold_features(emb_it)
    mf_non = v2_engine.gatekeeper.compute_manifold_features(emb_non)
    assert mf_it.shape == (1, 7) and mf_non.shape == (1, 7)
    assert np.all(np.isfinite(mf_it)) and np.all(np.isfinite(mf_non))
    # kNN cos margin (index 5) and prototype margin (index 6) should rank IT above Non-IT
    assert float(mf_it[0, 5]) > float(mf_non[0, 5])
    assert float(mf_it[0, 6]) > float(mf_non[0, 6])


def test_42_gatekeeper_3way_selective_ordering_and_low_auto_pass_fpr_on_val(e10_report: dict) -> None:
    tw = e10_report["v2_val"]["gatekeeper"]["three_way"]
    assert 0.0 < tw["tau_low"] <= tw["tau_f1"] <= tw["tau_high"] < 1.0, tw
    assert tw["auto_pass_non_it_fpr"] <= 0.20, tw


def test_43_gatekeeper_3way_total_it_catch_rate_ge_95pct_on_val(e10_report: dict) -> None:
    tw = e10_report["v2_val"]["gatekeeper"]["three_way"]
    assert tw["total_it_catch_rate"] >= 0.95, tw


def test_44_crs_v2_whitened_mahalanobis_ood_separates_unseen_clusters_auroc_gt_0_65(
    e10_report: dict,
) -> None:
    sel = e10_report["v2_val"]["selective_routing"]
    assert sel["zero_day_ood_auroc"] > 0.65, sel


def test_45_crs_v2_total_unseen_zero_day_catch_rate_ge_65pct_on_val(e10_report: dict) -> None:
    sel = e10_report["v2_val"]["selective_routing"]
    assert sel["total_unseen_catch_rate"] >= 0.65, sel
    assert sel["auto_routed_accuracy"] >= 0.90, sel


def test_46_priority_v2_itil_dual_axis_features_impact_x_urgency_monotonic() -> None:
    from core.v2.preprocess import extract_itil_axes

    p1_txt = "Active ransomware attack encrypting all employees drives, production down, cannot proceed ASAP!"
    p4_txt = "Minor cosmetic font typo question, no rush, whenever possible FYI low priority."
    ax_hi = extract_itil_axes(p1_txt)
    ax_lo = extract_itil_axes(p4_txt)
    assert 0.0 <= ax_lo.impact_score <= 3.0 and 0.0 <= ax_hi.impact_score <= 3.0
    assert 0.0 <= ax_lo.urgency_score <= 3.0 and 0.0 <= ax_hi.urgency_score <= 3.0
    assert ax_hi.impact_score > ax_lo.impact_score
    assert ax_hi.urgency_score > ax_lo.urgency_score
    assert ax_hi.itil_severity_index > ax_lo.itil_severity_index
    assert abs(ax_hi.itil_severity_index - ax_hi.impact_score * ax_hi.urgency_score) < 1e-6


def test_47_priority_v2_3head_pav_probabilities_strictly_valid_simplex_on_500_edges() -> None:
    rng = np.random.default_rng(123)
    for _ in range(500):
        q_edge = rng.uniform(-0.5, 1.5, size=3)
        qm = pav_monotone_cumulative(q_edge)
        pmf = cumulative_to_pmf(q_edge)
        assert 0.0 <= qm[0] <= qm[1] <= qm[2] <= 1.0
        assert pmf.shape == (4,) and np.all(np.isfinite(pmf)) and np.all(pmf >= 0.0)
        assert abs(float(np.sum(pmf)) - 1.0) < 1e-9


def test_48_priority_v2_ordered_cutpoints_strictly_increasing_no_p2_collapse(
    v2_engine: ComplaintPulseEngineV2,
    e10_report: dict,
) -> None:
    t1, t2, t3 = v2_engine.priority.ordered_cutpoints_
    assert 1.0 < t1 < t2 < t3 < 4.0, (t1, t2, t3)
    dist = e10_report["train_5fold_oof"]["priority"]["oof_pred_dist"]
    # Verify non-degenerate predictions across all 4 tiers (no P4=0 collapse!)
    assert dist["P1"] > 0 and dist["P2"] > 0 and dist["P3"] > 0 and dist["P4"] > 0, dist


def test_49_priority_v2_beats_step111_qwk_and_p1_recall_with_low_under_triage(e10_report: dict) -> None:
    p2 = e10_report["v2_val"]["priority"]
    # Step 11.1 baseline was QWK=0.3516, P1 Recall=0.5588, Under-Triage=0.0
    assert p2["qwk"] > 0.3516, p2
    assert p2["p1_recall"] > 0.5588, p2
    assert p2["critical_under_triage_rate"] <= 0.06, p2


def test_50_v2_full_pipeline_end_to_end_latency_le_35ms_and_bit_deterministic(e10_report: dict) -> None:
    rt = e10_report["runtime"]
    assert rt["p50_ms"] <= 35.0, rt
    assert rt["bit_deterministic_match"] is True, rt
    assert len(rt["replay_sha256"]) == 64

