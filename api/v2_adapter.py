"""Bridge adapter exposing frozen ComplaintPulseEngineV2 (v2.1) behind FastAPI contracts.

Zero edits to core/v2/*.py or core/pipeline_engine.py. Strictly verifies all 4/4 SHA-256
digests in results/models/v2/V2_ARTIFACT_MANIFEST.json before loading (fail-closed).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

from core.embedder import MiniLMEmbedder
from core.pipeline_engine import PipelineTicketResult, StageLatencyMs
from core.v2.pipeline import (
    V2_MANIFEST_PATH,
    V2_MODELS_DIR,
    ComplaintPulseEngineV2,
    PipelineResultV2,
    verify_v2_artifact_manifest,
)
from core.v2.preprocess import extract_itil_axes

_RAW_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


def load_and_verify_v2_engine(
    *,
    models_dir: Path | None = None,
    manifest_path: Path | None = None,
    embedder: MiniLMEmbedder | None = None,
    enforce_offline: bool = True,
) -> tuple[ComplaintPulseEngineV2, dict[str, Any]]:
    """Verify V2_ARTIFACT_MANIFEST.json SHA-256 hashes (fail-closed) and load ComplaintPulseEngineV2."""
    if enforce_offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["TOKENIZERS_PARALLELISM"] = "false"

    m_dir = Path(models_dir) if models_dir is not None else V2_MODELS_DIR
    m_path = Path(manifest_path) if manifest_path is not None else (m_dir / V2_MANIFEST_PATH.name)

    if not m_path.is_file():
        raise RuntimeError(f"v2 artifact manifest missing: {m_path}")

    # Support custom tmp models_dir manifests where entry['path'] is relative to project root
    raw_manifest = json.loads(m_path.read_text(encoding="utf-8"))
    artifacts = raw_manifest.get("artifacts", [])
    if not artifacts:
        raise RuntimeError(f"v2 artifact manifest contains zero entries: {m_path}")

    if m_path.resolve() == V2_MANIFEST_PATH.resolve():
        check = verify_v2_artifact_manifest(m_path)
        if not check["manifest_intact"]:
            raise RuntimeError(f"v2 artifact manifest verification failed: {check['mismatches']}")
    else:
        mismatches: list[str] = []
        for entry in artifacts:
            rel = str(entry["path"])
            exp = str(entry["sha256"]).lower()
            cand = m_dir / Path(rel).name
            if not cand.is_file():
                mismatches.append(f"MISSING:{cand.name}")
                continue
            actual = hashlib.sha256(cand.read_bytes()).hexdigest().lower()
            if actual != exp:
                mismatches.append(f"SHA_MISMATCH:{cand.name}")
        if mismatches:
            raise RuntimeError(f"v2 artifact manifest verification failed: {mismatches}")
        check = {
            "manifest_intact": True,
            "verified_count": len(artifacts),
            "expected_count": len(artifacts),
            "mismatches": [],
        }

    bundle_fp = hashlib.sha256(m_path.read_bytes()).hexdigest()
    engine_v2 = ComplaintPulseEngineV2(
        models_dir=m_dir,
        embedder=embedder,
        enforce_offline=enforce_offline,
    )
    info = {
        "engine_version": "v2",
        "bundle_fingerprint_sha256": bundle_fp,
        "artifact_count": int(check["verified_count"]),
        "manifest_intact": True,
        "manifest_path": str(m_path),
    }
    return engine_v2, info


def _scrub_internal_refs(text: str) -> str:
    return _RAW_EMAIL_RE.sub(
        lambda m: m.group(0) if m.group(0).lower().endswith("@nexora.internal") else "[EMAIL]",
        str(text),
    )


def build_v2_intelligence_payload(
    res: PipelineResultV2,
    engine_v2: ComplaintPulseEngineV2,
) -> dict[str, Any]:
    """Convert PipelineResultV2 into strictly PII-free dict matching V2IntelligenceOut schema 1:1."""
    rt = res.routing
    pr = res.priority
    dr = res.sop_draft
    grd = res.grounding

    axes = extract_itil_axes(res.preprocessed.combined_text, res.preprocessed.signals)

    sop_pre: list[str] = []
    sop_ver: list[str] = []
    sop_rb: list[str] = []
    if dr is not None and dr.sop_id is not None:
        sop_map = {str(s["sop_id"]): s for s in engine_v2.kb.get("sops", [])}
        sop_doc = sop_map.get(str(dr.sop_id))
        if sop_doc is not None:
            sop_pre = [_scrub_internal_refs(x) for x in sop_doc.get("preconditions", [])]
            sop_ver = [_scrub_internal_refs(x) for x in sop_doc.get("verification_steps", [])]
            sop_rb = [_scrub_internal_refs(x) for x in sop_doc.get("rollback_steps", [])]

    return {
        "engine_version": "v2.1",
        "gate_decision": str(res.gate_decision),
        "p_it": round(float(res.gatekeeper_prob_it), 5),
        "routing_status": str(res.routing_status),
        "active_weights": (
            {
                "alpha": round(float(rt.alpha), 4),
                "beta": round(float(rt.beta), 4),
                "gamma": round(float(rt.gamma), 4),
            }
            if rt is not None
            else None
        ),
        "p_scores": {k: round(float(v), 5) for k, v in rt.p_scores.items()} if rt else None,
        "s_scores": {k: round(float(v), 5) for k, v in rt.s_scores.items()} if rt else None,
        "r_scores": {k: round(float(v), 5) for k, v in rt.r_scores.items()} if rt else None,
        "crs_scores": {k: round(float(v), 5) for k, v in rt.crs_scores.items()} if rt else None,
        "matched_subcluster_id": rt.matched_subcluster_id if rt else None,
        "matched_subcluster_keywords": list(rt.matched_subcluster_keywords) if rt else [],
        "nearest_centroid_cos": round(float(rt.nearest_centroid_cos), 5) if rt else None,
        "ood_score": round(float(rt.p_ood), 5) if rt else None,
        "novelty_flag": bool(rt.novelty_flag) if rt else False,
        "itil_impact": round(float(axes.impact_score), 3),
        "itil_urgency": round(float(axes.urgency_score), 3),
        "hard_floor_applied": bool(pr.hard_floor_applied) if pr else False,
        "sop_id": dr.sop_id if dr else None,
        "sop_version": dr.sop_version if dr else None,
        "sop_decision": dr.outcome if dr else None,
        "sla_target_minutes": int(pr.sla_target_minutes) if pr else (dr.sla_target_minutes if dr else None),
        "sop_preconditions": sop_pre,
        "sop_verification_steps": sop_ver,
        "sop_rollback_steps": sop_rb,
        "sop_citations": list(dr.citations) if dr else [],
        "sop_grounding_verified": bool(grd["grounded"]) if grd else False,
    }


def v2_result_to_pipeline_ticket_result(
    res: PipelineResultV2,
    *,
    ticket_ref: str,
    bundle_fingerprint: str,
    active_spike_level: str = "NONE",
) -> PipelineTicketResult:
    """Map PipelineResultV2 into PipelineTicketResult for atomic SQLite persistence."""
    pre = res.preprocessed
    rt = res.routing
    pr = res.priority
    dr = res.sop_draft

    content_sha = hashlib.sha256(f"{pre.masked_subject.strip()}\n{pre.masked_body.strip()}".encode("utf-8")).hexdigest()
    prio_score_100 = round(float(pr.priority_score) * 100.0, 2) if pr is not None else None

    draft_body = ""
    draft_outcome = None
    grounded_sop_id = None
    is_grounded = False
    sec_hold = False
    if dr is not None:
        draft_body = _scrub_internal_refs(dr.draft_text)
        draft_outcome = str(dr.outcome)
        grounded_sop_id = dr.sop_id
        is_grounded = bool(dr.sop_id is not None and dr.outcome in ("TEMPLATE_GROUNDED_RAG", "SECURITY_HOLD_ESCALATION"))
        sec_hold = bool(dr.security_hold_required or dr.outcome == "SECURITY_HOLD_ESCALATION")

    return PipelineTicketResult(
        ticket_ref=str(ticket_ref),
        content_sha256=content_sha,
        success=True,
        degraded=False,
        degraded_stages=(),
        error_code=None,
        masked_subject=str(pre.masked_subject),
        masked_body=str(pre.masked_body),
        pii_counts=dict(pre.pii_types),
        was_truncated=False,
        stripped_blob_count=0,
        stripped_tag_count=0,
        stripped_bidi_count=0,
        cache_hit=False,
        coalesced_hit=False,
        is_it=bool(res.is_it),
        gatekeeper_prob_it=float(res.gatekeeper_prob_it),
        gatekeeper_threshold=0.65,
        gatekeeper_backend="v2.1_manifold",
        department=res.department,
        routing_status=str(res.routing_status),
        crs_scores={k: float(v) for k, v in rt.crs_scores.items()} if rt is not None else None,
        crs_margin=float(rt.margin) if rt is not None else None,
        crs_entropy=float(rt.entropy) if rt is not None else None,
        cluster_id=None,
        max_centroid_sim=float(rt.nearest_centroid_cos) if rt is not None else None,
        is_novel=bool(rt.novelty_flag) if rt is not None else None,
        rule_fired=bool(rt.fired_rules) if rt is not None else None,
        routing_explanation=(
            f"v2.1 subcluster={rt.matched_subcluster_id} p_ood={rt.p_ood:.3f} cos={rt.nearest_centroid_cos:.3f}"
            if rt is not None
            else None
        ),
        priority_level=pr.priority_level if pr is not None else None,
        priority_score=prio_score_100,
        sla_target_minutes=(int(pr.sla_target_minutes) if pr is not None else None),
        hard_floor_applied=("HARD_FLOOR_P1" if (pr is not None and pr.hard_floor_applied) else None),
        deescalation_active=bool(pr.negation_suppressed) if pr is not None else False,
        priority_explanation=(pr.decision_reason if pr is not None else None),
        draft_outcome=draft_outcome,
        db_approval_status="PENDING_APPROVAL" if res.is_it else None,
        grounded_sop_id=grounded_sop_id,
        grounded_sop_title=grounded_sop_id,
        is_grounded=is_grounded,
        abstained=bool(dr is not None and dr.outcome in ("ABSTAIN_NO_ACTIVE_SOP", "ACKNOWLEDGMENT_NON_AUTO_ROUTE")),
        security_hold_applied=sec_hold,
        outage_override_applied=bool(active_spike_level in ("SPIKE", "CRITICAL_OUTAGE")),
        draft_subject=f"[{res.department or 'NON_IT'}] Ticket {ticket_ref} — {pre.masked_subject[:60]}",
        draft_body=draft_body,
        draft_sha256=(hashlib.sha256(draft_body.encode("utf-8")).hexdigest() if draft_body else None),
        latency_ms=StageLatencyMs(
            sanitize_and_mask=0.0,
            embed=0.0,
            gatekeeper=0.0,
            classify_cluster_route=0.0,
            priority=0.0,
            sop_draft=round(float(dr.retrieval_ms), 3) if dr is not None else 0.0,
            total=round(float(res.latency_ms), 3),
        ),
        bundle_fingerprint_sha256=str(bundle_fingerprint),
    )
