"""Unified offline CPU ComplaintPulseEngineV2 composing Engines 1-5 + Grounding Verifier."""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from config.settings import PROJECT_ROOT
from core.embedder import MiniLMEmbedder
from core.v2.cluster_router import ActiveClusterRouterV2, RoutingResultV2
from core.v2.gatekeeper import GatekeeperV2
from core.v2.preprocess import PreprocessedEmailV2, preprocess_email_v2
from core.v2.priority import OrdinalPriorityEngineV2, PriorityResultV2
from core.v2.sop_rag import HybridSOPRAGv2, SOPDraftV2, load_sop_kb_v2, verify_draft_grounding

V2_MODELS_DIR: Path = PROJECT_ROOT / "results" / "models" / "v2"
V2_MANIFEST_PATH: Path = V2_MODELS_DIR / "V2_ARTIFACT_MANIFEST.json"


@dataclass(frozen=True)
class PipelineResultV2:
    is_it: bool
    gatekeeper_prob_it: float
    department: str | None
    routing_status: str
    routing: RoutingResultV2 | None
    priority: PriorityResultV2 | None
    sop_draft: SOPDraftV2 | None
    grounding: dict[str, Any] | None
    preprocessed: PreprocessedEmailV2
    latency_ms: float
    gate_decision: str = "IT_CONFIDENT"

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_it": bool(self.is_it),
            "gate_decision": self.gate_decision,
            "gatekeeper_prob_it": round(float(self.gatekeeper_prob_it), 5),
            "department": self.department,
            "routing_status": self.routing_status,
            "routing_attribution": self.routing.to_attribution_dict() if self.routing else None,
            "priority": self.priority.to_dict() if self.priority else None,
            "sop_draft": self.sop_draft.to_dict() if self.sop_draft else None,
            "grounding": self.grounding,
            "pii_redaction_count": int(self.preprocessed.pii_redaction_count),
            "pii_types": dict(self.preprocessed.pii_types),
            "footer_lines_removed": int(self.preprocessed.footer_lines_removed),
            "linguistic_signals": self.preprocessed.signals.to_dict(),
            "slots": self.preprocessed.slots.to_dict(),
            "latency_ms": round(float(self.latency_ms), 3),
        }


def verify_v2_artifact_manifest(manifest_path: Path = V2_MANIFEST_PATH) -> dict[str, Any]:
    if not manifest_path.is_file():
        return {"manifest_intact": False, "verified_count": 0, "expected_count": 0, "mismatches": ["MISSING_MANIFEST"]}
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    artifacts = data.get("artifacts", [])
    mismatches: list[str] = []
    verified = 0
    for entry in artifacts:
        rel = str(entry["path"])
        exp = str(entry["sha256"]).lower()
        target = PROJECT_ROOT / rel
        if not target.is_file():
            mismatches.append(f"MISSING:{rel}")
            continue
        actual = hashlib.sha256(target.read_bytes()).hexdigest().lower()
        if actual != exp:
            mismatches.append(f"SHA_MISMATCH:{rel}")
        else:
            verified += 1
    return {
        "manifest_intact": len(mismatches) == 0 and verified == len(artifacts),
        "verified_count": verified,
        "expected_count": len(artifacts),
        "mismatches": mismatches,
    }


class ComplaintPulseEngineV2:
    """100% offline CPU v2.0.0 inference engine composing Engines 1-5 + citation verifier."""

    def __init__(
        self,
        *,
        models_dir: Path | str = V2_MODELS_DIR,
        embedder: MiniLMEmbedder | None = None,
        tau_sop: float = 0.032,
        enforce_offline: bool = True,
    ) -> None:
        if enforce_offline:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            os.environ["TOKENIZERS_PARALLELISM"] = "false"

        mdir = Path(models_dir)
        self.embedder: MiniLMEmbedder = (
            embedder if embedder is not None else MiniLMEmbedder(local_files_only=True)
        )
        self.gatekeeper: GatekeeperV2 = GatekeeperV2.load(mdir / "v2_gatekeeper.joblib")
        self.router: ActiveClusterRouterV2 = ActiveClusterRouterV2.load(mdir / "v2_cluster_router.joblib")
        self.priority: OrdinalPriorityEngineV2 = OrdinalPriorityEngineV2.load(mdir / "v2_priority_ordinal.joblib")
        self.kb: dict[str, Any] = load_sop_kb_v2()
        sop_cfg_path = mdir / "v2_sop_config.json"
        if sop_cfg_path.is_file():
            tau_sop = float(json.loads(sop_cfg_path.read_text(encoding="utf-8")).get("tau_sop", tau_sop))
        self.sop_rag: HybridSOPRAGv2 = HybridSOPRAGv2(self.kb, embedder=self.embedder, tau_sop=tau_sop)

    def process_one(
        self,
        subject: str | None,
        body: str | None,
        *,
        eval_now: str | None = None,
    ) -> PipelineResultV2:
        t0 = time.perf_counter()
        pre = preprocess_email_v2(subject, body)
        emb = np.asarray(self.embedder.encode([pre.combined_text])[0], dtype=np.float32)
        ling_vec = pre.signals.to_vector()

        gate_decision, is_it, prob_it = self.gatekeeper.predict_one_3way(pre.combined_text, emb, ling_vec)
        if not is_it:
            return PipelineResultV2(
                is_it=False,
                gatekeeper_prob_it=prob_it,
                department=None,
                routing_status="FILTERED_NON_IT",
                routing=None,
                priority=None,
                sop_draft=None,
                grounding=None,
                preprocessed=pre,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                gate_decision=gate_decision,
            )

        route_res = self.router.predict_one(pre.masked_subject, pre.masked_body, pre.combined_text, emb)
        prio_res = self.priority.predict_one(pre.combined_text, emb, pre.signals)
        draft_res = self.sop_rag.retrieve_and_draft(
            masked_query=pre.combined_text,
            query_embedding=emb,
            routed_dept=route_res.predicted_dept,
            routing_status=route_res.routing_status,
            signals=pre.signals,
            slots=pre.slots,
            subcluster_keywords=route_res.matched_subcluster_keywords,
            eval_now=eval_now,
        )
        now_iso = eval_now or self.sop_rag.default_eval_now
        grounding = verify_draft_grounding(draft_res, self.kb, route_res.predicted_dept, now_iso)
        return PipelineResultV2(
            is_it=True,
            gatekeeper_prob_it=prob_it,
            department=route_res.predicted_dept,
            routing_status=route_res.routing_status,
            routing=route_res,
            priority=prio_res,
            sop_draft=draft_res,
            grounding=grounding,
            preprocessed=pre,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            gate_decision=gate_decision,
        )
