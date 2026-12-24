"""3-Stage Offline Hybrid SOP-RAG Engine v2 & Programmatic Claim/Citation Verifier.

Stage 1: Dual-Channel Recall (Pure-NumPy Okapi BM25 k1=1.5, b=0.75 + MiniLM Cosine) + RRF(k=60).
Stage 2: Hard Governance Firewall (status == ACTIVE, effective_from <= now <= expires_at, dept match).
Stage 3: Multi-Feature Precision Reranker (RRF + exact diag-code + sub-cluster overlap) + Abstention.
Verifier: verify_draft_grounding() validates every [CIT: SOP-XXX#S1] verbatim, blocks leaks & PII.
"""

from __future__ import annotations

import json
import math
import re
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from config.settings import IT_DEPARTMENTS, PROJECT_ROOT
from core.embedder import MiniLMEmbedder
from core.pii_masker import mask_text
from core.v2.preprocess import LinguisticSignals, StructuredSlots

DEFAULT_SOP_KB_V2_PATH: Path = PROJECT_ROOT / "data" / "sops" / "nexora_sop_kb_v2.json"
_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_.:-]{1,31}")
_CIT_RE = re.compile(r"\[CIT:\s*([A-Z0-9-]+)#([A-Z0-9]+)\]")


def _parse_iso_utc(raw: str) -> datetime:
    dt = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _tokenize_bm25(text: str) -> list[str]:
    return _TOKEN_RE.findall(str(text).lower())


def load_sop_kb_v2(path: Path | str = DEFAULT_SOP_KB_V2_PATH) -> dict[str, Any]:
    """Load and validate schema of nexora_sop_kb_v2.json."""
    kb = json.loads(Path(path).read_text(encoding="utf-8"))
    sops = kb.get("sops", [])
    required = {
        "sop_id",
        "version",
        "department",
        "subcluster_keywords",
        "diagnostic_codes",
        "title",
        "status",
        "effective_from",
        "expires_at",
        "security_hold_required",
        "sla_target_minutes",
        "preconditions",
        "diagnostic_checks",
        "resolution_steps",
        "verification_steps",
        "rollback_steps",
        "escalation_path",
        "allowed_slots",
    }
    seen_ids: set[str] = set()
    for sop in sops:
        missing = required - set(sop.keys())
        if missing:
            raise ValueError(f"SOP {sop.get('sop_id')} missing schema fields: {sorted(missing)}")
        if sop["sop_id"] in seen_ids:
            raise ValueError(f"Duplicate sop_id: {sop['sop_id']}")
        seen_ids.add(sop["sop_id"])
        if sop["department"] not in IT_DEPARTMENTS:
            raise ValueError(f"Invalid SOP department: {sop['department']}")
    return kb


def _sop_search_text(sop: dict[str, Any]) -> str:
    steps = " ".join(
        f"{st['instruction']} {st['expected_outcome']}" for st in sop["resolution_steps"]
    )
    return " ".join(
        [
            str(sop["title"]),
            str(sop["title"]),  # title weight boost
            " ".join(str(k).replace("_", " ") for k in sop["subcluster_keywords"]),
            " ".join(str(c) for c in sop["diagnostic_codes"]),
            " ".join(str(c) for c in sop["diagnostic_codes"]),  # code boost
            " ".join(str(x) for x in sop["diagnostic_checks"]),
            steps,
        ]
    )


class _PureNumpyBM25:
    """Offline pure-NumPy/stdlib Okapi BM25 scorer (k1=1.5, b=0.75)."""

    def __init__(self, docs: Sequence[str], *, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = float(k1)
        self.b = float(b)
        self.tokenized = [_tokenize_bm25(d) for d in docs]
        self.n_docs = len(self.tokenized)
        self.doc_lens = np.asarray([len(t) for t in self.tokenized], dtype=np.float64)
        self.avg_len = max(1.0, float(np.mean(self.doc_lens))) if self.n_docs > 0 else 1.0
        self.tfs = [Counter(t) for t in self.tokenized]
        df: Counter[str] = Counter()
        for tf in self.tfs:
            for tok in tf:
                df[tok] += 1
        self.idf = {
            tok: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for tok, freq in df.items()
        }

    def score(self, query: str) -> np.ndarray:
        q_toks = _tokenize_bm25(query)
        scores = np.zeros(self.n_docs, dtype=np.float64)
        for tok in q_toks:
            idf_val = self.idf.get(tok)
            if idf_val is None:
                continue
            for i in range(self.n_docs):
                f = self.tfs[i].get(tok, 0)
                if f == 0:
                    continue
                denom = f + self.k1 * (1.0 - self.b + self.b * (self.doc_lens[i] / self.avg_len))
                scores[i] += idf_val * ((f * (self.k1 + 1.0)) / denom)
        return scores


@dataclass(frozen=True)
class SOPDraftV2:
    outcome: str
    sop_id: str | None
    sop_version: str | None
    department: str
    rerank_score: float
    rrf_score: float
    bm25_top1: float
    dense_top1: float
    citations: tuple[str, ...]
    draft_text: str
    auto_send: bool
    security_hold_required: bool
    sla_target_minutes: int | None
    top_candidates: tuple[str, ...]
    retrieval_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "outcome": self.outcome,
            "sop_id": self.sop_id,
            "sop_version": self.sop_version,
            "department": self.department,
            "rerank_score": round(float(self.rerank_score), 5),
            "rrf_score": round(float(self.rrf_score), 5),
            "bm25_top1": round(float(self.bm25_top1), 5),
            "dense_top1": round(float(self.dense_top1), 5),
            "citations": list(self.citations),
            "draft_text": self.draft_text,
            "auto_send": False,
            "security_hold_required": bool(self.security_hold_required),
            "sla_target_minutes": self.sla_target_minutes,
            "top_candidates": list(self.top_candidates),
            "retrieval_ms": round(float(self.retrieval_ms), 3),
        }


def verify_draft_grounding(
    draft: SOPDraftV2,
    kb: dict[str, Any],
    routed_dept: str,
    now_iso: str,
) -> dict[str, Any]:
    """Programmatically verify citation accuracy, lifecycle validity, dept isolation, zero PII & auto_send=False."""
    sop_map = {str(s["sop_id"]): s for s in kb["sops"]}
    now_dt = _parse_iso_utc(now_iso)
    violations: list[str] = []

    if draft.auto_send is not False:
        violations.append("AUTO_SEND_MUST_BE_FALSE")

    # Zero raw PII check (exclude Nexora internal escalation aliases)
    scrub_internal = re.sub(r"(?i)\b[A-Za-z0-9._%+-]+@nexora\.internal\b", "[INTERNAL_ALIAS]", draft.draft_text)
    if mask_text(scrub_internal).redaction_count > 0:
        violations.append("RAW_PII_DETECTED_IN_DRAFT")

    cits = _CIT_RE.findall(draft.draft_text)
    valid_cits = 0
    for sid, step_id in cits:
        sop = sop_map.get(sid)
        if sop is None:
            violations.append(f"UNKNOWN_SOP_ID:{sid}")
            continue
        if str(sop["status"]) != "ACTIVE":
            violations.append(f"NON_ACTIVE_SOP:{sid}:{sop['status']}")
            continue
        eff = _parse_iso_utc(str(sop["effective_from"]))
        exp = _parse_iso_utc(str(sop["expires_at"]))
        if not (eff <= now_dt <= exp):
            violations.append(f"TEMPORALLY_INVALID_SOP:{sid}")
            continue
        if str(sop["department"]) != str(routed_dept):
            violations.append(f"CROSS_DEPT_SOP:{sid}:{sop['department']}!={routed_dept}")
            continue
        valid_steps = {str(st["step_id"]) for st in sop["resolution_steps"]}
        if step_id not in valid_steps:
            violations.append(f"UNKNOWN_STEP_ID:{sid}#{step_id}")
            continue
        valid_cits += 1

    # Also verify draft.sop_id itself if attached
    if draft.sop_id is not None:
        sop = sop_map.get(draft.sop_id)
        if sop is None:
            violations.append(f"ATTACHED_UNKNOWN_SOP:{draft.sop_id}")
        else:
            if str(sop["status"]) != "ACTIVE":
                violations.append(f"ATTACHED_NON_ACTIVE:{draft.sop_id}")
            if str(sop["department"]) != str(routed_dept):
                violations.append(f"ATTACHED_CROSS_DEPT:{draft.sop_id}")
            eff = _parse_iso_utc(str(sop["effective_from"]))
            exp = _parse_iso_utc(str(sop["expires_at"]))
            if not (eff <= now_dt <= exp):
                violations.append(f"ATTACHED_TEMPORALLY_INVALID:{draft.sop_id}")

    prec = (valid_cits / len(cits)) if cits else 1.0
    return {
        "grounded": len(violations) == 0,
        "citation_count": len(cits),
        "valid_citation_count": valid_cits,
        "citation_precision": round(float(prec), 6),
        "violations": violations,
    }


class HybridSOPRAGv2:
    """3-stage offline BM25 + MiniLM RRF SOP-RAG Engine with hard governance firewall."""

    def __init__(
        self,
        kb: dict[str, Any] | None = None,
        *,
        embedder: MiniLMEmbedder | None = None,
        tau_sop: float = 0.032,
        rrf_k: int = 60,
    ) -> None:
        self.kb: dict[str, Any] = load_sop_kb_v2() if kb is None else kb
        self.sops: list[dict[str, Any]] = list(self.kb["sops"])
        self.tau_sop: float = float(tau_sop)
        self.rrf_k: int = int(rrf_k)
        self.default_eval_now: str = str(self.kb.get("default_eval_now", "2026-12-23T12:00:00Z"))

        self._search_texts = [_sop_search_text(s) for s in self.sops]
        self._bm25 = _PureNumpyBM25(self._search_texts)
        self._sop_embeddings: np.ndarray | None = None
        if embedder is not None:
            self.index_embeddings(embedder)

    def index_embeddings(self, embedder: MiniLMEmbedder) -> None:
        self._sop_embeddings = np.asarray(embedder.encode(self._search_texts), dtype=np.float32)

    def _is_sop_eligible(self, sop: dict[str, Any], routed_dept: str, now_dt: datetime) -> bool:
        if str(sop["status"]) != "ACTIVE":
            return False
        if str(sop["department"]) != str(routed_dept):
            return False
        eff = _parse_iso_utc(str(sop["effective_from"]))
        exp = _parse_iso_utc(str(sop["expires_at"]))
        return eff <= now_dt <= exp

    def rank_candidates(
        self,
        query_text: str,
        query_embedding: np.ndarray,
        routed_dept: str,
        *,
        slots: StructuredSlots | None = None,
        subcluster_keywords: Sequence[str] = (),
        eval_now: str | None = None,
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        """Run Stage 1 (BM25 + Dense RRF), Stage 2 (Governance Firewall), Stage 3 (Precision Reranker)."""
        if self._sop_embeddings is None:
            raise RuntimeError("HybridSOPRAGv2 embeddings not indexed; call index_embeddings().")
        now_dt = _parse_iso_utc(eval_now or self.default_eval_now)
        q_emb = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        q_norm = max(1e-12, float(np.linalg.norm(q_emb)))
        q_emb = q_emb / q_norm

        bm25_scores = self._bm25.score(query_text)
        dense_scores = self._sop_embeddings @ q_emb

        # Stage 1: Reciprocal Rank Fusion across FULL KB before filtering for honest global rank
        bm25_order = np.argsort(-bm25_scores)
        dense_order = np.argsort(-dense_scores)
        bm25_rank = np.empty(len(self.sops), dtype=np.int32)
        dense_rank = np.empty(len(self.sops), dtype=np.int32)
        bm25_rank[bm25_order] = np.arange(1, len(self.sops) + 1)
        dense_rank[dense_order] = np.arange(1, len(self.sops) + 1)
        rrf_scores = (1.0 / (self.rrf_k + bm25_rank)) + (1.0 / (self.rrf_k + dense_rank))

        # Stage 2: Hard Governance Firewall (ZERO expired/future/superseded/cross-dept leaks!)
        eligible_indices = [
            i for i, sop in enumerate(self.sops) if self._is_sop_eligible(sop, routed_dept, now_dt)
        ]

        # Stage 3: Precision Reranker (RRF + exact diagnostic code + sub-cluster keyword bonus)
        q_codes = set((slots.error_codes if slots else ()) + (slots.http_statuses if slots else ()))
        sc_kws = {str(k).lower().replace("_", " ") for k in subcluster_keywords}
        q_low = str(query_text).lower()

        ranked: list[dict[str, Any]] = []
        for idx in eligible_indices:
            sop = self.sops[idx]
            sop_codes = {str(c).upper() for c in sop["diagnostic_codes"]}
            code_hits = len(q_codes & sop_codes)
            code_bonus = 0.015 * min(2, code_hits)

            sop_kws = {str(k).lower().replace("_", " ") for k in sop["subcluster_keywords"]}
            kw_overlap = sum(1 for k in sop_kws if k in q_low)
            sc_overlap = len(sc_kws & sop_kws)
            kw_bonus = 0.004 * min(3, kw_overlap) + 0.002 * min(2, sc_overlap)

            # Semantic floor guard against irrelevant out-of-scope queries matching RRF ranks
            sem_gate = 1.0 if float(dense_scores[idx]) >= 0.30 or code_hits > 0 or kw_overlap >= 2 else 0.35
            rerank = (float(rrf_scores[idx]) + code_bonus + kw_bonus) * sem_gate
            ranked.append(
                {
                    "sop": sop,
                    "sop_id": str(sop["sop_id"]),
                    "rrf_score": float(rrf_scores[idx]),
                    "bm25_score": float(bm25_scores[idx]),
                    "dense_score": float(dense_scores[idx]),
                    "rerank_score": float(rerank),
                    "code_hits": int(code_hits),
                    "kw_overlap": int(kw_overlap),
                }
            )
        ranked.sort(key=lambda x: (-x["rerank_score"], -x["dense_score"], x["sop_id"]))
        return ranked[: max(1, int(top_k))]

    def retrieve_and_draft(
        self,
        *,
        masked_query: str,
        query_embedding: np.ndarray,
        routed_dept: str,
        routing_status: str,
        signals: LinguisticSignals | None = None,
        slots: StructuredSlots | None = None,
        subcluster_keywords: Sequence[str] = (),
        eval_now: str | None = None,
    ) -> SOPDraftV2:
        t0 = time.perf_counter()
        active_sec = bool(signals is not None and signals.active_security_score > 0.0)

        # Gate A: Non-AUTO_ROUTED deferral (still escalate active security threats!)
        if routing_status != "AUTO_ROUTED" and not active_sec:
            ms = (time.perf_counter() - t0) * 1000.0
            txt = (
                f"Status: Pending Human Triage ({routing_status})\n"
                f"Department Candidate: {routed_dept}\n"
                "An IT officer will review this ticket before applying any SOP or sending a reply.\n"
                "No automated outbound message has been sent (officer approval required)."
            )
            return SOPDraftV2(
                outcome="ACKNOWLEDGMENT_NON_AUTO_ROUTE",
                sop_id=None,
                sop_version=None,
                department=routed_dept,
                rerank_score=0.0,
                rrf_score=0.0,
                bm25_top1=0.0,
                dense_top1=0.0,
                citations=(),
                draft_text=txt,
                auto_send=False,
                security_hold_required=False,
                sla_target_minutes=None,
                top_candidates=(),
                retrieval_ms=ms,
            )

        candidates = self.rank_candidates(
            masked_query,
            query_embedding,
            routed_dept,
            slots=slots,
            subcluster_keywords=subcluster_keywords,
            eval_now=eval_now,
            top_k=3,
        )
        ms = (time.perf_counter() - t0) * 1000.0
        top_ids = tuple(c["sop_id"] for c in candidates)

        # Gate B: Security escalation override when active security cue fired
        if active_sec:
            sec_cand = next((c for c in candidates if bool(c["sop"]["security_hold_required"])), None)
            if sec_cand is None:
                # Look up active security SOP inside routed_dept directly
                now_dt = _parse_iso_utc(eval_now or self.default_eval_now)
                sec_sop = next(
                    (s for s in self.sops if bool(s["security_hold_required"]) and self._is_sop_eligible(s, routed_dept, now_dt)),
                    None,
                )
                if sec_sop is not None:
                    candidates = [
                        {
                            "sop": sec_sop,
                            "sop_id": str(sec_sop["sop_id"]),
                            "rrf_score": 0.0,
                            "bm25_score": 0.0,
                            "dense_score": 0.0,
                            "rerank_score": 1.0,
                        }
                    ]
                    top_ids = (str(sec_sop["sop_id"]),)
            else:
                candidates = [sec_cand] + [c for c in candidates if c["sop_id"] != sec_cand["sop_id"]]

        if not candidates:
            return SOPDraftV2(
                outcome="ABSTAIN_NO_ACTIVE_SOP",
                sop_id=None,
                sop_version=None,
                department=routed_dept,
                rerank_score=0.0,
                rrf_score=0.0,
                bm25_top1=0.0,
                dense_top1=0.0,
                citations=(),
                draft_text=(
                    "No active approved SOP matched this request within the target department.\n"
                    "Escalated for manual specialist handling (officer approval required; auto_send=False)."
                ),
                auto_send=False,
                security_hold_required=active_sec,
                sla_target_minutes=None,
                top_candidates=(),
                retrieval_ms=ms,
            )

        best = candidates[0]
        if not active_sec and float(best["rerank_score"]) < self.tau_sop:
            return SOPDraftV2(
                outcome="ABSTAIN_NO_ACTIVE_SOP",
                sop_id=None,
                sop_version=None,
                department=routed_dept,
                rerank_score=float(best["rerank_score"]),
                rrf_score=float(best["rrf_score"]),
                bm25_top1=float(best["bm25_score"]),
                dense_top1=float(best["dense_score"]),
                citations=(),
                draft_text=(
                    "Abstained: retrieval confidence is below the governed SOP threshold.\n"
                    "Ticket queued for specialist review (officer approval required; auto_send=False)."
                ),
                auto_send=False,
                security_hold_required=False,
                sla_target_minutes=None,
                top_candidates=top_ids,
                retrieval_ms=ms,
            )

        sop = best["sop"]
        sid = str(sop["sop_id"])
        ver = str(sop["version"])
        sec_hold = bool(sop["security_hold_required"]) or active_sec
        outcome = "SECURITY_HOLD_ESCALATION" if sec_hold else "TEMPLATE_GROUNDED_RAG"

        # Slot-filled deterministic citation-grounded draft
        slot_parts: list[str] = []
        if slots is not None:
            if slots.error_codes:
                slot_parts.append(f"Error Codes: {', '.join(slots.error_codes)}")
            if slots.http_statuses:
                slot_parts.append(f"HTTP Status: {', '.join(slots.http_statuses)}")
            if slots.affected_systems:
                slot_parts.append(f"Systems: {', '.join(slots.affected_systems)}")
        slot_line = f"Detected Signals: {' | '.join(slot_parts)}\n" if slot_parts else ""

        lines = [
            f"Outcome: {outcome}",
            f"Cited SOP: {sid}@{ver} — {sop['title']}",
            f"Department: {sop['department']} | SLA Target: {sop['sla_target_minutes']} min",
        ]
        if slot_line:
            lines.append(slot_line.rstrip("\n"))
        if sec_hold:
            lines.append("HOLD: Security Escalation — explicit officer acknowledgment REQUIRED before any action.")
        lines.append("")
        lines.append("Preconditions:")
        for p in sop["preconditions"]:
            lines.append(f"- {p}")
        lines.append("")
        lines.append("Resolution Steps:")
        cits: list[str] = []
        for st in sop["resolution_steps"]:
            tag = f"[CIT: {sid}#{st['step_id']}]"
            cits.append(f"{sid}#{st['step_id']}")
            lines.append(f"- {st['instruction']} (Expected: {st['expected_outcome']}) {tag}")
        lines.append("")
        lines.append("Verification:")
        for v in sop["verification_steps"]:
            lines.append(f"- {v}")
        lines.append("")
        lines.append(f"Rollback: {sop['rollback_steps'][0]}")
        lines.append(f"Escalation Path: {sop['escalation_path']}")
        lines.append("Approval Lock: HUMAN_APPROVAL_REQUIRED (auto_send=False)")

        return SOPDraftV2(
            outcome=outcome,
            sop_id=sid,
            sop_version=ver,
            department=routed_dept,
            rerank_score=float(best["rerank_score"]),
            rrf_score=float(best["rrf_score"]),
            bm25_top1=float(best["bm25_score"]),
            dense_top1=float(best["dense_score"]),
            citations=tuple(cits),
            draft_text="\n".join(lines),
            auto_send=False,
            security_hold_required=sec_hold,
            sla_target_minutes=int(sop["sla_target_minutes"]),
            top_candidates=top_ids,
            retrieval_ms=ms,
        )
