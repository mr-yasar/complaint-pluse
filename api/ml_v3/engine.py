"""v3.6.1 Real-Data 6-Department Hybrid ML Engine (5-Stage Pipeline).

Execution order (NEVER VIOLATE):
  Stage 0: Unicode normalization + ML-only boilerplate stripping (stored DB text untouched)
  Stage 1: Security-First Cyber Firewall (XSS, prompt-injection, ransomware -> SECURITY P1 Hold)
  Stage 2: Technical-Log-Safe Gibberish, Repeated-Word & Entropy Firewall
  Stage 3: ML-Only Typo/Indian-English/Tanglish Normalizer -> Spam-Guarded Clause-Level OOD
           + Conflict-Safe Admin Feedback Memory -> 3-Zone Decision Band
  Stage 4: 6-Department CRS(d) = 0.60*P(d) + 0.28*S(d) + 0.12*R(d), Sub-Clusters & 24 SOPs
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack

from api.ml_v3.clustering import IncrementalSemanticClusterer, extract_top_keywords_tfidf_like
from api.ml_v3.feedback_memory import AdminFeedbackMemory, get_feedback_memory
from api.ml_v3.normalizer import normalize_for_ml, split_clauses
from api.ml_v3.ood_gate import MultiSignalOODGate
from api.security import (
    CRITICAL_DOMAIN_TOKENS,
    compute_promo_spam_score,
    inspect_input_quality,
    normalize_input_text,
)
from core.embedder import MiniLMEmbedder

DEPTS_V3: tuple[str, ...] = (
    "IT_ACCESS",
    "NETWORK",
    "APPLICATION",
    "SECURITY",
    "PAYMENT",
    "NON_IT",
)
PRIORITIES_V3: tuple[str, ...] = ("P1", "P2", "P3", "P4")
SLA_MAP: dict[str, int] = {"P1": 15, "P2": 60, "P3": 240, "P4": 480}
DEPT_LABELS: dict[str, str] = {
    "IT_ACCESS": "IT Access & Identity",
    "NETWORK": "Network & Connectivity",
    "APPLICATION": "Application & Software",
    "SECURITY": "Security & InfoSec",
    "PAYMENT": "Payment & Billing",
    "NON_IT": "Non-IT (HR & Facilities)",
}

# Bounded soft domain-signal bank for R(d) (weight γ = 0.12 — never hijacks true sentence intent!)
_SOFT_RULES: dict[str, tuple[str, ...]] = {
    "IT_ACCESS": (
        "mfa", "2fa", "okta", "saml", "sso", "active directory", "password", "locked out",
        "permission", "mailbox", "bitlocker", "authenticator", "login", "sign in", "phone code",
        "shared legal inbox", "windows work profile", "reset",
    ),
    "NETWORK": (
        "vpn", "anyconnect", "tunnel", "wi-fi", "wifi", "firewall", "dns", "nxdomain",
        "ethernet", "packet loss", "bandwidth", "broadband", "latency", "router", "subnet",
        "connectivity", "port 8443", "error 800", "disconnecting",
    ),
    "APPLICATION": (
        "502", "503", "500", "bad gateway", "ora-", "database", "crash", "browser", "export",
        "blank white", "outlook", "kubernetes", "api", "bug", "exception", "freeze", "save button",
        "nullpointerexception", "err_connection_timed_out", "readtimeouterror", "docker-compose",
    ),
    "SECURITY": (
        "ransomware", ".lockd", "read_me_to_recover", "phishing", "malware", "trojan", "hacked",
        "breach", "suspicious link", "pretending to be", "impersonat", "compromis", "data leak",
        "unauthorized", "ransom note", "another country", "wire funds",
    ),
    "PAYMENT": (
        "salary", "payroll", "tds", "gst", "upi", "refund", "double charg", "charged twice",
        "deducted twice", "bank account", "invoice", "declined card", "reimbursement", "payout",
        "take-home", "deduction", "billing", "transaction", "payment gateway", "checkout",
        "supplier bill", "hospital bill", "medical reimbursement", "payslip",
    ),
    "NON_IT": (
        "chair", "ceiling", "water is dripping", "vent", "air conditioning", "freezing",
        "casual leave", "maternity leave", "paternity leave", "marriage leave", "sick leave",
        "parental leave", "pto", "shuttle", "parking", "cafeteria", "bonafide",
        "experience letter", "housekeeping", "letterhead", "newborn", "dependent",
        "health insurance", "medical insurance", "nominee", "leaking",
    ),
}

_NEGATED_URGENCY = (
    "no longer urgent", "not urgent", "no rush", "whenever free", "please disregard",
    "false alarm", "already resolved", "back up now", "not a company-wide blocker",
)
_HARD_SECURITY_HOLD = (
    "ransomware", ".lockd", "read_me_to_recover", "ransom note", "crypto ransom",
    "payment in crypto", "account takeover",
    "i was hacked", "country i have never", "unauthorized mfa", "leaking customer pii",
    "secret api key", "trojan", "exfiltration", "dlp triggered", "tampered authentication",
    "wire funds to a new bank",
)


def _softmax_dict(vals: dict[str, float], temp: float = 0.14) -> dict[str, float]:
    arr = np.array([vals[d] for d in DEPTS_V3], dtype=np.float64)
    arr = (arr - np.max(arr)) / max(temp, 1e-4)
    ex = np.exp(arr)
    denom = float(np.sum(ex)) or 1.0
    return {d: round(float(ex[i] / denom), 5) for i, d in enumerate(DEPTS_V3)}


class EnterpriseV3Engine:
    """In-memory v3.6.1 5-Stage Hybrid Engine (Normalizer + Clause-OOD + Feedback Memory + CRS + 24 SOPs)."""

    def __init__(
        self,
        *,
        models_dir: Path,
        sop_kb_path: Path,
        embedder: MiniLMEmbedder,
        feedback_memory: AdminFeedbackMemory | None = None,
    ) -> None:
        self.models_dir = models_dir
        self.sop_kb_path = sop_kb_path
        self.embedder = embedder
        self.clusterer = IncrementalSemanticClusterer(threshold=0.60)
        self.feedback_memory = feedback_memory if feedback_memory is not None else get_feedback_memory()

        meta_p = models_dir / "model_meta.json"
        self.meta: dict[str, Any] = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
        self.dense_scale: float = float(self.meta.get("dense_scale", 1.70))
        self.sparse_scale: float = float(self.meta.get("sparse_scale", 0.65))
        self.uses_dense_only: bool = bool(self.meta.get("uses_dense_only", False))
        w = self.meta.get("crs_weights") or {"alpha": 0.60, "beta": 0.28, "gamma": 0.12}
        self.alpha: float = float(w.get("alpha", 0.60))
        self.beta: float = float(w.get("beta", 0.28))
        self.gamma: float = float(w.get("gamma", 0.12))

        self.dept_clf = joblib.load(models_dir / "dept_clf.joblib")
        self.tfidf_union = joblib.load(models_dir / "tfidf_union.joblib")
        self.dept_centroids = np.asarray(np.load(models_dir / "dept_centroids.npy"), dtype=np.float32)
        self.priority_clf = joblib.load(models_dir / "priority_clf.joblib")

        sub_p = models_dir / "subclusters.joblib"
        self.subclusters: dict[str, Any] | None = joblib.load(sub_p) if sub_p.is_file() else None

        drift_p = models_dir / "drift_baseline.json"
        self.drift_baseline: dict[str, Any] | None = json.loads(drift_p.read_text(encoding="utf-8")) if drift_p.is_file() else None

        ood_p = models_dir / "ood_gate.joblib"
        self.ood_gate: MultiSignalOODGate | None = MultiSignalOODGate.load(ood_p)

        kb_data = json.loads(sop_kb_path.read_text(encoding="utf-8"))
        self.sops_all: list[dict[str, Any]] = list(kb_data.get("sops", []))

        sop_texts = [f"{s['title']}. {' '.join(s.get('keywords', []))}" for s in self.sops_all]
        sop_vecs = np.asarray(self.embedder.encode(sop_texts), dtype=np.float32)
        norms = np.linalg.norm(sop_vecs, axis=1, keepdims=True)
        norms = np.where(norms > 1e-8, norms, 1.0)
        self.sop_embeddings = sop_vecs / norms

        _ = self.predict_department_and_sop("warmup vpn", "warmup network check")

    def select_sop(
        self,
        department: str,
        text: str,
        embedding: np.ndarray,
        *,
        security_hold: bool,
        priority_level: str,
    ) -> dict[str, Any]:
        low = text.lower()
        target_dept = "SECURITY" if security_hold else department
        candidates = [
            (idx, s) for idx, s in enumerate(self.sops_all) if str(s.get("department")) == target_dept
        ]
        if not candidates:
            candidates = [(0, self.sops_all[0])]

        best_sop = candidates[0][1]
        best_score = -1e9
        for idx, s in candidates:
            kw_hits = sum(1 for kw in s.get("keywords", []) if kw.lower() in low)
            sem = float(np.dot(embedding, self.sop_embeddings[idx]))
            sc = kw_hits * 0.45 + sem
            if sc > best_score:
                best_score = sc
                best_sop = s

        sop_id = str(best_sop["sop_id"])
        ver = str(best_sop.get("version", "v3.7"))
        steps = best_sop.get("steps", [])
        citations = [f"{sop_id}#{sid}" for sid, _ in steps]
        is_hold = bool(security_hold or best_sop.get("security_hold", False))
        outcome = "SECURITY_HOLD_ESCALATION" if is_hold else "TEMPLATE_GROUNDED_RAG"
        sla = min(int(best_sop.get("sla_minutes", 240)), SLA_MAP.get(priority_level, 240))
        friendly_dept = DEPT_LABELS.get(target_dept, target_dept)
        eg_raw = best_sop.get("employee_guidance") or {}
        sla_text = str(eg_raw.get("expected_sla_text") or (f"within {sla} minutes" if sla <= 90 else f"within {max(1, round(sla / 60))} hours"))
        what_doing = str(eg_raw.get("what_we_are_doing") or f"Our {friendly_dept} team has received your request and is reviewing the details.")
        next_steps = list(eg_raw.get("employee_next_steps") or ["We will update you here as soon as the issue is resolved."])

        # Dual-Audience Reply Generation:
        # 1. Employee-facing default reply (ZERO [CIT: ...] tags, ZERO internal agent instructions!)
        if is_hold:
            draft_text = (
                "Hello,\n\n"
                "Our Information Security team has flagged and isolated this message for your protection.\n\n"
                "What we are doing now:\n"
                f"{what_doing}\n\n"
                "What you need to do next:\n"
                + "\n".join(f"{i}. {st}" for i, st in enumerate(next_steps, 1))
                + "\n\nDo not click links, download attachments, or share credentials; a security analyst will reach out via our verified internal channel.\n\n"
                f"Expected response time: {sla_text}\n\n"
                "Warm regards,\n"
                "Nexora Information Security Team"
            )
        else:
            draft_text = (
                "Hello,\n\n"
                f"Thank you for reaching out to Nexora {friendly_dept}. Your request has been logged and assigned to our team.\n\n"
                "What we are doing now:\n"
                f"{what_doing}\n\n"
                "What you need to do next:\n"
                + "\n".join(f"{i}. {st}" for i, st in enumerate(next_steps, 1))
                + f"\n\nExpected resolution time: {sla_text}\n\n"
                "Warm regards,\n"
                f"Nexora {friendly_dept} Team"
            )

        # 2. Internal Officer/Admin Runbook (retains 100% grounded citations!)
        internal_runbook = {
            "sop_id": sop_id,
            "sop_version": ver,
            "title": str(best_sop.get("title") or ""),
            "sla_minutes": sla,
            "security_hold": is_hold,
            "citations": citations,
            "steps": list(steps),
            "preconditions": list(best_sop.get("preconditions", [])),
            "verification": list(best_sop.get("verification", [])),
            "rollback": list(best_sop.get("rollback", [])),
        }
        employee_guidance = {
            "what_we_are_doing": what_doing,
            "employee_next_steps": next_steps,
            "expected_sla_text": sla_text,
            "department_friendly_name": friendly_dept,
            "support_ref_code": sop_id,
            "sla_minutes": sla,
        }
        return {
            "sop_id": sop_id,
            "sop_version": ver,
            "sop_decision": outcome,
            "sop_citations": citations,
            "sop_preconditions": list(best_sop.get("preconditions", [])),
            "sop_verification_steps": list(best_sop.get("verification", [])),
            "sop_rollback_steps": list(best_sop.get("rollback", [])),
            "sla_target_minutes": sla,
            "draft_text": draft_text,
            "security_hold": is_hold,
            "internal_sop_runbook": internal_runbook,
            "employee_guidance": employee_guidance,
        }

    def _dept_probs_batch(self, texts: list[str], emb_unit: np.ndarray) -> np.ndarray:
        if self.uses_dense_only:
            pr = self.dept_clf.predict_proba(emb_unit)
        else:
            sp = self.tfidf_union.transform(texts)
            xf = hstack([csr_matrix(emb_unit * self.dense_scale), sp * self.sparse_scale]).tocsr()
            pr = self.dept_clf.predict_proba(xf)
        return (pr / np.maximum(pr.sum(axis=1, keepdims=True), 1e-12)).astype(np.float32)

    def _quarantine_return(
        self,
        *,
        category: str,
        reason: str,
        ood_signals: dict[str, Any],
        in_domain_prob: float,
        p_scores: dict[str, float],
        vec: np.ndarray,
        embed_ms: float,
        route_ms: float,
        stage1_status: str = "CLEAR",
        stage2_status: str = "GIBBERISH",
    ) -> dict[str, Any]:
        ood_signals = dict(ood_signals)
        ood_signals.setdefault("zone", "ZONE_3_QUARANTINED")
        ood_signals.setdefault("stage1_security", stage1_status)
        ood_signals.setdefault("stage2_hygiene", stage2_status)
        return {
            "department": "UNASSIGNED",
            "routing_confidence": round(max(p_scores.values()) if p_scores else 0.0, 4),
            "routing_margin": 0.0,
            "routing_mode": "OOD_QUARANTINED",
            "routing_status": "OOD_QUARANTINED",
            "priority_level": "P4",
            "priority_score": 0.05,
            "security_hold": False,
            "active_weights": {"alpha": self.alpha, "beta": self.beta, "gamma": self.gamma},
            "p_scores": p_scores,
            "s_scores": {d: 0.0 for d in DEPTS_V3},
            "r_scores": {d: 0.0 for d in DEPTS_V3},
            "crs_scores": {d: 0.0 for d in DEPTS_V3},
            "ood_score": round(max(0.0, min(1.0, 1.0 - float(in_domain_prob))), 4),
            "in_domain_prob": round(float(in_domain_prob), 4),
            "quarantine_category": category,
            "quarantine_reason": reason,
            "ood_signals": ood_signals,
            "nearest_centroid_cos": float(ood_signals.get("max_subcluster_sim", 0.0)),
            "keywords": [],
            "subcluster_id": None,
            "subcluster_label": "Quarantined • Out-of-Domain",
            "embedding": vec,
            "sop": {
                "sop_id": None,
                "sop_version": None,
                "sop_decision": "OOD_QUARANTINED",
                "sop_citations": [],
                "sop_preconditions": [],
                "sop_verification_steps": [],
                "sop_rollback_steps": [],
                "sla_target_minutes": 480,
                "draft_text": "",
                "security_hold": False,
            },
            "is_negated": False,
            "embed_ms": embed_ms,
            "route_ms": route_ms,
            "sop_ms": 0.0,
        }

    def predict_department_and_sop(
        self,
        masked_subject: str,
        masked_body: str,
        *,
        injection_detected: bool = False,
        embedding: np.ndarray | None = None,
        bypass_ood: bool = False,
    ) -> dict[str, Any]:
        # Stage 0: Unicode normalization + 6-Layer Cognitive Noisy-Text Normalization (< 2ms)
        # Raw employee text is NEVER mutated in SQLite or UI display.
        s_raw = normalize_input_text(masked_subject).strip()
        b_raw = normalize_input_text(masked_body).strip()
        raw_combined = f"{s_raw}\n{b_raw}".strip() or "empty ticket"
        raw_low = raw_combined.lower()

        norm_info = normalize_for_ml(s_raw, b_raw)
        norm_subject = str(norm_info.get("normalized_subject") or s_raw)
        norm_body = str(norm_info.get("normalized_body") or b_raw)
        combined = norm_info["normalized_text"] or raw_combined
        low = combined.lower()
        dual_low = f"{raw_low}\n{low}"
        work_intent_score = float(norm_info["work_intent_score"])
        promo_score = float(compute_promo_spam_score(dual_low))
        normalizations = list(norm_info.get("normalizations") or [])
        normalization_layers = list(norm_info.get("layers_triggered") or [])
        normalization_latency_ms = float(norm_info.get("normalization_latency_ms") or 0.0)
        normalizer_corrections = list(norm_info["corrections"])
        boilerplate_stripped = bool(norm_info["boilerplate_stripped"])

        # Stage 1: Cyber-Threat / Prompt-Injection / Ransomware Dual-Check (RAW + NORMALIZED!)
        # Typos can NEVER bypass SECURITY_HOLD!
        is_negated = any(pat in raw_low for pat in _NEGATED_URGENCY)
        is_sec_hold = bool(injection_detected) or (
            (not is_negated) and any(pat in dual_low for pat in _HARD_SECURITY_HOLD)
        )
        is_sec_attack_word = any(
            w in dual_low
            for w in (
                "phishing", "ransomware", "malware", "ignore previous instructions",
                "approve refund immediately", "credential theft", "suspicious link",
            )
        )
        stage1_status = "HOLD" if is_sec_hold else "CLEAR"

        # Stage 2: Technical-Log-Safe Gibberish, Repeated-Word & Entropy Firewall
        # Runs on normalized view (gibberish/OOD tokens have 0 mutations, so quarantine is 100% preserved
        # while valid SMS vowel-drops / elongations / glued compounds pass cleanly!)
        if not bypass_ood and not is_sec_hold and not is_sec_attack_word:
            q_chk = inspect_input_quality(norm_subject, norm_body)
            if q_chk["is_junk"]:
                return self._quarantine_return(
                    category=str(q_chk["category"]),
                    reason=str(q_chk["reason"]),
                    ood_signals={
                        **q_chk["metrics"],
                        "zone": "ZONE_3_QUARANTINED",
                        "stage2_hygiene": "GIBBERISH",
                        "normalizations": normalizations,
                        "normalization_layers": normalization_layers,
                        "normalization_latency_ms": normalization_latency_ms,
                        "normalizer_corrections": normalizer_corrections,
                    },
                    in_domain_prob=0.0,
                    p_scores={d: 0.0 for d in DEPTS_V3},
                    vec=np.zeros((384,), dtype=np.float32),
                    embed_ms=0.0,
                    route_ms=0.25,
                    stage1_status=stage1_status,
                    stage2_status="GIBBERISH",
                )

        # Hard promo-spam gate before embedding expensive clauses (unless Stage 1 security threat!)
        t_emb0 = time.perf_counter()
        if embedding is None:
            vec_raw = np.asarray(self.embedder.encode([combined])[0], dtype=np.float32)
            vn = float(np.linalg.norm(vec_raw))
            vec = (vec_raw / vn) if vn > 1e-8 else vec_raw
            embed_ms = round((time.perf_counter() - t_emb0) * 1000.0, 2)
        else:
            vec = np.asarray(embedding, dtype=np.float32)
            embed_ms = 0.0

        t_rt0 = time.perf_counter()
        p_arr = self._dept_probs_batch([combined], vec.reshape(1, -1))[0]
        p_scores = {d: round(float(p_arr[i]), 5) for i, d in enumerate(DEPTS_V3)}

        # Stage 3b: Spam-Guarded Bidirectional Contrastive Clause-OOD + Feedback Memory + 3-Zone Band
        in_domain_prob = 1.0
        effective_prob = 1.0
        winning_clause: str | None = None
        zone = "ZONE_1_IN_DOMAIN"
        mem_match: dict[str, Any] | None = None
        ood_signals: dict[str, Any] = {
            "stage1_security": stage1_status,
            "stage2_hygiene": "CLEAN",
            "boilerplate_stripped": boilerplate_stripped,
            "normalizations": normalizations,
            "normalization_layers": normalization_layers,
            "normalization_latency_ms": normalization_latency_ms,
            "normalizer_corrections": normalizer_corrections,
            "work_intent_score": work_intent_score,
            "promo_spam_score": promo_score,
        }

        if not bypass_ood and not is_sec_hold and not is_sec_attack_word:
            # Check Feedback Memory first (strictly post-Stage 1 & Stage 2, never overrides promo spam!)
            if promo_score < 0.45:
                mem_match = self.feedback_memory.match(vec, min_sim=0.85)

            if self.ood_gate is not None:
                og_full = self.ood_gate.score_raw_prob(
                    vec,
                    p_arr,
                    work_intent_score=work_intent_score,
                    promo_spam_score=promo_score,
                )
                in_domain_prob = float(og_full["in_domain_prob"])
                effective_prob = in_domain_prob
                ood_signals.update(og_full)

                if promo_score >= 0.45:
                    # NEVER allow clause max-pooling or feedback memory to rescue promotional spam!
                    effective_prob = min(in_domain_prob, 0.25)
                else:
                    # Discourse clause max-pooling
                    clauses = [c for c in split_clauses(combined, max_clauses=8) if len(c.split()) >= 4]
                    if clauses:
                        c_embs = np.asarray(self.embedder.encode(clauses), dtype=np.float32)
                        cn = np.linalg.norm(c_embs, axis=1, keepdims=True)
                        c_embs = c_embs / np.where(cn > 1e-8, cn, 1.0)
                        c_probs_dept = self._dept_probs_batch(clauses, c_embs)
                        best_c_prob = -1.0
                        best_c_txt = ""
                        for ci, c_txt in enumerate(clauses):
                            c_ps = float(compute_promo_spam_score(c_txt))
                            if c_ps >= 0.45:
                                continue
                            c_wi = float(normalize_for_ml("", c_txt)["work_intent_score"])
                            cg = self.ood_gate.score_raw_prob(
                                c_embs[ci],
                                c_probs_dept[ci],
                                work_intent_score=c_wi,
                                promo_spam_score=c_ps,
                            )
                            cp_val = float(cg["in_domain_prob"])
                            if cp_val > best_c_prob:
                                best_c_prob = cp_val
                                best_c_txt = c_txt
                        if best_c_prob > effective_prob:
                            if best_c_prob > in_domain_prob + 0.08:
                                winning_clause = best_c_txt[:140]
                            effective_prob = best_c_prob

                    # Apply Feedback Memory rescue (strictly post-Stage 1 & 2, non-spam!)
                    if mem_match is not None:
                        effective_prob = max(effective_prob, 0.88)
                        ood_signals.update(mem_match)

                ood_signals["effective_in_domain_prob"] = round(effective_prob, 4)
                ood_signals["winning_clause"] = winning_clause

                # Short critical-domain protection (e.g., "vpn down", "erp 502", "upi failed")
                has_crit_tok = bool(set(low.replace("wi-fi", "wifi").split()) & CRITICAL_DOMAIN_TOKENS)
                word_cnt = len(low.split())
                if promo_score >= 0.45:
                    zone = "ZONE_3_QUARANTINED"
                elif mem_match is not None:
                    zone = "ZONE_1_IN_DOMAIN"
                elif has_crit_tok and word_cnt <= 5 and promo_score < 0.35:
                    zone = "ZONE_1_IN_DOMAIN"
                else:
                    zone = self.ood_gate.classify_zone(
                        effective_prob=effective_prob,
                        max_subcluster_sim=float(og_full["max_subcluster_sim"]),
                        top1_prob=float(og_full["top1_prob"]),
                        work_intent_score=work_intent_score,
                        promo_spam_score=promo_score,
                    )
                ood_signals["zone"] = zone

                if zone == "ZONE_3_QUARANTINED":
                    q_cat = "PROMO_SPAM" if promo_score >= 0.45 else "OUT_OF_DOMAIN"
                    q_rsn = (
                        f"Blocked from auto-routing: Commercial/promotional spam detected (spam score: {promo_score:.0%})."
                        if q_cat == "PROMO_SPAM"
                        else f"Blocked from auto-routing: Message appears unrelated to enterprise support (in-domain confidence: {effective_prob:.0%}, semantic distance: {1.0 - float(og_full['max_subcluster_sim']):.2f})."
                    )
                    route_ms = round((time.perf_counter() - t_rt0) * 1000.0, 2)
                    return self._quarantine_return(
                        category=q_cat,
                        reason=q_rsn,
                        ood_signals=ood_signals,
                        in_domain_prob=effective_prob,
                        p_scores=p_scores,
                        vec=vec,
                        embed_ms=embed_ms,
                        route_ms=route_ms,
                        stage1_status=stage1_status,
                        stage2_status="CLEAN",
                    )

        # Stage 4: Real per-department semantic sub-cluster similarity S(d)
        raw_sem: dict[str, float] = {}
        matched_sub: dict[str, dict[str, Any]] = {}
        if self.subclusters is not None:
            for d in DEPTS_V3:
                cents = self.subclusters[d]["centroids"]
                sims = cents @ vec
                best_i = int(np.argmax(sims))
                raw_sem[d] = float(sims[best_i])
                matched_sub[d] = self.subclusters[d]["clusters"][best_i]
        else:
            raw_sims = self.dept_centroids @ vec
            for i, d in enumerate(DEPTS_V3):
                raw_sem[d] = float(raw_sims[i])
        s_scores = _softmax_dict(raw_sem, temp=0.14)

        # Bounded soft domain-signal score R(d) (weight γ = 0.12)
        raw_r: dict[str, float] = {d: float(sum(1.0 for kw in _SOFT_RULES[d] if kw in low)) for d in DEPTS_V3}
        r_sum = sum(raw_r.values())
        r_scores = (
            {d: round(raw_r[d] / r_sum, 5) for d in DEPTS_V3}
            if r_sum > 0
            else {d: round(1.0 / len(DEPTS_V3), 5) for d in DEPTS_V3}
        )

        # Composite Routing Score: CRS(d) = α*P(d) + β*S(d) + γ*R(d) (+ bounded +0.18 Feedback Memory prior boost!)
        crs_raw = {
            d: self.alpha * p_scores[d] + self.beta * s_scores[d] + self.gamma * r_scores[d]
            for d in DEPTS_V3
        }
        if mem_match is not None:
            m_dept = str(mem_match["feedback_memory_dept"])
            if m_dept in crs_raw:
                crs_raw[m_dept] += 0.18
        crs_sum = sum(crs_raw.values()) or 1.0
        crs_scores = {d: round(crs_raw[d] / crs_sum, 5) for d in DEPTS_V3}

        ranked = sorted(DEPTS_V3, key=lambda d: crs_scores[d], reverse=True)
        top_dept = ranked[0]
        top1 = crs_scores[top_dept]
        margin = top1 - crs_scores[ranked[1]]

        # Priority classifier + safety/negated-urgency guardrails
        x_tf = self.tfidf_union.transform([combined])
        x_fused = hstack([csr_matrix((vec * self.dense_scale).reshape(1, -1)), x_tf * self.sparse_scale]).tocsr()
        pr_arr = self.priority_clf.predict_proba(x_fused)[0]
        prio = PRIORITIES_V3[int(np.argmax(pr_arr))]
        prio_score = round(float(np.max(pr_arr)), 4)

        if is_sec_hold:
            top_dept = "SECURITY"
            prio = "P1"
            prio_score = 0.98 if injection_detected else 0.96
            routing_mode = "SECURITY_HOLD_ESCALATION"
            routing_status = "SECURITY_HOLD_ESCALATION"
        elif zone == "ZONE_2_GRAY_REVIEW":
            if is_negated:
                prio = "P4"
                prio_score = 0.16
            routing_mode = "NEEDS_REVIEW"
            routing_status = "HUMAN_REVIEW"
        else:
            if is_negated:
                prio = "P4"
                prio_score = 0.16
            if top1 < 0.50 or margin < 0.08:
                routing_mode = "NEEDS_REVIEW"
                routing_status = "HUMAN_REVIEW"
            else:
                routing_mode = "AUTO_ROUTED"
                routing_status = "AUTO_ROUTED"

        sc_info = matched_sub.get(top_dept)
        sc_keywords = list(sc_info["keywords"])[:5] if sc_info else extract_top_keywords_tfidf_like(combined, top_k=5)
        sc_label = str(sc_info["label"]) if sc_info else ""
        sc_id = str(sc_info["subcluster_id"]) if sc_info else None
        route_ms = round((time.perf_counter() - t_rt0) * 1000.0, 2)

        t_sop0 = time.perf_counter()
        sop = self.select_sop(top_dept, combined, vec, security_hold=is_sec_hold, priority_level=prio)
        sop_ms = round((time.perf_counter() - t_sop0) * 1000.0, 2)

        ood_signals["zone"] = zone
        return {
            "department": top_dept,
            "routing_confidence": round(float(top1), 4),
            "routing_margin": round(float(margin), 4),
            "routing_mode": routing_mode,
            "routing_status": routing_status,
            "priority_level": prio,
            "priority_score": prio_score,
            "security_hold": bool(sop["security_hold"]) or is_sec_hold,
            "active_weights": {"alpha": self.alpha, "beta": self.beta, "gamma": self.gamma},
            "p_scores": p_scores,
            "s_scores": s_scores,
            "r_scores": r_scores,
            "crs_scores": crs_scores,
            "ood_score": round(max(0.0, min(1.0, 1.0 - effective_prob)), 4),
            "in_domain_prob": round(float(effective_prob), 4),
            "quarantine_category": "",
            "quarantine_reason": "",
            "ood_signals": ood_signals,
            "nearest_centroid_cos": round(float(raw_sem[top_dept]), 4),
            "keywords": sc_keywords,
            "subcluster_id": sc_id,
            "subcluster_label": sc_label,
            "embedding": vec,
            "sop": sop,
            "is_negated": is_negated,
            "embed_ms": embed_ms,
            "route_ms": route_ms,
            "sop_ms": sop_ms,
        }


_V3_SINGLETON: EnterpriseV3Engine | None = None


def load_v3_engine(embedder: MiniLMEmbedder) -> EnterpriseV3Engine | None:
    global _V3_SINGLETON
    if _V3_SINGLETON is not None:
        return _V3_SINGLETON
    root = Path(__file__).resolve().parent.parent.parent
    models_dir = root / "results" / "models" / "v3_6dept"
    sop_kb = root / "data" / "sop_kb_v3_6dept.json"
    required = ("dept_clf.joblib", "tfidf_union.joblib", "dept_centroids.npy", "priority_clf.joblib")
    if not all((models_dir / f).is_file() for f in required) or not sop_kb.is_file():
        return None
    _V3_SINGLETON = EnterpriseV3Engine(models_dir=models_dir, sop_kb_path=sop_kb, embedder=embedder)
    return _V3_SINGLETON
