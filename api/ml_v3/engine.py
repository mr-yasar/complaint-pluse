"""v3_6dept Production Inference Engine (MiniLM + TF-IDF Union + Calibrated LR + 24 SOPs).

Loaded ONCE at FastAPI boot and warmed up in memory.
Never touches frozen core/, core/v2/, or data/locked_test/.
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

# Crisp domain rule signals for the R(d) 20% component of CRS(d) = 0.55*P(d) + 0.25*S(d) + 0.20*R(d)
_RULE_BANK: dict[str, tuple[tuple[str, float], ...]] = {
    "SECURITY": (
        ("ransomware", 1.0), (".lockd", 1.0), ("read_me_to_recover", 1.0), ("phishing", 0.95),
        ("malware", 0.95), ("trojan", 0.95), ("hacked", 0.95), ("account takeover", 0.95),
        ("suspicious login", 0.9), ("unauthorized mfa", 0.9), ("data leak", 0.95), ("pii", 0.7),
        ("secret key", 0.9), ("dlp", 0.85), ("wire transfer", 0.85), ("spoofed", 0.9),
        ("exfiltration", 0.95), ("tampered", 0.85), ("breach", 0.9),
    ),
    "PAYMENT": (
        ("salary", 0.95), ("payroll", 0.95), ("payslip", 0.9), ("direct deposit", 0.9),
        ("payment gateway", 0.95), ("double charged", 0.95), ("refund", 0.85), ("invoice", 0.8),
        ("chargeback", 0.95), ("reimbursement", 0.9), ("ach ", 0.85), ("tds", 0.85),
        ("credit note", 0.85), ("auto-renewal", 0.8), ("vendor payout", 0.9), ("billing", 0.75),
        ("checkout", 0.8), ("overtime allowance", 0.9),
    ),
    "IT_ACCESS": (
        ("mfa", 0.9), ("authenticator", 0.9), ("2fa", 0.9), ("okta", 0.8), ("saml", 0.9),
        ("sso", 0.85), ("oauth", 0.8), ("active directory", 0.9), ("locked out", 0.9),
        ("password expired", 0.9), ("rbac", 0.9), ("shared mailbox", 0.85), ("admin rights", 0.85),
        ("entra id", 0.85), ("revoke contractor", 0.85), ("github repo access", 0.8),
    ),
    "NETWORK": (
        ("vpn", 0.9), ("anyconnect", 0.95), ("ipsec", 0.95), ("gateway timeout error 800", 0.95),
        ("wi-fi", 0.9), ("wifi", 0.9), ("802.1x", 0.95), ("radius", 0.85), ("firewall", 0.9),
        ("port 8443", 0.9), ("dns", 0.85), ("nxdomain", 0.95), ("ethernet", 0.9), ("packet loss", 0.95),
        ("wan link", 0.9), ("proxy", 0.8), ("dhcp", 0.9), ("switch outage", 0.95),
    ),
    "APPLICATION": (
        ("502", 0.95), ("503", 0.9), ("bad gateway", 0.95), ("ora-01017", 0.95), ("oracle", 0.85),
        ("connection pool exhausted", 0.95), ("outlook", 0.85), ("crashloopbackoff", 0.95),
        ("kubernetes", 0.85), ("csv export", 0.85), ("typeerror", 0.9), ("nullpointerexception", 0.95),
        ("stale tickets", 0.85), ("malformed json", 0.9), ("etl", 0.85), ("freezes on launch", 0.85),
    ),
    "NON_IT": (
        ("casual leave", 0.95), ("pto", 0.9), ("sick leave", 0.95), ("chair", 0.95),
        ("air conditioning", 0.95), ("ac vent", 0.9), ("office ac", 0.95), ("cafeteria", 0.95),
        ("lunch", 0.85), ("parking", 0.95), ("shuttle", 0.95), ("physical", 0.7),
        ("id badge", 0.9), ("employment verification letter", 0.95), ("experience letter", 0.95),
        ("washroom", 0.9), ("whiteboard markers", 0.95), ("stationery", 0.9), ("housekeeping", 0.95),
    ),
}

_NEGATED_URGENCY = (
    "no longer urgent", "please disregard", "false alarm", "already resolved", "back up now",
    "not a company-wide blocker", "just flagging for tracking", "when they get a chance",
)
_HARD_SECURITY_HOLD = (
    "ransomware", ".lockd", "read_me_to_recover", "crypto", "account takeover",
    "i was hacked", "country i have never", "unauthorized mfa", "leaking customer pii",
    "secret api key", "trojan", "exfiltration", "dlp triggered", "tampered authentication",
)


def _softmax_dict(vals: dict[str, float], temp: float = 0.16) -> dict[str, float]:
    arr = np.array([vals[d] for d in DEPTS_V3], dtype=np.float64)
    arr = (arr - np.max(arr)) / max(temp, 1e-4)
    ex = np.exp(arr)
    denom = float(np.sum(ex)) or 1.0
    return {d: round(float(ex[i] / denom), 5) for i, d in enumerate(DEPTS_V3)}


class EnterpriseV3Engine:
    """In-memory v3_6dept Hybrid Engine (Classifier + Centroids + Priority + 24 SOPs)."""

    def __init__(
        self,
        *,
        models_dir: Path,
        sop_kb_path: Path,
        embedder: MiniLMEmbedder,
    ) -> None:
        self.models_dir = models_dir
        self.sop_kb_path = sop_kb_path
        self.embedder = embedder
        self.clusterer = IncrementalSemanticClusterer(threshold=0.62)

        self.dept_clf = joblib.load(models_dir / "dept_clf.joblib")
        self.tfidf_union = joblib.load(models_dir / "tfidf_union.joblib")
        self.dept_centroids = np.asarray(np.load(models_dir / "dept_centroids.npy"), dtype=np.float32)
        self.priority_clf = joblib.load(models_dir / "priority_clf.joblib")

        kb_data = json.loads(sop_kb_path.read_text(encoding="utf-8"))
        self.sops_all: list[dict[str, Any]] = list(kb_data.get("sops", []))
        self.sops_by_dept: dict[str, list[dict[str, Any]]] = {d: [] for d in DEPTS_V3}
        for s in self.sops_all:
            d = str(s.get("department", ""))
            if d in self.sops_by_dept:
                self.sops_by_dept[d].append(s)

        # Precompute normalized SOP embeddings for fast hybrid retrieval
        sop_texts = [f"{s['title']}. {' '.join(s.get('keywords', []))}" for s in self.sops_all]
        sop_vecs = np.asarray(self.embedder.encode(sop_texts), dtype=np.float32)
        norms = np.linalg.norm(sop_vecs, axis=1, keepdims=True)
        norms = np.where(norms > 1e-8, norms, 1.0)
        self.sop_embeddings = sop_vecs / norms

        # Warm up one inference pass so first live request is fast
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
        ver = str(best_sop.get("version", "v3.1"))
        steps = best_sop.get("steps", [])
        citations = [f"{sop_id}#{sid}" for sid, _ in steps]
        step_lines = "\n".join(f"- [CIT: {sop_id}#{sid}] {txt}" for sid, txt in steps)
        is_hold = bool(security_hold or best_sop.get("security_hold", False))
        outcome = "SECURITY_HOLD_ESCALATION" if is_hold else "TEMPLATE_GROUNDED_RAG"
        sla = min(int(best_sop.get("sla_minutes", 240)), SLA_MAP.get(priority_level, 240))
        draft_text = (
            f"Hello,\n\n"
            f"Thank you for contacting Nexora {DEPT_LABELS.get(target_dept, target_dept)}. "
            f"Your ticket has been matched to {sop_id}: {best_sop['title']} (SLA Target: {sla} min).\n\n"
            f"Recommended Action Steps:\n{step_lines}\n\n"
            f"{'SECURITY HOLD: Human SOC acknowledgement is required before sending this response.' if is_hold else 'Please verify the recommended steps above before approving and sending.'}"
        )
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
        }

    def predict_department_and_sop(
        self,
        masked_subject: str,
        masked_body: str,
        *,
        injection_detected: bool = False,
        embedding: np.ndarray | None = None,
    ) -> dict[str, Any]:
        combined = f"{masked_subject.strip()}\n{masked_body.strip()}".strip() or "empty ticket"
        low = combined.lower()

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
        # 1. Calibrated hybrid classifier probability P(d)
        x_tf = self.tfidf_union.transform([combined])
        x_fused = hstack([csr_matrix(vec.reshape(1, -1)), x_tf]).tocsr()
        p_arr = self.dept_clf.predict_proba(x_fused)[0]
        p_scores = {d: round(float(p_arr[i]), 5) for i, d in enumerate(DEPTS_V3)}

        # 2. Cosine similarity to 6 department centroids S(d)
        raw_sims = self.dept_centroids @ vec
        raw_sem = {d: float(raw_sims[i]) for i, d in enumerate(DEPTS_V3)}
        s_scores = _softmax_dict(raw_sem, temp=0.14)

        # 3. Deterministic rule signals R(d)
        raw_r: dict[str, float] = {d: 0.0 for d in DEPTS_V3}
        for dept, rules in _RULE_BANK.items():
            acc = sum(wt for pat, wt in rules if pat in low)
            raw_r[dept] = min(2.5, acc)
        r_sum = sum(raw_r.values())
        if r_sum > 0:
            r_scores = {d: round(raw_r[d] / r_sum, 5) for d in DEPTS_V3}
        else:
            r_scores = {d: round(1.0 / len(DEPTS_V3), 5) for d in DEPTS_V3}

        # Composite Routing Score: CRS(d) = 0.55*P(d) + 0.25*S(d) + 0.20*R(d)
        alpha, beta, gamma = 0.55, 0.25, 0.20
        crs_raw = {
            d: alpha * p_scores[d] + beta * s_scores[d] + gamma * r_scores[d]
            for d in DEPTS_V3
        }
        crs_sum = sum(crs_raw.values()) or 1.0
        crs_scores = {d: round(crs_raw[d] / crs_sum, 5) for d in DEPTS_V3}

        ranked = sorted(DEPTS_V3, key=lambda d: crs_scores[d], reverse=True)
        top_dept = ranked[0]
        top1 = crs_scores[top_dept]
        margin = top1 - crs_scores[ranked[1]]

        # Priority prediction from calibrated priority_clf + deterministic safety overrides
        pr_arr = self.priority_clf.predict_proba(x_fused)[0]
        pr_idx = int(np.argmax(pr_arr))
        prio = PRIORITIES_V3[pr_idx]
        prio_score = round(float(np.max(pr_arr)), 4)

        is_negated = any(pat in low for pat in _NEGATED_URGENCY)
        is_sec_hold = bool(injection_detected) or ((not is_negated) and any(pat in low for pat in _HARD_SECURITY_HOLD))

        if is_sec_hold:
            top_dept = "SECURITY"
            prio = "P1"
            prio_score = 0.98 if injection_detected else 0.96
            routing_mode = "SECURITY_HOLD_ESCALATION"
            routing_status = "SECURITY_HOLD_ESCALATION"
        else:
            if is_negated:
                prio = "P4"
                prio_score = 0.16
            if top1 < 0.58 or margin < 0.12:
                routing_mode = "NEEDS_REVIEW"
                routing_status = "HUMAN_REVIEW"
            else:
                routing_mode = "AUTO_ROUTED"
                routing_status = "AUTO_ROUTED"

        keywords = extract_top_keywords_tfidf_like(combined, top_k=5)
        route_ms = round((time.perf_counter() - t_rt0) * 1000.0, 2)

        t_sop0 = time.perf_counter()
        sop = self.select_sop(
            top_dept, combined, vec, security_hold=is_sec_hold, priority_level=prio
        )
        sop_ms = round((time.perf_counter() - t_sop0) * 1000.0, 2)

        return {
            "department": top_dept,
            "routing_confidence": round(float(top1), 4),
            "routing_margin": round(float(margin), 4),
            "routing_mode": routing_mode,
            "routing_status": routing_status,
            "priority_level": prio,
            "priority_score": prio_score,
            "security_hold": bool(sop["security_hold"]) or is_sec_hold,
            "active_weights": {"alpha": alpha, "beta": beta, "gamma": gamma},
            "p_scores": p_scores,
            "s_scores": s_scores,
            "r_scores": r_scores,
            "crs_scores": crs_scores,
            "ood_score": round(max(0.0, min(1.0, 1.0 - max(raw_sem.values()))), 4),
            "nearest_centroid_cos": round(float(raw_sem[top_dept]), 4),
            "keywords": keywords,
            "embedding": vec,
            "sop": sop,
            "is_negated": is_negated,
            "embed_ms": embed_ms,
            "route_ms": route_ms,
            "sop_ms": sop_ms,
        }


_V3_SINGLETON: EnterpriseV3Engine | None = None


def load_v3_engine(embedder: MiniLMEmbedder) -> EnterpriseV3Engine | None:
    """Safely load and cache the v3_6dept engine if its trained artifacts exist."""
    global _V3_SINGLETON
    if _V3_SINGLETON is not None:
        return _V3_SINGLETON
    root = Path(__file__).resolve().parent.parent.parent
    models_dir = root / "results" / "models" / "v3_6dept"
    sop_kb = root / "data" / "sop_kb_v3_6dept.json"
    required = ("dept_clf.joblib", "tfidf_union.joblib", "dept_centroids.npy", "priority_clf.joblib")
    if not all((models_dir / f).is_file() for f in required) or not sop_kb.is_file():
        return None
    _V3_SINGLETON = EnterpriseV3Engine(
        models_dir=models_dir, sop_kb_path=sop_kb, embedder=embedder
    )
    return _V3_SINGLETON
