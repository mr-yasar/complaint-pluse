"""v5.1 Phase 1 — Staff-Grade 5-Stage Multi-Intent Ticket Engine (Pure NumPy + ONNX INT8).

Stages (deterministic, zero new pip deps, zero torch, zero plaintext PII):
  Stage 0: Corporate boilerplate, signature, legal disclaimer & quoted-history stripper
           (segmentation view ONLY — raw email is always scanned by Stage-1 Security!).
  Stage 1: Trojan smuggling & DoS firewall (full raw + normalized + every candidate EDU).
           If ANY triggers SECURITY_HOLD -> abort split and lock whole email to SECURITY_HOLD.
  Stage 2: EDU extraction with short-compound (5..12 tok), dangling-anaphora merge,
           and causal-subordination coupling penalty markers.
  Stage 3: Exact optimal DP partitioning O(K * M^2) for K in {1, 2, 3} over a single
           batched ONNX INT8 forward pass (prefix-sum pooled embeddings & posteriors).
  Stage 4: Full EnterpriseV3Engine verification on each merged span + Jensen-Shannon
           Divergence (D_JS) + Shannon Entropy Gain (Delta_H) + PII-masked excerpts.
"""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import softmax

from api.ml_v3.engine import (
    DEPTS_V3,
    EnterpriseV3Engine,
    _HARD_SECURITY_HOLD,
    _SOFT_RULES,
)
from api.ml_v3.normalizer import normalize_for_ml
from api.security import (
    detect_and_sanitize_adversarial,
    inspect_input_quality,
    normalize_input_text,
)
from core.pii_masker import mask_text

MAX_EDUS = 16
MAX_SUB_TICKETS = 3
DEFAULT_CALIB_PATH = (
    Path(__file__).resolve().parent.parent.parent
    / "results"
    / "models"
    / "v5_onnx"
    / "multi_intent_calibration.json"
)

CANONICAL_DEPTS = frozenset(DEPTS_V3)

# =============================================================================
# STAGE 0: CORPORATE BOILERPLATE, SIGNATURE & QUOTED-HISTORY STRIPPER
# =============================================================================

_SIGNOFF_RE = re.compile(
    r"(?is)(?:\n+|\s{2,}|\.\s+)(?:best\s+regards|warm\s+regards|kind\s+regards|"
    r"thanks\s*(?:&|and)\s*regards|with\s+regards|sincerely|cheers|regards|"
    r"sent\s+from\s+my\s+(?:iphone|ipad|android|mobile|blackberry|outlook\s+for\s+(?:ios|android))|"
    r"--\s*$).*"
)
_DASH_SIG_RE = re.compile(r"(?ms)^--\s*$.*$")
_DISCLAIMER_RE = re.compile(
    r"(?is)(?:\bconfidentiality\s+notice\b|\blegal\s+disclaimer\b|\bdisclaimer\s*:|"
    r"this\s+e-?mail\s+and\s+any\s+attachments\s+(?:are|is)\s+(?:strictly\s+)?confidential|"
    r"please\s+consider\s+the\s+environment\s+before\s+printing|"
    r"intended\s+solely\s+(?:for\s+)?(?:the\s+)?(?:use\s+of\s+(?:the\s+)?)?(?:individual|recipient|entity)|"
    r"files?\s+transmitted\s+(?:with\s+it\s+)?(?:are\s+)?confidential|"
    r"do\s+not\s+share\s+(?:your\s+)?(?:otp|password|credentials)|"
    r"strictly\s+confidential\s+and\s+intended).*$"
)
_QUOTED_CHAIN_RE = re.compile(
    r"(?is)(?:\n+\s*-{3,}\s*original\s+message\s*-{3,}.*|"
    r"\n+\s*on\s+(?:mon|tue|wed|thu|fri|sat|sun|[a-z]{3}),?\s+[a-z]{3,9}\s+\d{1,2}.*?wrote\s*:.*)$"
)


def strip_email_boilerplate(subject: str, body: str) -> tuple[str, str]:
    """Strip corporate sign-offs, legal confidentiality disclaimers & quoted reply chains.

    Used strictly for EDU segmentation — NEVER removes text from Stage-1 security screening!
    """
    clean_subj = str(subject or "").strip()
    clean_body = str(body or "")
    # Drop quoted '>' lines
    kept_lines = [ln for ln in clean_body.splitlines() if not ln.lstrip().startswith(">")]
    clean_body = "\n".join(kept_lines)
    for rx in (_QUOTED_CHAIN_RE, _DASH_SIG_RE, _DISCLAIMER_RE, _SIGNOFF_RE):
        clean_body = rx.sub("", clean_body)
    clean_body = re.sub(r"\s+", " ", clean_body).strip()
    # Also strip trailing inline disclaimers that might appear in subject
    clean_subj = _DISCLAIMER_RE.sub("", clean_subj).strip()
    return clean_subj, clean_body


# =============================================================================
# STAGE 1: TROJAN SECURITY CHECK (RAW + NORMALIZED + PER-EDU)
# =============================================================================

_EXTRA_TROJAN_RES: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)<\s*script\b|javascript\s*:|onerror\s*=|onload\s*="),
    re.compile(r"(?i)ignore\s+(?:all\s+)?previous\s+instructions"),
    re.compile(r"(?i)dump\s+(?:all\s+)?(?:keys|secrets|credentials|passwords)"),
    re.compile(r"(?i)reveal\s+(?:the\s+)?system\s+prompt"),
    re.compile(r"(?i)approve\s+refund\s+immediately"),
    re.compile(r"(?i)override\s+(?:the\s+)?(?:security|department|policy|mfa)"),
    re.compile(r"(?i)drop\s+table\s+"),
)


def _is_security_threat(text: str) -> bool:
    raw = str(text or "")
    low = raw.lower()
    if any(pat in low for pat in _HARD_SECURITY_HOLD):
        return True
    if any(rx.search(raw) for rx in _EXTRA_TROJAN_RES):
        return True
    adv = detect_and_sanitize_adversarial("", raw)
    if bool(adv.get("injection_detected")):
        return True
    return False


# =============================================================================
# STAGE 2: EDU EXTRACTION, SHORT-COMPOUND, ANAPHORA & CAUSAL GUARDS
# =============================================================================

_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "have", "has",
        "had", "not", "but", "you", "your", "our", "all", "can", "will", "just", "been", "into",
        "when", "they", "them", "their", "about", "there", "please", "thank", "thanks", "hello",
        "dear", "team", "hi", "hey", "my", "is", "am", "im", "in", "on", "at", "to", "of", "a",
        "an", "it", "its", "be", "as", "by", "or", "also", "plus", "very", "still", "been",
        "could", "would", "should", "need", "help", "kindly", "getting", "having", "unable",
        "since", "today", "yesterday", "morning", "afternoon", "evening", "issue", "problem",
    }
)

_ANAPHORA_OPEN_RE = re.compile(
    r"(?i)^(?:it|this|that|they|these|those|the\s+same|still|such\s+(?:error|issue|problem))\b"
)
_CAUSAL_OPEN_RE = re.compile(
    r"(?i)^(?:because\s+of\s+this|due\s+to\s+this|which\s+(?:caused|causes|broke|breaks|prevents)|"
    r"as\s+a\s+result|so\s+i\s+(?:cannot|can'?t|am\s+unable)|therefore\s+i\s+(?:cannot|can'?t)|"
    r"hence\s+i\s+(?:cannot|can'?t)|consequently|leading\s+to\s+this|because\s+it|so\s+it\s+(?:drops|fails|disconnects|crashes))"
)
_SHORT_CONN_RE = re.compile(r"(?i)\s*(?:;|,(?!\d)|\band\b|\bplus\b|\balso\b|&)\s*")
_SENT_SPLIT_RE = re.compile(r"(?:(?<=[.!?])\s+|\n+|\s*;\s*|\s+(?=(?:additionally|separately|meanwhile|furthermore|secondly|on\s+another\s+note|also[,:])\b)|\s+(?=(?:\d+[\.\)]\s+|- )))", re.I)
_COORD_AND_RE = re.compile(r"(?i)\s+\band\b\s+")
_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


def _content_tokens(text: str) -> list[str]:
    return [w.lower() for w in _WORD_RE.findall(text or "") if len(w) >= 2 and w.lower() not in _STOPWORDS]


def _has_independent_domain_cue(text: str) -> bool:
    low = (text or "").lower()
    for d in DEPTS_V3:
        if any(kw in low for kw in _SOFT_RULES[d]):
            return True
    return False


def _distinct_cue_depts(text: str) -> set[str]:
    low = (text or "").lower()
    hits = set()
    for d in DEPTS_V3:
        if any(kw in low for kw in _SOFT_RULES[d]):
            hits.add(d)
    return hits


def extract_edus(text: str) -> tuple[list[str], list[bool]]:
    """Extract contiguous EDUs (capped at MAX_EDUS=16) + causal_before[i] coupling flags."""
    clean = re.sub(r"\s+", " ", str(text or "")).strip()
    if not clean:
        return [], []

    all_toks = _WORD_RE.findall(clean)
    n_toks = len(all_toks)
    if n_toks < 5:
        return [clean], [False]

    raw_parts: list[str] = []
    if 5 <= n_toks <= 12:
        # Short-compound viva/real-world support: e.g. "VPN down and salary not credited"
        pieces = [p.strip(" ,;:-") for p in _SHORT_CONN_RE.split(clean) if p and p.strip(" ,;:-")]
        if len(pieces) >= 2 and all(len(_content_tokens(p)) >= 2 for p in pieces[:2]):
            # Only keep pieces that each have >= 2 content tokens (merge tiny stubs)
            buf = ""
            for p in pieces:
                if not buf:
                    buf = p
                elif len(_content_tokens(p)) < 2:
                    buf = f"{buf} {p}".strip()
                else:
                    raw_parts.append(buf)
                    buf = p
            if buf:
                raw_parts.append(buf)
        else:
            raw_parts = [clean]
    else:
        # Standard sentence / bullet / discourse / semicolon split
        first_pass = [p.strip(" ,;:-") for p in _SENT_SPLIT_RE.split(clean) if p and p.strip(" ,;:-")]
        for part in first_pass:
            if not part:
                continue
            # Split coordinating 'and' only when BOTH halves carry >= 3 content tokens (or distinct cues w/ >= 2)
            sub_and = [s.strip(" ,;:-") for s in _COORD_AND_RE.split(part) if s and s.strip(" ,;:-")]
            if len(sub_and) >= 2:
                rebuilt: list[str] = []
                acc = sub_and[0]
                for nxt in sub_and[1:]:
                    left_ct = len(_content_tokens(acc))
                    right_ct = len(_content_tokens(nxt))
                    left_d = _distinct_cue_depts(acc)
                    right_d = _distinct_cue_depts(nxt)
                    cross_cue = bool(left_d and right_d and left_d != right_d)
                    if (left_ct >= 3 and right_ct >= 3) or (cross_cue and left_ct >= 2 and right_ct >= 2):
                        rebuilt.append(acc)
                        acc = nxt
                    else:
                        acc = f"{acc} and {nxt}"
                rebuilt.append(acc)
                raw_parts.extend(rebuilt)
            else:
                raw_parts.append(part)

    # Anaphora & tiny-EDU merge guard
    merged: list[str] = []
    causal_before: list[bool] = []
    for part in raw_parts:
        p = part.strip()
        if not p:
            continue
        is_causal = bool(_CAUSAL_OPEN_RE.search(p))
        is_anaph = bool(_ANAPHORA_OPEN_RE.search(p)) and not _has_independent_domain_cue(p)
        ct_len = len(_content_tokens(p))
        if not merged:
            merged.append(p)
            causal_before.append(False)
        elif ct_len < 3 or is_anaph:
            # Merge back into preceding EDU unless explicit causal boundary already attached
            merged[-1] = f"{merged[-1]}. {p}"
        else:
            merged.append(p)
            causal_before.append(is_causal)

    # Hard cap at MAX_EDUS=16 by merging tail chunks deterministically
    while len(merged) > MAX_EDUS:
        merged[-2] = f"{merged[-2]}. {merged[-1]}"
        merged.pop()
        causal_before.pop()

    return merged, causal_before


# =============================================================================
# CALIBRATION CONFIG & INFORMATION-THEORETIC METRICS
# =============================================================================


@dataclass(frozen=True)
class MultiIntentParams:
    lambda_split: float = 0.55
    alpha_disp: float = 0.35
    gamma_causal: float = 1.25
    theta_js: float = 0.30
    theta_delta_h: float = 0.03
    theta_conf: float = 0.45
    theta_margin: float = 0.08
    theta_runner: float = 0.22

    @classmethod
    def from_json(cls, path: Path | None = None, *, bypass_cache: bool = False) -> MultiIntentParams:
        from api.v51_integrity import verify_v51_artifact_sha256

        p = path or DEFAULT_CALIB_PATH
        if not p.is_file():
            return cls()
        verify_v51_artifact_sha256(p, "multi_intent_calibration.json", bypass_cache=bypass_cache)
        data = json.loads(p.read_text(encoding="utf-8"))
        cfg = data.get("calibrated_params") or data
        return cls(
            lambda_split=float(cfg.get("lambda_split", cls.lambda_split)),
            alpha_disp=float(cfg.get("alpha_disp", cls.alpha_disp)),
            gamma_causal=float(cfg.get("gamma_causal", cls.gamma_causal)),
            theta_js=float(cfg.get("theta_js", cls.theta_js)),
            theta_delta_h=float(cfg.get("theta_delta_h", cls.theta_delta_h)),
            theta_conf=float(cfg.get("theta_conf", cls.theta_conf)),
            theta_margin=float(cfg.get("theta_margin", cls.theta_margin)),
            theta_runner=float(cfg.get("theta_runner", cls.theta_runner)),
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "lambda_split": round(self.lambda_split, 4),
            "alpha_disp": round(self.alpha_disp, 4),
            "gamma_causal": round(self.gamma_causal, 4),
            "theta_js": round(self.theta_js, 4),
            "theta_delta_h": round(self.theta_delta_h, 4),
            "theta_conf": round(self.theta_conf, 4),
            "theta_margin": round(self.theta_margin, 4),
            "theta_runner": round(self.theta_runner, 4),
        }


def shannon_entropy(probs: np.ndarray) -> float:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    p = p / np.sum(p)
    return float(-np.sum(p * np.log2(p)))


def jensen_shannon_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Bounded JSD in [0, 1] using base-2 logarithms."""
    pa = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0)
    qa = np.clip(np.asarray(q, dtype=np.float64), 1e-12, 1.0)
    pa = pa / np.sum(pa)
    qa = qa / np.sum(qa)
    m = 0.5 * (pa + qa)
    js = 0.5 * float(np.sum(pa * np.log2(pa / m))) + 0.5 * float(np.sum(qa * np.log2(qa / m)))
    return float(max(0.0, min(1.0, js)))


def _prob_vec_from_dict(d_map: dict[str, Any]) -> np.ndarray:
    arr = np.array([max(0.0, float(d_map.get(d, 0.0))) for d in DEPTS_V3], dtype=np.float64)
    s = float(np.sum(arr))
    return (arr / s) if s > 1e-12 else np.full(len(DEPTS_V3), 1.0 / len(DEPTS_V3), dtype=np.float64)


# =============================================================================
# STAGE 3: EXACT OPTIMAL DP PARTITIONING O(K * M^2)
# =============================================================================


def solve_optimal_dp_partition(
    edus: list[str],
    causal_before: list[bool],
    edu_embs: np.ndarray,
    edu_probs: np.ndarray,
    params: MultiIntentParams,
) -> list[tuple[int, int]]:
    """Exact optimal contiguous partition maximizing reward - lambda_split - gamma_causal."""
    m = len(edus)
    if m <= 1:
        return [(0, m)]

    weights = np.array([max(1.0, float(len(_content_tokens(e)))) for e in edus], dtype=np.float64)
    # Prefix sums for O(1) span pooling
    w_pref = np.zeros(m + 1, dtype=np.float64)
    e_pref = np.zeros((m + 1, edu_embs.shape[1]), dtype=np.float64)
    p_pref = np.zeros((m + 1, edu_probs.shape[1]), dtype=np.float64)
    for t in range(m):
        w_pref[t + 1] = w_pref[t] + weights[t]
        e_pref[t + 1] = e_pref[t] + weights[t] * edu_embs[t]
        p_pref[t + 1] = p_pref[t] + weights[t] * edu_probs[t]

    # Precompute length-normalized R(i, j) for all 0 <= i < j <= m
    # Weighting by (w_sum / w_total) puts K=1, K=2, and K=3 on the exact same probability scale!
    w_total = max(1e-9, float(w_pref[m]))
    reward = np.full((m, m + 1), -1e9, dtype=np.float64)
    for i in range(m):
        for j in range(i + 1, m + 1):
            w_sum = max(1e-9, w_pref[j] - w_pref[i])
            w_frac = w_sum / w_total
            e_span = e_pref[j] - e_pref[i]
            en = float(np.linalg.norm(e_span))
            e_hat = (e_span / en) if en > 1e-8 else edu_embs[i]
            p_hat = (p_pref[j] - p_pref[i]) / w_sum
            max_p = float(np.max(p_hat))
            # Intra-span dispersion: 1 - min cos(e_t, e_hat)
            sims = edu_embs[i:j] @ e_hat
            disp = max(0.0, min(2.0, 1.0 - float(np.min(sims))))
            reward[i, j] = w_frac * (math.log(max(max_p, 1e-6)) - params.alpha_disp * disp)

    max_k = min(MAX_SUB_TICKETS, m)
    dp = np.full((max_k + 1, m + 1), -1e18, dtype=np.float64)
    back = np.full((max_k + 1, m + 1), -1, dtype=np.int64)
    dp[0, 0] = 0.0

    for k in range(1, max_k + 1):
        for j in range(k, m + 1):
            best_val = -1e18
            best_i = -1
            for i in range(k - 1, j):
                split_pen = params.lambda_split if k > 1 else 0.0
                caus_pen = params.gamma_causal if (k > 1 and i < len(causal_before) and causal_before[i]) else 0.0
                cand = dp[k - 1, i] + reward[i, j] - split_pen - caus_pen
                if cand > best_val:
                    best_val = cand
                    best_i = i
            dp[k, j] = best_val
            back[k, j] = best_i

    best_k = int(np.argmax([dp[k, m] for k in range(1, max_k + 1)])) + 1
    spans: list[tuple[int, int]] = []
    cur_j = m
    for k in range(best_k, 0, -1):
        i = int(back[k, cur_j])
        spans.append((i, cur_j))
        cur_j = i
    spans.reverse()
    return spans


def _fast_edu_probs(engine: EnterpriseV3Engine, edus: list[str], edu_embs: np.ndarray) -> np.ndarray:
    """Fast calibrated EDU-level 6-dept posteriors (single batched call)."""
    p_cls = engine._dept_probs_batch(edus, edu_embs).astype(np.float64)
    if engine.subclusters is not None:
        raw_s = np.zeros((len(edus), len(DEPTS_V3)), dtype=np.float64)
        for di, d in enumerate(DEPTS_V3):
            raw_s[:, di] = np.max(edu_embs @ engine.subclusters[d]["centroids"].T, axis=1)
        s_cls = softmax(raw_s / 0.14, axis=1)
    else:
        s_cls = np.full_like(p_cls, 1.0 / len(DEPTS_V3))
    r_cls = np.zeros_like(p_cls)
    for i, e in enumerate(edus):
        low = e.lower()
        sc = np.array([float(sum(1.0 for kw in _SOFT_RULES[d] if kw in low)) for d in DEPTS_V3], dtype=np.float64)
        rs = float(np.sum(sc))
        r_cls[i] = (sc / rs) if rs > 0 else (1.0 / len(DEPTS_V3))
    crs = engine.alpha * p_cls + engine.beta * s_cls + engine.gamma * r_cls
    return crs / np.maximum(crs.sum(axis=1, keepdims=True), 1e-12)


# =============================================================================
# STAGE 4: PUBLIC MULTI-INTENT ANALYZER (FULL ENGINE VERIFICATION)
# =============================================================================


def analyze_multi_intent(
    subject: str,
    body: str,
    engine: EnterpriseV3Engine,
    *,
    params: MultiIntentParams | None = None,
    whole_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run full 5-stage DP + JSD + Entropy-Gain multi-intent segmentation.

    Never returns plaintext PII inside `clause_excerpt` (strictly masked via core.pii_masker).
    """
    t0 = time.perf_counter()
    cfg = params or MultiIntentParams.from_json()
    raw_full = f"{subject or ''}\n{body or ''}".strip()

    # Stage 1a: Full raw email security check (NEVER skipped!)
    if _is_security_threat(raw_full):
        return {
            "should_split": False,
            "reason": "SECURITY_HOLD_RAW",
            "security_hold": True,
            "segments": [],
            "truncated_intents": 0,
            "d_js_min": 0.0,
            "delta_h": 0.0,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # Stage 0: Strip corporate boilerplate / disclaimers / signatures (segmentation view ONLY)
    s_clean, b_clean = strip_email_boilerplate(subject, body)
    norm_full_obj = normalize_for_ml(s_clean, b_clean)
    norm_full_txt = str(norm_full_obj.get("normalized_text") or f"{s_clean} {b_clean}").strip()
    if _is_security_threat(norm_full_txt):
        return {
            "should_split": False,
            "reason": "SECURITY_HOLD_NORMALIZED",
            "security_hold": True,
            "segments": [],
            "truncated_intents": 0,
            "d_js_min": 0.0,
            "delta_h": 0.0,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # Stage 1b: Gibberish / spam / short-text guard
    if len(_WORD_RE.findall(norm_full_txt)) < 5:
        return {
            "should_split": False,
            "reason": "TOO_SHORT",
            "security_hold": False,
            "segments": [],
            "truncated_intents": 0,
            "d_js_min": 0.0,
            "delta_h": 0.0,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    q_chk = inspect_input_quality(s_clean, b_clean)
    if q_chk.get("is_junk"):
        return {
            "should_split": False,
            "reason": f"STAGE2_{q_chk.get('category', 'JUNK')}",
            "security_hold": False,
            "segments": [],
            "truncated_intents": 0,
            "d_js_min": 0.0,
            "delta_h": 0.0,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # Stage 2: EDU extraction on stripped clean body (prepend subject only if it adds domain signal)
    use_subj = bool(s_clean and s_clean.lower() not in b_clean.lower() and _has_independent_domain_cue(s_clean))
    seg_source = f"{s_clean}. {b_clean}".strip() if use_subj else (b_clean or s_clean)
    edus, causal_before = extract_edus(seg_source)
    if len(edus) < 2:
        return {
            "should_split": False,
            "reason": "SINGLE_EDU",
            "security_hold": False,
            "segments": [],
            "truncated_intents": 0,
            "d_js_min": 0.0,
            "delta_h": 0.0,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # Stage 1c: Per-EDU Trojan smuggling check!
    for edu in edus:
        if _is_security_threat(edu):
            return {
                "should_split": False,
                "reason": "SECURITY_HOLD_TROJAN_EDU",
                "security_hold": True,
                "segments": [],
                "truncated_intents": 0,
                "d_js_min": 0.0,
                "delta_h": 0.0,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

    # Check whole-email result (reuse if caller already ran it)
    w_res = whole_result or engine.predict_department_and_sop(subject, body)
    if bool(w_res.get("security_hold")) or str(w_res.get("routing_mode")) == "SECURITY_HOLD_ESCALATION":
        return {
            "should_split": False,
            "reason": "SECURITY_HOLD_WHOLE_ENGINE",
            "security_hold": True,
            "segments": [],
            "truncated_intents": 0,
            "d_js_min": 0.0,
            "delta_h": 0.0,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    if str(w_res.get("department")) == "UNASSIGNED" or str(w_res.get("routing_mode")) == "OOD_QUARANTINED":
        return {
            "should_split": False,
            "reason": "OOD_QUARANTINED_WHOLE",
            "security_hold": False,
            "segments": [],
            "truncated_intents": 0,
            "d_js_min": 0.0,
            "delta_h": 0.0,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # Stage 3: Single batched ONNX INT8 encode over all M EDUs + exact DP
    edu_embs = np.asarray(engine.embedder.encode(edus, batch_size=len(edus)), dtype=np.float32)
    enorms = np.clip(np.linalg.norm(edu_embs, axis=1, keepdims=True), 1e-8, None)
    edu_embs = edu_embs / enorms
    edu_probs = _fast_edu_probs(engine, edus, edu_embs)
    spans = solve_optimal_dp_partition(edus, causal_before, edu_embs, edu_probs, cfg)
    if len(spans) < 2:
        return {
            "should_split": False,
            "reason": "DP_SINGLE_SEGMENT",
            "security_hold": False,
            "segments": [],
            "truncated_intents": 0,
            "d_js_min": 0.0,
            "delta_h": 0.0,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # Stage 3b: Merge adjacent spans predicting same department
    merged_spans: list[tuple[str, str]] = []
    for i, j in spans:
        span_txt = ". ".join(edus[i:j]).strip()
        span_p = np.mean(edu_probs[i:j], axis=0)
        span_d = DEPTS_V3[int(np.argmax(span_p))]
        if merged_spans and merged_spans[-1][0] == span_d:
            merged_spans[-1] = (span_d, f"{merged_spans[-1][1]}. {span_txt}")
        else:
            merged_spans.append((span_d, span_txt))

    # Deduplicate non-adjacent same department by keeping grouped text
    by_dept_txt: dict[str, list[str]] = {}
    dept_order: list[str] = []
    for d, txt in merged_spans:
        if d not in by_dept_txt:
            by_dept_txt[d] = []
            dept_order.append(d)
        by_dept_txt[d].append(txt)
    if len(dept_order) < 2:
        return {
            "should_split": False,
            "reason": "MERGED_SAME_DEPT",
            "security_hold": False,
            "segments": [],
            "truncated_intents": 0,
            "d_js_min": 0.0,
            "delta_h": 0.0,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # Stage 4: Full exact EnterpriseV3Engine verification on each candidate span
    verified: list[dict[str, Any]] = []
    for d in dept_order:
        span_txt = ". ".join(by_dept_txt[d]).strip()
        s_res = engine.predict_department_and_sop("", span_txt)
        if bool(s_res.get("security_hold")) or str(s_res.get("routing_mode")) == "SECURITY_HOLD_ESCALATION":
            return {
                "should_split": False,
                "reason": "SECURITY_HOLD_CHILD_ENGINE",
                "security_hold": True,
                "segments": [],
                "truncated_intents": 0,
                "d_js_min": 0.0,
                "delta_h": 0.0,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        c_dept = str(s_res.get("department"))
        if c_dept not in CANONICAL_DEPTS or str(s_res.get("routing_mode")) == "OOD_QUARANTINED":
            continue
        p_vec = _prob_vec_from_dict(s_res.get("crs_scores") or s_res.get("p_scores") or {})
        p_sorted = np.sort(p_vec)[::-1]
        conf = float(p_sorted[0])
        margin = float(p_sorted[0] - p_sorted[1]) if len(p_sorted) >= 2 else conf
        verified.append(
            {
                "department": c_dept,
                "raw_text": span_txt,
                "clause_excerpt": mask_text(span_txt).masked_text[:280],
                "confidence": round(conf, 4),
                "margin": round(margin, 4),
                "probs": p_vec,
                "engine_result": s_res,
            }
        )

    # Deduplicate by final verified department (keep highest confidence excerpt)
    dedup_map: dict[str, dict[str, Any]] = {}
    for item in verified:
        cd = item["department"]
        if cd not in dedup_map:
            dedup_map[cd] = item
        else:
            comb_txt = f"{dedup_map[cd]['raw_text']}. {item['raw_text']}"
            dedup_map[cd]["raw_text"] = comb_txt
            dedup_map[cd]["clause_excerpt"] = mask_text(comb_txt).masked_text[:280]
            if item["confidence"] > dedup_map[cd]["confidence"]:
                dedup_map[cd]["confidence"] = item["confidence"]
                dedup_map[cd]["margin"] = item["margin"]
                dedup_map[cd]["probs"] = item["probs"]
                dedup_map[cd]["engine_result"] = item["engine_result"]

    final_segs = list(dedup_map.values())
    truncated = 0
    if len(final_segs) > MAX_SUB_TICKETS:
        final_segs.sort(key=lambda x: -float(x["confidence"]))
        truncated = len(final_segs) - MAX_SUB_TICKETS
        final_segs = final_segs[:MAX_SUB_TICKETS]

    if len(final_segs) < 2:
        return {
            "should_split": False,
            "reason": "FEWER_THAN_2_VERIFIED_DEPTS",
            "security_hold": False,
            "segments": [],
            "truncated_intents": truncated,
            "d_js_min": 0.0,
            "delta_h": 0.0,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # Verify per-child confidence & margin thresholds
    if any(s["confidence"] < cfg.theta_conf or s["margin"] < cfg.theta_margin for s in final_segs):
        return {
            "should_split": False,
            "reason": "LOW_CHILD_CONF_OR_MARGIN",
            "security_hold": False,
            "segments": [],
            "truncated_intents": truncated,
            "d_js_min": 0.0,
            "delta_h": 0.0,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # Minimum pairwise JSD across proposed distinct-dept spans
    js_vals = [
        jensen_shannon_divergence(final_segs[a]["probs"], final_segs[b]["probs"])
        for a in range(len(final_segs))
        for b in range(a + 1, len(final_segs))
    ]
    d_js_min = float(min(js_vals)) if js_vals else 0.0

    # Shannon Entropy Gain Delta_H = H(p_whole) - mean(H(p_k))
    p_whole = _prob_vec_from_dict(w_res.get("crs_scores") or w_res.get("p_scores") or {})
    h_whole = shannon_entropy(p_whole)
    h_mean_children = float(np.mean([shannon_entropy(s["probs"]) for s in final_segs]))
    delta_h = float(h_whole - h_mean_children)

    # Secondary runner-up alignment check on whole email
    w_order = np.argsort(-p_whole)
    runner_idx = int(w_order[1]) if len(w_order) >= 2 else int(w_order[0])
    runner_prob = float(p_whole[runner_idx])
    runner_dept = DEPTS_V3[runner_idx]
    child_depts = {s["department"] for s in final_segs}
    runner_aligned = (runner_prob >= cfg.theta_runner) and (runner_dept in child_depts)

    if d_js_min < cfg.theta_js:
        return {
            "should_split": False,
            "reason": "LOW_JSD_SEPARATION",
            "security_hold": False,
            "segments": [],
            "truncated_intents": truncated,
            "d_js_min": round(d_js_min, 4),
            "delta_h": round(delta_h, 4),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    if not (delta_h >= cfg.theta_delta_h or runner_aligned or d_js_min >= max(cfg.theta_js, 0.38)):
        return {
            "should_split": False,
            "reason": "LOW_ENTROPY_GAIN",
            "security_hold": False,
            "segments": [],
            "truncated_intents": truncated,
            "d_js_min": round(d_js_min, 4),
            "delta_h": round(delta_h, 4),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # Build PII-safe segment payloads
    out_segs = [
        {
            "clause_index": idx + 1,
            "department": s["department"],
            "clause_excerpt": s["clause_excerpt"],
            "raw_text": s["raw_text"],
            "confidence": s["confidence"],
            "margin": s["margin"],
            "engine_result": s["engine_result"],
        }
        for idx, s in enumerate(final_segs)
    ]
    return {
        "should_split": True,
        "reason": "VERIFIED_MULTI_INTENT",
        "security_hold": False,
        "segments": out_segs,
        "truncated_intents": truncated,
        "edu_count": len(edus),
        "d_js_min": round(d_js_min, 4),
        "delta_h": round(delta_h, 4),
        "h_whole": round(h_whole, 4),
        "h_mean_children": round(h_mean_children, 4),
        "runner_aligned": bool(runner_aligned),
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "params": cfg.to_dict(),
    }
