"""Centroid-personalized LexRank + submodular facility-location MMR extractive incident summarizer."""

from __future__ import annotations

import json
import math
import numbers
import os
import re
import sqlite3
import tempfile
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from core.embedder import EMBEDDING_DIM, VECTOR_BLOB_BYTES, MiniLMEmbedder

_DIAG_TOKEN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:ora|sql|err|http|tls|ssl|dns|vpn|smtp|ldap|krb)[-\s_]?\d{3,5}\b", re.IGNORECASE),
    re.compile(r"\[ip_addr\]:\d{2,5}", re.IGNORECASE),
    re.compile(r"\bv?\d+\.\d+(?:\.\d+){0,3}\b", re.IGNORECASE),
    re.compile(r"\b(?:inc|tkt|chg|prb|kb|cve)[-_]\d{3,8}\b", re.IGNORECASE),
    re.compile(
        r"\b[a-z0-9_-]+\.(?:pst|ost|dll|exe|log|json|csv|yaml|yml|conf|cfg|py|js|sql|cer|pem)\b",
        re.IGNORECASE,
    ),
)

_BOILERPLATE_RE = re.compile(
    r"^\s*(?:"
    r"(?:hi|hello|hey|dear)\s+(?:team|all|support|it\s+support|customer\s+support|helpdesk|sir|madam)(?:\s+team)?[,:\-!\.\s]*$"
    r"|(?:hope|trust)\s+(?:this|you)\s+(?:email|message|are\s+doing).{0,40}$"
    r"|(?:good\s+(?:morning|afternoon|evening))[,:\-!\.\s]*$"
    r"|(?:kindly\s+do\s+the\s+needful|do\s+the\s+needful)[,.\!\s]*$"
    r"|(?:thanks?\s*(?:in\s+advance|a\s+lot|very\s+much|so\s+much)?|thank\s+you(?:\s+in\s+advance|\s+for\s+your\s+help|\s+so\s+much)?)[,.\!\s]*$"
    r"|(?:best|warm|kind)?\s*(?:regards|wishes|cheers|sincerely)[,.\!\s]*$"
    r"|please\s+(?:let\s+me\s+know|advise|check\s+and\s+revert|look\s+into\s+this|find\s+attached)[,.\!\s]*$"
    r")",
    re.IGNORECASE,
)

_DOT_PROTECT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bv?\d+\.\d+(?:\.\d+)*\b", re.IGNORECASE),
    re.compile(r"\b[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)+\b"),
    re.compile(r"\b(?:e\.g\.|i\.e\.|etc\.|vs\.|dr\.|mr\.|mrs\.|ms\.|a\.m\.|p\.m\.|u\.s\.)", re.IGNORECASE),
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "have", "has", "had",
        "was", "were", "are", "is", "be", "been", "being", "will", "would", "could",
        "should", "can", "may", "might", "not", "but", "into", "onto", "over", "under",
        "about", "after", "before", "when", "where", "which", "while", "what", "who",
        "our", "your", "their", "its", "they", "them", "you", "all", "any", "some",
        "please", "team", "hello", "dear", "thanks", "thank", "regards", "hi",
    }
)

_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[a-z0-9_\-\[\]:\.]+", re.IGNORECASE)
_DOT_MASK_CHAR = "\u0007"
_EPS = 1e-12


def _json_safe(value: Any) -> Any:
    """Recursively convert numpy scalars and NaN/inf floats into pure JSON-safe values."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    if value is None or isinstance(value, str):
        return value
    return str(value)


def _require_real_float(
    value: Any,
    name: str,
    *,
    min_inclusive: float | None = None,
    min_exclusive: float | None = None,
    max_inclusive: float | None = None,
    max_exclusive: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"Parameter '{name}' must be a real number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"Parameter '{name}' must be finite, got {value!r}")
    if min_inclusive is not None and not (fval >= min_inclusive):
        raise ValueError(f"Parameter '{name}' must be >= {min_inclusive}, got {fval!r}")
    if min_exclusive is not None and not (fval > min_exclusive):
        raise ValueError(f"Parameter '{name}' must be > {min_exclusive}, got {fval!r}")
    if max_inclusive is not None and not (fval <= max_inclusive):
        raise ValueError(f"Parameter '{name}' must be <= {max_inclusive}, got {fval!r}")
    if max_exclusive is not None and not (fval < max_exclusive):
        raise ValueError(f"Parameter '{name}' must be < {max_exclusive}, got {fval!r}")
    return fval


def _require_int(value: Any, name: str, *, min_inclusive: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"Parameter '{name}' must be an integer, got {value!r}")
    ival = int(value)
    if min_inclusive is not None and ival < min_inclusive:
        raise ValueError(f"Parameter '{name}' must be >= {min_inclusive}, got {ival!r}")
    return ival


def _coerce_text(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value)


def _norm_key(text: str) -> str:
    return _WS_RE.sub(" ", text.strip().lower())


def _safe_l2_normalize(arr: np.ndarray) -> np.ndarray:
    mat = np.asarray(arr, dtype=np.float64)
    if mat.ndim == 1:
        norm = float(np.linalg.norm(mat))
        return mat / norm if norm > _EPS else np.zeros_like(mat)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return np.where(norms > _EPS, mat / np.where(norms > _EPS, norms, 1.0), 0.0)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_json_safe(dict(payload)), indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".sum_", suffix=".tmp", dir=str(out_path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, out_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return out_path


@dataclass(frozen=True)
class SummarizerConfig:
    """Validated configuration for centroid-personalized LexRank + submodular MMR."""

    max_sentences: int = 3
    max_summary_chars: int = 600
    min_sentence_chars: int = 20
    max_sentences_per_email: int = 12
    max_candidate_sentences: int = 120
    sim_threshold: float = 0.15
    use_continuous_edge_weights: bool = True
    damping: float = 0.85
    max_iter: int = 150
    tol: float = 1e-7
    use_centroid_personalization: bool = True
    personalization_eps: float = 0.05
    diagnostic_boost_weight: float = 0.15
    corroboration_boost_weight: float = 0.12
    mmr_lambda: float = 0.65
    facility_coverage_weight: float = 0.20
    dedup_cos_threshold: float = 0.88
    novel_email_bonus: float = 0.06
    strip_boilerplate_sentences: bool = True
    config_version: str = "lexrank_submod_mmr_v1"

    def __post_init__(self) -> None:
        object.__setattr__(self, "max_sentences", _require_int(self.max_sentences, "max_sentences", min_inclusive=1))
        object.__setattr__(self, "max_summary_chars", _require_int(self.max_summary_chars, "max_summary_chars", min_inclusive=80))
        object.__setattr__(self, "min_sentence_chars", _require_int(self.min_sentence_chars, "min_sentence_chars", min_inclusive=5))
        object.__setattr__(self, "max_sentences_per_email", _require_int(self.max_sentences_per_email, "max_sentences_per_email", min_inclusive=2))
        object.__setattr__(self, "max_candidate_sentences", _require_int(self.max_candidate_sentences, "max_candidate_sentences", min_inclusive=10))
        object.__setattr__(self, "sim_threshold", _require_real_float(self.sim_threshold, "sim_threshold", min_inclusive=-1.0, max_exclusive=1.0))
        object.__setattr__(self, "damping", _require_real_float(self.damping, "damping", min_exclusive=0.0, max_exclusive=1.0))
        object.__setattr__(self, "max_iter", _require_int(self.max_iter, "max_iter", min_inclusive=10))
        object.__setattr__(self, "tol", _require_real_float(self.tol, "tol", min_exclusive=0.0))
        object.__setattr__(self, "personalization_eps", _require_real_float(self.personalization_eps, "personalization_eps", min_exclusive=0.0))
        object.__setattr__(self, "diagnostic_boost_weight", _require_real_float(self.diagnostic_boost_weight, "diagnostic_boost_weight", min_inclusive=0.0, max_inclusive=0.5))
        object.__setattr__(self, "corroboration_boost_weight", _require_real_float(self.corroboration_boost_weight, "corroboration_boost_weight", min_inclusive=0.0, max_inclusive=0.5))
        object.__setattr__(self, "mmr_lambda", _require_real_float(self.mmr_lambda, "mmr_lambda", min_exclusive=0.0, max_inclusive=1.0))
        object.__setattr__(self, "facility_coverage_weight", _require_real_float(self.facility_coverage_weight, "facility_coverage_weight", min_inclusive=0.0, max_inclusive=0.5))
        object.__setattr__(self, "dedup_cos_threshold", _require_real_float(self.dedup_cos_threshold, "dedup_cos_threshold", min_exclusive=0.0, max_inclusive=1.0))
        object.__setattr__(self, "novel_email_bonus", _require_real_float(self.novel_email_bonus, "novel_email_bonus", min_inclusive=0.0, max_inclusive=0.3))
        if not isinstance(self.use_continuous_edge_weights, bool):
            raise ValueError("use_continuous_edge_weights must be a bool.")
        if not isinstance(self.use_centroid_personalization, bool):
            raise ValueError("use_centroid_personalization must be a bool.")
        if not isinstance(self.strip_boilerplate_sentences, bool):
            raise ValueError("strip_boilerplate_sentences must be a bool.")
        if not isinstance(self.config_version, str) or not self.config_version.strip():
            raise ValueError("config_version must be a non-empty string.")
        object.__setattr__(self, "config_version", self.config_version.strip())

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(dict(self.__dict__))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SummarizerConfig:
        if not isinstance(data, Mapping):
            raise ValueError("SummarizerConfig payload must be a mapping.")
        return cls(**dict(data))

    def save_json(self, path: Path | str) -> Path:
        return _atomic_write_json(Path(path), self.to_dict())

    @classmethod
    def load_json(cls, path: Path | str) -> SummarizerConfig:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class SentenceUnit:
    """Verbatim extractive sentence span with provenance offsets and corroboration."""

    unit_id: int
    email_id: str
    email_order: int
    sentence_idx: int
    source_field: str
    text: str
    char_start: int
    char_end: int
    corroboration_count: int = 1
    supporting_email_ids: tuple[str, ...] = ()
    diagnostic_tokens: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(
            {
                "unit_id": int(self.unit_id),
                "email_id": str(self.email_id),
                "email_order": int(self.email_order),
                "sentence_idx": int(self.sentence_idx),
                "source_field": str(self.source_field),
                "text": str(self.text),
                "char_start": int(self.char_start),
                "char_end": int(self.char_end),
                "corroboration_count": int(self.corroboration_count),
                "supporting_email_ids": list(self.supporting_email_ids),
                "diagnostic_tokens": list(self.diagnostic_tokens),
            }
        )


def extract_diagnostic_tokens(text: str) -> set[str]:
    """Extract normalized IT diagnostic tokens (codes, [IP_ADDR]:port, versions, refs, files)."""
    raw = _coerce_text(text)
    if not raw:
        return set()
    found: set[str] = set()
    for pat in _DIAG_TOKEN_PATTERNS:
        for match in pat.finditer(raw):
            tok = _WS_RE.sub(" ", match.group(0).strip().lower())
            if tok:
                found.add(tok)
    return found


_SIGNATURE_CLUTTER_CUES: tuple[str, ...] = (
    "best regards",
    "kind regards",
    "warm regards",
    "regards",
    "solution engineering",
    "engineering center",
    "tower",
    "wing",
    "importance high",
    "thursday pm",
    "monday am",
    "tuesday pm",
    "wednesday pm",
    "friday pm",
    "sent from",
    "confidentiality notice",
    "please consider the environment",
    "this email and any attachments",
    "intended recipient",
    "affiliates subsidiaries",
    "ext ",
)


def compute_signature_clutter_score(text: str) -> float:
    """Return [0.0, 1.0] corporate signature/footer clutter score (0.0 if diagnostic tokens exist)."""
    raw = _coerce_text(text).strip()
    if not raw or len(extract_diagnostic_tokens(raw)) > 0:
        return 0.0
    low = _WS_RE.sub(" ", raw.lower())
    hits = 0
    for cue in _SIGNATURE_CLUTTER_CUES:
        if cue in low:
            hits += 1
    return float(min(1.0, hits / 4.0))


def is_boilerplate_sentence(text: str) -> bool:
    """Return True for pure greetings/sign-offs or high-clutter corporate footers without diagnostics."""
    clean = _coerce_text(text).strip()
    if not clean:
        return True
    if len(extract_diagnostic_tokens(clean)) > 0:
        return False
    if compute_signature_clutter_score(clean) >= 0.60:
        return True
    if len(clean.split()) > 14:
        return False
    return bool(_BOILERPLATE_RE.match(clean))


def _mask_protected_dots_same_len(text: str) -> str:
    """Replace dots inside IT tokens and abbreviations with a 1-char sentinel."""
    chars = list(text.replace(_DOT_MASK_CHAR, " "))
    for pat in _DOT_PROTECT_PATTERNS:
        for m in pat.finditer(text):
            for idx in range(m.start(), m.end()):
                if chars[idx] == ".":
                    chars[idx] = _DOT_MASK_CHAR
    return "".join(chars)


def split_it_safe_sentences(
    text: str,
    email_id: str = "email_0",
    email_order: int = 0,
    source_field: str = "body",
) -> list[SentenceUnit]:
    """Split text on sentence/newline boundaries without breaking IT dots; preserve exact offsets."""
    raw = _coerce_text(text)
    if not raw or not raw.strip():
        return []
    masked = _mask_protected_dots_same_len(raw)
    split_points: list[tuple[int, int]] = []
    start = 0
    for m in re.finditer(r"(?<=[.!?])\s+|\n+", masked):
        end = m.start()
        if end > start:
            split_points.append((start, end))
        start = m.end()
    if start < len(masked):
        split_points.append((start, len(masked)))

    units: list[SentenceUnit] = []
    for s_idx, (a, b) in enumerate(split_points):
        while a < b and raw[a].isspace():
            a += 1
        while b > a and raw[b - 1].isspace():
            b -= 1
        if a >= b:
            continue
        seg = raw[a:b]
        diag = tuple(sorted(extract_diagnostic_tokens(seg)))
        units.append(
            SentenceUnit(
                unit_id=len(units),
                email_id=str(email_id),
                email_order=int(email_order),
                sentence_idx=int(s_idx),
                source_field=str(source_field),
                text=seg,
                char_start=int(a),
                char_end=int(b),
                corroboration_count=1,
                supporting_email_ids=(str(email_id),),
                diagnostic_tokens=diag,
            )
        )
    return units


def extract_candidate_sentences(
    emails: Sequence[Mapping[str, Any]],
    config: SummarizerConfig,
) -> tuple[list[SentenceUnit], dict[str, dict[str, str]], set[str]]:
    """Extract deduplicated, corroborated, capped sentence candidates from masked emails."""
    source_map: dict[str, dict[str, str]] = {}
    all_diag_tokens: set[str] = set()
    per_email_kept: list[list[SentenceUnit]] = []
    per_email_fallback: list[list[SentenceUnit]] = []

    for e_order, item in enumerate(emails):
        eid = str(item.get("email_id", f"email_{e_order}"))
        subj = _coerce_text(item.get("masked_subject") if "masked_subject" in item else item.get("subject"))
        body = _coerce_text(item.get("masked_body") if "masked_body" in item else item.get("body"))
        source_map[eid] = {"subject": subj, "body": body}

        raw_units: list[SentenceUnit] = []
        if subj.strip():
            raw_units.extend(split_it_safe_sentences(subj, email_id=eid, email_order=e_order, source_field="subject"))
        if body.strip():
            raw_units.extend(split_it_safe_sentences(body, email_id=eid, email_order=e_order, source_field="body"))

        # Per-email deduplication FIRST (prevents same-email repetition inflating corroboration)
        seen_in_email: set[str] = set()
        dedup_email_units: list[SentenceUnit] = []
        for u in raw_units:
            all_diag_tokens.update(u.diagnostic_tokens)
            nk = _norm_key(u.text)
            if nk in seen_in_email:
                continue
            seen_in_email.add(nk)
            dedup_email_units.append(u)

        per_email_fallback.append(dedup_email_units[: config.max_sentences_per_email])
        kept_units: list[SentenceUnit] = []
        for u in dedup_email_units:
            if config.strip_boilerplate_sentences and is_boilerplate_sentence(u.text):
                continue
            if len(u.text) < config.min_sentence_chars and len(u.diagnostic_tokens) == 0:
                continue
            kept_units.append(u)
            if len(kept_units) >= config.max_sentences_per_email:
                break
        per_email_kept.append(kept_units)

    chosen_lists = per_email_kept if any(per_email_kept) else per_email_fallback

    # Round-robin across emails, deduplicating identical normalized sentences across distinct emails
    merged_by_key: dict[str, dict[str, Any]] = {}
    ordered_keys: list[str] = []
    max_len = max((len(lst) for lst in chosen_lists), default=0)

    for s_pos in range(max_len):
        for lst in chosen_lists:
            if s_pos >= len(lst):
                continue
            u = lst[s_pos]
            nk = _norm_key(u.text)
            if nk in merged_by_key:
                entry = merged_by_key[nk]
                entry["email_ids"].add(u.email_id)
            else:
                if len(ordered_keys) >= config.max_candidate_sentences:
                    continue
                merged_by_key[nk] = {"unit": u, "email_ids": {u.email_id}}
                ordered_keys.append(nk)

    candidates: list[SentenceUnit] = []
    for uid, nk in enumerate(ordered_keys):
        entry = merged_by_key[nk]
        u = entry["unit"]
        sup_ids = tuple(sorted(entry["email_ids"]))
        candidates.append(
            SentenceUnit(
                unit_id=uid,
                email_id=u.email_id,
                email_order=u.email_order,
                sentence_idx=u.sentence_idx,
                source_field=u.source_field,
                text=u.text,
                char_start=u.char_start,
                char_end=u.char_end,
                corroboration_count=len(sup_ids),
                supporting_email_ids=sup_ids,
                diagnostic_tokens=u.diagnostic_tokens,
            )
        )
    return candidates, source_map, all_diag_tokens


def compute_email_balanced_centroid(
    embeddings: np.ndarray,
    sentences: Sequence[SentenceUnit],
) -> np.ndarray:
    """Average normalized sentence embeddings per email FIRST, then across emails."""
    E = _safe_l2_normalize(embeddings)
    if E.shape[0] == 0:
        raise ValueError("embeddings cannot be empty.")
    if len(sentences) != E.shape[0]:
        raise ValueError("embeddings and sentences length mismatch.")
    by_email: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(sentences):
        by_email[s.email_id].append(i)
    email_means = np.stack([np.mean(E[idxs], axis=0) for idxs in by_email.values()], axis=0)
    return _safe_l2_normalize(np.mean(email_means, axis=0))


def _validate_embeddings(embeddings: np.ndarray, expected_rows: int) -> np.ndarray:
    arr = np.asarray(embeddings, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != expected_rows or arr.shape[1] == 0:
        raise ValueError(f"Expected 2D embeddings of shape ({expected_rows}, D>0), got {arr.shape}.")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("Embeddings contain NaN or infinite values.")
    return arr


def compute_personalized_lexrank(
    embeddings: np.ndarray,
    sentences: Sequence[SentenceUnit] | None = None,
    damping: float = 0.85,
    sim_threshold: float = 0.15,
    use_continuous_edge_weights: bool = True,
    max_iter: int = 150,
    tol: float = 1e-7,
    use_centroid_personalization: bool = True,
    personalization_eps: float = 0.05,
    external_centroid: np.ndarray | None = None,
) -> tuple[np.ndarray, int, bool, float]:
    """Run dangling-node-safe centroid-personalized LexRank power iteration."""
    arr = np.asarray(embeddings, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"Expected non-empty 2D embeddings, got shape {arr.shape}.")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("Embeddings contain NaN or infinite values.")
    n = arr.shape[0]
    if n == 1:
        return np.asarray([1.0], dtype=np.float64), 0, True, 0.0

    E = _safe_l2_normalize(arr)

    if use_centroid_personalization:
        if external_centroid is not None:
            c = np.asarray(external_centroid, dtype=np.float64).reshape(-1)
            if c.shape[0] != E.shape[1] or not bool(np.all(np.isfinite(c))):
                raise ValueError(f"external_centroid must be finite shape ({E.shape[1]},), got {c.shape}.")
            c = _safe_l2_normalize(c)
        elif sentences is not None:
            c = compute_email_balanced_centroid(E, sentences)
        else:
            c = _safe_l2_normalize(np.mean(E, axis=0))
        raw_v = np.maximum(0.0, E @ c) + float(personalization_eps)
        v = raw_v / float(np.sum(raw_v))
    else:
        v = np.full((n,), 1.0 / n, dtype=np.float64)

    S = E @ E.T
    np.fill_diagonal(S, 0.0)
    mask = S >= float(sim_threshold)
    if use_continuous_edge_weights:
        A = np.where(mask, np.maximum(0.0, S), 0.0)
    else:
        A = mask.astype(np.float64)

    row_sums = A.sum(axis=1)
    P = np.zeros((n, n), dtype=np.float64)
    nonzero = row_sums > _EPS
    if np.any(nonzero):
        P[nonzero] = A[nonzero] / row_sums[nonzero, None]
    if np.any(~nonzero):
        P[~nonzero] = v  # dangling rows teleport strictly according to v

    r = v.copy()
    d = float(damping)
    converged = False
    residual = 0.0
    n_iters = 0
    for it in range(1, int(max_iter) + 1):
        n_iters = it
        r_next = (1.0 - d) * v + d * (P.T @ r)
        r_next = np.maximum(0.0, r_next)
        s_next = float(np.sum(r_next))
        if s_next > _EPS:
            r_next /= s_next
        residual = float(np.sum(np.abs(r_next - r)))
        r = r_next
        if residual < float(tol):
            converged = True
            break

    return r, n_iters, converged, residual


def compute_composite_sentence_relevance(
    lexrank_scores: np.ndarray,
    sentences: Sequence[SentenceUnit],
    config: SummarizerConfig,
) -> np.ndarray:
    """Combine normalized LexRank centrality with bounded diagnostic & corroboration boosts."""
    lr = np.asarray(lexrank_scores, dtype=np.float64)
    n = lr.shape[0]
    if n == 0:
        return np.zeros((0,), dtype=np.float64)
    lr_min = float(np.min(lr))
    lr_max = float(np.max(lr))
    if lr_max - lr_min > _EPS:
        base = (lr - lr_min) / (lr_max - lr_min)
    else:
        base = np.ones((n,), dtype=np.float64)

    out = np.zeros((n,), dtype=np.float64)
    for i, s in enumerate(sentences):
        diag_boost = config.diagnostic_boost_weight * min(1.0, len(s.diagnostic_tokens) / 2.0)
        corr_boost = config.corroboration_boost_weight * min(
            1.0, math.log1p(max(0, s.corroboration_count - 1)) / math.log1p(5.0)
        )
        clutter_pen = 0.22 * compute_signature_clutter_score(s.text)
        out[i] = max(0.0, base[i] + diag_boost + corr_boost - clutter_pen)

    denom = float(np.max(out))
    if denom > 1.0:
        out = out / denom
    return np.clip(out, 0.0, 1.0)


def select_submodular_mmr_sentences(
    relevance: np.ndarray,
    embeddings: np.ndarray,
    sentences: Sequence[SentenceUnit],
    config: SummarizerConfig,
    max_sentences: int | None = None,
    max_summary_chars: int | None = None,
) -> list[int]:
    """Select diverse, high-coverage sentences via submodular facility-location MMR."""
    n = len(sentences)
    if n == 0:
        return []
    k = config.max_sentences if max_sentences is None else _require_int(max_sentences, "max_sentences", min_inclusive=1)
    char_budget = (
        config.max_summary_chars
        if max_summary_chars is None
        else _require_int(max_summary_chars, "max_summary_chars", min_inclusive=1)
    )
    E = _safe_l2_normalize(embeddings)
    sim = E @ E.T
    pos_sim = np.maximum(0.0, sim)

    selected: list[int] = []
    covered_emails: set[str] = set()
    current_max_cov = np.zeros((n,), dtype=np.float64)
    current_chars = 0

    for _ in range(min(k, n)):
        best_idx: int | None = None
        best_key: tuple[float, float, int, int, int] | None = None

        for cand in range(n):
            if cand in selected:
                continue
            cand_len = len(sentences[cand].text)
            added_chars = cand_len if not selected else (current_chars + 1 + cand_len)
            if selected and added_chars > char_budget:
                continue

            if selected:
                max_sim_sel = float(np.max(sim[cand, selected]))
                if max_sim_sel >= config.dedup_cos_threshold:
                    continue
            else:
                max_sim_sel = 0.0

            marginal_cov = float(np.mean(np.maximum(current_max_cov, pos_sim[cand]) - current_max_cov))
            novel_bonus = config.novel_email_bonus if sentences[cand].email_id not in covered_emails else 0.0
            score = (
                config.mmr_lambda * float(relevance[cand])
                + config.facility_coverage_weight * marginal_cov
                - (1.0 - config.mmr_lambda) * max_sim_sel
                + novel_bonus
            )
            key = (
                -round(score, 12),
                -round(float(relevance[cand]), 12),
                int(sentences[cand].email_order),
                int(sentences[cand].sentence_idx),
                int(cand),
            )
            if best_key is None or key < best_key:
                best_key = key
                best_idx = cand

        if best_idx is None:
            break
        selected.append(best_idx)
        covered_emails.add(sentences[best_idx].email_id)
        current_max_cov = np.maximum(current_max_cov, pos_sim[best_idx])
        current_chars = (
            len(sentences[best_idx].text)
            if len(selected) == 1
            else (current_chars + 1 + len(sentences[best_idx].text))
        )

    selected.sort(key=lambda i: (sentences[i].email_order, sentences[i].sentence_idx, i))
    return selected


def compute_mean_pairwise_redundancy(embeddings: np.ndarray, indices: Sequence[int]) -> float:
    """Mean pairwise cosine similarity among selected sentence indices (0.0 if < 2 selected)."""
    if len(indices) < 2:
        return 0.0
    E = _safe_l2_normalize(embeddings)
    S = E[list(indices)] @ E[list(indices)].T
    iu = np.triu_indices(len(indices), k=1)
    return float(np.mean(S[iu]))


def compute_centroid_coverage(embeddings: np.ndarray, indices: Sequence[int]) -> float:
    """Facility-location coverage: mean_i max_{j in indices} max(0, cos(e_i, e_j))."""
    if len(indices) == 0 or embeddings.shape[0] == 0:
        return 0.0
    E = _safe_l2_normalize(embeddings)
    pos_sim = np.maximum(0.0, E @ E[list(indices)].T)
    return float(np.mean(np.max(pos_sim, axis=1)))


def compute_pool_token_recall(summary_text: str, candidate_sentences: Sequence[SentenceUnit]) -> float:
    """Offline unigram content-token coverage ratio against candidate sentence vocabulary."""
    if not candidate_sentences or not summary_text.strip():
        return 0.0
    pool_tokens: set[str] = set()
    for s in candidate_sentences:
        for tok in _WORD_RE.findall(s.text.lower()):
            if len(tok) >= 3 and tok not in _STOPWORDS:
                pool_tokens.add(tok)
    if not pool_tokens:
        return 0.0
    sum_tokens = {tok for tok in _WORD_RE.findall(summary_text.lower()) if len(tok) >= 3 and tok not in _STOPWORDS}
    return float(len(sum_tokens & pool_tokens) / len(pool_tokens))


@dataclass(frozen=True)
class SummaryResult:
    """Immutable verbatim extractive incident summary with quality & provenance metrics."""

    summary_text: str
    selected_sentences: tuple[SentenceUnit, ...]
    selected_lexrank_scores: tuple[float, ...]
    selected_relevance_scores: tuple[float, ...]
    source_email_ids: tuple[str, ...]
    n_input_emails: int
    n_candidate_sentences: int
    n_selected_sentences: int
    total_input_chars: int
    summary_chars: int
    compression_ratio: float
    extractive_faithfulness: float
    mmr_mean_pairwise_redundancy: float
    naive_topk_redundancy: float
    lead_k_redundancy: float
    redundancy_reduction_vs_topk: float
    mmr_centroid_coverage: float
    naive_topk_centroid_coverage: float
    lead_k_centroid_coverage: float
    pool_token_recall: float
    diagnostic_tokens_input: tuple[str, ...]
    diagnostic_tokens_preserved: tuple[str, ...]
    diagnostic_token_recall: float | None
    email_coverage_ratio: float
    max_corroboration_count: int
    converged: bool
    converged_iters: int
    l1_residual: float
    latency_ms: float
    config_version: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize SummaryResult into pure JSON-safe native Python scalars."""
        return _json_safe(
            {
                "summary_text": str(self.summary_text),
                "selected_sentences": [s.to_dict() for s in self.selected_sentences],
                "selected_lexrank_scores": [float(x) for x in self.selected_lexrank_scores],
                "selected_relevance_scores": [float(x) for x in self.selected_relevance_scores],
                "source_email_ids": list(self.source_email_ids),
                "n_input_emails": int(self.n_input_emails),
                "n_candidate_sentences": int(self.n_candidate_sentences),
                "n_selected_sentences": int(self.n_selected_sentences),
                "total_input_chars": int(self.total_input_chars),
                "summary_chars": int(self.summary_chars),
                "compression_ratio": float(self.compression_ratio),
                "extractive_faithfulness": float(self.extractive_faithfulness),
                "mmr_mean_pairwise_redundancy": float(self.mmr_mean_pairwise_redundancy),
                "naive_topk_redundancy": float(self.naive_topk_redundancy),
                "lead_k_redundancy": float(self.lead_k_redundancy),
                "redundancy_reduction_vs_topk": float(self.redundancy_reduction_vs_topk),
                "mmr_centroid_coverage": float(self.mmr_centroid_coverage),
                "naive_topk_centroid_coverage": float(self.naive_topk_centroid_coverage),
                "lead_k_centroid_coverage": float(self.lead_k_centroid_coverage),
                "pool_token_recall": float(self.pool_token_recall),
                "diagnostic_tokens_input": list(self.diagnostic_tokens_input),
                "diagnostic_tokens_preserved": list(self.diagnostic_tokens_preserved),
                "diagnostic_token_recall": float(self.diagnostic_token_recall) if self.diagnostic_token_recall is not None else None,
                "email_coverage_ratio": float(self.email_coverage_ratio),
                "max_corroboration_count": int(self.max_corroboration_count),
                "converged": bool(self.converged),
                "converged_iters": int(self.converged_iters),
                "l1_residual": float(self.l1_residual),
                "latency_ms": float(self.latency_ms),
                "config_version": str(self.config_version),
            }
        )


class LexRankSummarizer:
    """Offline extractive incident summarizer combining personalized LexRank and submodular MMR."""

    def __init__(self, config: SummarizerConfig | None = None) -> None:
        self.config: SummarizerConfig = SummarizerConfig() if config is None else config

    def _empty_result(self, n_input_emails: int, total_input_chars: int, latency_ms: float) -> SummaryResult:
        return SummaryResult(
            summary_text="",
            selected_sentences=(),
            selected_lexrank_scores=(),
            selected_relevance_scores=(),
            source_email_ids=(),
            n_input_emails=n_input_emails,
            n_candidate_sentences=0,
            n_selected_sentences=0,
            total_input_chars=total_input_chars,
            summary_chars=0,
            compression_ratio=0.0,
            extractive_faithfulness=1.0,
            mmr_mean_pairwise_redundancy=0.0,
            naive_topk_redundancy=0.0,
            lead_k_redundancy=0.0,
            redundancy_reduction_vs_topk=0.0,
            mmr_centroid_coverage=0.0,
            naive_topk_centroid_coverage=0.0,
            lead_k_centroid_coverage=0.0,
            pool_token_recall=0.0,
            diagnostic_tokens_input=(),
            diagnostic_tokens_preserved=(),
            diagnostic_token_recall=None,
            email_coverage_ratio=0.0,
            max_corroboration_count=0,
            converged=True,
            converged_iters=0,
            l1_residual=0.0,
            latency_ms=float(latency_ms),
            config_version=self.config.config_version,
        )

    def summarize_from_embeddings(
        self,
        candidates: Sequence[SentenceUnit],
        embeddings: np.ndarray,
        source_map: Mapping[str, Mapping[str, str]],
        n_input_emails: int,
        all_input_diag_tokens: set[str] | None = None,
        external_centroid: np.ndarray | None = None,
        max_sentences: int | None = None,
        max_summary_chars: int | None = None,
        t0: float | None = None,
    ) -> SummaryResult:
        start_t = time.perf_counter() if t0 is None else t0
        total_chars = sum(len(v.get("subject", "")) + len(v.get("body", "")) for v in source_map.values())
        n = len(candidates)
        if n == 0:
            return self._empty_result(n_input_emails, total_chars, (time.perf_counter() - start_t) * 1000.0)

        E = _validate_embeddings(embeddings, n)
        cfg = self.config
        k = cfg.max_sentences if max_sentences is None else _require_int(max_sentences, "max_sentences", min_inclusive=1)

        lr_scores, n_iters, converged, residual = compute_personalized_lexrank(
            E,
            sentences=candidates,
            damping=cfg.damping,
            sim_threshold=cfg.sim_threshold,
            use_continuous_edge_weights=cfg.use_continuous_edge_weights,
            max_iter=cfg.max_iter,
            tol=cfg.tol,
            use_centroid_personalization=cfg.use_centroid_personalization,
            personalization_eps=cfg.personalization_eps,
            external_centroid=external_centroid,
        )
        relevance = compute_composite_sentence_relevance(lr_scores, candidates, cfg)
        selected_idx = select_submodular_mmr_sentences(
            relevance, E, candidates, cfg, max_sentences=k, max_summary_chars=max_summary_chars
        )

        # Baselines on exact same pool for transparent comparative telemetry
        topk_idx = sorted(range(n), key=lambda i: (-round(float(lr_scores[i]), 12), i))[: min(k, n)]
        lead_idx = list(range(min(k, n)))

        selected_units = tuple(candidates[i] for i in selected_idx)
        summary_text = " ".join(u.text for u in selected_units)

        # Programmatic 100% verbatim provenance check
        verified = 0
        for u in selected_units:
            src_txt = source_map.get(u.email_id, {}).get(u.source_field, "")
            if src_txt[u.char_start:u.char_end] == u.text:
                verified += 1
        faithfulness = float(verified / len(selected_units)) if selected_units else 1.0

        src_email_ids: set[str] = set()
        preserved_diag: set[str] = set()
        for u in selected_units:
            src_email_ids.add(u.email_id)
            src_email_ids.update(u.supporting_email_ids)
            preserved_diag.update(u.diagnostic_tokens)

        in_diag = set(all_input_diag_tokens) if all_input_diag_tokens is not None else {
            t for u in candidates for t in u.diagnostic_tokens
        }
        diag_recall = float(len(preserved_diag & in_diag) / len(in_diag)) if in_diag else None

        mmr_red = compute_mean_pairwise_redundancy(E, selected_idx)
        topk_red = compute_mean_pairwise_redundancy(E, topk_idx)
        lead_red = compute_mean_pairwise_redundancy(E, lead_idx)
        red_reduction = float(topk_red - mmr_red)

        mmr_cov = compute_centroid_coverage(E, selected_idx)
        topk_cov = compute_centroid_coverage(E, topk_idx)
        lead_cov = compute_centroid_coverage(E, lead_idx)

        pool_rec = compute_pool_token_recall(summary_text, candidates)
        sum_chars = len(summary_text)
        comp_ratio = float(sum_chars / total_chars) if total_chars > 0 else 0.0
        email_cov = float(len(src_email_ids) / n_input_emails) if n_input_emails > 0 else 0.0
        max_corr = max((u.corroboration_count for u in selected_units), default=0)

        return SummaryResult(
            summary_text=summary_text,
            selected_sentences=selected_units,
            selected_lexrank_scores=tuple(float(lr_scores[i]) for i in selected_idx),
            selected_relevance_scores=tuple(float(relevance[i]) for i in selected_idx),
            source_email_ids=tuple(sorted(src_email_ids)),
            n_input_emails=int(n_input_emails),
            n_candidate_sentences=int(n),
            n_selected_sentences=len(selected_units),
            total_input_chars=int(total_chars),
            summary_chars=int(sum_chars),
            compression_ratio=comp_ratio,
            extractive_faithfulness=faithfulness,
            mmr_mean_pairwise_redundancy=mmr_red,
            naive_topk_redundancy=topk_red,
            lead_k_redundancy=lead_red,
            redundancy_reduction_vs_topk=red_reduction,
            mmr_centroid_coverage=mmr_cov,
            naive_topk_centroid_coverage=topk_cov,
            lead_k_centroid_coverage=lead_cov,
            pool_token_recall=pool_rec,
            diagnostic_tokens_input=tuple(sorted(in_diag)),
            diagnostic_tokens_preserved=tuple(sorted(preserved_diag & in_diag)),
            diagnostic_token_recall=diag_recall,
            email_coverage_ratio=email_cov,
            max_corroboration_count=int(max_corr),
            converged=bool(converged),
            converged_iters=int(n_iters),
            l1_residual=float(residual),
            latency_ms=float((time.perf_counter() - start_t) * 1000.0),
            config_version=cfg.config_version,
        )

    def summarize_emails(
        self,
        emails: Sequence[Mapping[str, Any]],
        embedder: MiniLMEmbedder,
        external_centroid: np.ndarray | None = None,
        max_sentences: int | None = None,
        max_summary_chars: int | None = None,
    ) -> SummaryResult:
        """Extract candidates, encode once via CPU MiniLM, and return verbatim summary."""
        t0 = time.perf_counter()
        if not emails:
            return self._empty_result(0, 0, (time.perf_counter() - t0) * 1000.0)
        candidates, source_map, all_diag = extract_candidate_sentences(emails, self.config)
        if not candidates:
            total_chars = sum(len(v.get("subject", "")) + len(v.get("body", "")) for v in source_map.values())
            return self._empty_result(len(emails), total_chars, (time.perf_counter() - t0) * 1000.0)
        texts = [u.text for u in candidates]
        embs = embedder.encode(texts)
        return self.summarize_from_embeddings(
            candidates,
            embs,
            source_map=source_map,
            n_input_emails=len(emails),
            all_input_diag_tokens=all_diag,
            external_centroid=external_centroid,
            max_sentences=max_sentences,
            max_summary_chars=max_summary_chars,
            t0=t0,
        )


def benchmark_summarization_methods(
    emails: Sequence[Mapping[str, Any]],
    embedder: MiniLMEmbedder,
    external_centroid: np.ndarray | None = None,
    max_sentences: int = 3,
    max_summary_chars: int = 600,
) -> dict[str, dict[str, Any]]:
    """Compare 4 extractive summarization methods fairly on ONE shared MiniLM encoding pass."""
    base_cfg = SummarizerConfig(max_sentences=max_sentences, max_summary_chars=max_summary_chars)
    candidates, source_map, all_diag = extract_candidate_sentences(emails, base_cfg)
    if not candidates:
        empty = {
            "summary_text": "",
            "n_selected": 0,
            "extractive_faithfulness": 1.0,
            "mean_pairwise_redundancy": 0.0,
            "centroid_coverage": 0.0,
            "diagnostic_token_recall": None,
            "email_coverage_ratio": 0.0,
            "pool_token_recall": 0.0,
            "latency_ms": 0.0,
        }
        return {
            "lead_k": dict(empty),
            "uniform_lexrank_topk": dict(empty),
            "personalized_lexrank_topk": dict(empty),
            "personalized_lexrank_submod_mmr": dict(empty),
        }

    embs = embedder.encode([u.text for u in candidates])
    n_emails = len(emails)

    def _stats(sel_idx: list[int], elapsed_ms: float) -> dict[str, Any]:
        units = [candidates[i] for i in sel_idx]
        text = " ".join(u.text for u in units)
        ver = sum(
            1 for u in units if source_map.get(u.email_id, {}).get(u.source_field, "")[u.char_start:u.char_end] == u.text
        )
        faith = float(ver / len(units)) if units else 1.0
        diag_pres = {t for u in units for t in u.diagnostic_tokens} & all_diag
        diag_rec = float(len(diag_pres) / len(all_diag)) if all_diag else None
        e_cov_ids = {u.email_id for u in units} | {eid for u in units for eid in u.supporting_email_ids}
        return _json_safe(
            {
                "summary_text": text,
                "n_selected": len(units),
                "extractive_faithfulness": faith,
                "mean_pairwise_redundancy": compute_mean_pairwise_redundancy(embs, sel_idx),
                "centroid_coverage": compute_centroid_coverage(embs, sel_idx),
                "diagnostic_token_recall": diag_rec,
                "email_coverage_ratio": float(len(e_cov_ids) / n_emails) if n_emails > 0 else 0.0,
                "pool_token_recall": compute_pool_token_recall(text, candidates),
                "latency_ms": float(elapsed_ms),
            }
        )

    k = min(max_sentences, len(candidates))

    t0 = time.perf_counter()
    lead_idx = list(range(k))
    lead_out = _stats(lead_idx, (time.perf_counter() - t0) * 1000.0)

    t1 = time.perf_counter()
    u_lr, _, _, _ = compute_personalized_lexrank(
        embs, sentences=candidates, use_centroid_personalization=False,
        damping=base_cfg.damping, sim_threshold=base_cfg.sim_threshold,
    )
    u_idx = sorted(sorted(range(len(candidates)), key=lambda i: (-round(float(u_lr[i]), 12), i))[:k])
    u_out = _stats(u_idx, (time.perf_counter() - t1) * 1000.0)

    t2 = time.perf_counter()
    p_lr, _, _, _ = compute_personalized_lexrank(
        embs, sentences=candidates, use_centroid_personalization=True,
        external_centroid=external_centroid,
        damping=base_cfg.damping, sim_threshold=base_cfg.sim_threshold,
    )
    p_idx = sorted(sorted(range(len(candidates)), key=lambda i: (-round(float(p_lr[i]), 12), i))[:k])
    p_out = _stats(p_idx, (time.perf_counter() - t2) * 1000.0)

    t3 = time.perf_counter()
    full_res = LexRankSummarizer(base_cfg).summarize_from_embeddings(
        candidates, embs, source_map, n_emails, all_diag, external_centroid=external_centroid, t0=t3
    )
    full_out = _json_safe(
        {
            "summary_text": full_res.summary_text,
            "n_selected": full_res.n_selected_sentences,
            "extractive_faithfulness": full_res.extractive_faithfulness,
            "mean_pairwise_redundancy": full_res.mmr_mean_pairwise_redundancy,
            "centroid_coverage": full_res.mmr_centroid_coverage,
            "diagnostic_token_recall": full_res.diagnostic_token_recall,
            "email_coverage_ratio": full_res.email_coverage_ratio,
            "pool_token_recall": full_res.pool_token_recall,
            "latency_ms": full_res.latency_ms,
        }
    )

    return {
        "lead_k": lead_out,
        "uniform_lexrank_topk": u_out,
        "personalized_lexrank_topk": p_out,
        "personalized_lexrank_submod_mmr": full_out,
    }


def summarize_cluster_from_sqlite(
    conn: sqlite3.Connection,
    cluster_id: int,
    embedder: MiniLMEmbedder,
    summarizer: LexRankSummarizer | None = None,
    limit: int = 25,
    lookback_hours: int | None = None,
    reference_utc: str | datetime | None = None,
) -> SummaryResult:
    """Summarize masked complaints in a SQLite cluster using stored centroid_blob when valid."""
    cid = _require_int(cluster_id, "cluster_id", min_inclusive=1)
    lim = _require_int(limit, "limit", min_inclusive=1)
    active_sum = LexRankSummarizer() if summarizer is None else summarizer

    c_row = conn.execute(
        "SELECT centroid_blob FROM clusters WHERE cluster_id = ?", (cid,)
    ).fetchone()
    ext_centroid: np.ndarray | None = None
    if c_row is not None and c_row["centroid_blob"] is not None:
        blob = bytes(c_row["centroid_blob"])
        if len(blob) == VECTOR_BLOB_BYTES:
            vec = np.frombuffer(blob, dtype=np.float32).copy()
            if vec.shape == (EMBEDDING_DIM,) and bool(np.all(np.isfinite(vec))):
                ext_centroid = vec

    rows = conn.execute(
        """
        SELECT
            e.email_id,
            c.masked_subject,
            c.masked_body,
            e.received_at
        FROM complaints c
        JOIN emails_ingested e ON c.email_id = e.email_id
        WHERE c.cluster_id = ?
        ORDER BY e.received_at DESC, c.complaint_id DESC
        LIMIT ?
        """,
        (cid, lim),
    ).fetchall()

    cutoff_dt: datetime | None = None
    ref_dt: datetime | None = None
    if lookback_hours is not None:
        lb = _require_int(lookback_hours, "lookback_hours", min_inclusive=1)
        if reference_utc is None:
            ref_dt = datetime.now(timezone.utc)
        elif isinstance(reference_utc, datetime):
            ref_dt = reference_utc if reference_utc.tzinfo else reference_utc.replace(tzinfo=timezone.utc)
            ref_dt = ref_dt.astimezone(timezone.utc)
        else:
            raw_r = str(reference_utc).strip()
            iso_r = raw_r[:-1] + "+00:00" if raw_r.endswith(("Z", "z")) else raw_r
            ref_dt = datetime.fromisoformat(iso_r)
            ref_dt = ref_dt if ref_dt.tzinfo else ref_dt.replace(tzinfo=timezone.utc)
            ref_dt = ref_dt.astimezone(timezone.utc)
        cutoff_dt = ref_dt - timedelta(hours=lb)

    emails: list[dict[str, str]] = []
    for row in rows:
        if cutoff_dt is not None and ref_dt is not None:
            ts_raw = str(row["received_at"]).strip()
            iso_t = ts_raw[:-1] + "+00:00" if ts_raw.endswith(("Z", "z")) else ts_raw
            try:
                ts_dt = datetime.fromisoformat(iso_t)
                ts_dt = ts_dt if ts_dt.tzinfo else ts_dt.replace(tzinfo=timezone.utc)
                ts_dt = ts_dt.astimezone(timezone.utc)
            except ValueError:
                continue
            if ts_dt < cutoff_dt or ts_dt > ref_dt + timedelta(seconds=59):
                continue
        emails.append(
            {
                "email_id": str(row["email_id"]),
                "masked_subject": str(row["masked_subject"]),
                "masked_body": str(row["masked_body"]),
            }
        )

    return active_sum.summarize_emails(emails, embedder=embedder, external_centroid=ext_centroid)
