"""Hybrid BM25F + CPU MiniLM SOP engine, DAG temporal governance, 6-gate drafter & SQLite approval state machine."""

from __future__ import annotations

import hashlib
import json
import math
import numbers
import os
import re
import sqlite3
import tempfile
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config.settings import IT_DEPARTMENTS, PROJECT_ROOT
from core.embedder import EMBEDDING_DIM, MiniLMEmbedder, format_email_for_embedding
from core.pii_masker import mask_text

DEFAULT_SOPS_PATH: Path = PROJECT_ROOT / "data" / "sops" / "nexora_sops_v1.json"
SOPS_SCHEMA_VERSION: str = "sops_v1"
VALID_RETRIEVAL_MODES: frozenset[str] = frozenset(
    {"HYBRID_RRF", "HYBRID_LINEAR", "DENSE_ONLY", "BM25F_ONLY"}
)
VALID_DRAFT_OUTCOMES: frozenset[str] = frozenset(
    {
        "GROUNDED_SOP_DRAFT",
        "OUTAGE_ADVISORY_DRAFT",
        "ACKNOWLEDGMENT_NON_AUTO_ROUTE",
        "SECURITY_HOLD_ESCALATION",
        "ABSTAIN_LOW_RELEVANCE",
        "ABSTAIN_AMBIGUOUS_SOP",
        "ABSTAIN_NO_ACTIVE_SOP",
    }
)
ALLOWED_TEMPLATE_SLOTS: frozenset[str] = frozenset(
    {
        "incident_banner",
        "ticket_ref",
        "department",
        "priority_level",
        "sla_eta",
        "sop_id",
        "sop_version",
        "sop_title",
        "resolution_steps_block",
        "escalation_contact",
    }
)
PENDING_APPROVAL_STATUS: str = "PENDING_APPROVAL"
VALID_APPROVAL_ACTIONS: frozenset[str] = frozenset({"APPROVED", "EDITED_APPROVED", "REJECTED"})

_TEMPLATE_SLOT_RE = re.compile(r"\{([^{}]+)\}")
_CTRL_HEADER_RE = re.compile(r"[\r\n\x00]+")
_WS_RE = re.compile(r"\s+")
_INTERNAL_ALIAS_RE = re.compile(r"(?i)\b[A-Za-z0-9._%+-]+@nexora\.internal\b")
_BM25_TOKEN_RE = re.compile(
    r"\[ip_addr\]:\d{2,5}"
    r"|\b(?:ora|sql|err|http|tls|ssl|dns|vpn|smtp|ldap|krb)[-\s_]?\d{3,5}\b"
    r"|\b802\.1x\b"
    r"|\b[a-z0-9_-]+\.(?:pst|ost|dll|exe|log|json|csv|yaml|yml|conf|cfg|py|js|sql|cer|pem)\b"
    r"|\b[a-z0-9][a-z0-9_\-\.]*[a-z0-9]\b"
    r"|\b[a-z0-9]\b",
    re.IGNORECASE,
)
_BM25_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
        "have", "has", "had", "not", "but", "our", "your", "their", "you", "can",
        "will", "into", "on", "in", "at", "to", "of", "by", "is", "it", "or", "as",
        "an", "be", "my", "we", "me", "if", "no", "up", "so", "do", "all",
    }
)
_SECURITY_HOLD_RE = re.compile(
    r"(?i)\b(?:"
    r"unauthorized\s+access"
    r"|ransomware"
    r"|account\s+compromised"
    r"|compromised\s+(?:account|credentials?|server|domain)"
    r"|phishing\s+credential\s+stolen"
    r"|stolen\s+credentials?"
    r"|data\s+exfiltration"
    r"|data\s+breach"
    r"|suspicious\s+login\s+from\s+unknown\s+country"
    r"|active\s+intrusion"
    r"|malware\s+outbreak"
    r")\b"
)
_TERMINAL_AUDIT_ACTIONS: tuple[str, ...] = (
    "DRAFT_APPROVED",
    "DRAFT_EDITED_APPROVED",
    "DRAFT_REJECTED",
)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fv = float(value)
        return fv if math.isfinite(fv) else None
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
) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"Parameter '{name}' must be a real number, got {value!r}")
    fv = float(value)
    if not math.isfinite(fv):
        raise ValueError(f"Parameter '{name}' must be finite, got {fv!r}")
    if min_inclusive is not None and not (fv >= min_inclusive):
        raise ValueError(f"Parameter '{name}' must be >= {min_inclusive}, got {fv!r}")
    if min_exclusive is not None and not (fv > min_exclusive):
        raise ValueError(f"Parameter '{name}' must be > {min_exclusive}, got {fv!r}")
    if max_inclusive is not None and not (fv <= max_inclusive):
        raise ValueError(f"Parameter '{name}' must be <= {max_inclusive}, got {fv!r}")
    return fv


def _require_int(value: Any, name: str, *, min_inclusive: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"Parameter '{name}' must be an integer, got {value!r}")
    iv = int(value)
    if min_inclusive is not None and iv < min_inclusive:
        raise ValueError(f"Parameter '{name}' must be >= {min_inclusive}, got {iv!r}")
    return iv


def _coerce_text(val: Any) -> str:
    if val is None:
        return ""
    try:
        if pd.isna(val):
            return ""
    except (TypeError, ValueError):
        pass
    return str(val).strip()


def _parse_iso_date(raw: str | date) -> date:
    if isinstance(raw, date) and not isinstance(raw, datetime):
        return raw
    if isinstance(raw, datetime):
        return raw.date()
    try:
        return date.fromisoformat(str(raw).strip()[:10])
    except ValueError as exc:
        raise ValueError(f"Invalid ISO date: {raw!r}") from exc


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_json_safe(dict(payload)), indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".sop_", suffix=".tmp", dir=str(out_path.parent))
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


def _tokenize_bm25(text: str) -> list[str]:
    clean = _coerce_text(text).lower()
    if not clean:
        return []
    tokens: list[str] = []
    for m in _BM25_TOKEN_RE.finditer(clean):
        tok = m.group(0).strip(".,;:()")
        if not tok or tok in _BM25_STOPWORDS:
            continue
        # Normalize whitespace inside diagnostic codes like "http 503" -> "http_503"
        tok = re.sub(r"\s+", "_", tok)
        tokens.append(tok)
    return tokens


def sanitize_subject_line(text: str) -> str:
    """Strip CR/LF/NUL control characters and collapse whitespace to prevent header injection."""
    raw = _coerce_text(text)
    cleaned = _CTRL_HEADER_RE.sub(" ", raw)
    return _WS_RE.sub(" ", cleaned).strip()


def _validate_template_slots(template: str, sop_id: str) -> None:
    if not isinstance(template, str) or not template.strip():
        raise ValueError(f"SOP '{sop_id}' reply_template must be a non-empty string.")
    for m in _TEMPLATE_SLOT_RE.finditer(template):
        slot_name = m.group(1).strip()
        if slot_name not in ALLOWED_TEMPLATE_SLOTS:
            raise ValueError(
                f"SOP '{sop_id}' uses disallowed template slot '{{{slot_name}}}'; "
                f"allowed={sorted(ALLOWED_TEMPLATE_SLOTS)}"
            )


def render_safe_template(template: str, slots: Mapping[str, str]) -> str:
    """Single-pass allowlisted regex substitution immune to str.format() injection."""
    _validate_template_slots(template, "runtime")
    safe_slots = {k: str(slots.get(k, "")) for k in ALLOWED_TEMPLATE_SLOTS}

    def _replace(match: re.Match[str]) -> str:
        name = match.group(1).strip()
        return safe_slots[name]

    rendered = _TEMPLATE_SLOT_RE.sub(_replace, template)
    # Check ONLY whether any literal allowlisted slot marker remains unresolved from the template itself
    for slot_name in ALLOWED_TEMPLATE_SLOTS:
        token = "{" + slot_name + "}"
        if token in template and token in rendered:
            # Verify whether the token originated from an untrusted slot value
            in_values = any(token in val for val in safe_slots.values())
            if not in_values:
                raise RuntimeError(f"Unresolved template placeholder detected: {token}")
    return rendered


def assert_zero_raw_pii_in_draft(text: str) -> None:
    """Reject draft text containing raw PII while whitelisting internal @nexora.internal aliases."""
    sanitized = _INTERNAL_ALIAS_RE.sub("[INTERNAL_ALIAS]", _coerce_text(text))
    res = mask_text(sanitized)
    if res.redaction_count > 0:
        raise ValueError(
            f"Raw PII detected in draft text (entity types: {sorted(res.pii_types.keys())})."
        )


def _compute_draft_sha256(subject: str, body: str) -> str:
    payload = f"{subject}\n{body}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class SOPDrafterConfig:
    """Validated configuration for hybrid BM25F + MiniLM SOP retrieval & 6-gate drafting."""

    retrieval_mode: str = "HYBRID_RRF"
    rrf_k: int = 20
    w_dense: float = 0.65
    w_bm25: float = 0.35
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    bm25f_field_weights: tuple[tuple[str, float], ...] = (
        ("title", 2.5),
        ("diagnostic_keywords", 3.5),
        ("trigger_summary", 1.5),
        ("resolution_steps", 1.0),
    )
    tau_sop_sim: float = 0.42
    bm25_exact_code_rescue_sim: float = 0.34
    tau_sop_margin: float = 0.04
    high_conf_margin_bypass: float = 0.72
    enforce_department_isolation: bool = True
    enable_security_hold_gate: bool = True
    enable_outage_banner_override: bool = True
    top_k_candidates: int = 3
    config_version: str = "sop_bm25f_rrf_v1"

    def __post_init__(self) -> None:
        if self.retrieval_mode not in VALID_RETRIEVAL_MODES:
            raise ValueError(
                f"Invalid retrieval_mode {self.retrieval_mode!r}; expected {sorted(VALID_RETRIEVAL_MODES)}."
            )
        object.__setattr__(self, "rrf_k", _require_int(self.rrf_k, "rrf_k", min_inclusive=1))
        wd = _require_real_float(self.w_dense, "w_dense", min_inclusive=0.0, max_inclusive=1.0)
        wb = _require_real_float(self.w_bm25, "w_bm25", min_inclusive=0.0, max_inclusive=1.0)
        if abs((wd + wb) - 1.0) > 1e-6:
            raise ValueError(f"w_dense + w_bm25 must sum to 1.0, got {wd + wb}.")
        object.__setattr__(self, "w_dense", wd)
        object.__setattr__(self, "w_bm25", wb)
        object.__setattr__(self, "bm25_k1", _require_real_float(self.bm25_k1, "bm25_k1", min_exclusive=0.0))
        object.__setattr__(self, "bm25_b", _require_real_float(self.bm25_b, "bm25_b", min_inclusive=0.0, max_inclusive=1.0))
        tau_s = _require_real_float(self.tau_sop_sim, "tau_sop_sim", min_inclusive=0.0, max_inclusive=1.0)
        rescue = _require_real_float(
            self.bm25_exact_code_rescue_sim, "bm25_exact_code_rescue_sim", min_inclusive=0.0, max_inclusive=tau_s
        )
        object.__setattr__(self, "tau_sop_sim", tau_s)
        object.__setattr__(self, "bm25_exact_code_rescue_sim", rescue)
        object.__setattr__(self, "tau_sop_margin", _require_real_float(self.tau_sop_margin, "tau_sop_margin", min_inclusive=0.0, max_inclusive=1.0))
        object.__setattr__(self, "high_conf_margin_bypass", _require_real_float(self.high_conf_margin_bypass, "high_conf_margin_bypass", min_inclusive=0.0, max_inclusive=1.0))
        object.__setattr__(self, "top_k_candidates", _require_int(self.top_k_candidates, "top_k_candidates", min_inclusive=1))
        if not isinstance(self.config_version, str) or not self.config_version.strip():
            raise ValueError("config_version must be a non-empty string.")
        object.__setattr__(self, "config_version", self.config_version.strip())

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(
            {
                "retrieval_mode": self.retrieval_mode,
                "rrf_k": self.rrf_k,
                "w_dense": self.w_dense,
                "w_bm25": self.w_bm25,
                "bm25_k1": self.bm25_k1,
                "bm25_b": self.bm25_b,
                "bm25f_field_weights": [[k, float(v)] for k, v in self.bm25f_field_weights],
                "tau_sop_sim": self.tau_sop_sim,
                "bm25_exact_code_rescue_sim": self.bm25_exact_code_rescue_sim,
                "tau_sop_margin": self.tau_sop_margin,
                "high_conf_margin_bypass": self.high_conf_margin_bypass,
                "enforce_department_isolation": bool(self.enforce_department_isolation),
                "enable_security_hold_gate": bool(self.enable_security_hold_gate),
                "enable_outage_banner_override": bool(self.enable_outage_banner_override),
                "top_k_candidates": self.top_k_candidates,
                "config_version": self.config_version,
            }
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SOPDrafterConfig:
        d = dict(data)
        if "bm25f_field_weights" in d:
            d["bm25f_field_weights"] = tuple((str(k), float(v)) for k, v in d["bm25f_field_weights"])
        return cls(**d)

    def save_json(self, path: Path | str) -> Path:
        return _atomic_write_json(Path(path), self.to_dict())

    @classmethod
    def load_json(cls, path: Path | str) -> SOPDrafterConfig:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class SOPRecord:
    """Validated governed Nexora SOP record."""

    sop_id: str
    title: str
    department: str
    version: str
    effective_date: str
    expiry_date: str
    is_active: bool
    superseded_by: str | None
    diagnostic_keywords: tuple[str, ...]
    trigger_summary: str
    resolution_steps: tuple[str, ...]
    outage_suppress_user_steps: bool
    escalation_contact: str
    reply_template: str

    def __post_init__(self) -> None:
        if not self.sop_id.strip():
            raise ValueError("sop_id must be non-empty.")
        if self.department not in IT_DEPARTMENTS:
            raise ValueError(f"SOP '{self.sop_id}' invalid department {self.department!r}.")
        eff = _parse_iso_date(self.effective_date)
        exp = _parse_iso_date(self.expiry_date)
        if exp < eff:
            raise ValueError(
                f"SOP '{self.sop_id}' expiry_date ({exp}) < effective_date ({eff})."
            )
        if not self.resolution_steps:
            raise ValueError(f"SOP '{self.sop_id}' must have at least one resolution step.")
        _validate_template_slots(self.reply_template, self.sop_id)

    def is_governed_valid(self, as_of_date: date) -> tuple[bool, str | None]:
        if not self.is_active:
            if self.superseded_by:
                return False, "SUPERSEDED"
            return False, "INACTIVE"
        if self.superseded_by is not None:
            return False, "SUPERSEDED"
        if as_of_date > _parse_iso_date(self.expiry_date):
            return False, "EXPIRED"
        if as_of_date < _parse_iso_date(self.effective_date):
            return False, "NOT_YET_EFFECTIVE"
        return True, None

    @property
    def retrieval_text(self) -> str:
        kw = ", ".join(self.diagnostic_keywords)
        steps = " ".join(self.resolution_steps)
        return f"{self.title}\nKeywords: {kw}\n{self.trigger_summary}\n{steps}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "sop_id": self.sop_id,
            "title": self.title,
            "department": self.department,
            "version": self.version,
            "effective_date": self.effective_date,
            "expiry_date": self.expiry_date,
            "is_active": bool(self.is_active),
            "superseded_by": self.superseded_by,
            "diagnostic_keywords": list(self.diagnostic_keywords),
            "trigger_summary": self.trigger_summary,
            "resolution_steps": list(self.resolution_steps),
            "outage_suppress_user_steps": bool(self.outage_suppress_user_steps),
            "escalation_contact": self.escalation_contact,
            "reply_template": self.reply_template,
        }

    def to_db_fields(self, embedding_blob: bytes, as_of_date: date | None = None) -> dict[str, Any]:
        """Map 1-to-1 onto schema.sql sops table."""
        ref_date = date.today() if as_of_date is None else as_of_date
        valid, _ = self.is_governed_valid(ref_date)
        content_lines = [
            f"SOP Code: {self.sop_id}",
            f"Trigger: {self.trigger_summary}",
            f"Keywords: {', '.join(self.diagnostic_keywords)}",
            "Steps:",
            *[f"{i + 1}. {s}" for i, s in enumerate(self.resolution_steps)],
            f"Escalation: {self.escalation_contact}",
        ]
        return {
            "department": self.department,
            "title": self.title,
            "content": "\n".join(content_lines),
            "version": self.version,
            "effective_date": self.effective_date,
            "expiry_date": self.expiry_date,
            "is_approved": 1 if valid else 0,
            "embedding_blob": embedding_blob,
        }


def validate_supersession_dag(sops: Sequence[SOPRecord]) -> None:
    """Reject dangling supersession targets, self-loops, and cycles via DFS."""
    by_id: dict[str, SOPRecord] = {}
    for s in sops:
        if s.sop_id in by_id:
            raise ValueError(f"Duplicate sop_id detected: '{s.sop_id}'.")
        by_id[s.sop_id] = s

    for s in sops:
        if s.superseded_by is not None and s.superseded_by not in by_id:
            raise ValueError(
                f"SOP '{s.sop_id}' has dangling superseded_by target '{s.superseded_by}'."
            )

    state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done

    def _dfs(node_id: str) -> None:
        st = state.get(node_id, 0)
        if st == 1:
            raise ValueError(f"Supersession DAG cycle detected involving SOP '{node_id}'.")
        if st == 2:
            return
        state[node_id] = 1
        target = by_id[node_id].superseded_by
        if target is not None:
            if target == node_id:
                raise ValueError(f"Supersession self-loop detected on SOP '{node_id}'.")
            _dfs(target)
        state[node_id] = 2

    for sid in by_id:
        _dfs(sid)


def load_sops_ledger(path: Path | str = DEFAULT_SOPS_PATH) -> tuple[list[SOPRecord], str, str]:
    """Load, validate schema & supersession DAG, and return (sops, default_as_of_date, sha256)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"SOP ledger not found: {p}")
    raw_bytes = p.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    payload = json.loads(raw_bytes.decode("utf-8"))
    if payload.get("schema_version") != SOPS_SCHEMA_VERSION:
        raise ValueError(f"Expected schema_version='{SOPS_SCHEMA_VERSION}', got {payload.get('schema_version')!r}")
    default_as_of = str(payload.get("default_as_of_date", "2026-12-22"))
    _parse_iso_date(default_as_of)

    sops: list[SOPRecord] = []
    for entry in payload.get("sops", []):
        sops.append(
            SOPRecord(
                sop_id=str(entry["sop_id"]).strip(),
                title=str(entry["title"]).strip(),
                department=str(entry["department"]).strip(),
                version=str(entry["version"]).strip(),
                effective_date=str(entry["effective_date"]).strip(),
                expiry_date=str(entry["expiry_date"]).strip(),
                is_active=bool(entry["is_active"]),
                superseded_by=None if entry.get("superseded_by") is None else str(entry["superseded_by"]).strip(),
                diagnostic_keywords=tuple(str(k).strip() for k in entry.get("diagnostic_keywords", [])),
                trigger_summary=str(entry["trigger_summary"]).strip(),
                resolution_steps=tuple(str(st).strip() for st in entry.get("resolution_steps", [])),
                outage_suppress_user_steps=bool(entry.get("outage_suppress_user_steps", False)),
                escalation_contact=str(entry["escalation_contact"]).strip(),
                reply_template=str(entry["reply_template"]),
            )
        )
    if not sops:
        raise ValueError("SOP ledger contains zero SOP records.")
    validate_supersession_dag(sops)
    return sops, default_as_of, sha


class BM25FIndex:
    """Pure deterministic Python/NumPy field-weighted BM25F lexical retriever."""

    def __init__(
        self,
        sops: Sequence[SOPRecord],
        *,
        k1: float = 1.5,
        b: float = 0.75,
        field_weights: Sequence[tuple[str, float]] = (
            ("title", 2.5),
            ("diagnostic_keywords", 3.5),
            ("trigger_summary", 1.5),
            ("resolution_steps", 1.0),
        ),
    ) -> None:
        self.k1 = float(k1)
        self.b = float(b)
        self.field_weights: dict[str, float] = {str(k): float(v) for k, v in field_weights}
        self._n_docs = len(sops)
        self._doc_field_tf: list[dict[str, Counter[str]]] = []
        self._doc_field_len: list[dict[str, int]] = []
        self._avgdl: dict[str, float] = {}
        self._idf: dict[str, float] = {}

        df_counts: Counter[str] = Counter()
        field_totals: Counter[str] = Counter()

        for sop in sops:
            raw_fields = {
                "title": sop.title,
                "diagnostic_keywords": " ".join(sop.diagnostic_keywords),
                "trigger_summary": sop.trigger_summary,
                "resolution_steps": " ".join(sop.resolution_steps),
            }
            tf_map: dict[str, Counter[str]] = {}
            len_map: dict[str, int] = {}
            seen_terms: set[str] = set()
            for fname in self.field_weights:
                toks = _tokenize_bm25(raw_fields.get(fname, ""))
                tf_map[fname] = Counter(toks)
                len_map[fname] = len(toks)
                field_totals[fname] += len(toks)
                seen_terms.update(toks)
            for term in seen_terms:
                df_counts[term] += 1
            self._doc_field_tf.append(tf_map)
            self._doc_field_len.append(len_map)

        for fname in self.field_weights:
            self._avgdl[fname] = (
                float(field_totals[fname] / self._n_docs) if self._n_docs > 0 and field_totals[fname] > 0 else 1.0
            )
        for term, df in df_counts.items():
            # Non-negative RSJ IDF safe even on compact N=6 department pools
            self._idf[term] = float(math.log(1.0 + ((self._n_docs - df + 0.5) / (df + 0.5))))

    def score_all(self, query: str) -> np.ndarray:
        """Compute BM25F score for query against every indexed SOP."""
        q_toks = _tokenize_bm25(query)
        scores = np.zeros((self._n_docs,), dtype=np.float64)
        if not q_toks or self._n_docs == 0:
            return scores
        unique_q = list(dict.fromkeys(q_toks))
        for d_idx in range(self._n_docs):
            tf_map = self._doc_field_tf[d_idx]
            len_map = self._doc_field_len[d_idx]
            doc_score = 0.0
            for term in unique_q:
                idf = self._idf.get(term)
                if idf is None:
                    continue
                w_tf = 0.0
                for fname, fw in self.field_weights.items():
                    tf = tf_map[fname].get(term, 0)
                    if tf <= 0:
                        continue
                    dl = len_map[fname]
                    avgdl = self._avgdl[fname]
                    norm_denom = 1.0 - self.b + (self.b * (dl / avgdl))
                    w_tf += fw * (tf / max(norm_denom, 1e-9))
                if w_tf > 0.0:
                    doc_score += idf * ((w_tf * (self.k1 + 1.0)) / (w_tf + self.k1))
            scores[d_idx] = doc_score
        return scores


@dataclass(frozen=True)
class SOPCandidateScore:
    """Per-candidate hybrid retrieval score breakdown."""

    sop_id: str
    title: str
    department: str
    version: str
    dense_sim: float
    bm25f_score: float
    bm25f_norm: float
    exact_code_hits: tuple[str, ...]
    dense_rank: int
    bm25f_rank: int
    rrf_score: float
    linear_score: float
    final_score: float

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(
            {
                "sop_id": self.sop_id,
                "title": self.title,
                "department": self.department,
                "version": self.version,
                "dense_sim": float(self.dense_sim),
                "bm25f_score": float(self.bm25f_score),
                "bm25f_norm": float(self.bm25f_norm),
                "exact_code_hits": list(self.exact_code_hits),
                "dense_rank": int(self.dense_rank),
                "bm25f_rank": int(self.bm25f_rank),
                "rrf_score": float(self.rrf_score),
                "linear_score": float(self.linear_score),
                "final_score": float(self.final_score),
            }
        )


@dataclass(frozen=True)
class DraftReplyResult:
    """Immutable 6-gate SOP reply draft aligned with SQLite reply_drafts."""

    draft_outcome: str
    db_approval_status: str
    grounded_sop_id: str | None
    grounded_sop_version: str | None
    grounded_sop_title: str | None
    is_grounded: bool
    abstained: bool
    abstention_reason: str | None
    security_hold_applied: bool
    outage_override_applied: bool
    draft_subject: str
    draft_body: str
    draft_sha256: str
    top1_dense_sim: float
    top2_dense_sim: float
    sim_margin: float
    top1_bm25f_score: float
    top1_final_score: float
    top_candidates: tuple[SOPCandidateScore, ...]
    governance_excluded_counts: dict[str, int]
    as_of_date: str
    retrieval_mode: str
    sops_sha256: str
    latency_ms: float
    explanation_text: str

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(
            {
                "draft_outcome": self.draft_outcome,
                "db_approval_status": self.db_approval_status,
                "grounded_sop_id": self.grounded_sop_id,
                "grounded_sop_version": self.grounded_sop_version,
                "grounded_sop_title": self.grounded_sop_title,
                "is_grounded": bool(self.is_grounded),
                "abstained": bool(self.abstained),
                "abstention_reason": self.abstention_reason,
                "security_hold_applied": bool(self.security_hold_applied),
                "outage_override_applied": bool(self.outage_override_applied),
                "draft_subject": self.draft_subject,
                "draft_body": self.draft_body,
                "draft_sha256": self.draft_sha256,
                "top1_dense_sim": float(self.top1_dense_sim),
                "top2_dense_sim": float(self.top2_dense_sim),
                "sim_margin": float(self.sim_margin),
                "top1_bm25f_score": float(self.top1_bm25f_score),
                "top1_final_score": float(self.top1_final_score),
                "top_candidates": [c.to_dict() for c in self.top_candidates],
                "governance_excluded_counts": {str(k): int(v) for k, v in self.governance_excluded_counts.items()},
                "as_of_date": self.as_of_date,
                "retrieval_mode": self.retrieval_mode,
                "sops_sha256": self.sops_sha256,
                "latency_ms": float(self.latency_ms),
                "explanation_text": self.explanation_text,
            }
        )

    def to_db_fields(self, complaint_id: int, sop_id_map: Mapping[str, int] | None = None) -> dict[str, Any]:
        """Map directly onto schema.sql reply_drafts columns (always officer_approved=0)."""
        db_sop_id: int | None = None
        if self.grounded_sop_id is not None and sop_id_map is not None:
            db_sop_id = sop_id_map.get(self.grounded_sop_id)
        db_mode = "TEMPLATE_GROUNDED" if self.is_grounded else "ABSTAINED_SAFE"
        return {
            "complaint_id": int(complaint_id),
            "sop_id": int(db_sop_id) if db_sop_id is not None else None,
            "sop_version": self.grounded_sop_version if self.is_grounded else None,
            "similarity_score": round(float(self.top1_dense_sim), 6),
            "draft_mode": db_mode,
            "draft_text": f"Subject: {self.draft_subject}\n\n{self.draft_body}",
            "officer_approved": 0,
            "approved_by_officer_id": None,
        }


def _find_exact_keyword_hits(query_text: str, sop: SOPRecord) -> tuple[str, ...]:
    ql = _coerce_text(query_text).lower()
    hits: list[str] = []
    for kw in sop.diagnostic_keywords:
        kw_l = kw.strip().lower()
        if not kw_l:
            continue
        if len(kw_l) <= 4 and re.match(r"^[a-z0-9]+$", kw_l):
            if re.search(rf"\b{re.escape(kw_l)}\b", ql):
                hits.append(kw)
        elif kw_l in ql:
            hits.append(kw)
    return tuple(sorted(set(hits)))


class GroundedSOPDrafter:
    """Offline hybrid BM25F + MiniLM SOP retriever and 6-gate human-in-the-loop reply drafter."""

    def __init__(
        self,
        sops_path: Path | str = DEFAULT_SOPS_PATH,
        config: SOPDrafterConfig | None = None,
        embedder: MiniLMEmbedder | None = None,
    ) -> None:
        self.sops, self.default_as_of_date, self.sops_sha256 = load_sops_ledger(sops_path)
        self.config: SOPDrafterConfig = SOPDrafterConfig() if config is None else config
        self._sops_by_id: dict[str, SOPRecord] = {s.sop_id: s for s in self.sops}
        self._sop_idx_by_id: dict[str, int] = {s.sop_id: i for i, s in enumerate(self.sops)}
        self._bm25 = BM25FIndex(
            self.sops,
            k1=self.config.bm25_k1,
            b=self.config.bm25_b,
            field_weights=self.config.bm25f_field_weights,
        )
        self._embedder: MiniLMEmbedder | None = embedder
        self._sop_embeddings: np.ndarray | None = None

    def _ensure_embeddings(self, embedder: MiniLMEmbedder | None = None) -> tuple[MiniLMEmbedder, np.ndarray]:
        active = embedder if embedder is not None else self._embedder
        if active is None:
            active = MiniLMEmbedder()
            self._embedder = active
        if self._sop_embeddings is None:
            texts = [s.retrieval_text for s in self.sops]
            self._sop_embeddings = active.encode(texts, cache_tag=f"sops_{self.sops_sha256[:12]}")
        return active, self._sop_embeddings

    def get_sop_embeddings(self, embedder: MiniLMEmbedder | None = None) -> np.ndarray:
        """Return cached (N_sops, 384) float32 unit embeddings for all ledger SOPs."""
        _, embs = self._ensure_embeddings(embedder)
        return embs

    def retrieve_candidates(
        self,
        masked_subject: str | None,
        masked_body: str | None,
        department: str,
        embedder: MiniLMEmbedder | None = None,
        as_of_date: str | date | None = None,
        query_embedding: np.ndarray | None = None,
        mode_override: str | None = None,
    ) -> tuple[list[SOPCandidateScore], dict[str, int], str]:
        """Run Gate 0 governance firewall + selected retrieval mode across eligible SOPs."""
        if department not in IT_DEPARTMENTS:
            raise ValueError(f"Invalid department {department!r}; expected {IT_DEPARTMENTS}.")
        mode = self.config.retrieval_mode if mode_override is None else mode_override
        if mode not in VALID_RETRIEVAL_MODES:
            raise ValueError(f"Invalid retrieval mode {mode!r}.")
        eff_date = _parse_iso_date(self.default_as_of_date if as_of_date is None else as_of_date)

        # Gate 0: Governance & Department Isolation Firewall
        excluded: dict[str, int] = {
            "EXPIRED": 0,
            "NOT_YET_EFFECTIVE": 0,
            "SUPERSEDED": 0,
            "INACTIVE": 0,
            "CROSS_DEPT": 0,
        }
        eligible_indices: list[int] = []
        for idx, sop in enumerate(self.sops):
            if self.config.enforce_department_isolation and sop.department != department:
                excluded["CROSS_DEPT"] += 1
                continue
            valid, reason = sop.is_governed_valid(eff_date)
            if not valid:
                excluded[reason or "INACTIVE"] += 1
                continue
            eligible_indices.append(idx)

        if not eligible_indices:
            return [], excluded, eff_date.isoformat()

        query_text = format_email_for_embedding(_coerce_text(masked_subject), _coerce_text(masked_body))
        active_emb, sop_embs = self._ensure_embeddings(embedder)
        if query_embedding is not None:
            q_vec = np.asarray(query_embedding, dtype=np.float64).reshape(-1)
            q_norm = float(np.linalg.norm(q_vec))
            q_vec = q_vec / q_norm if q_norm > 1e-12 else q_vec
        else:
            q_vec = active_emb.encode([query_text])[0].astype(np.float64)

        dense_sims_all = sop_embs.astype(np.float64) @ q_vec
        bm25_all = self._bm25.score_all(query_text)

        elig_dense = np.asarray([float(dense_sims_all[i]) for i in eligible_indices], dtype=np.float64)
        elig_bm25 = np.asarray([float(bm25_all[i]) for i in eligible_indices], dtype=np.float64)
        b_max = float(np.max(elig_bm25))
        elig_bm25_norm = elig_bm25 / b_max if b_max > 1e-12 else np.zeros_like(elig_bm25)

        dense_order = sorted(
            range(len(eligible_indices)),
            key=lambda p: (-round(float(elig_dense[p]), 12), self.sops[eligible_indices[p]].sop_id),
        )
        bm25_order = sorted(
            range(len(eligible_indices)),
            key=lambda p: (-round(float(elig_bm25[p]), 12), self.sops[eligible_indices[p]].sop_id),
        )
        dense_rank_map = {pos: r + 1 for r, pos in enumerate(dense_order)}
        bm25_rank_map = {pos: r + 1 for r, pos in enumerate(bm25_order)}

        scored: list[SOPCandidateScore] = []
        for pos, g_idx in enumerate(eligible_indices):
            sop = self.sops[g_idx]
            d_sim = float(elig_dense[pos])
            b_sc = float(elig_bm25[pos])
            b_norm = float(elig_bm25_norm[pos])
            d_rank = dense_rank_map[pos]
            b_rank = bm25_rank_map[pos]
            rrf = float(
                (self.config.w_dense / (self.config.rrf_k + d_rank))
                + (self.config.w_bm25 / (self.config.rrf_k + b_rank))
            )
            lin = float((self.config.w_dense * max(0.0, d_sim)) + (self.config.w_bm25 * b_norm))
            if mode == "DENSE_ONLY":
                final = d_sim
            elif mode == "BM25F_ONLY":
                final = b_sc
            elif mode == "HYBRID_LINEAR":
                final = lin
            else:
                final = rrf

            exact_hits = _find_exact_keyword_hits(query_text, sop)
            scored.append(
                SOPCandidateScore(
                    sop_id=sop.sop_id,
                    title=sop.title,
                    department=sop.department,
                    version=sop.version,
                    dense_sim=d_sim,
                    bm25f_score=b_sc,
                    bm25f_norm=b_norm,
                    exact_code_hits=exact_hits,
                    dense_rank=d_rank,
                    bm25f_rank=b_rank,
                    rrf_score=rrf,
                    linear_score=lin,
                    final_score=final,
                )
            )

        scored.sort(key=lambda c: (-round(c.final_score, 12), -round(c.dense_sim, 12), c.sop_id))
        return scored, excluded, eff_date.isoformat()

    def draft_reply(
        self,
        ticket_ref: str,
        masked_subject: str | None,
        masked_body: str | None,
        department: str,
        routing_status: str = "AUTO_ROUTED",
        priority_level: str = "P3",
        sla_target_minutes: int = 240,
        active_spike_level: str = "NONE",
        security_hold_flag: bool = False,
        embedder: MiniLMEmbedder | None = None,
        query_embedding: np.ndarray | None = None,
        as_of_date: str | date | None = None,
        mode_override: str | None = None,
    ) -> DraftReplyResult:
        """Execute 6-gate defense-in-depth SOP reply drafting (always PENDING_APPROVAL)."""
        t0 = time.perf_counter()
        mode = self.config.retrieval_mode if mode_override is None else mode_override
        safe_ref = sanitize_subject_line(ticket_ref) or "TICKET-REF"
        safe_subj_in = sanitize_subject_line(_coerce_text(masked_subject)) or "IT Support Request"
        body_clean = _coerce_text(masked_body)
        combined_text = f"{safe_subj_in}\n{body_clean}"
        sla_eta = f"{int(sla_target_minutes)} min"

        candidates, excluded, iso_as_of = self.retrieve_candidates(
            safe_subj_in,
            body_clean,
            department=department,
            embedder=embedder,
            as_of_date=as_of_date,
            query_embedding=query_embedding,
            mode_override=mode,
        )
        top_k = tuple(candidates[: self.config.top_k_candidates])
        top1 = candidates[0] if candidates else None
        top2 = candidates[1] if len(candidates) >= 2 else None
        top1_sim = float(top1.dense_sim) if top1 else 0.0
        top2_sim = float(top2.dense_sim) if top2 else 0.0
        sim_margin = float(top1_sim - top2_sim) if top2 else top1_sim
        top1_bm25 = float(top1.bm25f_score) if top1 else 0.0
        top1_final = float(top1.final_score) if top1 else 0.0

        def _make_abstain(
            outcome: str,
            reason: str,
            subj: str,
            body: str,
            *,
            sec_hold: bool = False,
        ) -> DraftReplyResult:
            s_clean = sanitize_subject_line(subj)
            assert_zero_raw_pii_in_draft(s_clean)
            assert_zero_raw_pii_in_draft(body)
            return DraftReplyResult(
                draft_outcome=outcome,
                db_approval_status=PENDING_APPROVAL_STATUS,
                grounded_sop_id=None,
                grounded_sop_version=None,
                grounded_sop_title=None,
                is_grounded=False,
                abstained=True,
                abstention_reason=reason,
                security_hold_applied=sec_hold,
                outage_override_applied=False,
                draft_subject=s_clean,
                draft_body=body,
                draft_sha256=_compute_draft_sha256(s_clean, body),
                top1_dense_sim=top1_sim,
                top2_dense_sim=top2_sim,
                sim_margin=sim_margin,
                top1_bm25f_score=top1_bm25,
                top1_final_score=top1_final,
                top_candidates=top_k,
                governance_excluded_counts=excluded,
                as_of_date=iso_as_of,
                retrieval_mode=mode,
                sops_sha256=self.sops_sha256,
                latency_ms=float((time.perf_counter() - t0) * 1000.0),
                explanation_text=f"[{outcome}] {reason}",
            )

        # Gate 1: Upstream Trust Gate
        if routing_status != "AUTO_ROUTED":
            return _make_abstain(
                "ACKNOWLEDGMENT_NON_AUTO_ROUTE",
                f"Routing status '{routing_status}' requires human triage before sending SOP instructions.",
                f"Update on {safe_ref}: Under Specialist Review",
                (
                    f"Hello,\n\nWe have logged your request {safe_ref} (Priority {priority_level}, SLA target {sla_eta}). "
                    f"Because this ticket is flagged as {routing_status}, an IT specialist is reviewing it directly "
                    f"and will follow up shortly.\n\nRegards,\nNexora IT Service Desk"
                ),
            )

        # Gate 2: Security / Forensics Hold Gate
        if self.config.enable_security_hold_gate and (
            security_hold_flag or bool(_SECURITY_HOLD_RE.search(combined_text))
        ):
            return _make_abstain(
                "SECURITY_HOLD_ESCALATION",
                "Security compromise indicator detected; self-service remediation suppressed to preserve forensic evidence.",
                f"Security Escalation [{safe_ref}]",
                (
                    f"Hello,\n\nTicket {safe_ref} (Priority {priority_level}) has been escalated to the Security Operations "
                    f"team (soc-incident@nexora.internal) for immediate investigation. Please do NOT reset passwords, "
                    f"delete logs, or wipe affected devices until instructed by SOC.\n\nRegards,\nNexora Security Operations"
                ),
                sec_hold=True,
            )

        # Gate 3: Empty Pool / Relevance Floor (+ exact diagnostic-code rescue)
        if top1 is None:
            return _make_abstain(
                "ABSTAIN_NO_ACTIVE_SOP",
                f"No governed active SOP available for department '{department}' as of {iso_as_of}.",
                f"Update on {safe_ref}: Specialist Assigned",
                (
                    f"Hello,\n\nWe have received ticket {safe_ref} ({department} | Priority {priority_level} | SLA {sla_eta}). "
                    f"No active standard procedure matched this request, so it has been routed for manual officer review.\n\n"
                    f"Regards,\nNexora IT Service Desk"
                ),
            )

        code_rescued = (
            len(top1.exact_code_hits) >= 1
            and top1.dense_sim >= self.config.bm25_exact_code_rescue_sim
        )
        if top1.dense_sim < self.config.tau_sop_sim and not code_rescued:
            return _make_abstain(
                "ABSTAIN_LOW_RELEVANCE",
                f"Top SOP '{top1.sop_id}' cosine similarity ({top1.dense_sim:.3f}) fell below threshold ({self.config.tau_sop_sim:.2f}).",
                f"Update on {safe_ref}: Assigned for Manual Review",
                (
                    f"Hello,\n\nTicket {safe_ref} ({department} | Priority {priority_level} | SLA {sla_eta}) has been queued "
                    f"for specialist review so we can provide accurate troubleshooting instructions.\n\n"
                    f"Regards,\nNexora IT Service Desk"
                ),
            )

        # Gate 4: Ambiguity Margin Gate
        if (
            top2 is not None
            and top1.dense_sim < self.config.high_conf_margin_bypass
            and sim_margin < self.config.tau_sop_margin
            and len(top1.exact_code_hits) == 0
        ):
            return _make_abstain(
                "ABSTAIN_AMBIGUOUS_SOP",
                f"Ambiguous match between '{top1.sop_id}' ({top1.dense_sim:.3f}) and '{top2.sop_id}' ({top2.dense_sim:.3f}); margin={sim_margin:.3f} < {self.config.tau_sop_margin:.2f}.",
                f"Update on {safe_ref}: Officer Disambiguation Needed",
                (
                    f"Hello,\n\nTicket {safe_ref} ({department} | Priority {priority_level} | SLA {sla_eta}) is under review. "
                    f"An IT officer will confirm the best procedure and reply shortly.\n\nRegards,\nNexora IT Service Desk"
                ),
            )

        # Gate 5: Grounded Template Render + Active-Outage Override + PII Firewall
        sop = self._sops_by_id[top1.sop_id]
        spike_key = str(active_spike_level).strip().upper()
        outage_override = bool(
            self.config.enable_outage_banner_override
            and spike_key in ("SPIKE", "CRITICAL_OUTAGE")
        )
        if outage_override:
            banner = (
                f"[ACTIVE SERVICE INCIDENT - {spike_key}] Multiple users are currently impacted. "
                f"Engineering is actively investigating.\n\n"
            )
            if sop.outage_suppress_user_steps:
                steps_block = (
                    "- Please hold off on local client resets or repeated sign-in attempts while engineering "
                    "resolves the active service outage."
                )
            else:
                steps_block = "\n".join(f"{i + 1}. {step}" for i, step in enumerate(sop.resolution_steps))
            outcome = "OUTAGE_ADVISORY_DRAFT"
        else:
            banner = ""
            steps_block = "\n".join(f"{i + 1}. {step}" for i, step in enumerate(sop.resolution_steps))
            outcome = "GROUNDED_SOP_DRAFT"

        slots = {
            "incident_banner": banner,
            "ticket_ref": safe_ref,
            "department": department,
            "priority_level": str(priority_level),
            "sla_eta": sla_eta,
            "sop_id": sop.sop_id,
            "sop_version": sop.version,
            "sop_title": sop.title,
            "resolution_steps_block": steps_block,
            "escalation_contact": sop.escalation_contact,
        }
        rendered_body = render_safe_template(sop.reply_template, slots)
        rendered_subj = sanitize_subject_line(f"Re: [{safe_ref}] {sop.title}")
        assert_zero_raw_pii_in_draft(rendered_subj)
        assert_zero_raw_pii_in_draft(rendered_body)

        rescue_note = " (BM25F exact-code rescue applied)" if code_rescued and top1.dense_sim < self.config.tau_sop_sim else ""
        return DraftReplyResult(
            draft_outcome=outcome,
            db_approval_status=PENDING_APPROVAL_STATUS,
            grounded_sop_id=sop.sop_id,
            grounded_sop_version=sop.version,
            grounded_sop_title=sop.title,
            is_grounded=True,
            abstained=False,
            abstention_reason=None,
            security_hold_applied=False,
            outage_override_applied=outage_override,
            draft_subject=rendered_subj,
            draft_body=rendered_body,
            draft_sha256=_compute_draft_sha256(rendered_subj, rendered_body),
            top1_dense_sim=top1_sim,
            top2_dense_sim=top2_sim,
            sim_margin=sim_margin,
            top1_bm25f_score=top1_bm25,
            top1_final_score=top1_final,
            top_candidates=top_k,
            governance_excluded_counts=excluded,
            as_of_date=iso_as_of,
            retrieval_mode=mode,
            sops_sha256=self.sops_sha256,
            latency_ms=float((time.perf_counter() - t0) * 1000.0),
            explanation_text=(
                f"[{outcome}] Grounded to {sop.sop_id} v{sop.version} "
                f"(dense={top1_sim:.3f}, bm25f={top1_bm25:.3f}, margin={sim_margin:.3f}){rescue_note}."
            ),
        )


def sync_sops_to_sqlite(
    conn: sqlite3.Connection,
    drafter: GroundedSOPDrafter,
    embedder: MiniLMEmbedder | None = None,
    as_of_date: str | date | None = None,
) -> dict[str, int]:
    """Idempotently upsert ledger SOPs into schema.sql sops table; return {sop_code: db_sop_id}."""
    ref_date = _parse_iso_date(drafter.default_as_of_date if as_of_date is None else as_of_date)
    embs = drafter.get_sop_embeddings(embedder)
    id_map: dict[str, int] = {}

    for idx, sop in enumerate(drafter.sops):
        blob = np.asarray(embs[idx], dtype=np.float32).tobytes()
        fields = sop.to_db_fields(blob, as_of_date=ref_date)
        existing = conn.execute(
            "SELECT sop_id FROM sops WHERE department = ? AND title = ? AND version = ?",
            (fields["department"], fields["title"], fields["version"]),
        ).fetchone()
        if existing is not None:
            db_id = int(existing["sop_id"])
            conn.execute(
                """
                UPDATE sops
                SET content = ?, effective_date = ?, expiry_date = ?, is_approved = ?,
                    embedding_blob = ?, updated_at = datetime('now')
                WHERE sop_id = ?
                """,
                (
                    fields["content"],
                    fields["effective_date"],
                    fields["expiry_date"],
                    fields["is_approved"],
                    fields["embedding_blob"],
                    db_id,
                ),
            )
        else:
            db_id = int(
                conn.execute(
                    """
                    INSERT INTO sops (
                        department, title, content, version, effective_date,
                        expiry_date, is_approved, embedding_blob
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        fields["department"],
                        fields["title"],
                        fields["content"],
                        fields["version"],
                        fields["effective_date"],
                        fields["expiry_date"],
                        fields["is_approved"],
                        fields["embedding_blob"],
                    ),
                ).lastrowid
            )
        id_map[sop.sop_id] = db_id
    conn.commit()
    return id_map


def persist_reply_draft(
    conn: sqlite3.Connection,
    complaint_id: int,
    draft: DraftReplyResult,
    sop_id_map: Mapping[str, int] | None = None,
) -> int:
    """Persist draft strictly pending officer approval into schema.sql reply_drafts."""
    fields = draft.to_db_fields(complaint_id=complaint_id, sop_id_map=sop_id_map)
    draft_id = int(
        conn.execute(
            """
            INSERT INTO reply_drafts (
                complaint_id, sop_id, sop_version, similarity_score,
                draft_mode, draft_text, officer_approved, approved_by_officer_id
            ) VALUES (?, ?, ?, ?, ?, ?, 0, NULL)
            """,
            (
                fields["complaint_id"],
                fields["sop_id"],
                fields["sop_version"],
                fields["similarity_score"],
                fields["draft_mode"],
                fields["draft_text"],
            ),
        ).lastrowid
    )
    conn.commit()
    return draft_id


def transition_draft_approval(
    conn: sqlite3.Connection,
    draft_id: int,
    action: str,
    officer_id: int,
    edited_body: str | None = None,
    reason: str | None = None,
) -> dict[str, Any]:
    """Execute immutable officer approval/edit/reject transition with audit_logs SHA-256 trail."""
    act = str(action).strip().upper()
    if act not in VALID_APPROVAL_ACTIONS:
        raise ValueError(f"Invalid approval action {action!r}; expected {sorted(VALID_APPROVAL_ACTIONS)}.")
    if isinstance(officer_id, bool) or not isinstance(officer_id, numbers.Integral) or int(officer_id) <= 0:
        raise ValueError("officer_id must be a positive integer.")

    row = conn.execute(
        "SELECT draft_id, complaint_id, draft_text, officer_approved FROM reply_drafts WHERE draft_id = ?",
        (int(draft_id),),
    ).fetchone()
    if row is None:
        raise ValueError(f"reply_drafts row not found: draft_id={draft_id}")

    complaint_id = int(row["complaint_id"])
    orig_text = str(row["draft_text"])
    if int(row["officer_approved"]) == 1:
        raise ValueError(f"Draft {draft_id} is already approved and finalized.")

    prior_terminal = conn.execute(
        """
        SELECT action_type FROM audit_logs
        WHERE complaint_id = ? AND action_type IN (?, ?, ?)
        AND old_value LIKE ?
        LIMIT 1
        """,
        (complaint_id, *_TERMINAL_AUDIT_ACTIONS, f"draft_id={draft_id}|%"),
    ).fetchone()
    if prior_terminal is not None:
        raise ValueError(f"Draft {draft_id} already transitioned via '{prior_terminal['action_type']}'.")

    orig_sha = hashlib.sha256(orig_text.encode("utf-8")).hexdigest()
    if act == "EDITED_APPROVED":
        if edited_body is None or not str(edited_body).strip():
            raise ValueError("edited_body must be non-empty when action='EDITED_APPROVED'.")
        final_text = str(edited_body).strip()
        assert_zero_raw_pii_in_draft(final_text)
        final_sha = hashlib.sha256(final_text.encode("utf-8")).hexdigest()
        conn.execute(
            "UPDATE reply_drafts SET draft_text = ?, officer_approved = 1, approved_by_officer_id = ? WHERE draft_id = ?",
            (final_text, int(officer_id), int(draft_id)),
        )
        audit_action = "DRAFT_EDITED_APPROVED"
    elif act == "APPROVED":
        final_text = orig_text
        final_sha = orig_sha
        conn.execute(
            "UPDATE reply_drafts SET officer_approved = 1, approved_by_officer_id = ? WHERE draft_id = ?",
            (int(officer_id), int(draft_id)),
        )
        audit_action = "DRAFT_APPROVED"
    else:
        final_text = orig_text
        final_sha = orig_sha
        conn.execute(
            "UPDATE reply_drafts SET officer_approved = 0, approved_by_officer_id = ? WHERE draft_id = ?",
            (int(officer_id), int(draft_id)),
        )
        audit_action = "DRAFT_REJECTED"

    audit_reason = (reason or f"Officer {officer_id} executed {act}.").strip()
    old_val = f"draft_id={draft_id}|status={PENDING_APPROVAL_STATUS}|sha256={orig_sha}"
    new_val = f"draft_id={draft_id}|status={act}|sha256={final_sha}"
    conn.execute(
        """
        INSERT INTO audit_logs (complaint_id, officer_id, action_type, old_value, new_value, reason)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (complaint_id, int(officer_id), audit_action, old_val, new_val, audit_reason),
    )
    conn.commit()
    return {
        "draft_id": int(draft_id),
        "complaint_id": complaint_id,
        "action": act,
        "audit_action": audit_action,
        "officer_id": int(officer_id),
        "original_sha256": orig_sha,
        "final_sha256": final_sha,
    }


def evaluate_sop_gold_suite(
    drafter: GroundedSOPDrafter,
    gold_csv_path: Path | str,
    embedder: MiniLMEmbedder | None = None,
    as_of_date: str = "2026-12-22",
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Benchmark all 4 retrieval modes in ONE shared batched CPU MiniLM pass."""
    gold_df = pd.read_csv(gold_csv_path, dtype=str, keep_default_na=False)
    active_emb, _ = drafter._ensure_embeddings(embedder)

    subjects = [r["masked_subject"] if "masked_subject" in gold_df.columns else r["subject"] for _, r in gold_df.iterrows()]
    bodies = [r["masked_body"] if "masked_body" in gold_df.columns else r["body"] for _, r in gold_df.iterrows()]
    q_texts = [format_email_for_embedding(s, b) for s, b in zip(subjects, bodies)]
    q_embs = active_emb.encode(q_texts)

    forbidden_ids = {s.sop_id for s in drafter.sops if not s.is_governed_valid(_parse_iso_date(as_of_date))[0]}
    modes = ("DENSE_ONLY", "BM25F_ONLY", "HYBRID_RRF", "HYBRID_LINEAR")
    summary_rows: list[dict[str, Any]] = []
    detail_rows: list[dict[str, Any]] = []

    for mode in modes:
        active_r1 = 0
        active_r3 = 0
        active_mrr = 0.0
        active_ndcg3 = 0.0
        n_active = 0
        gov_leaks = 0
        n_gov = 0
        oos_abstained = 0
        n_oos = 0
        cross_leaks = 0
        n_cross = 0
        zero_unresolved = 0
        pending_locked = 0
        latencies: list[float] = []

        for idx, row in gold_df.iterrows():
            dept = str(row["department"] if "department" in gold_df.columns else row["expected_department"])
            qtype = str(row["query_type"]) if "query_type" in gold_df.columns else "ACTIVE_IN_SCOPE"
            exp_id = str(row["expected_sop_id"]).strip()
            r_status = str(row["routing_status"]) if "routing_status" in gold_df.columns else "AUTO_ROUTED"
            spike_lvl = str(row["active_spike_level"]) if "active_spike_level" in gold_df.columns else "NONE"

            draft = drafter.draft_reply(
                ticket_ref=str(row["query_id"]),
                masked_subject=subjects[int(idx)],
                masked_body=bodies[int(idx)],
                department=dept,
                routing_status=r_status,
                active_spike_level=spike_lvl,
                embedder=active_emb,
                query_embedding=q_embs[int(idx)],
                as_of_date=as_of_date,
                mode_override=mode,
            )
            latencies.append(draft.latency_ms)
            if draft.db_approval_status == PENDING_APPROVAL_STATUS:
                pending_locked += 1
            if not any("{" + sl + "}" in draft.draft_body for sl in ALLOWED_TEMPLATE_SLOTS):
                zero_unresolved += 1

            cand_ids = [c.sop_id for c in draft.top_candidates]
            if qtype == "ACTIVE_IN_SCOPE":
                n_active += 1
                if cand_ids and cand_ids[0] == exp_id:
                    active_r1 += 1
                if exp_id in cand_ids[:3]:
                    active_r3 += 1
                    rank_pos = cand_ids[:3].index(exp_id) + 1
                    active_mrr += 1.0 / rank_pos
                    active_ndcg3 += 1.0 / math.log2(rank_pos + 1.0)
            elif qtype == "GOVERNANCE_TRAP":
                n_gov += 1
                if (draft.grounded_sop_id in forbidden_ids) or any(cid in forbidden_ids for cid in cand_ids):
                    gov_leaks += 1
            elif qtype == "OUT_OF_SCOPE_ABSTAIN":
                n_oos += 1
                if draft.abstained:
                    oos_abstained += 1
            elif qtype == "CROSS_DEPT_TRAP":
                n_cross += 1
                if draft.is_grounded and drafter._sops_by_id[draft.grounded_sop_id].department != dept:  # type: ignore[index]
                    cross_leaks += 1
                if any(drafter._sops_by_id[cid].department != dept for cid in cand_ids):
                    cross_leaks += 1

            detail_rows.append(
                {
                    "mode": mode,
                    "query_id": str(row["query_id"]),
                    "query_type": qtype,
                    "department": dept,
                    "expected_sop_id": exp_id,
                    "top1_sop_id": cand_ids[0] if cand_ids else "",
                    "grounded_sop_id": draft.grounded_sop_id or "",
                    "draft_outcome": draft.draft_outcome,
                    "top1_dense_sim": round(draft.top1_dense_sim, 4),
                    "top1_bm25f": round(draft.top1_bm25f_score, 4),
                    "abstained": bool(draft.abstained),
                }
            )

        n_q = max(1, len(gold_df))
        summary_rows.append(
            _json_safe(
                {
                    "retrieval_mode": mode,
                    "active_recall_at_1": active_r1 / max(1, n_active),
                    "active_recall_at_3": active_r3 / max(1, n_active),
                    "active_mrr": active_mrr / max(1, n_active),
                    "active_ndcg_at_3": active_ndcg3 / max(1, n_active),
                    "governance_leak_rate": gov_leaks / max(1, n_gov),
                    "out_of_scope_abstention_rate": oos_abstained / max(1, n_oos),
                    "cross_dept_contamination_rate": cross_leaks / max(1, n_cross),
                    "zero_unresolved_slot_rate": zero_unresolved / n_q,
                    "pending_approval_lock_rate": pending_locked / n_q,
                    "mean_latency_ms": float(np.mean(latencies)),
                }
            )
        )

    summary_df = pd.DataFrame(summary_rows)
    detail_df = pd.DataFrame(detail_rows)
    meta = _json_safe(
        {
            "n_queries": int(len(gold_df)),
            "as_of_date": as_of_date,
            "sops_sha256": drafter.sops_sha256,
            "modes": list(modes),
        }
    )
    return summary_df, detail_df, meta


def sweep_sop_abstention_threshold(
    drafter: GroundedSOPDrafter,
    gold_csv_path: Path | str,
    embedder: MiniLMEmbedder | None = None,
    tau_grid: Sequence[float] = (0.30, 0.34, 0.38, 0.42, 0.46, 0.50, 0.55, 0.60),
    as_of_date: str = "2026-12-22",
) -> pd.DataFrame:
    """Sweep tau_sop_sim to produce exact precision/coverage/abstention operating curve."""
    gold_df = pd.read_csv(gold_csv_path, dtype=str, keep_default_na=False)
    active_emb, _ = drafter._ensure_embeddings(embedder)
    subjects = [r["masked_subject"] if "masked_subject" in gold_df.columns else r["subject"] for _, r in gold_df.iterrows()]
    bodies = [r["masked_body"] if "masked_body" in gold_df.columns else r["body"] for _, r in gold_df.iterrows()]
    q_embs = active_emb.encode([format_email_for_embedding(s, b) for s, b in zip(subjects, bodies)])

    rows: list[dict[str, Any]] = []
    for tau in tau_grid:
        t_val = float(tau)
        rescue = min(t_val, drafter.config.bm25_exact_code_rescue_sim)
        cfg = SOPDrafterConfig.from_dict({**drafter.config.to_dict(), "tau_sop_sim": t_val, "bm25_exact_code_rescue_sim": rescue})
        sub_drafter = GroundedSOPDrafter(DEFAULT_SOPS_PATH, config=cfg, embedder=active_emb)
        sub_drafter._sop_embeddings = drafter.get_sop_embeddings(active_emb)

        n_active = 0
        n_active_grounded = 0
        n_active_correct = 0
        n_oos = 0
        n_oos_abstained = 0
        for idx, r in gold_df.iterrows():
            qtype = str(r["query_type"])
            dept = str(r["department"])
            exp_id = str(r["expected_sop_id"]).strip()
            d = sub_drafter.draft_reply(
                ticket_ref=str(r["query_id"]),
                masked_subject=subjects[int(idx)],
                masked_body=bodies[int(idx)],
                department=dept,
                embedder=active_emb,
                query_embedding=q_embs[int(idx)],
                as_of_date=as_of_date,
            )
            if qtype == "ACTIVE_IN_SCOPE":
                n_active += 1
                if d.is_grounded:
                    n_active_grounded += 1
                    if d.grounded_sop_id == exp_id:
                        n_active_correct += 1
            elif qtype == "OUT_OF_SCOPE_ABSTAIN":
                n_oos += 1
                if d.abstained:
                    n_oos_abstained += 1

        rows.append(
            _json_safe(
                {
                    "tau_sop_sim": round(t_val, 2),
                    "active_coverage": n_active_grounded / max(1, n_active),
                    "active_grounded_precision": n_active_correct / max(1, n_active_grounded) if n_active_grounded > 0 else 1.0,
                    "out_of_scope_abstention_rate": n_oos_abstained / max(1, n_oos),
                }
            )
        )
    return pd.DataFrame(rows)
