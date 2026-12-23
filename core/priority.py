"""Hybrid explainable IT priority and SLA escalation engine (Rules + MiniLM + Cost-Sensitive Calibration)."""

from __future__ import annotations

import hashlib
import json
import math
import numbers
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold

from config.settings import PROJECT_ROOT
from core.embedder import EMBEDDING_DIM, EMBEDDING_MODEL_NAME, validate_unit_embeddings
from core.seeds import DEFAULT_SEED, set_global_seed

DEFAULT_PRIORITY_CONFIG_PATH: Path = PROJECT_ROOT / "config" / "priority_v1.json"
PRIORITY_SCHEMA_VERSION: str = "priority_v1"
PRIORITY_LEVELS: tuple[str, ...] = ("P1", "P2", "P3", "P4")
PRIORITY_TO_IDX: dict[str, int] = {"P1": 0, "P2": 1, "P3": 2, "P4": 3}
VALID_SPIKE_LEVELS: frozenset[str] = frozenset({"NONE", "WATCH", "SPIKE", "CRITICAL_OUTAGE"})
VALID_SCORING_MODES: frozenset[str] = frozenset({"AUTO", "RULES_ONLY", "ML_ONLY", "HYBRID"})
VALID_RULE_FACTORS: frozenset[str] = frozenset({"severity", "blast_radius", "critical_asset"})

DEFAULT_SEVERITY_WEIGHTS: dict[str, float] = {
    "P1": 100.0,
    "P2": 66.67,
    "P3": 33.33,
    "P4": 0.0,
}
DEFAULT_ASYMMETRIC_COST_MATRIX: np.ndarray = np.asarray(
    [
        [0.0, 4.0, 10.0, 16.0],
        [2.0, 0.0, 4.0, 9.0],
        [5.0, 1.5, 0.0, 3.0],
        [8.0, 3.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)
SEMANTIC_SCORER_SCHEMA_VERSION: str = "semantic_priority_v1"
SUPPORTED_PRIORITY_ARCHITECTURES: tuple[str, ...] = (
    "multiclass_lr",
    "pca_multiclass_lr",
    "ordinal_cumulative_lr",
)
MAX_ARTIFACT_BYTES: int = 200 * 1024
_MAX_EXCERPT_CHARS: int = 60
_WEIGHT_SUM_TOL: float = 1e-6
_WS_COLLAPSE_RE = re.compile(r"\s+")


def _json_safe(value: Any) -> Any:
    """Recursively convert numpy scalars and non-finite floats into pure JSON-safe values."""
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
    non_zero: bool = False,
) -> float:
    """Validate finite non-boolean real scalar parameter."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"Parameter '{name}' must be a real number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"Parameter '{name}' must be finite, got {value!r}")
    if non_zero and fval == 0.0:
        raise ValueError(f"Parameter '{name}' must be non-zero.")
    if min_inclusive is not None and not (fval >= min_inclusive):
        raise ValueError(f"Parameter '{name}' must be >= {min_inclusive}, got {fval!r}")
    if min_exclusive is not None and not (fval > min_exclusive):
        raise ValueError(f"Parameter '{name}' must be > {min_exclusive}, got {fval!r}")
    if max_inclusive is not None and not (fval <= max_inclusive):
        raise ValueError(f"Parameter '{name}' must be <= {max_inclusive}, got {fval!r}")
    return fval


def _coerce_masked_text(text: Any) -> str:
    """Coerce None/NaN/string values cleanly to trimmed single-string text."""
    if text is None:
        return ""
    try:
        if pd.isna(text):
            return ""
    except (TypeError, ValueError):
        pass
    return str(text).strip()


def _truncate_excerpt(substring: str, limit: int = _MAX_EXCERPT_CHARS) -> str:
    """Collapse whitespace and truncate matched excerpt safely."""
    collapsed = _WS_COLLAPSE_RE.sub(" ", substring).strip()
    return collapsed if len(collapsed) <= limit else collapsed[:limit]


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    """Atomically write pure-JSON UTF-8 payload to disk via temp file replace."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_json_safe(dict(payload)), indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".prio_", suffix=".tmp", dir=str(out_path.parent))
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


def _validate_cost_matrix(raw_matrix: Any) -> np.ndarray:
    """Validate (4, 4) finite non-negative asymmetric SLA cost matrix."""
    try:
        arr = np.asarray(raw_matrix, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"asymmetric_cost_matrix must be numeric 4x4 array: {exc}") from exc
    if arr.shape != (4, 4):
        raise ValueError(f"asymmetric_cost_matrix must have shape (4, 4), got {arr.shape}")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("asymmetric_cost_matrix contains non-finite values.")
    if bool(np.any(arr < 0.0)):
        raise ValueError("asymmetric_cost_matrix entries must be >= 0.0.")
    return arr


def _score_to_tier(score: float, p1_min: float, p2_min: float, p3_min: float) -> str:
    """Map [0, 100] score strictly into P1..P4 using ordered thresholds."""
    if score >= p1_min:
        return "P1"
    if score >= p2_min:
        return "P2"
    if score >= p3_min:
        return "P3"
    return "P4"


def _lift_tier(current_tier: str, floor_tier: str) -> str:
    """Lift tier upward only (smaller PRIORITY_TO_IDX means higher urgency)."""
    if PRIORITY_TO_IDX[floor_tier] < PRIORITY_TO_IDX[current_tier]:
        return floor_tier
    return current_tier


def _tier_min_score(tier: str, thresholds: PriorityThresholds) -> float:
    """Return lower score threshold corresponding to a priority tier."""
    if tier == "P1":
        return thresholds.p1_min
    if tier == "P2":
        return thresholds.p2_min
    if tier == "P3":
        return thresholds.p3_min
    return 0.0


@dataclass(frozen=True)
class PriorityFactorMatch:
    """Immutable audit record of one priority rule or de-escalation guard match."""

    rule_id: str
    factor: str
    tag: str
    base_weight: float
    effective_weight: float
    matched_field: str
    matched_excerpt: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize factor match to pure JSON-safe native Python dict."""
        return {
            "rule_id": str(self.rule_id),
            "factor": str(self.factor),
            "tag": str(self.tag),
            "base_weight": float(self.base_weight),
            "effective_weight": float(self.effective_weight),
            "matched_field": str(self.matched_field),
            "matched_excerpt": str(self.matched_excerpt),
        }


@dataclass(frozen=True)
class PriorityThresholds:
    """Validated score cutoffs and hybrid fusion weights for priority assignment."""

    p1_min: float
    p2_min: float
    p3_min: float
    w_rule: float
    w_ml: float
    config_version: str = PRIORITY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        p1 = _require_real_float(self.p1_min, "p1_min", min_exclusive=0.0, max_inclusive=100.0)
        p2 = _require_real_float(self.p2_min, "p2_min", min_exclusive=0.0, max_inclusive=100.0)
        p3 = _require_real_float(self.p3_min, "p3_min", min_exclusive=0.0, max_inclusive=100.0)
        if not (0.0 < p3 < p2 < p1 < 100.0):
            raise ValueError(
                f"Thresholds must satisfy 0 < p3_min < p2_min < p1_min < 100, got ({p3}, {p2}, {p1})."
            )
        wr = _require_real_float(self.w_rule, "w_rule", min_inclusive=0.0, max_inclusive=1.0)
        wm = _require_real_float(self.w_ml, "w_ml", min_inclusive=0.0, max_inclusive=1.0)
        if abs((wr + wm) - 1.0) > _WEIGHT_SUM_TOL:
            raise ValueError(f"Fusion weights must sum to 1.0 within {_WEIGHT_SUM_TOL}, got {wr + wm}.")
        if not isinstance(self.config_version, str) or self.config_version.strip() == "":
            raise ValueError("config_version must be a non-empty string.")
        object.__setattr__(self, "p1_min", p1)
        object.__setattr__(self, "p2_min", p2)
        object.__setattr__(self, "p3_min", p3)
        object.__setattr__(self, "w_rule", wr)
        object.__setattr__(self, "w_ml", wm)
        object.__setattr__(self, "config_version", self.config_version.strip())

    def to_dict(self) -> dict[str, Any]:
        """Serialize thresholds to pure native Python JSON-safe dictionary."""
        return {
            "p1_min": float(self.p1_min),
            "p2_min": float(self.p2_min),
            "p3_min": float(self.p3_min),
            "w_rule": float(self.w_rule),
            "w_ml": float(self.w_ml),
            "config_version": str(self.config_version),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PriorityThresholds:
        """Construct and validate PriorityThresholds from a mapping."""
        if not isinstance(data, Mapping):
            raise ValueError("PriorityThresholds payload must be a mapping.")
        return cls(
            p1_min=float(data["p1_min"]),
            p2_min=float(data["p2_min"]),
            p3_min=float(data["p3_min"]),
            w_rule=float(data["w_rule"]),
            w_ml=float(data["w_ml"]),
            config_version=str(data.get("config_version", PRIORITY_SCHEMA_VERSION)),
        )

    def save_json(self, path: Path | str) -> Path:
        """Atomically persist PriorityThresholds to JSON."""
        return _atomic_write_json(Path(path), self.to_dict())

    @classmethod
    def load_json(cls, path: Path | str) -> PriorityThresholds:
        """Load and validate PriorityThresholds from JSON."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)


@dataclass(frozen=True)
class PriorityAssessment:
    """Immutable, auditable priority decision aligned with SQLite complaints table."""

    priority_level: str
    priority_score: float
    rule_subtotal: float
    ml_severity_score: float | None
    ml_priority_probs: dict[str, float] | None
    scoring_mode: str
    sla_target_minutes: int
    factor_breakdown: dict[str, float]
    hard_floor_applied: str | None
    deescalation_active: bool
    matched_rules: tuple[PriorityFactorMatch, ...]
    explanation_text: str
    config_version: str
    config_sha256: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize assessment into pure native Python JSON-safe dictionary."""
        probs_out = (
            {str(k): float(v) for k, v in self.ml_priority_probs.items()}
            if self.ml_priority_probs is not None
            else None
        )
        return _json_safe(
            {
                "priority_level": str(self.priority_level),
                "priority_score": float(self.priority_score),
                "rule_subtotal": float(self.rule_subtotal),
                "ml_severity_score": float(self.ml_severity_score) if self.ml_severity_score is not None else None,
                "ml_priority_probs": probs_out,
                "scoring_mode": str(self.scoring_mode),
                "sla_target_minutes": int(self.sla_target_minutes),
                "factor_breakdown": {str(k): float(v) for k, v in self.factor_breakdown.items()},
                "hard_floor_applied": str(self.hard_floor_applied) if self.hard_floor_applied is not None else None,
                "deescalation_active": bool(self.deescalation_active),
                "matched_rules": [m.to_dict() for m in self.matched_rules],
                "explanation_text": str(self.explanation_text),
                "config_version": str(self.config_version),
                "config_sha256": str(self.config_sha256),
            }
        )

    def to_explanation_json(self) -> str:
        """Return deterministic canonical JSON breakdown for complaints.priority_breakdown_json."""
        return json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False)

    def to_db_fields(self) -> dict[str, Any]:
        """Map directly onto schema.sql complaints table priority columns.

        NOTE: schema.sql enforces CHECK (priority_score BETWEEN 0.0 AND 1.0),
        so the internal [0.0, 100.0] score is normalized to [0.0, 1.0] here.
        """
        normalized_score = float(min(1.0, max(0.0, self.priority_score / 100.0)))
        return {
            "priority_level": str(self.priority_level),
            "priority_score": round(normalized_score, 6),
            "priority_breakdown_json": self.to_explanation_json(),
        }


@dataclass(frozen=True)
class _CompiledPriorityRule:
    rule_id: str
    factor: str
    tag: str
    weight: float
    pattern: re.Pattern[str]
    exclude_pattern: re.Pattern[str] | None
    description: str


@dataclass(frozen=True)
class _CompiledDeescGuard:
    guard_id: str
    pattern: re.Pattern[str]
    description: str


def _fit_sign_canonical_pca_priority(
    X: np.ndarray,
    n_components: int,
    seed: int,
) -> tuple[PCA, np.ndarray]:
    """Fit sign-canonicalized PCA strictly on training vectors for deterministic projections."""
    max_k = max(2, min(int(n_components), X.shape[0] - 1, X.shape[1]))
    pca = PCA(n_components=max_k, random_state=int(seed))
    Z = pca.fit_transform(X.astype(np.float64))
    signs = np.ones(pca.components_.shape[0], dtype=np.float64)
    for idx in range(pca.components_.shape[0]):
        row = pca.components_[idx]
        pivot = int(np.argmax(np.abs(row)))
        if row[pivot] < 0.0:
            pca.components_[idx] = -row
            Z[:, idx] = -Z[:, idx]
            signs[idx] = -1.0
    return pca, Z


class SemanticPriorityScorer:
    """Lightweight offline CPU MiniLM priority scorer (Multiclass, PCA-Multiclass, or Frank-Hall Ordinal)."""

    def __init__(
        self,
        *,
        C: float = 1.0,
        seed: int = DEFAULT_SEED,
        severity_weights: Mapping[str, float] | None = None,
        architecture: str = "multiclass_lr",
        pca_components: int | None = None,
        class_weight: str | None = "balanced",
    ) -> None:
        if architecture not in SUPPORTED_PRIORITY_ARCHITECTURES:
            raise ValueError(
                f"Unsupported priority architecture {architecture!r}; expected {SUPPORTED_PRIORITY_ARCHITECTURES}."
            )
        if class_weight not in ("balanced", None):
            raise ValueError(f"class_weight must be 'balanced' or None, got {class_weight!r}")
        self.C: float = _require_real_float(C, "C", min_exclusive=0.0)
        if isinstance(seed, bool) or not isinstance(seed, numbers.Integral):
            raise ValueError(f"seed must be an integer, got {seed!r}")
        self.seed: int = int(seed)
        self.architecture: str = str(architecture)
        self.pca_components: int | None = None if pca_components is None else int(pca_components)
        if self.pca_components is not None and self.pca_components < 2:
            raise ValueError(f"pca_components must be >= 2 when specified, got {pca_components!r}")
        self.class_weight: str | None = class_weight
        raw_sw = DEFAULT_SEVERITY_WEIGHTS if severity_weights is None else severity_weights
        self.severity_weights: dict[str, float] = {
            lvl: _require_real_float(raw_sw[lvl], f"severity_weights[{lvl}]", min_inclusive=0.0, max_inclusive=100.0)
            for lvl in PRIORITY_LEVELS
        }
        self._clf: LogisticRegression = LogisticRegression(
            C=self.C,
            class_weight=self.class_weight,
            max_iter=1000,
            solver="lbfgs",
            random_state=self.seed,
        )
        self._pca: PCA | None = None
        self._ordinal_clfs: list[LogisticRegression | None] = []
        self._ordinal_const_probs: list[float] = []
        self.is_fitted: bool = False
        self.metadata: dict[str, Any] = {}

    def _project_fit(self, X: np.ndarray) -> np.ndarray:
        use_pca = self.architecture == "pca_multiclass_lr" or (
            self.architecture == "ordinal_cumulative_lr" and self.pca_components is not None
        )
        if not use_pca:
            self._pca = None
            return X.astype(np.float64)
        k_req = 32 if self.pca_components is None else self.pca_components
        self._pca, Z = _fit_sign_canonical_pca_priority(X, k_req, self.seed)
        return Z

    def _project_transform(self, X: np.ndarray) -> np.ndarray:
        if self._pca is None:
            return X.astype(np.float64)
        return self._pca.transform(X.astype(np.float64))

    def fit(
        self,
        X_emb: np.ndarray,
        y_priority: Sequence[str],
        sample_weight: Sequence[float] | np.ndarray | None = None,
    ) -> SemanticPriorityScorer:
        """Fit selected priority architecture on L2-normalized MiniLM embeddings."""
        set_global_seed(self.seed)
        y_list = [str(v).strip() for v in y_priority]
        if len(y_list) == 0:
            raise ValueError("y_priority cannot be empty.")
        bad = [v for v in y_list if v not in PRIORITY_TO_IDX]
        if bad:
            raise ValueError(f"Invalid priority labels found: {sorted(set(bad))}; expected {PRIORITY_LEVELS}.")
        X = validate_unit_embeddings(X_emb, len(y_list))
        unique_classes = sorted(set(y_list), key=lambda c: PRIORITY_TO_IDX[c])
        if len(unique_classes) < 2:
            raise ValueError("y_priority must contain at least 2 priority classes for training.")
        y_idx = np.asarray([PRIORITY_TO_IDX[v] for v in y_list], dtype=np.int64)
        sw = None
        if sample_weight is not None:
            sw = np.asarray(sample_weight, dtype=np.float64)
            if sw.shape != (len(y_list),) or not bool(np.all(np.isfinite(sw))) or bool(np.any(sw <= 0.0)):
                raise ValueError("sample_weight must be positive finite 1D array matching y_priority length.")

        Z = self._project_fit(X)
        if self.architecture in ("multiclass_lr", "pca_multiclass_lr"):
            self._clf = LogisticRegression(
                C=self.C,
                class_weight=self.class_weight,
                max_iter=1000,
                solver="lbfgs",
                random_state=self.seed,
            )
            self._clf.fit(Z, y_idx, sample_weight=sw)
            self._ordinal_clfs = []
            self._ordinal_const_probs = []
        else:
            # Frank & Hall (2001) cumulative binary boundaries: P(y <= k) for k in {0 (P1), 1 (P2), 2 (P3)}
            self._ordinal_clfs = []
            self._ordinal_const_probs = []
            for k_bound in (0, 1, 2):
                y_bin = (y_idx <= k_bound).astype(np.int64)
                if len(np.unique(y_bin)) < 2:
                    self._ordinal_clfs.append(None)
                    self._ordinal_const_probs.append(float(np.mean(y_bin)))
                else:
                    bc = LogisticRegression(
                        C=self.C,
                        class_weight=self.class_weight,
                        max_iter=1000,
                        solver="lbfgs",
                        random_state=self.seed + k_bound,
                    )
                    bc.fit(Z, y_bin, sample_weight=sw)
                    self._ordinal_clfs.append(bc)
                    self._ordinal_const_probs.append(0.0)

        class_counts = {lvl: int(sum(1 for v in y_list if v == lvl)) for lvl in PRIORITY_LEVELS}
        self.metadata = {
            "schema_version": SEMANTIC_SCORER_SCHEMA_VERSION,
            "embedding_model_name": EMBEDDING_MODEL_NAME,
            "embedding_dim": int(EMBEDDING_DIM),
            "architecture": self.architecture,
            "pca_components": int(self._pca.n_components_) if self._pca is not None else None,
            "class_weight": self.class_weight,
            "C": float(self.C),
            "seed": int(self.seed),
            "severity_weights": dict(self.severity_weights),
            "n_train": int(len(y_list)),
            "classes_present": unique_classes,
            "class_counts": class_counts,
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        self.is_fitted = True
        return self

    def predict_proba_matrix(self, X_emb: np.ndarray) -> np.ndarray:
        """Return (N, 4) canonical probability matrix ordered (P1, P2, P3, P4)."""
        if not self.is_fitted:
            raise RuntimeError("SemanticPriorityScorer is not fitted yet.")
        n_rows = int(X_emb.shape[0]) if hasattr(X_emb, "shape") and len(X_emb.shape) >= 1 else 0
        if n_rows == 0:
            return np.zeros((0, 4), dtype=np.float64)
        X = validate_unit_embeddings(X_emb, n_rows)
        Z = self._project_transform(X)

        if self.architecture in ("multiclass_lr", "pca_multiclass_lr"):
            raw_probs = self._clf.predict_proba(Z).astype(np.float64)
            full_probs = np.zeros((n_rows, 4), dtype=np.float64)
            for col_i, cls_idx in enumerate(self._clf.classes_):
                full_probs[:, int(cls_idx)] = raw_probs[:, col_i]
        else:
            cum_cols: list[np.ndarray] = []
            for k_bound in range(3):
                bc = self._ordinal_clfs[k_bound]
                if bc is None:
                    cum_cols.append(np.full(n_rows, self._ordinal_const_probs[k_bound], dtype=np.float64))
                else:
                    pos_i = list(bc.classes_).index(1)
                    cum_cols.append(np.clip(bc.predict_proba(Z)[:, pos_i].astype(np.float64), 0.0, 1.0))
            # Enforce exact monotonicity c1 <= c2 <= c3
            c1 = cum_cols[0]
            c2 = np.maximum(c1, cum_cols[1])
            c3 = np.maximum(c2, cum_cols[2])
            full_probs = np.column_stack(
                [
                    np.maximum(0.0, c1),
                    np.maximum(0.0, c2 - c1),
                    np.maximum(0.0, c3 - c2),
                    np.maximum(0.0, 1.0 - c3),
                ]
            )

        row_sums = full_probs.sum(axis=1, keepdims=True)
        full_probs = np.where(row_sums > 0.0, full_probs / np.where(row_sums > 0.0, row_sums, 1.0), 0.25)
        if not bool(np.all(np.isfinite(full_probs))):
            raise RuntimeError("SemanticPriorityScorer produced non-finite probabilities.")
        return full_probs

    def expected_severity_score(self, probs: Mapping[str, float]) -> float:
        """Compute expected severity score in [0.0, 100.0] from 4-class probabilities."""
        score = sum(self.severity_weights[lvl] * float(probs.get(lvl, 0.0)) for lvl in PRIORITY_LEVELS)
        return float(min(100.0, max(0.0, score)))

    def predict_one(self, vec: np.ndarray) -> tuple[dict[str, float], float]:
        """Score a single 384-D unit vector -> (priority_probs_dict, expected_severity_score)."""
        arr = np.asarray(vec, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        probs_row = self.predict_proba_matrix(arr)[0]
        probs_dict = {lvl: float(probs_row[PRIORITY_TO_IDX[lvl]]) for lvl in PRIORITY_LEVELS}
        return probs_dict, self.expected_severity_score(probs_dict)

    def save(self, path: Path | str) -> Path:
        """Atomically persist fitted scorer with zlib compression asserting < 200 KB."""
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted SemanticPriorityScorer.")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "metadata": dict(self.metadata),
            "classifier": self._clf,
            "pca": self._pca,
            "ordinal_clfs": self._ordinal_clfs,
            "ordinal_const_probs": self._ordinal_const_probs,
        }
        fd, tmp_name = tempfile.mkstemp(prefix=".prio_m_", suffix=".tmp", dir=str(out_path.parent))
        os.close(fd)
        try:
            joblib.dump(payload, tmp_name, compress=3)
            size_bytes = Path(tmp_name).stat().st_size
            if size_bytes >= MAX_ARTIFACT_BYTES:
                raise RuntimeError(
                    f"SemanticPriorityScorer artifact exceeds 200 KB limit: {size_bytes / 1024:.2f} KB"
                )
            os.replace(tmp_name, out_path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
        return out_path

    @classmethod
    def load(cls, path: Path | str) -> SemanticPriorityScorer:
        """Load and validate persisted SemanticPriorityScorer artifact (backward compatible)."""
        payload = joblib.load(Path(path))
        if not isinstance(payload, dict) or "metadata" not in payload or "classifier" not in payload:
            raise ValueError("Invalid SemanticPriorityScorer artifact format.")
        meta = payload["metadata"]
        if meta.get("schema_version") != SEMANTIC_SCORER_SCHEMA_VERSION:
            raise ValueError(
                f"Incompatible SemanticPriorityScorer schema_version: {meta.get('schema_version')!r}"
            )
        if meta.get("embedding_model_name") != EMBEDDING_MODEL_NAME:
            raise ValueError(
                f"Embedding model mismatch: expected '{EMBEDDING_MODEL_NAME}', got {meta.get('embedding_model_name')!r}"
            )
        scorer = cls(
            C=float(meta["C"]),
            seed=int(meta["seed"]),
            severity_weights=meta.get("severity_weights", DEFAULT_SEVERITY_WEIGHTS),
            architecture=str(meta.get("architecture", "multiclass_lr")),
            pca_components=meta.get("pca_components"),
            class_weight=meta.get("class_weight", "balanced"),
        )
        scorer._clf = payload["classifier"]
        scorer._pca = payload.get("pca")
        scorer._ordinal_clfs = list(payload.get("ordinal_clfs", []))
        scorer._ordinal_const_probs = list(payload.get("ordinal_const_probs", []))
        scorer.metadata = dict(meta)
        scorer.is_fitted = True
        return scorer


def tune_semantic_priority_cv(
    X_train: np.ndarray,
    y_train: Sequence[str],
    *,
    c_grid: Sequence[float] = (0.02, 0.05, 0.1, 0.25, 0.5, 1.0),
    pca_grid: Sequence[int] = (24, 48, 64),
    class_weight_grid: Sequence[str | None] = ("balanced", None),
    cost_matrix: np.ndarray | None = None,
    n_splits: int = 5,
    seed: int = DEFAULT_SEED,
    sample_weight: Sequence[float] | np.ndarray | None = None,
) -> tuple[SemanticPriorityScorer, pd.DataFrame, dict[str, Any]]:
    """Leak-free 3-architecture priority CV tournament on train ONLY (PCA fit inside every fold)."""
    y_list = [str(v).strip() for v in y_train]
    X = validate_unit_embeddings(X_train, len(y_list))
    y_idx = np.asarray([PRIORITY_TO_IDX[v] for v in y_list], dtype=np.int64)
    _, counts = np.unique(y_idx, return_counts=True)
    eff_splits = int(min(n_splits, int(np.min(counts))))
    if eff_splits < 2:
        raise ValueError("tune_semantic_priority_cv requires at least 2 samples per class present.")
    skf = StratifiedKFold(n_splits=eff_splits, shuffle=True, random_state=int(seed))
    folds = list(skf.split(X, y_idx))
    cost_mat = DEFAULT_ASYMMETRIC_COST_MATRIX if cost_matrix is None else _validate_cost_matrix(cost_matrix)
    sw_all = None if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)

    configs: list[tuple[str, int | None, float, str | None]] = []
    for cw in class_weight_grid:
        for c_val in c_grid:
            configs.append(("multiclass_lr", None, float(c_val), cw))
            for pk in pca_grid:
                configs.append(("pca_multiclass_lr", int(pk), float(c_val), cw))
            configs.append(("ordinal_cumulative_lr", None, float(c_val), cw))
            for pk in pca_grid:
                configs.append(("ordinal_cumulative_lr", int(pk), float(c_val), cw))

    # Precompute leak-free per-fold PCA projections once per (fold_idx, n_components)
    fold_proj_cache: dict[tuple[int, int | None], tuple[np.ndarray, np.ndarray]] = {}
    unique_pks: list[int | None] = [None] + sorted({int(pk) for pk in pca_grid})
    for fi, (tr_i, va_i) in enumerate(folds):
        X_tr_f = X[tr_i]
        X_va_f = X[va_i]
        fold_proj_cache[(fi, None)] = (X_tr_f, X_va_f)
        max_k_f = max(2, min(int(X_tr_f.shape[0] - 1), int(X_tr_f.shape[1])))
        for pk in unique_pks:
            if pk is None:
                continue
            k_eff = min(int(pk), max_k_f)
            pca_f = PCA(n_components=k_eff, random_state=int(seed))
            fold_proj_cache[(fi, pk)] = (
                pca_f.fit_transform(X_tr_f).astype(np.float64),
                pca_f.transform(X_va_f).astype(np.float64),
            )

    rows: list[dict[str, Any]] = []
    for arch, pk, c_val, cw in configs:
        oof_probs = np.zeros((len(y_list), 4), dtype=np.float64)
        tr_f1s: list[float] = []
        for fi, (tr_i, va_i) in enumerate(folds):
            Z_tr, Z_va = fold_proj_cache[(fi, pk)]
            y_tr_idx = y_idx[tr_i]
            sw_tr = None if sw_all is None else sw_all[tr_i]
            if arch in ("multiclass_lr", "pca_multiclass_lr"):
                clf_f = LogisticRegression(
                    C=c_val,
                    class_weight=cw,
                    max_iter=1000,
                    solver="lbfgs",
                    random_state=seed,
                )
                clf_f.fit(Z_tr, y_tr_idx, sample_weight=sw_tr)
                va_raw = clf_f.predict_proba(Z_va).astype(np.float64)
                va_p = np.zeros((len(va_i), 4), dtype=np.float64)
                tr_raw = clf_f.predict_proba(Z_tr).astype(np.float64)
                tr_p = np.zeros((len(tr_i), 4), dtype=np.float64)
                for col_i, cls_idx in enumerate(clf_f.classes_):
                    va_p[:, int(cls_idx)] = va_raw[:, col_i]
                    tr_p[:, int(cls_idx)] = tr_raw[:, col_i]
            else:
                va_cum: list[np.ndarray] = []
                tr_cum: list[np.ndarray] = []
                for k_bound in (0, 1, 2):
                    y_bin = (y_tr_idx <= k_bound).astype(np.int64)
                    if len(np.unique(y_bin)) < 2:
                        cp_val = float(np.mean(y_bin))
                        va_cum.append(np.full(len(va_i), cp_val, dtype=np.float64))
                        tr_cum.append(np.full(len(tr_i), cp_val, dtype=np.float64))
                    else:
                        bc = LogisticRegression(
                            C=c_val,
                            class_weight=cw,
                            max_iter=1000,
                            solver="lbfgs",
                            random_state=seed + k_bound,
                        )
                        bc.fit(Z_tr, y_bin, sample_weight=sw_tr)
                        pos_i = list(bc.classes_).index(1)
                        va_cum.append(np.clip(bc.predict_proba(Z_va)[:, pos_i].astype(np.float64), 0.0, 1.0))
                        tr_cum.append(np.clip(bc.predict_proba(Z_tr)[:, pos_i].astype(np.float64), 0.0, 1.0))
                def _cum_to_full(cols: list[np.ndarray]) -> np.ndarray:
                    c1 = cols[0]
                    c2 = np.maximum(c1, cols[1])
                    c3 = np.maximum(c2, cols[2])
                    return np.column_stack(
                        [
                            np.maximum(0.0, c1),
                            np.maximum(0.0, c2 - c1),
                            np.maximum(0.0, c3 - c2),
                            np.maximum(0.0, 1.0 - c3),
                        ]
                    )
                va_p = _cum_to_full(va_cum)
                tr_p = _cum_to_full(tr_cum)
            va_s = va_p.sum(axis=1, keepdims=True)
            va_p = np.where(va_s > 0.0, va_p / np.where(va_s > 0.0, va_s, 1.0), 0.25)
            tr_s = tr_p.sum(axis=1, keepdims=True)
            tr_p = np.where(tr_s > 0.0, tr_p / np.where(tr_s > 0.0, tr_s, 1.0), 0.25)
            oof_probs[va_i] = va_p
            tr_preds = [PRIORITY_LEVELS[int(np.argmax(tr_p[r]))] for r in range(len(tr_i))]
            tr_m = compute_priority_metrics([y_list[int(k)] for k in tr_i], tr_preds, cost_matrix=cost_mat)
            tr_f1s.append(float(tr_m["macro_f1"]))
        oof_preds = [PRIORITY_LEVELS[int(np.argmax(oof_probs[r]))] for r in range(len(y_list))]
        om = compute_priority_metrics(y_list, oof_preds, cost_matrix=cost_mat)
        tr_f1 = float(np.mean(tr_f1s))
        gap = float(tr_f1 - om["macro_f1"])
        sel = float(om["qwk"] - 0.12 * om["expected_sla_cost"] - 0.35 * max(0.0, gap - 0.08))
        rows.append(
            {
                "architecture": arch,
                "pca_components": pk,
                "C": float(c_val),
                "class_weight": "none" if cw is None else str(cw),
                "oof_qwk": round(float(om["qwk"]), 5),
                "oof_macro_f1": round(float(om["macro_f1"]), 5),
                "oof_expected_sla_cost": round(float(om["expected_sla_cost"]), 5),
                "oof_p1_recall": round(float(om["p1_recall"]), 5),
                "train_macro_f1": round(tr_f1, 5),
                "train_oof_f1_gap": round(gap, 5),
                "selection_score": round(sel, 5),
            }
        )

    cv_df = pd.DataFrame(rows)
    eligible = [r for r in rows if r["oof_p1_recall"] >= 0.45]
    pool = eligible if eligible else rows
    best_r = max(
        pool,
        key=lambda r: (
            round(r["selection_score"], 5),
            round(r["oof_qwk"], 5),
            -round(max(0.0, r["train_oof_f1_gap"]), 5),
            -float(r["C"]),
        ),
    )
    best_cw: str | None = None if best_r["class_weight"] == "none" else str(best_r["class_weight"])
    best_pk: int | None = None if best_r["pca_components"] is None else int(best_r["pca_components"])
    winner = SemanticPriorityScorer(
        C=float(best_r["C"]),
        seed=seed,
        architecture=str(best_r["architecture"]),
        pca_components=best_pk,
        class_weight=best_cw,
    ).fit(X, y_list, sample_weight=sw_all)

    summary = _json_safe(
        {
            "n_splits": eff_splits,
            "n_configs_evaluated": len(rows),
            "used_p1_fallback": len(eligible) == 0,
            "winner": best_r,
            "winner_metadata": winner.metadata,
        }
    )
    return winner, cv_df, summary


def _compute_qwk(cm: np.ndarray) -> float:
    """Exact Quadratic Weighted Kappa on 4x4 confusion matrix with zero-denominator guard."""
    total = float(np.sum(cm))
    if total <= 0.0:
        return 0.0
    n_cls = cm.shape[0]
    w_mat = np.zeros((n_cls, n_cls), dtype=np.float64)
    denom_norm = float((n_cls - 1) ** 2)
    for i in range(n_cls):
        for j in range(n_cls):
            w_mat[i, j] = ((i - j) ** 2) / denom_norm
    hist_true = cm.sum(axis=1).astype(np.float64)
    hist_pred = cm.sum(axis=0).astype(np.float64)
    expected = np.outer(hist_true, hist_pred) / total
    obs_sum = float(np.sum(w_mat * cm))
    exp_sum = float(np.sum(w_mat * expected))
    if exp_sum == 0.0:
        return 1.0 if obs_sum == 0.0 else 0.0
    return float(1.0 - (obs_sum / exp_sum))


def compute_priority_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    cost_matrix: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute exact 4-tier priority metrics including QWK and asymmetric SLA cost."""
    yt = [str(v).strip() for v in y_true]
    yp = [str(v).strip() for v in y_pred]
    if len(yt) == 0 or len(yt) != len(yp):
        raise ValueError(f"y_true ({len(yt)}) and y_pred ({len(yp)}) must be non-empty and equal length.")
    bad_t = [v for v in yt if v not in PRIORITY_TO_IDX]
    bad_p = [v for v in yp if v not in PRIORITY_TO_IDX]
    if bad_t or bad_p:
        raise ValueError(f"Invalid priority labels: true={sorted(set(bad_t))}, pred={sorted(set(bad_p))}")

    cm_mat = confusion_matrix(yt, yp, labels=list(PRIORITY_LEVELS)).astype(np.int64)
    cost_mat = (
        DEFAULT_ASYMMETRIC_COST_MATRIX
        if cost_matrix is None
        else _validate_cost_matrix(cost_matrix)
    )
    yt_idx = np.asarray([PRIORITY_TO_IDX[v] for v in yt], dtype=np.int64)
    yp_idx = np.asarray([PRIORITY_TO_IDX[v] for v in yp], dtype=np.int64)

    acc = float(accuracy_score(yt, yp))
    macro_f1 = float(f1_score(yt, yp, labels=list(PRIORITY_LEVELS), average="macro", zero_division=0))
    qwk = _compute_qwk(cm_mat)
    within_1 = float(np.mean(np.abs(yt_idx - yp_idx) <= 1))

    true_p1 = yt_idx == 0
    pred_p1 = yp_idx == 0
    p1_recall = float(np.sum(true_p1 & pred_p1) / np.sum(true_p1)) if np.any(true_p1) else 1.0
    p1_precision = float(np.sum(true_p1 & pred_p1) / np.sum(pred_p1)) if np.any(pred_p1) else 0.0

    true_hi = yt_idx <= 1
    pred_hi = yp_idx <= 1
    p1_p2_recall = float(np.sum(true_hi & pred_hi) / np.sum(true_hi)) if np.any(true_hi) else 1.0

    under_triage = float(np.sum(true_p1 & (yp_idx >= 2)) / np.sum(true_p1)) if np.any(true_p1) else 0.0
    expected_cost = float(np.mean(cost_mat[yt_idx, yp_idx]))

    return _json_safe(
        {
            "n_samples": int(len(yt)),
            "accuracy": acc,
            "macro_f1": macro_f1,
            "qwk": qwk,
            "within_1_tier_accuracy": within_1,
            "p1_recall": p1_recall,
            "p1_precision": p1_precision,
            "p1_p2_high_severity_recall": p1_p2_recall,
            "critical_under_triage_rate": under_triage,
            "expected_sla_cost": expected_cost,
            "confusion_matrix": cm_mat.tolist(),
        }
    )


def _fast_priority_metrics_from_idx(
    yt_idx: np.ndarray,
    yp_idx: np.ndarray,
    cost_mat: np.ndarray,
) -> dict[str, float]:
    """Exact 4-tier priority metrics from integer indices 0..3 using vectorized bincount."""
    n = int(yt_idx.size)
    cm = np.bincount(yt_idx * 4 + yp_idx, minlength=16).reshape(4, 4).astype(np.float64)
    acc = float(np.trace(cm) / n)
    tp = np.diag(cm)
    row_sum = cm.sum(axis=1)
    col_sum = cm.sum(axis=0)
    denom_f1 = row_sum + col_sum
    f1s = np.where(denom_f1 > 0.0, (2.0 * tp) / np.where(denom_f1 > 0.0, denom_f1, 1.0), 0.0)
    macro_f1 = float(np.mean(f1s))
    qwk = _compute_qwk(cm)
    within_1 = float(np.mean(np.abs(yt_idx - yp_idx) <= 1))
    p1_recall = float(cm[0, 0] / row_sum[0]) if row_sum[0] > 0.0 else 1.0
    under_triage = float((cm[0, 2] + cm[0, 3]) / row_sum[0]) if row_sum[0] > 0.0 else 0.0
    expected_cost = float(np.sum(cm * cost_mat) / n)
    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "qwk": qwk,
        "within_1_tier_accuracy": within_1,
        "p1_recall": p1_recall,
        "critical_under_triage_rate": under_triage,
        "expected_sla_cost": expected_cost,
    }


def calibrate_priority_fusion_on_val(
    rule_scores: Sequence[float],
    ml_scores: Sequence[float],
    hard_floors: Sequence[str | None],
    y_true: Sequence[str],
    *,
    cost_matrix: np.ndarray | None = None,
    weight_grid: Sequence[float] = (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0),
    p1_min_recall: float = 0.60,
    max_p1_under_triage: float = 0.15,
    config_version: str = PRIORITY_SCHEMA_VERSION,
) -> tuple[PriorityThresholds, pd.DataFrame]:
    """Deterministically tune (w_rule, w_ml, p1_min, p2_min, p3_min) strictly on val."""
    r_arr = np.asarray(rule_scores, dtype=np.float64)
    m_arr = np.asarray(ml_scores, dtype=np.float64)
    y_list = [str(v).strip() for v in y_true]
    n = len(y_list)
    if n == 0 or len(r_arr) != n or len(m_arr) != n or len(hard_floors) != n:
        raise ValueError("rule_scores, ml_scores, hard_floors, and y_true must be non-empty and equal length.")
    if not (bool(np.all(np.isfinite(r_arr))) and bool(np.all(np.isfinite(m_arr)))):
        raise ValueError("rule_scores and ml_scores must contain only finite values.")
    if any(v not in PRIORITY_TO_IDX for v in y_list):
        raise ValueError(f"y_true contains invalid priority labels; expected {PRIORITY_LEVELS}.")
    for f in hard_floors:
        if f is not None and f not in PRIORITY_TO_IDX:
            raise ValueError(f"Invalid hard_floor value: {f!r}")

    cost_mat = (
        DEFAULT_ASYMMETRIC_COST_MATRIX
        if cost_matrix is None
        else _validate_cost_matrix(cost_matrix)
    )
    yt_idx = np.asarray([PRIORITY_TO_IDX[v] for v in y_list], dtype=np.int64)
    floor_idx = np.asarray(
        [4 if f is None else PRIORITY_TO_IDX[str(f)] for f in hard_floors], dtype=np.int64
    )

    p1_cands_base = (52.0, 58.0, 62.0, 68.0, 74.0)
    p2_cands_base = (34.0, 40.0, 46.0, 52.0)
    p3_cands_base = (16.0, 22.0, 28.0)

    records: list[dict[str, Any]] = []
    for wr_raw in weight_grid:
        wr = _require_real_float(wr_raw, "weight_grid", min_inclusive=0.0, max_inclusive=1.0)
        wm = round(1.0 - wr, 6)
        blended = np.clip((wr * r_arr) + (wm * m_arr), 0.0, 100.0)

        # Blend fixed domain grid with data-adaptive quantile triplets for robust search
        q_p1 = float(np.clip(np.quantile(blended, 0.84), 25.0, 92.0))
        q_p2 = float(np.clip(np.quantile(blended, 0.62), 15.0, 85.0))
        q_p3 = float(np.clip(np.quantile(blended, 0.14), 5.0, 70.0))
        p1_set = sorted({round(v, 2) for v in (*p1_cands_base, q_p1) if 10.0 < v < 99.0})
        p2_set = sorted({round(v, 2) for v in (*p2_cands_base, q_p2) if 5.0 < v < 95.0})
        p3_set = sorted({round(v, 2) for v in (*p3_cands_base, q_p3) if 1.0 < v < 85.0})

        triplets = [
            (p1, p2, p3)
            for p1 in p1_set
            for p2 in p2_set
            for p3 in p3_set
            if 0.0 < p3 < p2 < p1 < 100.0
        ]

        for p1_min, p2_min, p3_min in triplets:
            yp_idx = np.where(
                blended >= p1_min,
                0,
                np.where(blended >= p2_min, 1, np.where(blended >= p3_min, 2, 3)),
            )
            yp_idx = np.minimum(yp_idx, floor_idx)
            m = _fast_priority_metrics_from_idx(yt_idx, yp_idx, cost_mat)
            tier1_ok = bool(
                m["p1_recall"] >= p1_min_recall - 1e-12
                and m["critical_under_triage_rate"] <= max_p1_under_triage + 1e-12
            )
            records.append(
                {
                    "w_rule": round(wr, 4),
                    "w_ml": round(wm, 4),
                    "p1_min": float(p1_min),
                    "p2_min": float(p2_min),
                    "p3_min": float(p3_min),
                    "tier1_sla_safe": tier1_ok,
                    "qwk": float(m["qwk"]),
                    "expected_sla_cost": float(m["expected_sla_cost"]),
                    "macro_f1": float(m["macro_f1"]),
                    "within_1_tier_accuracy": float(m["within_1_tier_accuracy"]),
                    "p1_recall": float(m["p1_recall"]),
                    "critical_under_triage_rate": float(m["critical_under_triage_rate"]),
                    "accuracy": float(m["accuracy"]),
                }
            )

    if not records:
        raise RuntimeError("No valid threshold candidates generated during calibration.")

    sweep_df = pd.DataFrame(records)
    tier1_rows = [r for r in records if r["tier1_sla_safe"]]
    if tier1_rows:
        best = max(
            tier1_rows,
            key=lambda r: (
                round(r["qwk"], 6),
                -round(r["expected_sla_cost"], 6),
                round(r["macro_f1"], 6),
                round(r["within_1_tier_accuracy"], 6),
            ),
        )
    else:
        best = min(
            records,
            key=lambda r: (
                round(r["expected_sla_cost"], 6),
                -round(r["qwk"], 6),
                -round(r["p1_recall"], 6),
                -round(r["macro_f1"], 6),
            ),
        )

    best_thresholds = PriorityThresholds(
        p1_min=float(best["p1_min"]),
        p2_min=float(best["p2_min"]),
        p3_min=float(best["p3_min"]),
        w_rule=float(best["w_rule"]),
        w_ml=float(best["w_ml"]),
        config_version=config_version,
    )
    return best_thresholds, sweep_df


class PriorityEngine:
    """Versioned, explainable hybrid IT priority & SLA escalation engine."""

    def __init__(
        self,
        config_path: Path | str = DEFAULT_PRIORITY_CONFIG_PATH,
        semantic_scorer: SemanticPriorityScorer | None = None,
        thresholds_override: PriorityThresholds | None = None,
    ) -> None:
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Priority configuration JSON not found: {path}")
        raw_bytes = path.read_bytes()
        config_sha256 = hashlib.sha256(raw_bytes).hexdigest()
        try:
            config_dict = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid priority JSON in '{path}': {exc}") from exc
        self._init_from_validated_config(
            config_dict,
            config_sha256=config_sha256,
            semantic_scorer=semantic_scorer,
            thresholds_override=thresholds_override,
        )

    @classmethod
    def from_dict(
        cls,
        config_dict: Mapping[str, Any],
        semantic_scorer: SemanticPriorityScorer | None = None,
        thresholds_override: PriorityThresholds | None = None,
    ) -> PriorityEngine:
        """Build validated PriorityEngine directly from in-memory dict."""
        if not isinstance(config_dict, Mapping):
            raise ValueError("Priority config must be a mapping/dictionary.")
        canonical = json.dumps(
            config_dict, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
        sha = hashlib.sha256(canonical).hexdigest()
        instance = cls.__new__(cls)
        instance._init_from_validated_config(
            config_dict,
            config_sha256=sha,
            semantic_scorer=semantic_scorer,
            thresholds_override=thresholds_override,
        )
        return instance

    def _init_from_validated_config(
        self,
        config_dict: Any,
        *,
        config_sha256: str,
        semantic_scorer: SemanticPriorityScorer | None,
        thresholds_override: PriorityThresholds | None,
    ) -> None:
        if not isinstance(config_dict, Mapping):
            raise ValueError("Priority configuration root must be a JSON object.")
        if config_dict.get("schema_version") != PRIORITY_SCHEMA_VERSION:
            raise ValueError(
                f"Expected schema_version='{PRIORITY_SCHEMA_VERSION}', got {config_dict.get('schema_version')!r}"
            )
        version = config_dict.get("version")
        if not isinstance(version, str) or version.strip() == "":
            raise ValueError(f"Expected non-empty version string, got {version!r}")
        levels = config_dict.get("priority_levels")
        if not isinstance(levels, (list, tuple)) or list(levels) != list(PRIORITY_LEVELS):
            raise ValueError(f"Expected priority_levels={list(PRIORITY_LEVELS)}, got {levels!r}")

        raw_sla = config_dict.get("sla_minutes")
        if not isinstance(raw_sla, Mapping):
            raise ValueError("sla_minutes must be an object.")
        sla_minutes: dict[str, int] = {}
        for lvl in PRIORITY_LEVELS:
            val = raw_sla.get(lvl)
            if isinstance(val, bool) or not isinstance(val, numbers.Integral) or int(val) <= 0:
                raise ValueError(f"sla_minutes[{lvl}] must be a positive integer, got {val!r}")
            sla_minutes[lvl] = int(val)

        raw_sw = config_dict.get("severity_weights")
        if not isinstance(raw_sw, Mapping):
            raise ValueError("severity_weights must be an object.")
        severity_weights = {
            lvl: _require_real_float(raw_sw.get(lvl), f"severity_weights[{lvl}]", min_inclusive=0.0, max_inclusive=100.0)
            for lvl in PRIORITY_LEVELS
        }

        raw_fw = config_dict.get("fusion_weights")
        if not isinstance(raw_fw, Mapping):
            raise ValueError("fusion_weights must be an object.")
        cfg_w_rule = _require_real_float(raw_fw.get("w_rule"), "fusion_weights.w_rule", min_inclusive=0.0, max_inclusive=1.0)
        cfg_w_ml = _require_real_float(raw_fw.get("w_ml"), "fusion_weights.w_ml", min_inclusive=0.0, max_inclusive=1.0)
        if abs((cfg_w_rule + cfg_w_ml) - 1.0) > _WEIGHT_SUM_TOL:
            raise ValueError(f"fusion_weights must sum to 1.0, got {cfg_w_rule + cfg_w_ml}.")

        subject_boost = _require_real_float(config_dict.get("subject_boost"), "subject_boost", min_inclusive=1.0)

        raw_caps = config_dict.get("factor_caps")
        if not isinstance(raw_caps, Mapping):
            raise ValueError("factor_caps must be an object.")
        required_caps = ("severity", "blast_radius", "critical_asset", "spike_boost")
        factor_caps = {
            k: _require_real_float(raw_caps.get(k), f"factor_caps.{k}", min_exclusive=0.0)
            for k in required_caps
        }
        if abs(sum(factor_caps.values()) - 100.0) > _WEIGHT_SUM_TOL:
            raise ValueError(f"factor_caps must sum to 100.0, got {sum(factor_caps.values())}.")

        raw_ctx = config_dict.get("context_bonuses")
        if not isinstance(raw_ctx, Mapping):
            raise ValueError("context_bonuses must be an object.")
        context_bonuses = {
            k: _require_real_float(raw_ctx.get(k), f"context_bonuses.{k}", min_inclusive=0.0)
            for k in ("multi_issue_detected", "emerging_candidate", "conflict_flagged")
        }

        raw_sb = config_dict.get("spike_boosts")
        if not isinstance(raw_sb, Mapping):
            raise ValueError("spike_boosts must be an object.")
        spike_boosts = {
            k: _require_real_float(raw_sb.get(k), f"spike_boosts.{k}", min_inclusive=0.0, max_inclusive=factor_caps["spike_boost"])
            for k in sorted(VALID_SPIKE_LEVELS)
        }

        raw_th = config_dict.get("thresholds")
        if not isinstance(raw_th, Mapping):
            raise ValueError("thresholds must be an object.")
        cfg_thresholds = PriorityThresholds(
            p1_min=float(raw_th["p1_min"]),
            p2_min=float(raw_th["p2_min"]),
            p3_min=float(raw_th["p3_min"]),
            w_rule=cfg_w_rule,
            w_ml=cfg_w_ml,
            config_version=version.strip(),
        )
        active_thresholds = cfg_thresholds if thresholds_override is None else thresholds_override

        cost_matrix = _validate_cost_matrix(config_dict.get("asymmetric_cost_matrix"))

        raw_floors = config_dict.get("hard_floor_policies")
        if not isinstance(raw_floors, Mapping):
            raise ValueError("hard_floor_policies must be an object.")
        floor_keys = (
            "security_breach_floor",
            "outage_plus_enterprise_blast_floor",
            "critical_outage_spike_floor",
            "active_spike_floor",
        )
        hard_floor_policies: dict[str, str] = {}
        for fk in floor_keys:
            fv = raw_floors.get(fk)
            if fv not in PRIORITY_TO_IDX:
                raise ValueError(f"hard_floor_policies.{fk} must be in {PRIORITY_LEVELS}, got {fv!r}")
            hard_floor_policies[fk] = str(fv)

        raw_deesc = config_dict.get("deescalation_guard")
        if not isinstance(raw_deesc, Mapping):
            raise ValueError("deescalation_guard must be an object.")
        deesc_penalty = _require_real_float(
            raw_deesc.get("penalty"), "deescalation_guard.penalty", max_inclusive=0.0
        )
        raw_deesc_pats = raw_deesc.get("patterns")
        if not isinstance(raw_deesc_pats, list) or len(raw_deesc_pats) == 0:
            raise ValueError("deescalation_guard.patterns must be a non-empty list.")
        deesc_guards: list[_CompiledDeescGuard] = []
        seen_guard_ids: set[str] = set()
        for idx, g_entry in enumerate(raw_deesc_pats):
            if not isinstance(g_entry, Mapping):
                raise ValueError(f"deescalation_guard.patterns[{idx}] must be an object.")
            gid = str(g_entry.get("guard_id", "")).strip()
            if not gid or gid in seen_guard_ids:
                raise ValueError(f"Invalid or duplicate guard_id: {gid!r}")
            seen_guard_ids.add(gid)
            gpat = g_entry.get("pattern")
            if not isinstance(gpat, str) or gpat.strip() == "":
                raise ValueError(f"Guard '{gid}' must have non-empty regex pattern.")
            try:
                comp_g = re.compile(gpat, re.IGNORECASE)
            except re.error as exc:
                raise ValueError(f"Invalid regex in guard '{gid}': {exc}") from exc
            deesc_guards.append(
                _CompiledDeescGuard(
                    guard_id=gid,
                    pattern=comp_g,
                    description=str(g_entry.get("description", "")).strip(),
                )
            )

        raw_rules = config_dict.get("rules")
        if not isinstance(raw_rules, list) or len(raw_rules) == 0:
            raise ValueError("'rules' must be a non-empty list.")
        compiled_rules: list[_CompiledPriorityRule] = []
        seen_rule_ids: set[str] = set()
        for idx, entry in enumerate(raw_rules):
            if not isinstance(entry, Mapping):
                raise ValueError(f"Rule at index {idx} must be an object.")
            rid = str(entry.get("rule_id", "")).strip()
            if not rid or rid in seen_rule_ids:
                raise ValueError(f"Invalid or duplicate rule_id: {rid!r}")
            seen_rule_ids.add(rid)
            factor = entry.get("factor")
            if factor not in VALID_RULE_FACTORS:
                raise ValueError(f"Rule '{rid}' invalid factor {factor!r}; expected {sorted(VALID_RULE_FACTORS)}.")
            tag = str(entry.get("tag", "")).strip()
            if not tag:
                raise ValueError(f"Rule '{rid}' must define non-empty 'tag'.")
            weight = _require_real_float(entry.get("weight"), f"rules[{rid}].weight", non_zero=True)
            pat = entry.get("pattern")
            if not isinstance(pat, str) or pat.strip() == "":
                raise ValueError(f"Rule '{rid}' must define non-empty 'pattern'.")
            try:
                comp_pat = re.compile(pat, re.IGNORECASE)
            except re.error as exc:
                raise ValueError(f"Invalid regex in rule '{rid}': {exc}") from exc
            exc_raw = entry.get("exclude_pattern")
            comp_exc: re.Pattern[str] | None = None
            if exc_raw is not None:
                if not isinstance(exc_raw, str) or exc_raw.strip() == "":
                    raise ValueError(f"Rule '{rid}' exclude_pattern must be null or non-empty string.")
                try:
                    comp_exc = re.compile(exc_raw, re.IGNORECASE)
                except re.error as exc:
                    raise ValueError(f"Invalid exclude_pattern in rule '{rid}': {exc}") from exc
            compiled_rules.append(
                _CompiledPriorityRule(
                    rule_id=rid,
                    factor=str(factor),
                    tag=tag,
                    weight=weight,
                    pattern=comp_pat,
                    exclude_pattern=comp_exc,
                    description=str(entry.get("description", "")).strip(),
                )
            )

        self.schema_version: str = PRIORITY_SCHEMA_VERSION
        self.version: str = version.strip()
        self.config_sha256: str = config_sha256
        self.sla_minutes: dict[str, int] = sla_minutes
        self.severity_weights: dict[str, float] = severity_weights
        self.subject_boost: float = subject_boost
        self.factor_caps: dict[str, float] = factor_caps
        self.context_bonuses: dict[str, float] = context_bonuses
        self.spike_boosts: dict[str, float] = spike_boosts
        self.thresholds: PriorityThresholds = active_thresholds
        self.cost_matrix: np.ndarray = cost_matrix
        self.hard_floor_policies: dict[str, str] = hard_floor_policies
        self.deesc_penalty: float = deesc_penalty
        self._deesc_guards: tuple[_CompiledDeescGuard, ...] = tuple(deesc_guards)
        self._rules: tuple[_CompiledPriorityRule, ...] = tuple(compiled_rules)
        self.semantic_scorer: SemanticPriorityScorer | None = semantic_scorer

    def get_config_summary(self) -> dict[str, Any]:
        """Return deterministic rule counts and metadata summary."""
        by_factor = {f: 0 for f in ("severity", "blast_radius", "critical_asset")}
        by_tag: dict[str, int] = {}
        for r in self._rules:
            by_factor[r.factor] += 1
            by_tag[r.tag] = by_tag.get(r.tag, 0) + 1
        return _json_safe(
            {
                "schema_version": self.schema_version,
                "version": self.version,
                "config_sha256": self.config_sha256,
                "total_rules": len(self._rules),
                "deescalation_guards": len(self._deesc_guards),
                "counts_by_factor": by_factor,
                "counts_by_tag": dict(sorted(by_tag.items())),
                "factor_caps": dict(self.factor_caps),
                "thresholds": self.thresholds.to_dict(),
                "sla_minutes": dict(self.sla_minutes),
            }
        )

    def _compute_context_bonus(self, routing_decision: Any) -> float:
        """Compute additive Phase 4 RoutingDecision context bonus."""
        if routing_decision is None:
            return 0.0
        if isinstance(routing_decision, Mapping):
            status = str(routing_decision.get("routing_status", ""))
            is_multi = bool(routing_decision.get("is_multi_issue_detected", False))
            is_novel = bool(routing_decision.get("is_novel", False))
        else:
            status = str(getattr(routing_decision, "routing_status", ""))
            is_multi = bool(getattr(routing_decision, "is_multi_issue_detected", False))
            is_novel = bool(getattr(routing_decision, "is_novel", False))

        bonus = 0.0
        if is_multi or status == "MULTI_ISSUE":
            bonus += self.context_bonuses["multi_issue_detected"]
        if is_novel or status == "EMERGING_CANDIDATE":
            bonus += self.context_bonuses["emerging_candidate"]
        if status == "CONFLICT_FLAGGED":
            bonus += self.context_bonuses["conflict_flagged"]
        return float(bonus)

    def score_email(
        self,
        masked_subject: str | None,
        masked_body: str | None,
        embedding: np.ndarray | None = None,
        routing_decision: Any = None,
        active_spike_level: str = "NONE",
        mode: str = "AUTO",
        apply_hard_floors: bool = True,
    ) -> PriorityAssessment:
        """Assess priority level, score, SLA target, factors, and safe explanation for one masked email."""
        spike_key = str(active_spike_level).strip().upper()
        if spike_key not in VALID_SPIKE_LEVELS:
            raise ValueError(
                f"Invalid active_spike_level {active_spike_level!r}; expected one of {sorted(VALID_SPIKE_LEVELS)}."
            )
        mode_key = str(mode).strip().upper()
        if mode_key not in VALID_SCORING_MODES:
            raise ValueError(
                f"Invalid mode {mode!r}; expected one of {sorted(VALID_SCORING_MODES)}."
            )

        has_ml_inputs = self.semantic_scorer is not None and embedding is not None
        if mode_key == "AUTO":
            active_mode = "HYBRID" if has_ml_inputs else "RULES_ONLY"
        elif mode_key == "ML_ONLY":
            if not has_ml_inputs:
                raise ValueError("mode='ML_ONLY' requires both semantic_scorer and embedding.")
            active_mode = "ML_ONLY"
        elif mode_key == "HYBRID":
            if not has_ml_inputs:
                raise ValueError("mode='HYBRID' requires both semantic_scorer and embedding.")
            active_mode = "HYBRID"
        else:
            active_mode = "RULES_ONLY"

        subj = _coerce_masked_text(masked_subject)
        body = _coerce_masked_text(masked_body)
        combined = f"{subj}\n{body}".strip() if (subj or body) else ""

        matches: list[PriorityFactorMatch] = []
        raw_factor_sums: dict[str, float] = {
            "severity": 0.0,
            "blast_radius": 0.0,
            "critical_asset": 0.0,
        }
        tags_fired: set[str] = set()

        # Check de-escalation guards first (single combined penalty if any guard matches)
        deescalation_active = False
        deesc_amount = 0.0
        if combined != "":
            for guard in self._deesc_guards:
                s_hit = guard.pattern.search(subj) if subj else None
                b_hit = guard.pattern.search(body) if body else None
                if s_hit is None and b_hit is None:
                    continue
                if s_hit is not None and b_hit is not None:
                    m_field = "both"
                    excerpt = _truncate_excerpt(s_hit.group(0))
                elif s_hit is not None:
                    m_field = "subject"
                    excerpt = _truncate_excerpt(s_hit.group(0))
                else:
                    m_field = "body"
                    excerpt = _truncate_excerpt(b_hit.group(0))  # type: ignore[union-attr]
                eff_pen = self.deesc_penalty if not deescalation_active else 0.0
                if not deescalation_active:
                    deescalation_active = True
                    deesc_amount = self.deesc_penalty
                matches.append(
                    PriorityFactorMatch(
                        rule_id=guard.guard_id,
                        factor="deescalation",
                        tag="DEESCALATION_GUARD",
                        base_weight=float(self.deesc_penalty),
                        effective_weight=float(eff_pen),
                        matched_field=m_field,
                        matched_excerpt=excerpt,
                    )
                )

            # Evaluate each priority rule at most once (deduped)
            for rule in self._rules:
                if rule.exclude_pattern is not None and rule.exclude_pattern.search(combined):
                    continue
                s_hit = rule.pattern.search(subj) if subj else None
                b_hit = rule.pattern.search(body) if body else None
                if s_hit is None and b_hit is None:
                    continue
                if s_hit is not None and b_hit is not None:
                    m_field = "both"
                    eff_w = float(rule.weight * self.subject_boost) if rule.weight > 0.0 else float(rule.weight)
                    excerpt = _truncate_excerpt(s_hit.group(0))
                elif s_hit is not None:
                    m_field = "subject"
                    eff_w = float(rule.weight * self.subject_boost) if rule.weight > 0.0 else float(rule.weight)
                    excerpt = _truncate_excerpt(s_hit.group(0))
                else:
                    m_field = "body"
                    eff_w = float(rule.weight)
                    excerpt = _truncate_excerpt(b_hit.group(0))  # type: ignore[union-attr]

                raw_factor_sums[rule.factor] += eff_w
                tags_fired.add(rule.tag)
                matches.append(
                    PriorityFactorMatch(
                        rule_id=rule.rule_id,
                        factor=rule.factor,
                        tag=rule.tag,
                        base_weight=float(rule.weight),
                        effective_weight=eff_w,
                        matched_field=m_field,
                        matched_excerpt=excerpt,
                    )
                )

        capped_sev = float(max(0.0, min(self.factor_caps["severity"], raw_factor_sums["severity"])))
        capped_blast = float(max(0.0, min(self.factor_caps["blast_radius"], raw_factor_sums["blast_radius"])))
        capped_asset = float(max(0.0, min(self.factor_caps["critical_asset"], raw_factor_sums["critical_asset"])))
        spike_boost = float(min(self.factor_caps["spike_boost"], self.spike_boosts[spike_key]))
        context_bonus = float(self._compute_context_bonus(routing_decision))

        rule_subtotal = float(
            min(100.0, max(0.0, capped_sev + capped_blast + capped_asset + spike_boost + deesc_amount))
        )

        ml_probs: dict[str, float] | None = None
        ml_score: float | None = None
        if active_mode in ("HYBRID", "ML_ONLY"):
            assert self.semantic_scorer is not None and embedding is not None
            ml_probs, ml_score = self.semantic_scorer.predict_one(embedding)

        if active_mode == "HYBRID":
            assert ml_score is not None
            final_score = float(
                min(
                    100.0,
                    max(
                        0.0,
                        (self.thresholds.w_rule * rule_subtotal)
                        + (self.thresholds.w_ml * ml_score)
                        + context_bonus,
                    ),
                )
            )
        elif active_mode == "ML_ONLY":
            assert ml_score is not None
            final_score = float(min(100.0, max(0.0, ml_score)))
        else:
            final_score = float(min(100.0, max(0.0, rule_subtotal + context_bonus)))

        priority_level = _score_to_tier(
            final_score,
            self.thresholds.p1_min,
            self.thresholds.p2_min,
            self.thresholds.p3_min,
        )

        hard_floor_applied: str | None = None
        if apply_hard_floors and not deescalation_active:
            floor_candidates: list[tuple[str, str]] = []
            if "SECURITY_BREACH" in tags_fired:
                floor_candidates.append(("security_breach_floor", self.hard_floor_policies["security_breach_floor"]))
            if "TOTAL_OUTAGE" in tags_fired and "ENTERPRISE_BLAST" in tags_fired:
                floor_candidates.append(
                    ("outage_plus_enterprise_blast_floor", self.hard_floor_policies["outage_plus_enterprise_blast_floor"])
                )
            if spike_key == "CRITICAL_OUTAGE":
                floor_candidates.append(
                    ("critical_outage_spike_floor", self.hard_floor_policies["critical_outage_spike_floor"])
                )
            if spike_key == "SPIKE":
                floor_candidates.append(("active_spike_floor", self.hard_floor_policies["active_spike_floor"]))

            if floor_candidates:
                best_policy, best_floor = min(
                    floor_candidates, key=lambda kv: PRIORITY_TO_IDX[kv[1]]
                )
                lifted = _lift_tier(priority_level, best_floor)
                if PRIORITY_TO_IDX[lifted] < PRIORITY_TO_IDX[priority_level]:
                    priority_level = lifted
                    hard_floor_applied = best_policy
                    min_req = _tier_min_score(best_floor, self.thresholds)
                    if final_score < min_req:
                        final_score = float(min_req)

        matches.sort(key=lambda m: (-abs(m.effective_weight), m.rule_id))
        sla_target = int(self.sla_minutes[priority_level])
        factor_breakdown = {
            "severity": round(capped_sev, 4),
            "blast_radius": round(capped_blast, 4),
            "critical_asset": round(capped_asset, 4),
            "spike_boost": round(spike_boost, 4),
            "context_bonus": round(context_bonus if active_mode != "ML_ONLY" else 0.0, 4),
            "deescalation": round(deesc_amount, 4),
        }

        top_drivers = [f"{m.rule_id} ({m.tag})" for m in matches[:3]]
        driver_str = ", ".join(top_drivers) if top_drivers else "no priority rules fired"
        floor_note = (
            f" Hard floor '{hard_floor_applied}' enforced {priority_level}."
            if hard_floor_applied is not None
            else ""
        )
        deesc_note = " De-escalation guard suppressed safety floors." if deescalation_active else ""
        explanation_text = (
            f"Assigned {priority_level} (score={final_score:.1f}/100, mode={active_mode}, SLA={sla_target} min). "
            f"Top drivers: {driver_str}.{floor_note}{deesc_note}"
        )

        return PriorityAssessment(
            priority_level=priority_level,
            priority_score=round(final_score, 4),
            rule_subtotal=round(rule_subtotal, 4),
            ml_severity_score=round(ml_score, 4) if ml_score is not None else None,
            ml_priority_probs=ml_probs,
            scoring_mode=active_mode,
            sla_target_minutes=sla_target,
            factor_breakdown=factor_breakdown,
            hard_floor_applied=hard_floor_applied,
            deescalation_active=deescalation_active,
            matched_rules=tuple(matches),
            explanation_text=explanation_text,
            config_version=self.version,
            config_sha256=self.config_sha256,
        )

    def score_batch(
        self,
        masked_subjects: Sequence[str | None],
        masked_bodies: Sequence[str | None],
        embeddings: np.ndarray | None = None,
        routing_decisions: Sequence[Any] | None = None,
        active_spike_levels: Sequence[str] | None = None,
        mode: str = "AUTO",
        apply_hard_floors: bool = True,
    ) -> list[PriorityAssessment]:
        """Score aligned batches of masked emails with optional embeddings and routing context."""
        n = len(masked_subjects)
        if len(masked_bodies) != n:
            raise ValueError("masked_subjects and masked_bodies length mismatch.")
        if embeddings is not None and len(embeddings) != n:
            raise ValueError("embeddings length mismatch.")
        if routing_decisions is not None and len(routing_decisions) != n:
            raise ValueError("routing_decisions length mismatch.")
        if active_spike_levels is not None and len(active_spike_levels) != n:
            raise ValueError("active_spike_levels length mismatch.")

        results: list[PriorityAssessment] = []
        for i in range(n):
            results.append(
                self.score_email(
                    masked_subjects[i],
                    masked_bodies[i],
                    embedding=None if embeddings is None else embeddings[i],
                    routing_decision=None if routing_decisions is None else routing_decisions[i],
                    active_spike_level="NONE" if active_spike_levels is None else active_spike_levels[i],
                    mode=mode,
                    apply_hard_floors=apply_hard_floors,
                )
            )
        return results
