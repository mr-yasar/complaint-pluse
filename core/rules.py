"""Versioned, Dirichlet-smoothed deterministic rule engine R(d) for masked IT complaints."""

from __future__ import annotations

import hashlib
import json
import math
import numbers
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config.settings import IT_DEPARTMENTS, PROJECT_ROOT
from core.calibration import CLASS_TO_IDX

DEFAULT_RULES_PATH: Path = PROJECT_ROOT / "config" / "rules_v1.json"
RULES_SCHEMA_VERSION: str = "rules_v1"
VALID_RULE_TIERS: frozenset[str] = frozenset({"STRONG", "MODERATE"})
UNIFORM_RULE_SUPPORT: dict[str, float] = {
    d: 1.0 / len(IT_DEPARTMENTS) for d in IT_DEPARTMENTS
}

_MAX_EXCERPT_CHARS: int = 60
_SIMPLEX_TOL: float = 1e-9
_WS_COLLAPSE_RE = re.compile(r"\s+")


def _require_real_float(
    value: Any,
    name: str,
    *,
    min_exclusive: float | None = None,
    min_inclusive: float | None = None,
) -> float:
    """Validate finite non-boolean real scalar parameter."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"Parameter '{name}' must be a real number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"Parameter '{name}' must be finite, got {value!r}")
    if min_exclusive is not None and not (fval > min_exclusive):
        raise ValueError(f"Parameter '{name}' must be > {min_exclusive}, got {fval!r}")
    if min_inclusive is not None and not (fval >= min_inclusive):
        raise ValueError(f"Parameter '{name}' must be >= {min_inclusive}, got {fval!r}")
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
    """Normalize internal whitespace and truncate matched excerpt safely."""
    collapsed = _WS_COLLAPSE_RE.sub(" ", substring).strip()
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[:limit]


@dataclass(frozen=True)
class _CompiledRule:
    """Internal compiled representation of one validated JSON rule."""

    rule_id: str
    department: str
    tier: str
    weight: float
    pattern: re.Pattern[str]
    exclude_pattern: re.Pattern[str] | None
    description: str


@dataclass(frozen=True)
class RuleMatch:
    """Immutable audit record of a single rule firing on a masked email."""

    rule_id: str
    department: str
    tier: str
    base_weight: float
    effective_weight: float
    matched_field: str
    matched_excerpt: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize matched rule details into plain JSON-safe primitives."""
        return {
            "rule_id": str(self.rule_id),
            "department": str(self.department),
            "tier": str(self.tier),
            "base_weight": float(self.base_weight),
            "effective_weight": float(self.effective_weight),
            "matched_field": str(self.matched_field),
            "matched_excerpt": str(self.matched_excerpt),
        }


@dataclass(frozen=True)
class RuleScoreResult:
    """Immutable Dirichlet-smoothed rule support R(d) and multi-issue/conflict metadata."""

    r_scores: dict[str, float]
    raw_weights: dict[str, float]
    total_raw_weight: float
    dominant_dept: str | None
    has_any_match: bool
    has_strong_signal: bool
    strong_depts: tuple[str, ...]
    n_strong_depts: int
    is_multi_dept_rule_conflict: bool
    matched_rules: tuple[RuleMatch, ...]
    rules_version: str
    rules_sha256: str

    def to_audit_dict(self) -> dict[str, Any]:
        """Serialize result into JSON-ready payload for Phase 4/6 audit_logs."""
        return {
            "r_scores": {k: float(v) for k, v in self.r_scores.items()},
            "raw_weights": {k: float(v) for k, v in self.raw_weights.items()},
            "total_raw_weight": float(self.total_raw_weight),
            "dominant_dept": self.dominant_dept,
            "has_any_match": bool(self.has_any_match),
            "has_strong_signal": bool(self.has_strong_signal),
            "strong_depts": list(self.strong_depts),
            "n_strong_depts": int(self.n_strong_depts),
            "is_multi_dept_rule_conflict": bool(self.is_multi_dept_rule_conflict),
            "matched_rules": [m.to_dict() for m in self.matched_rules],
            "rules_version": str(self.rules_version),
            "rules_sha256": str(self.rules_sha256),
        }


class RuleEngine:
    """Deterministic enterprise IT rule evaluator producing Dirichlet-smoothed R(d)."""

    def __init__(self, rules_path: Path | str = DEFAULT_RULES_PATH) -> None:
        path = Path(rules_path)
        if not path.exists():
            raise FileNotFoundError(f"Rules configuration JSON not found: {path}")
        raw_bytes = path.read_bytes()
        rules_sha256 = hashlib.sha256(raw_bytes).hexdigest()
        try:
            config_dict = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid rules JSON in '{path}': {exc}") from exc
        self._init_from_validated_config(config_dict, rules_sha256=rules_sha256)

    @classmethod
    def from_dict(cls, config_dict: Mapping[str, Any]) -> RuleEngine:
        """Build a validated RuleEngine from an in-memory dictionary without disk I/O."""
        if not isinstance(config_dict, Mapping):
            raise ValueError("Rule config must be a mapping/dictionary.")
        canonical_bytes = json.dumps(
            config_dict, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
        rules_sha256 = hashlib.sha256(canonical_bytes).hexdigest()
        instance = cls.__new__(cls)
        instance._init_from_validated_config(config_dict, rules_sha256=rules_sha256)
        return instance

    def _init_from_validated_config(
        self,
        config_dict: Any,
        *,
        rules_sha256: str,
    ) -> None:
        """Validate schema constraints and precompile all rule regexes once."""
        if not isinstance(config_dict, Mapping):
            raise ValueError("Rule configuration root must be a JSON object.")

        schema_version = config_dict.get("schema_version")
        if schema_version != RULES_SCHEMA_VERSION:
            raise ValueError(
                f"Expected schema_version='{RULES_SCHEMA_VERSION}', got {schema_version!r}"
            )

        version = config_dict.get("version")
        if not isinstance(version, str) or version.strip() == "":
            raise ValueError(f"Expected non-empty version string, got {version!r}")

        departments = config_dict.get("departments")
        if not isinstance(departments, (list, tuple)) or list(departments) != list(IT_DEPARTMENTS):
            raise ValueError(
                f"Expected departments={list(IT_DEPARTMENTS)}, got {departments!r}"
            )

        smoothing_epsilon = _require_real_float(
            config_dict.get("smoothing_epsilon"), "smoothing_epsilon", min_exclusive=0.0
        )
        subject_boost = _require_real_float(
            config_dict.get("subject_boost"), "subject_boost", min_inclusive=1.0
        )
        max_dept_raw_weight = _require_real_float(
            config_dict.get("max_dept_raw_weight"), "max_dept_raw_weight", min_exclusive=0.0
        )
        strong_dept_weight_threshold = _require_real_float(
            config_dict.get("strong_dept_weight_threshold"),
            "strong_dept_weight_threshold",
            min_exclusive=0.0,
        )

        raw_rules = config_dict.get("rules")
        if not isinstance(raw_rules, list) or len(raw_rules) == 0:
            raise ValueError("'rules' must be a non-empty list.")

        compiled_rules: list[_CompiledRule] = []
        seen_ids: set[str] = set()

        for idx, entry in enumerate(raw_rules):
            if not isinstance(entry, Mapping):
                raise ValueError(f"Rule at index {idx} must be an object.")

            rule_id = entry.get("rule_id")
            if not isinstance(rule_id, str) or rule_id.strip() == "":
                raise ValueError(f"Rule at index {idx} is missing non-empty 'rule_id'.")
            rule_id = rule_id.strip()
            if rule_id in seen_ids:
                raise ValueError(f"Duplicate rule_id detected: '{rule_id}'.")
            seen_ids.add(rule_id)

            dept = entry.get("department")
            if dept not in IT_DEPARTMENTS:
                raise ValueError(
                    f"Rule '{rule_id}' has invalid department {dept!r}; expected {IT_DEPARTMENTS}."
                )

            tier = entry.get("tier")
            if tier not in VALID_RULE_TIERS:
                raise ValueError(
                    f"Rule '{rule_id}' has invalid tier {tier!r}; expected {sorted(VALID_RULE_TIERS)}."
                )

            weight = _require_real_float(
                entry.get("weight"), f"rules[{rule_id}].weight", min_exclusive=0.0
            )

            raw_pattern = entry.get("pattern")
            if not isinstance(raw_pattern, str) or raw_pattern.strip() == "":
                raise ValueError(f"Rule '{rule_id}' must define a non-empty 'pattern' string.")
            try:
                compiled_pat = re.compile(raw_pattern, re.IGNORECASE)
            except re.error as exc:
                raise ValueError(f"Invalid regex pattern in rule '{rule_id}': {exc}") from exc

            raw_exclude = entry.get("exclude_pattern")
            compiled_exclude: re.Pattern[str] | None = None
            if raw_exclude is not None:
                if not isinstance(raw_exclude, str) or raw_exclude.strip() == "":
                    raise ValueError(
                        f"Rule '{rule_id}' exclude_pattern must be null or a non-empty regex string."
                    )
                try:
                    compiled_exclude = re.compile(raw_exclude, re.IGNORECASE)
                except re.error as exc:
                    raise ValueError(
                        f"Invalid regex exclude_pattern in rule '{rule_id}': {exc}"
                    ) from exc

            desc = entry.get("description", "")
            if desc is None:
                desc = ""
            if not isinstance(desc, str):
                raise ValueError(f"Rule '{rule_id}' description must be a string.")

            compiled_rules.append(
                _CompiledRule(
                    rule_id=rule_id,
                    department=dept,
                    tier=tier,
                    weight=weight,
                    pattern=compiled_pat,
                    exclude_pattern=compiled_exclude,
                    description=desc.strip(),
                )
            )

        self.schema_version: str = RULES_SCHEMA_VERSION
        self.version: str = version.strip()
        self.rules_sha256: str = rules_sha256
        self.smoothing_epsilon: float = smoothing_epsilon
        self.subject_boost: float = subject_boost
        self.max_dept_raw_weight: float = max_dept_raw_weight
        self.strong_dept_weight_threshold: float = strong_dept_weight_threshold
        self._rules: tuple[_CompiledRule, ...] = tuple(compiled_rules)

    def score_email(
        self,
        masked_subject: str | None,
        masked_body: str | None,
    ) -> RuleScoreResult:
        """Score one cleaned + PII-masked email and return Dirichlet-smoothed R(d)."""
        subj = _coerce_masked_text(masked_subject)
        body = _coerce_masked_text(masked_body)
        combined = f"{subj}\n{body}".strip() if (subj or body) else ""

        matches: list[RuleMatch] = []
        uncapped_weights: dict[str, float] = {d: 0.0 for d in IT_DEPARTMENTS}

        if combined != "":
            for rule in self._rules:
                if rule.exclude_pattern is not None and rule.exclude_pattern.search(combined):
                    continue

                subj_hit = rule.pattern.search(subj) if subj else None
                body_hit = rule.pattern.search(body) if body else None
                if subj_hit is None and body_hit is None:
                    continue

                if subj_hit is not None and body_hit is not None:
                    matched_field = "both"
                    effective_weight = float(rule.weight * self.subject_boost)
                    excerpt = _truncate_excerpt(subj_hit.group(0))
                elif subj_hit is not None:
                    matched_field = "subject"
                    effective_weight = float(rule.weight * self.subject_boost)
                    excerpt = _truncate_excerpt(subj_hit.group(0))
                else:
                    matched_field = "body"
                    effective_weight = float(rule.weight)
                    excerpt = _truncate_excerpt(body_hit.group(0))  # type: ignore[union-attr]

                uncapped_weights[rule.department] += effective_weight
                matches.append(
                    RuleMatch(
                        rule_id=rule.rule_id,
                        department=rule.department,
                        tier=rule.tier,
                        base_weight=float(rule.weight),
                        effective_weight=effective_weight,
                        matched_field=matched_field,
                        matched_excerpt=excerpt,
                    )
                )

        raw_weights: dict[str, float] = {
            d: float(min(self.max_dept_raw_weight, uncapped_weights[d])) for d in IT_DEPARTMENTS
        }
        total_raw_weight = float(sum(raw_weights.values()))
        eps = self.smoothing_epsilon
        denom = total_raw_weight + (len(IT_DEPARTMENTS) * eps)

        r_scores: dict[str, float] = {
            d: float((raw_weights[d] + eps) / denom) for d in IT_DEPARTMENTS
        }
        simplex_err = abs(sum(r_scores.values()) - 1.0)
        if simplex_err >= _SIMPLEX_TOL:
            raise RuntimeError(f"Rule scores failed unit-simplex sum check: err={simplex_err}")

        has_any_match = len(matches) > 0
        dominant_dept: str | None = (
            max(IT_DEPARTMENTS, key=lambda d: (raw_weights[d], -CLASS_TO_IDX[d]))
            if total_raw_weight > 0.0
            else None
        )
        strong_depts = tuple(
            d for d in IT_DEPARTMENTS if raw_weights[d] >= self.strong_dept_weight_threshold
        )
        n_strong_depts = len(strong_depts)
        matches.sort(key=lambda m: (-m.effective_weight, m.rule_id))

        return RuleScoreResult(
            r_scores=r_scores,
            raw_weights=raw_weights,
            total_raw_weight=total_raw_weight,
            dominant_dept=dominant_dept,
            has_any_match=has_any_match,
            has_strong_signal=n_strong_depts >= 1,
            strong_depts=strong_depts,
            n_strong_depts=n_strong_depts,
            is_multi_dept_rule_conflict=n_strong_depts >= 2,
            matched_rules=tuple(matches),
            rules_version=self.version,
            rules_sha256=self.rules_sha256,
        )

    def score_batch(
        self,
        masked_subjects: Sequence[str | None],
        masked_bodies: Sequence[str | None],
    ) -> list[RuleScoreResult]:
        """Score aligned sequences of masked subjects and bodies."""
        if len(masked_subjects) != len(masked_bodies):
            raise ValueError(
                f"Length mismatch: len(masked_subjects)={len(masked_subjects)} != "
                f"len(masked_bodies)={len(masked_bodies)}"
            )
        return [
            self.score_email(subj, body) for subj, body in zip(masked_subjects, masked_bodies)
        ]

    def score_matrix(
        self,
        masked_subjects: Sequence[str | None],
        masked_bodies: Sequence[str | None],
    ) -> np.ndarray:
        """Return (N, 3) float64 simplex matrix in canonical IT_DEPARTMENTS column order."""
        results = self.score_batch(masked_subjects, masked_bodies)
        if not results:
            return np.zeros((0, len(IT_DEPARTMENTS)), dtype=np.float64)
        rows = [
            [res.r_scores[d] for d in IT_DEPARTMENTS]
            for res in results
        ]
        return np.asarray(rows, dtype=np.float64)

    def get_rule_catalog_summary(self) -> dict[str, Any]:
        """Return deterministic rule inventory summary for docs, E3/E4 metadata, and UI."""
        by_dept: dict[str, int] = {d: 0 for d in IT_DEPARTMENTS}
        by_tier: dict[str, int] = {t: 0 for t in sorted(VALID_RULE_TIERS)}
        for rule in self._rules:
            by_dept[rule.department] += 1
            by_tier[rule.tier] += 1
        return {
            "schema_version": self.schema_version,
            "version": self.version,
            "rules_sha256": self.rules_sha256,
            "total_rules": len(self._rules),
            "counts_by_department": by_dept,
            "counts_by_tier": by_tier,
            "smoothing_epsilon": float(self.smoothing_epsilon),
            "subject_boost": float(self.subject_boost),
            "max_dept_raw_weight": float(self.max_dept_raw_weight),
            "strong_dept_weight_threshold": float(self.strong_dept_weight_threshold),
        }
