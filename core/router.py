"""Composite Routing Score (CRS) engine and 5-stage sequential routing waterfall."""

from __future__ import annotations

import json
import math
import numbers
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from config.settings import IT_DEPARTMENTS
from core.calibration import CLASS_TO_IDX
from core.classifier import ITDepartmentClassifier
from core.clustering import UNIFORM_DEPT_SUPPORT, ClusterScoreResult, SphericalKMeansClusterer
from core.embedder import MiniLMEmbedder, format_email_for_embedding
from core.rules import RuleEngine, RuleScoreResult

# Exact routing_status CHECK constraint values from schema.sql (complaints table)
STATUS_AUTO_ROUTED: str = "AUTO_ROUTED"
STATUS_MANUAL_REVIEW: str = "HUMAN_REVIEW"
STATUS_EMERGING_CANDIDATE: str = "EMERGING_CANDIDATE"
STATUS_CONFLICT_FLAGGED: str = "CONFLICT_FLAGGED"
STATUS_MULTI_ISSUE: str = "MULTI_ISSUE"

GATE_1_NOVELTY: str = "GATE_1_NOVELTY"
GATE_2_LOW_CONFIDENCE: str = "GATE_2_LOW_CONFIDENCE"
GATE_3_LOW_MARGIN: str = "GATE_3_LOW_MARGIN"
GATE_4_CONFLICT: str = "GATE_4_CONFLICT"
GATE_5_AUTO_ROUTE: str = "GATE_5_AUTO_ROUTE"

_SIMPLEX_SUM_TOL: float = 1e-6
_SIGNAL_SUM_TOL: float = 1e-5
_LOG_THREE: float = math.log(3.0)
_ENTROPY_EPS: float = 1e-15


def _require_bounded_float(
    value: Any,
    name: str,
    low: float,
    high: float,
) -> float:
    """Validate finite non-boolean real scalar inside [low, high]."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"'{name}' must be a real number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"'{name}' must be finite, got {value!r}")
    if fval < low or fval > high:
        raise ValueError(f"'{name}' must lie in [{low}, {high}], got {fval!r}")
    return fval


def _validate_signal_dict(scores: Any, name: str) -> dict[str, float]:
    """Validate 3-department simplex dict with exact IT_DEPARTMENTS keys and unit sum."""
    if not isinstance(scores, Mapping):
        raise ValueError(f"'{name}' must be a mapping, got {type(scores).__name__}")
    expected = set(IT_DEPARTMENTS)
    if set(scores.keys()) != expected:
        raise ValueError(
            f"'{name}' keys must equal {sorted(expected)}, got {sorted(scores.keys())}"
        )
    cleaned: dict[str, float] = {}
    for dept in IT_DEPARTMENTS:
        raw = scores[dept]
        if isinstance(raw, bool) or not isinstance(raw, numbers.Real):
            raise ValueError(f"'{name}[{dept}]' must be a real number, got {raw!r}")
        fval = float(raw)
        if not math.isfinite(fval):
            raise ValueError(f"'{name}[{dept}]' must be finite, got {raw!r}")
        if fval < 0.0:
            raise ValueError(f"'{name}[{dept}]' must be >= 0.0, got {fval!r}")
        cleaned[dept] = fval
    total = sum(cleaned.values())
    if abs(total - 1.0) > _SIGNAL_SUM_TOL:
        raise ValueError(f"'{name}' must sum to 1.0 within {_SIGNAL_SUM_TOL}, got {total:.8f}")
    return cleaned


def _canonical_rank(scores: Mapping[str, float]) -> list[tuple[str, float]]:
    """Sort IT departments deterministically by (-round(score, 12), canonical class index)."""
    return sorted(
        ((dept, float(scores[dept])) for dept in IT_DEPARTMENTS),
        key=lambda item: (-round(item[1], 12), CLASS_TO_IDX[item[0]]),
    )


def _normalized_shannon_entropy(scores: Mapping[str, float]) -> float:
    """Compute normalized Shannon entropy in [0.0, 1.0] across 3 departments."""
    raw = -sum(
        float(v) * math.log(max(float(v), _ENTROPY_EPS)) for v in scores.values()
    ) / _LOG_THREE
    return float(max(0.0, min(1.0, raw)))


@dataclass(frozen=True)
class RoutingConfig:
    """Immutable CRS weights and 5-stage routing gate thresholds."""

    alpha: float = 0.55
    beta: float = 0.25
    gamma: float = 0.20
    tau_nov: float = 0.41
    tau_conf: float = 0.60
    tau_margin: float = 0.15
    tau_multi_margin: float = 0.25
    tau_disagree_override_conf: float = 0.85
    enable_gate1_novelty: bool = True
    enable_gate4_conflict: bool = True
    config_version: str = "crs_router_v1"

    def __post_init__(self) -> None:
        alpha = _require_bounded_float(self.alpha, "alpha", 0.0, 1.0)
        beta = _require_bounded_float(self.beta, "beta", 0.0, 1.0)
        gamma = _require_bounded_float(self.gamma, "gamma", 0.0, 1.0)
        weight_sum = alpha + beta + gamma
        if abs(weight_sum - 1.0) > _SIMPLEX_SUM_TOL:
            raise ValueError(
                f"alpha + beta + gamma must equal 1.0 within {_SIMPLEX_SUM_TOL}, "
                f"got {weight_sum:.9f}"
            )
        tau_nov = _require_bounded_float(self.tau_nov, "tau_nov", -1.0, 1.0)
        tau_conf = _require_bounded_float(self.tau_conf, "tau_conf", 0.0, 1.0)
        tau_margin = _require_bounded_float(self.tau_margin, "tau_margin", 0.0, 1.0)
        tau_multi_margin = _require_bounded_float(
            self.tau_multi_margin, "tau_multi_margin", 0.0, 1.0
        )
        tau_disagree_override_conf = _require_bounded_float(
            self.tau_disagree_override_conf, "tau_disagree_override_conf", 0.0, 1.0
        )
        if not isinstance(self.enable_gate1_novelty, bool):
            raise ValueError(
                f"'enable_gate1_novelty' must be bool, got {self.enable_gate1_novelty!r}"
            )
        if not isinstance(self.enable_gate4_conflict, bool):
            raise ValueError(
                f"'enable_gate4_conflict' must be bool, got {self.enable_gate4_conflict!r}"
            )
        if not isinstance(self.config_version, str) or self.config_version.strip() == "":
            raise ValueError(
                f"'config_version' must be a non-empty string, got {self.config_version!r}"
            )

        object.__setattr__(self, "alpha", alpha)
        object.__setattr__(self, "beta", beta)
        object.__setattr__(self, "gamma", gamma)
        object.__setattr__(self, "tau_nov", tau_nov)
        object.__setattr__(self, "tau_conf", tau_conf)
        object.__setattr__(self, "tau_margin", tau_margin)
        object.__setattr__(self, "tau_multi_margin", tau_multi_margin)
        object.__setattr__(self, "tau_disagree_override_conf", tau_disagree_override_conf)
        object.__setattr__(self, "config_version", self.config_version.strip())

    @classmethod
    def ablation_p_only(
        cls,
        tau_nov: float = 0.41,
        tau_conf: float = 0.60,
        tau_margin: float = 0.15,
        **kwargs: Any,
    ) -> RoutingConfig:
        """Preset routing solely on calibrated classifier posterior P(d)."""
        return cls(
            alpha=1.0,
            beta=0.0,
            gamma=0.0,
            tau_nov=tau_nov,
            tau_conf=tau_conf,
            tau_margin=tau_margin,
            enable_gate4_conflict=kwargs.pop("enable_gate4_conflict", False),
            config_version=kwargs.pop("config_version", "ablation_p_only"),
            **kwargs,
        )

    @classmethod
    def ablation_r_only(
        cls,
        tau_nov: float = 0.41,
        tau_conf: float = 0.60,
        tau_margin: float = 0.15,
        **kwargs: Any,
    ) -> RoutingConfig:
        """Preset routing solely on smoothed deterministic rule support R(d)."""
        return cls(
            alpha=0.0,
            beta=0.0,
            gamma=1.0,
            tau_nov=tau_nov,
            tau_conf=tau_conf,
            tau_margin=tau_margin,
            enable_gate4_conflict=kwargs.pop("enable_gate4_conflict", False),
            config_version=kwargs.pop("config_version", "ablation_r_only"),
            **kwargs,
        )

    @classmethod
    def ablation_p_plus_s(
        cls,
        alpha: float = 0.70,
        beta: float = 0.30,
        tau_nov: float = 0.41,
        tau_conf: float = 0.60,
        tau_margin: float = 0.15,
        **kwargs: Any,
    ) -> RoutingConfig:
        """Preset combining classifier P(d) and cluster prior S(d) (gamma=0)."""
        return cls(
            alpha=alpha,
            beta=beta,
            gamma=0.0,
            tau_nov=tau_nov,
            tau_conf=tau_conf,
            tau_margin=tau_margin,
            config_version=kwargs.pop("config_version", "ablation_p_plus_s"),
            **kwargs,
        )

    @classmethod
    def ablation_p_plus_r(
        cls,
        alpha: float = 0.70,
        gamma: float = 0.30,
        tau_nov: float = 0.41,
        tau_conf: float = 0.60,
        tau_margin: float = 0.15,
        **kwargs: Any,
    ) -> RoutingConfig:
        """Preset combining classifier P(d) and rule support R(d) (beta=0)."""
        return cls(
            alpha=alpha,
            beta=0.0,
            gamma=gamma,
            tau_nov=tau_nov,
            tau_conf=tau_conf,
            tau_margin=tau_margin,
            config_version=kwargs.pop("config_version", "ablation_p_plus_r"),
            **kwargs,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to plain JSON-safe dictionary."""
        return {
            "alpha": float(self.alpha),
            "beta": float(self.beta),
            "gamma": float(self.gamma),
            "tau_nov": float(self.tau_nov),
            "tau_conf": float(self.tau_conf),
            "tau_margin": float(self.tau_margin),
            "tau_multi_margin": float(self.tau_multi_margin),
            "tau_disagree_override_conf": float(self.tau_disagree_override_conf),
            "enable_gate1_novelty": bool(self.enable_gate1_novelty),
            "enable_gate4_conflict": bool(self.enable_gate4_conflict),
            "config_version": str(self.config_version),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RoutingConfig:
        """Construct and validate RoutingConfig from a dictionary."""
        if not isinstance(data, Mapping):
            raise ValueError("RoutingConfig data must be a mapping.")
        return cls(
            alpha=data.get("alpha", 0.55),
            beta=data.get("beta", 0.25),
            gamma=data.get("gamma", 0.20),
            tau_nov=data.get("tau_nov", 0.41),
            tau_conf=data.get("tau_conf", 0.60),
            tau_margin=data.get("tau_margin", 0.15),
            tau_multi_margin=data.get("tau_multi_margin", 0.25),
            tau_disagree_override_conf=data.get("tau_disagree_override_conf", 0.85),
            enable_gate1_novelty=data.get("enable_gate1_novelty", True),
            enable_gate4_conflict=data.get("enable_gate4_conflict", True),
            config_version=data.get("config_version", "crs_router_v1"),
        )

    def save_json(self, path: Path | str) -> Path:
        """Atomically persist RoutingConfig JSON."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        tmp_path.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_path, out_path)
        return out_path

    @classmethod
    def load_json(cls, path: Path | str) -> RoutingConfig:
        """Load and validate RoutingConfig from JSON file."""
        target = Path(path)
        if not target.exists():
            raise FileNotFoundError(f"RoutingConfig JSON not found: {target}")
        data = json.loads(target.read_text(encoding="utf-8"))
        return cls.from_dict(data)


@dataclass(frozen=True)
class RoutingDecision:
    """Immutable routing output, full signal breakdown, and officer audit explanation."""

    routed_dept: str
    runner_up_dept: str
    routing_status: str
    gate_stage: str
    review_reason: str | None
    is_auto_routed: bool
    needs_human_review: bool
    is_novel: bool
    is_multi_issue_detected: bool
    top1_crs: float
    top2_crs: float
    margin: float
    crs_entropy: float
    max_centroid_sim: float
    nearest_cluster_index: int
    assigned_cluster_index: int | None
    nearest_cluster_label: str
    p_scores: dict[str, float]
    s_scores: dict[str, float]
    r_scores: dict[str, float]
    crs_scores: dict[str, float]
    weights: dict[str, float]
    matched_rule_ids: tuple[str, ...]
    rules_sha256: str
    explanation_text: str

    def to_audit_dict(self) -> dict[str, Any]:
        """Serialize complete PII-free decision trace into JSON-safe dictionary."""
        return {
            "routed_dept": str(self.routed_dept),
            "runner_up_dept": str(self.runner_up_dept),
            "routing_status": str(self.routing_status),
            "gate_stage": str(self.gate_stage),
            "review_reason": self.review_reason,
            "is_auto_routed": bool(self.is_auto_routed),
            "needs_human_review": bool(self.needs_human_review),
            "is_novel": bool(self.is_novel),
            "is_multi_issue_detected": bool(self.is_multi_issue_detected),
            "top1_crs": float(self.top1_crs),
            "top2_crs": float(self.top2_crs),
            "margin": float(self.margin),
            "crs_entropy": float(self.crs_entropy),
            "max_centroid_sim": float(self.max_centroid_sim),
            "nearest_cluster_index": int(self.nearest_cluster_index),
            "assigned_cluster_index": (
                None if self.assigned_cluster_index is None else int(self.assigned_cluster_index)
            ),
            "nearest_cluster_label": str(self.nearest_cluster_label),
            "p_scores": {k: float(v) for k, v in self.p_scores.items()},
            "s_scores": {k: float(v) for k, v in self.s_scores.items()},
            "r_scores": {k: float(v) for k, v in self.r_scores.items()},
            "crs_scores": {k: float(v) for k, v in self.crs_scores.items()},
            "weights": {k: float(v) for k, v in self.weights.items()},
            "matched_rule_ids": list(self.matched_rule_ids),
            "rules_sha256": str(self.rules_sha256),
            "explanation_text": str(self.explanation_text),
        }

    def to_explanation_json(self) -> str:
        """Return deterministic canonical JSON string for audit_logs and UI rendering."""
        return json.dumps(self.to_audit_dict(), sort_keys=True, ensure_ascii=True)

    def to_db_complaint_fields(
        self,
        cluster_id_map: Mapping[int, int] | None = None,
    ) -> dict[str, Any]:
        """Map routing outputs onto exact schema.sql `complaints` columns."""
        if self.assigned_cluster_index is None:
            resolved_cluster_id: int | None = None
        elif cluster_id_map is not None:
            resolved_cluster_id = int(cluster_id_map[self.assigned_cluster_index])
        else:
            resolved_cluster_id = int(self.assigned_cluster_index)

        return {
            "cluster_id": resolved_cluster_id,
            "max_centroid_sim": float(self.max_centroid_sim),
            "predicted_dept": str(self.routed_dept),
            "final_dept": str(self.routed_dept) if self.is_auto_routed else None,
            "routing_status": str(self.routing_status),
        }

    def to_db_routing_decision_fields(self) -> dict[str, Any]:
        """Map signal JSON payloads onto exact schema.sql `routing_decisions` columns."""
        return {
            "p_scores_json": json.dumps(self.p_scores, sort_keys=True),
            "s_scores_json": json.dumps(self.s_scores, sort_keys=True),
            "r_scores_json": json.dumps(self.r_scores, sort_keys=True),
            "rule_hits_json": json.dumps(list(self.matched_rule_ids)),
            "crs_scores_json": json.dumps(self.crs_scores, sort_keys=True),
            "triggered_gate": str(self.gate_stage),
            "routing_reason": str(self.explanation_text),
        }


class CompositeRouter:
    """Unified CRS scoring and 5-stage waterfall router for live serving and E3/E4 ablations."""

    def __init__(
        self,
        classifier: ITDepartmentClassifier | None,
        clusterer: SphericalKMeansClusterer | None,
        rule_engine: RuleEngine,
        config: RoutingConfig | None = None,
    ) -> None:
        if classifier is not None and not classifier.is_fitted:
            raise RuntimeError("Provided ITDepartmentClassifier must be fitted before routing.")
        if clusterer is not None and not clusterer.is_fitted:
            raise RuntimeError("Provided SphericalKMeansClusterer must be fitted before routing.")
        if not isinstance(rule_engine, RuleEngine):
            raise ValueError(f"Expected RuleEngine instance, got {type(rule_engine).__name__}")

        self.classifier: ITDepartmentClassifier | None = classifier
        self.clusterer: SphericalKMeansClusterer | None = clusterer
        self.rule_engine: RuleEngine = rule_engine
        self.config: RoutingConfig = RoutingConfig() if config is None else config

    def _build_explanation(
        self,
        *,
        gate_stage: str,
        review_reason: str | None,
        routed_dept: str,
        runner_up_dept: str,
        top1_crs: float,
        margin: float,
        max_sim: float,
        p_scores: Mapping[str, float],
        s_scores: Mapping[str, float],
        r_scores: Mapping[str, float],
        matched_rule_ids: tuple[str, ...],
    ) -> str:
        """Format PII-free 1-sentence justification citing exact scores and triggered gate."""
        p_top = p_scores[routed_dept]
        s_top = s_scores[routed_dept]
        r_top = r_scores[routed_dept]
        rule_tag = (
            f"rules=[{','.join(matched_rule_ids[:4])}]"
            if matched_rule_ids
            else "rules=[none]"
        )
        if gate_stage == GATE_1_NOVELTY:
            return (
                f"Flagged as EMERGING_CANDIDATE ({gate_stage}): max centroid similarity "
                f"{max_sim:.3f} < tau_nov {self.config.tau_nov:.3f}; tentative {routed_dept} "
                f"(CRS={top1_crs:.3f}, P={p_top:.3f}, S={s_top:.3f}, R={r_top:.3f}, {rule_tag})."
            )
        if gate_stage == GATE_5_AUTO_ROUTE:
            return (
                f"Auto-routed to {routed_dept} ({gate_stage}): CRS={top1_crs:.3f} "
                f"(margin={margin:.3f} vs {runner_up_dept}; P={p_top:.3f}, S={s_top:.3f}, "
                f"R={r_top:.3f}, m={max_sim:.3f}, {rule_tag})."
            )
        return (
            f"Queued for HUMAN_REVIEW ({gate_stage}/{review_reason}): suggested {routed_dept} "
            f"(CRS={top1_crs:.3f}, margin={margin:.3f} vs {runner_up_dept}; "
            f"P={p_top:.3f}, S={s_top:.3f}, R={r_top:.3f}, m={max_sim:.3f}, {rule_tag})."
        )

    def _decide_from_components(
        self,
        *,
        p_scores: Mapping[str, float],
        s_scores: Mapping[str, float],
        max_centroid_sim: float,
        nearest_cluster_index: int,
        nearest_cluster_label: str,
        rule_result: RuleScoreResult,
    ) -> RoutingDecision:
        """Execute shared CRS computation and strict 5-stage waterfall on validated signals."""
        p_clean = _validate_signal_dict(p_scores, "p_scores")
        s_clean = _validate_signal_dict(s_scores, "s_scores")
        r_clean = _validate_signal_dict(rule_result.r_scores, "r_scores")

        if isinstance(max_centroid_sim, bool) or not isinstance(max_centroid_sim, numbers.Real):
            raise ValueError(f"max_centroid_sim must be real, got {max_centroid_sim!r}")
        max_sim = float(max_centroid_sim)
        if not math.isfinite(max_sim) or max_sim < -1.0 or max_sim > 1.0:
            raise ValueError(f"max_centroid_sim must be finite in [-1.0, 1.0], got {max_sim!r}")

        cfg = self.config
        is_novel = bool(cfg.enable_gate1_novelty and max_sim < cfg.tau_nov)
        effective_s: dict[str, float] = (
            dict(UNIFORM_DEPT_SUPPORT) if is_novel else dict(s_clean)
        )

        crs_scores: dict[str, float] = {
            dept: float(
                cfg.alpha * p_clean[dept]
                + cfg.beta * effective_s[dept]
                + cfg.gamma * r_clean[dept]
            )
            for dept in IT_DEPARTMENTS
        }
        crs_sum = sum(crs_scores.values())
        if abs(crs_sum - 1.0) >= _SIGNAL_SUM_TOL:
            raise RuntimeError(f"CRS scores failed unit-simplex sum check: sum={crs_sum:.8f}")

        ranked = _canonical_rank(crs_scores)
        top1_dept, top1_crs = ranked[0]
        top2_dept, top2_crs = ranked[1]
        margin = float(max(0.0, top1_crs - top2_crs))
        crs_entropy = _normalized_shannon_entropy(crs_scores)
        p_top1_dept = _canonical_rank(p_clean)[0][0]

        is_multi_issue_detected = False
        review_reason: str | None = None

        # Strict sequential 5-stage routing waterfall: 1 -> 2 -> 3 -> 4 -> 5
        if is_novel:
            routing_status = STATUS_EMERGING_CANDIDATE
            gate_stage = GATE_1_NOVELTY
            review_reason = "NOVEL_OUT_OF_DISTRIBUTION"
            assigned_cluster_index: int | None = None
            is_auto_routed = False
            needs_human_review = True
        elif top1_crs < cfg.tau_conf:
            routing_status = STATUS_MANUAL_REVIEW
            gate_stage = GATE_2_LOW_CONFIDENCE
            review_reason = "LOW_CONFIDENCE"
            assigned_cluster_index = int(nearest_cluster_index)
            is_auto_routed = False
            needs_human_review = True
        elif margin < cfg.tau_margin:
            routing_status = STATUS_MANUAL_REVIEW
            gate_stage = GATE_3_LOW_MARGIN
            review_reason = "LOW_MARGIN"
            assigned_cluster_index = int(nearest_cluster_index)
            is_auto_routed = False
            needs_human_review = True
        elif cfg.enable_gate4_conflict and rule_result.is_multi_dept_rule_conflict and margin < cfg.tau_multi_margin:
            routing_status = STATUS_MANUAL_REVIEW
            gate_stage = GATE_4_CONFLICT
            review_reason = "MULTI_ISSUE_CONFLICT"
            is_multi_issue_detected = True
            assigned_cluster_index = int(nearest_cluster_index)
            is_auto_routed = False
            needs_human_review = True
        elif (
            cfg.enable_gate4_conflict
            and rule_result.has_strong_signal
            and rule_result.dominant_dept is not None
            and p_top1_dept != rule_result.dominant_dept
            and top1_crs < cfg.tau_disagree_override_conf
        ):
            routing_status = STATUS_MANUAL_REVIEW
            gate_stage = GATE_4_CONFLICT
            review_reason = "SIGNAL_DISAGREEMENT"
            is_multi_issue_detected = bool(
                rule_result.is_multi_dept_rule_conflict
                or p_clean[rule_result.dominant_dept] >= 0.25
            )
            assigned_cluster_index = int(nearest_cluster_index)
            is_auto_routed = False
            needs_human_review = True
        else:
            routing_status = STATUS_AUTO_ROUTED
            gate_stage = GATE_5_AUTO_ROUTE
            review_reason = None
            assigned_cluster_index = int(nearest_cluster_index)
            is_auto_routed = True
            needs_human_review = False

        matched_rule_ids = tuple(m.rule_id for m in rule_result.matched_rules)
        explanation_text = self._build_explanation(
            gate_stage=gate_stage,
            review_reason=review_reason,
            routed_dept=top1_dept,
            runner_up_dept=top2_dept,
            top1_crs=top1_crs,
            margin=margin,
            max_sim=max_sim,
            p_scores=p_clean,
            s_scores=effective_s,
            r_scores=r_clean,
            matched_rule_ids=matched_rule_ids,
        )

        return RoutingDecision(
            routed_dept=top1_dept,
            runner_up_dept=top2_dept,
            routing_status=routing_status,
            gate_stage=gate_stage,
            review_reason=review_reason,
            is_auto_routed=is_auto_routed,
            needs_human_review=needs_human_review,
            is_novel=is_novel,
            is_multi_issue_detected=is_multi_issue_detected,
            top1_crs=float(top1_crs),
            top2_crs=float(top2_crs),
            margin=margin,
            crs_entropy=crs_entropy,
            max_centroid_sim=max_sim,
            nearest_cluster_index=int(nearest_cluster_index),
            assigned_cluster_index=assigned_cluster_index,
            nearest_cluster_label=str(nearest_cluster_label),
            p_scores=dict(p_clean),
            s_scores=dict(effective_s),
            r_scores=dict(r_clean),
            crs_scores=dict(crs_scores),
            weights={
                "alpha": float(cfg.alpha),
                "beta": float(cfg.beta),
                "gamma": float(cfg.gamma),
            },
            matched_rule_ids=matched_rule_ids,
            rules_sha256=str(rule_result.rules_sha256),
            explanation_text=explanation_text,
        )

    def route_from_signals(
        self,
        p_scores: Mapping[str, float],
        cluster_result: ClusterScoreResult,
        rule_result: RuleScoreResult,
    ) -> RoutingDecision:
        """Route one email from precomputed classifier, cluster, and rule signals."""
        return self._decide_from_components(
            p_scores=p_scores,
            s_scores=cluster_result.s_scores,
            max_centroid_sim=cluster_result.max_centroid_sim,
            nearest_cluster_index=cluster_result.cluster_index,
            nearest_cluster_label=cluster_result.cluster_label,
            rule_result=rule_result,
        )

    def route_vector(
        self,
        vec: np.ndarray,
        masked_subject: str | None,
        masked_body: str | None,
    ) -> RoutingDecision:
        """Route one pre-embedded unit vector paired with masked subject and body."""
        if self.classifier is None:
            raise RuntimeError("CompositeRouter requires a fitted classifier for route_vector.")
        if self.clusterer is None:
            raise RuntimeError("CompositeRouter requires a fitted clusterer for route_vector.")

        p_scores = self.classifier.predict_proba_dict(vec)
        tau_arg = self.config.tau_nov if self.config.enable_gate1_novelty else None
        cluster_res = self.clusterer.score_vector(vec, tau_nov=tau_arg)
        rule_res = self.rule_engine.score_email(masked_subject, masked_body)
        return self.route_from_signals(p_scores, cluster_res, rule_res)

    def route_email_text(
        self,
        masked_subject: str | None,
        masked_body: str | None,
        embedder: MiniLMEmbedder | None = None,
    ) -> RoutingDecision:
        """Encode masked email text with CPU MiniLM and run full composite routing."""
        if self.classifier is None or self.clusterer is None:
            raise RuntimeError(
                "CompositeRouter requires fitted classifier and clusterer for route_email_text."
            )
        active_embedder = (
            embedder
            if embedder is not None
            else (self.classifier.embedder if self.classifier.embedder is not None else MiniLMEmbedder())
        )
        formatted = format_email_for_embedding(masked_subject, masked_body)
        vec = active_embedder.encode([formatted])[0]
        return self.route_vector(vec, masked_subject, masked_body)

    def route_batch_from_matrices(
        self,
        P_mat: np.ndarray,
        S_mat: np.ndarray,
        R_mat: np.ndarray,
        max_sims: Sequence[float] | np.ndarray,
        cluster_indices: Sequence[int] | np.ndarray,
        rule_results: Sequence[RuleScoreResult],
        cluster_labels: Sequence[str] | None = None,
    ) -> list[RoutingDecision]:
        """Batch-route aligned signal matrices using identical single-item decision logic."""
        P = np.asarray(P_mat, dtype=np.float64)
        S = np.asarray(S_mat, dtype=np.float64)
        R = np.asarray(R_mat, dtype=np.float64)
        sims = np.asarray(max_sims, dtype=np.float64)
        c_idxs = np.asarray(cluster_indices)

        n_rows = P.shape[0] if P.ndim == 2 else -1
        if P.ndim != 2 or P.shape[1] != len(IT_DEPARTMENTS):
            raise ValueError(f"P_mat must have shape (N, 3), got {P.shape}")
        if S.shape != (n_rows, len(IT_DEPARTMENTS)):
            raise ValueError(f"S_mat must match P_mat shape {(n_rows, 3)}, got {S.shape}")
        if R.shape != (n_rows, len(IT_DEPARTMENTS)):
            raise ValueError(f"R_mat must match P_mat shape {(n_rows, 3)}, got {R.shape}")
        if sims.ndim != 1 or len(sims) != n_rows:
            raise ValueError(f"max_sims must have shape ({n_rows},), got {sims.shape}")
        if c_idxs.ndim != 1 or len(c_idxs) != n_rows:
            raise ValueError(f"cluster_indices must have shape ({n_rows},), got {c_idxs.shape}")
        if len(rule_results) != n_rows:
            raise ValueError(
                f"rule_results length {len(rule_results)} != expected {n_rows}"
            )
        if cluster_labels is not None and len(cluster_labels) != n_rows:
            raise ValueError(
                f"cluster_labels length {len(cluster_labels)} != expected {n_rows}"
            )

        decisions: list[RoutingDecision] = []
        for idx in range(n_rows):
            p_dict = {d: float(P[idx, j]) for j, d in enumerate(IT_DEPARTMENTS)}
            s_dict = {d: float(S[idx, j]) for j, d in enumerate(IT_DEPARTMENTS)}
            c_idx = int(c_idxs[idx])
            if cluster_labels is not None:
                c_label = str(cluster_labels[idx])
            elif self.clusterer is not None and 0 <= c_idx < len(self.clusterer.cluster_metadata_):
                c_label = self.clusterer.cluster_metadata_[c_idx].label_name
            else:
                c_label = f"cluster_{c_idx}"

            decisions.append(
                self._decide_from_components(
                    p_scores=p_dict,
                    s_scores=s_dict,
                    max_centroid_sim=float(sims[idx]),
                    nearest_cluster_index=c_idx,
                    nearest_cluster_label=c_label,
                    rule_result=rule_results[idx],
                )
            )
        return decisions
