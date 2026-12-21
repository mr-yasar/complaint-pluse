"""Risk-coverage analysis, CRS simplex weight tuning, SLA gate optimization, and statistical tests."""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from sklearn.metrics import f1_score

from config.settings import IT_DEPARTMENTS
from core.calibration import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    compute_multiclass_brier,
    compute_top1_ece,
    encode_it_labels,
    validate_proba_matrix,
)
from core.clustering import UNIFORM_DEPT_SUPPORT
from core.router import (
    GATE_1_NOVELTY,
    GATE_2_LOW_CONFIDENCE,
    GATE_3_LOW_MARGIN,
    GATE_4_CONFLICT,
    GATE_5_AUTO_ROUTE,
    STATUS_AUTO_ROUTED,
    STATUS_CONFLICT_FLAGGED,
    STATUS_EMERGING_CANDIDATE,
    STATUS_MANUAL_REVIEW,
    STATUS_MULTI_ISSUE,
    CompositeRouter,
    RoutingConfig,
    RoutingDecision,
)
from core.rules import RuleEngine, RuleScoreResult
from core.seeds import DEFAULT_SEED

DEFAULT_COVERAGE_TARGETS: tuple[float, ...] = (
    0.60,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
    0.95,
    1.00,
)
DEFAULT_RISK_ACCURACY_TARGETS: tuple[float, ...] = (0.92, 0.95, 0.97, 0.98)
VALID_CONFIDENCE_KEYS: frozenset[str] = frozenset({"top1_crs", "margin", "neg_entropy"})
VALID_BOOTSTRAP_METRICS: frozenset[str] = frozenset(
    {"macro_f1", "accuracy", "aurc", "e_aurc", "brier", "log_loss", "eoc_per_1000"}
)

DEFAULT_TAU_CONF_GRID: tuple[float, ...] = (
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
    0.85,
)
DEFAULT_TAU_MARGIN_GRID: tuple[float, ...] = (
    0.05,
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
    0.35,
)

ALL_GATE_STAGES: tuple[str, ...] = (
    GATE_1_NOVELTY,
    GATE_2_LOW_CONFIDENCE,
    GATE_3_LOW_MARGIN,
    GATE_4_CONFLICT,
    GATE_5_AUTO_ROUTE,
)
ALL_ROUTING_STATUSES: tuple[str, ...] = (
    STATUS_AUTO_ROUTED,
    STATUS_MANUAL_REVIEW,
    STATUS_CONFLICT_FLAGGED,
    STATUS_MULTI_ISSUE,
    STATUS_EMERGING_CANDIDATE,
)

_OKABE_ITO_COLORS: tuple[str, ...] = (
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#56B4E9",
)
_LINE_STYLES: tuple[str, ...] = ("-", "--", "-.", ":", "-", "--")


def _validate_binary_sequence(values: Sequence[int | bool], name: str) -> np.ndarray:
    """Validate non-empty 1D sequence containing strictly binary {0, 1} or bool values."""
    items = list(values)
    if len(items) == 0:
        raise ValueError(f"'{name}' cannot be empty")
    parsed: list[int] = []
    for item in items:
        if isinstance(item, (bool, np.bool_)):
            parsed.append(1 if bool(item) else 0)
        elif isinstance(item, (int, np.integer)):
            ival = int(item)
            if ival not in (0, 1):
                raise ValueError(f"'{name}' must contain only 0/1 or bool, got {item!r}")
            parsed.append(ival)
        else:
            raise ValueError(f"'{name}' must contain only 0/1 or bool, got {item!r}")
    return np.asarray(parsed, dtype=np.int64)


def _validate_finite_float_array(values: Sequence[float] | np.ndarray, name: str) -> np.ndarray:
    """Validate non-empty 1D array of finite non-boolean numeric floats."""
    if isinstance(values, np.ndarray) and values.dtype == bool:
        raise ValueError(f"'{name}' must be numeric floats, not bool array")
    raw = list(values) if not isinstance(values, np.ndarray) else values.tolist()
    if len(raw) == 0:
        raise ValueError(f"'{name}' cannot be empty")
    if isinstance(values, np.ndarray) and values.ndim != 1:
        raise ValueError(f"'{name}' must be 1D, got shape {values.shape}")
    out: list[float] = []
    for item in raw:
        if isinstance(item, (bool, np.bool_)) or not isinstance(item, (numbers.Real, np.number)):
            raise ValueError(f"'{name}' must contain real numbers, got {item!r}")
        fval = float(item)
        if not math.isfinite(fval):
            raise ValueError(f"'{name}' contains non-finite value {item!r}")
        out.append(fval)
    return np.asarray(out, dtype=np.float64)


def _validate_equal_lengths(expected_n: int, **named_seqs: Sequence[Any] | np.ndarray) -> None:
    """Ensure every named sequence matches expected_n."""
    for name, seq in named_seqs.items():
        if len(seq) != expected_n:
            raise ValueError(
                f"Length mismatch for '{name}': got {len(seq)}, expected {expected_n}"
            )


def _fast_macro_f1(y_true_idx: np.ndarray, y_pred_idx: np.ndarray, n_classes: int = 3) -> float:
    """Exact vectorized 3-class Macro-F1 using bincount (zero_division=0)."""
    f1s: list[float] = []
    for c in range(n_classes):
        tp = float(np.sum((y_true_idx == c) & (y_pred_idx == c)))
        fp = float(np.sum((y_true_idx != c) & (y_pred_idx == c)))
        fn = float(np.sum((y_true_idx == c) & (y_pred_idx != c)))
        denom = (2.0 * tp) + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0.0 else 0.0)
    return float(sum(f1s) / n_classes)


def _tie_invariant_risk_arrays(
    correct_arr: np.ndarray,
    conf_arr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    """Compute exact tie-order-invariant risks, oracle risks, AURC, oracle AURC, and E-AURC."""
    n = len(correct_arr)
    conf_rounded = np.round(conf_arr, 12)
    order = np.argsort(-conf_rounded, kind="mergesort")
    sorted_conf = conf_rounded[order]
    errs = (1.0 - correct_arr[order].astype(np.float64)).copy()

    # Replace each tied confidence block with its mean error rate for permutation invariance
    start = 0
    while start < n:
        end = start + 1
        while end < n and sorted_conf[end] == sorted_conf[start]:
            end += 1
        if end - start > 1:
            errs[start:end] = float(np.mean(errs[start:end]))
        start = end

    ks = np.arange(1, n + 1, dtype=np.float64)
    coverages = ks / float(n)
    risks = np.cumsum(errs) / ks

    n_ok = int(np.sum(correct_arr))
    oracle_risks = np.maximum(0.0, ks - float(n_ok)) / ks

    aurc = float(np.mean(risks))
    oracle_aurc = float(np.mean(oracle_risks))
    diff = aurc - oracle_aurc
    if diff < -1e-12:
        raise RuntimeError(f"Numerical invariant violated: aurc ({aurc}) < oracle_aurc ({oracle_aurc})")
    e_aurc = float(max(0.0, diff))
    return coverages, risks, oracle_risks, aurc, oracle_aurc, e_aurc


def _mark_pareto_frontier(macro_f1s: Sequence[float], aurcs: Sequence[float]) -> list[bool]:
    """Identify non-dominated points maximizing Macro-F1 and minimizing AURC."""
    n = len(macro_f1s)
    pareto = [True] * n
    for i in range(n):
        fi = macro_f1s[i]
        ai = aurcs[i]
        for j in range(n):
            if i == j:
                continue
            fj = macro_f1s[j]
            aj = aurcs[j]
            at_least_as_good = (fj >= fi - 1e-12) and (aj <= ai + 1e-12)
            strictly_better = (fj > fi + 1e-12) or (aj < ai - 1e-12)
            if at_least_as_good and strictly_better:
                pareto[i] = False
                break
    return pareto


def extract_confidence_scores(
    decisions: Sequence[RoutingDecision],
    confidence_key: str = "top1_crs",
) -> np.ndarray:
    """Extract aligned confidence ranking vector from RoutingDecision sequence."""
    if confidence_key not in VALID_CONFIDENCE_KEYS:
        raise ValueError(
            f"Unsupported confidence_key '{confidence_key}'; expected {sorted(VALID_CONFIDENCE_KEYS)}"
        )
    if len(decisions) == 0:
        raise ValueError("decisions sequence cannot be empty")

    if confidence_key == "top1_crs":
        vals = [float(d.top1_crs) for d in decisions]
    elif confidence_key == "margin":
        vals = [float(d.margin) for d in decisions]
    else:
        vals = [float(max(0.0, min(1.0, 1.0 - d.crs_entropy))) for d in decisions]
    return np.asarray(vals, dtype=np.float64)


def generate_simplex_grid(
    step: float = 0.05,
    min_weights: tuple[float, float, float] = (0.0, 0.0, 0.0),
    max_weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
    fixed_alpha: float | None = None,
    fixed_beta: float | None = None,
    fixed_gamma: float | None = None,
) -> list[tuple[float, float, float]]:
    """Generate exact integer-indexed (alpha, beta, gamma) simplex grid points."""
    if isinstance(step, bool) or not isinstance(step, numbers.Real) or not math.isfinite(float(step)):
        raise ValueError(f"step must be a finite real number in (0, 1], got {step!r}")
    step_f = float(step)
    if step_f <= 0.0 or step_f > 1.0:
        raise ValueError(f"step must lie in (0.0, 1.0], got {step_f!r}")
    n = int(round(1.0 / step_f))
    if n < 1 or abs((n * step_f) - 1.0) > 1e-9:
        raise ValueError(f"step={step_f!r} must evenly divide 1.0 (got n={n}, n*step={n*step_f})")

    if len(min_weights) != 3:
        raise ValueError(f"min_weights must have length 3, got {len(min_weights)}")
    if len(max_weights) != 3:
        raise ValueError(f"max_weights must have length 3, got {len(max_weights)}")
    mins: list[float] = []
    maxs: list[float] = []
    for idx, (w_min, w_max) in enumerate(zip(min_weights, max_weights)):
        if isinstance(w_min, bool) or not isinstance(w_min, numbers.Real) or not math.isfinite(float(w_min)):
            raise ValueError(f"min_weights[{idx}] must be finite real, got {w_min!r}")
        if isinstance(w_max, bool) or not isinstance(w_max, numbers.Real) or not math.isfinite(float(w_max)):
            raise ValueError(f"max_weights[{idx}] must be finite real, got {w_max!r}")
        lf, uf = float(w_min), float(w_max)
        if lf < 0.0 or lf > 1.0:
            raise ValueError(f"min_weights[{idx}] must be in [0.0, 1.0], got {lf!r}")
        if uf < 0.0 or uf > 1.0:
            raise ValueError(f"max_weights[{idx}] must be in [0.0, 1.0], got {uf!r}")
        if lf > uf + 1e-9:
            raise ValueError(f"min_weights[{idx}] ({lf}) > max_weights[{idx}] ({uf})")
        mins.append(lf)
        maxs.append(uf)
    if sum(mins) > 1.0 + 1e-9:
        raise ValueError(f"sum(min_weights) must be <= 1.0, got {sum(mins)}")
    if sum(maxs) < 1.0 - 1e-9:
        raise ValueError(f"sum(max_weights) must be >= 1.0, got {sum(maxs)}")

    for name, fixed in (
        ("fixed_alpha", fixed_alpha),
        ("fixed_beta", fixed_beta),
        ("fixed_gamma", fixed_gamma),
    ):
        if fixed is not None:
            if isinstance(fixed, bool) or not isinstance(fixed, numbers.Real) or not math.isfinite(float(fixed)):
                raise ValueError(f"{name} must be finite real or None, got {fixed!r}")
            if float(fixed) < 0.0 or float(fixed) > 1.0:
                raise ValueError(f"{name} must lie in [0.0, 1.0], got {fixed!r}")

    points: list[tuple[float, float, float]] = []
    for i in range(n + 1):
        for j in range(n + 1 - i):
            k = n - i - j
            a = round(i / n, 6)
            b = round(j / n, 6)
            g = round(1.0 - a - b, 6)
            if g == -0.0:
                g = 0.0
            if g < -1e-9:
                g = round(k / n, 6)
            if a < mins[0] - 1e-9 or b < mins[1] - 1e-9 or g < mins[2] - 1e-9:
                continue
            if a > maxs[0] + 1e-9 or b > maxs[1] + 1e-9 or g > maxs[2] + 1e-9:
                continue
            if fixed_alpha is not None and abs(a - float(fixed_alpha)) > 1e-9:
                continue
            if fixed_beta is not None and abs(b - float(fixed_beta)) > 1e-9:
                continue
            if fixed_gamma is not None and abs(g - float(fixed_gamma)) > 1e-9:
                continue
            points.append((a, b, g))

    if not points:
        raise ValueError("Simplex grid constraints yielded 0 feasible (alpha, beta, gamma) points.")
    return points


@dataclass(frozen=True)
class OperationalCostSpec:
    """Enterprise triage cost model for Expected Operational Cost (EOC) per 1,000 tickets."""

    cost_correct_auto: float = 0.0
    cost_human_review: float = 1.0
    cost_wrong_auto_known: float = 10.0
    cost_unseen_auto_leak: float = 15.0

    def __post_init__(self) -> None:
        fields = (
            ("cost_correct_auto", self.cost_correct_auto),
            ("cost_human_review", self.cost_human_review),
            ("cost_wrong_auto_known", self.cost_wrong_auto_known),
            ("cost_unseen_auto_leak", self.cost_unseen_auto_leak),
        )
        cleaned: dict[str, float] = {}
        for name, val in fields:
            if isinstance(val, bool) or not isinstance(val, numbers.Real) or not math.isfinite(float(val)):
                raise ValueError(f"{name} must be a finite real number, got {val!r}")
            fv = float(val)
            if fv < 0.0:
                raise ValueError(f"{name} must be >= 0.0, got {fv!r}")
            cleaned[name] = fv
        if cleaned["cost_wrong_auto_known"] < cleaned["cost_human_review"]:
            raise ValueError("cost_wrong_auto_known must be >= cost_human_review")
        if cleaned["cost_unseen_auto_leak"] < cleaned["cost_human_review"]:
            raise ValueError("cost_unseen_auto_leak must be >= cost_human_review")
        for name, fv in cleaned.items():
            object.__setattr__(self, name, fv)

    def to_dict(self) -> dict[str, float]:
        """Serialize cost spec to plain JSON-safe dictionary."""
        return {
            "cost_correct_auto": float(self.cost_correct_auto),
            "cost_human_review": float(self.cost_human_review),
            "cost_wrong_auto_known": float(self.cost_wrong_auto_known),
            "cost_unseen_auto_leak": float(self.cost_unseen_auto_leak),
        }


def clopper_pearson_risk_bounds(
    n_errors: int,
    n_total: int,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Exact two-sided (1 - alpha) Clopper-Pearson binomial confidence interval for error rate."""
    if isinstance(n_errors, (bool, np.bool_)) or not isinstance(n_errors, (int, np.integer)):
        raise ValueError(f"n_errors must be an integer, got {n_errors!r}")
    if isinstance(n_total, (bool, np.bool_)) or not isinstance(n_total, (int, np.integer)):
        raise ValueError(f"n_total must be an integer, got {n_total!r}")
    if isinstance(alpha, (bool, np.bool_)) or not isinstance(alpha, numbers.Real) or not math.isfinite(float(alpha)):
        raise ValueError(f"alpha must be finite real in (0, 1), got {alpha!r}")

    k = int(n_errors)
    n = int(n_total)
    a = float(alpha)
    if n < 1:
        raise ValueError(f"n_total must be >= 1, got {n}")
    if k < 0 or k > n:
        raise ValueError(f"n_errors ({k}) must satisfy 0 <= n_errors <= n_total ({n})")
    if a <= 0.0 or a >= 1.0:
        raise ValueError(f"alpha must lie strictly in (0.0, 1.0), got {a}")

    half_a = a / 2.0
    if k == 0:
        lower = 0.0
    else:
        lower = float(scipy_stats.beta.ppf(half_a, k, n - k + 1))

    if k == n:
        upper = 1.0
    elif k == 0:
        upper = float(1.0 - (half_a ** (1.0 / n)))
    else:
        upper = float(scipy_stats.beta.ppf(1.0 - half_a, k + 1, n - k))

    if k == n and lower == 0.0:
        lower = float(half_a ** (1.0 / n))
    return (float(max(0.0, min(1.0, lower))), float(max(0.0, min(1.0, upper))))


def compute_crs_calibration_suite(
    y_true_depts: Sequence[str],
    crs_matrix: np.ndarray,
    n_bins_fixed: int = 10,
    n_bins_adaptive: int = 15,
) -> dict[str, Any]:
    """Compute Brier, BSS, Log-Loss, fixed ECE/MCE, and equal-mass adaptive ECE on CRS simplex."""
    if isinstance(n_bins_fixed, bool) or not isinstance(n_bins_fixed, numbers.Integral) or int(n_bins_fixed) < 2:
        raise ValueError(f"n_bins_fixed must be an integer >= 2, got {n_bins_fixed!r}")
    if isinstance(n_bins_adaptive, bool) or not isinstance(n_bins_adaptive, numbers.Integral) or int(n_bins_adaptive) < 2:
        raise ValueError(f"n_bins_adaptive must be an integer >= 2, got {n_bins_adaptive!r}")

    y_idx = encode_it_labels(y_true_depts)
    n = len(y_idx)
    P = validate_proba_matrix(crs_matrix, n, 3)

    brier = compute_multiclass_brier(y_idx, P)
    # Climatology baseline using empirical class priors
    priors = np.bincount(y_idx, minlength=3).astype(np.float64) / float(n)
    brier_clim = float(np.sum(priors * (1.0 - priors)))
    bss: float | None = float(1.0 - (brier / brier_clim)) if brier_clim > 1e-12 else None

    p_true = np.clip(P[np.arange(n), y_idx], 1e-15, 1.0)
    log_loss_val = float(-np.mean(np.log(p_true)))

    ece_fixed, mce_fixed, _ = compute_top1_ece(y_idx, P, n_bins=int(n_bins_fixed))

    # Canonical tie-break matching CompositeRouter
    pred_idx = np.argmax(np.round(P, 12), axis=1).astype(np.int64)
    conf = np.max(P, axis=1).astype(np.float64)
    correct = (pred_idx == y_idx).astype(np.float64)

    order = np.argsort(conf, kind="mergesort")
    n_adapt = min(int(n_bins_adaptive), n)
    chunks = np.array_split(order, n_adapt)
    ece_adaptive = 0.0
    for chunk in chunks:
        if len(chunk) == 0:
            continue
        ece_adaptive += (len(chunk) / float(n)) * abs(float(np.mean(conf[chunk])) - float(np.mean(correct[chunk])))

    acc = float(np.mean(correct))
    mean_conf = float(np.mean(conf))
    return {
        "n_samples": int(n),
        "brier_score": float(brier),
        "brier_climatology": float(brier_clim),
        "brier_skill_score": bss,
        "log_loss": float(log_loss_val),
        "ece_fixed_10": float(ece_fixed),
        "mce_fixed_10": float(mce_fixed),
        "ece_adaptive_15": float(ece_adaptive),
        "n_bins_fixed": int(n_bins_fixed),
        "n_bins_adaptive": int(n_bins_adaptive),
        "accuracy": float(acc),
        "mean_top1_confidence": float(mean_conf),
        "overconfidence_gap": float(mean_conf - acc),
    }


def _compute_cost_from_arrays(
    correct_arr: np.ndarray,
    auto_mask: np.ndarray,
    unseen_mask: np.ndarray,
    spec: OperationalCostSpec,
) -> dict[str, Any]:
    """Compute exact EOC per 1,000 tickets and savings vs manual & blind-auto baselines."""
    n = len(correct_arr)
    n_human = int(np.sum(~auto_mask))
    n_unseen_leak = int(np.sum(auto_mask & unseen_mask))
    n_correct_auto = int(np.sum(auto_mask & (~unseen_mask) & (correct_arr == 1)))
    n_wrong_auto_known = int(np.sum(auto_mask & (~unseen_mask) & (correct_arr == 0)))

    total_cost = (
        n_correct_auto * spec.cost_correct_auto
        + n_human * spec.cost_human_review
        + n_wrong_auto_known * spec.cost_wrong_auto_known
        + n_unseen_leak * spec.cost_unseen_auto_leak
    )
    eoc_per_1000 = float(1000.0 * total_cost / n)
    all_manual_eoc = float(1000.0 * spec.cost_human_review)

    blind_total = (
        int(np.sum(unseen_mask)) * spec.cost_unseen_auto_leak
        + int(np.sum((~unseen_mask) & (correct_arr == 1))) * spec.cost_correct_auto
        + int(np.sum((~unseen_mask) & (correct_arr == 0))) * spec.cost_wrong_auto_known
    )
    blind_auto_eoc = float(1000.0 * blind_total / n)

    sav_manual: float | None = (
        float(100.0 * (all_manual_eoc - eoc_per_1000) / all_manual_eoc)
        if all_manual_eoc > 1e-12
        else None
    )
    sav_blind: float | None = (
        float(100.0 * (blind_auto_eoc - eoc_per_1000) / blind_auto_eoc)
        if blind_auto_eoc > 1e-12
        else None
    )
    return {
        "n_total": int(n),
        "total_cost": float(total_cost),
        "eoc_per_1000": eoc_per_1000,
        "all_manual_eoc_per_1000": all_manual_eoc,
        "blind_auto_eoc_per_1000": blind_auto_eoc,
        "savings_vs_manual_pct": sav_manual,
        "savings_vs_blind_auto_pct": sav_blind,
        "n_correct_auto": n_correct_auto,
        "n_wrong_auto_known": n_wrong_auto_known,
        "n_unseen_leak": n_unseen_leak,
        "n_human_review": n_human,
        "cost_spec": spec.to_dict(),
    }


def compute_operational_cost(
    y_true_depts: Sequence[str],
    decisions: Sequence[RoutingDecision],
    novelty_tags: Sequence[str] | None = None,
    cost_spec: OperationalCostSpec | None = None,
) -> dict[str, Any]:
    """Compute enterprise Expected Operational Cost (EOC) per 1,000 tickets."""
    y_idx = encode_it_labels(y_true_depts)
    n = len(y_idx)
    _validate_equal_lengths(n, decisions=decisions)
    if novelty_tags is not None:
        _validate_equal_lengths(n, novelty_tags=novelty_tags)
        unseen_mask = np.asarray([str(t).strip() != "KNOWN" for t in novelty_tags], dtype=bool)
    else:
        unseen_mask = np.zeros(n, dtype=bool)

    pred_idx = np.asarray([CLASS_TO_IDX[d.routed_dept] for d in decisions], dtype=np.int64)
    correct_arr = (pred_idx == y_idx).astype(np.int64)
    auto_mask = np.asarray([bool(d.is_auto_routed) for d in decisions], dtype=bool)
    spec = OperationalCostSpec() if cost_spec is None else cost_spec
    return _compute_cost_from_arrays(correct_arr, auto_mask, unseen_mask, spec)


@dataclass(frozen=True)
class RiskCoverageResult:
    """Immutable tie-invariant risk-coverage evaluation and dual SLA operating tables."""

    n_samples: int
    n_correct: int
    n_errors: int
    full_coverage_accuracy: float
    full_coverage_risk: float
    aurc: float
    oracle_aurc: float
    e_aurc: float
    normalized_e_aurc: float
    coverages: tuple[float, ...]
    risks: tuple[float, ...]
    oracle_risks: tuple[float, ...]
    selective_accuracies: tuple[float, ...]
    coverage_operating_table: tuple[dict[str, Any], ...]
    accuracy_sla_table: tuple[dict[str, Any], ...]

    def to_summary_dict(self) -> dict[str, Any]:
        """Serialize summary metrics and operating/SLA tables to pure JSON-safe primitives."""
        return {
            "n_samples": int(self.n_samples),
            "n_correct": int(self.n_correct),
            "n_errors": int(self.n_errors),
            "full_coverage_accuracy": float(self.full_coverage_accuracy),
            "full_coverage_risk": float(self.full_coverage_risk),
            "aurc": float(self.aurc),
            "oracle_aurc": float(self.oracle_aurc),
            "e_aurc": float(self.e_aurc),
            "normalized_e_aurc": float(self.normalized_e_aurc),
            "coverage_operating_table": [dict(row) for row in self.coverage_operating_table],
            "accuracy_sla_table": [dict(row) for row in self.accuracy_sla_table],
        }


def compute_risk_coverage(
    correct: Sequence[int | bool],
    confidence: Sequence[float],
    coverage_targets: Sequence[float] = DEFAULT_COVERAGE_TARGETS,
    accuracy_targets: Sequence[float] = DEFAULT_RISK_ACCURACY_TARGETS,
) -> RiskCoverageResult:
    """Compute tie-order-invariant risk-coverage curves, AURC, E-AURC, and SLA tables."""
    corr_arr = _validate_binary_sequence(correct, "correct")
    conf_arr = _validate_finite_float_array(confidence, "confidence")
    _validate_equal_lengths(len(corr_arr), confidence=conf_arr)

    if len(coverage_targets) == 0:
        raise ValueError("coverage_targets cannot be empty")
    cov_targets: list[float] = []
    for c in coverage_targets:
        if isinstance(c, bool) or not isinstance(c, numbers.Real) or not math.isfinite(float(c)):
            raise ValueError(f"coverage target must be finite real, got {c!r}")
        cf = float(c)
        if cf <= 0.0 or cf > 1.0:
            raise ValueError(f"coverage target must lie in (0.0, 1.0], got {cf!r}")
        cov_targets.append(cf)

    if len(accuracy_targets) == 0:
        raise ValueError("accuracy_targets cannot be empty")
    acc_targets: list[float] = []
    for a in accuracy_targets:
        if isinstance(a, bool) or not isinstance(a, numbers.Real) or not math.isfinite(float(a)):
            raise ValueError(f"accuracy target must be finite real, got {a!r}")
        af = float(a)
        if af < 0.0 or af > 1.0:
            raise ValueError(f"accuracy target must lie in [0.0, 1.0], got {af!r}")
        acc_targets.append(af)

    n = int(len(corr_arr))
    n_correct = int(np.sum(corr_arr))
    n_errors = int(n - n_correct)
    full_acc = float(n_correct / n)
    full_risk = float(n_errors / n)

    coverages, risks, oracle_risks, aurc, oracle_aurc, e_aurc = _tie_invariant_risk_arrays(
        corr_arr, conf_arr
    )
    sel_accs = 1.0 - risks
    norm_denom = full_risk - oracle_aurc
    normalized_e_aurc = float(e_aurc / norm_denom) if norm_denom > 1e-12 else 0.0

    cov_table: list[dict[str, Any]] = []
    for c in cov_targets:
        k = max(1, min(n, int(math.ceil(c * n))))
        cov_table.append(
            {
                "target_coverage": float(c),
                "actual_coverage": float(k / n),
                "n_selected": int(k),
                "n_abstained": int(n - k),
                "selective_accuracy": float(sel_accs[k - 1]),
                "selective_risk": float(risks[k - 1]),
                "oracle_risk_at_c": float(oracle_risks[k - 1]),
            }
        )

    sla_table: list[dict[str, Any]] = []
    for acc_t in acc_targets:
        achieved_k: int | None = None
        for k in range(n, 0, -1):
            if float(sel_accs[k - 1]) >= acc_t - 1e-12:
                achieved_k = k
                break
        if achieved_k is not None:
            sla_table.append(
                {
                    "target_selective_accuracy": float(acc_t),
                    "is_achievable": True,
                    "max_coverage": float(achieved_k / n),
                    "n_selected": int(achieved_k),
                    "achieved_selective_accuracy": float(sel_accs[achieved_k - 1]),
                    "achieved_risk": float(risks[achieved_k - 1]),
                }
            )
        else:
            sla_table.append(
                {
                    "target_selective_accuracy": float(acc_t),
                    "is_achievable": False,
                    "max_coverage": 0.0,
                    "n_selected": 0,
                    "achieved_selective_accuracy": None,
                    "achieved_risk": None,
                }
            )

    return RiskCoverageResult(
        n_samples=n,
        n_correct=n_correct,
        n_errors=n_errors,
        full_coverage_accuracy=full_acc,
        full_coverage_risk=full_risk,
        aurc=aurc,
        oracle_aurc=oracle_aurc,
        e_aurc=e_aurc,
        normalized_e_aurc=normalized_e_aurc,
        coverages=tuple(float(v) for v in coverages.tolist()),
        risks=tuple(float(v) for v in risks.tolist()),
        oracle_risks=tuple(float(v) for v in oracle_risks.tolist()),
        selective_accuracies=tuple(float(v) for v in sel_accs.tolist()),
        coverage_operating_table=tuple(cov_table),
        accuracy_sla_table=tuple(sla_table),
    )


def evaluate_routing_decisions(
    y_true_depts: Sequence[str],
    decisions: Sequence[RoutingDecision],
    novelty_tags: Sequence[str] | None = None,
    is_multi_issue_flags: Sequence[int | bool] | None = None,
    confidence_key: str = "top1_crs",
    coverage_targets: Sequence[float] = DEFAULT_COVERAGE_TARGETS,
    cost_spec: OperationalCostSpec | None = None,
    cp_alpha: float = 0.05,
) -> dict[str, Any]:
    """Produce complete forced, selective, gate, novelty, and multi-issue evaluation dict."""
    y_idx = encode_it_labels(y_true_depts)
    n_total = len(y_idx)
    _validate_equal_lengths(n_total, decisions=decisions)
    if novelty_tags is not None:
        _validate_equal_lengths(n_total, novelty_tags=novelty_tags)
    if is_multi_issue_flags is not None:
        multi_flags = _validate_binary_sequence(is_multi_issue_flags, "is_multi_issue_flags")
        _validate_equal_lengths(n_total, is_multi_issue_flags=multi_flags)
    else:
        multi_flags = None

    pred_idx = np.asarray([CLASS_TO_IDX[d.routed_dept] for d in decisions], dtype=np.int64)
    correct_arr = (pred_idx == y_idx).astype(np.int64)
    auto_mask = np.asarray([bool(d.is_auto_routed) for d in decisions], dtype=bool)
    crs_mat = np.asarray(
        [[float(d.crs_scores[dept]) for dept in IT_DEPARTMENTS] for d in decisions],
        dtype=np.float64,
    )

    overall_acc = float(np.mean(correct_arr))
    overall_macro_f1 = float(f1_score(y_idx, pred_idx, labels=[0, 1, 2], average="macro", zero_division=0))
    per_cls = f1_score(y_idx, pred_idx, labels=[0, 1, 2], average=None, zero_division=0)
    per_class_f1 = {CLASS_NAMES[i]: float(per_cls[i]) for i in range(len(CLASS_NAMES))}
    crs_brier = compute_multiclass_brier(y_idx, crs_mat)
    crs_ece_10, _, _ = compute_top1_ece(y_idx, crs_mat, n_bins=10)

    n_auto = int(np.sum(auto_mask))
    n_human = int(n_total - n_auto)
    auto_cov = float(n_auto / n_total)
    human_rate = float(n_human / n_total)

    if n_auto > 0:
        sel_acc: float | None = float(np.mean(correct_arr[auto_mask]))
        sel_risk: float | None = float(1.0 - sel_acc)
        sel_macro_f1: float | None = float(
            f1_score(
                y_idx[auto_mask],
                pred_idx[auto_mask],
                labels=[0, 1, 2],
                average="macro",
                zero_division=0,
            )
        )
    else:
        sel_acc = None
        sel_risk = None
        sel_macro_f1 = None

    total_errors = int(np.sum(correct_arr == 0))
    abstained_errors = int(np.sum((correct_arr == 0) & (~auto_mask)))
    abstained_error_capture_rate = (
        float(abstained_errors / total_errors) if total_errors > 0 else 1.0
    )

    gate_counts = {g: 0 for g in ALL_GATE_STAGES}
    status_counts = {s: 0 for s in ALL_ROUTING_STATUSES}
    for dec in decisions:
        gate_counts[dec.gate_stage] = gate_counts.get(dec.gate_stage, 0) + 1
        status_counts[dec.routing_status] = status_counts.get(dec.routing_status, 0) + 1
    assert sum(gate_counts.values()) == n_total
    assert sum(status_counts.values()) == n_total

    gate_rates = {g: float(cnt / n_total) for g, cnt in gate_counts.items()}
    status_rates = {s: float(cnt / n_total) for s, cnt in status_counts.items()}

    primary_conf = extract_confidence_scores(decisions, confidence_key=confidence_key)
    rc_primary = compute_risk_coverage(
        correct_arr, primary_conf, coverage_targets=coverage_targets
    )

    uncertainty_comparison: dict[str, dict[str, float]] = {}
    for ckey in sorted(VALID_CONFIDENCE_KEYS):
        cvec = extract_confidence_scores(decisions, confidence_key=ckey)
        rc_k = compute_risk_coverage(correct_arr, cvec, coverage_targets=(1.0,))
        uncertainty_comparison[ckey] = {
            "aurc": float(rc_k.aurc),
            "oracle_aurc": float(rc_k.oracle_aurc),
            "e_aurc": float(rc_k.e_aurc),
            "normalized_e_aurc": float(rc_k.normalized_e_aurc),
        }

    if n_auto > 0:
        sel_errors = int(np.sum(correct_arr[auto_mask] == 0))
        sel_lcb, sel_ucb = clopper_pearson_risk_bounds(sel_errors, n_auto, alpha=cp_alpha)
    else:
        sel_lcb, sel_ucb = None, None

    op_cost = compute_operational_cost(
        y_true_depts, decisions, novelty_tags=novelty_tags, cost_spec=cost_spec
    )
    crs_cal = compute_crs_calibration_suite(y_true_depts, crs_mat)

    dept_equity: dict[str, Any] = {}
    dept_covs: list[float] = []
    for d_idx, dept in enumerate(CLASS_NAMES):
        d_mask = y_idx == d_idx
        d_sup = int(np.sum(d_mask))
        d_auto_mask = d_mask & auto_mask
        d_auto_n = int(np.sum(d_auto_mask))
        if d_sup > 0:
            d_forced_rec = float(np.mean(pred_idx[d_mask] == d_idx))
            d_cov = float(d_auto_n / d_sup)
            dept_covs.append(d_cov)
        else:
            d_forced_rec = None
            d_cov = None
        d_sel_acc = float(np.mean(correct_arr[d_auto_mask])) if d_auto_n > 0 else None
        d_sel_risk = (1.0 - d_sel_acc) if d_sel_acc is not None else None
        dept_equity[dept] = {
            "support": d_sup,
            "forced_recall": d_forced_rec,
            "auto_route_coverage": d_cov,
            "selective_accuracy": d_sel_acc,
            "selective_risk": d_sel_risk,
            "human_review_count": int(d_sup - d_auto_n),
        }
    min_dc = float(min(dept_covs)) if dept_covs else None
    max_dc = float(max(dept_covs)) if dept_covs else None
    dept_equity_summary = {
        "departments": dept_equity,
        "min_dept_coverage": min_dc,
        "max_dept_coverage": max_dc,
        "coverage_disparity": (float(max_dc - min_dc) if (min_dc is not None and max_dc is not None) else None),
    }

    report: dict[str, Any] = {
        "n_total": int(n_total),
        "confidence_key": str(confidence_key),
        "overall_accuracy": overall_acc,
        "overall_macro_f1": overall_macro_f1,
        "per_class_f1": per_class_f1,
        "crs_brier": float(crs_brier),
        "crs_ece_10": float(crs_ece_10),
        "n_auto_routed": n_auto,
        "n_human_review": n_human,
        "auto_route_coverage": auto_cov,
        "human_review_rate": human_rate,
        "selective_accuracy": sel_acc,
        "selective_risk": sel_risk,
        "selective_risk_lcb_95": sel_lcb,
        "selective_risk_ucb_95": sel_ucb,
        "selective_macro_f1": sel_macro_f1,
        "n_total_errors": total_errors,
        "n_abstained_errors": abstained_errors,
        "abstained_error_capture_rate": abstained_error_capture_rate,
        "gate_counts": gate_counts,
        "gate_rates": gate_rates,
        "status_counts": status_counts,
        "status_rates": status_rates,
        "risk_coverage": rc_primary.to_summary_dict(),
        "uncertainty_comparison": uncertainty_comparison,
        "operational_cost": op_cost,
        "crs_calibration": crs_cal,
        "per_department_equity": dept_equity_summary,
    }

    if novelty_tags is not None:
        tags_norm = [str(t).strip() for t in novelty_tags]
        known_mask = np.asarray([t == "KNOWN" for t in tags_norm], dtype=bool)
        unseen_mask = ~known_mask

        known_n = int(np.sum(known_mask))
        unseen_n = int(np.sum(unseen_mask))

        if known_n > 0:
            k_corr = correct_arr[known_mask]
            k_pred = pred_idx[known_mask]
            k_true = y_idx[known_mask]
            k_auto = auto_mask[known_mask]
            k_conf = primary_conf[known_mask]
            k_rc = compute_risk_coverage(k_corr, k_conf, coverage_targets=(1.0,))
            k_auto_n = int(np.sum(k_auto))
            k_sel_acc: float | None = float(np.mean(k_corr[k_auto])) if k_auto_n > 0 else None
            k_sel_risk: float | None = (1.0 - k_sel_acc) if k_sel_acc is not None else None
            novelty_block: dict[str, Any] = {
                "known_n": known_n,
                "known_accuracy": float(np.mean(k_corr)),
                "known_macro_f1": _fast_macro_f1(k_true, k_pred),
                "known_aurc": float(k_rc.aurc),
                "known_e_aurc": float(k_rc.e_aurc),
                "known_auto_coverage": float(k_auto_n / known_n),
                "known_selective_accuracy": k_sel_acc,
                "known_selective_risk": k_sel_risk,
            }
        else:
            novelty_block = {
                "known_n": 0,
                "known_accuracy": None,
                "known_macro_f1": None,
                "known_aurc": None,
                "known_e_aurc": None,
                "known_auto_coverage": None,
                "known_selective_accuracy": None,
                "known_selective_risk": None,
            }

        if unseen_n > 0:
            unseen_decs = [d for d, flag in zip(decisions, unseen_mask.tolist()) if flag]
            caught_total = int(sum(1 for d in unseen_decs if not d.is_auto_routed))
            gate1_caught = int(sum(1 for d in unseen_decs if d.gate_stage == GATE_1_NOVELTY))
            gate2_4_rescue = int(
                sum(
                    1
                    for d in unseen_decs
                    if (not d.is_auto_routed) and (d.gate_stage != GATE_1_NOVELTY)
                )
            )
            catch_rate = float(caught_total / unseen_n)
            novelty_block.update(
                {
                    "unseen_n": unseen_n,
                    "unseen_caught_total": caught_total,
                    "unseen_catch_rate": catch_rate,
                    "unseen_gate1_recall": float(gate1_caught / unseen_n),
                    "unseen_gate2_to_4_rescue_count": gate2_4_rescue,
                    "unseen_leakage_rate": float(1.0 - catch_rate),
                }
            )
        else:
            novelty_block.update(
                {
                    "unseen_n": 0,
                    "unseen_caught_total": 0,
                    "unseen_catch_rate": None,
                    "unseen_gate1_recall": None,
                    "unseen_gate2_to_4_rescue_count": 0,
                    "unseen_leakage_rate": None,
                }
            )
        report["novelty_breakdown"] = novelty_block

    if multi_flags is not None:
        mi_mask = multi_flags == 1
        mi_n = int(np.sum(mi_mask))
        if mi_n > 0:
            mi_decs = [d for d, flag in zip(decisions, mi_mask.tolist()) if flag]
            mi_caught = int(sum(1 for d in mi_decs if not d.is_auto_routed))
            mi_g4 = int(sum(1 for d in mi_decs if d.gate_stage == GATE_4_CONFLICT))
            report["multi_issue_breakdown"] = {
                "multi_issue_n": mi_n,
                "multi_issue_caught_count": mi_caught,
                "multi_issue_caught_rate": float(mi_caught / mi_n),
                "multi_issue_gate4_count": mi_g4,
                "multi_issue_gate4_rate": float(mi_g4 / mi_n),
            }
        else:
            report["multi_issue_breakdown"] = {
                "multi_issue_n": 0,
                "multi_issue_caught_count": 0,
                "multi_issue_caught_rate": None,
                "multi_issue_gate4_count": 0,
                "multi_issue_gate4_rate": None,
            }

    return report


@dataclass(frozen=True)
class WeightTuningResult:
    """Optimal simplex weights and full Pareto-annotated grid results."""

    best_weights: tuple[float, float, float]
    best_macro_f1: float
    best_accuracy: float
    best_aurc: float
    best_e_aurc: float
    best_brier: float
    best_ece_10: float
    peak_macro_f1_observed: float
    min_aurc_observed: float
    f1_tolerance: float
    n_grid_points: int
    n_eligible_points: int
    selection_slice: str
    confidence_key: str
    grid_results_df: pd.DataFrame

    def to_summary_dict(self) -> dict[str, Any]:
        """Serialize winner metadata (excluding full DataFrame) to pure JSON-safe dict."""
        return {
            "best_weights": [float(w) for w in self.best_weights],
            "best_alpha": float(self.best_weights[0]),
            "best_beta": float(self.best_weights[1]),
            "best_gamma": float(self.best_weights[2]),
            "best_macro_f1": float(self.best_macro_f1),
            "best_accuracy": float(self.best_accuracy),
            "best_aurc": float(self.best_aurc),
            "best_e_aurc": float(self.best_e_aurc),
            "best_brier": float(self.best_brier),
            "best_ece_10": float(self.best_ece_10),
            "peak_macro_f1_observed": float(self.peak_macro_f1_observed),
            "min_aurc_observed": float(self.min_aurc_observed),
            "f1_tolerance": float(self.f1_tolerance),
            "n_grid_points": int(self.n_grid_points),
            "n_eligible_points": int(self.n_eligible_points),
            "selection_slice": str(self.selection_slice),
            "confidence_key": str(self.confidence_key),
        }


def _confidence_from_crs_matrix(crs_mat: np.ndarray, confidence_key: str) -> np.ndarray:
    """Compute vectorized ranking confidence vector directly from (N, 3) CRS matrix."""
    if confidence_key == "top1_crs":
        return np.max(crs_mat, axis=1)
    if confidence_key == "margin":
        part = np.sort(crs_mat, axis=1)
        return np.maximum(0.0, part[:, -1] - part[:, -2])
    clipped = np.clip(crs_mat, 1e-15, 1.0)
    ent = -np.sum(clipped * np.log(clipped), axis=1) / math.log(3.0)
    return np.clip(1.0 - ent, 0.0, 1.0)


def tune_crs_weights(
    y_true_depts: Sequence[str],
    p_matrix: np.ndarray,
    s_matrix: np.ndarray,
    r_matrix: np.ndarray,
    max_sims: np.ndarray,
    nearest_cluster_indices: Sequence[int],
    rule_results: Sequence[RuleScoreResult],
    tau_nov: float,
    novelty_tags: Sequence[str] | None = None,
    step: float = 0.05,
    f1_tolerance: float = 0.005,
    prior_tiebreak: tuple[float, float, float] = (0.55, 0.25, 0.20),
    confidence_key: str = "top1_crs",
    min_weights: tuple[float, float, float] = (0.0, 0.0, 0.0),
    max_weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
    fixed_alpha: float | None = None,
    fixed_beta: float | None = None,
    fixed_gamma: float | None = None,
) -> WeightTuningResult:
    """Optimize (alpha, beta, gamma) over simplex minimizing AURC within peak F1 tolerance."""
    if confidence_key not in VALID_CONFIDENCE_KEYS:
        raise ValueError(
            f"Unsupported confidence_key '{confidence_key}'; expected {sorted(VALID_CONFIDENCE_KEYS)}"
        )
    if isinstance(f1_tolerance, bool) or not isinstance(f1_tolerance, numbers.Real) or float(f1_tolerance) < 0.0:
        raise ValueError(f"f1_tolerance must be >= 0.0, got {f1_tolerance!r}")
    if isinstance(tau_nov, bool) or not isinstance(tau_nov, numbers.Real) or not math.isfinite(float(tau_nov)):
        raise ValueError(f"tau_nov must be finite real, got {tau_nov!r}")

    y_all = encode_it_labels(y_true_depts)
    n_all = len(y_all)
    P_all = validate_proba_matrix(p_matrix, n_all, 3)
    S_all = validate_proba_matrix(s_matrix, n_all, 3)
    R_all = validate_proba_matrix(r_matrix, n_all, 3)
    sims_all = _validate_finite_float_array(max_sims, "max_sims")
    _validate_equal_lengths(
        n_all,
        max_sims=sims_all,
        nearest_cluster_indices=nearest_cluster_indices,
        rule_results=rule_results,
    )
    if novelty_tags is not None:
        _validate_equal_lengths(n_all, novelty_tags=novelty_tags)

    # Anti-leakage novelty guard: force uniform S(d) for rows with m(x) < tau_nov
    S_eff_all = S_all.copy()
    novel_mask = sims_all < float(tau_nov)
    if bool(np.any(novel_mask)):
        uniform_row = np.asarray([UNIFORM_DEPT_SUPPORT[d] for d in IT_DEPARTMENTS], dtype=np.float64)
        S_eff_all[novel_mask] = uniform_row

    # Slice selection: prefer known_it_only when KNOWN tags are present
    if novelty_tags is not None:
        known_mask = np.asarray([str(t).strip() == "KNOWN" for t in novelty_tags], dtype=bool)
        if bool(np.any(known_mask)):
            y_idx = y_all[known_mask]
            P = P_all[known_mask]
            S = S_eff_all[known_mask]
            R = R_all[known_mask]
            selection_slice = "known_it_only"
        else:
            y_idx, P, S, R = y_all, P_all, S_eff_all, R_all
            selection_slice = "all_it"
    else:
        y_idx, P, S, R = y_all, P_all, S_eff_all, R_all
        selection_slice = "all_it"

    grid = generate_simplex_grid(
        step=step,
        min_weights=min_weights,
        max_weights=max_weights,
        fixed_alpha=fixed_alpha,
        fixed_beta=fixed_beta,
        fixed_gamma=fixed_gamma,
    )

    rows: list[dict[str, Any]] = []
    macro_f1s: list[float] = []
    aurcs: list[float] = []

    for a, b, g in grid:
        crs = (a * P) + (b * S) + (g * R)
        crs_rounded = np.round(crs, 12)
        pred_idx = np.argmax(crs_rounded, axis=1).astype(np.int64)
        correct_arr = (pred_idx == y_idx).astype(np.int64)

        mf1 = _fast_macro_f1(y_idx, pred_idx, n_classes=3)
        acc = float(np.mean(correct_arr))
        conf = _confidence_from_crs_matrix(crs, confidence_key)
        _, _, _, aurc, oracle_aurc, e_aurc = _tie_invariant_risk_arrays(correct_arr, conf)
        brier = compute_multiclass_brier(y_idx, crs)
        ece10, _, _ = compute_top1_ece(y_idx, crs, n_bins=10)

        macro_f1s.append(mf1)
        aurcs.append(aurc)
        rows.append(
            {
                "alpha": float(a),
                "beta": float(b),
                "gamma": float(g),
                "macro_f1": float(mf1),
                "accuracy": float(acc),
                "aurc": float(aurc),
                "oracle_aurc": float(oracle_aurc),
                "e_aurc": float(e_aurc),
                "brier": float(brier),
                "ece_10": float(ece10),
            }
        )

    peak_f1 = max(macro_f1s)
    min_aurc = min(aurcs)
    f1_tol = float(f1_tolerance)
    pareto_flags = _mark_pareto_frontier(macro_f1s, aurcs)

    eligible_indices: list[int] = []
    for idx, row in enumerate(rows):
        is_elig = bool(row["macro_f1"] >= (peak_f1 - f1_tol - 1e-12))
        row["is_pareto"] = bool(pareto_flags[idx])
        row["is_eligible"] = is_elig
        row["is_selected"] = False
        if is_elig:
            eligible_indices.append(idx)

    pa, pb, pg = (float(prior_tiebreak[0]), float(prior_tiebreak[1]), float(prior_tiebreak[2]))

    def _winner_key(idx: int) -> tuple[float, float, float, float, float, float]:
        r = rows[idx]
        dist = math.sqrt((r["alpha"] - pa) ** 2 + (r["beta"] - pb) ** 2 + (r["gamma"] - pg) ** 2)
        return (
            round(r["aurc"], 8),
            -round(r["macro_f1"], 8),
            round(r["brier"], 8),
            round(dist, 8),
            -r["alpha"],
            -r["beta"],
        )

    best_idx = min(eligible_indices, key=_winner_key)
    rows[best_idx]["is_selected"] = True
    best = rows[best_idx]

    grid_df = pd.DataFrame(rows)
    return WeightTuningResult(
        best_weights=(float(best["alpha"]), float(best["beta"]), float(best["gamma"])),
        best_macro_f1=float(best["macro_f1"]),
        best_accuracy=float(best["accuracy"]),
        best_aurc=float(best["aurc"]),
        best_e_aurc=float(best["e_aurc"]),
        best_brier=float(best["brier"]),
        best_ece_10=float(best["ece_10"]),
        peak_macro_f1_observed=float(peak_f1),
        min_aurc_observed=float(min_aurc),
        f1_tolerance=f1_tol,
        n_grid_points=len(rows),
        n_eligible_points=len(eligible_indices),
        selection_slice=selection_slice,
        confidence_key=str(confidence_key),
        grid_results_df=grid_df,
    )


@dataclass(frozen=True)
class GateTuningResult:
    """3-tier SLA gate tuning result keeping tau_nov strictly frozen."""

    best_tau_conf: float
    best_tau_margin: float
    best_tau_multi_margin: float
    frozen_tau_nov: float
    selection_tier: str
    used_fallback: bool
    achieved_known_selective_accuracy: float
    achieved_known_coverage: float
    achieved_overall_selective_accuracy: float
    achieved_overall_coverage: float
    achieved_unseen_catch_rate: float | None
    achieved_unseen_leakage_rate: float | None
    target_selective_accuracy: float
    min_coverage: float
    max_unseen_leakage: float
    sweep_df: pd.DataFrame

    def to_summary_dict(self) -> dict[str, Any]:
        """Serialize selected gate thresholds and achieved SLA metrics to pure JSON-safe dict."""
        return {
            "best_tau_conf": float(self.best_tau_conf),
            "best_tau_margin": float(self.best_tau_margin),
            "best_tau_multi_margin": float(self.best_tau_multi_margin),
            "frozen_tau_nov": float(self.frozen_tau_nov),
            "selection_tier": str(self.selection_tier),
            "used_fallback": bool(self.used_fallback),
            "achieved_known_selective_accuracy": float(self.achieved_known_selective_accuracy),
            "achieved_known_coverage": float(self.achieved_known_coverage),
            "achieved_overall_selective_accuracy": float(self.achieved_overall_selective_accuracy),
            "achieved_overall_coverage": float(self.achieved_overall_coverage),
            "achieved_unseen_catch_rate": (
                None if self.achieved_unseen_catch_rate is None else float(self.achieved_unseen_catch_rate)
            ),
            "achieved_unseen_leakage_rate": (
                None if self.achieved_unseen_leakage_rate is None else float(self.achieved_unseen_leakage_rate)
            ),
            "target_selective_accuracy": float(self.target_selective_accuracy),
            "min_coverage": float(self.min_coverage),
            "max_unseen_leakage": float(self.max_unseen_leakage),
        }


def tune_gate_thresholds(
    y_true_depts: Sequence[str],
    p_matrix: np.ndarray,
    s_matrix: np.ndarray,
    r_matrix: np.ndarray,
    max_sims: np.ndarray,
    nearest_cluster_indices: Sequence[int],
    rule_results: Sequence[RuleScoreResult],
    base_config: RoutingConfig,
    target_selective_accuracy: float = 0.95,
    min_coverage: float = 0.50,
    max_unseen_leakage: float = 0.50,
    tau_conf_grid: Sequence[float] | None = None,
    tau_margin_grid: Sequence[float] | None = None,
    novelty_tags: Sequence[str] | None = None,
    is_multi_issue_flags: Sequence[int | bool] | None = None,
    rule_engine: RuleEngine | None = None,
) -> GateTuningResult:
    """Tune (tau_conf, tau_margin) via 3-tier SLA optimization using real CompositeRouter."""
    y_idx = encode_it_labels(y_true_depts)
    n_all = len(y_idx)
    P = validate_proba_matrix(p_matrix, n_all, 3)
    S = validate_proba_matrix(s_matrix, n_all, 3)
    R = validate_proba_matrix(r_matrix, n_all, 3)
    sims = _validate_finite_float_array(max_sims, "max_sims")
    _validate_equal_lengths(
        n_all,
        max_sims=sims,
        nearest_cluster_indices=nearest_cluster_indices,
        rule_results=rule_results,
    )
    if novelty_tags is not None:
        _validate_equal_lengths(n_all, novelty_tags=novelty_tags)
    if is_multi_issue_flags is not None:
        _validate_equal_lengths(n_all, is_multi_issue_flags=is_multi_issue_flags)

    conf_grid = tuple(float(v) for v in (DEFAULT_TAU_CONF_GRID if tau_conf_grid is None else tau_conf_grid))
    marg_grid = tuple(float(v) for v in (DEFAULT_TAU_MARGIN_GRID if tau_margin_grid is None else tau_margin_grid))
    if not conf_grid or not marg_grid:
        raise ValueError("tau_conf_grid and tau_margin_grid must be non-empty.")

    engine = RuleEngine() if rule_engine is None else rule_engine
    has_unseen = (
        novelty_tags is not None
        and any(str(t).strip() != "KNOWN" for t in novelty_tags)
    )
    known_mask = (
        np.asarray([str(t).strip() == "KNOWN" for t in novelty_tags], dtype=bool)
        if novelty_tags is not None
        else np.ones(n_all, dtype=bool)
    )
    known_n = int(np.sum(known_mask))
    if known_n == 0:
        known_mask = np.ones(n_all, dtype=bool)
        known_n = n_all

    sweep_rows: list[dict[str, Any]] = []
    for tc in conf_grid:
        for tm in marg_grid:
            cfg = replace(base_config, tau_conf=tc, tau_margin=tm)
            router = CompositeRouter(None, None, engine, config=cfg)
            decisions = router.route_batch_from_matrices(
                P, S, R, sims, nearest_cluster_indices, rule_results
            )
            preds = np.asarray([CLASS_TO_IDX[d.routed_dept] for d in decisions], dtype=np.int64)
            correct_arr = (preds == y_idx).astype(np.int64)
            auto_mask = np.asarray([bool(d.is_auto_routed) for d in decisions], dtype=bool)

            overall_auto_n = int(np.sum(auto_mask))
            overall_cov = float(overall_auto_n / n_all)
            overall_sel_acc = (
                float(np.mean(correct_arr[auto_mask])) if overall_auto_n > 0 else 0.0
            )

            k_auto = auto_mask & known_mask
            k_auto_n = int(np.sum(k_auto))
            known_cov = float(k_auto_n / known_n)
            known_sel_acc = (
                float(np.mean(correct_arr[k_auto])) if k_auto_n > 0 else 0.0
            )

            unseen_catch: float | None = None
            unseen_leak: float | None = None
            if has_unseen and novelty_tags is not None:
                unseen_decs = [d for d, flag in zip(decisions, (~known_mask).tolist()) if flag]
                caught = sum(1 for d in unseen_decs if not d.is_auto_routed)
                unseen_catch = float(caught / len(unseen_decs))
                unseen_leak = float(1.0 - unseen_catch)

            tier1_ok = (
                k_auto_n >= 1
                and known_sel_acc >= target_selective_accuracy - 1e-12
                and known_cov >= min_coverage - 1e-12
                and ((unseen_leak is None) or (unseen_leak <= max_unseen_leakage + 1e-12))
            )
            tier2_ok = (
                k_auto_n >= 1
                and known_sel_acc >= target_selective_accuracy - 1e-12
                and known_cov >= min_coverage - 1e-12
            )
            f05 = (
                (1.25 * known_sel_acc * known_cov) / (0.25 * known_sel_acc + known_cov + 1e-12)
                if k_auto_n >= 1
                else 0.0
            )
            sweep_rows.append(
                {
                    "tau_conf": float(tc),
                    "tau_margin": float(tm),
                    "tau_nov_frozen": float(base_config.tau_nov),
                    "n_auto_routed_overall": overall_auto_n,
                    "overall_coverage": overall_cov,
                    "overall_selective_accuracy": overall_sel_acc,
                    "n_auto_routed_known": k_auto_n,
                    "known_coverage": known_cov,
                    "known_selective_accuracy": known_sel_acc,
                    "unseen_catch_rate": unseen_catch,
                    "unseen_leakage_rate": unseen_leak,
                    "f05_fallback_score": float(f05),
                    "tier1_eligible": bool(tier1_ok),
                    "tier2_eligible": bool(tier2_ok),
                    "is_selected": False,
                }
            )

    t1 = [i for i, r in enumerate(sweep_rows) if r["tier1_eligible"]]
    t2 = [i for i, r in enumerate(sweep_rows) if r["tier2_eligible"]]
    if t1:
        selection_tier = "TIER1_SLA_AND_UNSEEN_SAFE"
        used_fallback = False
        best_idx = max(
            t1,
            key=lambda i: (
                round(sweep_rows[i]["known_coverage"], 6),
                round(sweep_rows[i]["known_selective_accuracy"], 6),
                -(0.0 if sweep_rows[i]["unseen_leakage_rate"] is None else sweep_rows[i]["unseen_leakage_rate"]),
                -sweep_rows[i]["tau_conf"],
                -sweep_rows[i]["tau_margin"],
            ),
        )
    elif t2:
        selection_tier = "TIER2_SLA_ONLY"
        used_fallback = False
        best_idx = max(
            t2,
            key=lambda i: (
                round(sweep_rows[i]["known_coverage"], 6),
                round(sweep_rows[i]["known_selective_accuracy"], 6),
                -sweep_rows[i]["tau_conf"],
                -sweep_rows[i]["tau_margin"],
            ),
        )
    else:
        selection_tier = "TIER3_FBETA_FALLBACK"
        used_fallback = True
        candidates = [i for i, r in enumerate(sweep_rows) if r["n_auto_routed_known"] >= 1]
        if not candidates:
            candidates = list(range(len(sweep_rows)))
        best_idx = max(
            candidates,
            key=lambda i: (
                round(sweep_rows[i]["f05_fallback_score"], 8),
                round(sweep_rows[i]["known_selective_accuracy"], 8),
                round(sweep_rows[i]["known_coverage"], 8),
                -sweep_rows[i]["tau_conf"],
                -sweep_rows[i]["tau_margin"],
            ),
        )

    sweep_rows[best_idx]["is_selected"] = True
    chosen = sweep_rows[best_idx]
    sweep_df = pd.DataFrame(sweep_rows)

    return GateTuningResult(
        best_tau_conf=float(chosen["tau_conf"]),
        best_tau_margin=float(chosen["tau_margin"]),
        best_tau_multi_margin=float(base_config.tau_multi_margin),
        frozen_tau_nov=float(base_config.tau_nov),
        selection_tier=selection_tier,
        used_fallback=used_fallback,
        achieved_known_selective_accuracy=float(chosen["known_selective_accuracy"]),
        achieved_known_coverage=float(chosen["known_coverage"]),
        achieved_overall_selective_accuracy=float(chosen["overall_selective_accuracy"]),
        achieved_overall_coverage=float(chosen["overall_coverage"]),
        achieved_unseen_catch_rate=(
            None if chosen["unseen_catch_rate"] is None else float(chosen["unseen_catch_rate"])
        ),
        achieved_unseen_leakage_rate=(
            None if chosen["unseen_leakage_rate"] is None else float(chosen["unseen_leakage_rate"])
        ),
        target_selective_accuracy=float(target_selective_accuracy),
        min_coverage=float(min_coverage),
        max_unseen_leakage=float(max_unseen_leakage),
        sweep_df=sweep_df,
    )


@dataclass(frozen=True)
class BootstrapComparisonResult:
    """Paired bootstrap metric difference result between Model A and Model B."""

    metric_name: str
    model_a_name: str
    model_b_name: str
    score_a: float
    score_b: float
    delta_a_minus_b: float
    ci_low: float
    ci_high: float
    p_value_two_sided: float
    is_significant_05: bool
    better_direction: str
    n_samples: int
    n_bootstrap: int
    seed: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize paired bootstrap comparison to pure JSON-safe dictionary."""
        return {
            "metric_name": str(self.metric_name),
            "model_a_name": str(self.model_a_name),
            "model_b_name": str(self.model_b_name),
            "score_a": float(self.score_a),
            "score_b": float(self.score_b),
            "delta_a_minus_b": float(self.delta_a_minus_b),
            "ci_low": float(self.ci_low),
            "ci_high": float(self.ci_high),
            "p_value_two_sided": float(self.p_value_two_sided),
            "is_significant_05": bool(self.is_significant_05),
            "better_direction": str(self.better_direction),
            "n_samples": int(self.n_samples),
            "n_bootstrap": int(self.n_bootstrap),
            "seed": int(self.seed),
        }


def _eval_metric_scalar(
    metric: str,
    y_idx: np.ndarray,
    pred_idx: np.ndarray,
    conf: np.ndarray,
    proba: np.ndarray | None,
    auto_mask: np.ndarray | None = None,
    unseen_mask: np.ndarray | None = None,
    cost_spec: OperationalCostSpec | None = None,
) -> float:
    if metric == "macro_f1":
        return _fast_macro_f1(y_idx, pred_idx, n_classes=3)
    if metric == "accuracy":
        return float(np.mean(pred_idx == y_idx))
    if metric == "brier":
        assert proba is not None
        return compute_multiclass_brier(y_idx, proba)
    if metric == "log_loss":
        assert proba is not None
        p_true = np.clip(proba[np.arange(len(y_idx)), y_idx], 1e-15, 1.0)
        return float(-np.mean(np.log(p_true)))
    correct_arr = (pred_idx == y_idx).astype(np.int64)
    if metric == "eoc_per_1000":
        assert auto_mask is not None and unseen_mask is not None and cost_spec is not None
        return float(_compute_cost_from_arrays(correct_arr, auto_mask, unseen_mask, cost_spec)["eoc_per_1000"])
    _, _, _, aurc, _, e_aurc = _tie_invariant_risk_arrays(correct_arr, conf)
    return aurc if metric == "aurc" else e_aurc


def paired_bootstrap_metric_diff(
    y_true_depts: Sequence[str],
    preds_a: Sequence[str],
    conf_a: Sequence[float],
    preds_b: Sequence[str],
    conf_b: Sequence[float],
    metric: str = "macro_f1",
    proba_a: np.ndarray | None = None,
    proba_b: np.ndarray | None = None,
    auto_routed_a: Sequence[bool | int] | None = None,
    auto_routed_b: Sequence[bool | int] | None = None,
    novelty_tags: Sequence[str] | None = None,
    cost_spec: OperationalCostSpec | None = None,
    model_a_name: str = "Full_CRS",
    model_b_name: str = "P_only",
    n_bootstrap: int = 1000,
    seed: int = DEFAULT_SEED,
) -> BootstrapComparisonResult:
    """Compute paired percentile bootstrap CI and two-sided p-value for (score_A - score_B)."""
    if metric not in VALID_BOOTSTRAP_METRICS:
        raise ValueError(
            f"Unsupported bootstrap metric '{metric}'; expected {sorted(VALID_BOOTSTRAP_METRICS)}"
        )
    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, numbers.Integral) or int(n_bootstrap) < 10:
        raise ValueError(f"n_bootstrap must be an integer >= 10, got {n_bootstrap!r}")

    y_idx = encode_it_labels(y_true_depts)
    n = len(y_idx)
    pa_idx = encode_it_labels(preds_a)
    pb_idx = encode_it_labels(preds_b)
    ca = _validate_finite_float_array(conf_a, "conf_a")
    cb = _validate_finite_float_array(conf_b, "conf_b")
    _validate_equal_lengths(n, preds_a=pa_idx, conf_a=ca, preds_b=pb_idx, conf_b=cb)

    pmat_a: np.ndarray | None = None
    pmat_b: np.ndarray | None = None
    if metric in ("brier", "log_loss"):
        if proba_a is None or proba_b is None:
            raise ValueError(f"proba_a and proba_b are required when metric='{metric}'.")
        pmat_a = validate_proba_matrix(proba_a, n, 3)
        pmat_b = validate_proba_matrix(proba_b, n, 3)

    auto_a_arr: np.ndarray | None = None
    auto_b_arr: np.ndarray | None = None
    unseen_arr: np.ndarray | None = None
    eff_cost: OperationalCostSpec | None = None
    if metric == "eoc_per_1000":
        if auto_routed_a is None or auto_routed_b is None:
            raise ValueError("auto_routed_a and auto_routed_b are required when metric='eoc_per_1000'.")
        auto_a_arr = _validate_binary_sequence(auto_routed_a, "auto_routed_a").astype(bool)
        auto_b_arr = _validate_binary_sequence(auto_routed_b, "auto_routed_b").astype(bool)
        _validate_equal_lengths(n, auto_routed_a=auto_a_arr, auto_routed_b=auto_b_arr)
        if novelty_tags is not None:
            _validate_equal_lengths(n, novelty_tags=novelty_tags)
            unseen_arr = np.asarray([str(t).strip() != "KNOWN" for t in novelty_tags], dtype=bool)
        else:
            unseen_arr = np.zeros(n, dtype=bool)
        eff_cost = OperationalCostSpec() if cost_spec is None else cost_spec

    score_a = _eval_metric_scalar(metric, y_idx, pa_idx, ca, pmat_a, auto_a_arr, unseen_arr, eff_cost)
    score_b = _eval_metric_scalar(metric, y_idx, pb_idx, cb, pmat_b, auto_b_arr, unseen_arr, eff_cost)
    obs_delta = float(score_a - score_b)

    rng = np.random.default_rng(seed)
    n_boot = int(n_bootstrap)
    deltas = np.empty(n_boot, dtype=np.float64)
    for b_i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        sa = _eval_metric_scalar(
            metric,
            y_idx[idx],
            pa_idx[idx],
            ca[idx],
            None if pmat_a is None else pmat_a[idx],
            None if auto_a_arr is None else auto_a_arr[idx],
            None if unseen_arr is None else unseen_arr[idx],
            eff_cost,
        )
        sb = _eval_metric_scalar(
            metric,
            y_idx[idx],
            pb_idx[idx],
            cb[idx],
            None if pmat_b is None else pmat_b[idx],
            None if auto_b_arr is None else auto_b_arr[idx],
            None if unseen_arr is None else unseen_arr[idx],
            eff_cost,
        )
        deltas[b_i] = sa - sb

    ci_low, ci_high = (float(v) for v in np.percentile(deltas, [2.5, 97.5]))
    if bool(np.all(deltas == 0.0)):
        p_val = 1.0
    else:
        p_le = float(np.mean(deltas <= 0.0))
        p_ge = float(np.mean(deltas >= 0.0))
        p_val = float(min(1.0, 2.0 * min(p_le, p_ge)))

    better_direction = "higher" if metric in ("macro_f1", "accuracy") else "lower"
    return BootstrapComparisonResult(
        metric_name=metric,
        model_a_name=str(model_a_name),
        model_b_name=str(model_b_name),
        score_a=float(score_a),
        score_b=float(score_b),
        delta_a_minus_b=obs_delta,
        ci_low=ci_low,
        ci_high=ci_high,
        p_value_two_sided=p_val,
        is_significant_05=bool(p_val < 0.05),
        better_direction=better_direction,
        n_samples=n,
        n_bootstrap=n_boot,
        seed=int(seed),
    )


@dataclass(frozen=True)
class McNemarResult:
    """Exact two-sided binomial McNemar test between paired classifiers."""

    model_a_name: str
    model_b_name: str
    n_samples: int
    both_correct: int
    both_wrong: int
    a_correct_b_wrong: int
    a_wrong_b_correct: int
    chi2_continuity: float
    p_value_exact: float
    is_significant_05: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize McNemar result to pure JSON-safe dictionary."""
        return {
            "model_a_name": str(self.model_a_name),
            "model_b_name": str(self.model_b_name),
            "n_samples": int(self.n_samples),
            "both_correct": int(self.both_correct),
            "both_wrong": int(self.both_wrong),
            "a_correct_b_wrong": int(self.a_correct_b_wrong),
            "a_wrong_b_correct": int(self.a_wrong_b_correct),
            "chi2_continuity": float(self.chi2_continuity),
            "p_value_exact": float(self.p_value_exact),
            "is_significant_05": bool(self.is_significant_05),
        }


def mcnemar_exact_test(
    y_true_depts: Sequence[str],
    preds_a: Sequence[str],
    preds_b: Sequence[str],
    model_a_name: str = "Full_CRS",
    model_b_name: str = "P_only",
) -> McNemarResult:
    """Compute exact two-sided McNemar binomial p-value and continuity-corrected chi2."""
    y_idx = encode_it_labels(y_true_depts)
    pa_idx = encode_it_labels(preds_a)
    pb_idx = encode_it_labels(preds_b)
    _validate_equal_lengths(len(y_idx), preds_a=pa_idx, preds_b=pb_idx)

    ca = pa_idx == y_idx
    cb = pb_idx == y_idx
    both_ok = int(np.sum(ca & cb))
    both_bad = int(np.sum((~ca) & (~cb)))
    b = int(np.sum(ca & (~cb)))
    c = int(np.sum((~ca) & cb))
    n_disc = b + c

    if n_disc == 0:
        chi2 = 0.0
        p_exact = 1.0
    else:
        num = max(0.0, abs(b - c) - 1.0)
        chi2 = float((num ** 2) / n_disc)
        tail_max = min(b, c)
        if n_disc <= 1000:
            tail_sum = sum(math.comb(n_disc, k) for k in range(0, tail_max + 1))
            p_exact = float(min(1.0, (2.0 * tail_sum) / float(2 ** n_disc)))
        else:
            p_exact = float(
                scipy_stats.binomtest(tail_max, n_disc, 0.5, alternative="two-sided").pvalue
            )

    return McNemarResult(
        model_a_name=str(model_a_name),
        model_b_name=str(model_b_name),
        n_samples=int(len(y_idx)),
        both_correct=both_ok,
        both_wrong=both_bad,
        a_correct_b_wrong=b,
        a_wrong_b_correct=c,
        chi2_continuity=chi2,
        p_value_exact=p_exact,
        is_significant_05=bool(p_exact < 0.05),
    )


def holm_bonferroni_adjust(p_values: Sequence[float]) -> list[float]:
    """Apply step-down Holm-Bonferroni family-wise error adjustment in original order."""
    raw = _validate_finite_float_array(p_values, "p_values").tolist()
    for p in raw:
        if p < 0.0 or p > 1.0:
            raise ValueError(f"p-value must lie in [0.0, 1.0], got {p!r}")

    m = len(raw)
    order = sorted(range(m), key=lambda idx: (raw[idx], idx))
    adjusted_sorted: list[float] = []
    running_max = 0.0
    for rank, orig_idx in enumerate(order):
        val = min(1.0, (m - rank) * raw[orig_idx])
        running_max = max(running_max, val)
        adjusted_sorted.append(float(running_max))

    out = [0.0] * m
    for sorted_pos, orig_idx in enumerate(order):
        out[orig_idx] = adjusted_sorted[sorted_pos]
    return out


# ---------------------------------------------------------------------------
# Headless 300-DPI Matplotlib Plotters (Agg backend, zero leaked figures)
# ---------------------------------------------------------------------------
def plot_risk_coverage_curves(
    curves: Mapping[str, RiskCoverageResult],
    output_path: Path | str,
    title: str = "Risk-Coverage Curves — Composite Routing Ablation",
    operating_point: tuple[float, float, str] | None = None,
    highlight_pair: tuple[str, str] | None = None,
    show_ucb_for: str | None = None,
    dpi: int = 300,
) -> Path:
    """Render 300-DPI Risk-Coverage curve comparison with optional reduction band & SLA star."""
    if not isinstance(curves, Mapping) or len(curves) == 0:
        raise ValueError("curves mapping cannot be empty.")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8.8, 5.6))
    try:
        for idx, (name, res) in enumerate(curves.items()):
            color = _OKABE_ITO_COLORS[idx % len(_OKABE_ITO_COLORS)]
            style = _LINE_STYLES[idx % len(_LINE_STYLES)]
            ax.plot(
                res.coverages,
                res.risks,
                label=f"{name} (AURC={res.aurc:.4f}, E-AURC={res.e_aurc:.4f})",
                color=color,
                linestyle=style,
                linewidth=2.0,
            )

        # Plot Oracle lower bound from the first curve
        first_res = next(iter(curves.values()))
        ax.plot(
            first_res.coverages,
            first_res.oracle_risks,
            label=f"Oracle Lower Bound (AURC={first_res.oracle_aurc:.4f})",
            color="#333333",
            linestyle=":",
            linewidth=1.8,
        )

        if show_ucb_for is not None and show_ucb_for in curves:
            rc_ucb = curves[show_ucb_for]
            cov_u = np.asarray(rc_ucb.coverages, dtype=np.float64)
            risk_u = np.asarray(rc_ucb.risks, dtype=np.float64)
            n_u = rc_ucb.n_samples
            ucb_vals = np.asarray(
                [
                    clopper_pearson_risk_bounds(
                        int(round(r * max(1, int(round(c * n_u))))),
                        max(1, int(round(c * n_u))),
                        alpha=0.05,
                    )[1]
                    for c, r in zip(cov_u.tolist(), risk_u.tolist())
                ],
                dtype=np.float64,
            )
            ax.fill_between(
                cov_u,
                risk_u,
                ucb_vals,
                color="#0072B2",
                alpha=0.13,
                label=f"{show_ucb_for} 95% Clopper-Pearson UCB",
            )

        if highlight_pair is not None:
            better_name, base_name = highlight_pair
            if better_name in curves and base_name in curves:
                rb = curves[better_name]
                rs = curves[base_name]
                if len(rb.coverages) == len(rs.coverages):
                    cov_arr = np.asarray(rb.coverages, dtype=np.float64)
                    r_better = np.asarray(rb.risks, dtype=np.float64)
                    r_base = np.asarray(rs.risks, dtype=np.float64)
                    ax.fill_between(
                        cov_arr,
                        r_better,
                        r_base,
                        where=(r_better <= r_base),
                        color="#009E73",
                        alpha=0.14,
                        label=f"Risk Reduction ({better_name} vs {base_name})",
                    )

        if operating_point is not None:
            op_cov, op_risk, op_label = operating_point
            ax.scatter(
                [op_cov],
                [op_risk],
                marker="*",
                s=220,
                color="#D55E00",
                edgecolor="#111111",
                linewidth=0.8,
                zorder=10,
                label=op_label,
            )
            ax.annotate(
                f"{op_label}\n({op_cov:.1%} cov, {op_risk:.2%} risk)",
                xy=(op_cov, op_risk),
                xytext=(12, 18),
                textcoords="offset points",
                fontsize=8.5,
                bbox={"boxstyle": "round,pad=0.3", "fc": "#FFF8E7", "ec": "#D55E00", "lw": 0.9},
                arrowprops={"arrowstyle": "->", "color": "#D55E00", "lw": 1.0},
            )

        ax.set_title(title, fontsize=12.5, fontweight="bold", pad=12)
        ax.set_xlabel("Coverage (Fraction Auto-Routed)", fontsize=10.5)
        ax.set_ylabel("Selective Risk (1 - Selective Accuracy)", fontsize=10.5)
        ax.set_xlim(0.0, 1.02)
        y_max = max(max(r.risks) for r in curves.values())
        ax.set_ylim(0.0, max(0.10, y_max * 1.15))
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="upper left", fontsize=8.5, frameon=True)
        fig.tight_layout()
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path


def plot_simplex_heatmap(
    grid_df: pd.DataFrame,
    output_path: Path | str,
    metric_col: str = "aurc",
    title: str = "CRS Weight Simplex Landscape (alpha, beta, gamma)",
    highlight_points: Mapping[str, tuple[float, float, float]] | None = None,
    dpi: int = 300,
) -> Path:
    """Render 300-DPI barycentric equilateral triangle heatmap over (alpha, beta, gamma)."""
    if grid_df is None or len(grid_df) == 0:
        raise ValueError("grid_df cannot be empty.")
    required = {"alpha", "beta", "gamma", metric_col}
    missing = sorted(required - set(grid_df.columns))
    if missing:
        raise ValueError(f"grid_df missing required columns: {missing}")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sqrt3_2 = math.sqrt(3.0) / 2.0

    def _bary_xy(alpha: np.ndarray | float, beta: np.ndarray | float) -> tuple[Any, Any]:
        x = alpha + 0.5 * beta
        y = sqrt3_2 * beta
        return x, y

    alphas = grid_df["alpha"].to_numpy(dtype=np.float64)
    betas = grid_df["beta"].to_numpy(dtype=np.float64)
    vals = grid_df[metric_col].to_numpy(dtype=np.float64)
    xs, ys = _bary_xy(alphas, betas)

    fig, ax = plt.subplots(figsize=(8.2, 6.8))
    try:
        # Triangle border: R-only=(0,0), P-only=(1,0), S-only=(0.5, sqrt3/2)
        ax.plot([0.0, 1.0, 0.5, 0.0], [0.0, 0.0, sqrt3_2, 0.0], color="#222222", linewidth=1.6, zorder=4)

        cmap = "viridis_r" if metric_col in ("aurc", "e_aurc", "brier", "ece_10") else "viridis"
        unique_xy = {(round(float(x), 6), round(float(y), 6)) for x, y in zip(xs, ys)}
        has_area = (
            len(unique_xy) >= 3
            and float(np.ptp(xs)) > 1e-6
            and float(np.ptp(ys)) > 1e-6
        )
        if has_area:
            triang = mtri.Triangulation(xs, ys)
            contour = ax.tricontourf(triang, vals, levels=16, cmap=cmap)
            fig.colorbar(contour, ax=ax, shrink=0.78, label=metric_col.upper())
            ax.scatter(xs, ys, c=vals, cmap=cmap, s=18, edgecolor="none", alpha=0.45, zorder=5)
        else:
            sc = ax.scatter(xs, ys, c=vals, cmap=cmap, s=75, edgecolor="#222222", linewidth=0.4, zorder=5)
            fig.colorbar(sc, ax=ax, shrink=0.78, label=metric_col.upper())

        if "is_selected" in grid_df.columns and bool(grid_df["is_selected"].any()):
            sel_row = grid_df.loc[grid_df["is_selected"]].iloc[0]
            sx, sy = _bary_xy(float(sel_row["alpha"]), float(sel_row["beta"]))
            ax.scatter(
                [sx],
                [sy],
                marker="*",
                s=260,
                color="#D55E00",
                edgecolor="#111111",
                linewidth=0.9,
                zorder=10,
                label=f"Selected ({sel_row['alpha']:.2f}, {sel_row['beta']:.2f}, {sel_row['gamma']:.2f})",
            )

        if highlight_points:
            for idx, (label, (ha, hb, _hg)) in enumerate(highlight_points.items()):
                hx, hy = _bary_xy(float(ha), float(hb))
                ax.scatter(
                    [hx],
                    [hy],
                    marker="D",
                    s=70,
                    color=_OKABE_ITO_COLORS[idx % len(_OKABE_ITO_COLORS)],
                    edgecolor="#FFFFFF",
                    linewidth=0.9,
                    zorder=9,
                    label=label,
                )

        ax.text(-0.02, -0.05, "R-only\n(0, 0, 1)", ha="center", va="top", fontsize=9.5, fontweight="bold")
        ax.text(1.02, -0.05, "P-only\n(1, 0, 0)", ha="center", va="top", fontsize=9.5, fontweight="bold")
        ax.text(0.5, sqrt3_2 + 0.04, "S-only\n(0, 1, 0)", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

        ax.set_title(title, fontsize=12.5, fontweight="bold", pad=18)
        ax.set_xlim(-0.14, 1.14)
        ax.set_ylim(-0.14, sqrt3_2 + 0.14)
        ax.set_aspect("equal")
        ax.axis("off")
        if ("is_selected" in grid_df.columns and bool(grid_df["is_selected"].any())) or highlight_points:
            ax.legend(loc="upper right", fontsize=8.3, frameon=True)
        fig.tight_layout()
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path


def plot_gate_waterfall_breakdown(
    eval_report: Mapping[str, Any],
    output_path: Path | str,
    title: str = "5-Stage Routing Gate Waterfall Breakdown",
    dpi: int = 300,
) -> Path:
    """Render 300-DPI horizontal bar breakdown across all 5 routing waterfall gates."""
    if not isinstance(eval_report, Mapping) or "gate_counts" not in eval_report:
        raise ValueError("eval_report must be a mapping containing 'gate_counts'.")
    gate_counts = eval_report["gate_counts"]
    n_total = int(eval_report.get("n_total", sum(gate_counts.values())))
    if n_total <= 0:
        raise ValueError("eval_report n_total must be > 0.")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    labels = [
        "Gate 1: Novelty\n(EMERGING_CANDIDATE)",
        "Gate 2: Low Confidence\n(HUMAN_REVIEW)",
        "Gate 3: Low Margin\n(HUMAN_REVIEW)",
        "Gate 4: Conflict / Multi-Issue\n(HUMAN_REVIEW)",
        "Gate 5: Consensus\n(AUTO_ROUTED)",
    ]
    counts = [int(gate_counts.get(g, 0)) for g in ALL_GATE_STAGES]
    pcts = [100.0 * c / n_total for c in counts]
    colors = ["#CC79A7", "#E69F00", "#56B4E9", "#D55E00", "#009E73"]

    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    try:
        y_pos = np.arange(len(labels))
        bars = ax.barh(y_pos, counts, color=colors, edgecolor="#222222", linewidth=0.7, height=0.62)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=9.2)
        ax.invert_yaxis()

        x_max = max(max(counts), 1)
        for bar, cnt, pct in zip(bars, counts, pcts):
            ax.text(
                bar.get_width() + x_max * 0.02,
                bar.get_y() + bar.get_height() / 2.0,
                f"{cnt} ({pct:.1f}%)",
                va="center",
                ha="left",
                fontsize=9.2,
                fontweight="bold",
            )

        sel_acc = eval_report.get("selective_accuracy")
        auto_cov = eval_report.get("auto_route_coverage", 0.0)
        hr_rate = eval_report.get("human_review_rate", 0.0)
        sel_str = f"{sel_acc:.1%}" if sel_acc is not None else "N/A"
        subtitle = (
            f"Total N={n_total} | Auto-Routed={auto_cov:.1%} (Sel. Acc={sel_str}) "
            f"| Human Review={hr_rate:.1%}"
        )
        ax.set_title(f"{title}\n{subtitle}", fontsize=11.5, fontweight="bold", pad=12)
        ax.set_xlabel("Complaint Count", fontsize=10.2)
        ax.set_xlim(0, x_max * 1.24)
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        fig.tight_layout()
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path


@dataclass(frozen=True)
class WeightStabilityResult:
    """Stratified bootstrap weight-stability and out-of-bag optimism-gap audit."""

    point_estimate_weights: tuple[float, float, float]
    mean_weights: tuple[float, float, float]
    std_weights: tuple[float, float, float]
    ci95_alpha: tuple[float, float]
    ci95_beta: tuple[float, float]
    ci95_gamma: tuple[float, float]
    mean_l2_from_point_estimate: float
    corner_p_only_rate: float
    interior_trimodal_rate: float
    mean_in_sample_aurc: float
    mean_oob_aurc: float
    aurc_optimism_gap: float
    mean_in_sample_macro_f1: float
    mean_oob_macro_f1: float
    macro_f1_optimism_gap: float
    n_bootstrap_requested: int
    n_effective_oob_resamples: int
    seed: int
    bootstrap_weights_df: pd.DataFrame

    def to_summary_dict(self) -> dict[str, Any]:
        """Serialize stability summary (excluding DataFrame) to pure JSON-safe dict."""
        return {
            "point_estimate_weights": [float(w) for w in self.point_estimate_weights],
            "mean_weights": [float(w) for w in self.mean_weights],
            "std_weights": [float(w) for w in self.std_weights],
            "ci95_alpha": [float(v) for v in self.ci95_alpha],
            "ci95_beta": [float(v) for v in self.ci95_beta],
            "ci95_gamma": [float(v) for v in self.ci95_gamma],
            "mean_l2_from_point_estimate": float(self.mean_l2_from_point_estimate),
            "corner_p_only_rate": float(self.corner_p_only_rate),
            "interior_trimodal_rate": float(self.interior_trimodal_rate),
            "mean_in_sample_aurc": float(self.mean_in_sample_aurc),
            "mean_oob_aurc": float(self.mean_oob_aurc),
            "aurc_optimism_gap": float(self.aurc_optimism_gap),
            "mean_in_sample_macro_f1": float(self.mean_in_sample_macro_f1),
            "mean_oob_macro_f1": float(self.mean_oob_macro_f1),
            "macro_f1_optimism_gap": float(self.macro_f1_optimism_gap),
            "n_bootstrap_requested": int(self.n_bootstrap_requested),
            "n_effective_oob_resamples": int(self.n_effective_oob_resamples),
            "seed": int(self.seed),
        }


def audit_weight_stability(
    y_true_depts: Sequence[str],
    p_matrix: np.ndarray,
    s_matrix: np.ndarray,
    r_matrix: np.ndarray,
    max_sims: np.ndarray,
    nearest_cluster_indices: Sequence[int],
    rule_results: Sequence[RuleScoreResult],
    tau_nov: float,
    novelty_tags: Sequence[str] | None = None,
    step: float = 0.10,
    f1_tolerance: float = 0.005,
    prior_tiebreak: tuple[float, float, float] = (0.55, 0.25, 0.20),
    confidence_key: str = "top1_crs",
    min_weights: tuple[float, float, float] = (0.0, 0.0, 0.0),
    max_weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
    n_bootstrap: int = 200,
    seed: int = DEFAULT_SEED,
) -> WeightStabilityResult:
    """Stratified bootstrap audit of CRS weight stability and OOB optimism gap."""
    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, numbers.Integral) or int(n_bootstrap) < 10:
        raise ValueError(f"n_bootstrap must be an integer >= 10, got {n_bootstrap!r}")

    y_all = encode_it_labels(y_true_depts)
    n_all = len(y_all)
    P_all = validate_proba_matrix(p_matrix, n_all, 3)
    S_all = validate_proba_matrix(s_matrix, n_all, 3)
    R_all = validate_proba_matrix(r_matrix, n_all, 3)
    sims_all = _validate_finite_float_array(max_sims, "max_sims")
    _validate_equal_lengths(
        n_all,
        max_sims=sims_all,
        nearest_cluster_indices=nearest_cluster_indices,
        rule_results=rule_results,
    )
    if novelty_tags is not None:
        _validate_equal_lengths(n_all, novelty_tags=novelty_tags)
        known_mask = np.asarray([str(t).strip() == "KNOWN" for t in novelty_tags], dtype=bool)
        if bool(np.any(known_mask)):
            slice_idx = np.where(known_mask)[0]
        else:
            slice_idx = np.arange(n_all)
    else:
        slice_idx = np.arange(n_all)

    y_s = y_all[slice_idx]
    P_s = P_all[slice_idx]
    S_s = S_all[slice_idx].copy()
    R_s = R_all[slice_idx]
    sims_s = sims_all[slice_idx]
    novel_s = sims_s < float(tau_nov)
    if bool(np.any(novel_s)):
        S_s[novel_s] = np.asarray([UNIFORM_DEPT_SUPPORT[d] for d in IT_DEPARTMENTS], dtype=np.float64)

    y_str = [CLASS_NAMES[int(i)] for i in y_s.tolist()]
    c_s = [int(nearest_cluster_indices[int(i)]) for i in slice_idx.tolist()]
    ru_s = [rule_results[int(i)] for i in slice_idx.tolist()]

    point_res = tune_crs_weights(
        y_str, P_s, S_s, R_s, sims_s, c_s, ru_s,
        tau_nov=tau_nov,
        step=step,
        f1_tolerance=f1_tolerance,
        prior_tiebreak=prior_tiebreak,
        confidence_key=confidence_key,
        min_weights=min_weights,
        max_weights=max_weights,
    )
    pt_w = point_res.best_weights
    grid = generate_simplex_grid(step=step, min_weights=min_weights, max_weights=max_weights)
    pa, pb, pg = (float(prior_tiebreak[0]), float(prior_tiebreak[1]), float(prior_tiebreak[2]))
    prior_dists = [
        math.sqrt((a - pa) ** 2 + (b - pb) ** 2 + (g - pg) ** 2) for a, b, g in grid
    ]

    # Precompute CRS predictions & confidences per grid point once for fast bootstrap!
    n_s = len(y_s)
    n_g = len(grid)
    grid_correct = np.empty((n_g, n_s), dtype=np.int64)
    grid_pred = np.empty((n_g, n_s), dtype=np.int64)
    grid_conf = np.empty((n_g, n_s), dtype=np.float64)
    for gi, (a, b, g) in enumerate(grid):
        crs = (a * P_s) + (b * S_s) + (g * R_s)
        pred = np.argmax(np.round(crs, 12), axis=1).astype(np.int64)
        grid_pred[gi] = pred
        grid_correct[gi] = (pred == y_s).astype(np.int64)
        grid_conf[gi] = _confidence_from_crs_matrix(crs, confidence_key)

    class_indices = [np.where(y_s == c)[0] for c in range(3)]
    rng = np.random.default_rng(seed)
    n_boot = int(n_bootstrap)
    records: list[dict[str, Any]] = []
    all_idx_set = set(range(n_s))

    for b_id in range(n_boot):
        bag_parts: list[np.ndarray] = []
        for c_idxs in class_indices:
            if len(c_idxs) > 0:
                bag_parts.append(rng.choice(c_idxs, size=len(c_idxs), replace=True))
        in_idx = np.concatenate(bag_parts)
        oob_list = sorted(all_idx_set - set(in_idx.tolist()))
        if len(oob_list) < 3:
            continue
        oob_idx = np.asarray(oob_list, dtype=np.int64)

        in_f1s = np.empty(n_g, dtype=np.float64)
        in_aurcs = np.empty(n_g, dtype=np.float64)
        for gi in range(n_g):
            in_f1s[gi] = _fast_macro_f1(y_s[in_idx], grid_pred[gi, in_idx], n_classes=3)
            _, _, _, in_aurc, _, _ = _tie_invariant_risk_arrays(
                grid_correct[gi, in_idx], grid_conf[gi, in_idx]
            )
            in_aurcs[gi] = in_aurc

        peak_f1 = float(np.max(in_f1s))
        elig = [gi for gi in range(n_g) if in_f1s[gi] >= peak_f1 - f1_tolerance - 1e-12]
        best_gi = min(
            elig,
            key=lambda gi: (
                round(float(in_aurcs[gi]), 8),
                -round(float(in_f1s[gi]), 8),
                round(prior_dists[gi], 8),
                -grid[gi][0],
                -grid[gi][1],
            ),
        )

        oob_f1 = _fast_macro_f1(y_s[oob_idx], grid_pred[best_gi, oob_idx], n_classes=3)
        _, _, _, oob_aurc, _, _ = _tie_invariant_risk_arrays(
            grid_correct[best_gi, oob_idx], grid_conf[best_gi, oob_idx]
        )
        ba, bb, bg = grid[best_gi]
        records.append(
            {
                "resample_id": int(b_id),
                "alpha": float(ba),
                "beta": float(bb),
                "gamma": float(bg),
                "in_aurc": float(in_aurcs[best_gi]),
                "oob_aurc": float(oob_aurc),
                "in_f1": float(in_f1s[best_gi]),
                "oob_f1": float(oob_f1),
            }
        )

    if not records:
        raise RuntimeError("No effective out-of-bag resamples generated during weight stability audit.")

    df_boot = pd.DataFrame(records)
    w_arr = df_boot[["alpha", "beta", "gamma"]].to_numpy(dtype=np.float64)
    mean_w = tuple(float(v) for v in np.mean(w_arr, axis=0).tolist())
    std_w = tuple(float(v) for v in np.std(w_arr, axis=0, ddof=0).tolist())
    ci_a = tuple(float(v) for v in np.percentile(w_arr[:, 0], [2.5, 97.5]).tolist())
    ci_b = tuple(float(v) for v in np.percentile(w_arr[:, 1], [2.5, 97.5]).tolist())
    ci_g = tuple(float(v) for v in np.percentile(w_arr[:, 2], [2.5, 97.5]).tolist())
    pt_vec = np.asarray(pt_w, dtype=np.float64)
    mean_l2 = float(np.mean(np.linalg.norm(w_arr - pt_vec[None, :], axis=1)))
    corner_rate = float(np.mean(w_arr[:, 0] >= 1.0 - 1e-6))
    interior_rate = float(np.mean(np.all(w_arr >= 0.05 - 1e-6, axis=1)))

    mean_in_aurc = float(df_boot["in_aurc"].mean())
    mean_oob_aurc = float(df_boot["oob_aurc"].mean())
    mean_in_f1 = float(df_boot["in_f1"].mean())
    mean_oob_f1 = float(df_boot["oob_f1"].mean())

    return WeightStabilityResult(
        point_estimate_weights=(float(pt_w[0]), float(pt_w[1]), float(pt_w[2])),
        mean_weights=mean_w,  # type: ignore[arg-type]
        std_weights=std_w,  # type: ignore[arg-type]
        ci95_alpha=ci_a,  # type: ignore[arg-type]
        ci95_beta=ci_b,  # type: ignore[arg-type]
        ci95_gamma=ci_g,  # type: ignore[arg-type]
        mean_l2_from_point_estimate=mean_l2,
        corner_p_only_rate=corner_rate,
        interior_trimodal_rate=interior_rate,
        mean_in_sample_aurc=mean_in_aurc,
        mean_oob_aurc=mean_oob_aurc,
        aurc_optimism_gap=float(mean_oob_aurc - mean_in_aurc),
        mean_in_sample_macro_f1=mean_in_f1,
        mean_oob_macro_f1=mean_oob_f1,
        macro_f1_optimism_gap=float(mean_in_f1 - mean_oob_f1),
        n_bootstrap_requested=n_boot,
        n_effective_oob_resamples=len(records),
        seed=int(seed),
        bootstrap_weights_df=df_boot,
    )


def plot_simplex_stability_landscape(
    grid_df: pd.DataFrame,
    output_path: Path | str,
    metric_col: str = "aurc",
    title: str = "CRS Weight Simplex & Bootstrap Stability Landscape",
    highlight_points: Mapping[str, tuple[float, float, float]] | None = None,
    stability_result: WeightStabilityResult | None = None,
    dpi: int = 300,
) -> Path:
    """Render 300-DPI barycentric simplex heatmap with Pareto rings and bootstrap cloud."""
    if grid_df is None or len(grid_df) == 0:
        raise ValueError("grid_df cannot be empty.")
    required = {"alpha", "beta", "gamma", metric_col}
    missing = sorted(required - set(grid_df.columns))
    if missing:
        raise ValueError(f"grid_df missing required columns: {missing}")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sqrt3_2 = math.sqrt(3.0) / 2.0

    def _xy(a: Any, b: Any) -> tuple[Any, Any]:
        return a + 0.5 * b, sqrt3_2 * b

    alphas = grid_df["alpha"].to_numpy(dtype=np.float64)
    betas = grid_df["beta"].to_numpy(dtype=np.float64)
    vals = grid_df[metric_col].to_numpy(dtype=np.float64)
    xs, ys = _xy(alphas, betas)

    fig, ax = plt.subplots(figsize=(8.6, 7.0))
    try:
        ax.plot([0.0, 1.0, 0.5, 0.0], [0.0, 0.0, sqrt3_2, 0.0], color="#222222", linewidth=1.6, zorder=4)
        cmap = "viridis_r" if metric_col in ("aurc", "e_aurc", "brier", "ece_10") else "viridis"
        unique_xy = {(round(float(x), 6), round(float(y), 6)) for x, y in zip(xs, ys)}
        if len(unique_xy) >= 3 and float(np.ptp(xs)) > 1e-6 and float(np.ptp(ys)) > 1e-6:
            triang = mtri.Triangulation(xs, ys)
            contour = ax.tricontourf(triang, vals, levels=16, cmap=cmap)
            fig.colorbar(contour, ax=ax, shrink=0.78, label=metric_col.upper())
        else:
            sc = ax.scatter(xs, ys, c=vals, cmap=cmap, s=75, edgecolor="#222222", linewidth=0.4, zorder=5)
            fig.colorbar(sc, ax=ax, shrink=0.78, label=metric_col.upper())

        if "is_pareto" in grid_df.columns and bool(grid_df["is_pareto"].any()):
            p_df = grid_df.loc[grid_df["is_pareto"]]
            px, py = _xy(p_df["alpha"].to_numpy(dtype=np.float64), p_df["beta"].to_numpy(dtype=np.float64))
            ax.scatter(px, py, facecolors="none", edgecolors="#FFFFFF", s=85, linewidths=1.4, zorder=6, label="Pareto Frontier")

        if stability_result is not None and not stability_result.bootstrap_weights_df.empty:
            bdf = stability_result.bootstrap_weights_df
            bx, by = _xy(bdf["alpha"].to_numpy(dtype=np.float64), bdf["beta"].to_numpy(dtype=np.float64))
            # Tiny deterministic visual jitter solely to reveal overlapping bootstrap density
            jrng = np.random.default_rng(stability_result.seed)
            ax.scatter(
                bx + jrng.normal(0.0, 0.006, size=len(bx)),
                by + jrng.normal(0.0, 0.006, size=len(by)),
                color="#E69F00",
                alpha=0.28,
                s=22,
                edgecolors="none",
                zorder=7,
                label=f"Bootstrap Optima (n={len(bx)})",
            )

        if "is_selected" in grid_df.columns and bool(grid_df["is_selected"].any()):
            sel = grid_df.loc[grid_df["is_selected"]].iloc[0]
            sx, sy = _xy(float(sel["alpha"]), float(sel["beta"]))
            ax.scatter(
                [sx], [sy], marker="*", s=280, color="#D55E00", edgecolor="#111111", linewidth=0.9, zorder=10,
                label=f"Full_CRS* ({sel['alpha']:.2f}, {sel['beta']:.2f}, {sel['gamma']:.2f})",
            )

        if highlight_points:
            for idx, (label, (ha, hb, _hg)) in enumerate(highlight_points.items()):
                hx, hy = _xy(float(ha), float(hb))
                ax.scatter(
                    [hx], [hy], marker="D", s=68, color=_OKABE_ITO_COLORS[idx % len(_OKABE_ITO_COLORS)],
                    edgecolor="#FFFFFF", linewidth=0.9, zorder=9, label=label,
                )

        ax.text(-0.02, -0.05, "R-only\n(0, 0, 1)", ha="center", va="top", fontsize=9.5, fontweight="bold")
        ax.text(1.02, -0.05, "P-only\n(1, 0, 0)", ha="center", va="top", fontsize=9.5, fontweight="bold")
        ax.text(0.5, sqrt3_2 + 0.04, "S-only\n(0, 1, 0)", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
        ax.set_title(title, fontsize=12.0, fontweight="bold", pad=16)
        ax.set_xlim(-0.14, 1.14)
        ax.set_ylim(-0.14, sqrt3_2 + 0.14)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.legend(loc="upper right", fontsize=8.0, frameon=True)
        fig.tight_layout()
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path


def plot_cost_coverage_pareto(
    sweep_df: pd.DataFrame,
    all_manual_eoc_per_1000: float,
    output_path: Path | str,
    title: str = "Operational Cost vs. Auto-Route Coverage Pareto",
    dpi: int = 300,
) -> Path:
    """Render 300-DPI coverage vs EOC/1,000 scatter colored by selective accuracy."""
    if sweep_df is None or len(sweep_df) == 0:
        raise ValueError("sweep_df cannot be empty.")
    cov_col = "known_coverage" if "known_coverage" in sweep_df.columns else "coverage"
    acc_col = "known_selective_accuracy" if "known_selective_accuracy" in sweep_df.columns else "selective_accuracy"
    required = {cov_col, acc_col, "eoc_per_1000"}
    missing = sorted(required - set(sweep_df.columns))
    if missing:
        raise ValueError(f"sweep_df missing required columns: {missing}")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    covs = sweep_df[cov_col].to_numpy(dtype=np.float64)
    accs = sweep_df[acc_col].to_numpy(dtype=np.float64)
    eocs = sweep_df["eoc_per_1000"].to_numpy(dtype=np.float64)

    # Identify Pareto frontier: maximize coverage, minimize EOC
    n = len(covs)
    pareto_idx: list[int] = []
    for i in range(n):
        dominated = False
        for j in range(n):
            if i == j:
                continue
            if (covs[j] >= covs[i] - 1e-12 and eocs[j] <= eocs[i] + 1e-12) and (
                covs[j] > covs[i] + 1e-12 or eocs[j] < eocs[i] - 1e-12
            ):
                dominated = True
                break
        if not dominated:
            pareto_idx.append(i)
    pareto_idx.sort(key=lambda i: (covs[i], eocs[i]))

    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    try:
        sc = ax.scatter(covs, eocs, c=accs, cmap="viridis", s=65, edgecolor="#222222", linewidth=0.5, alpha=0.88, zorder=4)
        fig.colorbar(sc, ax=ax, label="Selective Accuracy")
        if len(pareto_idx) >= 2:
            ax.plot(covs[pareto_idx], eocs[pareto_idx], color="#D55E00", linewidth=2.0, linestyle="-", zorder=5, label="Pareto Frontier")
        ax.axhline(
            float(all_manual_eoc_per_1000),
            color="#333333",
            linestyle="--",
            linewidth=1.6,
            zorder=3,
            label=f"100% Manual Triage ({all_manual_eoc_per_1000:.0f} EOC/1k)",
        )
        if "is_selected" in sweep_df.columns and bool(sweep_df["is_selected"].any()):
            sel = sweep_df.loc[sweep_df["is_selected"]].iloc[0]
            ax.scatter(
                [float(sel[cov_col])],
                [float(sel["eoc_per_1000"])],
                marker="*",
                s=260,
                color="#D55E00",
                edgecolor="#111111",
                linewidth=0.9,
                zorder=10,
                label=f"Selected ({float(sel[cov_col]):.1%} cov, {float(sel['eoc_per_1000']):.0f} EOC/1k)",
            )
        ax.set_title(title, fontsize=12.0, fontweight="bold", pad=12)
        ax.set_xlabel("Auto-Route Coverage", fontsize=10.5)
        ax.set_ylabel("Expected Operational Cost (per 1,000 tickets)", fontsize=10.5)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="best", fontsize=8.5, frameon=True)
        fig.tight_layout()
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path
