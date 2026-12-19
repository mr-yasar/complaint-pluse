"""Open-set cosine similarity novelty gate, constrained tau tuning, and bootstrap CIs."""

from __future__ import annotations

import json
import math
import numbers
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from config.settings import IT_DEPARTMENTS
from core.embedder import EMBEDDING_DIM, EMBEDDING_MODEL_NAME, validate_unit_embeddings
from core.seeds import DEFAULT_SEED

TAU_GRID_MIN: float = 0.20
TAU_GRID_MAX: float = 0.85
TAU_GRID_STEP: float = 0.01
DEFAULT_MAX_KNOWN_REJECT_RATE: float = 0.10
SENSITIVITY_REJECT_CAPS: tuple[float, ...] = (0.05, 0.10, 0.15)
FALLBACK_KNOWN_PERCENTILE: float = 5.0
DEFAULT_BOOTSTRAP_SAMPLES: int = 1000
NOVELTY_SCHEMA_VERSION: str = "novelty_gate_v1"

GRID_DF_COLUMNS: list[str] = [
    "tau",
    "novelty_f1",
    "unseen_precision",
    "unseen_recall",
    "known_false_reject_rate",
    "known_retention_rate",
    "feasible",
    "tp_unseen",
    "fn_unseen",
    "fp_known",
    "tn_known",
]

SENSITIVITY_DF_COLUMNS: list[str] = [
    "max_known_reject_rate",
    "tau_nov",
    "used_fallback",
    "novelty_f1",
    "unseen_precision",
    "unseen_recall",
    "known_false_reject_rate",
]

SUB_ISSUE_RECALL_COLUMNS: list[str] = [
    "sub_issue_id",
    "n_samples",
    "n_detected",
    "unseen_recall",
    "mean_max_sim",
    "min_max_sim",
    "max_max_sim",
]


@dataclass(frozen=True)
class NoveltyEvalReport:
    """Point evaluation report for novelty detection at threshold tau_nov."""

    tau_nov: float
    n_known: int
    n_unseen: int
    tp_unseen_detected: int
    fn_unseen_missed: int
    fp_known_rejected: int
    tn_known_retained: int
    unseen_precision: float
    unseen_recall: float
    novelty_f1: float
    known_false_reject_rate: float
    known_retention_rate: float
    novelty_auroc: float
    novelty_pr_auc: float
    mean_known_sim: float
    std_known_sim: float
    p05_known_sim: float
    mean_unseen_sim: float
    std_unseen_sim: float
    sim_separation_gap: float

    def to_dict(self) -> dict[str, int | float]:
        """Convert evaluation metrics to JSON/CSV-ready dictionary."""
        return {
            "tau_nov": float(self.tau_nov),
            "n_known": int(self.n_known),
            "n_unseen": int(self.n_unseen),
            "tp_unseen_detected": int(self.tp_unseen_detected),
            "fn_unseen_missed": int(self.fn_unseen_missed),
            "fp_known_rejected": int(self.fp_known_rejected),
            "tn_known_retained": int(self.tn_known_retained),
            "unseen_precision": float(self.unseen_precision),
            "unseen_recall": float(self.unseen_recall),
            "novelty_f1": float(self.novelty_f1),
            "known_false_reject_rate": float(self.known_false_reject_rate),
            "known_retention_rate": float(self.known_retention_rate),
            "novelty_auroc": float(self.novelty_auroc),
            "novelty_pr_auc": float(self.novelty_pr_auc),
            "mean_known_sim": float(self.mean_known_sim),
            "std_known_sim": float(self.std_known_sim),
            "p05_known_sim": float(self.p05_known_sim),
            "mean_unseen_sim": float(self.mean_unseen_sim),
            "std_unseen_sim": float(self.std_unseen_sim),
            "sim_separation_gap": float(self.sim_separation_gap),
        }


@dataclass(frozen=True)
class BootstrapCI:
    """Stratified 95% confidence interval summary for a novelty metric."""

    metric: str
    point_estimate: float
    ci_lower_95: float
    ci_upper_95: float
    n_bootstrap: int

    def to_dict(self) -> dict[str, str | int | float]:
        """Convert CI record to JSON/CSV-ready dictionary."""
        return {
            "metric": str(self.metric),
            "point_estimate": float(self.point_estimate),
            "ci_lower_95": float(self.ci_lower_95),
            "ci_upper_95": float(self.ci_upper_95),
            "n_bootstrap": int(self.n_bootstrap),
        }


@dataclass(frozen=True)
class NoveltyTuningResult:
    """Full result of constrained tau_nov tuning and cap-sensitivity analysis."""

    tau_nov: float
    max_known_reject_rate: float
    used_fallback: bool
    fallback_reason: str | None
    best_eval: NoveltyEvalReport
    grid_df: pd.DataFrame
    sensitivity_df: pd.DataFrame


def _validate_tau(tau_nov: float, name: str = "tau_nov") -> float:
    if (
        isinstance(tau_nov, bool)
        or not isinstance(tau_nov, numbers.Real)
        or not math.isfinite(float(tau_nov))
        or float(tau_nov) < -1.0
        or float(tau_nov) > 1.0
    ):
        raise ValueError(f"{name} must be finite in [-1.0, 1.0], got {tau_nov!r}")
    return float(tau_nov)


def _validate_similarity_array(
    arr: Sequence[float] | np.ndarray,
    name: str,
    allow_empty: bool = False,
) -> np.ndarray:
    """Validate 1D finite cosine similarity array within [-1.0, 1.0]."""
    try:
        raw = np.asarray(arr)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} could not be converted to array: {exc}") from exc

    if raw.dtype == bool:
        raise ValueError(f"{name} cannot have boolean dtype")
    if raw.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {raw.shape}")
    if len(raw) == 0:
        if allow_empty:
            return np.zeros((0,), dtype=np.float64)
        raise ValueError(f"{name} cannot be empty")
    if not np.issubdtype(raw.dtype, np.number):
        raise ValueError(f"{name} must contain numeric values, got dtype {raw.dtype}")

    out = raw.astype(np.float64)
    if not bool(np.all(np.isfinite(out))):
        raise ValueError(f"{name} contains NaN or Inf values")

    min_v = float(np.min(out))
    max_v = float(np.max(out))
    if min_v < -1.0 - 1e-6 or max_v > 1.0 + 1e-6:
        raise ValueError(
            f"{name} values out of cosine similarity range [-1, 1]: "
            f"min={min_v:.6g}, max={max_v:.6g}"
        )
    return np.clip(out, -1.0, 1.0)


def verify_disjoint_unseen_sub_issues(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame | None = None,
) -> dict[str, list[str]]:
    """Enforce 6 hard-fail anti-leakage checks across KNOWN, VAL_UNSEEN, and TEST_UNSEEN splits."""
    required_cols = ("department", "novelty_split_tag", "sub_issue_id")
    frames: list[tuple[str, pd.DataFrame]] = [("train_df", train_df), ("val_df", val_df)]
    if test_df is not None:
        frames.append(("test_df", test_df))

    for df_name, frame in frames:
        missing = [col for col in required_cols if col not in frame.columns]
        if missing:
            raise ValueError(f"{df_name} missing required columns: {missing}")

    def _clean_col(frame: pd.DataFrame, col: str) -> pd.Series:
        return frame[col].fillna("").astype(str).str.strip()

    train_tags = _clean_col(train_df, "novelty_split_tag")
    train_bad = train_tags.isin(("VAL_UNSEEN", "TEST_UNSEEN"))
    if bool(train_bad.any()):
        bad_ids = _clean_col(train_df.loc[train_bad], "sub_issue_id").tolist()
        raise ValueError(
            f"train_df contains forbidden unseen novelty rows (sub_issue_ids={bad_ids})"
        )

    val_tags = _clean_col(val_df, "novelty_split_tag")
    if bool((val_tags == "TEST_UNSEEN").any()):
        bad_ids = _clean_col(val_df.loc[val_tags == "TEST_UNSEEN"], "sub_issue_id").tolist()
        raise ValueError(
            f"val_df contains misplaced TEST_UNSEEN rows (sub_issue_ids={bad_ids})"
        )

    if test_df is not None:
        test_tags = _clean_col(test_df, "novelty_split_tag")
        if bool((test_tags == "VAL_UNSEEN").any()):
            bad_ids = _clean_col(
                test_df.loc[test_tags == "VAL_UNSEEN"], "sub_issue_id"
            ).tolist()
            raise ValueError(
                f"test_df contains misplaced VAL_UNSEEN rows (sub_issue_ids={bad_ids})"
            )

    for df_name, frame in frames:
        depts = _clean_col(frame, "department")
        tags = _clean_col(frame, "novelty_split_tag")
        sub_ids = _clean_col(frame, "sub_issue_id")
        unseen_mask = tags.isin(("VAL_UNSEEN", "TEST_UNSEEN"))

        non_it_unseen = (~depts.isin(IT_DEPARTMENTS)) & unseen_mask
        if bool(non_it_unseen.any()):
            bad_vals = sub_ids[non_it_unseen].tolist()
            raise ValueError(
                f"{df_name} has non-IT rows tagged as unseen novelty: {bad_vals}"
            )

        blank_sub = unseen_mask & (sub_ids == "")
        if bool(blank_sub.any()):
            raise ValueError(
                f"{df_name} contains {int(blank_sub.sum())} unseen novelty row(s) with blank sub_issue_id"
            )

    train_subs_series = _clean_col(train_df, "sub_issue_id")
    train_known_set = {s for s in train_subs_series[train_tags == "KNOWN"].tolist() if s}

    val_subs_series = _clean_col(val_df, "sub_issue_id")
    val_known_set = {s for s in val_subs_series[val_tags == "KNOWN"].tolist() if s}
    val_unseen_set = {s for s in val_subs_series[val_tags == "VAL_UNSEEN"].tolist() if s}

    test_known_set: set[str] = set()
    test_unseen_set: set[str] = set()
    if test_df is not None:
        test_tags = _clean_col(test_df, "novelty_split_tag")
        test_subs_series = _clean_col(test_df, "sub_issue_id")
        test_known_set = {s for s in test_subs_series[test_tags == "KNOWN"].tolist() if s}
        test_unseen_set = {
            s for s in test_subs_series[test_tags == "TEST_UNSEEN"].tolist() if s
        }

    all_known = train_known_set | val_known_set | test_known_set
    all_unseen = val_unseen_set | test_unseen_set
    known_unseen_overlap = sorted(all_known & all_unseen)
    if known_unseen_overlap:
        raise ValueError(
            f"Unseen sub_issue_id overlap with KNOWN split rows: {known_unseen_overlap}"
        )

    val_test_overlap = sorted(val_unseen_set & test_unseen_set)
    if val_test_overlap:
        raise ValueError(
            f"Disjointness violation: VAL_UNSEEN and TEST_UNSEEN share sub_issue_id(s): {val_test_overlap}"
        )

    return {
        "train_sub_issues": sorted(train_known_set),
        "val_unseen_sub_issues": sorted(val_unseen_set),
        "test_unseen_sub_issues": sorted(test_unseen_set),
    }


def compute_max_centroid_similarities(
    X_emb: np.ndarray,
    centroids: np.ndarray,
) -> np.ndarray:
    """Compute max cosine similarity m(x) against unit cluster centroids."""
    X_arr = np.asarray(X_emb)
    C_arr = np.asarray(centroids)
    C = validate_unit_embeddings(C_arr, len(C_arr))
    if len(C) < 1:
        raise ValueError("centroids must contain at least 1 centroid row")
    X = validate_unit_embeddings(X_arr, len(X_arr))
    if len(X) == 0:
        return np.zeros((0,), dtype=np.float64)
    sims = np.clip(X.astype(np.float64) @ C.astype(np.float64).T, -1.0, 1.0)
    return np.max(sims, axis=1).astype(np.float64)


def _compute_threshold_counts_and_rates(
    known: np.ndarray,
    unseen: np.ndarray,
    tau: float,
) -> tuple[int, int, int, int, float, float, float, float, float]:
    """Compute TP/FN/FP/TN and precision/recall/F1/FRR/retention at threshold tau."""
    n_known = len(known)
    n_unseen = len(unseen)

    fp = int(np.sum(known < tau))
    tn = n_known - fp
    tp = int(np.sum(unseen < tau))
    fn = n_unseen - tp

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / n_unseen) if n_unseen > 0 else 0.0
    f1 = (
        float(2.0 * precision * recall / (precision + recall))
        if (precision + recall) > 0.0
        else 0.0
    )
    frr = float(fp / n_known)
    retention = float(tn / n_known)
    return tp, fn, fp, tn, precision, recall, f1, frr, retention


def evaluate_novelty_at_threshold(
    known_sims: Sequence[float] | np.ndarray,
    unseen_sims: Sequence[float] | np.ndarray,
    tau_nov: float,
) -> NoveltyEvalReport:
    """Evaluate open-set novelty detection metrics at threshold tau_nov (m(x) < tau_nov)."""
    known = _validate_similarity_array(known_sims, "known_sims", allow_empty=False)
    unseen = _validate_similarity_array(unseen_sims, "unseen_sims", allow_empty=True)
    tau = _validate_tau(tau_nov, "tau_nov")

    n_known = int(len(known))
    n_unseen = int(len(unseen))
    tp, fn, fp, tn, precision, recall, f1, frr, retention = _compute_threshold_counts_and_rates(
        known, unseen, tau
    )

    mean_known = float(np.mean(known))
    std_known = float(np.std(known, ddof=0))
    p05_known = float(np.percentile(known, FALLBACK_KNOWN_PERCENTILE))

    if n_unseen > 0:
        y_true = np.concatenate(
            [np.zeros(n_known, dtype=np.int64), np.ones(n_unseen, dtype=np.int64)]
        )
        anomaly_scores = -np.concatenate([known, unseen])
        auroc = float(roc_auc_score(y_true, anomaly_scores))
        pr_auc = float(average_precision_score(y_true, anomaly_scores))
        mean_unseen = float(np.mean(unseen))
        std_unseen = float(np.std(unseen, ddof=0))
        gap = float(mean_known - mean_unseen)
    else:
        auroc = float("nan")
        pr_auc = float("nan")
        mean_unseen = float("nan")
        std_unseen = float("nan")
        gap = float("nan")

    return NoveltyEvalReport(
        tau_nov=tau,
        n_known=n_known,
        n_unseen=n_unseen,
        tp_unseen_detected=tp,
        fn_unseen_missed=fn,
        fp_known_rejected=fp,
        tn_known_retained=tn,
        unseen_precision=precision,
        unseen_recall=recall,
        novelty_f1=f1,
        known_false_reject_rate=frr,
        known_retention_rate=retention,
        novelty_auroc=auroc,
        novelty_pr_auc=pr_auc,
        mean_known_sim=mean_known,
        std_known_sim=std_known,
        p05_known_sim=p05_known,
        mean_unseen_sim=mean_unseen,
        std_unseen_sim=std_unseen,
        sim_separation_gap=gap,
    )


def bootstrap_novelty_cis(
    known_sims: Sequence[float] | np.ndarray,
    unseen_sims: Sequence[float] | np.ndarray,
    tau_nov: float,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_SAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, BootstrapCI]:
    """Compute stratified 95% bootstrap confidence intervals preserving class sizes."""
    if (
        isinstance(n_bootstrap, bool)
        or not isinstance(n_bootstrap, numbers.Integral)
        or int(n_bootstrap) < 50
    ):
        raise ValueError(f"n_bootstrap must be an integer >= 50, got {n_bootstrap!r}")
    if isinstance(seed, bool) or not isinstance(seed, numbers.Integral):
        raise ValueError(f"seed must be an integer, got {seed!r}")

    known = _validate_similarity_array(known_sims, "known_sims", allow_empty=False)
    unseen = _validate_similarity_array(unseen_sims, "unseen_sims", allow_empty=True)
    tau = _validate_tau(tau_nov, "tau_nov")
    n_boot = int(n_bootstrap)
    rng = np.random.default_rng(int(seed))

    point_report = evaluate_novelty_at_threshold(known, unseen, tau)
    n_known = len(known)
    n_unseen = len(unseen)

    frr_samples = np.empty(n_boot, dtype=np.float64)
    if n_unseen == 0:
        for b in range(n_boot):
            k_sample = known[rng.integers(0, n_known, size=n_known)]
            frr_samples[b] = float(np.sum(k_sample < tau) / n_known)

        return {
            "novelty_f1": BootstrapCI("novelty_f1", float("nan"), float("nan"), float("nan"), n_boot),
            "unseen_recall": BootstrapCI("unseen_recall", float("nan"), float("nan"), float("nan"), n_boot),
            "unseen_precision": BootstrapCI("unseen_precision", float("nan"), float("nan"), float("nan"), n_boot),
            "known_false_reject_rate": BootstrapCI(
                "known_false_reject_rate",
                point_report.known_false_reject_rate,
                float(np.percentile(frr_samples, 2.5)),
                float(np.percentile(frr_samples, 97.5)),
                n_boot,
            ),
            "novelty_auroc": BootstrapCI("novelty_auroc", float("nan"), float("nan"), float("nan"), n_boot),
        }

    f1_samples = np.empty(n_boot, dtype=np.float64)
    rec_samples = np.empty(n_boot, dtype=np.float64)
    prec_samples = np.empty(n_boot, dtype=np.float64)
    auroc_samples = np.empty(n_boot, dtype=np.float64)
    y_true = np.concatenate(
        [np.zeros(n_known, dtype=np.int64), np.ones(n_unseen, dtype=np.int64)]
    )

    for b in range(n_boot):
        k_sample = known[rng.integers(0, n_known, size=n_known)]
        u_sample = unseen[rng.integers(0, n_unseen, size=n_unseen)]
        _, _, _, _, prec, rec, f1, frr, _ = _compute_threshold_counts_and_rates(
            k_sample, u_sample, tau
        )
        f1_samples[b] = f1
        rec_samples[b] = rec
        prec_samples[b] = prec
        frr_samples[b] = frr
        auroc_samples[b] = float(
            roc_auc_score(y_true, -np.concatenate([k_sample, u_sample]))
        )

    metric_arrays = {
        "novelty_f1": (point_report.novelty_f1, f1_samples),
        "unseen_recall": (point_report.unseen_recall, rec_samples),
        "unseen_precision": (point_report.unseen_precision, prec_samples),
        "known_false_reject_rate": (point_report.known_false_reject_rate, frr_samples),
        "novelty_auroc": (point_report.novelty_auroc, auroc_samples),
    }

    return {
        name: BootstrapCI(
            metric=name,
            point_estimate=float(point_est),
            ci_lower_95=float(np.percentile(arr, 2.5)),
            ci_upper_95=float(np.percentile(arr, 97.5)),
            n_bootstrap=n_boot,
        )
        for name, (point_est, arr) in metric_arrays.items()
    }


def compute_per_sub_issue_unseen_recall(
    unseen_sims: Sequence[float] | np.ndarray,
    unseen_sub_issue_ids: Sequence[str],
    tau_nov: float,
) -> pd.DataFrame:
    """Compute per-sub_issue_id novelty detection recall at threshold tau_nov."""
    unseen = _validate_similarity_array(unseen_sims, "unseen_sims", allow_empty=True)
    tau = _validate_tau(tau_nov, "tau_nov")
    if len(unseen) != len(unseen_sub_issue_ids):
        raise ValueError(
            f"unseen_sims length ({len(unseen)}) != unseen_sub_issue_ids length ({len(unseen_sub_issue_ids)})"
        )
    if len(unseen) == 0:
        return pd.DataFrame(columns=SUB_ISSUE_RECALL_COLUMNS)

    cleaned_ids: list[str] = []
    for raw_id in unseen_sub_issue_ids:
        if raw_id is None or pd.isna(raw_id):
            raise ValueError("unseen_sub_issue_ids cannot contain null or blank entries")
        val = str(raw_id).strip()
        if not val:
            raise ValueError("unseen_sub_issue_ids cannot contain null or blank entries")
        cleaned_ids.append(val)

    grouped: dict[str, list[float]] = {}
    for sub_id, sim in zip(cleaned_ids, unseen.tolist()):
        grouped.setdefault(sub_id, []).append(float(sim))

    rows: list[dict[str, Any]] = []
    for sub_id in sorted(grouped.keys()):
        sims_arr = np.asarray(grouped[sub_id], dtype=np.float64)
        n_samples = int(len(sims_arr))
        n_detected = int(np.sum(sims_arr < tau))
        rows.append(
            {
                "sub_issue_id": sub_id,
                "n_samples": n_samples,
                "n_detected": n_detected,
                "unseen_recall": float(n_detected / n_samples),
                "mean_max_sim": float(np.mean(sims_arr)),
                "min_max_sim": float(np.min(sims_arr)),
                "max_max_sim": float(np.max(sims_arr)),
            }
        )
    return pd.DataFrame(rows, columns=SUB_ISSUE_RECALL_COLUMNS)


def _select_tau_for_cap(
    known: np.ndarray,
    unseen: np.ndarray,
    grid_points: np.ndarray,
    cap: float,
    grid_min: float,
    grid_max: float,
) -> tuple[float, bool, str | None, list[dict[str, Any]]]:
    """Evaluate all grid points and select optimal or fallback tau for reject cap."""
    n_unseen = len(unseen)
    grid_records: list[dict[str, Any]] = []
    feasible_candidates: list[tuple[tuple[float, float, float, float], float]] = []

    for tau_val in grid_points.tolist():
        tau = float(tau_val)
        tp, fn, fp, tn, precision, recall, f1, frr, retention = _compute_threshold_counts_and_rates(
            known, unseen, tau
        )
        is_feasible = bool(frr <= cap + 1e-12)
        grid_records.append(
            {
                "tau": tau,
                "novelty_f1": f1,
                "unseen_precision": precision,
                "unseen_recall": recall,
                "known_false_reject_rate": frr,
                "known_retention_rate": retention,
                "feasible": is_feasible,
                "tp_unseen": tp,
                "fn_unseen": fn,
                "fp_known": fp,
                "tn_known": tn,
            }
        )
        if is_feasible:
            obj = (round(f1, 12), round(recall, 12), -round(frr, 12), -tau)
            feasible_candidates.append((obj, tau))

    p05_clipped = float(
        np.clip(np.percentile(known, FALLBACK_KNOWN_PERCENTILE), grid_min, grid_max)
    )
    if n_unseen == 0:
        return p05_clipped, True, "NO_VAL_UNSEEN_SAMPLES", grid_records
    if not feasible_candidates:
        return p05_clipped, True, "NO_FEASIBLE_GRID_POINT_UNDER_REJECT_CAP", grid_records

    best_obj, best_tau = max(feasible_candidates, key=lambda item: item[0])
    _ = best_obj
    return float(best_tau), False, None, grid_records


def tune_tau_nov(
    val_known_sims: Sequence[float] | np.ndarray,
    val_unseen_sims: Sequence[float] | np.ndarray,
    grid_min: float = TAU_GRID_MIN,
    grid_max: float = TAU_GRID_MAX,
    grid_step: float = TAU_GRID_STEP,
    max_known_reject_rate: float = DEFAULT_MAX_KNOWN_REJECT_RATE,
    sensitivity_caps: Sequence[float] = SENSITIVITY_REJECT_CAPS,
) -> NoveltyTuningResult:
    """Tune tau_nov over constrained grid maximizing Novelty F1 under false-reject cap."""
    known = _validate_similarity_array(val_known_sims, "val_known_sims", allow_empty=False)
    unseen = _validate_similarity_array(val_unseen_sims, "val_unseen_sims", allow_empty=True)

    g_min = _validate_tau(grid_min, "grid_min")
    g_max = _validate_tau(grid_max, "grid_max")
    if g_min >= g_max:
        raise ValueError(f"grid_min ({g_min}) must be < grid_max ({g_max})")

    if (
        isinstance(grid_step, bool)
        or not isinstance(grid_step, numbers.Real)
        or not math.isfinite(float(grid_step))
        or float(grid_step) <= 0.0
        or float(grid_step) > 0.5
    ):
        raise ValueError(f"grid_step must be in (0.0, 0.5], got {grid_step!r}")
    g_step = float(grid_step)

    if (
        isinstance(max_known_reject_rate, bool)
        or not isinstance(max_known_reject_rate, numbers.Real)
        or not math.isfinite(float(max_known_reject_rate))
        or float(max_known_reject_rate) < 0.0
        or float(max_known_reject_rate) > 1.0
    ):
        raise ValueError(
            f"max_known_reject_rate must be in [0.0, 1.0], got {max_known_reject_rate!r}"
        )
    max_reject = float(max_known_reject_rate)

    grid_points = np.round(np.arange(g_min, g_max + g_step * 0.5, g_step), 4)
    grid_points = grid_points[grid_points <= round(g_max, 4) + 1e-12]
    if len(grid_points) < 1:
        raise ValueError("Grid produced zero evaluation points")

    best_tau, used_fallback, fallback_reason, grid_records = _select_tau_for_cap(
        known=known,
        unseen=unseen,
        grid_points=grid_points,
        cap=max_reject,
        grid_min=g_min,
        grid_max=g_max,
    )
    grid_df = pd.DataFrame(grid_records, columns=GRID_DF_COLUMNS)
    best_eval = evaluate_novelty_at_threshold(known, unseen, best_tau)

    sensitivity_rows: list[dict[str, Any]] = []
    for raw_cap in sensitivity_caps:
        if (
            isinstance(raw_cap, bool)
            or not isinstance(raw_cap, numbers.Real)
            or not math.isfinite(float(raw_cap))
            or float(raw_cap) < 0.0
            or float(raw_cap) > 1.0
        ):
            raise ValueError(f"sensitivity cap must be in [0.0, 1.0], got {raw_cap!r}")
        cap = float(raw_cap)
        cap_tau, cap_fallback, _, _ = _select_tau_for_cap(
            known=known,
            unseen=unseen,
            grid_points=grid_points,
            cap=cap,
            grid_min=g_min,
            grid_max=g_max,
        )
        cap_eval = evaluate_novelty_at_threshold(known, unseen, cap_tau)
        sensitivity_rows.append(
            {
                "max_known_reject_rate": cap,
                "tau_nov": float(cap_tau),
                "used_fallback": bool(cap_fallback),
                "novelty_f1": float(cap_eval.novelty_f1),
                "unseen_precision": float(cap_eval.unseen_precision),
                "unseen_recall": float(cap_eval.unseen_recall),
                "known_false_reject_rate": float(cap_eval.known_false_reject_rate),
            }
        )
    sensitivity_df = pd.DataFrame(sensitivity_rows, columns=SENSITIVITY_DF_COLUMNS)

    return NoveltyTuningResult(
        tau_nov=float(best_tau),
        max_known_reject_rate=max_reject,
        used_fallback=used_fallback,
        fallback_reason=fallback_reason,
        best_eval=best_eval,
        grid_df=grid_df,
        sensitivity_df=sensitivity_df,
    )


class NoveltyGate:
    """Cosine-threshold novelty gate flagging m(x) < tau_nov as EMERGING_CANDIDATE."""

    def __init__(
        self,
        centroids: np.ndarray,
        tau_nov: float,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        arr = np.asarray(centroids)
        validated = validate_unit_embeddings(arr, len(arr))
        if validated.shape[0] < 2:
            raise ValueError(
                f"NoveltyGate requires at least 2 unit centroids, got {validated.shape[0]}"
            )
        self.centroids_: np.ndarray = validated.astype(np.float32, copy=True)
        self.tau_nov: float = _validate_tau(tau_nov, "tau_nov")
        self.metadata: dict[str, Any] = dict(metadata or {})

    def score_vector(self, vec: np.ndarray) -> tuple[float, bool]:
        """Return (max_centroid_sim, is_novel) for a (384,) or (1, 384) unit vector."""
        arr = np.asarray(vec)
        if arr.dtype == bool or not np.issubdtype(arr.dtype, np.number):
            raise ValueError(f"Expected numeric vector, got dtype {arr.dtype}")

        if arr.ndim == 1:
            if arr.shape != (EMBEDDING_DIM,):
                raise ValueError(f"Expected shape ({EMBEDDING_DIM},), got {arr.shape}")
            vec_1d = arr
        elif arr.ndim == 2:
            if arr.shape != (1, EMBEDDING_DIM):
                raise ValueError(f"Expected shape (1, {EMBEDDING_DIM}), got {arr.shape}")
            vec_1d = arr[0]
        else:
            raise ValueError(f"Expected 1D or 2D vector, got ndim={arr.ndim}")

        vec_f64 = vec_1d.astype(np.float64)
        if not bool(np.all(np.isfinite(vec_f64))):
            raise ValueError("Input vector contains NaN or Inf")
        norm = float(np.linalg.norm(vec_f64))
        if not bool(np.isclose(norm, 1.0, atol=1e-5)):
            raise ValueError(f"Input vector is not unit L2 normalized (norm={norm:.6g})")

        sims = np.clip(self.centroids_.astype(np.float64) @ vec_f64, -1.0, 1.0)
        max_sim = float(np.max(sims))
        return max_sim, bool(max_sim < self.tau_nov)

    def score_batch(self, X_emb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (max_sims, is_novel_mask) for a batch of unit embeddings."""
        max_sims = compute_max_centroid_similarities(X_emb, self.centroids_)
        return max_sims, (max_sims < self.tau_nov)

    def is_novel(self, vec: np.ndarray) -> bool:
        """Convenience predicate for Phase 4 Gate 1 (EMERGING_CANDIDATE)."""
        return self.score_vector(vec)[1]

    def save_json(self, path: Path | str) -> Path:
        """Atomically persist novelty threshold and cluster-locked metadata to JSON."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(".tmp.json")
        payload = {
            "schema_version": NOVELTY_SCHEMA_VERSION,
            "tau_nov": float(self.tau_nov),
            "n_clusters": int(self.centroids_.shape[0]),
            "embedding_model_name": EMBEDDING_MODEL_NAME,
            "embedding_dim": int(EMBEDDING_DIM),
            "metadata": dict(self.metadata),
        }
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp_path, out_path)
        return out_path

    @classmethod
    def load_json(
        cls,
        path: Path | str,
        centroids: np.ndarray,
    ) -> NoveltyGate:
        """Load NoveltyGate JSON and strictly verify schema, model, dim, and n_clusters."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Invalid NoveltyGate JSON root object")

        if payload.get("schema_version") != NOVELTY_SCHEMA_VERSION:
            raise ValueError(
                f"Incompatible schema_version '{payload.get('schema_version')}', "
                f"expected '{NOVELTY_SCHEMA_VERSION}'"
            )
        if payload.get("embedding_model_name") != EMBEDDING_MODEL_NAME:
            raise ValueError(
                f"Embedding model mismatch: '{payload.get('embedding_model_name')}' "
                f"!= '{EMBEDDING_MODEL_NAME}'"
            )
        if payload.get("embedding_dim") != EMBEDDING_DIM:
            raise ValueError(
                f"Embedding dim mismatch: {payload.get('embedding_dim')} != {EMBEDDING_DIM}"
            )

        gate = cls(
            centroids=centroids,
            tau_nov=float(payload["tau_nov"]),
            metadata=payload.get("metadata") or {},
        )
        if int(payload["n_clusters"]) != int(gate.centroids_.shape[0]):
            raise ValueError(
                f"Cluster count mismatch: JSON expects n_clusters={payload.get('n_clusters')}, "
                f"but centroids has K={gate.centroids_.shape[0]}"
            )
        return gate
