"""Multiclass calibration metrics, validation guards, and 300-DPI reliability plotting."""

from __future__ import annotations

import numbers
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from config.settings import IT_DEPARTMENTS

CLASS_NAMES: tuple[str, ...] = IT_DEPARTMENTS
CLASS_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(CLASS_NAMES)}
EPS_LOG_LOSS: float = 1e-15
PROBA_SUM_TOL: float = 1e-5

_OKABE_ITO_COLORS: tuple[str, ...] = (
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#56B4E9",
)
_MARKERS: tuple[str, ...] = ("o", "s", "^", "D", "v", "P")


@dataclass(frozen=True)
class CalibrationBin:
    """Statistics for one equal-width top-1 confidence calibration bin."""

    bin_index: int
    bin_lower: float
    bin_upper: float
    count: int
    proportion: float
    mean_confidence: float
    empirical_accuracy: float
    signed_gap: float
    abs_gap: float

    def to_dict(self) -> dict[str, int | float]:
        """Return bin metrics as a clean Python dictionary for CSV export."""
        return asdict(self)


@dataclass(frozen=True)
class CalibrationSummary:
    """Aggregate discrimination and calibration metrics for 3-class IT routing."""

    n_samples: int
    macro_f1: float
    accuracy: float
    brier_score: float
    log_loss_nll: float
    ece_10bin: float
    mce_10bin: float
    mean_top1_conf: float
    overconfidence_gap: float
    f1_IT_ACCESS: float
    f1_NETWORK: float
    f1_APPLICATION: float

    def to_dict(self) -> dict[str, int | float]:
        """Return summary metrics as a flat Python dictionary."""
        return asdict(self)


def encode_it_labels(y_labels: Sequence[str]) -> np.ndarray:
    """Encode IT department strings into canonical integer indices {0, 1, 2}."""
    labels_list = list(y_labels)
    if len(labels_list) == 0:
        raise ValueError("y_labels cannot be empty")

    encoded: list[int] = []
    invalid: list[object] = []
    for lbl in labels_list:
        if not isinstance(lbl, str) or lbl.strip() == "" or lbl not in CLASS_TO_IDX:
            invalid.append(lbl)
        else:
            encoded.append(CLASS_TO_IDX[lbl])

    if invalid:
        raise ValueError(
            f"Invalid IT department label(s): {invalid[:5]}; expected strictly {CLASS_NAMES}"
        )
    return np.asarray(encoded, dtype=np.int64)


def _validate_y_true_idx(
    y_true_idx: Sequence[int] | np.ndarray,
    n_classes: int = 3,
) -> np.ndarray:
    """Validate 1D integer target indices strictly in {0, ..., n_classes - 1}."""
    if isinstance(y_true_idx, np.ndarray):
        if y_true_idx.ndim != 1:
            raise ValueError(f"y_true_idx must be 1D, got shape {y_true_idx.shape}")
        if y_true_idx.dtype == bool or not np.issubdtype(y_true_idx.dtype, np.integer):
            raise ValueError(f"y_true_idx must be integer array, got dtype {y_true_idx.dtype}")
        arr = y_true_idx.astype(np.int64, copy=False)
    else:
        raw = list(y_true_idx)
        if len(raw) == 0:
            raise ValueError("y_true_idx cannot be empty")
        vals: list[int] = []
        for item in raw:
            if isinstance(item, bool) or not isinstance(item, numbers.Integral):
                raise ValueError(f"y_true_idx must contain integers, found {item!r}")
            vals.append(int(item))
        arr = np.asarray(vals, dtype=np.int64)

    if len(arr) == 0:
        raise ValueError("y_true_idx cannot be empty")
    if int(np.min(arr)) < 0 or int(np.max(arr)) >= n_classes:
        raise ValueError(f"y_true_idx values must be in [0, {n_classes - 1}]")
    return arr


def validate_proba_matrix(
    proba: np.ndarray,
    expected_rows: int,
    n_classes: int = 3,
) -> np.ndarray:
    """Validate probability matrix shape, finiteness, bounds, and unit row sums."""
    if expected_rows <= 0:
        raise ValueError(f"expected_rows must be > 0, got {expected_rows}")

    try:
        arr = np.asarray(proba, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"proba cannot be converted to float64 matrix: {exc}") from exc

    if arr.ndim != 2 or arr.shape != (expected_rows, n_classes):
        raise ValueError(
            f"Expected probability matrix shape ({expected_rows}, {n_classes}), got {arr.shape}"
        )
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("Probability matrix contains NaN or Inf")

    min_val = float(np.min(arr))
    max_val = float(np.max(arr))
    if min_val < -1e-9 or max_val > 1.0 + 1e-9:
        raise ValueError(
            f"Probabilities out of [0, 1] bounds: min={min_val:.6g}, max={max_val:.6g}"
        )

    max_sum_err = float(np.max(np.abs(np.sum(arr, axis=1) - 1.0)))
    if max_sum_err > PROBA_SUM_TOL:
        raise ValueError(
            f"Probability rows do not sum to 1.0 within {PROBA_SUM_TOL} (max error={max_sum_err:.6g})"
        )

    clipped = np.clip(arr, 0.0, 1.0)
    row_sums = np.sum(clipped, axis=1, keepdims=True)
    return clipped / row_sums


def compute_multiclass_brier(
    y_true_idx: Sequence[int] | np.ndarray,
    proba: np.ndarray,
) -> float:
    """Compute multiclass Brier Score in [0.0, 2.0] (lower is better)."""
    y = _validate_y_true_idx(y_true_idx, len(CLASS_NAMES))
    p = validate_proba_matrix(proba, len(y), len(CLASS_NAMES))
    y_onehot = np.eye(len(CLASS_NAMES), dtype=np.float64)[y]
    return float(np.mean(np.sum((p - y_onehot) ** 2, axis=1)))


def compute_multiclass_log_loss(
    y_true_idx: Sequence[int] | np.ndarray,
    proba: np.ndarray,
) -> float:
    """Compute multiclass negative log-likelihood with EPS_LOG_LOSS clipping."""
    y = _validate_y_true_idx(y_true_idx, len(CLASS_NAMES))
    p = validate_proba_matrix(proba, len(y), len(CLASS_NAMES))
    p_true = np.clip(p[np.arange(len(y)), y], EPS_LOG_LOSS, 1.0)
    return float(-np.mean(np.log(p_true)))


def compute_top1_ece(
    y_true_idx: Sequence[int] | np.ndarray,
    proba: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, float, list[CalibrationBin]]:
    """Compute top-1 Expected Calibration Error, MCE, and equal-width bin breakdown."""
    if isinstance(n_bins, bool) or not isinstance(n_bins, numbers.Integral) or int(n_bins) < 2:
        raise ValueError(f"n_bins must be an integer >= 2, got {n_bins!r}")
    n_bins_int = int(n_bins)

    y = _validate_y_true_idx(y_true_idx, len(CLASS_NAMES))
    n_samples = len(y)
    p = validate_proba_matrix(proba, n_samples, len(CLASS_NAMES))

    conf = np.clip(np.max(p, axis=1), 0.0, 1.0)
    pred = np.argmax(p, axis=1)
    correct = (pred == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins_int + 1)

    bins: list[CalibrationBin] = []
    for idx in range(n_bins_int):
        lower = float(edges[idx])
        upper = float(edges[idx + 1])
        if idx == 0:
            mask = (conf >= lower) & (conf <= upper)
        else:
            mask = (conf > lower) & (conf <= upper)

        count = int(np.sum(mask))
        proportion = float(count / n_samples)
        if count == 0:
            mean_conf = float("nan")
            emp_acc = float("nan")
            signed_gap = 0.0
            abs_gap = 0.0
        else:
            mean_conf = float(np.mean(conf[mask]))
            emp_acc = float(np.mean(correct[mask]))
            signed_gap = float(mean_conf - emp_acc)
            abs_gap = float(abs(signed_gap))

        bins.append(
            CalibrationBin(
                bin_index=idx,
                bin_lower=lower,
                bin_upper=upper,
                count=count,
                proportion=proportion,
                mean_confidence=mean_conf,
                empirical_accuracy=emp_acc,
                signed_gap=signed_gap,
                abs_gap=abs_gap,
            )
        )

    assert sum(b.count for b in bins) == n_samples
    ece = float(sum(b.proportion * b.abs_gap for b in bins))
    mce = float(max((b.abs_gap for b in bins if b.count > 0), default=0.0))
    return ece, mce, bins


def compute_confusion_matrix_df(
    y_labels: Sequence[str],
    proba: np.ndarray,
) -> pd.DataFrame:
    """Return fixed 3x3 confusion matrix DataFrame in canonical CLASS_NAMES order."""
    y_idx = encode_it_labels(y_labels)
    p = validate_proba_matrix(proba, len(y_idx), len(CLASS_NAMES))
    pred_idx = np.argmax(p, axis=1)
    cm = confusion_matrix(y_idx, pred_idx, labels=[0, 1, 2])
    return pd.DataFrame(
        cm,
        index=[f"true_{c}" for c in CLASS_NAMES],
        columns=[f"pred_{c}" for c in CLASS_NAMES],
    )


def evaluate_calibration_suite(
    y_labels: Sequence[str],
    proba: np.ndarray,
    n_bins: int = 10,
) -> tuple[CalibrationSummary, list[CalibrationBin], pd.DataFrame]:
    """Run full classification + calibration evaluation suite on 3-class IT probabilities."""
    y_idx = encode_it_labels(y_labels)
    n_samples = len(y_idx)
    p = validate_proba_matrix(proba, n_samples, len(CLASS_NAMES))

    ece, mce, bins = compute_top1_ece(y_idx, p, n_bins=n_bins)
    brier = compute_multiclass_brier(y_idx, p)
    nll = compute_multiclass_log_loss(y_idx, p)

    pred_idx = np.argmax(p, axis=1)
    accuracy = float(accuracy_score(y_idx, pred_idx))
    per_class_f1 = f1_score(y_idx, pred_idx, labels=[0, 1, 2], average=None, zero_division=0)
    macro_f1 = float(f1_score(y_idx, pred_idx, labels=[0, 1, 2], average="macro", zero_division=0))

    mean_conf = float(np.mean(np.clip(np.max(p, axis=1), 0.0, 1.0)))
    overconf_gap = float(mean_conf - accuracy)
    cm_df = compute_confusion_matrix_df(y_labels, p)

    summary = CalibrationSummary(
        n_samples=n_samples,
        macro_f1=macro_f1,
        accuracy=accuracy,
        brier_score=brier,
        log_loss_nll=nll,
        ece_10bin=ece,
        mce_10bin=mce,
        mean_top1_conf=mean_conf,
        overconfidence_gap=overconf_gap,
        f1_IT_ACCESS=float(per_class_f1[0]),
        f1_NETWORK=float(per_class_f1[1]),
        f1_APPLICATION=float(per_class_f1[2]),
    )
    return summary, bins, cm_df


def plot_reliability_diagram(
    models_eval: dict[str, tuple[np.ndarray, np.ndarray]],
    out_path: Path | str,
    n_bins: int = 10,
    title: str = "Reliability Diagram — 3-Department IT Classification",
    subtitle: str | None = None,
) -> Path:
    """Render a 300-DPI headless 2-panel reliability & confidence density diagram."""
    if not models_eval:
        raise ValueError("models_eval cannot be empty")
    if isinstance(n_bins, bool) or not isinstance(n_bins, numbers.Integral) or int(n_bins) < 2:
        raise ValueError(f"n_bins must be >= 2, got {n_bins!r}")
    n_bins_int = int(n_bins)

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax_top, ax_bot) = plt.subplots(
        2,
        1,
        figsize=(8.0, 7.8),
        dpi=300,
        sharex=True,
        gridspec_kw={"height_ratios": [3.2, 1.1], "hspace": 0.14},
    )
    try:
        ax_top.plot(
            [0.0, 1.0],
            [0.0, 1.0],
            linestyle="--",
            color="#333333",
            linewidth=1.3,
            label="Perfect Calibration",
            zorder=1,
        )

        n_models = len(models_eval)
        bin_width = 1.0 / n_bins_int
        bar_group_width = bin_width * 0.78
        bar_width = bar_group_width / max(1, n_models)
        ticks = np.linspace(0.0, 1.0, 11)

        for idx, (label, (y_raw, p_raw)) in enumerate(models_eval.items()):
            y = _validate_y_true_idx(y_raw, len(CLASS_NAMES))
            p = validate_proba_matrix(p_raw, len(y), len(CLASS_NAMES))
            ece, _, bins = compute_top1_ece(y, p, n_bins=n_bins_int)
            brier = compute_multiclass_brier(y, p)
            nll = compute_multiclass_log_loss(y, p)

            color = _OKABE_ITO_COLORS[idx % len(_OKABE_ITO_COLORS)]
            marker = _MARKERS[idx % len(_MARKERS)]

            non_empty = [b for b in bins if b.count > 0]
            xs = [b.mean_confidence for b in non_empty]
            ys = [b.empirical_accuracy for b in non_empty]

            ax_top.plot(
                xs,
                ys,
                marker=marker,
                markersize=6.0,
                linewidth=2.0,
                color=color,
                label=f"{label} (ECE={ece:.3f}, Brier={brier:.3f}, NLL={nll:.3f})",
                zorder=2 + idx,
            )

            centers = np.array([(b.bin_lower + b.bin_upper) * 0.5 for b in bins], dtype=np.float64)
            offset = (idx - (n_models - 1) / 2.0) * bar_width
            shares = [b.proportion for b in bins]
            ax_bot.bar(
                centers + offset,
                shares,
                width=bar_width * 0.92,
                color=color,
                alpha=0.85,
                edgecolor="#222222",
                linewidth=0.4,
                label=label,
            )

        ax_top.set_xlim(-0.02, 1.02)
        ax_top.set_ylim(-0.02, 1.02)
        ax_top.set_xticks(ticks)
        ax_top.set_yticks(ticks)
        ax_top.grid(True, linestyle=":", alpha=0.25)
        ax_top.set_ylabel("Empirical Accuracy", fontsize=11)
        ax_top.legend(loc="upper left", fontsize=8.5, framealpha=0.92)

        if subtitle:
            fig.suptitle(title, fontsize=13, fontweight="bold", y=0.97)
            ax_top.set_title(subtitle, fontsize=10, pad=8, color="#333333")
        else:
            ax_top.set_title(title, fontsize=12, fontweight="bold", pad=10)

        ax_bot.set_xlim(-0.02, 1.02)
        ax_bot.set_xticks(ticks)
        ax_bot.grid(True, axis="y", linestyle=":", alpha=0.25)
        ax_bot.set_xlabel("Mean Predicted Confidence", fontsize=11)
        ax_bot.set_ylabel("Sample Share", fontsize=10)

        fig.savefig(out_file, dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)

    return out_file
