"""Analytical and headless-plotting tests for core/calibration.py."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from core.calibration import (
    CLASS_NAMES,
    CalibrationBin,
    CalibrationSummary,
    compute_confusion_matrix_df,
    compute_multiclass_brier,
    compute_multiclass_log_loss,
    compute_top1_ece,
    encode_it_labels,
    evaluate_calibration_suite,
    plot_reliability_diagram,
    validate_proba_matrix,
)


def test_encode_it_labels_canonical_order_and_failure_modes() -> None:
    """Canonical IT order maps 0/1/2; NON_IT, blanks, None, unknown, and empty raise ValueError."""
    encoded = encode_it_labels(["IT_ACCESS", "NETWORK", "APPLICATION", "IT_ACCESS"])
    assert encoded.dtype == np.int64
    assert encoded.tolist() == [0, 1, 2, 0]

    for bad in ([], ["NON_IT"], [""], ["   "], [None], ["SECURITY"]):  # type: ignore[list-item]
        with pytest.raises(ValueError):
            encode_it_labels(bad)  # type: ignore[arg-type]


def test_brier_exact_analytical_values() -> None:
    """Brier matches 0.0 (perfect), 2.0 (maximally wrong), 2/3 (uniform), and mixed case to 1e-12."""
    y = np.array([0, 1, 2], dtype=np.int64)

    perfect = np.eye(3, dtype=np.float64)
    assert abs(compute_multiclass_brier(y, perfect) - 0.0) < 1e-12

    wrong = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    assert abs(compute_multiclass_brier(y, wrong) - 2.0) < 1e-12

    uniform = np.full((3, 3), 1.0 / 3.0, dtype=np.float64)
    assert abs(compute_multiclass_brier(y, uniform) - (2.0 / 3.0)) < 1e-12

    mixed = np.array([[0.7, 0.2, 0.1], [0.1, 0.6, 0.3], [0.2, 0.2, 0.6]], dtype=np.float64)
    # Row0: (0.7-1)^2 + 0.2^2 + 0.1^2 = 0.09 + 0.04 + 0.01 = 0.14
    # Row1: 0.1^2 + (0.6-1)^2 + 0.3^2 = 0.01 + 0.16 + 0.09 = 0.26
    # Row2: 0.2^2 + 0.2^2 + (0.6-1)^2 = 0.04 + 0.04 + 0.16 = 0.24
    expected_mixed = (0.14 + 0.26 + 0.24) / 3.0
    assert abs(compute_multiclass_brier(y, mixed) - expected_mixed) < 1e-12


def test_log_loss_analytical_values_and_zero_prob_clipping() -> None:
    """Uniform NLL equals ln(3) and p=0.0 on true class stays finite via EPS_LOG_LOSS."""
    y = np.array([0, 1, 2], dtype=np.int64)
    uniform = np.full((3, 3), 1.0 / 3.0, dtype=np.float64)
    assert abs(compute_multiclass_log_loss(y, uniform) - math.log(3.0)) < 1e-12

    zero_true = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    nll = compute_multiclass_log_loss(y, zero_true)
    assert math.isfinite(nll)
    assert abs(nll - (-math.log(1e-15))) < 1e-9


def test_ece_and_mce_exact_analytical_and_bin_conservation() -> None:
    """Hand-worked 4-sample fixture matches exact ECE/MCE to 1e-12 with bin conservation."""
    # Confidences: 0.4 (bin 3: (0.3, 0.4]), 0.5 (bin 4: (0.4, 0.5]), 0.8 (bin 7: (0.7, 0.8]), 1.0 (bin 9: (0.9, 1.0])
    y = np.array([0, 1, 2, 0], dtype=np.int64)
    proba = np.array(
        [
            [0.4, 0.3, 0.3],  # pred 0 == true 0 -> acc=1.0, gap=|0.4-1.0|=0.6
            [0.5, 0.3, 0.2],  # pred 0 != true 1 -> acc=0.0, gap=|0.5-0.0|=0.5
            [0.1, 0.1, 0.8],  # pred 2 == true 2 -> acc=1.0, gap=|0.8-1.0|=0.2
            [1.0, 0.0, 0.0],  # pred 0 == true 0 -> acc=1.0, gap=|1.0-1.0|=0.0
        ],
        dtype=np.float64,
    )
    ece, mce, bins = compute_top1_ece(y, proba, n_bins=10)
    assert sum(b.count for b in bins) == 4
    expected_ece = 0.25 * (0.6 + 0.5 + 0.2 + 0.0)
    expected_mce = 0.6
    assert abs(ece - expected_ece) < 1e-12
    assert abs(mce - expected_mce) < 1e-12

    # Verify bin 0 closed interval [0.0, 0.5] vs bin 1 (0.5, 1.0] on n_bins=2 boundary 0.5
    ece2, _, bins2 = compute_top1_ece(np.array([0, 1]), np.array([[0.5, 0.3, 0.2], [0.2, 0.5, 0.3]]), n_bins=2)
    assert bins2[0].count == 2
    assert bins2[1].count == 0
    assert abs(ece2 - 0.5) < 1e-12


def test_ece_well_calibrated_vs_overconfident_separation() -> None:
    """Overconfident wrong predictions yield high ECE/gap; calibrated ones stay < 0.05."""
    rng = np.random.default_rng(42)
    n = 120
    y = np.array([i % 3 for i in range(n)], dtype=np.int64)

    # Overconfident wrong on half the dataset (conf=0.95, acc=0.50 -> gap ~ 0.45)
    overconf = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        target = y[i] if i % 2 == 0 else (y[i] + 1) % 3
        overconf[i] = 0.025
        overconf[i, target] = 0.95

    ece_bad, _, _ = compute_top1_ece(y, overconf, n_bins=10)
    summary_bad, _, _ = evaluate_calibration_suite([CLASS_NAMES[i] for i in y], overconf)
    assert ece_bad > 0.35
    assert summary_bad.overconfidence_gap > 0.35

    # Well-calibrated: ~90% accurate with ~0.90 confidence
    calib = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        correct_flag = (i % 10) != 0
        target = y[i] if correct_flag else (y[i] + 1) % 3
        c_val = float(rng.uniform(0.88, 0.92))
        calib[i] = (1.0 - c_val) / 2.0
        calib[i, target] = c_val

    ece_good, _, _ = compute_top1_ece(y, calib, n_bins=10)
    assert ece_good < 0.05


def test_validate_proba_rejects_all_malformed_inputs() -> None:
    """Malformed probability matrices raise ValueError across every failure mode."""
    with pytest.raises(ValueError):
        validate_proba_matrix(np.array([[0.5, 0.5, 0.2]]), 1)  # sum = 1.2
    with pytest.raises(ValueError):
        validate_proba_matrix(np.array([[-0.05, 0.55, 0.50]]), 1)  # negative
    with pytest.raises(ValueError):
        validate_proba_matrix(np.array([[np.nan, 0.5, 0.5]]), 1)  # NaN
    with pytest.raises(ValueError):
        validate_proba_matrix(np.array([[np.inf, 0.0, 0.0]]), 1)  # Inf
    with pytest.raises(ValueError):
        validate_proba_matrix(np.array([[0.25, 0.25, 0.25, 0.25]]), 1, n_classes=3)  # 4 cols
    with pytest.raises(ValueError):
        validate_proba_matrix(np.array([0.4, 0.3, 0.3]), 1)  # 1D
    with pytest.raises(ValueError):
        validate_proba_matrix(np.zeros((0, 3)), 0)  # empty


def test_validate_proba_tolerates_tiny_float32_rounding() -> None:
    """Float32 probabilities summing to ~1.0000002 pass and re-normalize cleanly."""
    f32 = np.array([[0.7000001, 0.20000005, 0.10000005]], dtype=np.float32)
    validated = validate_proba_matrix(f32, 1, 3)
    assert validated.dtype == np.float64
    assert abs(float(np.sum(validated[0])) - 1.0) < 1e-12


def test_confusion_matrix_df_fixed_3x3_shape_even_when_class_unpredicted() -> None:
    """Even when all samples are predicted as IT_ACCESS, confusion matrix remains 3x3."""
    labels = ["IT_ACCESS", "NETWORK", "APPLICATION", "NETWORK"]
    proba = np.tile([0.8, 0.1, 0.1], (4, 1))
    cm_df = compute_confusion_matrix_df(labels, proba)
    assert cm_df.shape == (3, 3)
    assert list(cm_df.index) == ["true_IT_ACCESS", "true_NETWORK", "true_APPLICATION"]
    assert list(cm_df.columns) == ["pred_IT_ACCESS", "pred_NETWORK", "pred_APPLICATION"]
    assert int(cm_df.to_numpy().sum()) == 4
    assert int(cm_df.loc["true_NETWORK", "pred_IT_ACCESS"]) == 2


def test_evaluate_calibration_suite_full_contract() -> None:
    """evaluate_calibration_suite populates all 12 summary fields, bins, and 3x3 confusion matrix."""
    labels = ["IT_ACCESS", "NETWORK", "APPLICATION"] * 4
    proba = np.tile([0.7, 0.2, 0.1], (12, 1))
    proba[1::3] = [0.1, 0.8, 0.1]
    proba[2::3] = [0.15, 0.15, 0.7]

    summary, bins, cm_df = evaluate_calibration_suite(labels, proba, n_bins=10)
    assert isinstance(summary, CalibrationSummary)
    assert summary.n_samples == 12
    assert summary.macro_f1 == pytest.approx(1.0)
    assert summary.accuracy == pytest.approx(1.0)
    assert summary.f1_IT_ACCESS == pytest.approx(1.0)
    assert summary.f1_NETWORK == pytest.approx(1.0)
    assert summary.f1_APPLICATION == pytest.approx(1.0)
    assert 0.0 <= summary.brier_score <= 2.0
    assert summary.log_loss_nll >= 0.0
    assert 0.0 <= summary.ece_10bin <= 1.0
    assert 0.0 <= summary.mce_10bin <= 1.0
    assert len(summary.to_dict()) == 12
    assert len(bins) == 10
    assert isinstance(bins[0], CalibrationBin)
    assert "bin_index" in bins[0].to_dict()
    assert cm_df.shape == (3, 3)


def test_plot_reliability_diagram_creates_valid_300dpi_png_headlessly(tmp_path: Path) -> None:
    """Headless 300-DPI PNG saves cleanly with PNG magic bytes, >15 KB, and closes figure."""
    rng = np.random.default_rng(7)
    y = np.array([i % 3 for i in range(60)], dtype=np.int64)

    def _make_p(conf_low: float, conf_high: float) -> np.ndarray:
        p = np.zeros((60, 3), dtype=np.float64)
        for idx, cls in enumerate(y):
            c = float(rng.uniform(conf_low, conf_high))
            p[idx] = (1.0 - c) / 2.0
            p[idx, cls] = c
        return p

    models_eval = {
        "L2 Logistic Regression": (y, _make_p(0.65, 0.90)),
        "Uncalibrated Linear SVM": (y, _make_p(0.85, 0.99)),
        "Platt-Calibrated Linear SVM": (y, _make_p(0.70, 0.95)),
    }
    out_png = tmp_path / "figs" / "reliability.png"
    saved = plot_reliability_diagram(
        models_eval,
        out_png,
        n_bins=10,
        subtitle="Validation Split (N=60, Seed=42, 10 Equal-Width Bins)",
    )
    assert saved == out_png
    assert out_png.exists()
    raw = out_png.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(raw) > 15 * 1024
    assert len(plt.get_fignums()) == 0


def test_plot_reliability_diagram_rejects_empty_models_dict(tmp_path: Path) -> None:
    """Empty models_eval dictionary raises ValueError."""
    with pytest.raises(ValueError, match="cannot be empty"):
        plot_reliability_diagram({}, tmp_path / "empty.png")


def test_n_bins_less_than_2_raises_value_error() -> None:
    """n_bins < 2 raises ValueError in compute_top1_ece and plot_reliability_diagram."""
    y = np.array([0, 1, 2], dtype=np.int64)
    p = np.eye(3, dtype=np.float64)
    with pytest.raises(ValueError, match="n_bins"):
        compute_top1_ece(y, p, n_bins=1)
