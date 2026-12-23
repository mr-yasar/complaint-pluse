"""Zero-blind-spot 7-signal closed-loop drift governance engine (PSI, JSD, KS/W1, MK-MMD2, C2ST, ATC, Override, Page-Hinkley)."""

from __future__ import annotations

import hashlib
import json
import math
import numbers
import os
import sqlite3
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import binomtest, chi2_contingency, ks_2samp, mannwhitneyu, wasserstein_distance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from config.settings import IT_DEPARTMENTS
from core.routing_eval import clopper_pearson_risk_bounds, holm_bonferroni_adjust
from core.spike_detector import get_active_spike_levels_from_sqlite

DRIFT_STATUS_HEALTHY: str = "HEALTHY"
DRIFT_STATUS_WATCH: str = "WATCH"
DRIFT_STATUS_OUTAGE_SKEW: str = "TRANSIENT_OUTAGE_SKEW"
DRIFT_STATUS_GRADUAL_DRIFT: str = "GRADUAL_DRIFT_DETECTED"
DRIFT_STATUS_RETRAIN: str = "RETRAIN_RECOMMENDED"
DRIFT_STATUS_RETRAIN_CONFIRMED: str = "RETRAIN_CONFIRMED"
DRIFT_STATUS_INSUFFICIENT: str = "INSUFFICIENT_SAMPLE"

VALID_DRIFT_STATUSES: frozenset[str] = frozenset(
    {
        DRIFT_STATUS_HEALTHY,
        DRIFT_STATUS_WATCH,
        DRIFT_STATUS_OUTAGE_SKEW,
        DRIFT_STATUS_GRADUAL_DRIFT,
        DRIFT_STATUS_RETRAIN,
        DRIFT_STATUS_RETRAIN_CONFIRMED,
        DRIFT_STATUS_INSUFFICIENT,
    }
)
VALID_RETRAIN_SCOPES: frozenset[str] = frozenset(
    {
        "NONE",
        "MONITOR_OUTAGE_RECOVERY",
        "CALIBRATE_THRESHOLDS_ONLY",
        "ADD_EMERGING_CLUSTER_AND_RULES",
        "FULL_PIPELINE_RETRAIN",
    }
)
PSI_BAND_STABLE: str = "STABLE"
PSI_BAND_MODERATE: str = "MODERATE_DRIFT"
PSI_BAND_CRITICAL: str = "CRITICAL_DRIFT"
DRIFT_BASELINE_SCHEMA_VERSION: str = "drift_baseline_v3"
MAX_BASELINE_BYTES: int = 180 * 1024

_STATUS_RANK: dict[str, int] = {
    DRIFT_STATUS_HEALTHY: 0,
    DRIFT_STATUS_INSUFFICIENT: 0,
    DRIFT_STATUS_OUTAGE_SKEW: 1,
    DRIFT_STATUS_WATCH: 2,
    DRIFT_STATUS_GRADUAL_DRIFT: 3,
    DRIFT_STATUS_RETRAIN: 4,
    DRIFT_STATUS_RETRAIN_CONFIRMED: 5,
}
_OVERRIDE_ACTION_TOKENS: tuple[str, ...] = ("OVERRIDE", "REASSIGN", "DEPT_CHANGED", "ROUTING_CORRECTED")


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
    max_exclusive: float | None = None,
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
    if max_exclusive is not None and not (fv < max_exclusive):
        raise ValueError(f"Parameter '{name}' must be < {max_exclusive}, got {fv!r}")
    return fv


def _require_int(value: Any, name: str, *, min_inclusive: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"Parameter '{name}' must be an integer, got {value!r}")
    iv = int(value)
    if min_inclusive is not None and iv < min_inclusive:
        raise ValueError(f"Parameter '{name}' must be >= {min_inclusive}, got {iv!r}")
    return iv


def _canonical_sha256(payload: Mapping[str, Any]) -> str:
    clean = {k: v for k, v in payload.items() if k != "baseline_sha256"}
    raw = json.dumps(_json_safe(clean), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _atomic_write_compact_json(path: Path, payload: Mapping[str, Any], max_bytes: int | None = None) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_json_safe(dict(payload)), sort_keys=True, separators=(",", ":"))
    raw_bytes = text.encode("utf-8")
    if max_bytes is not None and len(raw_bytes) >= max_bytes:
        raise RuntimeError(f"Artifact exceeds size limit ({len(raw_bytes)} >= {max_bytes} bytes).")
    fd, tmp_name = tempfile.mkstemp(prefix=".drift_", suffix=".tmp", dir=str(out_path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(raw_bytes)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, out_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return out_path


@dataclass(frozen=True)
class DriftThresholds:
    """Validated thresholds for all 7 drift signals, Page-Hinkley, and persistence."""

    min_window_samples: int = 30
    psi_smoothing_eps: float = 1e-4
    cluster_psi_watch: float = 0.10
    cluster_psi_retrain: float = 0.25
    dept_psi_watch: float = 0.15
    dept_psi_retrain: float = 0.30
    dept_jsd_watch: float = 0.08
    dept_jsd_retrain: float = 0.18
    sim_drop_watch: float = 0.03
    sim_drop_retrain: float = 0.06
    sim_p10_drop_watch: float = 0.05
    sim_p10_drop_retrain: float = 0.10
    wasserstein_watch: float = 0.04
    wasserstein_retrain: float = 0.08
    ks_alpha_watch: float = 0.05
    ks_alpha_retrain: float = 0.01
    mmd_alpha_watch: float = 0.05
    mmd_alpha_retrain: float = 0.01
    mmd_stat_watch: float = 0.012
    mmd_stat_retrain: float = 0.035
    mmd_bandwidth_multipliers: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0)
    c2st_auc_watch: float = 0.62
    c2st_auc_retrain: float = 0.72
    c2st_alpha: float = 0.01
    c2st_top_k_outliers: int = 5
    frechet_watch: float = 0.35
    frechet_retrain: float = 0.75
    novelty_rate_watch: float = 0.12
    novelty_rate_retrain: float = 0.20
    novelty_binom_alpha: float = 0.01
    entropy_delta_watch: float = 0.08
    entropy_delta_retrain: float = 0.16
    human_review_delta_watch: float = 0.12
    human_review_delta_retrain: float = 0.22
    atc_acc_drop_watch: float = 0.05
    atc_acc_drop_retrain: float = 0.10
    override_rate_watch: float = 0.12
    override_rate_retrain: float = 0.22
    override_min_samples: int = 10
    override_binom_alpha: float = 0.01
    ph_delta: float = 0.015
    ph_lambda: float = 0.12
    persistence_windows_for_confirm: int = 2
    n_bootstrap_psi: int = 200
    n_mmd_permutations: int = 150
    seed: int = 42
    config_version: str = "drift_gov_v3"

    def __post_init__(self) -> None:
        _require_int(self.min_window_samples, "min_window_samples", min_inclusive=10)
        _require_real_float(self.psi_smoothing_eps, "psi_smoothing_eps", min_exclusive=0.0, max_inclusive=0.1)
        pairs = (
            ("cluster_psi", self.cluster_psi_watch, self.cluster_psi_retrain),
            ("dept_psi", self.dept_psi_watch, self.dept_psi_retrain),
            ("dept_jsd", self.dept_jsd_watch, self.dept_jsd_retrain),
            ("sim_drop", self.sim_drop_watch, self.sim_drop_retrain),
            ("sim_p10_drop", self.sim_p10_drop_watch, self.sim_p10_drop_retrain),
            ("wasserstein", self.wasserstein_watch, self.wasserstein_retrain),
            ("mmd_stat", self.mmd_stat_watch, self.mmd_stat_retrain),
            ("c2st_auc", self.c2st_auc_watch, self.c2st_auc_retrain),
            ("frechet", self.frechet_watch, self.frechet_retrain),
            ("novelty_rate", self.novelty_rate_watch, self.novelty_rate_retrain),
            ("entropy_delta", self.entropy_delta_watch, self.entropy_delta_retrain),
            ("human_review_delta", self.human_review_delta_watch, self.human_review_delta_retrain),
            ("atc_acc_drop", self.atc_acc_drop_watch, self.atc_acc_drop_retrain),
            ("override_rate", self.override_rate_watch, self.override_rate_retrain),
        )
        for label, w_val, r_val in pairs:
            wf = _require_real_float(w_val, f"{label}_watch", min_exclusive=0.0)
            rf = _require_real_float(r_val, f"{label}_retrain", min_exclusive=0.0)
            if not (wf < rf):
                raise ValueError(f"{label}_watch ({wf}) must be strictly < {label}_retrain ({rf}).")
        for alpha_name, a_w, a_r in (
            ("ks_alpha", self.ks_alpha_watch, self.ks_alpha_retrain),
            ("mmd_alpha", self.mmd_alpha_watch, self.mmd_alpha_retrain),
        ):
            aw = _require_real_float(a_w, f"{alpha_name}_watch", min_exclusive=0.0, max_exclusive=1.0)
            ar = _require_real_float(a_r, f"{alpha_name}_retrain", min_exclusive=0.0, max_exclusive=1.0)
            if not (ar <= aw):
                raise ValueError(f"{alpha_name}_retrain ({ar}) must be <= {alpha_name}_watch ({aw}).")
        _require_real_float(self.c2st_alpha, "c2st_alpha", min_exclusive=0.0, max_exclusive=1.0)
        _require_real_float(self.novelty_binom_alpha, "novelty_binom_alpha", min_exclusive=0.0, max_exclusive=1.0)
        _require_real_float(self.override_binom_alpha, "override_binom_alpha", min_exclusive=0.0, max_exclusive=1.0)
        _require_real_float(self.ph_delta, "ph_delta", min_inclusive=0.0)
        _require_real_float(self.ph_lambda, "ph_lambda", min_exclusive=0.0)
        _require_int(self.override_min_samples, "override_min_samples", min_inclusive=1)
        _require_int(self.c2st_top_k_outliers, "c2st_top_k_outliers", min_inclusive=1)
        _require_int(self.persistence_windows_for_confirm, "persistence_windows_for_confirm", min_inclusive=1)
        _require_int(self.n_bootstrap_psi, "n_bootstrap_psi", min_inclusive=20)
        _require_int(self.n_mmd_permutations, "n_mmd_permutations", min_inclusive=20)
        _require_int(self.seed, "seed", min_inclusive=0)
        if not self.mmd_bandwidth_multipliers:
            raise ValueError("mmd_bandwidth_multipliers cannot be empty.")
        for m in self.mmd_bandwidth_multipliers:
            _require_real_float(m, "mmd_bandwidth_multipliers", min_exclusive=0.0)

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(
            {k: list(v) if isinstance(v, tuple) else v for k, v in self.__dict__.items()}
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DriftThresholds:
        d = dict(data)
        if "mmd_bandwidth_multipliers" in d:
            d["mmd_bandwidth_multipliers"] = tuple(float(x) for x in d["mmd_bandwidth_multipliers"])
        return cls(**d)


def _fit_sign_canonical_pca(X: np.ndarray, max_dim: int = 16) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit centered SVD PCA subspace with deterministic sign canonicalization."""
    mat = np.asarray(X, dtype=np.float64)
    n, d = mat.shape
    k = max(1, min(int(max_dim), d, max(1, n - 1)))
    mean = np.mean(mat, axis=0)
    centered = mat - mean
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    comps = vt[:k].copy()
    for i in range(k):
        pivot = int(np.argmax(np.abs(comps[i])))
        if comps[i, pivot] < 0.0:
            comps[i] = -comps[i]
    proj = centered @ comps.T
    return mean, comps, proj


def _median_rbf_gamma(Z: np.ndarray) -> float:
    """Compute median-heuristic RBF kernel bandwidth gamma = 1 / (2 * median(D^2))."""
    if Z.shape[0] < 2:
        return 1.0
    d_sq = cdist(Z, Z, metric="sqeuclidean")
    iu = np.triu_indices(Z.shape[0], k=1)
    vals = d_sq[iu]
    pos = vals[vals > 1e-12]
    med = float(np.median(pos)) if pos.size > 0 else 1.0
    return float(1.0 / (2.0 * max(med, 1e-6)))


def calibrate_atc_threshold(
    val_scores: Sequence[float],
    val_correct: Sequence[int | bool],
) -> tuple[float, float]:
    """ICLR ATC threshold t such that mean(score < t) matches validation error rate."""
    s = np.asarray(val_scores, dtype=np.float64)
    c = np.asarray(val_correct, dtype=np.int64)
    if s.size == 0 or s.size != c.size:
        raise ValueError("val_scores and val_correct must be non-empty and equal length.")
    acc = float(np.mean(c == 1))
    err_rate = float(1.0 - acc)
    if err_rate <= 0.0:
        return float(np.min(s) - 1e-6), acc
    if err_rate >= 1.0:
        return float(np.max(s) + 1e-6), acc
    thresh = float(np.quantile(s, err_rate))
    return thresh, acc


def estimate_atc_accuracy(
    current_scores: Sequence[float],
    atc_threshold: float,
    baseline_accuracy: float,
) -> dict[str, Any]:
    """Estimate unlabeled window accuracy via ATC score threshold fraction."""
    s = np.asarray(current_scores, dtype=np.float64)
    if s.size == 0:
        return {
            "estimated_accuracy": float(baseline_accuracy),
            "baseline_accuracy": float(baseline_accuracy),
            "atc_acc_drop": 0.0,
            "atc_threshold": float(atc_threshold),
        }
    est_acc = float(np.mean(s >= float(atc_threshold)))
    drop = float(baseline_accuracy - est_acc)
    return {
        "estimated_accuracy": est_acc,
        "baseline_accuracy": float(baseline_accuracy),
        "atc_acc_drop": drop,
        "atc_threshold": float(atc_threshold),
    }


@dataclass(frozen=True)
class DriftBaseline:
    """Compact (<180 KB) tamper-proof JSON baseline for 7-signal drift governance."""

    schema_version: str
    model_version_tag: str
    n_clusters: int
    cluster_priors: list[float]
    cluster_labels: list[str]
    dept_priors: dict[str, float]
    sim_quantile_sketch: list[float]
    baseline_sim_mean: float
    baseline_sim_std: float
    baseline_sim_p10: float
    baseline_sim_median: float
    tau_nov: float
    baseline_novelty_rate: float
    baseline_mean_entropy: float
    baseline_human_review_rate: float
    baseline_override_rate: float
    train_sample_count: int
    pca_dim: int
    pca_mean: list[float]
    pca_components: list[list[float]]
    ref_pca_sketch: list[list[float]]
    ref_pca_mean: list[float]
    ref_pca_cov_diag: list[float]
    ref_mmd_base_gamma: float
    atc_score_key: str
    atc_threshold: float | None
    atc_baseline_accuracy: float | None
    created_utc: str
    baseline_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(dict(self.__dict__))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, verify_sha256: bool = True) -> DriftBaseline:
        if not isinstance(data, Mapping):
            raise ValueError("DriftBaseline payload must be a mapping.")
        if data.get("schema_version") != DRIFT_BASELINE_SCHEMA_VERSION:
            raise ValueError(
                f"Expected schema_version='{DRIFT_BASELINE_SCHEMA_VERSION}', got {data.get('schema_version')!r}"
            )
        if verify_sha256:
            expected = _canonical_sha256(data)
            actual = str(data.get("baseline_sha256", ""))
            if actual != expected:
                raise ValueError(
                    f"DriftBaseline SHA-256 tamper check failed: stored={actual}, computed={expected}."
                )
        return cls(
            schema_version=str(data["schema_version"]),
            model_version_tag=str(data["model_version_tag"]),
            n_clusters=int(data["n_clusters"]),
            cluster_priors=[float(x) for x in data["cluster_priors"]],
            cluster_labels=[str(x) for x in data["cluster_labels"]],
            dept_priors={str(k): float(v) for k, v in data["dept_priors"].items()},
            sim_quantile_sketch=[float(x) for x in data["sim_quantile_sketch"]],
            baseline_sim_mean=float(data["baseline_sim_mean"]),
            baseline_sim_std=float(data["baseline_sim_std"]),
            baseline_sim_p10=float(data["baseline_sim_p10"]),
            baseline_sim_median=float(data["baseline_sim_median"]),
            tau_nov=float(data["tau_nov"]),
            baseline_novelty_rate=float(data["baseline_novelty_rate"]),
            baseline_mean_entropy=float(data["baseline_mean_entropy"]),
            baseline_human_review_rate=float(data["baseline_human_review_rate"]),
            baseline_override_rate=float(data["baseline_override_rate"]),
            train_sample_count=int(data["train_sample_count"]),
            pca_dim=int(data["pca_dim"]),
            pca_mean=[float(x) for x in data["pca_mean"]],
            pca_components=[[float(x) for x in row] for row in data["pca_components"]],
            ref_pca_sketch=[[float(x) for x in row] for row in data["ref_pca_sketch"]],
            ref_pca_mean=[float(x) for x in data["ref_pca_mean"]],
            ref_pca_cov_diag=[float(x) for x in data["ref_pca_cov_diag"]],
            ref_mmd_base_gamma=float(data["ref_mmd_base_gamma"]),
            atc_score_key=str(data["atc_score_key"]),
            atc_threshold=None if data.get("atc_threshold") is None else float(data["atc_threshold"]),
            atc_baseline_accuracy=None if data.get("atc_baseline_accuracy") is None else float(data["atc_baseline_accuracy"]),
            created_utc=str(data["created_utc"]),
            baseline_sha256=str(data["baseline_sha256"]),
        )

    def save_json(self, path: Path | str) -> Path:
        return _atomic_write_compact_json(Path(path), self.to_dict(), max_bytes=MAX_BASELINE_BYTES)

    @classmethod
    def load_json(cls, path: Path | str) -> DriftBaseline:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw, verify_sha256=True)


def build_drift_baseline(
    *,
    model_version_tag: str,
    cluster_indices: Sequence[int],
    n_clusters: int,
    departments: Sequence[str],
    max_sims: Sequence[float],
    tau_nov: float,
    train_embeddings: np.ndarray | None = None,
    cluster_labels: Sequence[str] | None = None,
    novelty_rate: float | None = None,
    mean_entropy: float = 0.25,
    human_review_rate: float = 0.20,
    override_rate: float = 0.05,
    atc_val_scores: Sequence[float] | None = None,
    atc_val_correct: Sequence[int | bool] | None = None,
    atc_score_key: str = "top1_crs",
    pca_max_dim: int = 16,
    max_sketch_rows: int = 120,
    seed: int = 42,
) -> DriftBaseline:
    """Construct compact tamper-proof DriftBaseline from reference validation/train telemetry."""
    c_idx = np.asarray(cluster_indices, dtype=np.int64)
    sims = np.asarray(max_sims, dtype=np.float64)
    if c_idx.size == 0 or sims.size == 0 or len(departments) == 0:
        raise ValueError("Reference cluster_indices, departments, and max_sims must be non-empty.")

    k_c = _require_int(n_clusters, "n_clusters", min_inclusive=1)
    c_counts = np.bincount(c_idx[(c_idx >= 0) & (c_idx < k_c)], minlength=k_c).astype(np.float64)
    c_priors = ((c_counts + 1e-4) / float(np.sum(c_counts) + 1e-4 * k_c)).tolist()
    labels = (
        [str(x) for x in cluster_labels]
        if cluster_labels is not None
        else [f"Cluster_{i}" for i in range(k_c)]
    )

    d_counts = {d: float(sum(1 for x in departments if str(x) == d)) for d in IT_DEPARTMENTS}
    d_tot = float(sum(d_counts.values()))
    d_priors = {d: float((d_counts[d] + 1e-4) / (d_tot + 1e-4 * len(IT_DEPARTMENTS))) for d in IT_DEPARTMENTS}

    q_grid = np.linspace(0.0, 1.0, 200)
    sim_sketch = [round(float(x), 5) for x in np.quantile(sims, q_grid).tolist()]
    sim_mean = float(np.mean(sims))
    sim_std = float(np.std(sims, ddof=0))
    sim_p10 = float(np.quantile(sims, 0.10))
    sim_med = float(np.median(sims))
    base_nov = float(np.mean(sims < float(tau_nov))) if novelty_rate is None else float(novelty_rate)

    if train_embeddings is not None:
        X = np.asarray(train_embeddings, dtype=np.float64)
        pca_mean, pca_comps, proj = _fit_sign_canonical_pca(X, max_dim=pca_max_dim)
        rng = np.random.default_rng(int(seed))
        n_sk = min(int(max_sketch_rows), proj.shape[0])
        pick = np.sort(rng.choice(proj.shape[0], size=n_sk, replace=False))
        sketch = proj[pick]
        ref_pca_mean = np.mean(proj, axis=0)
        ref_pca_cov_diag = np.var(proj, axis=0, ddof=0) + 1e-4
        base_gamma = _median_rbf_gamma(sketch)
        pca_dim = int(pca_comps.shape[0])
        pca_mean_l = [round(float(v), 5) for v in pca_mean.tolist()]
        pca_comps_l = [[round(float(v), 5) for v in row] for row in pca_comps.tolist()]
        sketch_l = [[round(float(v), 4) for v in row] for row in sketch.tolist()]
        ref_m_l = [round(float(v), 5) for v in ref_pca_mean.tolist()]
        ref_c_l = [round(float(v), 5) for v in ref_pca_cov_diag.tolist()]
    else:
        pca_dim = 0
        pca_mean_l, pca_comps_l, sketch_l, ref_m_l, ref_c_l = [], [], [], [], []
        base_gamma = 1.0

    atc_thr: float | None = None
    atc_acc: float | None = None
    if atc_val_scores is not None and atc_val_correct is not None:
        atc_thr, atc_acc = calibrate_atc_threshold(atc_val_scores, atc_val_correct)

    draft_dict: dict[str, Any] = {
        "schema_version": DRIFT_BASELINE_SCHEMA_VERSION,
        "model_version_tag": str(model_version_tag),
        "n_clusters": k_c,
        "cluster_priors": [round(float(x), 6) for x in c_priors],
        "cluster_labels": labels,
        "dept_priors": {k: round(float(v), 6) for k, v in d_priors.items()},
        "sim_quantile_sketch": sim_sketch,
        "baseline_sim_mean": round(sim_mean, 6),
        "baseline_sim_std": round(sim_std, 6),
        "baseline_sim_p10": round(sim_p10, 6),
        "baseline_sim_median": round(sim_med, 6),
        "tau_nov": float(tau_nov),
        "baseline_novelty_rate": round(base_nov, 6),
        "baseline_mean_entropy": round(float(mean_entropy), 6),
        "baseline_human_review_rate": round(float(human_review_rate), 6),
        "baseline_override_rate": round(float(override_rate), 6),
        "train_sample_count": int(sims.size),
        "pca_dim": pca_dim,
        "pca_mean": pca_mean_l,
        "pca_components": pca_comps_l,
        "ref_pca_sketch": sketch_l,
        "ref_pca_mean": ref_m_l,
        "ref_pca_cov_diag": ref_c_l,
        "ref_mmd_base_gamma": round(float(base_gamma), 8),
        "atc_score_key": str(atc_score_key),
        "atc_threshold": round(float(atc_thr), 6) if atc_thr is not None else None,
        "atc_baseline_accuracy": round(float(atc_acc), 6) if atc_acc is not None else None,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    draft_dict["baseline_sha256"] = _canonical_sha256(draft_dict)
    return DriftBaseline.from_dict(draft_dict, verify_sha256=True)


def compute_psi_with_attribution(
    ref_priors: Sequence[float],
    cur_counts: Sequence[int | float],
    smoothing_eps: float = 1e-4,
) -> dict[str, Any]:
    """Compute Laplace-smoothed PSI + per-cluster contributions + Holm-Bonferroni binomial p-values."""
    p_raw = np.asarray(ref_priors, dtype=np.float64)
    c_raw = np.asarray(cur_counts, dtype=np.float64)
    if p_raw.size == 0 or p_raw.size != c_raw.size:
        raise ValueError("ref_priors and cur_counts must be non-empty and equal length.")
    k = p_raw.size
    eps = float(smoothing_eps)
    p = (p_raw + eps) / float(np.sum(p_raw) + eps * k)
    n_cur = int(round(float(np.sum(c_raw))))
    q = (c_raw + eps) / float(np.sum(c_raw) + eps * k)

    contribs = (q - p) * np.log(q / p)
    psi_total = float(np.sum(np.maximum(0.0, contribs)))

    raw_pvals: list[float] = []
    for i in range(k):
        if n_cur > 0:
            raw_pvals.append(float(binomtest(int(round(c_raw[i])), n_cur, float(p[i]), alternative="two-sided").pvalue))
        else:
            raw_pvals.append(1.0)
    holm_pvals = holm_bonferroni_adjust(raw_pvals)

    band = PSI_BAND_STABLE
    if psi_total >= 0.25:
        band = PSI_BAND_CRITICAL
    elif psi_total >= 0.10:
        band = PSI_BAND_MODERATE

    per_bin = [
        {
            "index": int(i),
            "ref_prob": float(p[i]),
            "cur_prob": float(q[i]),
            "cur_count": int(round(c_raw[i])),
            "psi_contrib": float(max(0.0, contribs[i])),
            "p_value": float(raw_pvals[i]),
            "p_holm": float(holm_pvals[i]),
        }
        for i in range(k)
    ]
    return {
        "psi": psi_total,
        "psi_band": band,
        "per_bin": per_bin,
    }


def compute_bootstrap_psi_ci(
    ref_priors: Sequence[float],
    cur_indices: Sequence[int],
    n_bins: int,
    smoothing_eps: float = 1e-4,
    n_bootstrap: int = 200,
    seed: int = 42,
) -> tuple[float, float]:
    """Deterministic percentile 95% bootstrap CI for cluster PSI."""
    arr = np.asarray(cur_indices, dtype=np.int64)
    arr = arr[(arr >= 0) & (arr < int(n_bins))]
    if arr.size == 0:
        return 0.0, 0.0
    p_raw = np.asarray(ref_priors, dtype=np.float64)
    p = (p_raw + smoothing_eps) / float(np.sum(p_raw) + smoothing_eps * int(n_bins))
    rng = np.random.default_rng(int(seed))
    vals: list[float] = []
    for _ in range(int(n_bootstrap)):
        samp = rng.choice(arr, size=arr.size, replace=True)
        cnt = np.bincount(samp, minlength=int(n_bins)).astype(np.float64)
        q = (cnt + smoothing_eps) / float(np.sum(cnt) + smoothing_eps * int(n_bins))
        vals.append(float(np.sum(np.maximum(0.0, (q - p) * np.log(q / p)))))
    lo, hi = np.percentile(vals, [2.5, 97.5]).tolist()
    return float(lo), float(hi)


def compute_jsd_base2(p: Sequence[float], q: Sequence[float]) -> float:
    """Symmetric base-2 Jensen-Shannon divergence strictly in [0.0, 1.0]."""
    pa = np.asarray(p, dtype=np.float64)
    qa = np.asarray(q, dtype=np.float64)
    if pa.size == 0 or pa.size != qa.size:
        raise ValueError("p and q must be non-empty equal-length distributions.")
    pa = pa / max(float(np.sum(pa)), 1e-12)
    qa = qa / max(float(np.sum(qa)), 1e-12)
    m = 0.5 * (pa + qa)

    def _kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 0.0
        return float(np.sum(a[mask] * np.log2(a[mask] / np.maximum(b[mask], 1e-15))))

    jsd = 0.5 * _kl(pa, m) + 0.5 * _kl(qa, m)
    return float(min(1.0, max(0.0, jsd)))


def compute_dept_chi_square(ref_counts: Sequence[float], cur_counts: Sequence[float]) -> tuple[float, float]:
    """Chi-square homogeneity test between reference and current department counts."""
    r = np.asarray(ref_counts, dtype=np.float64)
    c = np.asarray(cur_counts, dtype=np.float64)
    if np.sum(r) <= 0 or np.sum(c) <= 0:
        return 0.0, 1.0
    table = np.vstack([r, c])
    keep = np.sum(table, axis=0) > 0
    if int(np.sum(keep)) < 2:
        return 0.0, 1.0
    chi2, pval, _, _ = chi2_contingency(table[:, keep])
    return float(chi2), float(pval)


def compute_similarity_shift_stats(
    ref_sim_sketch: Sequence[float],
    cur_sims: Sequence[float],
    ref_mean: float,
    ref_p10: float,
) -> dict[str, Any]:
    """Two-sample KS, Wasserstein-1, mean drop, and P10 tail drop on max centroid similarity."""
    r = np.asarray(ref_sim_sketch, dtype=np.float64)
    c = np.asarray(cur_sims, dtype=np.float64)
    if r.size == 0 or c.size == 0:
        return {"ks_stat": 0.0, "ks_p_value": 1.0, "wasserstein_dist": 0.0, "sim_mean_drop": 0.0, "sim_p10_drop": 0.0, "cur_sim_mean": 0.0, "cur_sim_p10": 0.0}
    ks_res = ks_2samp(r, c)
    w1 = float(wasserstein_distance(r, c))
    c_mean = float(np.mean(c))
    c_p10 = float(np.quantile(c, 0.10))
    return {
        "ks_stat": float(ks_res.statistic),
        "ks_p_value": float(ks_res.pvalue),
        "wasserstein_dist": w1,
        "sim_mean_drop": float(ref_mean - c_mean),
        "sim_p10_drop": float(ref_p10 - c_p10),
        "cur_sim_mean": c_mean,
        "cur_sim_p10": c_p10,
    }


def compute_multikernel_rbf_mmd2(
    X_ref: np.ndarray,
    X_cur: np.ndarray,
    base_gamma: float,
    multipliers: Sequence[float] = (0.25, 0.5, 1.0, 2.0, 4.0),
    n_permutations: int = 150,
    seed: int = 42,
) -> dict[str, Any]:
    """5-scale unbiased Multi-Kernel RBF MK-MMD^2 + permutation test + diagonal Frechet distance."""
    Xr = np.asarray(X_ref, dtype=np.float64)
    Xc = np.asarray(X_cur, dtype=np.float64)
    n_r, n_c = Xr.shape[0], Xc.shape[0]
    if n_r < 2 or n_c < 2:
        return {"mk_mmd2_u": 0.0, "p_value": 1.0, "frechet_dist": 0.0}

    pooled = np.vstack([Xr, Xc])
    d_sq = cdist(pooled, pooled, metric="sqeuclidean")
    K = np.zeros_like(d_sq)
    for m in multipliers:
        K += np.exp(-float(base_gamma) * float(m) * d_sq)
    K /= float(len(multipliers))

    def _mmd2_u(idx_a: np.ndarray, idx_b: np.ndarray) -> float:
        na, nb = idx_a.size, idx_b.size
        Kaa = K[np.ix_(idx_a, idx_a)]
        Kbb = K[np.ix_(idx_b, idx_b)]
        Kab = K[np.ix_(idx_a, idx_b)]
        term_aa = (float(np.sum(Kaa)) - float(np.trace(Kaa))) / float(na * (na - 1))
        term_bb = (float(np.sum(Kbb)) - float(np.trace(Kbb))) / float(nb * (nb - 1))
        term_ab = 2.0 * float(np.mean(Kab))
        return term_aa + term_bb - term_ab

    obs = _mmd2_u(np.arange(n_r), np.arange(n_r, n_r + n_c))
    rng = np.random.default_rng(int(seed))
    total = n_r + n_c
    ge_count = 0
    for _ in range(int(n_permutations)):
        perm = rng.permutation(total)
        val = _mmd2_u(perm[:n_r], perm[n_r:])
        if val >= obs - 1e-12:
            ge_count += 1
    p_val = float((1 + ge_count) / (1 + int(n_permutations)))

    # Dimension-invariant RMS standardized diagonal Frechet distance
    mu_r, var_r = np.mean(Xr, axis=0), np.var(Xr, axis=0) + 1e-4
    mu_c, var_c = np.mean(Xc, axis=0), np.var(Xc, axis=0) + 1e-4
    mean_term = float(np.sum(((mu_r - mu_c) ** 2) / var_r))
    std_term = float(np.sum(((np.sqrt(var_r) - np.sqrt(var_c)) ** 2) / var_r))
    frechet = float(math.sqrt(max(0.0, (mean_term + std_term) / float(max(1, Xr.shape[1])))))
    return {
        "mk_mmd2_u": float(obs),
        "p_value": p_val,
        "frechet_dist": frechet,
    }


def compute_c2st_adversarial_validation(
    X_ref: np.ndarray,
    X_cur: np.ndarray,
    sample_ids: Sequence[str] | None = None,
    top_k: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """3-fold CV L2 LogisticRegression C2ST with Mann-Whitney U p-value and top-K outlier attribution."""
    Xr = np.asarray(X_ref, dtype=np.float64)
    Xc = np.asarray(X_cur, dtype=np.float64)
    n_r, n_c = Xr.shape[0], Xc.shape[0]
    if n_r < 6 or n_c < 6:
        return {"c2st_auc": 0.5, "c2st_p_value": 1.0, "top_drifted_samples": []}

    X_all = np.vstack([Xr, Xc])
    y_all = np.concatenate([np.zeros(n_r, dtype=np.int64), np.ones(n_c, dtype=np.int64)])
    n_splits = min(3, n_r, n_c)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
    oof = np.zeros(n_r + n_c, dtype=np.float64)

    for tr_i, va_i in skf.split(X_all, y_all):
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=300, random_state=int(seed))
        clf.fit(X_all[tr_i], y_all[tr_i])
        oof[va_i] = clf.predict_proba(X_all[va_i])[:, 1]

    auc = float(roc_auc_score(y_all, oof))
    oof_ref = oof[:n_r]
    oof_cur = oof[n_r:]
    mw_p = float(mannwhitneyu(oof_cur, oof_ref, alternative="greater").pvalue)

    cur_ids = [str(sample_ids[i]) for i in range(n_c)] if sample_ids is not None and len(sample_ids) == n_c else [f"cur_{i}" for i in range(n_c)]
    order = sorted(range(n_c), key=lambda i: (-round(float(oof_cur[i]), 12), cur_ids[i]))[: int(top_k)]
    top_out = [{"sample_id": cur_ids[i], "foreignness_prob": round(float(oof_cur[i]), 5)} for i in order]
    return {
        "c2st_auc": auc,
        "c2st_p_value": mw_p,
        "top_drifted_samples": top_out,
    }


def compute_novelty_surge_stats(
    n_novel: int,
    n_total: int,
    baseline_novelty_rate: float,
) -> dict[str, Any]:
    """Exact one-sided binomial novelty surge test + 95% Clopper-Pearson bounds."""
    nt = _require_int(n_total, "n_total", min_inclusive=0)
    nn = _require_int(n_novel, "n_novel", min_inclusive=0)
    if nt == 0:
        return {"n_novel": 0, "n_total": 0, "novelty_rate": 0.0, "p_value": 1.0, "ci_lcb_95": 0.0, "ci_ucb_95": 0.0}
    nn_clamped = min(nn, nt)
    rate = float(nn_clamped / nt)
    p0 = float(min(0.99, max(0.01, baseline_novelty_rate)))
    pval = float(binomtest(nn_clamped, nt, p0, alternative="greater").pvalue)
    lcb, ucb = clopper_pearson_risk_bounds(nn_clamped, nt, alpha=0.05)
    return {
        "n_novel": int(nn_clamped),
        "n_total": int(nt),
        "novelty_rate": rate,
        "p_value": pval,
        "ci_lcb_95": float(lcb),
        "ci_ucb_95": float(ucb),
    }


def compute_override_surge_stats(
    override_flags: Sequence[int | bool],
    baseline_override_rate: float,
    min_samples: int = 10,
) -> dict[str, Any]:
    """Closed-loop officer override surge test with minimum sample guard."""
    arr = np.asarray([int(bool(x)) for x in override_flags], dtype=np.int64)
    n_rev = int(arr.size)
    if n_rev < int(min_samples):
        return {
            "is_evaluated": False,
            "n_reviewed": n_rev,
            "n_overridden": int(np.sum(arr)) if n_rev > 0 else 0,
            "override_rate": float(np.mean(arr)) if n_rev > 0 else 0.0,
            "override_rate_delta": 0.0,
            "p_value": 1.0,
            "ci_lcb_95": 0.0,
            "ci_ucb_95": 0.0,
        }
    n_ov = int(np.sum(arr))
    rate = float(n_ov / n_rev)
    p0 = float(min(0.99, max(0.01, baseline_override_rate)))
    pval = float(binomtest(n_ov, n_rev, p0, alternative="greater").pvalue)
    lcb, ucb = clopper_pearson_risk_bounds(n_ov, n_rev, alpha=0.05)
    return {
        "is_evaluated": True,
        "n_reviewed": n_rev,
        "n_overridden": n_ov,
        "override_rate": rate,
        "override_rate_delta": float(rate - baseline_override_rate),
        "p_value": pval,
        "ci_lcb_95": float(lcb),
        "ci_ucb_95": float(ucb),
    }


def compute_page_hinkley_trace(
    severity_scores: Sequence[float],
    ph_delta: float = 0.015,
    ph_lambda: float = 0.12,
) -> dict[str, Any]:
    """Sequential Page-Hinkley cumulative-sum detector for slow-boil gradual drift."""
    trace: list[dict[str, Any]] = []
    u_val = 0.0
    m_min = 0.0
    sum_s = 0.0
    alarm = False
    alarm_idx: int | None = None

    for idx, raw_s in enumerate(severity_scores):
        s = float(raw_s)
        sum_s += s
        mean_t = sum_s / float(idx + 1)
        u_val = u_val + (s - mean_t - float(ph_delta))
        if u_val < m_min:
            m_min = u_val
        ph_t = float(u_val - m_min)
        triggered = bool(ph_t > float(ph_lambda))
        if triggered and not alarm:
            alarm = True
            alarm_idx = int(idx)
        trace.append(
            {
                "window_idx": int(idx),
                "score": round(s, 6),
                "running_mean": round(mean_t, 6),
                "ph_stat": round(ph_t, 6),
                "alarm": triggered,
            }
        )
    return {
        "trace": trace,
        "ph_alarm": alarm,
        "ph_alarm_window_idx": alarm_idx,
    }


@dataclass(frozen=True)
class DriftReport:
    """Immutable 7-signal governance assessment aligned with SQLite drift_snapshots."""

    window_label: str
    window_start_utc: str | None
    window_end_utc: str | None
    n_samples: int
    overall_status: str
    retrain_scope: str
    signal_statuses: dict[str, str]
    cluster_psi: float
    cluster_psi_ci95: tuple[float, float]
    cluster_psi_band: str
    cluster_attribution: list[dict[str, Any]]
    dept_psi: float
    dept_jsd: float
    dept_chi2_stat: float
    dept_chi2_p_value: float
    sim_shift: dict[str, Any]
    mmd_stats: dict[str, Any]
    c2st_stats: dict[str, Any]
    novelty_stats: dict[str, Any]
    atc_stats: dict[str, Any]
    mean_entropy: float
    entropy_delta: float
    human_review_rate: float
    human_review_delta: float
    override_stats: dict[str, Any]
    active_spike_cluster_ids: tuple[int, ...]
    outage_disambiguation_applied: bool
    non_spiking_cluster_psi: float | None
    triggered_reasons: tuple[str, ...]
    recommended_action: str
    explanation_text: str
    baseline_sha256: str
    config_version: str

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(
            {
                "window_label": self.window_label,
                "window_start_utc": self.window_start_utc,
                "window_end_utc": self.window_end_utc,
                "n_samples": int(self.n_samples),
                "overall_status": self.overall_status,
                "retrain_scope": self.retrain_scope,
                "signal_statuses": dict(self.signal_statuses),
                "cluster_psi": float(self.cluster_psi),
                "cluster_psi_ci95": [float(self.cluster_psi_ci95[0]), float(self.cluster_psi_ci95[1])],
                "cluster_psi_band": self.cluster_psi_band,
                "cluster_attribution": list(self.cluster_attribution),
                "dept_psi": float(self.dept_psi),
                "dept_jsd": float(self.dept_jsd),
                "dept_chi2_stat": float(self.dept_chi2_stat),
                "dept_chi2_p_value": float(self.dept_chi2_p_value),
                "sim_shift": dict(self.sim_shift),
                "mmd_stats": dict(self.mmd_stats),
                "c2st_stats": dict(self.c2st_stats),
                "novelty_stats": dict(self.novelty_stats),
                "atc_stats": dict(self.atc_stats),
                "mean_entropy": float(self.mean_entropy),
                "entropy_delta": float(self.entropy_delta),
                "human_review_rate": float(self.human_review_rate),
                "human_review_delta": float(self.human_review_delta),
                "override_stats": dict(self.override_stats),
                "active_spike_cluster_ids": list(self.active_spike_cluster_ids),
                "outage_disambiguation_applied": bool(self.outage_disambiguation_applied),
                "non_spiking_cluster_psi": self.non_spiking_cluster_psi,
                "triggered_reasons": list(self.triggered_reasons),
                "recommended_action": self.recommended_action,
                "explanation_text": self.explanation_text,
                "baseline_sha256": self.baseline_sha256,
                "config_version": self.config_version,
            }
        )

    def to_db_fields(self, model_version_id: int) -> dict[str, Any]:
        """Map directly onto schema.sql drift_snapshots table CHECK constraints."""
        if self.overall_status in (DRIFT_STATUS_HEALTHY, DRIFT_STATUS_INSUFFICIENT, DRIFT_STATUS_OUTAGE_SKEW):
            db_status = "NORMAL"
        elif self.overall_status == DRIFT_STATUS_WATCH or (
            self.overall_status == DRIFT_STATUS_GRADUAL_DRIFT
            and self.signal_statuses.get("cluster_psi") != DRIFT_STATUS_RETRAIN
        ):
            db_status = "OPERATIONAL_WARNING"
        elif self.signal_statuses.get("cluster_psi") in (DRIFT_STATUS_WATCH, DRIFT_STATUS_RETRAIN) or (
            self.signal_statuses.get("multivariate_mmd_c2st") == DRIFT_STATUS_RETRAIN
        ) or (self.signal_statuses.get("novelty_surge") == DRIFT_STATUS_RETRAIN):
            db_status = "CLUSTER_PSI_WARNING"
        else:
            db_status = "OPERATIONAL_WARNING"

        mean_conf = float(min(1.0, max(0.0, self.sim_shift.get("cur_sim_mean", 0.5))))
        return {
            "model_version_id": int(model_version_id),
            "window_end": self.window_end_utc or datetime.now(timezone.utc).isoformat(),
            "sample_size": int(self.n_samples),
            "override_rate": round(float(self.override_stats.get("override_rate", 0.0)), 6),
            "mean_crs_confidence": round(mean_conf, 6),
            "novelty_rate": round(float(self.novelty_stats.get("novelty_rate", 0.0)), 6),
            "cluster_psi": round(float(self.cluster_psi), 6),
            "drift_status": db_status,
        }


@dataclass(frozen=True)
class MultiWindowGovernanceSummary:
    """Multi-window persistence + sequential Page-Hinkley gradual-drift verdict."""

    reports: tuple[DriftReport, ...]
    consecutive_retrain_windows: int
    confirmed_retrain_required: bool
    page_hinkley_trace: list[dict[str, Any]]
    page_hinkley_alarm: bool
    page_hinkley_alarm_window_idx: int | None
    final_governance_status: str
    recommended_retrain_scope: str

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(
            {
                "reports": [r.to_dict() for r in self.reports],
                "consecutive_retrain_windows": int(self.consecutive_retrain_windows),
                "confirmed_retrain_required": bool(self.confirmed_retrain_required),
                "page_hinkley_trace": list(self.page_hinkley_trace),
                "page_hinkley_alarm": bool(self.page_hinkley_alarm),
                "page_hinkley_alarm_window_idx": self.page_hinkley_alarm_window_idx,
                "final_governance_status": self.final_governance_status,
                "recommended_retrain_scope": self.recommended_retrain_scope,
            }
        )


def _worst_status(statuses: Sequence[str]) -> str:
    return max(statuses, key=lambda s: _STATUS_RANK.get(s, 0)) if statuses else DRIFT_STATUS_HEALTHY


class DriftMonitor:
    """7-signal closed-loop drift governance monitor with outage disambiguation."""

    def __init__(self, baseline: DriftBaseline, thresholds: DriftThresholds | None = None) -> None:
        self.baseline: DriftBaseline = baseline
        self.thresholds: DriftThresholds = DriftThresholds() if thresholds is None else thresholds

    def evaluate_window(
        self,
        *,
        cluster_indices: Sequence[int | None],
        departments: Sequence[str],
        max_sims: Sequence[float],
        routing_statuses: Sequence[str],
        confidence_scores: Sequence[float] | None = None,
        entropies: Sequence[float] | None = None,
        override_flags: Sequence[int | bool] | None = None,
        current_embeddings: np.ndarray | None = None,
        sample_ids: Sequence[str] | None = None,
        active_spike_cluster_ids: Sequence[int] = (),
        window_label: str = "window",
        window_start_utc: str | None = None,
        window_end_utc: str | None = None,
    ) -> DriftReport:
        b = self.baseline
        t = self.thresholds
        n = len(departments)
        spike_cids = tuple(sorted({int(x) for x in active_spike_cluster_ids}))
        sims = np.asarray(max_sims, dtype=np.float64) if n > 0 else np.zeros((0,), dtype=np.float64)
        novel_flags = [
            (cid is None) or (str(rs) == "EMERGING_CANDIDATE") or (float(sm) < b.tau_nov)
            for cid, rs, sm in zip(cluster_indices, routing_statuses, sims.tolist())
        ]
        n_novel = int(sum(novel_flags))
        nov_stats = compute_novelty_surge_stats(n_novel, n, b.baseline_novelty_rate)
        ov_stats = compute_override_surge_stats(
            override_flags if override_flags is not None else [],
            b.baseline_override_rate,
            min_samples=t.override_min_samples,
        )

        mean_ent = float(np.mean(entropies)) if entropies is not None and len(entropies) > 0 else b.baseline_mean_entropy
        ent_delta = float(mean_ent - b.baseline_mean_entropy)
        hr_rate = float(np.mean([str(rs) != "AUTO_ROUTED" for rs in routing_statuses])) if n > 0 else 0.0
        hr_delta = float(hr_rate - b.baseline_human_review_rate)

        empty_signals = {
            "cluster_psi": DRIFT_STATUS_INSUFFICIENT,
            "dept_shift": DRIFT_STATUS_INSUFFICIENT,
            "embedding_sim_shift": DRIFT_STATUS_INSUFFICIENT,
            "multivariate_mmd_c2st": DRIFT_STATUS_INSUFFICIENT,
            "novelty_surge": DRIFT_STATUS_INSUFFICIENT,
            "uncertainty_atc_surge": DRIFT_STATUS_INSUFFICIENT,
            "override_surge": DRIFT_STATUS_INSUFFICIENT,
        }

        if n < t.min_window_samples:
            return DriftReport(
                window_label=window_label,
                window_start_utc=window_start_utc,
                window_end_utc=window_end_utc,
                n_samples=n,
                overall_status=DRIFT_STATUS_INSUFFICIENT,
                retrain_scope="NONE",
                signal_statuses=empty_signals,
                cluster_psi=0.0,
                cluster_psi_ci95=(0.0, 0.0),
                cluster_psi_band=PSI_BAND_STABLE,
                cluster_attribution=[],
                dept_psi=0.0,
                dept_jsd=0.0,
                dept_chi2_stat=0.0,
                dept_chi2_p_value=1.0,
                sim_shift={"ks_stat": 0.0, "ks_p_value": 1.0, "wasserstein_dist": 0.0, "sim_mean_drop": 0.0, "sim_p10_drop": 0.0, "cur_sim_mean": float(np.mean(sims)) if n > 0 else 0.0, "cur_sim_p10": 0.0},
                mmd_stats={"mk_mmd2_u": 0.0, "p_value": 1.0, "frechet_dist": 0.0},
                c2st_stats={"c2st_auc": 0.5, "c2st_p_value": 1.0, "top_drifted_samples": []},
                novelty_stats=nov_stats,
                atc_stats={"estimated_accuracy": b.atc_baseline_accuracy, "baseline_accuracy": b.atc_baseline_accuracy, "atc_acc_drop": 0.0, "atc_threshold": b.atc_threshold},
                mean_entropy=mean_ent,
                entropy_delta=ent_delta,
                human_review_rate=hr_rate,
                human_review_delta=hr_delta,
                override_stats=ov_stats,
                active_spike_cluster_ids=spike_cids,
                outage_disambiguation_applied=False,
                non_spiking_cluster_psi=None,
                triggered_reasons=(f"Sample size {n} < min_window_samples {t.min_window_samples}.",),
                recommended_action="Collect more tickets before escalating drift status.",
                explanation_text=f"[INSUFFICIENT_SAMPLE] {window_label}: n={n} (<{t.min_window_samples}).",
                baseline_sha256=b.baseline_sha256,
                config_version=t.config_version,
            )

        # Signal 1: Cluster PSI (gracefully handle all-novel windows)
        valid_c = [int(c) for c in cluster_indices if c is not None and 0 <= int(c) < b.n_clusters]
        if valid_c:
            c_counts = np.bincount(np.asarray(valid_c, dtype=np.int64), minlength=b.n_clusters).tolist()
            psi_res = compute_psi_with_attribution(b.cluster_priors, c_counts, smoothing_eps=t.psi_smoothing_eps)
            c_psi = float(psi_res["psi"])
            c_band = str(psi_res["psi_band"])
            c_attr = psi_res["per_bin"]
            c_ci = compute_bootstrap_psi_ci(
                b.cluster_priors, valid_c, b.n_clusters, smoothing_eps=t.psi_smoothing_eps,
                n_bootstrap=t.n_bootstrap_psi, seed=t.seed,
            )
        else:
            c_psi, c_band, c_attr, c_ci = 0.0, PSI_BAND_STABLE, [], (0.0, 0.0)

        sig_cluster = (
            DRIFT_STATUS_RETRAIN if c_psi >= t.cluster_psi_retrain
            else (DRIFT_STATUS_WATCH if c_psi >= t.cluster_psi_watch else DRIFT_STATUS_HEALTHY)
        )

        # Signal 2: Department JSD + PSI + Chi-Square
        d_cur_counts = [sum(1 for d in departments if str(d) == dept) for dept in IT_DEPARTMENTS]
        d_ref_priors = [b.dept_priors.get(d, 1.0 / len(IT_DEPARTMENTS)) for d in IT_DEPARTMENTS]
        d_psi_res = compute_psi_with_attribution(d_ref_priors, d_cur_counts, smoothing_eps=t.psi_smoothing_eps)
        d_psi = float(d_psi_res["psi"])
        d_cur_probs = [c / float(max(1, n)) for c in d_cur_counts]
        d_jsd = compute_jsd_base2(d_ref_priors, d_cur_probs)
        d_ref_counts = [p * float(b.train_sample_count) for p in d_ref_priors]
        chi2_stat, chi2_p = compute_dept_chi_square(d_ref_counts, d_cur_counts)
        sig_dept = (
            DRIFT_STATUS_RETRAIN if (d_psi >= t.dept_psi_retrain or d_jsd >= t.dept_jsd_retrain)
            else (DRIFT_STATUS_WATCH if (d_psi >= t.dept_psi_watch or d_jsd >= t.dept_jsd_watch) else DRIFT_STATUS_HEALTHY)
        )

        # Signal 3: Scalar Similarity Shift
        sim_shift = compute_similarity_shift_stats(b.sim_quantile_sketch, sims.tolist(), b.baseline_sim_mean, b.baseline_sim_p10)
        sim_retrain = (
            (sim_shift["sim_mean_drop"] >= t.sim_drop_retrain and sim_shift["ks_p_value"] < t.ks_alpha_retrain)
            or sim_shift["sim_p10_drop"] >= t.sim_p10_drop_retrain
            or sim_shift["wasserstein_dist"] >= t.wasserstein_retrain
        )
        sim_watch = (
            (sim_shift["sim_mean_drop"] >= t.sim_drop_watch and sim_shift["ks_p_value"] < t.ks_alpha_watch)
            or sim_shift["sim_p10_drop"] >= t.sim_p10_drop_watch
            or sim_shift["wasserstein_dist"] >= t.wasserstein_watch
        )
        sig_sim = DRIFT_STATUS_RETRAIN if sim_retrain else (DRIFT_STATUS_WATCH if sim_watch else DRIFT_STATUS_HEALTHY)

        # Signal 4: Multivariate 5-Scale MK-MMD^2 + C2ST Adversarial Validation
        if current_embeddings is not None and b.pca_dim > 0 and len(b.ref_pca_sketch) >= 6:
            X_cur_raw = np.asarray(current_embeddings, dtype=np.float64)
            pca_mean = np.asarray(b.pca_mean, dtype=np.float64)
            pca_comps = np.asarray(b.pca_components, dtype=np.float64)
            Z_cur = (X_cur_raw - pca_mean) @ pca_comps.T
            Z_ref = np.asarray(b.ref_pca_sketch, dtype=np.float64)
            mmd_stats = compute_multikernel_rbf_mmd2(
                Z_ref, Z_cur, base_gamma=b.ref_mmd_base_gamma,
                multipliers=t.mmd_bandwidth_multipliers, n_permutations=t.n_mmd_permutations, seed=t.seed,
            )
            c2st_stats = compute_c2st_adversarial_validation(
                Z_ref, Z_cur, sample_ids=sample_ids, top_k=t.c2st_top_k_outliers, seed=t.seed,
            )
            mmd_ret = (mmd_stats["mk_mmd2_u"] >= t.mmd_stat_retrain and mmd_stats["p_value"] <= t.mmd_alpha_retrain)
            mmd_wat = (mmd_stats["mk_mmd2_u"] >= t.mmd_stat_watch and mmd_stats["p_value"] <= t.mmd_alpha_watch)
            c2st_ret = (c2st_stats["c2st_auc"] >= t.c2st_auc_retrain and c2st_stats["c2st_p_value"] <= t.c2st_alpha)
            c2st_wat = (c2st_stats["c2st_auc"] >= t.c2st_auc_watch and c2st_stats["c2st_p_value"] <= t.c2st_alpha)
            fre_ret = mmd_stats["frechet_dist"] >= t.frechet_retrain
            fre_wat = mmd_stats["frechet_dist"] >= t.frechet_watch
            sig_mv = (
                DRIFT_STATUS_RETRAIN if (mmd_ret or c2st_ret or fre_ret)
                else (DRIFT_STATUS_WATCH if (mmd_wat or c2st_wat or fre_wat) else DRIFT_STATUS_HEALTHY)
            )
        else:
            mmd_stats = {"mk_mmd2_u": 0.0, "p_value": 1.0, "frechet_dist": 0.0}
            c2st_stats = {"c2st_auc": 0.5, "c2st_p_value": 1.0, "top_drifted_samples": []}
            sig_mv = DRIFT_STATUS_HEALTHY

        # Signal 5: Novelty Surge
        sig_nov = (
            DRIFT_STATUS_RETRAIN if (nov_stats["novelty_rate"] >= t.novelty_rate_retrain and nov_stats["p_value"] <= t.novelty_binom_alpha)
            else (DRIFT_STATUS_WATCH if nov_stats["novelty_rate"] >= t.novelty_rate_watch else DRIFT_STATUS_HEALTHY)
        )

        # Signal 6: ATC Label-Free Accuracy Drop + Entropy & Human Review Surge
        if confidence_scores is not None and b.atc_threshold is not None and b.atc_baseline_accuracy is not None:
            atc_stats = estimate_atc_accuracy(confidence_scores, b.atc_threshold, b.atc_baseline_accuracy)
        else:
            atc_stats = {
                "estimated_accuracy": b.atc_baseline_accuracy,
                "baseline_accuracy": b.atc_baseline_accuracy,
                "atc_acc_drop": 0.0,
                "atc_threshold": b.atc_threshold,
            }
        atc_drop = float(atc_stats["atc_acc_drop"])
        sig_atc = (
            DRIFT_STATUS_RETRAIN if (
                atc_drop >= t.atc_acc_drop_retrain
                or ent_delta >= t.entropy_delta_retrain
                or hr_delta >= t.human_review_delta_retrain
            )
            else (
                DRIFT_STATUS_WATCH if (
                    atc_drop >= t.atc_acc_drop_watch
                    or ent_delta >= t.entropy_delta_watch
                    or hr_delta >= t.human_review_delta_watch
                )
                else DRIFT_STATUS_HEALTHY
            )
        )

        # Signal 7: Closed-Loop Officer Override Surge
        if ov_stats["is_evaluated"]:
            sig_ov = (
                DRIFT_STATUS_RETRAIN if (
                    ov_stats["override_rate"] >= t.override_rate_retrain
                    and ov_stats["p_value"] <= t.override_binom_alpha
                )
                else (DRIFT_STATUS_WATCH if ov_stats["override_rate"] >= t.override_rate_watch else DRIFT_STATUS_HEALTHY)
            )
        else:
            sig_ov = DRIFT_STATUS_HEALTHY

        sig_map = {
            "cluster_psi": sig_cluster,
            "dept_shift": sig_dept,
            "embedding_sim_shift": sig_sim,
            "multivariate_mmd_c2st": sig_mv,
            "novelty_surge": sig_nov,
            "uncertainty_atc_surge": sig_atc,
            "override_surge": sig_ov,
        }

        reasons: list[str] = []
        for s_name, s_val in sig_map.items():
            if s_val != DRIFT_STATUS_HEALTHY:
                reasons.append(f"{s_name}={s_val}")

        # Spike-vs-Drift Outage Disambiguation
        outage_applied = False
        non_spike_psi: float | None = None
        if (
            spike_cids
            and c_psi >= t.cluster_psi_watch
            and sig_mv != DRIFT_STATUS_RETRAIN
            and sig_sim != DRIFT_STATUS_RETRAIN
            and sig_nov != DRIFT_STATUS_RETRAIN
            and sig_atc != DRIFT_STATUS_RETRAIN
            and sig_ov != DRIFT_STATUS_RETRAIN
        ):
            keep_bins = [i for i in range(b.n_clusters) if i not in spike_cids]
            non_spike_c = [c for c in valid_c if c in keep_bins]
            if keep_bins and non_spike_c:
                ns_ref = [b.cluster_priors[i] for i in keep_bins]
                ns_cnt = [sum(1 for c in non_spike_c if c == i) for i in keep_bins]
                non_spike_psi = float(compute_psi_with_attribution(ns_ref, ns_cnt, smoothing_eps=t.psi_smoothing_eps)["psi"])
                if non_spike_psi < t.cluster_psi_watch:
                    outage_applied = True

        if outage_applied:
            overall = DRIFT_STATUS_OUTAGE_SKEW
            scope = "MONITOR_OUTAGE_RECOVERY"
            action = "Hold retraining; monitor active outage spike recovery."
        else:
            overall = _worst_status(list(sig_map.values()))
            if overall == DRIFT_STATUS_HEALTHY:
                scope = "NONE"
                action = "No action required; continue scheduled monitoring."
            elif overall == DRIFT_STATUS_WATCH:
                scope = "CALIBRATE_THRESHOLDS_ONLY" if (sig_atc == DRIFT_STATUS_WATCH or sig_dept == DRIFT_STATUS_WATCH) else "NONE"
                action = "Inspect drift attribution and monitor next window."
            else:
                retrain_sigs = [k for k, v in sig_map.items() if v == DRIFT_STATUS_RETRAIN]
                if set(retrain_sigs).issubset({"uncertainty_atc_surge", "dept_shift"}):
                    scope = "CALIBRATE_THRESHOLDS_ONLY"
                    action = "Re-calibrate Platt/CRS/routing thresholds on recent labeled slice."
                elif retrain_sigs == ["novelty_surge"] and sig_ov != DRIFT_STATUS_RETRAIN:
                    scope = "ADD_EMERGING_CLUSTER_AND_RULES"
                    action = "Cluster EMERGING_CANDIDATE tickets and register new cluster/rules."
                else:
                    scope = "FULL_PIPELINE_RETRAIN"
                    action = "Trigger full pipeline retrain and validation gate review."

        explanation = (
            f"[{overall} | scope={scope}] {window_label} (n={n}): PSI={c_psi:.3f}, JSD={d_jsd:.3f}, "
            f"MK-MMD2={mmd_stats['mk_mmd2_u']:.4f}, C2ST_AUC={c2st_stats['c2st_auc']:.3f}, "
            f"novelty={nov_stats['novelty_rate']:.3f}, override={ov_stats['override_rate']:.3f}."
        )
        return DriftReport(
            window_label=window_label,
            window_start_utc=window_start_utc,
            window_end_utc=window_end_utc,
            n_samples=n,
            overall_status=overall,
            retrain_scope=scope,
            signal_statuses=sig_map,
            cluster_psi=c_psi,
            cluster_psi_ci95=c_ci,
            cluster_psi_band=c_band,
            cluster_attribution=c_attr,
            dept_psi=d_psi,
            dept_jsd=d_jsd,
            dept_chi2_stat=chi2_stat,
            dept_chi2_p_value=chi2_p,
            sim_shift=sim_shift,
            mmd_stats=mmd_stats,
            c2st_stats=c2st_stats,
            novelty_stats=nov_stats,
            atc_stats=atc_stats,
            mean_entropy=mean_ent,
            entropy_delta=ent_delta,
            human_review_rate=hr_rate,
            human_review_delta=hr_delta,
            override_stats=ov_stats,
            active_spike_cluster_ids=spike_cids,
            outage_disambiguation_applied=outage_applied,
            non_spiking_cluster_psi=non_spike_psi,
            triggered_reasons=tuple(reasons),
            recommended_action=action,
            explanation_text=explanation,
            baseline_sha256=b.baseline_sha256,
            config_version=t.config_version,
        )

    def evaluate_window_sequence(self, reports: Sequence[DriftReport]) -> MultiWindowGovernanceSummary:
        """Apply multi-window persistence confirmation + sequential Page-Hinkley gradual drift."""
        t = self.thresholds
        rep_tuple = tuple(reports)
        consec = 0
        max_consec = 0
        sev_scores: list[float] = []

        for r in rep_tuple:
            if r.overall_status == DRIFT_STATUS_RETRAIN:
                consec += 1
                max_consec = max(max_consec, consec)
            elif r.overall_status != DRIFT_STATUS_INSUFFICIENT:
                consec = 0
            s_t = max(
                float(r.cluster_psi),
                max(0.0, float(r.mmd_stats.get("mk_mmd2_u", 0.0)) * 4.0),
                max(0.0, float(r.sim_shift.get("sim_mean_drop", 0.0)) * 3.0),
                max(0.0, float(r.atc_stats.get("atc_acc_drop", 0.0) or 0.0) * 2.0),
            )
            sev_scores.append(s_t)

        ph_res = compute_page_hinkley_trace(sev_scores, ph_delta=t.ph_delta, ph_lambda=t.ph_lambda)
        confirmed = max_consec >= t.persistence_windows_for_confirm
        latest = rep_tuple[-1] if rep_tuple else None

        if confirmed:
            final_status = DRIFT_STATUS_RETRAIN_CONFIRMED
            scope = latest.retrain_scope if latest and latest.retrain_scope != "NONE" else "FULL_PIPELINE_RETRAIN"
        elif ph_res["ph_alarm"]:
            final_status = DRIFT_STATUS_GRADUAL_DRIFT
            scope = "FULL_PIPELINE_RETRAIN"
        else:
            final_status = latest.overall_status if latest else DRIFT_STATUS_HEALTHY
            scope = latest.retrain_scope if latest else "NONE"

        return MultiWindowGovernanceSummary(
            reports=rep_tuple,
            consecutive_retrain_windows=int(max_consec),
            confirmed_retrain_required=bool(confirmed),
            page_hinkley_trace=ph_res["trace"],
            page_hinkley_alarm=bool(ph_res["ph_alarm"]),
            page_hinkley_alarm_window_idx=ph_res["ph_alarm_window_idx"],
            final_governance_status=final_status,
            recommended_retrain_scope=scope,
        )


def evaluate_drift_from_sqlite(
    conn: sqlite3.Connection,
    monitor: DriftMonitor,
    start_utc: str,
    end_utc: str,
    embeddings_by_complaint_id: Mapping[int, np.ndarray] | None = None,
    include_active_spikes: bool = True,
) -> DriftReport:
    """Query strictly non-PII telemetry from SQLite including audit_logs overrides & active spikes."""
    rows = conn.execute(
        """
        SELECT
            c.complaint_id,
            c.cluster_id,
            cl.cluster_index,
            c.max_centroid_sim,
            c.predicted_dept,
            c.final_dept,
            c.routing_status,
            e.received_at
        FROM complaints c
        JOIN emails_ingested e ON c.email_id = e.email_id
        LEFT JOIN clusters cl ON c.cluster_id = cl.cluster_id
        WHERE e.received_at >= ? AND e.received_at <= ?
        ORDER BY c.complaint_id ASC
        """,
        (start_utc, end_utc),
    ).fetchall()

    c_indices: list[int | None] = []
    depts: list[str] = []
    sims: list[float] = []
    r_statuses: list[str] = []
    sample_ids: list[str] = []
    cur_embs: list[np.ndarray] = []
    override_flags: list[int] = []

    comp_ids = [int(r["complaint_id"]) for r in rows]
    audited_overrides: set[int] = set()
    if comp_ids:
        placeholders = ",".join("?" for _ in comp_ids)
        ov_rows = conn.execute(
            f"SELECT complaint_id, action_type FROM audit_logs WHERE complaint_id IN ({placeholders})",
            tuple(comp_ids),
        ).fetchall()
        for ov in ov_rows:
            act_u = str(ov["action_type"]).upper()
            if any(tok in act_u for tok in _OVERRIDE_ACTION_TOKENS):
                audited_overrides.add(int(ov["complaint_id"]))

    for r in rows:
        cid_pk = int(r["complaint_id"])
        c_indices.append(None if r["cluster_index"] is None else int(r["cluster_index"]))
        depts.append(str(r["predicted_dept"]))
        sims.append(float(r["max_centroid_sim"]))
        r_statuses.append(str(r["routing_status"]))
        sample_ids.append(str(cid_pk))
        was_ov = (cid_pk in audited_overrides) or (
            r["final_dept"] is not None and str(r["final_dept"]) != str(r["predicted_dept"])
        )
        override_flags.append(1 if was_ov else 0)
        if embeddings_by_complaint_id is not None and cid_pk in embeddings_by_complaint_id:
            cur_embs.append(np.asarray(embeddings_by_complaint_id[cid_pk], dtype=np.float64))

    spike_cids: list[int] = []
    if include_active_spikes:
        s_dt = datetime.fromisoformat(start_utc.replace("Z", "+00:00"))
        e_dt = datetime.fromisoformat(end_utc.replace("Z", "+00:00"))
        if s_dt.tzinfo is None:
            s_dt = s_dt.replace(tzinfo=timezone.utc)
        if e_dt.tzinfo is None:
            e_dt = e_dt.replace(tzinfo=timezone.utc)
        span_hours = max(6, int(math.ceil(max(0.0, (e_dt - s_dt).total_seconds()) / 3600.0)))
        active_map = get_active_spike_levels_from_sqlite(
            conn, reference_utc=end_utc, active_window_hours=span_hours
        )
        if active_map:
            pk_list = list(active_map.keys())
            ph = ",".join("?" for _ in pk_list)
            idx_rows = conn.execute(f"SELECT cluster_index FROM clusters WHERE cluster_id IN ({ph})", tuple(pk_list)).fetchall()
            spike_cids = [int(ir["cluster_index"]) for ir in idx_rows]

    emb_mat = np.vstack(cur_embs) if (embeddings_by_complaint_id is not None and len(cur_embs) == len(rows) and len(rows) > 0) else None
    return monitor.evaluate_window(
        cluster_indices=c_indices,
        departments=depts,
        max_sims=sims,
        routing_statuses=r_statuses,
        override_flags=override_flags,
        current_embeddings=emb_mat,
        sample_ids=sample_ids,
        active_spike_cluster_ids=spike_cids,
        window_label=f"sqlite_{start_utc}_{end_utc}",
        window_start_utc=start_utc,
        window_end_utc=end_utc,
    )


def persist_drift_report(
    conn: sqlite3.Connection,
    report: DriftReport,
    model_version_id: int | None = None,
    officer_id: int | None = None,
    complaint_id: int | None = None,
) -> int:
    """Persist DriftReport into schema.sql drift_snapshots (+ optional audit_logs row)."""
    mv_id = model_version_id
    if mv_id is None:
        mv_row = conn.execute("SELECT model_version_id FROM model_versions WHERE is_active = 1 LIMIT 1").fetchone()
        if mv_row is None:
            raise ValueError("No active model_version found and model_version_id was not supplied.")
        mv_id = int(mv_row["model_version_id"])

    fields = report.to_db_fields(model_version_id=mv_id)
    snap_id = int(
        conn.execute(
            """
            INSERT INTO drift_snapshots (
                model_version_id, window_end, sample_size, override_rate,
                mean_crs_confidence, novelty_rate, cluster_psi, drift_status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                fields["model_version_id"],
                fields["window_end"],
                fields["sample_size"],
                fields["override_rate"],
                fields["mean_crs_confidence"],
                fields["novelty_rate"],
                fields["cluster_psi"],
                fields["drift_status"],
            ),
        ).lastrowid
    )
    if (
        officer_id is not None
        and complaint_id is not None
        and report.overall_status not in (DRIFT_STATUS_HEALTHY, DRIFT_STATUS_INSUFFICIENT)
    ):
        conn.execute(
            """
            INSERT INTO audit_logs (complaint_id, officer_id, action_type, old_value, new_value, reason)
            VALUES (?, ?, 'DRIFT_GOVERNANCE_EVENT', ?, ?, ?)
            """,
            (
                int(complaint_id),
                int(officer_id),
                f"snapshot_id={snap_id}|baseline={report.baseline_sha256[:12]}",
                f"status={report.overall_status}|scope={report.retrain_scope}|psi={report.cluster_psi:.4f}",
                report.recommended_action,
            ),
        )
    conn.commit()
    return snap_id


def run_seven_regime_drift_benchmark(
    monitor: DriftMonitor,
    val_known_payload: Mapping[str, Any],
    val_unseen_payload: Mapping[str, Any],
    seed: int = 42,
) -> tuple[pd.DataFrame, list[DriftReport], MultiWindowGovernanceSummary]:
    """Run all 7 drift regimes + 6-window slow-boil gradual Page-Hinkley trace."""
    rng = np.random.default_rng(int(seed))
    k_c = monitor.baseline.n_clusters
    kc = list(val_known_payload["cluster_indices"])
    kd = list(val_known_payload["departments"])
    ks = list(val_known_payload["max_sims"])
    krs = list(val_known_payload["routing_statuses"])
    ke = np.asarray(val_known_payload["embeddings"], dtype=np.float64)
    kconf = list(val_known_payload.get("confidence_scores", [0.82] * len(kd)))

    uc = list(val_unseen_payload["cluster_indices"])
    ud = list(val_unseen_payload["departments"])
    us = list(val_unseen_payload["max_sims"])
    urs = list(val_unseen_payload["routing_statuses"])
    ue = np.asarray(val_unseen_payload["embeddings"], dtype=np.float64)

    def _pick(n: int) -> list[int]:
        return rng.choice(len(kd), size=n, replace=len(kd) < n).tolist()

    # R1: IID known no shift
    i1 = _pick(80)
    r1 = monitor.evaluate_window(
        cluster_indices=[kc[i] for i in i1], departments=[kd[i] for i in i1],
        max_sims=[ks[i] for i in i1], routing_statuses=[krs[i] for i in i1],
        confidence_scores=[kconf[i] for i in i1], current_embeddings=ke[i1],
        override_flags=[0] * 78 + [1] * 2, window_label="R1_KNOWN_NO_SHIFT",
    )

    # R2: Small sample noise
    i2 = _pick(15)
    r2 = monitor.evaluate_window(
        cluster_indices=[kc[i] for i in i2], departments=[kd[i] for i in i2],
        max_sims=[ks[i] for i in i2], routing_statuses=[krs[i] for i in i2],
        window_label="R2_SMALL_SAMPLE_NOISE",
    )

    # R3: Active outage spike only (5x surge on cluster 0, rest IID)
    i3 = _pick(60)
    c3 = [0] * 40 + [kc[i] for i in i3 if kc[i] != 0][:40]
    d3 = [kd[0]] * 40 + [kd[i] for i in i3 if kc[i] != 0][:40]
    s3 = [float(monitor.baseline.baseline_sim_mean)] * 40 + [ks[i] for i in i3 if kc[i] != 0][:40]
    rs3 = ["AUTO_ROUTED"] * len(c3)
    r3 = monitor.evaluate_window(
        cluster_indices=c3, departments=d3, max_sims=s3, routing_statuses=rs3,
        active_spike_cluster_ids=[0], window_label="R3_ACTIVE_OUTAGE_SPIKE_ONLY",
    )

    # R4: Mild dept workload skew
    i4 = _pick(80)
    d4 = ["NETWORK"] * 50 + ["IT_ACCESS"] * 15 + ["APPLICATION"] * 15
    r4 = monitor.evaluate_window(
        cluster_indices=[kc[i] for i in i4], departments=d4,
        max_sims=[ks[i] for i in i4], routing_statuses=[krs[i] for i in i4],
        confidence_scores=[kconf[i] for i in i4], window_label="R4_MILD_DEPT_WORKLOAD_SKEW",
    )

    # R5: Zero-day novelty flood (40% unseen)
    ik5 = _pick(48)
    iu5 = rng.choice(len(ud), size=32, replace=len(ud) < 32).tolist()
    r5 = monitor.evaluate_window(
        cluster_indices=[kc[i] for i in ik5] + [None] * len(iu5),
        departments=[kd[i] for i in ik5] + [ud[i] for i in iu5],
        max_sims=[ks[i] for i in ik5] + [min(0.25, float(us[i])) for i in iu5],
        routing_statuses=[krs[i] for i in ik5] + ["EMERGING_CANDIDATE"] * len(iu5),
        window_label="R5_ZERO_DAY_NOVELTY_FLOOD",
    )

    # R6: Multivariate semantic + ATC drift
    i6 = _pick(80)
    shift_vec = rng.normal(0.0, 0.35, size=(len(i6), ke.shape[1]))
    e6 = ke[i6] + shift_vec
    e6 /= np.maximum(np.linalg.norm(e6, axis=1, keepdims=True), 1e-12)
    ids6 = [f"DRIFT_TKT_{j:03d}" for j in range(len(i6))]
    r6 = monitor.evaluate_window(
        cluster_indices=[kc[i] for i in i6], departments=[kd[i] for i in i6],
        max_sims=[max(0.0, ks[i] - 0.14) for i in i6], routing_statuses=["AUTO_ROUTED"] * len(i6),
        confidence_scores=[0.42] * len(i6), current_embeddings=e6, sample_ids=ids6,
        window_label="R6_MULTIVARIATE_SEMANTIC_AND_ATC_DRIFT",
    )

    # R7: Closed-loop officer override collapse (healthy PSI/embeddings, 30% overrides)
    i7 = _pick(80)
    ov7 = [1] * 24 + [0] * 56
    r7 = monitor.evaluate_window(
        cluster_indices=[kc[i] for i in i7], departments=[kd[i] for i in i7],
        max_sims=[ks[i] for i in i7], routing_statuses=[krs[i] for i in i7],
        confidence_scores=[kconf[i] for i in i7], current_embeddings=ke[i7],
        override_flags=ov7, window_label="R7_CLOSED_LOOP_OFFICER_OVERRIDE_COLLAPSE",
    )

    reports = [r1, r2, r3, r4, r5, r6, r7]
    rows = [
        {
            "regime": r.window_label,
            "n": r.n_samples,
            "cluster_psi": round(r.cluster_psi, 4),
            "psi_ci95_low": round(r.cluster_psi_ci95[0], 4),
            "psi_ci95_high": round(r.cluster_psi_ci95[1], 4),
            "dept_jsd": round(r.dept_jsd, 4),
            "ks_stat": round(r.sim_shift["ks_stat"], 4),
            "wasserstein": round(r.sim_shift["wasserstein_dist"], 4),
            "mk_mmd2": round(r.mmd_stats["mk_mmd2_u"], 4),
            "mmd_p": round(r.mmd_stats["p_value"], 4),
            "c2st_auc": round(r.c2st_stats["c2st_auc"], 4),
            "novelty_rate": round(r.novelty_stats["novelty_rate"], 4),
            "atc_acc_drop": round(float(r.atc_stats.get("atc_acc_drop") or 0.0), 4),
            "override_rate": round(r.override_stats["override_rate"], 4),
            "spike_disambig": bool(r.outage_disambiguation_applied),
            "status": r.overall_status,
            "retrain_scope": r.retrain_scope,
        }
        for r in reports
    ]

    # 6-window slow-boil gradual drift sequence for Page-Hinkley
    gradual_reps: list[DriftReport] = []
    for step_i, drop in enumerate((0.0, 0.01, 0.025, 0.04, 0.055, 0.07)):
        gi = _pick(60)
        gr = monitor.evaluate_window(
            cluster_indices=[kc[i] for i in gi], departments=[kd[i] for i in gi],
            max_sims=[max(0.0, ks[i] - drop) for i in gi], routing_statuses=["AUTO_ROUTED"] * len(gi),
            confidence_scores=[max(0.1, kconf[i] - drop * 1.2) for i in gi],
            window_label=f"GRAD_{step_i}",
        )
        gradual_reps.append(gr)
    grad_summary = monitor.evaluate_window_sequence(gradual_reps)
    return pd.DataFrame(rows), reports, grad_summary
