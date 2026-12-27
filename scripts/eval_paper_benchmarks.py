"""Phase 1 (v4.1-viva-proof) — Publication-Grade Offline Benchmarks, Split Conformal APS,
Leak-Free 5-Fold CV CRS Ablation, Selective Risk-Coverage (AURC), Exact McNemar & Error Taxonomy.

Strict Anti-Cheat & Zero-Leakage Contract:
  - Read-only against data/train_v3_6dept_real.jsonl (6,637), data/locked_test_v3_6dept.jsonl (805),
    and results/models/v3_6dept/* (ZERO runtime mutation).
  - Hard-asserts train ∩ locked_test == ∅ (exact AND normalized text).
  - Never fits any vectorizer, classifier, sub-cluster centroid, temperature scalar, or conformal
    quantile on the locked test set.
  - Imports and invokes exact production api/ml_v3/ and core/ symbols directly.
  - Deterministic SEED = 42 across random, numpy, scikit-learn, and stratified bootstrap.

Outputs (under results/paper_artifacts/):
  - benchmark_summary.json
  - benchmark_tables.md  (Markdown + IEEE two-column LaTeX tables)
  - error_taxonomy.json  (PII-scrubbed confusion-pair diagnostics)
  - fig1_model_comparison.png (300 DPI)
  - fig2_crs_weight_sensitivity.png (300 DPI)
  - fig3_selective_risk_coverage.png (300 DPI)
  - fig4_conformal_coverage_setsize.png (300 DPI)
  - fig5_confusion_matrix_6dept.png (300 DPI)
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import re
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Offline-only CPU runtime lock before importing transformers/sentence-transformers
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
import sklearn
from scipy.optimize import minimize_scalar
from scipy.sparse import csr_matrix, hstack
from scipy.special import softmax
from scipy.stats import binomtest, chi2
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.ml_v3.engine import (  # noqa: E402
    DEPTS_V3,
    EnterpriseV3Engine,
    _SOFT_RULES,
)
from core.embedder import MiniLMEmbedder  # noqa: E402
from core.pii_masker import mask_text  # noqa: E402

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

DATA_TRAIN = ROOT / "data" / "train_v3_6dept_real.jsonl"
DATA_TEST = ROOT / "data" / "locked_test_v3_6dept.jsonl"
MODELS_DIR = ROOT / "results" / "models" / "v3_6dept"
SOP_KB_PATH = ROOT / "data" / "sop_kb_v3_6dept.json"
OUT_DIR = ROOT / "results" / "paper_artifacts"

DEPTS = list(DEPTS_V3)
DEPT_SHORT = {
    "IT_ACCESS": "IT Access",
    "NETWORK": "Network",
    "APPLICATION": "Application",
    "SECURITY": "Security",
    "PAYMENT": "Payment",
    "NON_IT": "Non-IT",
}
DEPT_TO_IDX = {d: i for i, d in enumerate(DEPTS)}
N_CLASSES = len(DEPTS)

# Exact production CRS parameters from api/ml_v3/engine.py
ALPHA_PROD = 0.60
BETA_PROD = 0.28
GAMMA_PROD = 0.12
SUBCLUSTER_TEMP = 0.14
PROD_CONF_THRESH = 0.50
PROD_MARGIN_THRESH = 0.08

# Colorblind-safe Okabe-Ito / IEEE palette
PALETTE = {
    "navy": "#1E3A8A",
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "teal": "#009E73",
    "amber": "#E69F00",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "slate": "#475569",
    "grid": "#E2E8F0",
    "bg": "#FFFFFF",
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.8,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.dpi": 300,
    }
)


# =============================================================================
# UTILITIES — HASHING, IO, METRICS, CALIBRATION & STATISTICAL TESTS
# =============================================================================


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize_for_overlap(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().strip())


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def l2_norm(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.where(norms > 1e-8, norms, 1.0)


def get_git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True
        ).strip()
    except Exception:
        return "unknown"


def assert_finite(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise AssertionError(f"Non-finite float at {path}: {obj}")
    elif isinstance(obj, np.floating):
        if not np.isfinite(obj):
            raise AssertionError(f"Non-finite numpy float at {path}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            assert_finite(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            assert_finite(v, f"{path}[{i}]")


def compute_global_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    probs = np.asarray(probs, dtype=np.float64)
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    accs = (preds == y_true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for idx, (b0, b1) in enumerate(zip(edges[:-1], edges[1:])):
        mask = (confs >= b0) & (confs <= b1) if idx == 0 else (confs > b0) & (confs <= b1)
        if np.any(mask):
            ece += float(np.mean(mask)) * abs(float(np.mean(accs[mask])) - float(np.mean(confs[mask])))
    return float(ece)


def compute_classwise_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    """Classwise ECE (Kull et al., NeurIPS 2019): mean 10-bin ECE across all K classes."""
    probs = np.asarray(probs, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    per_cls = []
    for k in range(probs.shape[1]):
        pk = probs[:, k]
        yk = (y_true == k).astype(np.float64)
        ece_k = 0.0
        for idx, (b0, b1) in enumerate(zip(edges[:-1], edges[1:])):
            mask = (pk >= b0) & (pk <= b1) if idx == 0 else (pk > b0) & (pk <= b1)
            if np.any(mask):
                ece_k += float(np.mean(mask)) * abs(float(np.mean(yk[mask])) - float(np.mean(pk[mask])))
        per_cls.append(ece_k)
    return float(np.mean(per_cls))


def compute_brier_multiclass(probs: np.ndarray, y_true: np.ndarray) -> float:
    probs = np.asarray(probs, dtype=np.float64)
    oh = np.eye(probs.shape[1], dtype=np.float64)[y_true]
    return float(np.mean(np.sum((probs - oh) ** 2, axis=1)))


def fit_temperature_oof(probs_oof: np.ndarray, y_true: np.ndarray) -> float:
    """Fit 1-parameter temperature scalar T > 0 strictly on OOF train probabilities via NLL.

    Strictly monotonic in log-probability -> argmax is 100% invariant!
    """
    log_p = np.log(np.clip(np.asarray(probs_oof, dtype=np.float64), 1e-12, 1.0))

    def nll(temp: float) -> float:
        q = softmax(log_p / temp, axis=1)
        return float(-np.mean(np.log(np.clip(q[np.arange(len(y_true)), y_true], 1e-12, 1.0))))

    res = minimize_scalar(nll, bounds=(0.05, 5.0), method="bounded")
    return float(res.x)


def apply_temperature(probs: np.ndarray, temp: float) -> np.ndarray:
    log_p = np.log(np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0))
    return softmax(log_p / float(temp), axis=1)


def compute_classification_metrics(
    probs: np.ndarray,
    y_true: np.ndarray,
    *,
    y_pred_override: np.ndarray | None = None,
) -> dict[str, Any]:
    probs = np.asarray(probs, dtype=np.float64)
    y_pred = np.argmax(probs, axis=1) if y_pred_override is None else np.asarray(y_pred_override, dtype=np.int64)
    per_cls_f1 = {
        DEPTS[k]: round(float(f1_score(y_true == k, y_pred == k, zero_division=0)), 4)
        for k in range(N_CLASSES)
    }
    return {
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "ece_global_10bin": round(compute_global_ece(probs, y_true, n_bins=10), 4),
        "ece_classwise_10bin": round(compute_classwise_ece(probs, y_true, n_bins=10), 4),
        "brier_multiclass": round(compute_brier_multiclass(probs, y_true), 4),
        "per_class_f1": per_cls_f1,
    }


def mcnemar_exact_or_chi2(
    y_true: np.ndarray,
    pred_proposed: np.ndarray,
    pred_baseline: np.ndarray,
) -> dict[str, Any]:
    """Two-sided McNemar test comparing proposed vs baseline predictions.

    Uses exact binomial when b + c < 25, continuity-corrected chi-square otherwise,
    and also records exact binomial p-value for transparency.
    """
    corr_p = pred_proposed == y_true
    corr_b = pred_baseline == y_true
    b = int(np.sum(corr_p & (~corr_b)))  # Proposed right, baseline wrong
    c = int(np.sum((~corr_p) & corr_b))  # Proposed wrong, baseline right
    n_disc = b + c
    if n_disc == 0:
        return {
            "b_proposed_only_correct": 0,
            "c_baseline_only_correct": 0,
            "discordant_n": 0,
            "method": "exact_binomial",
            "statistic": 0.0,
            "p_value": 1.0,
            "p_value_exact_binomial": 1.0,
            "significant_0_05": False,
        }
    p_exact = float(binomtest(min(b, c), n=n_disc, p=0.5, alternative="two-sided").pvalue)
    chi2_stat = float(((abs(b - c) - 1.0) ** 2) / n_disc) if abs(b - c) >= 1 else 0.0
    p_chi2 = float(chi2.sf(chi2_stat, df=1))
    if n_disc < 25:
        method = "exact_binomial"
        stat = float(min(b, c))
        p_val = p_exact
    else:
        method = "chi2_continuity_corrected"
        stat = chi2_stat
        p_val = p_chi2
    return {
        "b_proposed_only_correct": b,
        "c_baseline_only_correct": c,
        "discordant_n": n_disc,
        "method": method,
        "statistic": round(stat, 4),
        "p_value": float(p_val),
        "p_value_exact_binomial": float(p_exact),
        "significant_0_05": bool(p_val < 0.05),
    }


def paired_stratified_bootstrap(
    y_true: np.ndarray,
    preds_by_model: dict[str, np.ndarray],
    proposed_key: str,
    n_boot: int = 1000,
    seed: int = SEED,
) -> dict[str, Any]:
    """1,000-sample paired stratified bootstrap (seed=42) for Macro F1 and paired ΔF1 95% CIs."""
    rng = np.random.default_rng(seed)
    cls_indices = [np.where(y_true == k)[0] for k in range(N_CLASSES)]
    model_keys = list(preds_by_model.keys())
    boot_f1: dict[str, np.ndarray] = {k: np.zeros(n_boot, dtype=np.float64) for k in model_keys}

    for b in range(n_boot):
        idx = np.concatenate([rng.choice(ci, size=len(ci), replace=True) for ci in cls_indices])
        yb = y_true[idx]
        for k in model_keys:
            boot_f1[k][b] = f1_score(yb, preds_by_model[k][idx], average="macro", zero_division=0)

    out_models: dict[str, Any] = {}
    out_deltas: dict[str, Any] = {}
    prop_point = float(f1_score(y_true, preds_by_model[proposed_key], average="macro", zero_division=0))

    for k in model_keys:
        pt = float(f1_score(y_true, preds_by_model[k], average="macro", zero_division=0))
        lo, hi = np.percentile(boot_f1[k], [2.5, 97.5])
        out_models[k] = {
            "point": round(pt, 4),
            "ci95_low": round(float(lo), 4),
            "ci95_high": round(float(hi), 4),
            "std": round(float(np.std(boot_f1[k])), 4),
        }
        if k != proposed_key:
            diff = boot_f1[proposed_key] - boot_f1[k]
            d_lo, d_hi = np.percentile(diff, [2.5, 97.5])
            out_deltas[f"{proposed_key}_vs_{k}"] = {
                "delta_point": round(prop_point - pt, 4),
                "ci95_low": round(float(d_lo), 4),
                "ci95_high": round(float(d_hi), 4),
                "excludes_zero": bool(d_lo > 0.0 or d_hi < 0.0),
            }

    return {
        "n_resamples": n_boot,
        "seed": seed,
        "stratified": True,
        "model_macro_f1_ci95": out_models,
        "paired_delta_macro_f1_ci95": out_deltas,
    }


def compute_aurc(confs: np.ndarray, correct: np.ndarray) -> dict[str, Any]:
    """Exact Area Under Risk-Coverage Curve (Geifman & El-Yaniv 2017) + Excess AURC."""
    order = np.argsort(-confs, kind="mergesort")
    corr_sorted = correct[order].astype(np.float64)
    n = len(corr_sorted)
    cum_correct = np.cumsum(corr_sorted)
    ks = np.arange(1, n + 1, dtype=np.float64)
    coverages = ks / n
    risks = 1.0 - (cum_correct / ks)
    aurc = float(np.sum(risks) / n)

    # Oracle AURC: all correct predictions ranked first
    err_rate = float(1.0 - np.mean(corr_sorted))
    oracle_corr = np.sort(corr_sorted)[::-1]
    oracle_risks = 1.0 - (np.cumsum(oracle_corr) / ks)
    oracle_aurc = float(np.sum(oracle_risks) / n)
    e_aurc = float(max(0.0, aurc - oracle_aurc))
    return {
        "aurc": round(aurc, 5),
        "oracle_aurc": round(oracle_aurc, 5),
        "e_aurc": round(e_aurc, 5),
        "full_coverage_risk": round(err_rate, 5),
        "coverages": coverages,
        "risks": risks,
    }


def measure_latency_ms(fn: Any, sample_texts: list[str], warmup: int = 20, timed: int = 150) -> dict[str, float]:
    """Measure warm single-email CPU latency (p50, p95, p99, mean ms)."""
    n_avail = len(sample_texts)
    for i in range(warmup):
        fn(sample_texts[i % n_avail])
    times_ms = []
    for i in range(timed):
        t0 = time.perf_counter()
        fn(sample_texts[(warmup + i) % n_avail])
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "warmup_calls": warmup,
        "timed_calls": timed,
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
    }


# =============================================================================
# MODELS & FEATURE HELPERS (EXACT PRODUCTION PARITY)
# =============================================================================


class KeywordRegexRouterB1:
    """B1: Deterministic enterprise helpdesk keyword/regex baseline across 6 departments.

    Uses the exact enterprise soft-rule lexicon from api/ml_v3/engine.py (_SOFT_RULES)
    compiled into case-insensitive regex patterns (word-bounded for alphanumeric tokens).
    Zero-match fallback class: APPLICATION (deterministic tie-break order: DEPTS_V3).
    """

    FALLBACK_DEPT = "APPLICATION"

    def __init__(self) -> None:
        self.fallback_idx = DEPT_TO_IDX[self.FALLBACK_DEPT]
        self.patterns: dict[str, list[re.Pattern[str]]] = {}
        total_rules = 0
        for d in DEPTS:
            pats = []
            for kw in _SOFT_RULES[d]:
                esc = re.escape(kw)
                if kw[0].isalnum() and kw[-1].isalnum():
                    pats.append(re.compile(rf"(?i)\b{esc}\b"))
                else:
                    pats.append(re.compile(rf"(?i){esc}"))
            self.patterns[d] = pats
            total_rules += len(pats)
        self.rule_count = total_rules
        self.rule_counts_per_dept = {d: len(self.patterns[d]) for d in DEPTS}

    def predict_one(self, text: str) -> tuple[int, np.ndarray]:
        hits = np.array(
            [sum(1.0 for pat in self.patterns[d] if pat.search(text)) for d in DEPTS],
            dtype=np.float64,
        )
        total = float(hits.sum())
        if total > 0.0:
            probs = hits / total
            pred = int(np.argmax(hits))
        else:
            probs = np.full(N_CLASSES, 1.0 / N_CLASSES, dtype=np.float64)
            pred = self.fallback_idx
        return pred, probs

    def predict_batch(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        preds = np.zeros(len(texts), dtype=np.int64)
        probs = np.zeros((len(texts), N_CLASSES), dtype=np.float64)
        for i, t in enumerate(texts):
            preds[i], probs[i] = self.predict_one(t)
        return preds, probs


def build_v3_tfidf_union() -> FeatureUnion:
    """Exact FeatureUnion architecture used by results/models/v3_6dept/tfidf_union.joblib."""
    return FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=3,
                    max_df=0.90,
                    sublinear_tf=True,
                    max_features=10000,
                    strip_accents="unicode",
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=5,
                    sublinear_tf=True,
                    max_features=6000,
                ),
            ),
        ]
    )


def compute_prod_r_scores(texts: list[str]) -> np.ndarray:
    """Exact R(d) soft-rule score vector matching api/ml_v3/engine.py lines 560-566."""
    out = np.zeros((len(texts), N_CLASSES), dtype=np.float64)
    for i, t in enumerate(texts):
        low = t.lower()
        scores = np.array(
            [float(sum(1.0 for kw in _SOFT_RULES[d] if kw in low)) for d in DEPTS],
            dtype=np.float64,
        )
        s_sum = float(scores.sum())
        if s_sum > 0.0:
            out[i] = scores / s_sum
        else:
            out[i] = 1.0 / N_CLASSES
    return out


def compute_subcluster_s_scores(emb_unit: np.ndarray, centroids_by_dept: dict[str, np.ndarray]) -> np.ndarray:
    """Exact S(d) sub-cluster similarity softmax matching api/ml_v3/engine.py lines 545-558."""
    raw = np.zeros((emb_unit.shape[0], N_CLASSES), dtype=np.float64)
    for di, d in enumerate(DEPTS):
        cents = centroids_by_dept[d]
        raw[:, di] = np.max(emb_unit @ cents.T, axis=1)
    return softmax(raw / SUBCLUSTER_TEMP, axis=1)


def combine_crs(p: np.ndarray, s: np.ndarray, r: np.ndarray, alpha: float, beta: float, gamma: float) -> np.ndarray:
    crs = alpha * p + beta * s + gamma * r
    return crs / np.maximum(crs.sum(axis=1, keepdims=True), 1e-12)


# =============================================================================
# SPLIT CONFORMAL PREDICTION — ADAPTIVE PREDICTION SETS (APS)
# =============================================================================


def aps_nonconformity_scores(
    probs: np.ndarray,
    y_true: np.ndarray,
    u_rand: np.ndarray,
) -> np.ndarray:
    """Romano, Sesia & Candès (NeurIPS 2020) randomized APS nonconformity scores:
    E_i = sum_{j < rank(y_i)} p_{i, pi(j)} + U_i * p_{i, y_i},  U_i ~ Uniform(0, 1).
    """
    n = probs.shape[0]
    scores = np.zeros(n, dtype=np.float64)
    for i in range(n):
        order = np.argsort(-probs[i], kind="mergesort")
        rank = int(np.where(order == y_true[i])[0][0])
        prev_mass = float(np.sum(probs[i, order[:rank]])) if rank > 0 else 0.0
        scores[i] = prev_mass + float(u_rand[i]) * float(probs[i, order[rank]])
    return scores


def aps_predict_sets(
    probs: np.ndarray,
    q_hat: float,
    u_rand: np.ndarray,
    *,
    allow_empty: bool = False,
) -> list[list[int]]:
    """Romano et al. (NeurIPS 2020) APS prediction sets (allow_empty=False guarantees >= 1 dept)."""
    sets: list[list[int]] = []
    for i in range(probs.shape[0]):
        order = np.argsort(-probs[i], kind="mergesort")
        p_ord = probs[i, order]
        csum = np.cumsum(p_ord)
        k = int(np.searchsorted(csum, q_hat, side="left"))
        k = min(k, len(order) - 1)
        prev_mass = float(csum[k - 1]) if k > 0 else 0.0
        rem = q_hat - prev_mass
        include_k = (float(u_rand[i]) * float(p_ord[k])) <= rem
        size = (k + 1) if include_k else k
        if not allow_empty:
            size = max(1, size)
        sets.append([int(c) for c in order[:size]])
    return sets


def evaluate_split_conformal_aps(
    probs_cal: np.ndarray,
    y_cal: np.ndarray,
    probs_test: np.ndarray,
    y_test: np.ndarray,
    epsilons: tuple[float, ...] = (0.10, 0.05, 0.02),
    seed: int = SEED,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    u_cal = rng.uniform(0.0, 1.0, size=probs_cal.shape[0])
    u_test = rng.uniform(0.0, 1.0, size=probs_test.shape[0])
    cal_scores = aps_nonconformity_scores(probs_cal, y_cal, u_cal)
    n_cal = len(cal_scores)

    # Also compute deterministic LAC (1 - p_y, Sadinle et al. JASA 2019) for comparison
    lac_cal = 1.0 - probs_cal[np.arange(n_cal), y_cal]

    results = []
    for eps in epsilons:
        level = min(1.0, math.ceil((n_cal + 1) * (1.0 - eps)) / n_cal)
        q_hat = float(np.quantile(cal_scores, level, method="higher"))
        pred_sets = aps_predict_sets(probs_test, q_hat, u_test, allow_empty=False)
        covered = np.array([int(y_test[i]) in pred_sets[i] for i in range(len(y_test))], dtype=np.float64)
        sizes = np.array([len(s) for s in pred_sets], dtype=np.float64)
        singletons = sizes == 1
        sing_acc = (
            float(np.mean([pred_sets[i][0] == int(y_test[i]) for i in np.where(singletons)[0]]))
            if np.any(singletons)
            else 0.0
        )
        emp_cov = float(np.mean(covered))
        target_cov = 1.0 - eps

        # Deterministic LAC companion check
        q_lac = float(np.quantile(lac_cal, level, method="higher"))
        lac_sets = [
            [int(c) for c in np.where((1.0 - probs_test[i]) <= q_lac)[0]] or [int(np.argmax(probs_test[i]))]
            for i in range(len(y_test))
        ]
        lac_cov = float(np.mean([int(y_test[i]) in lac_sets[i] for i in range(len(y_test))]))
        lac_size = float(np.mean([len(s) for s in lac_sets]))

        results.append(
            {
                "epsilon": eps,
                "target_coverage_pct": round(target_cov * 100.0, 2),
                "empirical_coverage_pct": round(emp_cov * 100.0, 2),
                "coverage_gap_pct": round((emp_cov - target_cov) * 100.0, 2),
                "valid_within_2pct": bool(emp_cov >= target_cov - 0.02),
                "q_hat": round(q_hat, 5),
                "n_cal": n_cal,
                "avg_set_size": round(float(np.mean(sizes)), 4),
                "median_set_size": round(float(np.median(sizes)), 2),
                "singleton_rate_pct": round(float(np.mean(singletons)) * 100.0, 2),
                "singleton_count": int(np.sum(singletons)),
                "singleton_accuracy_pct": round(sing_acc * 100.0, 2),
                "multi_label_escalation_pct": round(float(np.mean(~singletons)) * 100.0, 2),
                "size_distribution": {str(k): int(np.sum(sizes == k)) for k in range(1, N_CLASSES + 1)},
                "lac_deterministic_companion": {
                    "q_hat_lac": round(q_lac, 5),
                    "empirical_coverage_pct": round(lac_cov * 100.0, 2),
                    "avg_set_size": round(lac_size, 4),
                },
            }
        )
    return results


# =============================================================================
# PUBLICATION-GRADE 300-DPI FIGURES
# =============================================================================


def plot_fig1_model_comparison(
    model_order: list[str],
    model_labels: dict[str, str],
    metrics_by_model: dict[str, dict[str, Any]],
    boot_ci: dict[str, Any],
    out_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), gridspec_kw={"width_ratios": [1.25, 1.0]})

    x = np.arange(len(model_order))
    labels = [model_labels[k] for k in model_order]
    f1s = [metrics_by_model[k]["macro_f1"] for k in model_order]
    ci_lo = [f1s[i] - boot_ci[k]["ci95_low"] for i, k in enumerate(model_order)]
    ci_hi = [boot_ci[k]["ci95_high"] - f1s[i] for i, k in enumerate(model_order)]
    colors = [PALETTE["slate"], PALETTE["sky"], PALETTE["blue"], PALETTE["teal"], PALETTE["navy"]]

    bars = ax1.bar(x, f1s, width=0.58, color=colors, edgecolor="#1E293B", linewidth=0.7, zorder=3)
    ax1.errorbar(
        x, f1s, yerr=[ci_lo, ci_hi], fmt="none", ecolor="#0F172A", elinewidth=1.4, capsize=4, zorder=4
    )
    for i, (b, v) in enumerate(zip(bars, f1s)):
        top = v + ci_hi[i] + 0.014
        ax1.text(b.get_x() + b.get_width() / 2, top, f"{v:.4f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=16, ha="right")
    ax1.set_ylabel("Macro F1 Score (Locked Test, N = 805)")
    ax1.set_ylim(0.50, 1.03)
    ax1.set_title("(a) 5-Model Macro F1 with 95% Bootstrap CI")
    ax1.grid(axis="y", color=PALETTE["grid"], linestyle="--", linewidth=0.7, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Global ECE & Multiclass Brier Score
    w = 0.36
    eces = [metrics_by_model[k]["ece_global_10bin"] for k in model_order]
    briers = [metrics_by_model[k]["brier_multiclass"] for k in model_order]
    b1 = ax2.bar(x - w / 2, eces, width=w, label="Global 10-bin ECE (↓)", color=PALETTE["vermilion"], edgecolor="#1E293B", linewidth=0.6, zorder=3)
    b2 = ax2.bar(x + w / 2, briers, width=w, label="Multiclass Brier (↓)", color=PALETTE["amber"], edgecolor="#1E293B", linewidth=0.6, zorder=3)
    ax2.axhline(0.035, color=PALETTE["teal"], linestyle="--", linewidth=1.2, label="Target ECE ≤ 0.035", zorder=2)
    for b, v in zip(b1, eces):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.6)
    for b, v in zip(b2, briers):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.6)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=16, ha="right")
    ax2.set_ylabel("Calibration Error / Brier Score (Lower is Better)")
    ax2.set_ylim(0.0, max(max(eces), max(briers)) + 0.14)
    ax2.set_title("(b) Probability Calibration (ECE & Brier)")
    ax2.grid(axis="y", color=PALETTE["grid"], linestyle="--", linewidth=0.7, zorder=0)
    ax2.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(pad=1.6)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_crs_weight_sensitivity(
    grid_rows: list[dict[str, Any]],
    local_radius: float,
    out_path: Path,
) -> None:
    alphas = sorted({r["alpha"] for r in grid_rows})
    betas = sorted({r["beta"] for r in grid_rows})
    mat = np.full((len(alphas), len(betas)), np.nan, dtype=np.float64)
    gammas = np.full((len(alphas), len(betas)), np.nan, dtype=np.float64)

    for r in grid_rows:
        ai = alphas.index(r["alpha"])
        bi = betas.index(r["beta"])
        mat[ai, bi] = r["cv_macro_f1"]
        gammas[ai, bi] = r["gamma"]

    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    cmap = plt.cm.viridis.copy()
    cmap.set_bad(color="#F1F5F9")
    vmin = float(np.nanmin(mat)) - 0.002
    vmax = float(np.nanmax(mat)) + 0.001
    im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")

    prod_ai = alphas.index(ALPHA_PROD)
    prod_bi = betas.index(BETA_PROD)

    for i in range(len(alphas)):
        for j in range(len(betas)):
            if np.isnan(mat[i, j]):
                ax.text(j, i, "α+β>1", ha="center", va="center", color="#94A3B8", fontsize=8.0, style="italic")
            else:
                val = mat[i, j]
                g = gammas[i, j]
                norm_v = (val - vmin) / max(vmax - vmin, 1e-6)
                txt_col = "#FFFFFF" if norm_v < 0.55 else "#0F172A"
                is_prod = (i == prod_ai and j == prod_bi)
                star = " ★" if is_prod else ""
                ax.text(
                    j,
                    i,
                    f"{val:.4f}{star}\n(γ={g:.2f})",
                    ha="center",
                    va="center",
                    color=txt_col,
                    fontsize=8.2,
                    fontweight="bold" if is_prod else "normal",
                )

    # Highlight production cell (0.60, 0.28, 0.12)
    rect = plt.Rectangle(
        (prod_bi - 0.48, prod_ai - 0.48),
        0.96,
        0.96,
        fill=False,
        edgecolor="#DC2626",
        linewidth=2.4,
        zorder=5,
    )
    ax.add_patch(rect)

    ax.set_xticks(range(len(betas)))
    ax.set_xticklabels([f"{b:.2f}" for b in betas])
    ax.set_yticks(range(len(alphas)))
    ax.set_yticklabels([f"{a:.2f}" for a in alphas])
    ax.set_xlabel("Sub-Cluster Semantic Weight β (γ = 1 − α − β)")
    ax.set_ylabel("Calibrated Hybrid Classifier Weight α")
    ax.set_title(
        f"5-Fold CV Simplex Sensitivity for CRS(d) = α·P(d) + β·S(d) + γ·R(d)\n"
        f"★ Production (0.60, 0.28, 0.12) | Local ±0.10 Stability Radius ΔF1 = {local_radius:.4f}",
        pad=10,
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("5-Fold OOF CV Macro F1 (Train N = 6,637)")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_selective_risk_coverage(
    aurc_b4: dict[str, Any],
    aurc_b5: dict[str, Any],
    sweep_b5: list[dict[str, Any]],
    out_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7))

    # Panel (a): Risk-Coverage curves
    cov4 = aurc_b4["coverages"] * 100.0
    rsk4 = aurc_b4["risks"] * 100.0
    cov5 = aurc_b5["coverages"] * 100.0
    rsk5 = aurc_b5["risks"] * 100.0

    # Oracle curve for B5
    n = len(cov5)
    err_rate = aurc_b5["full_coverage_risk"]
    ks = np.arange(1, n + 1)
    n_corr = int(round((1.0 - err_rate) * n))
    oracle_r = np.maximum(0.0, (ks - n_corr) / ks) * 100.0

    # Start plotting from 20% coverage to avoid early-sample noise spike
    mask_p = cov5 >= 20.0
    ax1.plot(cov4[mask_p], rsk4[mask_p], color=PALETTE["teal"], linestyle="--", linewidth=2.0,
             label=f"B4 Hybrid P-Only (AURC = {aurc_b4['aurc']:.4f})")
    ax1.plot(cov5[mask_p], rsk5[mask_p], color=PALETTE["navy"], linewidth=2.4,
             label=f"B5 Full CRS (AURC = {aurc_b5['aurc']:.4f})")
    ax1.fill_between(cov5[mask_p], oracle_r[mask_p], rsk5[mask_p], color=PALETTE["sky"], alpha=0.22,
                     label=f"Excess AURC (E-AURC = {aurc_b5['e_aurc']:.4f})")
    ax1.plot(cov5[mask_p], oracle_r[mask_p], color=PALETTE["slate"], linestyle=":", linewidth=1.4,
             label=f"Oracle Bound (AURC = {aurc_b5['oracle_aurc']:.4f})")
    ax1.set_xlabel("Automated Coverage (%)")
    ax1.set_ylabel("Selective Error Risk (%) ↓")
    ax1.set_xlim(20, 100.5)
    ax1.set_ylim(-0.2, max(float(np.max(rsk4[mask_p])), float(np.max(rsk5[mask_p]))) + 2.0)
    ax1.set_title("(a) Risk–Coverage Curve & AURC (Locked Test)")
    ax1.grid(color=PALETTE["grid"], linestyle="--", linewidth=0.7)
    ax1.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Threshold sweep tau -> Coverage vs Selective Accuracy & Macro F1
    taus = [r["threshold"] for r in sweep_b5]
    covs = [r["coverage_pct"] for r in sweep_b5]
    accs = [r["auto_routed_accuracy_pct"] for r in sweep_b5]
    f1s = [r["auto_routed_macro_f1"] * 100.0 for r in sweep_b5]

    ax2.plot(taus, accs, marker="o", markersize=5, linewidth=2.2, color=PALETTE["navy"], label="Selective Accuracy (%)")
    ax2.plot(taus, f1s, marker="s", markersize=4.5, linewidth=1.8, linestyle="--", color=PALETTE["teal"], label="Selective Macro F1 (%)")
    ax2.plot(taus, covs, marker="^", markersize=4.5, linewidth=2.0, color=PALETTE["amber"], label="Auto-Route Coverage (%)")
    ax2.axvline(PROD_CONF_THRESH, color=PALETTE["vermilion"], linestyle=":", linewidth=1.6, label=f"Prod Gate τ = {PROD_CONF_THRESH:.2f}")
    ax2.set_xlabel("Calibrated Confidence Threshold τ")
    ax2.set_ylabel("Percentage (%)")
    ax2.set_xlim(-0.02, 0.93)
    ax2.set_ylim(55, 102)
    ax2.set_title("(b) Confidence Gating Tradeoff (B5 Full CRS)")
    ax2.grid(color=PALETTE["grid"], linestyle="--", linewidth=0.7)
    ax2.legend(loc="lower left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(pad=1.6)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_conformal_coverage_setsize(
    conformal_rows: list[dict[str, Any]],
    out_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6))

    x = np.arange(len(conformal_rows))
    x_labels = [f"ε = {r['epsilon']:.2f}\n(Target {r['target_coverage_pct']:.0f}%)" for r in conformal_rows]
    targets = [r["target_coverage_pct"] for r in conformal_rows]
    empiricals = [r["empirical_coverage_pct"] for r in conformal_rows]

    w = 0.34
    b1 = ax1.bar(x - w / 2, targets, width=w, color=PALETTE["sky"], edgecolor="#1E293B", linewidth=0.7, label="Target Coverage (1 − ε)", zorder=3)
    b2 = ax1.bar(x + w / 2, empiricals, width=w, color=PALETTE["navy"], edgecolor="#1E293B", linewidth=0.7, label="Empirical Locked-Test Coverage", zorder=3)
    for b, v in zip(b1, targets):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.45, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.4)
    for b, v in zip(b2, empiricals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.45, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels)
    ax1.set_ylabel("Marginal Coverage (%)")
    ax1.set_ylim(84, 102.5)
    ax1.set_title("(a) Split Conformal APS Finite-Sample Coverage")
    ax1.grid(axis="y", color=PALETTE["grid"], linestyle="--", linewidth=0.7, zorder=0)
    ax1.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Average Set Size + Singleton Rate & Singleton Accuracy
    avg_sizes = [r["avg_set_size"] for r in conformal_rows]
    sing_rates = [r["singleton_rate_pct"] for r in conformal_rows]
    sing_accs = [r["singleton_accuracy_pct"] for r in conformal_rows]

    b3 = ax2.bar(x - w / 2, sing_rates, width=w, color=PALETTE["teal"], edgecolor="#1E293B", linewidth=0.7, label="Singleton Auto-Route Rate (%)", zorder=3)
    b4 = ax2.bar(x + w / 2, sing_accs, width=w, color=PALETTE["amber"], edgecolor="#1E293B", linewidth=0.7, label="Singleton Accuracy (%)", zorder=3)
    for b, v in zip(b3, sing_rates):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.9, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.2)
    for b, v in zip(b4, sing_accs):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.9, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels)
    ax2.set_ylabel("Singleton Rate / Accuracy (%)")
    ax2.set_ylim(55, 106)
    ax2.grid(axis="y", color=PALETTE["grid"], linestyle="--", linewidth=0.7, zorder=0)
    ax2.spines["top"].set_visible(False)

    ax2_r = ax2.twinx()
    ax2_r.plot(x, avg_sizes, color=PALETTE["vermilion"], marker="D", markersize=6.5, linewidth=2.2, label="Avg Set Size E[|C(x)|]", zorder=5)
    for xi, sv in zip(x, avg_sizes):
        ax2_r.annotate(
            f"E[|C|]={sv:.2f}",
            (xi, sv),
            textcoords="offset points",
            xytext=(0, 11),
            ha="center",
            fontsize=8.2,
            fontweight="bold",
            color="#9A3412",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor=PALETTE["vermilion"], linewidth=0.9, alpha=0.95),
            zorder=6,
        )
    ax2_r.set_ylabel("Average Prediction Set Size E[|C(x)|]", color=PALETTE["vermilion"])
    ax2_r.set_ylim(0.90, max(avg_sizes) + 0.45)
    ax2_r.spines["top"].set_visible(False)

    # Combined clean legend at bottom left
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=8.0, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    ax2.set_title("(b) Efficiency: Singleton Auto-Route & Avg Set Size")

    fig.tight_layout(pad=1.6)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig5_confusion_matrix(cm: np.ndarray, out_path: Path) -> None:
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_pct = (cm / row_sums) * 100.0
    short_names = [DEPT_SHORT[d] for d in DEPTS]

    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    im = ax.imshow(cm_pct, cmap="Blues", vmin=0.0, vmax=100.0)

    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            pct = cm_pct[i, j]
            cnt = int(cm[i, j])
            txt_col = "#FFFFFF" if pct >= 52.0 else "#0F172A"
            ax.text(
                j,
                i,
                f"{pct:.1f}%\n({cnt})",
                ha="center",
                va="center",
                color=txt_col,
                fontsize=9.0,
                fontweight="bold" if i == j else "normal",
            )

    ax.set_xticks(range(N_CLASSES))
    ax.set_xticklabels(short_names, rotation=22, ha="right")
    ax.set_yticks(range(N_CLASSES))
    ax.set_yticklabels(short_names)
    ax.set_xlabel("Predicted Department (B5 Proposed Full CRS)")
    ax.set_ylabel("True Department (Locked Real Test, N = 805)")
    ax.set_title("Row-Normalized 6-Department Confusion Matrix — Full CRS (0.60 / 0.28 / 0.12)", pad=10)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row-Normalized Recall (%)")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# MARKDOWN + IEEE TWO-COLUMN LATEX TABLE GENERATOR
# =============================================================================


def build_benchmark_tables_md(summary: dict[str, Any], error_tax: dict[str, Any]) -> str:
    models = summary["eval1_five_model_benchmark"]["models"]
    boot = summary["eval5_significance"]["bootstrap"]["model_macro_f1_ci95"]
    deltas = summary["eval5_significance"]["bootstrap"]["paired_delta_macro_f1_ci95"]
    mcn = summary["eval5_significance"]["mcnemar_vs_B5"]
    order = ["B1_Keyword_Regex", "B2_TFIDF_LogReg", "B3_MiniLM_Dense_SVC", "B4_Hybrid_P_Only", "B5_Proposed_Full_CRS"]
    pretty = {
        "B1_Keyword_Regex": "B1: Keyword / Regex",
        "B2_TFIDF_LogReg": "B2: TF-IDF + LogReg",
        "B3_MiniLM_Dense_SVC": "B3: MiniLM Dense SVC",
        "B4_Hybrid_P_Only": "B4: Hybrid P(d)-Only",
        "B5_Proposed_Full_CRS": "**B5: Proposed Full CRS**",
    }
    pretty_tex = {
        "B1_Keyword_Regex": r"B1: Keyword / Regex",
        "B2_TFIDF_LogReg": r"B2: TF-IDF + LogReg",
        "B3_MiniLM_Dense_SVC": r"B3: MiniLM Dense SVC",
        "B4_Hybrid_P_Only": r"B4: Hybrid $P(d)$-Only",
        "B5_Proposed_Full_CRS": r"\textbf{B5: Proposed Full CRS}",
    }

    lines: list[str] = [
        "# Complaint Pulse v4.1 — Publication-Grade Benchmark & Statistical Tables",
        "",
        f"- **Generated UTC:** `{summary['metadata']['generated_utc']}`",
        f"- **Git Commit:** `{summary['metadata']['git_sha'][:12]}` | **Seed:** `{SEED}`",
        f"- **Train Split:** `{summary['data_integrity']['train_rows']}` rows (`SHA-256: {summary['data_integrity']['train_sha256'][:16]}...`)",
        f"- **Locked Test Split:** `{summary['data_integrity']['locked_test_rows']}` 100% real emails (`SHA-256: {summary['data_integrity']['locked_test_sha256'][:16]}...`, exact & normalized overlap = `0`)",
        f"- **OOF Temperature Scalar (`T*` fitted strictly on Train OOF):** `{summary['eval2_cv_simplex']['oof_temperature_T']:.4f}` (preserves exact `CRS` `argmax` 100%; raw uncalibrated `CRS` ECE = `{summary['eval1_five_model_benchmark']['b5_raw_uncalibrated_crs_ece']:.4f}`)",
        "",
        "---",
        "",
        "## Table 1 — 5-Model Head-to-Head Benchmark on Locked Real Test (`N = 805`)",
        "",
        "| Model | Macro F1 (95% CI) | Weighted F1 | Accuracy | Global ECE ↓ | Classwise ECE ↓ | Brier ↓ | CPU p50 / p95 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k in order:
        m = models[k]
        ci = boot[k]
        lat = m["cpu_latency"]
        lines.append(
            f"| {pretty[k]} | {m['macro_f1']:.4f} [{ci['ci95_low']:.4f}, {ci['ci95_high']:.4f}] | "
            f"{m['weighted_f1']:.4f} | {m['accuracy']:.4f} | {m['ece_global_10bin']:.4f} | "
            f"{m['ece_classwise_10bin']:.4f} | {m['brier_multiclass']:.4f} | {lat['p50_ms']:.2f} / {lat['p95_ms']:.2f} |"
        )

    b5_live = summary["eval1_five_model_benchmark"]["b5_live_with_6layer_normalizer"]
    lines.extend(
        [
            "",
            f"> **Live Pipeline Note:** Invoking `EnterpriseV3Engine.predict_department_and_sop(\"\", text, bypass_ood=True)` end-to-end (with the 6-layer noisy-text normalizer active on clean benchmark text) achieves Macro F1 = `{b5_live['macro_f1']:.4f}`, Accuracy = `{b5_live['accuracy']:.4f}` (`Δ = {b5_live['macro_f1'] - models['B5_Proposed_Full_CRS']['macro_f1']:+.4f}`), while retaining `32/32` recovery on messy SMS/QWERTY/Tanglish production messages.",
            "",
            "### Per-Department F1 Breakdown (`N = 805`)",
            "",
            "| Model | IT_ACCESS | NETWORK | APPLICATION | SECURITY | PAYMENT | NON_IT |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for k in order:
        pf = models[k]["per_class_f1"]
        lines.append(
            f"| {pretty[k]} | {pf['IT_ACCESS']:.4f} | {pf['NETWORK']:.4f} | {pf['APPLICATION']:.4f} | "
            f"{pf['SECURITY']:.4f} | {pf['PAYMENT']:.4f} | {pf['NON_IT']:.4f} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## Table 2 — Statistical Significance: Exact McNemar & Paired Stratified Bootstrap (`B5` vs Baselines)",
            "",
            "| Comparison | ΔMacro F1 (95% Paired Bootstrap CI) | b (B5✓ Base✗) | c (B5✗ Base✓) | Test Method | Stat | Exact/Two-Sided p-value | Significant (p < 0.05) |",
            "|---|---:|---:|---:|---|---:|---:|:---:|",
        ]
    )
    for base in order[:-1]:
        mc = mcn[base]
        dl = deltas[f"B5_Proposed_Full_CRS_vs_{base}"]
        p_str = f"{mc['p_value']:.2e}" if mc["p_value"] < 1e-4 else f"{mc['p_value']:.4f}"
        lines.append(
            f"| B5 vs {pretty[base]} | {dl['delta_point']:+.4f} [{dl['ci95_low']:+.4f}, {dl['ci95_high']:+.4f}] | "
            f"{mc['b_proposed_only_correct']} | {mc['c_baseline_only_correct']} | `{mc['method']}` | "
            f"{mc['statistic']:.4f} | `{p_str}` | {'YES' if mc['significant_0_05'] else 'NO'} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## Table 3 — Split Conformal Prediction (APS, Calibrated on Train OOF `N = 6,637`)",
            "",
            "| Miscoverage ε | Target Coverage | Empirical Coverage (N=805) | Avg Set Size E[\\|C(x)\\|] | Singleton Auto-Route % | Singleton Accuracy % | Multi-Label Escalation % |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in summary["eval3_split_conformal_aps"]["levels"]:
        lines.append(
            f"| {r['epsilon']:.2f} | {r['target_coverage_pct']:.1f}% | **{r['empirical_coverage_pct']:.2f}%** | "
            f"{r['avg_set_size']:.3f} | {r['singleton_rate_pct']:.2f}% ({r['singleton_count']}) | "
            f"**{r['singleton_accuracy_pct']:.2f}%** | {r['multi_label_escalation_pct']:.2f}% |"
        )

    rc = summary["eval4_selective_risk_coverage"]
    lines.extend(
        [
            "",
            "---",
            "",
            "## Table 4 — Selective Risk–Coverage Sweep & AURC (`B5 Full CRS` vs `B4 P-Only`)",
            "",
            f"- **`B5 Full CRS` AURC:** `{rc['aurc_B5_full_crs']['aurc']:.5f}` (E-AURC: `{rc['aurc_B5_full_crs']['e_aurc']:.5f}`) vs **`B4 P-Only` AURC:** `{rc['aurc_B4_p_only']['aurc']:.5f}` (E-AURC: `{rc['aurc_B4_p_only']['e_aurc']:.5f}`)",
            f"- **Production Operating Gate (`conf >= 0.50` & `margin >= 0.08`):** Coverage = `{rc['production_gate_B5']['coverage_pct']:.2f}%`, Auto-Routed Accuracy = `{rc['production_gate_B5']['auto_routed_accuracy_pct']:.2f}%`, Auto-Routed Macro F1 = `{rc['production_gate_B5']['auto_routed_macro_f1']:.4f}`, Review Rate = `{rc['production_gate_B5']['review_rate_pct']:.2f}%`",
            "",
            "| Threshold τ | Coverage % | Auto-Routed Accuracy % | Auto-Routed Macro F1 | Review Rate % |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for r in rc["threshold_sweep_B5"]:
        lines.append(
            f"| {r['threshold']:.2f} | {r['coverage_pct']:.2f}% | {r['auto_routed_accuracy_pct']:.2f}% | "
            f"{r['auto_routed_macro_f1']:.4f} | {r['review_rate_pct']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## Table 5 — Top Confusion Pairs (`B5 Full CRS`, Total Errors = "
            f"`{error_tax['total_errors']}/{error_tax['total_samples']}`)",
            "",
            "| Rank | True Dept → Predicted Dept | Count | Share of Errors | Mean Calibrated Conf |",
            "|---:|---|---:|---:|---:|",
        ]
    )
    for idx, cp in enumerate(error_tax["top_confusion_pairs"][:8], 1):
        lines.append(
            f"| {idx} | `{cp['true_dept']} -> {cp['pred_dept']}` | {cp['count']} | {cp['share_of_errors_pct']:.1f}% | {cp['mean_calibrated_conf']:.4f} |"
        )

    # IEEE Two-Column LaTeX Table (Table I)
    lines.extend(
        [
            "",
            "---",
            "",
            "## IEEE Two-Column LaTeX Export (`Table I` & `Table II`)",
            "",
            "```latex",
            r"\begin{table*}[t]",
            r"\centering",
            r"\caption{Five-Model Head-to-Head Evaluation on the 100\% Real Locked Test Set ($N = 805$, 6 Enterprise Departments, CPU-Only).}",
            r"\label{tab:five_model_benchmark}",
            r"\begin{tabular}{lccccccc}",
            r"\toprule",
            r"\textbf{Model} & \textbf{Macro F1 (95\% CI)} & \textbf{W-F1} & \textbf{Acc.} & \textbf{ECE $\downarrow$} & \textbf{CW-ECE $\downarrow$} & \textbf{Brier $\downarrow$} & \textbf{p50 / p95 (ms)} \\",
            r"\midrule",
        ]
    )
    for k in order:
        m = models[k]
        ci = boot[k]
        lat = m["cpu_latency"]
        lines.append(
            f"{pretty_tex[k]} & {m['macro_f1']:.4f} [{ci['ci95_low']:.4f}, {ci['ci95_high']:.4f}] & "
            f"{m['weighted_f1']:.4f} & {m['accuracy']:.4f} & {m['ece_global_10bin']:.4f} & "
            f"{m['ece_classwise_10bin']:.4f} & {m['brier_multiclass']:.4f} & {lat['p50_ms']:.2f} / {lat['p95_ms']:.2f} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table*}",
            "",
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{Split Conformal Prediction (APS) on Locked Test ($N = 805$, Calibrated Strictly on Train OOF $N = 6,637$).}",
            r"\label{tab:conformal_aps}",
            r"\begin{tabular}{ccccc}",
            r"\toprule",
            r"$\varepsilon$ & \textbf{Target} & \textbf{Emp. Cov.} & $\mathbb{E}[|C(x)|]$ & \textbf{Sing. Acc.} \\",
            r"\midrule",
        ]
    )
    for r in summary["eval3_split_conformal_aps"]["levels"]:
        lines.append(
            f"{r['epsilon']:.2f} & {r['target_coverage_pct']:.0f}\\% & {r['empirical_coverage_pct']:.2f}\\% & "
            f"{r['avg_set_size']:.3f} & {r['singleton_accuracy_pct']:.2f}\\% \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


# =============================================================================
# MAIN EXECUTION PIPELINE
# =============================================================================


def main() -> int:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("COMPLAINT PULSE v4.1 — PUBLICATION-GRADE BENCHMARK & CONFORMAL SUITE")
    print("=" * 80)

    # -------------------------------------------------------------------------
    # STEP 0: DATA INTEGRITY & ZERO-LEAKAGE HARD ASSERTIONS
    # -------------------------------------------------------------------------
    print("\n[STEP 0] Auditing dataset integrity, SHA-256 hashes & zero overlap...")
    train_rows = load_jsonl(DATA_TRAIN)
    test_rows = load_jsonl(DATA_TEST)
    train_sha = sha256_file(DATA_TRAIN)
    test_sha = sha256_file(DATA_TEST)

    assert len(train_rows) == 6637, f"Expected 6637 train rows, got {len(train_rows)}"
    assert len(test_rows) == 805, f"Expected 805 locked-test rows, got {len(test_rows)}"
    assert set(r["department"] for r in train_rows) == set(DEPTS)
    assert set(r["department"] for r in test_rows) == set(DEPTS)

    tr_texts = [str(r["text"]) for r in train_rows]
    te_texts = [str(r["text"]) for r in test_rows]
    y_tr = np.array([DEPT_TO_IDX[r["department"]] for r in train_rows], dtype=np.int64)
    y_te = np.array([DEPT_TO_IDX[r["department"]] for r in test_rows], dtype=np.int64)

    exact_overlap = len(set(tr_texts) & set(te_texts))
    norm_overlap = len({normalize_for_overlap(t) for t in tr_texts} & {normalize_for_overlap(t) for t in te_texts})
    assert exact_overlap == 0, f"Exact train/test overlap detected: {exact_overlap}"
    assert norm_overlap == 0, f"Normalized train/test overlap detected: {norm_overlap}"
    print(f"  Train={len(train_rows)} (SHA256={train_sha[:12]}...) | LockedTest={len(test_rows)} (SHA256={test_sha[:12]}...)")
    print("  HARD ASSERT exact_overlap=0 & normalized_overlap=0: PASS")

    # Record SHA-256 of read-only v3_6dept model files
    model_hashes = {
        p.name: sha256_file(p)
        for p in sorted(MODELS_DIR.iterdir())
        if p.is_file()
    }

    # Load offline MiniLM embedder + exact production EnterpriseV3Engine (READ-ONLY!)
    print("\n[LOAD] Initializing offline MiniLMEmbedder & production EnterpriseV3Engine...")
    embedder = MiniLMEmbedder()
    engine = EnterpriseV3Engine(
        models_dir=MODELS_DIR,
        sop_kb_path=SOP_KB_PATH,
        embedder=embedder,
    )
    assert abs(engine.alpha - ALPHA_PROD) < 1e-6
    assert abs(engine.beta - BETA_PROD) < 1e-6
    assert abs(engine.gamma - GAMMA_PROD) < 1e-6
    assert engine.subclusters is not None

    print("  Encoding Train (6,637) & Locked Test (805) with offline CPU all-MiniLM-L6-v2...")
    t_emb = time.perf_counter()
    emb_tr = l2_norm(embedder.encode(tr_texts))
    emb_te = l2_norm(embedder.encode(te_texts))
    print(f"  Embeddings ready in {time.perf_counter() - t_emb:.1f}s (dim={emb_tr.shape[1]})")

    # -------------------------------------------------------------------------
    # EVAL 2 FIRST (LEAK-FREE 5-FOLD CV SIMPLEX + OOF CALIBRATION FOR CRS/APS)
    # -------------------------------------------------------------------------
    print("\n[EVAL 2] Running leak-free 5-fold Stratified CV on Train (fitting fold classifiers & sub-clusters inside each fold)...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    p_oof = np.zeros((len(train_rows), N_CLASSES), dtype=np.float64)
    s_oof = np.zeros((len(train_rows), N_CLASSES), dtype=np.float64)
    r_oof = compute_prod_r_scores(tr_texts)
    fold_ids = np.zeros(len(train_rows), dtype=np.int64)

    # Optimal K per department from production subclusters metadata (fixed architectural hyperparameter)
    dept_k_map = {d: int(engine.subclusters[d]["optimal_k"]) for d in DEPTS}

    for fold_idx, (tr_i, va_i) in enumerate(skf.split(emb_tr, y_tr)):
        fold_ids[va_i] = fold_idx
        tf_f = build_v3_tfidf_union()
        X_tr_sp = tf_f.fit_transform([tr_texts[i] for i in tr_i])
        X_va_sp = tf_f.transform([tr_texts[i] for i in va_i])
        X_tr_f = hstack([csr_matrix(emb_tr[tr_i] * engine.dense_scale), X_tr_sp * engine.sparse_scale]).tocsr()
        X_va_f = hstack([csr_matrix(emb_tr[va_i] * engine.dense_scale), X_va_sp * engine.sparse_scale]).tocsr()

        clf_f = CalibratedClassifierCV(
            LinearSVC(C=0.6, class_weight="balanced", random_state=SEED),
            cv=5,
            method="sigmoid",
        )
        clf_f.fit(X_tr_f, y_tr[tr_i])
        pr_va = clf_f.predict_proba(X_va_f)
        p_oof[va_i] = pr_va / np.maximum(pr_va.sum(axis=1, keepdims=True), 1e-12)

        # Fit per-dept KMeans strictly inside fold tr_i (ZERO leakage!)
        fold_cents: dict[str, np.ndarray] = {}
        for di, d in enumerate(DEPTS):
            d_mask = tr_i[y_tr[tr_i] == di]
            km = KMeans(n_clusters=dept_k_map[d], init="k-means++", n_init=10, random_state=SEED)
            km.fit(emb_tr[d_mask])
            fold_cents[d] = l2_norm(km.cluster_centers_)
        s_oof[va_i] = compute_subcluster_s_scores(emb_tr[va_i], fold_cents)
        fold_f1 = f1_score(y_tr[va_i], np.argmax(combine_crs(p_oof[va_i], s_oof[va_i], r_oof[va_i], ALPHA_PROD, BETA_PROD, GAMMA_PROD), axis=1), average="macro")
        print(f"  Fold {fold_idx + 1}/5 complete — OOF CRS Macro F1 = {fold_f1:.4f}")

    # Sweep exact simplex grid on 5-fold OOF
    alpha_grid = (0.40, 0.50, 0.60, 0.70, 0.80, 1.00)
    beta_grid = (0.00, 0.10, 0.20, 0.28, 0.30, 0.40)
    grid_rows: list[dict[str, Any]] = []
    for a in alpha_grid:
        for b in beta_grid:
            g = round(1.0 - a - b, 2)
            if g < -1e-9:
                continue
            g = max(0.0, g)
            crs_abg = combine_crs(p_oof, s_oof, r_oof, a, b, g)
            preds_abg = np.argmax(crs_abg, axis=1)
            fold_f1s = [
                float(f1_score(y_tr[fold_ids == fi], preds_abg[fold_ids == fi], average="macro"))
                for fi in range(5)
            ]
            # Cross-fitted OOF temperature for calibrated ECE of this grid point
            t_abg = fit_temperature_oof(crs_abg, y_tr)
            cal_abg = apply_temperature(crs_abg, t_abg)
            grid_rows.append(
                {
                    "alpha": a,
                    "beta": b,
                    "gamma": g,
                    "cv_macro_f1": round(float(f1_score(y_tr, preds_abg, average="macro")), 4),
                    "cv_macro_f1_fold_mean": round(float(np.mean(fold_f1s)), 4),
                    "cv_macro_f1_fold_std": round(float(np.std(fold_f1s)), 4),
                    "cv_accuracy": round(float(accuracy_score(y_tr, preds_abg)), 4),
                    "cv_ece_raw": round(compute_global_ece(crs_abg, y_tr), 4),
                    "cv_ece_temp_calibrated": round(compute_global_ece(cal_abg, y_tr), 4),
                    "oof_temp_T": round(t_abg, 4),
                    "is_production": bool(abs(a - ALPHA_PROD) < 1e-6 and abs(b - BETA_PROD) < 1e-6),
                }
            )

    local_neighbors = [
        r
        for r in grid_rows
        if abs(r["alpha"] - ALPHA_PROD) <= 0.1001
        and abs(r["beta"] - BETA_PROD) <= 0.1001
        and abs(r["gamma"] - GAMMA_PROD) <= 0.1001
    ]
    local_f1s = [r["cv_macro_f1"] for r in local_neighbors]
    local_radius = round(float(max(local_f1s) - min(local_f1s)), 4)
    best_grid_row = max(grid_rows, key=lambda r: r["cv_macro_f1"])
    prod_grid_row = next(r for r in grid_rows if r["is_production"])

    # Fit exact OOF temperature scalar T* strictly on Train OOF CRS(0.60, 0.28, 0.12)
    crs_oof_prod = combine_crs(p_oof, s_oof, r_oof, ALPHA_PROD, BETA_PROD, GAMMA_PROD)
    t_star_oof = fit_temperature_oof(crs_oof_prod, y_tr)
    crs_oof_cal = apply_temperature(crs_oof_prod, t_star_oof)
    print(
        f"  Simplex grid ({len(grid_rows)} points): Prod (0.60,0.28,0.12) CV F1={prod_grid_row['cv_macro_f1']:.4f} "
        f"| Best CV F1={best_grid_row['cv_macro_f1']:.4f} at ({best_grid_row['alpha']},{best_grid_row['beta']},{best_grid_row['gamma']}) "
        f"| Local ±0.10 radius={local_radius:.4f} | OOF T*={t_star_oof:.4f}"
    )

    # -------------------------------------------------------------------------
    # EVAL 1: 5-MODEL HEAD-TO-HEAD BENCHMARK ON LOCKED TEST (N = 805)
    # -------------------------------------------------------------------------
    print("\n[EVAL 1] Training B1/B2/B3 strictly on Train & evaluating all 5 models on Locked Test (N=805)...")

    # B1: Deterministic Keyword / Regex Router
    b1_router = KeywordRegexRouterB1()
    y_pred_b1, probs_b1 = b1_router.predict_batch(te_texts)

    # B2: Plain TF-IDF + Logistic Regression (trained strictly on Train)
    b2_vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=25000)
    X_tr_b2 = b2_vec.fit_transform(tr_texts)
    X_te_b2 = b2_vec.transform(te_texts)
    b2_clf = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=SEED)
    b2_clf.fit(X_tr_b2, y_tr)
    probs_b2 = b2_clf.predict_proba(X_te_b2)
    y_pred_b2 = np.argmax(probs_b2, axis=1)

    # B3: Pure Dense MiniLM 384-d + Calibrated LinearSVC (trained strictly on Train)
    b3_clf = CalibratedClassifierCV(
        LinearSVC(class_weight="balanced", random_state=SEED),
        cv=5,
        method="sigmoid",
    )
    b3_clf.fit(emb_tr, y_tr)
    probs_b3 = b3_clf.predict_proba(emb_te)
    probs_b3 = probs_b3 / np.maximum(probs_b3.sum(axis=1, keepdims=True), 1e-12)
    y_pred_b3 = np.argmax(probs_b3, axis=1)

    # B4: Exact v3_6dept Calibrated Hybrid P(d)-Only
    probs_b4 = engine._dept_probs_batch(te_texts, emb_te).astype(np.float64)
    y_pred_b4 = np.argmax(probs_b4, axis=1)

    # B5: Exact v3_6dept Full CRS(d) = 0.60*P(d) + 0.28*S(d) + 0.12*R(d)
    prod_centroids = {d: engine.subclusters[d]["centroids"] for d in DEPTS}
    s_te = compute_subcluster_s_scores(emb_te, prod_centroids)
    r_te = compute_prod_r_scores(te_texts)
    crs_te_raw = combine_crs(probs_b4, s_te, r_te, ALPHA_PROD, BETA_PROD, GAMMA_PROD)
    probs_b5_cal = apply_temperature(crs_te_raw, t_star_oof)
    y_pred_b5 = np.argmax(crs_te_raw, axis=1)
    assert np.array_equal(y_pred_b5, np.argmax(probs_b5_cal, axis=1)), "Temperature scaling must preserve argmax!"
    b5_raw_ece = round(compute_global_ece(crs_te_raw, y_te), 4)

    # Also evaluate exact live EnterpriseV3Engine.predict_department_and_sop("", text, bypass_ood=True)
    # (includes 6-layer noisy-text normalizer) for complete transparency
    live_crs_mat = np.zeros((len(te_texts), N_CLASSES), dtype=np.float64)
    for i, txt in enumerate(te_texts):
        out_live = engine.predict_department_and_sop("", txt, bypass_ood=True)
        for j, d in enumerate(DEPTS):
            live_crs_mat[i, j] = out_live["crs_scores"][d]
    b5_live_cal = apply_temperature(live_crs_mat, t_star_oof)
    b5_live_metrics = compute_classification_metrics(b5_live_cal, y_te, y_pred_override=np.argmax(live_crs_mat, axis=1))

    # Warm Single-Email CPU Latency (20 warmup + 150 timed calls)
    print("  Benchmarking warm single-email CPU latency (20 warmup + 150 timed calls per model)...")
    lat_b1 = measure_latency_ms(lambda t: b1_router.predict_one(t), te_texts)
    lat_b2 = measure_latency_ms(lambda t: b2_clf.predict_proba(b2_vec.transform([t])), te_texts)

    def _run_b3(t: str) -> Any:
        v = l2_norm(embedder.encode([t]))
        return b3_clf.predict_proba(v)

    def _run_b4(t: str) -> Any:
        v = l2_norm(embedder.encode([t]))
        return engine._dept_probs_batch([t], v)

    def _run_b5(t: str) -> Any:
        return engine.predict_department_and_sop("", t, bypass_ood=True)

    lat_b3 = measure_latency_ms(_run_b3, te_texts)
    lat_b4 = measure_latency_ms(_run_b4, te_texts)
    lat_b5 = measure_latency_ms(_run_b5, te_texts)

    metrics_by_model = {
        "B1_Keyword_Regex": {
            **compute_classification_metrics(probs_b1, y_te, y_pred_override=y_pred_b1),
            "cpu_latency": lat_b1,
            "rule_count": b1_router.rule_count,
            "fallback_class": b1_router.FALLBACK_DEPT,
        },
        "B2_TFIDF_LogReg": {
            **compute_classification_metrics(probs_b2, y_te),
            "cpu_latency": lat_b2,
        },
        "B3_MiniLM_Dense_SVC": {
            **compute_classification_metrics(probs_b3, y_te),
            "cpu_latency": lat_b3,
        },
        "B4_Hybrid_P_Only": {
            **compute_classification_metrics(probs_b4, y_te),
            "cpu_latency": lat_b4,
        },
        "B5_Proposed_Full_CRS": {
            **compute_classification_metrics(probs_b5_cal, y_te, y_pred_override=y_pred_b5),
            "raw_uncalibrated_crs_ece": b5_raw_ece,
            "oof_temperature_T": round(t_star_oof, 4),
            "cpu_latency": lat_b5,
        },
    }

    for k, m in metrics_by_model.items():
        print(
            f"  {k:22s} | MacroF1={m['macro_f1']:.4f} | Acc={m['accuracy']:.4f} | "
            f"ECE={m['ece_global_10bin']:.4f} | CW-ECE={m['ece_classwise_10bin']:.4f} | "
            f"Brier={m['brier_multiclass']:.4f} | p50={m['cpu_latency']['p50_ms']:.2f}ms"
        )

    # -------------------------------------------------------------------------
    # EVAL 3: SPLIT CONFORMAL PREDICTION (APS)
    # -------------------------------------------------------------------------
    print("\n[EVAL 3] Evaluating Split Conformal Prediction (APS) calibrated strictly on Train OOF...")
    conformal_levels = evaluate_split_conformal_aps(
        probs_cal=crs_oof_cal,
        y_cal=y_tr,
        probs_test=probs_b5_cal,
        y_test=y_te,
        epsilons=(0.10, 0.05, 0.02),
    )
    for r in conformal_levels:
        print(
            f"  ε={r['epsilon']:.2f} (Target {r['target_coverage_pct']:.0f}%): "
            f"EmpCov={r['empirical_coverage_pct']:.2f}% | E[|C|]={r['avg_set_size']:.3f} | "
            f"SingletonRate={r['singleton_rate_pct']:.2f}% | SingletonAcc={r['singleton_accuracy_pct']:.2f}%"
        )
        assert r["valid_within_2pct"], f"Conformal coverage invalid for ε={r['epsilon']}: {r}"

    # -------------------------------------------------------------------------
    # EVAL 4: SELECTIVE RISK-COVERAGE & AURC
    # -------------------------------------------------------------------------
    print("\n[EVAL 4] Computing Selective Risk-Coverage curves & AURC (B4 P-only vs B5 Full CRS)...")
    confs_b4 = np.max(probs_b4, axis=1)
    confs_b5_cal = np.max(probs_b5_cal, axis=1)
    confs_b5_raw = np.max(crs_te_raw, axis=1)
    sorted_raw = np.sort(crs_te_raw, axis=1)
    margins_b5_raw = sorted_raw[:, -1] - sorted_raw[:, -2]

    aurc_b4 = compute_aurc(confs_b4, y_pred_b4 == y_te)
    aurc_b5 = compute_aurc(confs_b5_cal, y_pred_b5 == y_te)
    print(f"  AURC B4 (P-only) = {aurc_b4['aurc']:.5f} | AURC B5 (Full CRS) = {aurc_b5['aurc']:.5f} (E-AURC={aurc_b5['e_aurc']:.5f})")

    tau_grid = (0.00, 0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90)
    sweep_b5 = []
    for tau in tau_grid:
        mask = confs_b5_cal >= tau
        cov = float(np.mean(mask))
        auto_n = int(np.sum(mask))
        rev_n = int(np.sum(~mask))
        sel_acc = float(accuracy_score(y_te[mask], y_pred_b5[mask])) if auto_n > 0 else 0.0
        sel_f1 = float(f1_score(y_te[mask], y_pred_b5[mask], average="macro", zero_division=0)) if auto_n > 0 else 0.0
        sweep_b5.append(
            {
                "threshold": tau,
                "coverage_pct": round(cov * 100.0, 2),
                "auto_routed_accuracy_pct": round(sel_acc * 100.0, 2),
                "auto_routed_macro_f1": round(sel_f1, 4),
                "review_rate_pct": round((1.0 - cov) * 100.0, 2),
                "auto_routed_n": auto_n,
                "review_n": rev_n,
            }
        )

    # Exact production gate from api/ml_v3/engine.py (raw CRS >= 0.50 AND margin >= 0.08)
    prod_mask = (confs_b5_raw >= PROD_CONF_THRESH) & (margins_b5_raw >= PROD_MARGIN_THRESH)
    prod_gate = {
        "rule": f"raw_crs >= {PROD_CONF_THRESH} AND margin >= {PROD_MARGIN_THRESH}",
        "coverage_pct": round(float(np.mean(prod_mask)) * 100.0, 2),
        "auto_routed_accuracy_pct": round(float(accuracy_score(y_te[prod_mask], y_pred_b5[prod_mask])) * 100.0, 2),
        "auto_routed_macro_f1": round(float(f1_score(y_te[prod_mask], y_pred_b5[prod_mask], average="macro")), 4),
        "review_rate_pct": round(float(np.mean(~prod_mask)) * 100.0, 2),
        "auto_routed_n": int(np.sum(prod_mask)),
        "review_n": int(np.sum(~prod_mask)),
    }
    print(
        f"  Prod Gate: cov={prod_gate['coverage_pct']:.2f}% | sel_acc={prod_gate['auto_routed_accuracy_pct']:.2f}% | "
        f"sel_f1={prod_gate['auto_routed_macro_f1']:.4f} | review={prod_gate['review_rate_pct']:.2f}%"
    )

    # Conformal APS vs Raw Threshold Gating comparison at matched coverage
    conformal_vs_raw = []
    for r in conformal_levels:
        target_cov = r["singleton_rate_pct"] / 100.0
        # Find raw threshold achieving closest coverage to singleton rate
        raw_q = float(np.quantile(confs_b5_raw, max(0.0, 1.0 - target_cov)))
        rmask = confs_b5_raw >= raw_q
        raw_acc = float(accuracy_score(y_te[rmask], y_pred_b5[rmask])) * 100.0 if np.any(rmask) else 0.0
        conformal_vs_raw.append(
            {
                "epsilon": r["epsilon"],
                "aps_singleton_coverage_pct": r["singleton_rate_pct"],
                "aps_singleton_accuracy_pct": r["singleton_accuracy_pct"],
                "aps_marginal_set_coverage_pct": r["empirical_coverage_pct"],
                "matched_raw_crs_threshold": round(raw_q, 4),
                "matched_raw_coverage_pct": round(float(np.mean(rmask)) * 100.0, 2),
                "matched_raw_accuracy_pct": round(raw_acc, 2),
            }
        )

    # -------------------------------------------------------------------------
    # EVAL 5: EXACT MCNEMAR & 1,000-SAMPLE PAIRED STRATIFIED BOOTSTRAP
    # -------------------------------------------------------------------------
    print("\n[EVAL 5] Running Exact McNemar tests & 1,000-sample paired stratified bootstrap...")
    preds_map = {
        "B1_Keyword_Regex": y_pred_b1,
        "B2_TFIDF_LogReg": y_pred_b2,
        "B3_MiniLM_Dense_SVC": y_pred_b3,
        "B4_Hybrid_P_Only": y_pred_b4,
        "B5_Proposed_Full_CRS": y_pred_b5,
    }
    mcnemar_vs_b5 = {
        k: mcnemar_exact_or_chi2(y_te, y_pred_b5, preds_map[k])
        for k in ("B1_Keyword_Regex", "B2_TFIDF_LogReg", "B3_MiniLM_Dense_SVC", "B4_Hybrid_P_Only")
    }
    bootstrap_res = paired_stratified_bootstrap(y_te, preds_map, "B5_Proposed_Full_CRS", n_boot=1000, seed=SEED)
    for k, mc in mcnemar_vs_b5.items():
        print(f"  McNemar B5 vs {k:20s}: b={mc['b_proposed_only_correct']:3d} c={mc['c_baseline_only_correct']:2d} method={mc['method']} p={mc['p_value']:.4e}")

    # -------------------------------------------------------------------------
    # EVAL 6: AUTOMATED FAILURE & CONFUSION TAXONOMY (PII-SCRUBBED)
    # -------------------------------------------------------------------------
    print("\n[EVAL 6] Building PII-scrubbed failure & confusion taxonomy...")
    cm_b5 = confusion_matrix(y_te, y_pred_b5, labels=list(range(N_CLASSES)))
    err_indices = np.where(y_pred_b5 != y_te)[0]
    corr_indices = np.where(y_pred_b5 == y_te)[0]

    pair_buckets: dict[tuple[str, str], list[int]] = {}
    top2_hits = 0
    borderline_hits = 0
    high_conf_errors: list[dict[str, Any]] = []
    source_err_counter: Counter[str] = Counter()

    for idx in err_indices:
        td = DEPTS[int(y_te[idx])]
        pd = DEPTS[int(y_pred_b5[idx])]
        pair_buckets.setdefault((td, pd), []).append(int(idx))
        source_err_counter[str(test_rows[idx].get("source", "unknown"))] += 1
        top2 = np.argsort(-probs_b5_cal[idx])[:2]
        if int(y_te[idx]) in top2:
            top2_hits += 1
        if float(margins_b5_raw[idx]) < 0.15 or int(y_te[idx]) in top2:
            borderline_hits += 1
        if float(confs_b5_cal[idx]) >= 0.85:
            scrubbed = mask_text(str(test_rows[idx]["text"])).masked_text[:180]
            high_conf_errors.append(
                {
                    "id": str(test_rows[idx]["id"]),
                    "source": str(test_rows[idx].get("source", "unknown")),
                    "true_dept": td,
                    "pred_dept": pd,
                    "calibrated_conf": round(float(confs_b5_cal[idx]), 4),
                    "raw_crs_conf": round(float(confs_b5_raw[idx]), 4),
                    "raw_crs_margin": round(float(margins_b5_raw[idx]), 4),
                    "true_dept_prob": round(float(probs_b5_cal[idx, int(y_te[idx])]), 4),
                    "scrubbed_excerpt": scrubbed,
                }
            )

    high_conf_errors.sort(key=lambda r: -r["calibrated_conf"])
    top_confusion_pairs = sorted(
        [
            {
                "true_dept": td,
                "pred_dept": pd,
                "count": len(idxs),
                "share_of_errors_pct": round(len(idxs) / max(1, len(err_indices)) * 100.0, 2),
                "mean_calibrated_conf": round(float(np.mean(confs_b5_cal[idxs])), 4),
                "mean_raw_crs_conf": round(float(np.mean(confs_b5_raw[idxs])), 4),
                "sample_ids": [str(test_rows[i]["id"]) for i in idxs[:5]],
            }
            for (td, pd), idxs in pair_buckets.items()
        ],
        key=lambda r: (-r["count"], -r["mean_calibrated_conf"]),
    )

    error_taxonomy = {
        "model": "B5_Proposed_Full_CRS",
        "total_samples": int(len(y_te)),
        "total_errors": int(len(err_indices)),
        "error_rate_pct": round(len(err_indices) / len(y_te) * 100.0, 2),
        "top2_accuracy_pct": round((len(corr_indices) + top2_hits) / len(y_te) * 100.0, 2),
        "errors_recoverable_in_top2_pct": round(top2_hits / max(1, len(err_indices)) * 100.0, 2),
        "borderline_overlap_rate_pct": round(borderline_hits / max(1, len(err_indices)) * 100.0, 2),
        "mean_calibrated_conf_correct": round(float(np.mean(confs_b5_cal[corr_indices])), 4),
        "mean_calibrated_conf_errors": round(float(np.mean(confs_b5_cal[err_indices])), 4),
        "mean_raw_crs_correct": round(float(np.mean(confs_b5_raw[corr_indices])), 4),
        "mean_raw_crs_errors": round(float(np.mean(confs_b5_raw[err_indices])), 4),
        "high_confidence_error_count_ge_0_85": len(high_conf_errors),
        "error_counts_by_source": dict(source_err_counter.most_common()),
        "top_confusion_pairs": top_confusion_pairs,
        "high_confidence_errors": high_conf_errors[:15],
        "confusion_matrix_6x6": cm_b5.tolist(),
        "departments": DEPTS,
    }

    # -------------------------------------------------------------------------
    # ASSEMBLE SUMMARY JSON, VERIFY ZERO NaNs, GENERATE 5 PNGs & TABLES MD
    # -------------------------------------------------------------------------
    summary = {
        "metadata": {
            "version": "v4.1-viva-proof",
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "git_sha": get_git_sha(),
            "seed": SEED,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "libraries": {
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "scikit_learn": sklearn.__version__,
                "matplotlib": matplotlib.__version__,
            },
            "runtime_seconds": round(time.perf_counter() - t_start, 2),
        },
        "data_integrity": {
            "train_path": str(DATA_TRAIN.relative_to(ROOT)).replace("\\", "/"),
            "train_rows": len(train_rows),
            "train_sha256": train_sha,
            "train_class_counts": dict(Counter(r["department"] for r in train_rows)),
            "locked_test_path": str(DATA_TEST.relative_to(ROOT)).replace("\\", "/"),
            "locked_test_rows": len(test_rows),
            "locked_test_sha256": test_sha,
            "locked_test_class_counts": dict(Counter(r["department"] for r in test_rows)),
            "exact_text_overlap": exact_overlap,
            "normalized_text_overlap": norm_overlap,
            "zero_leakage_verified": True,
            "v3_6dept_model_sha256": model_hashes,
        },
        "eval1_five_model_benchmark": {
            "models": metrics_by_model,
            "b5_raw_uncalibrated_crs_ece": b5_raw_ece,
            "b5_live_with_6layer_normalizer": b5_live_metrics,
        },
        "eval2_cv_simplex": {
            "cv_folds": 5,
            "production_weights": {"alpha": ALPHA_PROD, "beta": BETA_PROD, "gamma": GAMMA_PROD},
            "production_cv_row": prod_grid_row,
            "best_cv_row": best_grid_row,
            "local_sensitivity_radius_pm_0_10": local_radius,
            "local_neighbors_count": len(local_neighbors),
            "oof_temperature_T": round(t_star_oof, 4),
            "grid_points": grid_rows,
        },
        "eval3_split_conformal_aps": {
            "calibration_source": "5-fold OOF Train (N=6637, zero locked-test leakage)",
            "levels": conformal_levels,
            "conformal_vs_raw_threshold_gating": conformal_vs_raw,
        },
        "eval4_selective_risk_coverage": {
            "aurc_B4_p_only": {k: v for k, v in aurc_b4.items() if k not in ("coverages", "risks")},
            "aurc_B5_full_crs": {k: v for k, v in aurc_b5.items() if k not in ("coverages", "risks")},
            "production_gate_B5": prod_gate,
            "threshold_sweep_B5": sweep_b5,
        },
        "eval5_significance": {
            "mcnemar_vs_B5": mcnemar_vs_b5,
            "bootstrap": bootstrap_res,
        },
        "eval6_error_taxonomy_summary": {
            "total_errors": error_taxonomy["total_errors"],
            "error_rate_pct": error_taxonomy["error_rate_pct"],
            "top2_accuracy_pct": error_taxonomy["top2_accuracy_pct"],
            "borderline_overlap_rate_pct": error_taxonomy["borderline_overlap_rate_pct"],
            "top_3_confusion_pairs": top_confusion_pairs[:3],
        },
    }

    assert_finite(summary, "summary")
    assert_finite(error_taxonomy, "error_taxonomy")

    # Write JSON & Markdown/LaTeX outputs
    (OUT_DIR / "benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT_DIR / "error_taxonomy.json").write_text(json.dumps(error_taxonomy, indent=2), encoding="utf-8")
    (OUT_DIR / "benchmark_tables.md").write_text(build_benchmark_tables_md(summary, error_taxonomy), encoding="utf-8")

    # Generate all 5 publication 300-DPI PNG figures
    print("\n[FIGURES] Generating 5 publication-grade 300-DPI PNG charts...")
    model_order = ["B1_Keyword_Regex", "B2_TFIDF_LogReg", "B3_MiniLM_Dense_SVC", "B4_Hybrid_P_Only", "B5_Proposed_Full_CRS"]
    model_labels = {
        "B1_Keyword_Regex": "B1: Keyword\nRegex",
        "B2_TFIDF_LogReg": "B2: TF-IDF\nLogReg",
        "B3_MiniLM_Dense_SVC": "B3: MiniLM\nDense SVC",
        "B4_Hybrid_P_Only": "B4: Hybrid\nP(d)-Only",
        "B5_Proposed_Full_CRS": "B5: Full\nCRS (Ours)",
    }
    fig_paths = [
        OUT_DIR / "fig1_model_comparison.png",
        OUT_DIR / "fig2_crs_weight_sensitivity.png",
        OUT_DIR / "fig3_selective_risk_coverage.png",
        OUT_DIR / "fig4_conformal_coverage_setsize.png",
        OUT_DIR / "fig5_confusion_matrix_6dept.png",
    ]
    plot_fig1_model_comparison(model_order, model_labels, metrics_by_model, bootstrap_res["model_macro_f1_ci95"], fig_paths[0])
    plot_fig2_crs_weight_sensitivity(grid_rows, local_radius, fig_paths[1])
    plot_fig3_selective_risk_coverage(aurc_b4, aurc_b5, sweep_b5, fig_paths[2])
    plot_fig4_conformal_coverage_setsize(conformal_levels, fig_paths[3])
    plot_fig5_confusion_matrix(cm_b5, fig_paths[4])

    # Final fail-closed assertions
    b5_m = metrics_by_model["B5_Proposed_Full_CRS"]
    assert abs(b5_m["macro_f1"] - 0.9231) <= 0.002, f"B5 Macro F1 {b5_m['macro_f1']} outside 0.9231 ± 0.002!"
    assert b5_m["ece_global_10bin"] <= 0.035, f"B5 ECE {b5_m['ece_global_10bin']} exceeds 0.035!"
    for fp in fig_paths:
        assert fp.is_file(), f"Missing PNG: {fp}"
        sz = fp.stat().st_size
        assert sz > 20 * 1024, f"PNG too small ({sz} bytes): {fp}"
        print(f"  [OK] {fp.name:38s} ({sz / 1024:.1f} KB)")

    print("\n" + "=" * 80)
    print(f"ALL 6 EVALUATIONS + 5 FIGURES PASSED in {time.perf_counter() - t_start:.1f}s")
    print(f"B5 Full CRS Macro F1 = {b5_m['macro_f1']:.4f} | Calibrated ECE = {b5_m['ece_global_10bin']:.4f} | Raw CRS ECE = {b5_raw_ece:.4f}")
    print("=" * 80)
    return 0


if __name__ == "__main__":
    sys.exit(main())
