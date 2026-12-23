"""Binary IT vs. NON_IT gatekeeper: TF-IDF, MiniLM, Convex Hybrid & OOF Logit-Stacking Meta-Learner."""

from __future__ import annotations

import hashlib
import math
import numbers
import os
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, brier_score_loss, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from core.embedder import (
    EMBEDDING_MODEL_NAME,
    MiniLMEmbedder,
    format_email_for_embedding,
    validate_unit_embeddings,
)
from core.routing_eval import clopper_pearson_risk_bounds
from core.seeds import DEFAULT_SEED, set_global_seed

SUPPORTED_BACKENDS: tuple[str, ...] = ("tfidf", "minilm", "hybrid_ensemble", "stacked_hybrid")
ARTIFACT_SCHEMA_VERSION: str = "gatekeeper_v1"
MAX_ARTIFACT_BYTES: int = 200 * 1024
_LOGIT_EPS: float = 1e-4


@dataclass(frozen=True)
class GatekeeperCostSpec:
    """Asymmetric operational cost specification for Gatekeeper IT/NON_IT decisions."""

    c_fn_it: float = 10.0
    c_fp_hard_neg: float = 3.0
    c_fp_easy_non_it: float = 1.0
    c_correct: float = 0.0

    def __post_init__(self) -> None:
        for name in ("c_fn_it", "c_fp_hard_neg", "c_fp_easy_non_it", "c_correct"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, numbers.Real) or not math.isfinite(float(val)) or float(val) < 0.0:
                raise ValueError(f"{name} must be finite and >= 0.0, got {val!r}")

    def to_dict(self) -> dict[str, float]:
        return {
            "c_fn_it": float(self.c_fn_it),
            "c_fp_hard_neg": float(self.c_fp_hard_neg),
            "c_fp_easy_non_it": float(self.c_fp_easy_non_it),
            "c_correct": float(self.c_correct),
        }


def _logit_clip(p: np.ndarray, eps: float = _LOGIT_EPS) -> np.ndarray:
    clipped = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped))


def _build_meta_features(
    p_tfidf: np.ndarray,
    p_minilm: np.ndarray,
    texts: Sequence[str],
) -> np.ndarray:
    pt = np.asarray(p_tfidf, dtype=np.float64)
    pm = np.asarray(p_minilm, dtype=np.float64)
    word_counts = np.asarray([len(("" if t is None else str(t)).split()) for t in texts], dtype=np.float64)
    return np.column_stack(
        [
            _logit_clip(pt),
            _logit_clip(pm),
            np.abs(pt - pm),
            np.log1p(word_counts),
        ]
    ).astype(np.float64)


def _compute_binary_ece(y_true: np.ndarray, p_it: np.ndarray, n_bins: int = 10) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(p_it, dtype=np.float64), 0.0, 1.0)
    if y.size == 0:
        return 0.0
    conf = np.where(p >= 0.5, p, 1.0 - p)
    pred = (p >= 0.5).astype(np.float64)
    acc = (pred == y).astype(np.float64)
    edges = np.linspace(0.5, 1.0, int(n_bins) + 1)
    ece = 0.0
    for bi in range(int(n_bins)):
        lo, hi = float(edges[bi]), float(edges[bi + 1])
        if bi == int(n_bins) - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / float(y.size)) * abs(float(np.mean(conf[mask])) - float(np.mean(acc[mask])))
    return float(ece)


def binary_mcnemar_exact_test(
    y_true: Sequence[int],
    preds_a: Sequence[int],
    preds_b: Sequence[int],
) -> dict[str, Any]:
    """Exact two-sided McNemar binomial test for binary IT/NON_IT predictions."""
    y = np.asarray(list(y_true), dtype=np.int64)
    pa = np.asarray(list(preds_a), dtype=np.int64)
    pb = np.asarray(list(preds_b), dtype=np.int64)
    if y.size == 0 or pa.size != y.size or pb.size != y.size:
        raise ValueError("y_true, preds_a, and preds_b must be non-empty and equal length.")
    ca = pa == y
    cb = pb == y
    b_cnt = int(np.sum(ca & (~cb)))
    c_cnt = int(np.sum((~ca) & cb))
    n_disc = b_cnt + c_cnt
    if n_disc == 0:
        p_val = 1.0
        chi2 = 0.0
    else:
        num = max(0.0, abs(b_cnt - c_cnt) - 1.0)
        chi2 = float((num ** 2) / n_disc)
        p_val = float(binomtest(min(b_cnt, c_cnt), n_disc, 0.5, alternative="two-sided").pvalue)
    return {
        "n_samples": int(y.size),
        "a_correct_b_wrong": b_cnt,
        "a_wrong_b_correct": c_cnt,
        "chi2_continuity": chi2,
        "p_value_exact": p_val,
        "is_significant_05": bool(p_val < 0.05),
    }


def compute_artifact_sha256(path: Path | str) -> str:
    """Compute lowercase SHA-256 hex digest of a persisted artifact file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_artifact_sha256(path: Path | str, expected_sha256: str) -> bool:
    """Verify artifact file SHA-256 matches expected hex digest exactly."""
    return compute_artifact_sha256(path).lower() == str(expected_sha256).strip().lower()


def compute_gatekeeper_metrics(
    y_true: Sequence[int],
    p_it: Sequence[float],
    threshold: float,
    is_hard_neg: Sequence[int | bool] | None = None,
    cost_spec: GatekeeperCostSpec | None = None,
) -> dict[str, Any]:
    """Compute full binary Gatekeeper metrics, CP 95% CIs, and asymmetric GK-EOC@1000."""
    y = np.asarray(list(y_true), dtype=np.int64)
    p = np.clip(np.asarray(list(p_it), dtype=np.float64), 0.0, 1.0)
    if y.size == 0 or p.size != y.size:
        raise ValueError("y_true and p_it must be non-empty and equal length.")
    if is_hard_neg is not None:
        hn = np.asarray([int(bool(x)) for x in is_hard_neg], dtype=np.int64)
        if hn.size != y.size:
            raise ValueError("is_hard_neg length must match y_true.")
    else:
        hn = np.zeros(y.size, dtype=np.int64)

    cs = GatekeeperCostSpec() if cost_spec is None else cost_spec
    preds = (p >= float(threshold)).astype(np.int64)

    acc = float(accuracy_score(y, preds))
    macro_f1 = float(f1_score(y, preds, average="macro", zero_division=0))
    pr_auc = float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else 0.0
    brier = float(brier_score_loss(y, p))
    ece_10 = _compute_binary_ece(y, p, n_bins=10)

    pos_mask = y == 1
    neg_mask = y == 0
    hn_mask = neg_mask & (hn == 1)
    easy_neg_mask = neg_mask & (hn == 0)

    n_pos = int(np.sum(pos_mask))
    n_tp = int(np.sum(pos_mask & (preds == 1)))
    n_fn = int(np.sum(pos_mask & (preds == 0)))
    it_rec = float(n_tp / n_pos) if n_pos > 0 else 1.0
    it_lcb, it_ucb = clopper_pearson_risk_bounds(n_tp, n_pos, alpha=0.05) if n_pos > 0 else (1.0, 1.0)

    n_neg = int(np.sum(neg_mask))
    n_fp = int(np.sum(neg_mask & (preds == 1)))
    overall_fpr = float(n_fp / n_neg) if n_neg > 0 else 0.0
    fpr_lcb, fpr_ucb = clopper_pearson_risk_bounds(n_fp, n_neg, alpha=0.05) if n_neg > 0 else (0.0, 0.0)

    n_hn = int(np.sum(hn_mask))
    n_hn_fp = int(np.sum(hn_mask & (preds == 1)))
    hn_fpr = float(n_hn_fp / n_hn) if n_hn > 0 else 0.0
    hn_lcb, hn_ucb = clopper_pearson_risk_bounds(n_hn_fp, n_hn, alpha=0.05) if n_hn > 0 else (0.0, 0.0)

    n_easy_fp = int(np.sum(easy_neg_mask & (preds == 1)))
    n_correct = int(np.sum(preds == y))
    total_cost = (
        n_fn * cs.c_fn_it
        + n_hn_fp * cs.c_fp_hard_neg
        + n_easy_fp * cs.c_fp_easy_non_it
        + n_correct * cs.c_correct
    )
    gk_eoc = float(1000.0 * total_cost / float(y.size))

    all_pass_cost = n_hn * cs.c_fp_hard_neg + int(np.sum(easy_neg_mask)) * cs.c_fp_easy_non_it
    all_pass_eoc = float(1000.0 * all_pass_cost / float(y.size))
    savings_pct = float(100.0 * (all_pass_eoc - gk_eoc) / all_pass_eoc) if all_pass_eoc > 0.0 else 0.0

    return {
        "n_samples": int(y.size),
        "threshold": float(threshold),
        "accuracy": acc,
        "macro_f1": macro_f1,
        "pr_auc": pr_auc,
        "brier": brier,
        "ece_10": ece_10,
        "n_pos_it": n_pos,
        "n_neg_non_it": n_neg,
        "n_hard_neg": n_hn,
        "it_recall": it_rec,
        "it_recall_lcb_95": float(it_lcb),
        "it_recall_ucb_95": float(it_ucb),
        "overall_fpr": overall_fpr,
        "overall_fpr_lcb_95": float(fpr_lcb),
        "overall_fpr_ucb_95": float(fpr_ucb),
        "hard_neg_fpr": hn_fpr,
        "hard_neg_fpr_lcb_95": float(hn_lcb),
        "hard_neg_fpr_ucb_95": float(hn_ucb),
        "n_fn_it": n_fn,
        "n_fp_hard_neg": n_hn_fp,
        "n_fp_easy_non_it": n_easy_fp,
        "gk_eoc_per_1000": gk_eoc,
        "all_pass_eoc_per_1000": all_pass_eoc,
        "savings_vs_all_pass_pct": savings_pct,
    }


def _fast_tau_stats(
    y: np.ndarray,
    p: np.ndarray,
    hn: np.ndarray,
    threshold: float,
    cs: GatekeeperCostSpec,
) -> tuple[float, float, float, float, float]:
    """Compute exact (gk_eoc_per_1000, it_recall, macro_f1, hard_neg_fpr, overall_fpr) without scipy beta.ppf."""
    preds = p >= threshold
    pos_mask = y == 1
    neg_mask = ~pos_mask
    tp = int(np.sum(pos_mask & preds))
    fn = int(np.sum(pos_mask & ~preds))
    fp = int(np.sum(neg_mask & preds))
    tn = int(np.sum(neg_mask & ~preds))

    hn_mask = neg_mask & (hn == 1)
    n_hn = int(np.sum(hn_mask))
    hn_fp = int(np.sum(hn_mask & preds))
    easy_fp = fp - hn_fp

    n_pos = tp + fn
    n_neg = fp + tn
    it_rec = float(tp / n_pos) if n_pos > 0 else 1.0
    overall_fpr = float(fp / n_neg) if n_neg > 0 else 0.0
    hn_fpr = float(hn_fp / n_hn) if n_hn > 0 else 0.0

    f1_pos = (2.0 * tp / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
    f1_neg = (2.0 * tn / (2.0 * tn + fn + fp)) if (2 * tn + fn + fp) > 0 else 0.0
    macro_f1 = 0.5 * (f1_pos + f1_neg)

    total_cost = (
        fn * cs.c_fn_it
        + hn_fp * cs.c_fp_hard_neg
        + easy_fp * cs.c_fp_easy_non_it
        + (tp + tn) * cs.c_correct
    )
    gk_eoc = float(1000.0 * total_cost / float(y.size))
    return gk_eoc, it_rec, macro_f1, hn_fpr, overall_fpr


def _select_tau_grid(
    y: np.ndarray,
    p: np.ndarray,
    hn: np.ndarray,
    cost_spec: GatekeeperCostSpec,
    max_hard_neg_fpr: float,
    max_overall_fpr: float,
    step: float = 0.005,
) -> tuple[float, str, dict[str, Any]]:
    st = float(step)
    if not math.isfinite(st) or st <= 0.0 or st > 0.10:
        raise ValueError(f"step must be in (0.0, 0.10], got {step!r}")
    n_steps = int(round((0.90 - 0.10) / st)) + 1
    grid = [round(min(0.90, 0.10 + st * i), 4) for i in range(n_steps)]
    best_feas_key: tuple[float, ...] | None = None
    best_feas_tau: float = 0.50
    best_fb_key: tuple[float, ...] | None = None
    best_fb_tau: float = 0.50
    has_hn = bool(np.any((y == 0) & (hn == 1)))

    for tau in grid:
        gk_eoc, it_rec, macro_f1, hn_fpr, overall_fpr = _fast_tau_stats(y, p, hn, float(tau), cost_spec)
        fb_key = (
            round(gk_eoc, 6),
            -round(it_rec, 6),
            -round(macro_f1, 6),
            round(overall_fpr, 6),
            abs(tau - 0.50),
        )
        if best_fb_key is None or fb_key < best_fb_key:
            best_fb_key = fb_key
            best_fb_tau = float(tau)
        hn_ok = (hn_fpr <= max_hard_neg_fpr + 1e-12) if has_hn else True
        if hn_ok and overall_fpr <= max_overall_fpr + 1e-12:
            prim_key = (
                round(gk_eoc, 6),
                -round(it_rec, 6),
                -round(macro_f1, 6),
                round(hn_fpr, 6),
                abs(tau - 0.50),
            )
            if best_feas_key is None or prim_key < best_feas_key:
                best_feas_key = prim_key
                best_feas_tau = float(tau)

    if best_feas_key is not None:
        best_m = compute_gatekeeper_metrics(y, p, threshold=best_feas_tau, is_hard_neg=hn, cost_spec=cost_spec)
        return best_feas_tau, "TIER1_FPR_CONSTRAINED", best_m
    best_m = compute_gatekeeper_metrics(y, p, threshold=best_fb_tau, is_hard_neg=hn, cost_spec=cost_spec)
    return best_fb_tau, "TIER2_MIN_EOC_FALLBACK", best_m


def calibrate_gatekeeper_threshold_with_oob_audit(
    y_val: Sequence[int],
    p_val: Sequence[float],
    is_hard_neg: Sequence[int | bool] | None = None,
    cost_spec: GatekeeperCostSpec | None = None,
    max_hard_neg_fpr: float = 0.10,
    max_overall_fpr: float = 0.20,
    n_bootstrap: int = 200,
    seed: int = DEFAULT_SEED,
    step: float = 0.005,
) -> tuple[float, dict[str, Any]]:
    """Select FPR-constrained EOC-optimal tau_gk* and run stratified OOB optimism audit."""
    y = np.asarray(list(y_val), dtype=np.int64)
    p = np.clip(np.asarray(list(p_val), dtype=np.float64), 0.0, 1.0)
    if y.size == 0 or p.size != y.size:
        raise ValueError("y_val and p_val must be non-empty and equal length.")
    hn = (
        np.asarray([int(bool(x)) for x in is_hard_neg], dtype=np.int64)
        if is_hard_neg is not None
        else np.zeros(y.size, dtype=np.int64)
    )
    cs = GatekeeperCostSpec() if cost_spec is None else cost_spec
    tau_star, tier, best_m = _select_tau_grid(y, p, hn, cs, max_hard_neg_fpr, max_overall_fpr, step=step)

    rng = np.random.default_rng(int(seed))
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    taus: list[float] = []
    in_eocs: list[float] = []
    oob_eocs: list[float] = []
    in_f1s: list[float] = []
    oob_f1s: list[float] = []

    for _ in range(max(0, int(n_bootstrap))):
        if pos_idx.size == 0 or neg_idx.size == 0:
            break
        in_p = rng.choice(pos_idx, size=pos_idx.size, replace=True)
        in_n = rng.choice(neg_idx, size=neg_idx.size, replace=True)
        in_idx = np.concatenate([in_p, in_n])
        in_set = set(in_idx.tolist())
        oob_idx = np.asarray([i for i in range(y.size) if i not in in_set], dtype=np.int64)
        if oob_idx.size < 4:
            continue
        t_b, _, m_in = _select_tau_grid(y[in_idx], p[in_idx], hn[in_idx], cs, max_hard_neg_fpr, max_overall_fpr, step=max(0.01, step))
        m_oob = compute_gatekeeper_metrics(y[oob_idx], p[oob_idx], threshold=t_b, is_hard_neg=hn[oob_idx], cost_spec=cs)
        taus.append(t_b)
        in_eocs.append(float(m_in["gk_eoc_per_1000"]))
        oob_eocs.append(float(m_oob["gk_eoc_per_1000"]))
        in_f1s.append(float(m_in["macro_f1"]))
        oob_f1s.append(float(m_oob["macro_f1"]))

    if taus:
        t_lo, t_hi = np.percentile(taus, [2.5, 97.5]).tolist()
        mean_in_eoc = float(np.mean(in_eocs))
        mean_oob_eoc = float(np.mean(oob_eocs))
        mean_in_f1 = float(np.mean(in_f1s))
        mean_oob_f1 = float(np.mean(oob_f1s))
    else:
        t_lo = t_hi = tau_star
        mean_in_eoc = mean_oob_eoc = float(best_m["gk_eoc_per_1000"])
        mean_in_f1 = mean_oob_f1 = float(best_m["macro_f1"])

    audit = {
        "tau_star": float(tau_star),
        "tier": tier,
        "val_metrics_at_tau_star": best_m,
        "n_oob_resamples": int(len(taus)),
        "tau_ci_95": [float(t_lo), float(t_hi)],
        "in_bag_eoc": mean_in_eoc,
        "oob_eoc": mean_oob_eoc,
        "eoc_optimism_gap": float(mean_oob_eoc - mean_in_eoc),
        "in_bag_f1": mean_in_f1,
        "oob_f1": mean_oob_f1,
        "f1_optimism_gap": float(mean_in_f1 - mean_oob_f1),
        "oob_eoc_samples": oob_eocs,
        "tau_samples": taus,
    }
    return float(tau_star), audit


class GatekeeperModel:
    """Binary IT vs. NON_IT classifier supporting TF-IDF, MiniLM, Convex Hybrid & OOF Stacking."""

    def __init__(
        self,
        backend: Literal["tfidf", "minilm", "hybrid_ensemble", "stacked_hybrid"] = "tfidf",
        threshold: float = 0.50,
        seed: int = DEFAULT_SEED,
        embedder: MiniLMEmbedder | None = None,
        C: float = 1.0,
        min_df: int = 1,
        max_df: float = 1.0,
        max_features: int = 10000,
        minilm_c: float | None = None,
        w_tfidf: float = 0.5,
        meta_c: float = 0.25,
        cv_folds: int = 5,
        model_version: str = "e1_gatekeeper_v1",
        class_weight: str | None = "balanced",
    ) -> None:
        if backend not in SUPPORTED_BACKENDS:
            raise ValueError(f"Unsupported backend '{backend}'; expected one of {SUPPORTED_BACKENDS}")
        if (
            not isinstance(threshold, numbers.Real)
            or isinstance(threshold, bool)
            or not math.isfinite(float(threshold))
            or not (0.0 < float(threshold) < 1.0)
        ):
            raise ValueError(f"threshold must be finite and strictly in (0.0, 1.0), got {threshold!r}")
        if (
            not isinstance(C, numbers.Real)
            or isinstance(C, bool)
            or not math.isfinite(float(C))
            or float(C) <= 0.0
        ):
            raise ValueError(f"C must be finite and > 0.0, got {C!r}")
        if not isinstance(w_tfidf, numbers.Real) or isinstance(w_tfidf, bool) or not (0.0 <= float(w_tfidf) <= 1.0):
            raise ValueError(f"w_tfidf must lie in [0.0, 1.0], got {w_tfidf!r}")
        if not isinstance(meta_c, numbers.Real) or isinstance(meta_c, bool) or float(meta_c) <= 0.0:
            raise ValueError(f"meta_c must be > 0.0, got {meta_c!r}")
        if not isinstance(min_df, numbers.Integral) or isinstance(min_df, bool) or int(min_df) < 1:
            raise ValueError(f"min_df must be an integer >= 1, got {min_df!r}")
        if not isinstance(max_features, numbers.Integral) or isinstance(max_features, bool) or int(max_features) < 50:
            raise ValueError(f"max_features must be an integer >= 50, got {max_features!r}")

        resolved_minilm_c = float(C) if minilm_c is None else float(minilm_c)
        if not math.isfinite(resolved_minilm_c) or resolved_minilm_c <= 0.0:
            raise ValueError(f"minilm_c must be finite and > 0.0, got {minilm_c!r}")

        self.backend: Literal["tfidf", "minilm", "hybrid_ensemble", "stacked_hybrid"] = backend
        self.threshold: float = float(threshold)
        self.seed: int = int(seed)
        self.C: float = float(C)
        self.min_df: int = int(min_df)
        self.max_df: float = float(max_df)
        self.max_features: int = int(max_features)
        self.minilm_c: float = resolved_minilm_c
        self.w_tfidf: float = float(w_tfidf)
        self.meta_c: float = float(meta_c)
        self.cv_folds: int = int(cv_folds)
        self.model_version: str = str(model_version)
        self.class_weight: str | None = class_weight
        self.embedder: MiniLMEmbedder | None = embedder
        self.is_fitted: bool = False
        self.metadata: dict[str, Any] = {}

        if self.backend in ("tfidf", "hybrid_ensemble", "stacked_hybrid"):
            self._vectorizer: TfidfVectorizer | None = TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=self.min_df,
                max_df=self.max_df,
                max_features=self.max_features,
                sublinear_tf=True,
            )
        else:
            self._vectorizer = None

        self._classifier = LogisticRegression(
            C=self.C,
            class_weight=self.class_weight,
            max_iter=1000,
            solver="lbfgs",
            random_state=self.seed,
        )
        self._minilm_classifier: LogisticRegression | None = (
            LogisticRegression(
                C=self.minilm_c,
                class_weight=self.class_weight,
                max_iter=1000,
                solver="lbfgs",
                random_state=self.seed,
            )
            if self.backend in ("hybrid_ensemble", "stacked_hybrid")
            else None
        )
        self._meta_scaler: StandardScaler | None = StandardScaler() if self.backend == "stacked_hybrid" else None
        self._meta_classifier: LogisticRegression | None = (
            LogisticRegression(
                C=self.meta_c,
                max_iter=1000,
                solver="lbfgs",
                random_state=self.seed,
            )
            if self.backend == "stacked_hybrid"
            else None
        )

    @staticmethod
    def _validate_binary_targets(y_is_it: Sequence[int]) -> np.ndarray:
        """Validate binary {0, 1} targets with both classes present."""
        raw_list = list(y_is_it)
        if len(raw_list) == 0:
            raise ValueError("y_is_it cannot be empty")
        validated: list[int] = []
        for item in raw_list:
            if isinstance(item, bool):
                validated.append(int(item))
            elif isinstance(item, numbers.Integral):
                val = int(item)
                if val not in (0, 1):
                    raise ValueError(f"y_is_it must contain only 0 or 1, found {val!r}")
                validated.append(val)
            else:
                raise ValueError(f"y_is_it elements must be integers in {{0, 1}}, found {item!r}")
        arr = np.asarray(validated, dtype=np.int64)
        if len(np.unique(arr)) < 2:
            raise ValueError("y_is_it must contain both classes 0 and 1 for training")
        return arr

    def _encode_embeddings(self, texts: Sequence[str]) -> np.ndarray:
        if self.embedder is None:
            self.embedder = MiniLMEmbedder()
        return self.embedder.encode(["" if t is None else str(t) for t in texts])

    def _make_tfidf_vec(self) -> TfidfVectorizer:
        return TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=self.min_df,
            max_df=self.max_df,
            max_features=self.max_features,
            sublinear_tf=True,
        )

    def fit(
        self,
        texts: Sequence[str] | None,
        y_is_it: Sequence[int],
        X_emb: np.ndarray | None = None,
    ) -> GatekeeperModel:
        """Fit binary gatekeeper on texts and/or precomputed unit MiniLM embeddings."""
        set_global_seed(self.seed)
        y = self._validate_binary_targets(y_is_it)
        emb_model_name: str | None = None

        if self.backend == "tfidf":
            if texts is None:
                raise ValueError("texts is required when backend='tfidf'")
            if len(texts) != len(y):
                raise ValueError(f"texts ({len(texts)}) and y_is_it ({len(y)}) length mismatch")
            assert self._vectorizer is not None
            clean_texts = ["" if t is None else str(t) for t in texts]
            X = self._vectorizer.fit_transform(clean_texts)
            self._classifier.fit(X, y)
        elif self.backend == "minilm":
            if X_emb is not None:
                X = validate_unit_embeddings(X_emb, len(y))
            else:
                if texts is None:
                    raise ValueError("Either X_emb or texts must be provided when backend='minilm'")
                if len(texts) != len(y):
                    raise ValueError(f"texts ({len(texts)}) and y_is_it ({len(y)}) length mismatch")
                X = self._encode_embeddings(texts)
            self._classifier.fit(X, y)
            emb_model_name = self.embedder.model_name if self.embedder is not None else EMBEDDING_MODEL_NAME
        else:
            if texts is None:
                raise ValueError(f"texts is required when backend='{self.backend}'")
            if len(texts) != len(y):
                raise ValueError(f"texts ({len(texts)}) and y_is_it ({len(y)}) length mismatch")
            clean_texts = ["" if t is None else str(t) for t in texts]
            X_m = validate_unit_embeddings(X_emb, len(y)) if X_emb is not None else self._encode_embeddings(clean_texts)
            emb_model_name = self.embedder.model_name if self.embedder is not None else EMBEDDING_MODEL_NAME

            if self.backend == "stacked_hybrid":
                _, cls_counts = np.unique(y, return_counts=True)
                n_splits = int(min(self.cv_folds, int(np.min(cls_counts))))
                if n_splits < 2:
                    raise ValueError("stacked_hybrid requires at least 2 samples per class for OOF stacking.")
                skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.seed)
                oof_t = np.zeros(len(y), dtype=np.float64)
                oof_m = np.zeros(len(y), dtype=np.float64)
                for tr_i, va_i in skf.split(np.zeros(len(y)), y):
                    tr_texts = [clean_texts[int(k)] for k in tr_i]
                    va_texts = [clean_texts[int(k)] for k in va_i]
                    vec_f = self._make_tfidf_vec()
                    Xt_tr = vec_f.fit_transform(tr_texts)
                    Xt_va = vec_f.transform(va_texts)
                    ct_f = LogisticRegression(C=self.C, class_weight="balanced", max_iter=1000, solver="lbfgs", random_state=self.seed)
                    ct_f.fit(Xt_tr, y[tr_i])
                    oof_t[va_i] = ct_f.predict_proba(Xt_va)[:, list(ct_f.classes_).index(1)]

                    cm_f = LogisticRegression(C=self.minilm_c, class_weight="balanced", max_iter=1000, solver="lbfgs", random_state=self.seed)
                    cm_f.fit(X_m[tr_i], y[tr_i])
                    oof_m[va_i] = cm_f.predict_proba(X_m[va_i])[:, list(cm_f.classes_).index(1)]

                Z_oof = _build_meta_features(oof_t, oof_m, clean_texts)
                assert self._meta_scaler is not None and self._meta_classifier is not None
                Z_scaled = self._meta_scaler.fit_transform(Z_oof)
                self._meta_classifier.fit(Z_scaled, y)

            # Fit final base branches on full train
            assert self._vectorizer is not None and self._minilm_classifier is not None
            Xt_full = self._vectorizer.fit_transform(clean_texts)
            self._classifier.fit(Xt_full, y)
            self._minilm_classifier.fit(X_m, y)

        self.metadata = {
            "schema_version": ARTIFACT_SCHEMA_VERSION,
            "model_version": self.model_version,
            "backend": self.backend,
            "threshold": self.threshold,
            "seed": self.seed,
            "C": self.C,
            "min_df": self.min_df,
            "max_df": self.max_df,
            "max_features": self.max_features,
            "minilm_c": self.minilm_c,
            "w_tfidf": self.w_tfidf,
            "meta_c": self.meta_c,
            "cv_folds": self.cv_folds,
            "embedding_model_name": emb_model_name,
            "n_train": int(len(y)),
            "n_pos_it": int(np.sum(y == 1)),
            "n_neg_non_it": int(np.sum(y == 0)),
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        self.is_fitted = True
        return self

    def predict_branch_probas(
        self,
        texts: Sequence[str] | None = None,
        embeddings: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        """Return (p_final, p_tfidf, p_minilm) for explainability and disagreement telemetry."""
        if not self.is_fitted:
            raise RuntimeError("GatekeeperModel is not fitted yet")

        if self.backend == "tfidf":
            if texts is None:
                raise ValueError("texts must be provided when backend='tfidf'")
            if len(texts) == 0:
                empty = np.zeros((0,), dtype=np.float64)
                return empty, empty, None
            assert self._vectorizer is not None
            Xt = self._vectorizer.transform(["" if t is None else str(t) for t in texts])
            pos_i = list(self._classifier.classes_).index(1)
            pt = np.clip(self._classifier.predict_proba(Xt)[:, pos_i].astype(np.float64), 0.0, 1.0)
            return pt, pt, None

        if self.backend == "minilm":
            if embeddings is not None:
                if len(embeddings) == 0:
                    empty = np.zeros((0,), dtype=np.float64)
                    return empty, None, empty
                Xm = validate_unit_embeddings(embeddings, len(embeddings))
            else:
                if texts is None:
                    raise ValueError("Either embeddings or texts must be provided when backend='minilm'")
                if len(texts) == 0:
                    empty = np.zeros((0,), dtype=np.float64)
                    return empty, None, empty
                Xm = self._encode_embeddings(texts)
            pos_i = list(self._classifier.classes_).index(1)
            pm = np.clip(self._classifier.predict_proba(Xm)[:, pos_i].astype(np.float64), 0.0, 1.0)
            return pm, None, pm

        if texts is None:
            raise ValueError(f"texts must be provided when backend='{self.backend}'")
        if len(texts) == 0:
            empty = np.zeros((0,), dtype=np.float64)
            return empty, empty, empty
        clean_texts = ["" if t is None else str(t) for t in texts]
        assert self._vectorizer is not None and self._minilm_classifier is not None
        Xt = self._vectorizer.transform(clean_texts)
        pos_t = list(self._classifier.classes_).index(1)
        pt = np.clip(self._classifier.predict_proba(Xt)[:, pos_t].astype(np.float64), 0.0, 1.0)

        Xm = validate_unit_embeddings(embeddings, len(clean_texts)) if embeddings is not None else self._encode_embeddings(clean_texts)
        pos_m = list(self._minilm_classifier.classes_).index(1)
        pm = np.clip(self._minilm_classifier.predict_proba(Xm)[:, pos_m].astype(np.float64), 0.0, 1.0)

        if self.backend == "hybrid_ensemble":
            pf = np.clip((self.w_tfidf * pt) + ((1.0 - self.w_tfidf) * pm), 0.0, 1.0)
        else:
            assert self._meta_scaler is not None and self._meta_classifier is not None
            Z = _build_meta_features(pt, pm, clean_texts)
            Zs = self._meta_scaler.transform(Z)
            pos_meta = list(self._meta_classifier.classes_).index(1)
            pf = np.clip(self._meta_classifier.predict_proba(Zs)[:, pos_meta].astype(np.float64), 0.0, 1.0)

        if not bool(np.all(np.isfinite(pf))):
            raise RuntimeError("Classifier produced non-finite probabilities")
        return pf, pt, pm

    def predict_proba_it(
        self,
        texts: Sequence[str] | None = None,
        X_emb: np.ndarray | None = None,
    ) -> np.ndarray:
        """Predict P(is_it == 1) in [0.0, 1.0] as a 1D float64 NumPy array."""
        pf, _, _ = self.predict_branch_probas(texts=texts, embeddings=X_emb)
        return pf

    def predict_proba(
        self,
        texts: Sequence[str] | None = None,
        embeddings: np.ndarray | None = None,
    ) -> np.ndarray:
        """Alias for predict_proba_it matching Phase 6 runtime embedding reuse contract."""
        return self.predict_proba_it(texts=texts, X_emb=embeddings)

    def predict(
        self,
        texts: Sequence[str] | None = None,
        X_emb: np.ndarray | None = None,
    ) -> np.ndarray:
        """Predict binary IT (1) vs NON_IT (0) labels using self.threshold."""
        probs = self.predict_proba_it(texts=texts, X_emb=X_emb)
        return (probs >= self.threshold).astype(np.int64)

    def predict_one(
        self,
        masked_subject: str,
        masked_body: str,
        embedding: np.ndarray | None = None,
    ) -> tuple[int, float]:
        """Worker-compatible prediction returning native Python (is_it, prob)."""
        formatted = format_email_for_embedding(masked_subject, masked_body)
        emb_mat = None
        if embedding is not None:
            arr = np.asarray(embedding, dtype=np.float32)
            emb_mat = arr.reshape(1, -1) if arr.ndim == 1 else arr
        prob = float(self.predict_proba_it([formatted], X_emb=emb_mat)[0])
        return int(prob >= self.threshold), prob

    def save(self, path: Path | str) -> Path:
        """Atomically persist fitted model without PyTorch embedder and enforce < 200 KB."""
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted GatekeeperModel")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "metadata": dict(self.metadata),
            "classifier": self._classifier,
            "vectorizer": self._vectorizer if self.backend in ("tfidf", "hybrid_ensemble", "stacked_hybrid") else None,
            "minilm_classifier": self._minilm_classifier,
            "meta_scaler": self._meta_scaler,
            "meta_classifier": self._meta_classifier,
        }
        fd, tmp_name = tempfile.mkstemp(prefix=".gk_", suffix=".tmp", dir=str(out_path.parent))
        os.close(fd)
        try:
            joblib.dump(payload, tmp_name, compress=3)
            sz = Path(tmp_name).stat().st_size
            if sz >= MAX_ARTIFACT_BYTES:
                raise RuntimeError(f"Gatekeeper artifact exceeds 200 KB budget: {sz / 1024:.2f} KB")
            os.replace(tmp_name, out_path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
        return out_path

    @classmethod
    def load(
        cls,
        path: Path | str,
        embedder: MiniLMEmbedder | None = None,
    ) -> GatekeeperModel:
        """Load persisted GatekeeperModel artifact and verify schema and embedder compatibility."""
        payload = joblib.load(Path(path))
        if not isinstance(payload, dict) or "metadata" not in payload:
            raise ValueError("Invalid GatekeeperModel artifact format")
        meta = payload["metadata"]
        if meta.get("schema_version") != ARTIFACT_SCHEMA_VERSION:
            raise ValueError(f"Incompatible gatekeeper schema_version '{meta.get('schema_version')}'")
        backend = meta.get("backend")
        if backend not in SUPPORTED_BACKENDS:
            raise ValueError(f"Unsupported artifact backend '{backend}'")
        if backend in ("minilm", "hybrid_ensemble", "stacked_hybrid"):
            expected_emb = meta.get("embedding_model_name")
            if expected_emb != EMBEDDING_MODEL_NAME:
                raise ValueError(
                    f"Embedding model mismatch: artifact expects '{expected_emb}', supported '{EMBEDDING_MODEL_NAME}'"
                )
            if embedder is not None and embedder.model_name != expected_emb:
                raise ValueError(
                    f"Embedder model mismatch: passed '{embedder.model_name}', artifact expects '{expected_emb}'"
                )

        model = cls(
            backend=backend,
            threshold=float(meta["threshold"]),
            seed=int(meta["seed"]),
            embedder=embedder,
            C=float(meta["C"]),
            min_df=int(meta.get("min_df", 1)),
            max_df=float(meta.get("max_df", 1.0)),
            max_features=int(meta.get("max_features", 10000)),
            minilm_c=float(meta.get("minilm_c", meta["C"])),
            w_tfidf=float(meta.get("w_tfidf", 0.5)),
            meta_c=float(meta.get("meta_c", 0.25)),
            cv_folds=int(meta.get("cv_folds", 5)),
            model_version=str(meta.get("model_version", "e1_gatekeeper_v1")),
        )
        model._classifier = payload["classifier"]
        model._vectorizer = payload.get("vectorizer")
        model._minilm_classifier = payload.get("minilm_classifier")
        model._meta_scaler = payload.get("meta_scaler")
        model._meta_classifier = payload.get("meta_classifier")
        model.metadata = dict(meta)
        model.is_fitted = True
        return model


def tune_gatekeeper_candidates_cv(
    train_texts: Sequence[str],
    train_embeddings: np.ndarray,
    y_train: Sequence[int],
    *,
    tfidf_c_grid: Sequence[float] = (0.1, 0.25, 0.5, 1.0),
    minilm_c_grid: Sequence[float] = (0.25, 0.5, 1.0, 2.0),
    min_df_grid: Sequence[int] = (2, 3, 5),
    max_features_grid: Sequence[int] = (2000, 3000),
    weight_grid: Sequence[float] = (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0),
    meta_c_grid: Sequence[float] = (0.05, 0.1, 0.25, 0.5, 1.0),
    class_weight_grid: Sequence[str | None] = ("balanced",),
    n_splits: int = 5,
    seed: int = DEFAULT_SEED,
    embedder: MiniLMEmbedder | None = None,
) -> tuple[dict[str, GatekeeperModel], pd.DataFrame, dict[str, Any]]:
    """Run strictly leak-free CV on train ONLY (vectorizer fit inside every fold)."""
    clean_texts = ["" if t is None else str(t) for t in train_texts]
    y = GatekeeperModel._validate_binary_targets(y_train)
    X_m = validate_unit_embeddings(train_embeddings, len(y))
    if len(clean_texts) != len(y):
        raise ValueError("train_texts and y_train length mismatch.")

    _, cls_counts = np.unique(y, return_counts=True)
    eff_splits = int(min(n_splits, int(np.min(cls_counts))))
    if eff_splits < 2:
        raise ValueError("At least 2 samples per class required for CV tuning.")
    skf = StratifiedKFold(n_splits=eff_splits, shuffle=True, random_state=int(seed))
    splits = list(skf.split(np.zeros(len(y)), y))

    sweep_rows: list[dict[str, Any]] = []

    # 1. Tune Regularized TF-IDF branch (vectorizer fit strictly inside each fold)
    best_t_score = -1e9
    best_t_cfg: dict[str, Any] = {}
    best_t_oof = np.zeros(len(y), dtype=np.float64)
    best_t_train_f1 = 0.0
    best_t_oof_f1 = 0.0

    for min_df in min_df_grid:
        for max_feat in max_features_grid:
            # Precompute fold TF-IDF matrices once per (min_df, max_feat)
            fold_mats: list[tuple[np.ndarray, np.ndarray, Any, Any]] = []
            for tr_i, va_i in splits:
                vec_f = TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=int(min_df),
                    max_df=0.90,
                    max_features=int(max_feat),
                    sublinear_tf=True,
                )
                Xt_tr = vec_f.fit_transform([clean_texts[int(k)] for k in tr_i])
                Xt_va = vec_f.transform([clean_texts[int(k)] for k in va_i])
                fold_mats.append((tr_i, va_i, Xt_tr, Xt_va))
            for tc in tfidf_c_grid:
                for cw in class_weight_grid:
                    oof = np.zeros(len(y), dtype=np.float64)
                    tr_f1s: list[float] = []
                    for tr_i, va_i, Xt_tr, Xt_va in fold_mats:
                        clf_f = LogisticRegression(C=float(tc), class_weight=cw, max_iter=1000, solver="lbfgs", random_state=int(seed))
                        clf_f.fit(Xt_tr, y[tr_i])
                        pos_i = list(clf_f.classes_).index(1)
                        oof[va_i] = clf_f.predict_proba(Xt_va)[:, pos_i]
                        tr_pred = (clf_f.predict_proba(Xt_tr)[:, pos_i] >= 0.5).astype(np.int64)
                        tr_f1s.append(float(f1_score(y[tr_i], tr_pred, average="macro", zero_division=0)))
                    oof_pr = float(average_precision_score(y, oof))
                    oof_f1 = float(f1_score(y, (oof >= 0.5).astype(np.int64), average="macro", zero_division=0))
                    tr_f1 = float(np.mean(tr_f1s))
                    gap = max(0.0, tr_f1 - oof_f1)
                    sel = oof_pr + 0.35 * oof_f1 - 0.25 * gap
                    sweep_rows.append(
                        {"family": "tfidf", "min_df": int(min_df), "max_features": int(max_feat), "C": float(tc), "class_weight": "none" if cw is None else cw, "oof_pr_auc": oof_pr, "oof_f1": oof_f1, "train_f1": tr_f1, "gap": gap, "selection_score": sel}
                    )
                    if sel > best_t_score:
                        best_t_score = sel
                        best_t_cfg = {"min_df": int(min_df), "max_features": int(max_feat), "C": float(tc), "class_weight": cw}
                        best_t_oof = oof.copy()
                        best_t_train_f1 = tr_f1
                        best_t_oof_f1 = oof_f1

    # 2. Tune Regularized MiniLM branch
    best_m_score = -1e9
    best_m_c = 1.0
    best_m_oof = np.zeros(len(y), dtype=np.float64)
    best_m_train_f1 = 0.0
    best_m_oof_f1 = 0.0
    for mc in minilm_c_grid:
        oof = np.zeros(len(y), dtype=np.float64)
        tr_f1s = []
        for tr_i, va_i in splits:
            clf_m = LogisticRegression(C=float(mc), class_weight="balanced", max_iter=1000, solver="lbfgs", random_state=int(seed))
            clf_m.fit(X_m[tr_i], y[tr_i])
            pos_i = list(clf_m.classes_).index(1)
            oof[va_i] = clf_m.predict_proba(X_m[va_i])[:, pos_i]
            tr_pred = (clf_m.predict_proba(X_m[tr_i])[:, pos_i] >= 0.5).astype(np.int64)
            tr_f1s.append(float(f1_score(y[tr_i], tr_pred, average="macro", zero_division=0)))
        oof_pr = float(average_precision_score(y, oof))
        oof_f1 = float(f1_score(y, (oof >= 0.5).astype(np.int64), average="macro", zero_division=0))
        tr_f1 = float(np.mean(tr_f1s))
        gap = max(0.0, tr_f1 - oof_f1)
        sel = oof_pr + 0.35 * oof_f1 - 0.25 * gap
        sweep_rows.append(
            {"family": "minilm", "min_df": None, "max_features": None, "C": float(mc), "oof_pr_auc": oof_pr, "oof_f1": oof_f1, "train_f1": tr_f1, "gap": gap, "selection_score": sel}
        )
        if sel > best_m_score:
            best_m_score = sel
            best_m_c = float(mc)
            best_m_oof = oof.copy()
            best_m_train_f1 = tr_f1
            best_m_oof_f1 = oof_f1

    # 3. Tune Convex Hybrid weight strictly on OOF branch probabilities
    best_w = 0.5
    best_h_score = -1e9
    best_h_oof = np.zeros(len(y), dtype=np.float64)
    best_h_oof_f1 = 0.0
    for w_t in weight_grid:
        oof_h = float(w_t) * best_t_oof + (1.0 - float(w_t)) * best_m_oof
        oof_pr = float(average_precision_score(y, oof_h))
        oof_f1 = float(f1_score(y, (oof_h >= 0.5).astype(np.int64), average="macro", zero_division=0))
        tr_f1_est = float(w_t) * best_t_train_f1 + (1.0 - float(w_t)) * best_m_train_f1
        gap = max(0.0, tr_f1_est - oof_f1)
        sel = oof_pr + 0.35 * oof_f1 - 0.25 * gap
        sweep_rows.append(
            {"family": "hybrid_weight", "min_df": best_t_cfg["min_df"], "max_features": best_t_cfg["max_features"], "C": float(w_t), "oof_pr_auc": oof_pr, "oof_f1": oof_f1, "train_f1": tr_f1_est, "gap": gap, "selection_score": sel}
        )
        if sel > best_h_score:
            best_h_score = sel
            best_w = float(w_t)
            best_h_oof = oof_h.copy()
            best_h_oof_f1 = oof_f1

    # 4. Tune Stacked Hybrid meta_c strictly on nested OOF Z_meta
    Z_all = _build_meta_features(best_t_oof, best_m_oof, clean_texts)
    best_meta_c = 0.25
    best_s_score = -1e9
    best_s_oof = np.zeros(len(y), dtype=np.float64)
    best_s_oof_f1 = 0.0
    for mc_val in meta_c_grid:
        oof_s = np.zeros(len(y), dtype=np.float64)
        for tr_i, va_i in splits:
            sc_f = StandardScaler()
            Z_tr = sc_f.fit_transform(Z_all[tr_i])
            Z_va = sc_f.transform(Z_all[va_i])
            meta_f = LogisticRegression(C=float(mc_val), max_iter=1000, solver="lbfgs", random_state=int(seed))
            meta_f.fit(Z_tr, y[tr_i])
            pos_i = list(meta_f.classes_).index(1)
            oof_s[va_i] = meta_f.predict_proba(Z_va)[:, pos_i]
        oof_pr = float(average_precision_score(y, oof_s))
        oof_f1 = float(f1_score(y, (oof_s >= 0.5).astype(np.int64), average="macro", zero_division=0))
        sel = oof_pr + 0.35 * oof_f1
        sweep_rows.append(
            {"family": "stacked_meta_c", "min_df": best_t_cfg["min_df"], "max_features": best_t_cfg["max_features"], "C": float(mc_val), "oof_pr_auc": oof_pr, "oof_f1": oof_f1, "train_f1": oof_f1, "gap": 0.0, "selection_score": sel}
        )
        if sel > best_s_score:
            best_s_score = sel
            best_meta_c = float(mc_val)
            best_s_oof = oof_s.copy()
            best_s_oof_f1 = oof_f1

    # Fit all 4 winning candidate architectures on full train
    best_cw = best_t_cfg.get("class_weight", "balanced")
    reg_tfidf = GatekeeperModel(
        backend="tfidf",
        C=best_t_cfg["C"],
        min_df=best_t_cfg["min_df"],
        max_df=0.90,
        max_features=best_t_cfg["max_features"],
        seed=seed,
        model_version="e7_reg_tfidf_v1",
        class_weight=best_cw,
    ).fit(clean_texts, y)

    reg_minilm = GatekeeperModel(
        backend="minilm",
        C=best_m_c,
        seed=seed,
        embedder=embedder,
        model_version="e7_reg_minilm_v1",
    ).fit(None, y, X_emb=X_m)

    conv_hyb = GatekeeperModel(
        backend="hybrid_ensemble",
        C=best_t_cfg["C"],
        min_df=best_t_cfg["min_df"],
        max_df=0.90,
        max_features=best_t_cfg["max_features"],
        minilm_c=best_m_c,
        w_tfidf=best_w,
        seed=seed,
        embedder=embedder,
        model_version="e7_convex_hybrid_v1",
    ).fit(clean_texts, y, X_emb=X_m)

    stacked = GatekeeperModel(
        backend="stacked_hybrid",
        C=best_t_cfg["C"],
        min_df=best_t_cfg["min_df"],
        max_df=0.90,
        max_features=best_t_cfg["max_features"],
        minilm_c=best_m_c,
        meta_c=best_meta_c,
        cv_folds=eff_splits,
        seed=seed,
        embedder=embedder,
        model_version="e7_stacked_hybrid_v1",
    ).fit(clean_texts, y, X_emb=X_m)

    candidates = {
        "Regularized_TFIDF_CV": reg_tfidf,
        "Regularized_MiniLM_CV": reg_minilm,
        "Convex_Hybrid_CV": conv_hyb,
        "Stacked_Hybrid_CV": stacked,
    }
    oof_summary = {
        "n_splits": eff_splits,
        "best_tfidf_cfg": best_t_cfg,
        "best_minilm_c": best_m_c,
        "best_w_tfidf": best_w,
        "best_meta_c": best_meta_c,
        "oof_f1": {
            "Regularized_TFIDF_CV": float(best_t_oof_f1),
            "Regularized_MiniLM_CV": float(best_m_oof_f1),
            "Convex_Hybrid_CV": float(best_h_oof_f1),
            "Stacked_Hybrid_CV": float(best_s_oof_f1),
        },
        "oof_pr_auc": {
            "Regularized_TFIDF_CV": float(average_precision_score(y, best_t_oof)),
            "Regularized_MiniLM_CV": float(average_precision_score(y, best_m_oof)),
            "Convex_Hybrid_CV": float(average_precision_score(y, best_h_oof)),
            "Stacked_Hybrid_CV": float(average_precision_score(y, best_s_oof)),
        },
        "oof_probas": {
            "Regularized_TFIDF_CV": best_t_oof,
            "Regularized_MiniLM_CV": best_m_oof,
            "Convex_Hybrid_CV": best_h_oof,
            "Stacked_Hybrid_CV": best_s_oof,
        },
    }
    return candidates, pd.DataFrame(sweep_rows), oof_summary
