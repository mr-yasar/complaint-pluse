"""Stage 3 — Calibrated 9-Block Multi-Signal Semantic OOD Verifier & 3-Zone Decision Band (v3.6.1).

Feature vector (392-d when v3.6.1, backwards-compatible with 390-d legacy artifacts):
  [minilm_emb (384-d), max_dept_sim, max_subcluster_sim, mahalanobis_norm,
   top1_prob, margin, norm_entropy, work_intent_score, promo_spam_score]
Outputs calibrated P(in_domain) via CalibratedClassifierCV(LogisticRegression).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np


def compute_mahalanobis_min(emb_unit: np.ndarray, class_means: np.ndarray, class_vars: np.ndarray) -> np.ndarray:
    """Compute diagonal-regularized Mahalanobis distance to nearest department distribution."""
    n = emb_unit.shape[0]
    c = class_means.shape[0]
    dists = np.empty((n, c), dtype=np.float32)
    for ci in range(c):
        diff = emb_unit - class_means[ci]
        dists[:, ci] = np.sqrt(np.mean((diff * diff) / np.maximum(class_vars[ci], 1e-4), axis=1))
    return np.min(dists, axis=1)


def build_ood_features(
    emb_unit: np.ndarray,
    dept_probs: np.ndarray,
    dept_centroids: np.ndarray,
    subcluster_centroids: np.ndarray,
    class_means: np.ndarray,
    class_vars: np.ndarray,
    work_intent_scores: np.ndarray | None = None,
    promo_spam_scores: np.ndarray | None = None,
    include_intent_promo: bool = True,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Build (N, 392) (or legacy 390-d) OOD feature matrix + raw explainability signals."""
    n = emb_unit.shape[0]
    max_dept_sim = np.max(emb_unit @ dept_centroids.T, axis=1).astype(np.float32)
    max_sub_sim = np.max(emb_unit @ subcluster_centroids.T, axis=1).astype(np.float32)
    maha = compute_mahalanobis_min(emb_unit, class_means, class_vars).astype(np.float32)
    maha_norm = np.clip(maha / 2.5, 0.0, 2.0).astype(np.float32)

    p_safe = np.clip(dept_probs, 1e-9, 1.0)
    p_safe = p_safe / np.sum(p_safe, axis=1, keepdims=True)
    p_sorted = np.sort(p_safe, axis=1)
    top1 = p_sorted[:, -1].astype(np.float32)
    margin = (p_sorted[:, -1] - p_sorted[:, -2]).astype(np.float32)
    norm_ent = (-np.sum(p_safe * np.log(p_safe), axis=1) / np.log(float(p_safe.shape[1]))).astype(np.float32)

    cols = [max_dept_sim, max_sub_sim, maha_norm, top1, margin, norm_ent]
    wi = (
        np.zeros((n,), dtype=np.float32)
        if work_intent_scores is None
        else np.asarray(work_intent_scores, dtype=np.float32).reshape(n)
    )
    ps = (
        np.zeros((n,), dtype=np.float32)
        if promo_spam_scores is None
        else np.asarray(promo_spam_scores, dtype=np.float32).reshape(n)
    )
    if include_intent_promo:
        cols.extend([wi, ps])

    scalars = np.column_stack(cols).astype(np.float32)
    X = np.hstack([emb_unit.astype(np.float32), scalars])
    raw_signals = {
        "max_dept_sim": max_dept_sim,
        "max_subcluster_sim": max_sub_sim,
        "mahalanobis_dist": maha,
        "top1_prob": top1,
        "margin": margin,
        "norm_entropy": norm_ent,
        "work_intent_score": wi,
        "promo_spam_score": ps,
    }
    return X, raw_signals


class MultiSignalOODGate:
    """Runtime wrapper around results/models/v3_6dept/ood_gate.joblib (v3.6.1 3-Zone Band)."""

    def __init__(self, artifact: dict[str, Any]) -> None:
        self.version: str = str(artifact.get("version") or "v3.6")
        self.clf = artifact["clf"]
        self.threshold: float = float(artifact.get("threshold_high", artifact.get("threshold", 0.50)))
        self.threshold_high: float = self.threshold
        self.threshold_low: float = float(artifact.get("threshold_low", max(0.18, round(self.threshold * 0.45, 4))))
        self.subcluster_floor: float = float(artifact["subcluster_floor"])
        self.dept_centroids: np.ndarray = np.asarray(artifact["dept_centroids"], dtype=np.float32)
        self.subcluster_centroids: np.ndarray = np.asarray(artifact["subcluster_centroids"], dtype=np.float32)
        self.class_means: np.ndarray = np.asarray(artifact["class_means"], dtype=np.float32)
        self.class_vars: np.ndarray = np.asarray(artifact["class_vars"], dtype=np.float32)
        self.include_intent_promo: bool = bool(artifact.get("include_intent_promo", False))

    @classmethod
    def load(cls, path: Path) -> "MultiSignalOODGate | None":
        if not path.is_file():
            return None
        return cls(joblib.load(path))

    def score_raw_prob(
        self,
        emb_vec: np.ndarray,
        dept_probs_vec: np.ndarray,
        *,
        work_intent_score: float = 0.0,
        promo_spam_score: float = 0.0,
    ) -> dict[str, Any]:
        e = np.asarray(emb_vec, dtype=np.float32).reshape(1, -1)
        p = np.asarray(dept_probs_vec, dtype=np.float32).reshape(1, -1)
        X, raw = build_ood_features(
            e,
            p,
            self.dept_centroids,
            self.subcluster_centroids,
            self.class_means,
            self.class_vars,
            work_intent_scores=np.array([work_intent_score], dtype=np.float32),
            promo_spam_scores=np.array([promo_spam_score], dtype=np.float32),
            include_intent_promo=self.include_intent_promo,
        )
        in_prob = float(self.clf.predict_proba(X)[0, 1])
        return {
            "in_domain_prob": round(in_prob, 4),
            "max_dept_sim": round(float(raw["max_dept_sim"][0]), 4),
            "max_subcluster_sim": round(float(raw["max_subcluster_sim"][0]), 4),
            "mahalanobis_dist": round(float(raw["mahalanobis_dist"][0]), 4),
            "top1_prob": round(float(raw["top1_prob"][0]), 4),
            "margin": round(float(raw["margin"][0]), 4),
            "norm_entropy": round(float(raw["norm_entropy"][0]), 4),
            "work_intent_score": round(float(work_intent_score), 4),
            "promo_spam_score": round(float(promo_spam_score), 4),
            "threshold_high": round(self.threshold_high, 4),
            "threshold_low": round(self.threshold_low, 4),
            "threshold": round(self.threshold_high, 4),
            "subcluster_floor": round(self.subcluster_floor, 4),
        }

    def classify_zone(
        self,
        *,
        effective_prob: float,
        max_subcluster_sim: float,
        top1_prob: float,
        work_intent_score: float,
        promo_spam_score: float,
    ) -> str:
        """Apply calibrated 3-zone decision band."""
        if promo_spam_score >= 0.45:
            return "ZONE_3_QUARANTINED"
        if effective_prob >= self.threshold_high and not (
            effective_prob < 0.60 and max_subcluster_sim < self.subcluster_floor and top1_prob < 0.78 and work_intent_score < 0.35
        ):
            return "ZONE_1_IN_DOMAIN"
        if (
            self.threshold_low <= effective_prob
            and promo_spam_score < 0.35
            and (work_intent_score > 0.0 or max_subcluster_sim >= 0.34)
        ):
            return "ZONE_2_GRAY_REVIEW"
        return "ZONE_3_QUARANTINED"

    def score(
        self,
        emb_vec: np.ndarray,
        dept_probs_vec: np.ndarray,
        *,
        work_intent_score: float = 0.0,
        promo_spam_score: float = 0.0,
    ) -> dict[str, Any]:
        info = self.score_raw_prob(
            emb_vec,
            dept_probs_vec,
            work_intent_score=work_intent_score,
            promo_spam_score=promo_spam_score,
        )
        zone = self.classify_zone(
            effective_prob=float(info["in_domain_prob"]),
            max_subcluster_sim=float(info["max_subcluster_sim"]),
            top1_prob=float(info["top1_prob"]),
            work_intent_score=work_intent_score,
            promo_spam_score=promo_spam_score,
        )
        info["zone"] = zone
        info["is_ood"] = zone == "ZONE_3_QUARANTINED"
        return info
