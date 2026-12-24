"""Active trimmed spherical + PCA-whitened Mahalanobis clustering & Hybrid OOD CRS v2.1.

Enforces the hard architectural invariant: beta >= 0.15, alpha >= 0.45, gamma >= 0.05,
with alpha + beta + gamma == 1.0. All sub-clusters, PCA-64 Ledoit-Wolf covariance,
calibrators, weights (alpha, beta, gamma, tau_s), temperature T_crs, 3-signal OOD
scorer (min_mahalanobis_dist, 1 - max_centroid_cos, crs_entropy), and selective gating
thresholds are fitted strictly on train.csv OOF / Cluster-Holdout ONLY.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.sparse import hstack
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import KMeans
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score, silhouette_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from config.settings import IT_DEPARTMENTS
from core.calibration import CLASS_TO_IDX, compute_multiclass_brier, compute_top1_ece
from core.rules import RuleEngine
from core.seeds import DEFAULT_SEED

EPS = 1e-12
OOD_PCA_DIM = 64


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    z = z - np.max(z, axis=1, keepdims=True)
    ez = np.exp(z)
    return ez / np.maximum(np.sum(ez, axis=1, keepdims=True), EPS)


def _safe_log_probs(probs: np.ndarray) -> np.ndarray:
    return np.log(np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0))


def _normalize_rows(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, EPS)


def _row_entropy_vec(probs: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    return -np.sum(p * np.log(p), axis=1)


def _row_entropy(probs: np.ndarray) -> float:
    return float(_row_entropy_vec(probs.reshape(1, -1))[0])


@dataclass(frozen=True)
class SubClusterMeta:
    cluster_id: str
    department: str
    local_index: int
    centroid: np.ndarray
    member_count: int
    trimmed_count: int
    mean_cos: float
    std_cos: float
    adaptive_radius: float
    purity: float
    top_keywords: tuple[str, ...]

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "cluster_id": self.cluster_id,
            "department": self.department,
            "member_count": int(self.member_count),
            "trimmed_count": int(self.trimmed_count),
            "mean_cos": round(float(self.mean_cos), 4),
            "std_cos": round(float(self.std_cos), 4),
            "adaptive_radius": round(float(self.adaptive_radius), 4),
            "purity": round(float(self.purity), 4),
            "top_keywords": list(self.top_keywords),
            "label": f"{self.cluster_id}: {'_'.join(self.top_keywords[:4])}",
        }


@dataclass(frozen=True)
class RoutingConfigV2:
    alpha: float
    beta: float
    gamma: float
    tau_s: float
    temperature_crs: float
    tau_conf: float
    tau_margin: float
    tau_nov: float
    tau_ood: float
    k_per_dept: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "alpha": round(float(self.alpha), 4),
            "beta": round(float(self.beta), 4),
            "gamma": round(float(self.gamma), 4),
            "tau_s": round(float(self.tau_s), 4),
            "temperature_crs": round(float(self.temperature_crs), 4),
            "tau_conf": round(float(self.tau_conf), 4),
            "tau_margin": round(float(self.tau_margin), 4),
            "tau_nov": round(float(self.tau_nov), 4),
            "tau_ood": round(float(self.tau_ood), 4),
            "k_per_dept": {k: int(v) for k, v in sorted(self.k_per_dept.items())},
        }


@dataclass(frozen=True)
class RoutingResultV2:
    predicted_dept: str
    routing_status: str
    confidence: float
    margin: float
    entropy: float
    nearest_centroid_cos: float
    nearest_centroid_z_gap: float
    mahalanobis_dist: float
    p_ood: float
    novelty_flag: bool
    matched_subcluster_id: str
    matched_subcluster_keywords: tuple[str, ...]
    p_scores: dict[str, float]
    s_scores: dict[str, float]
    r_scores: dict[str, float]
    crs_scores: dict[str, float]
    top_lexical_evidence: tuple[str, ...]
    fired_rules: tuple[str, ...]
    alpha: float
    beta: float
    gamma: float

    def to_attribution_dict(self) -> dict[str, Any]:
        return {
            "alpha": round(float(self.alpha), 4),
            "beta": round(float(self.beta), 4),
            "gamma": round(float(self.gamma), 4),
            "p_scores": {k: round(float(v), 5) for k, v in self.p_scores.items()},
            "s_scores": {k: round(float(v), 5) for k, v in self.s_scores.items()},
            "r_scores": {k: round(float(v), 5) for k, v in self.r_scores.items()},
            "crs_scores": {k: round(float(v), 5) for k, v in self.crs_scores.items()},
            "matched_subcluster_id": self.matched_subcluster_id,
            "matched_subcluster_keywords": list(self.matched_subcluster_keywords),
            "nearest_centroid_cos": round(float(self.nearest_centroid_cos), 5),
            "nearest_centroid_z_gap": round(float(self.nearest_centroid_z_gap), 5),
            "mahalanobis_dist": round(float(self.mahalanobis_dist), 5),
            "p_ood": round(float(self.p_ood), 5),
            "novelty_flag": bool(self.novelty_flag),
            "top_lexical_evidence": list(self.top_lexical_evidence),
            "fired_rules": list(self.fired_rules),
            "confidence": round(float(self.confidence), 5),
            "margin": round(float(self.margin), 5),
            "entropy": round(float(self.entropy), 5),
            "routing_status": self.routing_status,
            "predicted_dept": self.predicted_dept,
        }


def _fit_trimmed_subclusters_for_dept(
    dept: str,
    emb_dept: np.ndarray,
    texts_dept: Sequence[str],
    emb_all: np.ndarray,
    y_all: np.ndarray,
    *,
    k: int,
    seed: int,
) -> list[SubClusterMeta]:
    """Fit spherical K-Means++ on one department, trim bottom 10% outliers, compute purity & keywords."""
    unit_d = _normalize_rows(emb_dept)
    eff_k = max(2, min(int(k), len(unit_d) // 5))
    km = KMeans(n_clusters=eff_k, init="k-means++", n_init=20, random_state=seed, max_iter=300)
    labels = km.fit_predict(unit_d)

    kw_vec = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=1200,
        stop_words="english",
        sublinear_tf=True,
        token_pattern=r"(?u)\b[A-Za-z][A-Za-z0-9_-]{2,}\b",
    )
    X_kw = kw_vec.fit_transform([str(t) for t in texts_dept])
    vocab = np.asarray(kw_vec.get_feature_names_out())

    dept_idx = CLASS_TO_IDX[dept]
    all_unit = _normalize_rows(emb_all)
    metas: list[SubClusterMeta] = []
    raw_centroids: list[np.ndarray] = []
    valid_cidxs: list[int] = []

    for ci in range(eff_k):
        mask = labels == ci
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        pts = unit_d[mask]
        raw_c = _normalize_rows(np.mean(pts, axis=0, keepdims=True))[0]
        cos_vals = pts @ raw_c
        if cnt >= 10:
            keep_n = max(5, int(math.ceil(cnt * 0.90)))
            keep_idx = np.argsort(cos_vals)[-keep_n:]
            trimmed_pts = pts[keep_idx]
        else:
            trimmed_pts = pts
        trim_c = _normalize_rows(np.mean(trimmed_pts, axis=0, keepdims=True))[0]
        raw_centroids.append(trim_c)
        valid_cidxs.append(ci)

    for local_i, (ci, trim_c) in enumerate(zip(valid_cidxs, raw_centroids)):
        mask = labels == ci
        pts = unit_d[mask]
        cnt = int(np.sum(mask))
        cos_vals = pts @ trim_c
        mean_c = float(np.mean(cos_vals))
        std_c = float(np.std(cos_vals))
        radius = mean_c - 1.5 * std_c

        sub_tfidf = np.asarray(X_kw[mask].mean(axis=0)).ravel()
        top_pos = np.argsort(sub_tfidf)[-5:][::-1]
        keywords = tuple(str(vocab[p]).replace(" ", "_") for p in top_pos if sub_tfidf[p] > 0)
        if not keywords:
            keywords = (dept.lower(),)

        sim_all = all_unit @ trim_c
        in_ball = sim_all >= max(0.35, radius)
        purity = float(np.mean(y_all[in_ball] == dept_idx)) if int(np.sum(in_ball)) >= 5 else 0.85
        purity = max(0.50, min(1.0, purity))

        metas.append(
            SubClusterMeta(
                cluster_id=f"{dept}_C{local_i}",
                department=dept,
                local_index=local_i,
                centroid=trim_c.astype(np.float32),
                member_count=cnt,
                trimmed_count=max(5, int(math.ceil(cnt * 0.90))) if cnt >= 10 else cnt,
                mean_cos=mean_c,
                std_cos=std_c,
                adaptive_radius=radius,
                purity=purity,
                top_keywords=keywords,
            )
        )
    return metas


def _select_best_k_for_dept(emb_dept: np.ndarray, *, seed: int) -> int:
    unit_d = _normalize_rows(emb_dept)
    best_k = 5
    best_score = -2.0
    for k in (4, 5, 6, 7, 8):
        if k >= len(unit_d) // 8:
            continue
        km = KMeans(n_clusters=k, init="k-means++", n_init=15, random_state=seed, max_iter=200)
        lbl = km.fit_predict(unit_d)
        if len(set(lbl)) < 2:
            continue
        sc = float(silhouette_score(unit_d, lbl, metric="cosine"))
        if sc > best_score:
            best_score = sc
            best_k = k
    return best_k


def _fit_pca_mahalanobis(
    emb_norm: np.ndarray,
    y_dept: np.ndarray,
    subclusters: Sequence[SubClusterMeta],
    *,
    n_components: int = OOD_PCA_DIM,
    seed: int = DEFAULT_SEED,
) -> tuple[PCA, np.ndarray, np.ndarray]:
    """Fit PCA + regularized tied Ledoit-Wolf residual precision matrix strictly on train embeddings."""
    eff_dim = max(8, min(int(n_components), emb_norm.shape[0] - 2, emb_norm.shape[1]))
    pca = PCA(n_components=eff_dim, random_state=seed).fit(emb_norm)
    cents_raw = np.vstack([sc.centroid for sc in subclusters]).astype(np.float64)
    cents_pca = pca.transform(cents_raw)

    # Assign each train point to nearest centroid within its true dept to form tied residuals
    Z_all = pca.transform(emb_norm)
    depts = np.asarray([CLASS_TO_IDX[sc.department] for sc in subclusters], dtype=np.int32)
    resids = np.empty_like(Z_all)
    for i in range(len(emb_norm)):
        d_mask = np.where(depts == y_dept[i])[0]
        sims = emb_norm[i] @ cents_raw[d_mask].T
        best_c = d_mask[int(np.argmax(sims))]
        resids[i] = Z_all[i] - cents_pca[best_c]

    lw = LedoitWolf().fit(resids)
    # Mild shrinkage toward identity for numerical stability across unseen shifts
    prec = np.asarray(lw.precision_, dtype=np.float64)
    return pca, cents_pca.astype(np.float64), prec


def _compute_mahal_distances(
    emb_norm: np.ndarray,
    pca: PCA,
    cents_pca: np.ndarray,
    prec: np.ndarray,
) -> np.ndarray:
    """Vectorized Mahalanobis distance matrix (N, M) from queries to all sub-cluster centroids."""
    Z = pca.transform(emb_norm)  # (N, D)
    # Expand (z - mu)^T P (z - mu) = z^T P z - 2 z^T P mu + mu^T P mu
    ZP = Z @ prec
    z_quad = np.sum(ZP * Z, axis=1, keepdims=True)
    CP = cents_pca @ prec
    c_quad = np.sum(CP * cents_pca, axis=1, keepdims=True).T
    cross = ZP @ cents_pca.T
    sq = np.maximum(z_quad - 2.0 * cross + c_quad, 0.0)
    return np.sqrt(sq)


def _compute_s_scores_hybrid(
    embeddings: np.ndarray,
    subclusters: Sequence[SubClusterMeta],
    tau_s: float,
    pca: PCA | None = None,
    cents_pca: np.ndarray | None = None,
    prec: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[SubClusterMeta]]:
    """Compute S(d | x) blending spherical cosine affinity & PCA-whitened Mahalanobis distance."""
    unit_e = _normalize_rows(embeddings)
    cents = np.vstack([sc.centroid for sc in subclusters]).astype(np.float64)
    purities = np.asarray([sc.purity for sc in subclusters], dtype=np.float64)
    depts = np.asarray([CLASS_TO_IDX[sc.department] for sc in subclusters], dtype=np.int32)

    sims = unit_e @ cents.T  # (N, M)
    n = unit_e.shape[0]
    if pca is not None and cents_pca is not None and prec is not None:
        m_mat = _compute_mahal_distances(unit_e, pca, cents_pca, prec)
        min_mahal = np.min(m_mat, axis=1)
        # Convert Mahalanobis distance into bounded affinity in (0, 1] scaled robustly
        med_scale = max(1.0, float(np.median(m_mat)))
        m_aff = np.exp(-0.5 * np.square(m_mat / med_scale))
        combined_aff = (0.65 * sims * purities[None, :]) + (0.35 * m_aff * purities[None, :])
    else:
        min_mahal = np.zeros(n, dtype=np.float64)
        combined_aff = sims * purities[None, :]

    dept_max = np.full((n, len(IT_DEPARTMENTS)), -1.0, dtype=np.float64)
    for d_idx in range(len(IT_DEPARTMENTS)):
        d_mask = depts == d_idx
        if np.any(d_mask):
            dept_max[:, d_idx] = np.max(combined_aff[:, d_mask], axis=1)

    s_probs = _softmax_rows(dept_max / max(float(tau_s), 0.02))
    best_idx = np.argmax(sims, axis=1)
    max_cos = sims[np.arange(n), best_idx]
    z_gap = np.zeros(n, dtype=np.float64)
    best_metas: list[SubClusterMeta] = []
    for i, bi in enumerate(best_idx):
        sc = subclusters[int(bi)]
        z_gap[i] = (float(max_cos[i]) - sc.mean_cos) / max(sc.std_cos, 0.05)
        best_metas.append(sc)
    return s_probs, max_cos, z_gap, min_mahal, best_metas


class ActiveClusterRouterV2:
    """Whitened Mahalanobis + Spherical S(d) (beta>=0.15) + 3-signal Zero-Day OOD CRS v2.1."""

    def __init__(self, *, seed: int = DEFAULT_SEED, n_splits: int = 5) -> None:
        self.seed = int(seed)
        self.n_splits = int(n_splits)

        self.rule_engine: RuleEngine = RuleEngine()
        self.word_vec_: TfidfVectorizer | None = None
        self.char_vec_: TfidfVectorizer | None = None
        self.dense_clf_: LogisticRegression | None = None
        self.lex_lr_: LogisticRegression | None = None
        self.lex_svm_: CalibratedClassifierCV | None = None
        self.p_meta_: LogisticRegression | None = None
        self.subclusters_: list[SubClusterMeta] = []
        self.pca_: PCA | None = None
        self.cents_pca_: np.ndarray | None = None
        self.mahal_prec_: np.ndarray | None = None
        self.ood_scaler_: StandardScaler | None = None
        self.ood_clf_: LogisticRegression | None = None
        self.config_: RoutingConfigV2 | None = None
        self.is_fitted_: bool = False

    def _make_p_models(
        self,
    ) -> tuple[TfidfVectorizer, TfidfVectorizer, LogisticRegression, LogisticRegression, CalibratedClassifierCV]:
        wvec = TfidfVectorizer(ngram_range=(1, 2), max_features=10000, sublinear_tf=True, min_df=2)
        cvec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=15000, sublinear_tf=True, min_df=2)
        d_clf = LogisticRegression(C=2.5, max_iter=1000, random_state=self.seed)
        l_lr = LogisticRegression(C=2.5, max_iter=1000, random_state=self.seed)
        l_svm = CalibratedClassifierCV(
            estimator=LinearSVC(C=0.6, random_state=self.seed, max_iter=3000),
            cv=3,
            method="sigmoid",
        )
        return wvec, cvec, d_clf, l_lr, l_svm

    def _compute_rule_matrix(self, subjects: Sequence[str], bodies: Sequence[str]) -> np.ndarray:
        n = len(subjects)
        r_mat = np.zeros((n, len(IT_DEPARTMENTS)), dtype=np.float64)
        for i in range(n):
            res = self.rule_engine.score_email(subjects[i], bodies[i])
            for d_idx, dept in enumerate(IT_DEPARTMENTS):
                r_mat[i, d_idx] = float(res.r_scores.get(dept, 1.0 / len(IT_DEPARTMENTS)))
        return r_mat

    def _apply_temperature(self, probs: np.ndarray, temp: float) -> np.ndarray:
        return _softmax_rows(_safe_log_probs(probs) / max(float(temp), 0.1))

    def _fit_temperature(self, oof_probs: np.ndarray, y: np.ndarray) -> float:
        def _nll(t: float) -> float:
            scaled = self._apply_temperature(oof_probs, t)
            return float(log_loss(y, np.clip(scaled, 1e-12, 1.0), labels=[0, 1, 2]))

        opt = minimize_scalar(_nll, bounds=(0.3, 3.0), method="bounded")
        return float(opt.x)

    def _fit_cluster_holdout_ood(
        self,
        emb: np.ndarray,
        txts: Sequence[str],
        y: np.ndarray,
        k_per_dept: dict[str, int],
        oof_ent: np.ndarray,
    ) -> tuple[StandardScaler, LogisticRegression, float, float, float]:
        """Train 3-signal OOD logistic scorer strictly on train.csv Cluster-Holdout zero-day folds."""
        n_folds = 5
        # Assign each dept into 5 semantic sub-clusters to hold out unseen topics per fold
        dept_grp = np.zeros(len(y), dtype=np.int32)
        for d_idx in range(len(IT_DEPARTMENTS)):
            dm = np.where(y == d_idx)[0]
            km_d = KMeans(n_clusters=n_folds, init="k-means++", n_init=10, random_state=self.seed).fit(emb[dm])
            dept_grp[dm] = km_d.labels_

        ood_feats: list[np.ndarray] = []
        ood_labels: list[int] = []
        ood_cos_id: list[float] = []
        ood_cos_unseen: list[float] = []

        for f in range(n_folds):
            ood_mask = dept_grp == f
            id_pool = np.where(~ood_mask)[0]
            ood_idx = np.where(ood_mask)[0]
            if len(ood_idx) < 5 or len(id_pool) < 60:
                continue

            rng = np.random.default_rng(self.seed + f)
            perm = id_pool.copy()
            rng.shuffle(perm)
            cut = int(0.80 * len(perm))
            fit_idx, id_va_idx = perm[:cut], perm[cut:]

            # Fit subclusters + PCA-64 Mahalanobis strictly on fit_idx
            fold_metas: list[SubClusterMeta] = []
            for d_idx, dept in enumerate(IT_DEPARTMENTS):
                dm = fit_idx[y[fit_idx] == d_idx]
                if len(dm) < 10:
                    continue
                fold_metas.extend(
                    _fit_trimmed_subclusters_for_dept(
                        dept,
                        emb[dm],
                        [txts[i] for i in dm],
                        emb[fit_idx],
                        y[fit_idx],
                        k=min(k_per_dept[dept], max(2, len(dm) // 8)),
                        seed=self.seed + f,
                    )
                )
            if len(fold_metas) < 3:
                continue
            pca_f, cpca_f, prec_f = _fit_pca_mahalanobis(emb[fit_idx], y[fit_idx], fold_metas, seed=self.seed + f)
            cents_raw = np.vstack([sc.centroid for sc in fold_metas]).astype(np.float64)

            # Evaluate known-ID held-out vs held-out unseen cluster
            eval_id_cos = np.max(emb[id_va_idx] @ cents_raw.T, axis=1)
            eval_id_mahal = np.min(_compute_mahal_distances(emb[id_va_idx], pca_f, cpca_f, prec_f), axis=1)
            eval_id_ent = oof_ent[id_va_idx]

            eval_ood_cos = np.max(emb[ood_idx] @ cents_raw.T, axis=1)
            eval_ood_mahal = np.min(_compute_mahal_distances(emb[ood_idx], pca_f, cpca_f, prec_f), axis=1)
            eval_ood_ent = oof_ent[ood_idx]

            for j in range(len(id_va_idx)):
                ood_feats.append(np.asarray([eval_id_mahal[j], 1.0 - eval_id_cos[j], eval_id_ent[j]], dtype=np.float64))
                ood_labels.append(0)
                ood_cos_id.append(float(eval_id_cos[j]))
            for j in range(len(ood_idx)):
                ood_feats.append(np.asarray([eval_ood_mahal[j], 1.0 - eval_ood_cos[j], eval_ood_ent[j]], dtype=np.float64))
                ood_labels.append(1)
                ood_cos_unseen.append(float(eval_ood_cos[j]))

        X_ood = np.vstack(ood_feats)
        y_ood = np.asarray(ood_labels, dtype=np.int32)
        scaler = StandardScaler().fit(X_ood)
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=500, random_state=self.seed)
        clf.fit(scaler.transform(X_ood), y_ood)

        # Compute OOD AUROC and choose tau_ood targeting high unseen catch (~0.70) while bounding ID false alarm
        p_scores = clf.predict_proba(scaler.transform(X_ood))[:, 1]
        ood_auroc = float(roc_auc_score(y_ood, p_scores)) if len(set(y_ood)) == 2 else 0.5

        best_tau = 0.55
        best_j = -1.0
        for t in np.linspace(0.30, 0.78, 49):
            tpr = float(np.mean(p_scores[y_ood == 1] >= t))
            fpr = float(np.mean(p_scores[y_ood == 0] >= t))
            # Favor strong unseen catch (TPR) while keeping ID false alarms bounded
            j_score = tpr - 0.85 * fpr
            if fpr <= 0.35 and j_score > best_j:
                best_j = j_score
                best_tau = float(t)

        # Secondary strict cosine floor at 10th percentile of known-ID cosine similarities
        tau_nov = float(np.percentile(ood_cos_id, 10)) if ood_cos_id else 0.45
        tau_nov = round(max(0.35, min(0.58, tau_nov)), 4)
        return scaler, clf, round(best_tau, 4), tau_nov, round(ood_auroc, 4)

    def fit_oof(
        self,
        subjects: Sequence[str],
        bodies: Sequence[str],
        texts: Sequence[str],
        embeddings: np.ndarray,
        y_dept: np.ndarray,
    ) -> dict[str, Any]:
        """Fit P(d), PCA-Mahalanobis + Spherical S(d), CRS weights (beta>=0.15), OOD scorer & gates on train OOF."""
        subjs = [str(s) for s in subjects]
        bods = [str(b) for b in bodies]
        txts = [str(t) for t in texts]
        emb = _normalize_rows(embeddings).astype(np.float32)
        y = np.asarray(y_dept, dtype=np.int32)
        n = len(y)

        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.seed)

        # 1. 5-fold OOF for P(d)
        oof_d = np.zeros((n, 3), dtype=np.float64)
        oof_lr = np.zeros((n, 3), dtype=np.float64)
        oof_svm = np.zeros((n, 3), dtype=np.float64)
        for tr_idx, va_idx in skf.split(np.zeros(n), y):
            wvec, cvec, d_clf, l_lr, l_svm = self._make_p_models()
            tr_txt = [txts[i] for i in tr_idx]
            va_txt = [txts[i] for i in va_idx]
            Xtr = hstack([wvec.fit_transform(tr_txt), cvec.fit_transform(tr_txt)]).tocsr()
            Xva = hstack([wvec.transform(va_txt), cvec.transform(va_txt)]).tocsr()
            d_clf.fit(emb[tr_idx], y[tr_idx])
            l_lr.fit(Xtr, y[tr_idx])
            l_svm.fit(Xtr, y[tr_idx])
            oof_d[va_idx] = d_clf.predict_proba(emb[va_idx])
            oof_lr[va_idx] = l_lr.predict_proba(Xva)
            oof_svm[va_idx] = l_svm.predict_proba(Xva)

        meta_p_raw = np.hstack([_safe_log_probs(oof_d), _safe_log_probs(oof_lr), _safe_log_probs(oof_svm)])
        oof_p = np.zeros((n, 3), dtype=np.float64)
        for tr_idx, va_idx in skf.split(np.zeros(n), y):
            mc = LogisticRegression(C=0.5, max_iter=1000, random_state=self.seed)
            mc.fit(meta_p_raw[tr_idx], y[tr_idx])
            oof_p[va_idx] = mc.predict_proba(meta_p_raw[va_idx])

        # 2. Select optimal k per department strictly on train embeddings
        k_per_dept: dict[str, int] = {}
        for d_idx, dept in enumerate(IT_DEPARTMENTS):
            k_per_dept[dept] = _select_best_k_for_dept(emb[y == d_idx], seed=self.seed)

        # 3. Strict 5-fold OOF for Hybrid Spherical + PCA-64 Mahalanobis S(d)
        oof_s_by_tau: dict[float, np.ndarray] = {ts: np.zeros((n, 3), dtype=np.float64) for ts in (0.06, 0.08, 0.12, 0.18)}
        oof_max_cos = np.zeros(n, dtype=np.float64)
        oof_mahal = np.zeros(n, dtype=np.float64)

        for tr_idx, va_idx in skf.split(np.zeros(n), y):
            fold_metas: list[SubClusterMeta] = []
            for d_idx, dept in enumerate(IT_DEPARTMENTS):
                dm = tr_idx[y[tr_idx] == d_idx]
                fold_metas.extend(
                    _fit_trimmed_subclusters_for_dept(
                        dept,
                        emb[dm],
                        [txts[i] for i in dm],
                        emb[tr_idx],
                        y[tr_idx],
                        k=k_per_dept[dept],
                        seed=self.seed,
                    )
                )
            pca_f, cpca_f, prec_f = _fit_pca_mahalanobis(emb[tr_idx], y[tr_idx], fold_metas, seed=self.seed)
            for ts in oof_s_by_tau:
                sp, mcos, _, mmin, _ = _compute_s_scores_hybrid(
                    emb[va_idx], fold_metas, tau_s=ts, pca=pca_f, cents_pca=cpca_f, prec=prec_f
                )
                oof_s_by_tau[ts][va_idx] = sp
                if ts == 0.08:
                    oof_max_cos[va_idx] = mcos
                    oof_mahal[va_idx] = mmin

        # 4. Deterministic rule prior R(d)
        r_mat = self._compute_rule_matrix(subjs, bods)

        # 5. Grid-optimize (alpha, beta, gamma, tau_s) strictly on train OOF with HARD beta >= 0.15!
        best_obj = (-1.0, -1.0)
        best_params = (0.65, 0.15, 0.20, 0.12)
        for ts, oof_s in oof_s_by_tau.items():
            for beta in (0.15, 0.20, 0.25, 0.30):
                for gamma in (0.05, 0.10, 0.15, 0.20):
                    alpha = round(1.0 - beta - gamma, 4)
                    if alpha < 0.45:
                        continue
                    crs = alpha * oof_p + beta * oof_s + gamma * r_mat
                    pred = np.argmax(crs, axis=1)
                    mf1 = float(f1_score(y, pred, average="macro"))
                    nll = float(log_loss(y, np.clip(crs, 1e-12, 1.0), labels=[0, 1, 2]))
                    cand = (round(mf1, 5), -nll)
                    if cand > best_obj:
                        best_obj = cand
                        best_params = (alpha, beta, gamma, ts)

        alpha, beta, gamma, tau_s = best_params
        assert beta >= 0.15 and alpha >= 0.45 and gamma >= 0.05
        oof_s_best = oof_s_by_tau[tau_s]
        oof_crs_raw = alpha * oof_p + beta * oof_s_best + gamma * r_mat

        # 6. Fit OOF temperature T_crs minimizing NLL on train OOF
        temp_crs = self._fit_temperature(oof_crs_raw, y)
        oof_crs = self._apply_temperature(oof_crs_raw, temp_crs)
        oof_ent = _row_entropy_vec(oof_crs)

        # 7. Fit dedicated 3-signal Cluster-Holdout Zero-Day OOD Detector strictly on train.csv!
        ood_scaler, ood_clf, tau_ood, tau_nov, oof_ood_auroc = self._fit_cluster_holdout_ood(
            emb, txts, y, k_per_dept, oof_ent
        )

        # 8. Tune selective gating thresholds (tau_conf, tau_margin) strictly on train OOF
        oof_ood_p = ood_clf.predict_proba(
            ood_scaler.transform(np.column_stack([oof_mahal, 1.0 - oof_max_cos, oof_ent]))
        )[:, 1]
        top1_conf = np.max(oof_crs, axis=1)
        sorted_p = np.sort(oof_crs, axis=1)
        margins = sorted_p[:, -1] - sorted_p[:, -2]
        preds = np.argmax(oof_crs, axis=1)
        correct = preds == y

        best_gate = (0.85, 0.08)
        best_cov = -1.0
        for target_acc in (0.97, 0.96, 0.94):
            for tc in (0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90):
                for tm in (0.05, 0.08, 0.12, 0.18, 0.25):
                    sel = (
                        (top1_conf >= tc)
                        & (margins >= tm)
                        & (oof_max_cos >= tau_nov)
                        & (oof_ood_p < tau_ood)
                    )
                    cov = float(np.mean(sel))
                    if cov < 0.30:
                        continue
                    acc_sel = float(np.mean(correct[sel]))
                    if acc_sel >= target_acc and cov > best_cov:
                        best_cov = cov
                        best_gate = (tc, tm)
            if best_cov >= 0.0:
                break
        tau_conf, tau_margin = best_gate

        # 9. Fit final production models, full sub-clusters & PCA-64 Ledoit-Wolf on full train.csv
        wvec, cvec, d_clf, l_lr, l_svm = self._make_p_models()
        Xfull = hstack([wvec.fit_transform(txts), cvec.fit_transform(txts)]).tocsr()
        d_clf.fit(emb, y)
        l_lr.fit(Xfull, y)
        l_svm.fit(Xfull, y)
        p_meta = LogisticRegression(C=0.5, max_iter=1000, random_state=self.seed)
        p_meta.fit(meta_p_raw, y)

        final_metas: list[SubClusterMeta] = []
        for d_idx, dept in enumerate(IT_DEPARTMENTS):
            dm = np.where(y == d_idx)[0]
            final_metas.extend(
                _fit_trimmed_subclusters_for_dept(
                    dept,
                    emb[dm],
                    [txts[i] for i in dm],
                    emb,
                    y,
                    k=k_per_dept[dept],
                    seed=self.seed,
                )
            )
        pca_full, cpca_full, prec_full = _fit_pca_mahalanobis(emb, y, final_metas, seed=self.seed)

        self.word_vec_ = wvec
        self.char_vec_ = cvec
        self.dense_clf_ = d_clf
        self.lex_lr_ = l_lr
        self.lex_svm_ = l_svm
        self.p_meta_ = p_meta
        self.subclusters_ = final_metas
        self.pca_ = pca_full
        self.cents_pca_ = cpca_full
        self.mahal_prec_ = prec_full
        self.ood_scaler_ = ood_scaler
        self.ood_clf_ = ood_clf
        self.config_ = RoutingConfigV2(
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            tau_s=tau_s,
            temperature_crs=temp_crs,
            tau_conf=tau_conf,
            tau_margin=tau_margin,
            tau_nov=tau_nov,
            tau_ood=tau_ood,
            k_per_dept=k_per_dept,
        )
        self.is_fitted_ = True

        ece_oof, _mce, _bins = compute_top1_ece(y, oof_crs, n_bins=10)
        return {
            "config": self.config_.to_dict(),
            "oof_accuracy": round(float(accuracy_score(y, preds)), 6),
            "oof_macro_f1": round(float(f1_score(y, preds, average="macro")), 6),
            "oof_brier": round(float(compute_multiclass_brier(y, oof_crs)), 6),
            "oof_ece_10": round(float(ece_oof), 6),
            "oof_log_loss": round(float(log_loss(y, np.clip(oof_crs, 1e-12, 1.0), labels=[0, 1, 2])), 6),
            "oof_ood_auroc": round(float(oof_ood_auroc), 6),
            "subclusters": [sc.to_summary_dict() for sc in final_metas],
            "oof_p_probs": oof_p,
            "oof_s_probs": oof_s_best,
            "oof_crs_probs": oof_crs,
            "oof_svm_probs": oof_svm,
        }

    def _predict_p_batch(self, texts: Sequence[str], embeddings: np.ndarray) -> tuple[np.ndarray, np.ndarray, Any]:
        assert self.word_vec_ is not None and self.char_vec_ is not None
        assert self.dense_clf_ is not None and self.lex_lr_ is not None and self.lex_svm_ is not None and self.p_meta_ is not None
        txts = [str(t) for t in texts]
        emb = _normalize_rows(embeddings).astype(np.float32)
        Xw = self.word_vec_.transform(txts)
        Xc = self.char_vec_.transform(txts)
        Xlex = hstack([Xw, Xc]).tocsr()
        pd_ = self.dense_clf_.predict_proba(emb)
        pl_ = self.lex_lr_.predict_proba(Xlex)
        ps_ = self.lex_svm_.predict_proba(Xlex)
        meta = np.hstack([_safe_log_probs(pd_), _safe_log_probs(pl_), _safe_log_probs(ps_)])
        p_out = self.p_meta_.predict_proba(meta)
        return p_out, ps_, Xw

    def _top_lexical_terms_from_row(self, row_csr: Any, feats: np.ndarray, top_n: int = 5) -> tuple[str, ...]:
        if row_csr.nnz == 0:
            return ()
        idx = row_csr.indices
        data = row_csr.data
        order = np.argsort(data)[-top_n:][::-1]
        return tuple(str(feats[idx[o]]) for o in order)

    def predict_batch(
        self,
        subjects: Sequence[str],
        bodies: Sequence[str],
        texts: Sequence[str],
        embeddings: np.ndarray,
    ) -> dict[str, Any]:
        """Return component probability matrices, Mahalanobis distances, p_ood & RoutingResultV2 list."""
        if not self.is_fitted_ or self.config_ is None:
            raise RuntimeError("ActiveClusterRouterV2 must be fitted before predict_batch().")
        assert self.ood_scaler_ is not None and self.ood_clf_ is not None
        cfg = self.config_
        p_mat, svm_mat, Xw = self._predict_p_batch(texts, embeddings)
        s_mat, max_cos, z_gap, min_mahal, best_metas = _compute_s_scores_hybrid(
            embeddings,
            self.subclusters_,
            tau_s=cfg.tau_s,
            pca=self.pca_,
            cents_pca=self.cents_pca_,
            prec=self.mahal_prec_,
        )

        # Single-pass rule scoring
        n = len(texts)
        rule_results = [self.rule_engine.score_email(subjects[i], bodies[i]) for i in range(n)]
        r_mat = np.zeros((n, len(IT_DEPARTMENTS)), dtype=np.float64)
        for i, rr in enumerate(rule_results):
            for d_idx, dept in enumerate(IT_DEPARTMENTS):
                r_mat[i, d_idx] = float(rr.r_scores.get(dept, 1.0 / len(IT_DEPARTMENTS)))

        crs_raw = cfg.alpha * p_mat + cfg.beta * s_mat + cfg.gamma * r_mat
        crs_mat = self._apply_temperature(crs_raw, cfg.temperature_crs)
        ent_vec = _row_entropy_vec(crs_mat)

        # 3-signal OOD probability
        ood_X = np.column_stack([min_mahal, 1.0 - max_cos, ent_vec])
        p_ood_vec = self.ood_clf_.predict_proba(self.ood_scaler_.transform(ood_X))[:, 1]

        ag = max(EPS, cfg.alpha + cfg.gamma)
        crs_no_cluster = self._apply_temperature((cfg.alpha / ag) * p_mat + (cfg.gamma / ag) * r_mat, cfg.temperature_crs)

        assert self.word_vec_ is not None
        feats = self.word_vec_.get_feature_names_out()
        results: list[RoutingResultV2] = []
        for i in range(n):
            row_crs = crs_mat[i]
            order = np.argsort(row_crs)[::-1]
            pred_idx = int(order[0])
            pred_dept = IT_DEPARTMENTS[pred_idx]
            conf = float(row_crs[pred_idx])
            margin = float(row_crs[pred_idx] - row_crs[order[1]])
            mcos = float(max_cos[i])
            mdist = float(min_mahal[i])
            pood = float(p_ood_vec[i])
            novelty = bool((pood >= cfg.tau_ood) or (mcos < cfg.tau_nov))
            if novelty:
                status = "EMERGING_CANDIDATE"
            elif conf >= cfg.tau_conf and margin >= cfg.tau_margin:
                status = "AUTO_ROUTED"
            else:
                status = "HUMAN_REVIEW"

            fired = tuple(m.rule_id for m in rule_results[i].matched_rules[:6])
            sc = best_metas[i]
            results.append(
                RoutingResultV2(
                    predicted_dept=pred_dept,
                    routing_status=status,
                    confidence=conf,
                    margin=margin,
                    entropy=float(ent_vec[i]),
                    nearest_centroid_cos=mcos,
                    nearest_centroid_z_gap=float(z_gap[i]),
                    mahalanobis_dist=mdist,
                    p_ood=pood,
                    novelty_flag=novelty,
                    matched_subcluster_id=sc.cluster_id,
                    matched_subcluster_keywords=sc.top_keywords,
                    p_scores={d: float(p_mat[i, j]) for j, d in enumerate(IT_DEPARTMENTS)},
                    s_scores={d: float(s_mat[i, j]) for j, d in enumerate(IT_DEPARTMENTS)},
                    r_scores={d: float(r_mat[i, j]) for j, d in enumerate(IT_DEPARTMENTS)},
                    crs_scores={d: float(row_crs[j]) for j, d in enumerate(IT_DEPARTMENTS)},
                    top_lexical_evidence=self._top_lexical_terms_from_row(Xw[i], feats),
                    fired_rules=fired,
                    alpha=cfg.alpha,
                    beta=cfg.beta,
                    gamma=cfg.gamma,
                )
            )

        return {
            "p_mat": p_mat,
            "s_mat": s_mat,
            "r_mat": r_mat,
            "svm_mat": svm_mat,
            "crs_no_cluster": crs_no_cluster,
            "crs_mat": crs_mat,
            "max_cos": max_cos,
            "mahal_dist": min_mahal,
            "p_ood": p_ood_vec,
            "results": results,
        }

    def predict_one(self, subject: str, body: str, combined_text: str, embedding: np.ndarray) -> RoutingResultV2:
        out = self.predict_batch([subject], [body], [combined_text], embedding.reshape(1, -1))
        return out["results"][0]

    def save(self, path: Path | str) -> None:
        joblib.dump(self, Path(path), compress=3)

    @staticmethod
    def load(path: Path | str) -> ActiveClusterRouterV2:
        obj = joblib.load(Path(path))
        if not isinstance(obj, ActiveClusterRouterV2):
            raise TypeError(f"Expected ActiveClusterRouterV2 artifact, got {type(obj).__name__}")
        return obj
