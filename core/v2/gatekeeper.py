"""Manifold-lifted 4-view OOF-stacked Gatekeeper v2.1 with 3-way selective gating.

Views (all fitted strictly inside each train.csv Semantic Cluster-Holdout fold):
  - View A: L2-normalized MiniLM embeddings -> LogisticRegression + Calibrated LinearSVC.
  - View B: Word (1,2) + Char-WB (3,5) TF-IDF -> LogisticRegression + Calibrated LinearSVC.
  - View C: Manifold geometry strictly against fold-train MiniLM embeddings:
      multi-k cosine kNN IT-fraction (k=3, 7, 15), top-5 IT/Non-IT cosine means & margin,
      and spherical sub-cluster prototype margin (10 IT vs 6 Non-IT centroids).
  - View D: Domain linguistic signals (IT density, Non-IT score, diag codes, log word count).

3-Way Selective Operating Points (ordered tau_low_ <= tau_f1_ <= tau_high_):
  - IT_CONFIDENT      (p >= tau_high_): auto-pass to routing (OOF Non-IT FPR <= 12%).
  - GATE_HUMAN_REVIEW (tau_low_ <= p < tau_high_): borderline hard-negative / unseen IT zone.
  - NON_IT_CONFIDENT  (p < tau_low_): auto-filter (OOF total IT catch rate >= 96%).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.sparse import hstack
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from core.seeds import DEFAULT_SEED

EPS_PROB = 1e-6
EPS_NORM = 1e-12
# Indices into LINGUISTIC_FEATURE_NAMES: diag_code=8, non_it=9, it_density=10, word_log=11
_LING_DOMAIN_IDX: tuple[int, ...] = (10, 9, 8, 11)
MANIFOLD_FEATURE_NAMES: tuple[str, ...] = (
    "knn_it_frac_k3",
    "knn_it_frac_k7",
    "knn_it_frac_k15",
    "cos_it_top5",
    "cos_nonit_top5",
    "cos_knn_margin",
    "proto_margin",
)


def _safe_logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), EPS_PROB, 1.0 - EPS_PROB)
    return np.log(pc / (1.0 - pc))


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, EPS_NORM)


def _compute_binary_ece(y_true: np.ndarray, p_pos: np.ndarray, n_bins: int = 10) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    pp = np.clip(np.asarray(p_pos, dtype=np.float64), 0.0, 1.0)
    pred = (pp >= 0.5).astype(np.float64)
    conf = np.maximum(pp, 1.0 - pp)
    acc = (pred == yt).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(yt))
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (conf >= lo) & (conf <= hi if b == n_bins - 1 else conf < hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / n) * abs(float(np.mean(acc[mask])) - float(np.mean(conf[mask])))
    return float(ece)


def _fit_prototypes(emb_norm: np.ndarray, n_clusters: int, seed: int) -> np.ndarray:
    k = max(1, min(int(n_clusters), len(emb_norm)))
    if k == 1:
        return _l2_normalize(np.mean(emb_norm, axis=0, keepdims=True))
    km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=seed, max_iter=150)
    km.fit(emb_norm)
    return _l2_normalize(km.cluster_centers_)


def _compute_manifold_matrix(
    query_norm: np.ndarray,
    ref_emb_norm: np.ndarray,
    ref_y: np.ndarray,
    it_protos: np.ndarray,
    nonit_protos: np.ndarray,
) -> np.ndarray:
    """Compute 7 leak-free manifold geometry features strictly against reference bank."""
    q = _l2_normalize(query_norm)
    sims_all = q @ ref_emb_norm.T  # (Q, R)
    n_q, n_r = sims_all.shape

    it_mask = ref_y == 1
    non_mask = ref_y == 0
    s_it = sims_all[:, it_mask]
    s_non = sims_all[:, non_mask]

    # Top-5 cosine means to IT vs Non-IT
    k5_it = min(5, s_it.shape[1]) if s_it.shape[1] > 0 else 0
    k5_non = min(5, s_non.shape[1]) if s_non.shape[1] > 0 else 0
    if k5_it > 0:
        cos_it_top5 = np.mean(np.partition(s_it, -k5_it, axis=1)[:, -k5_it:], axis=1)
    else:
        cos_it_top5 = np.zeros(n_q, dtype=np.float32)
    if k5_non > 0:
        cos_nonit_top5 = np.mean(np.partition(s_non, -k5_non, axis=1)[:, -k5_non:], axis=1)
    else:
        cos_nonit_top5 = np.zeros(n_q, dtype=np.float32)
    cos_knn_margin = cos_it_top5 - cos_nonit_top5

    # Multi-k local cosine kNN IT-fraction (k=3, 7, 15)
    max_k = min(15, n_r)
    if max_k > 0:
        top_idx = np.argpartition(-sims_all, max_k - 1, axis=1)[:, :max_k]
        row_arange = np.arange(n_q)[:, None]
        top_sims = sims_all[row_arange, top_idx]
        order = np.argsort(-top_sims, axis=1)
        sorted_y = ref_y[top_idx[row_arange, order]]
        k3 = min(3, max_k)
        k7 = min(7, max_k)
        k15 = min(15, max_k)
        frac_k3 = np.mean(sorted_y[:, :k3], axis=1)
        frac_k7 = np.mean(sorted_y[:, :k7], axis=1)
        frac_k15 = np.mean(sorted_y[:, :k15], axis=1)
    else:
        frac_k3 = np.full(n_q, 0.5, dtype=np.float32)
        frac_k7 = np.full(n_q, 0.5, dtype=np.float32)
        frac_k15 = np.full(n_q, 0.5, dtype=np.float32)

    # Spherical sub-cluster prototype margin (10 IT vs 6 Non-IT centroids)
    max_it_proto = np.max(q @ it_protos.T, axis=1)
    max_nonit_proto = np.max(q @ nonit_protos.T, axis=1)
    proto_margin = max_it_proto - max_nonit_proto

    return np.column_stack(
        [frac_k3, frac_k7, frac_k15, cos_it_top5, cos_nonit_top5, cos_knn_margin, proto_margin]
    ).astype(np.float32)


@dataclass(frozen=True)
class GatekeeperOOFReport:
    oof_accuracy: float
    oof_macro_f1: float
    oof_it_recall: float
    oof_non_it_fpr: float
    oof_pr_auc: float
    oof_roc_auc: float
    oof_ece_10: float
    tau_gate: float
    tau_low: float
    tau_f1: float
    tau_high: float
    oof_auto_pass_fpr: float
    oof_total_it_catch: float
    oof_review_rate: float
    oof_probs: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        return {
            "oof_accuracy": round(float(self.oof_accuracy), 6),
            "oof_macro_f1": round(float(self.oof_macro_f1), 6),
            "oof_it_recall": round(float(self.oof_it_recall), 6),
            "oof_non_it_fpr": round(float(self.oof_non_it_fpr), 6),
            "oof_pr_auc": round(float(self.oof_pr_auc), 6),
            "oof_roc_auc": round(float(self.oof_roc_auc), 6),
            "oof_ece_10": round(float(self.oof_ece_10), 6),
            "tau_gate": round(float(self.tau_gate), 4),
            "tau_low": round(float(self.tau_low), 4),
            "tau_f1": round(float(self.tau_f1), 4),
            "tau_high": round(float(self.tau_high), 4),
            "oof_auto_pass_fpr": round(float(self.oof_auto_pass_fpr), 6),
            "oof_total_it_catch": round(float(self.oof_total_it_catch), 6),
            "oof_review_rate": round(float(self.oof_review_rate), 6),
        }


class GatekeeperV2:
    """Manifold-lifted 4-view OOF-stacked Gatekeeper v2.1 with 3-way selective gating."""

    def __init__(
        self,
        *,
        seed: int = DEFAULT_SEED,
        target_it_recall: float = 0.96,
        target_auto_pass_fpr: float = 0.12,
        n_splits: int = 5,
    ) -> None:
        self.seed = int(seed)
        self.target_it_recall = float(target_it_recall)
        self.target_auto_pass_fpr = float(target_auto_pass_fpr)
        self.n_splits = int(n_splits)

        self.word_vec_: TfidfVectorizer | None = None
        self.char_vec_: TfidfVectorizer | None = None
        self.dense_lr_: LogisticRegression | None = None
        self.dense_svm_: CalibratedClassifierCV | None = None
        self.lex_lr_: LogisticRegression | None = None
        self.lex_svm_: CalibratedClassifierCV | None = None
        self.ref_emb_norm_: np.ndarray | None = None
        self.ref_y_: np.ndarray | None = None
        self.it_protos_: np.ndarray | None = None
        self.nonit_protos_: np.ndarray | None = None
        self.meta_scaler_: StandardScaler | None = None
        self.meta_clf_: LogisticRegression | None = None
        self.platt_cal_: LogisticRegression | None = None

        self.tau_low_: float = 0.25
        self.tau_f1_: float = 0.50
        self.tau_high_: float = 0.75
        self.tau_gate_: float = 0.50
        self.is_fitted_: bool = False

    def _make_base_models(
        self,
    ) -> tuple[
        TfidfVectorizer,
        TfidfVectorizer,
        LogisticRegression,
        CalibratedClassifierCV,
        LogisticRegression,
        CalibratedClassifierCV,
    ]:
        wvec = TfidfVectorizer(ngram_range=(1, 2), max_features=8000, sublinear_tf=True, min_df=2)
        cvec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=12000, sublinear_tf=True, min_df=2)
        d_lr = LogisticRegression(C=2.0, class_weight="balanced", max_iter=1000, random_state=self.seed)
        d_svm = CalibratedClassifierCV(
            estimator=LinearSVC(C=0.5, class_weight="balanced", random_state=self.seed, max_iter=3000),
            cv=3,
            method="sigmoid",
        )
        l_lr = LogisticRegression(C=2.0, class_weight="balanced", max_iter=1000, random_state=self.seed)
        l_svm = CalibratedClassifierCV(
            estimator=LinearSVC(C=0.5, class_weight="balanced", random_state=self.seed, max_iter=3000),
            cv=3,
            method="sigmoid",
        )
        return wvec, cvec, d_lr, d_svm, l_lr, l_svm

    def _select_3way_thresholds(self, y_true: np.ndarray, p_cal: np.ndarray) -> tuple[float, float, float]:
        """Select ordered (tau_low_ <= tau_f1_ <= tau_high_) strictly on Cluster-Holdout OOF."""
        grid = np.linspace(0.05, 0.95, 181)

        # 1. tau_f1: maximizes binary Macro-F1
        best_f1_tau = 0.50
        best_f1 = -1.0
        for tau in np.linspace(0.20, 0.85, 131):
            f1_t = float(f1_score(y_true, (p_cal >= tau).astype(np.int32), average="macro", zero_division=0))
            if f1_t > best_f1:
                best_f1 = f1_t
                best_f1_tau = float(tau)

        # 2. tau_high (IT_CONFIDENT): lowest threshold >= tau_f1 with Non-IT FPR <= target_auto_pass_fpr
        neg = max(1.0, float(np.sum(y_true == 0)))
        tau_high = 0.92
        for tau in grid:
            if tau < best_f1_tau:
                continue
            fpr = float(np.sum((y_true == 0) & (p_cal >= tau))) / neg
            if fpr <= self.target_auto_pass_fpr:
                tau_high = float(tau)
                break
        tau_high = max(best_f1_tau, tau_high)

        # 3. tau_low (NON_IT_CONFIDENT): highest threshold <= tau_f1 with total IT catch >= target_it_recall
        tau_low = 0.08
        for tau in grid[::-1]:
            if tau > best_f1_tau:
                continue
            rec = float(recall_score(y_true, (p_cal >= tau).astype(np.int32), pos_label=1, zero_division=0))
            if rec >= self.target_it_recall:
                tau_low = float(tau)
                break
        tau_low = min(best_f1_tau, tau_low)

        return round(tau_low, 4), round(best_f1_tau, 4), round(tau_high, 4)

    def _build_folds(self, emb_norm: np.ndarray, y: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        """Semantic Cluster-Holdout folds on IT rows strictly inside train.csv."""
        it_idx = np.where(y == 1)[0]
        non_idx = np.where(y == 0)[0]
        folds: list[tuple[np.ndarray, np.ndarray]] = []
        if len(it_idx) >= self.n_splits * 10 and len(non_idx) >= self.n_splits:
            n_clusters = min(10, max(self.n_splits, len(it_idx) // 30))
            km = KMeans(n_clusters=n_clusters, init="k-means++", n_init=20, random_state=self.seed)
            it_grp = km.fit_predict(emb_norm[it_idx])
            non_folds = list(
                StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.seed).split(
                    non_idx, np.zeros(len(non_idx), dtype=np.int32)
                )
            )
            for f in range(self.n_splits):
                va_it = it_idx[(it_grp % self.n_splits) == f]
                tr_it = it_idx[(it_grp % self.n_splits) != f]
                if len(va_it) == 0 or len(tr_it) == 0:
                    folds = []
                    break
                tr_non = non_idx[non_folds[f][0]]
                va_non = non_idx[non_folds[f][1]]
                folds.append((np.concatenate([tr_it, tr_non]), np.concatenate([va_it, va_non])))
        if not folds:
            skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.seed)
            folds = list(skf.split(np.zeros(len(y)), y))
        return folds

    def fit_oof(
        self,
        texts: Sequence[str],
        embeddings: np.ndarray,
        ling_matrix: np.ndarray,
        y_is_it: np.ndarray,
    ) -> GatekeeperOOFReport:
        """Fit all 4 views, manifold banks, meta-stacker, Platt calibrator & 3-way thresholds strictly on train OOF."""
        txt_arr = [str(t) for t in texts]
        emb_norm = _l2_normalize(embeddings)
        ling = np.asarray(ling_matrix, dtype=np.float32)
        ling_dom = ling[:, list(_LING_DOMAIN_IDX)]
        y = np.asarray(y_is_it, dtype=np.int32)
        n = len(y)

        folds = self._build_folds(emb_norm, y)

        oof_d_lr = np.zeros(n, dtype=np.float64)
        oof_d_svm = np.zeros(n, dtype=np.float64)
        oof_l_lr = np.zeros(n, dtype=np.float64)
        oof_l_svm = np.zeros(n, dtype=np.float64)
        oof_manifold = np.zeros((n, len(MANIFOLD_FEATURE_NAMES)), dtype=np.float32)

        for tr_idx, va_idx in folds:
            wvec, cvec, d_lr, d_svm, l_lr, l_svm = self._make_base_models()
            tr_txt = [txt_arr[i] for i in tr_idx]
            va_txt = [txt_arr[i] for i in va_idx]
            Xlex_tr = hstack([wvec.fit_transform(tr_txt), cvec.fit_transform(tr_txt)]).tocsr()
            Xlex_va = hstack([wvec.transform(va_txt), cvec.transform(va_txt)]).tocsr()

            d_lr.fit(emb_norm[tr_idx], y[tr_idx])
            d_svm.fit(emb_norm[tr_idx], y[tr_idx])
            l_lr.fit(Xlex_tr, y[tr_idx])
            l_svm.fit(Xlex_tr, y[tr_idx])

            oof_d_lr[va_idx] = d_lr.predict_proba(emb_norm[va_idx])[:, 1]
            oof_d_svm[va_idx] = d_svm.predict_proba(emb_norm[va_idx])[:, 1]
            oof_l_lr[va_idx] = l_lr.predict_proba(Xlex_va)[:, 1]
            oof_l_svm[va_idx] = l_svm.predict_proba(Xlex_va)[:, 1]

            # Strict in-fold manifold reference bank & prototypes (ZERO fold leakage!)
            it_tr = tr_idx[y[tr_idx] == 1]
            non_tr = tr_idx[y[tr_idx] == 0]
            it_p = _fit_prototypes(emb_norm[it_tr], n_clusters=10, seed=self.seed)
            non_p = _fit_prototypes(emb_norm[non_tr], n_clusters=6, seed=self.seed)
            oof_manifold[va_idx] = _compute_manifold_matrix(
                emb_norm[va_idx], emb_norm[tr_idx], y[tr_idx], it_p, non_p
            )

        oof_meta_raw = np.column_stack(
            [
                _safe_logit(oof_d_lr),
                _safe_logit(oof_d_svm),
                _safe_logit(oof_l_lr),
                _safe_logit(oof_l_svm),
                oof_manifold,
                ling_dom,
            ]
        )

        # Nested OOF meta-stacker
        oof_meta_probs = np.zeros(n, dtype=np.float64)
        for tr_idx, va_idx in folds:
            ms = StandardScaler()
            Xtr = ms.fit_transform(oof_meta_raw[tr_idx])
            Xva = ms.transform(oof_meta_raw[va_idx])
            mc = LogisticRegression(C=0.4, max_iter=1000, random_state=self.seed)
            mc.fit(Xtr, y[tr_idx])
            oof_meta_probs[va_idx] = mc.predict_proba(Xva)[:, 1]

        # Nested OOF Platt calibration on meta logits
        meta_logits = _safe_logit(oof_meta_probs).reshape(-1, 1)
        oof_cal_probs = np.zeros(n, dtype=np.float64)
        for tr_idx, va_idx in folds:
            pc = LogisticRegression(C=10.0, max_iter=500, random_state=self.seed)
            pc.fit(meta_logits[tr_idx], y[tr_idx])
            oof_cal_probs[va_idx] = pc.predict_proba(meta_logits[va_idx])[:, 1]

        # 3-way selective operating points strictly on Cluster-Holdout OOF
        self.tau_low_, self.tau_f1_, self.tau_high_ = self._select_3way_thresholds(y, oof_cal_probs)
        self.tau_gate_ = self.tau_f1_

        # Fit final production base models, manifold bank, prototypes, meta-stacker & calibrator on full train.csv
        wvec, cvec, d_lr, d_svm, l_lr, l_svm = self._make_base_models()
        Xlex_full = hstack([wvec.fit_transform(txt_arr), cvec.fit_transform(txt_arr)]).tocsr()
        d_lr.fit(emb_norm, y)
        d_svm.fit(emb_norm, y)
        l_lr.fit(Xlex_full, y)
        l_svm.fit(Xlex_full, y)

        it_full = np.where(y == 1)[0]
        non_full = np.where(y == 0)[0]
        it_protos = _fit_prototypes(emb_norm[it_full], n_clusters=10, seed=self.seed)
        nonit_protos = _fit_prototypes(emb_norm[non_full], n_clusters=6, seed=self.seed)

        ms_full = StandardScaler()
        mc_full = LogisticRegression(C=0.4, max_iter=1000, random_state=self.seed)
        mc_full.fit(ms_full.fit_transform(oof_meta_raw), y)

        pc_full = LogisticRegression(C=10.0, max_iter=500, random_state=self.seed)
        pc_full.fit(meta_logits, y)

        self.word_vec_ = wvec
        self.char_vec_ = cvec
        self.dense_lr_ = d_lr
        self.dense_svm_ = d_svm
        self.lex_lr_ = l_lr
        self.lex_svm_ = l_svm
        self.ref_emb_norm_ = emb_norm.copy()
        self.ref_y_ = y.copy()
        self.it_protos_ = it_protos
        self.nonit_protos_ = nonit_protos
        self.meta_scaler_ = ms_full
        self.meta_clf_ = mc_full
        self.platt_cal_ = pc_full
        self.is_fitted_ = True

        pred_f1 = (oof_cal_probs >= self.tau_f1_).astype(np.int32)
        neg = max(1.0, float(np.sum(y == 0)))
        fp_f1 = float(np.sum((y == 0) & (pred_f1 == 1)))
        auto_pass_fpr = float(np.sum((y == 0) & (oof_cal_probs >= self.tau_high_))) / neg
        total_it_catch = float(recall_score(y, (oof_cal_probs >= self.tau_low_).astype(np.int32), pos_label=1))
        review_rate = float(np.mean((oof_cal_probs >= self.tau_low_) & (oof_cal_probs < self.tau_high_)))

        return GatekeeperOOFReport(
            oof_accuracy=float(accuracy_score(y, pred_f1)),
            oof_macro_f1=float(f1_score(y, pred_f1, average="macro")),
            oof_it_recall=float(recall_score(y, pred_f1, pos_label=1)),
            oof_non_it_fpr=fp_f1 / neg,
            oof_pr_auc=float(average_precision_score(y, oof_cal_probs)),
            oof_roc_auc=float(roc_auc_score(y, oof_cal_probs)),
            oof_ece_10=_compute_binary_ece(y, oof_cal_probs, n_bins=10),
            tau_gate=self.tau_gate_,
            tau_low=self.tau_low_,
            tau_f1=self.tau_f1_,
            tau_high=self.tau_high_,
            oof_auto_pass_fpr=auto_pass_fpr,
            oof_total_it_catch=total_it_catch,
            oof_review_rate=review_rate,
            oof_probs=oof_cal_probs,
        )

    def compute_manifold_features(self, embeddings: np.ndarray) -> np.ndarray:
        """Compute 7 manifold kNN + prototype margin features using fitted train reference bank."""
        if not self.is_fitted_:
            raise RuntimeError("GatekeeperV2 must be fitted before compute_manifold_features().")
        assert self.ref_emb_norm_ is not None and self.ref_y_ is not None
        assert self.it_protos_ is not None and self.nonit_protos_ is not None
        return _compute_manifold_matrix(
            embeddings, self.ref_emb_norm_, self.ref_y_, self.it_protos_, self.nonit_protos_
        )

    def predict_proba_batch(
        self, texts: Sequence[str], embeddings: np.ndarray, ling_matrix: np.ndarray
    ) -> np.ndarray:
        """Predict calibrated P(IT | x) for a batch of masked emails."""
        if not self.is_fitted_:
            raise RuntimeError("GatekeeperV2 must be fitted before calling predict_proba_batch().")
        assert self.word_vec_ is not None and self.char_vec_ is not None
        assert self.dense_lr_ is not None and self.dense_svm_ is not None
        assert self.lex_lr_ is not None and self.lex_svm_ is not None
        assert self.meta_scaler_ is not None and self.meta_clf_ is not None and self.platt_cal_ is not None

        txt_arr = [str(t) for t in texts]
        emb_norm = _l2_normalize(embeddings)
        ling = np.asarray(ling_matrix, dtype=np.float32)
        if ling.ndim == 1:
            ling = ling.reshape(1, -1)
        ling_dom = ling[:, list(_LING_DOMAIN_IDX)]
        Xlex = hstack([self.word_vec_.transform(txt_arr), self.char_vec_.transform(txt_arr)]).tocsr()

        p_dlr = self.dense_lr_.predict_proba(emb_norm)[:, 1]
        p_dsvm = self.dense_svm_.predict_proba(emb_norm)[:, 1]
        p_llr = self.lex_lr_.predict_proba(Xlex)[:, 1]
        p_lsvm = self.lex_svm_.predict_proba(Xlex)[:, 1]
        manifold = self.compute_manifold_features(emb_norm)

        meta_raw = np.column_stack(
            [
                _safe_logit(p_dlr),
                _safe_logit(p_dsvm),
                _safe_logit(p_llr),
                _safe_logit(p_lsvm),
                manifold,
                ling_dom,
            ]
        )
        meta_p = self.meta_clf_.predict_proba(self.meta_scaler_.transform(meta_raw))[:, 1]
        cal_p = self.platt_cal_.predict_proba(_safe_logit(meta_p).reshape(-1, 1))[:, 1]
        return np.clip(cal_p, 0.0, 1.0)

    def classify_3way_prob(self, prob_it: float) -> str:
        """Map calibrated P(IT | x) into IT_CONFIDENT / GATE_HUMAN_REVIEW / NON_IT_CONFIDENT."""
        if prob_it >= self.tau_high_:
            return "IT_CONFIDENT"
        if prob_it >= self.tau_low_:
            return "GATE_HUMAN_REVIEW"
        return "NON_IT_CONFIDENT"

    def predict_one_3way(
        self, masked_text: str, embedding: np.ndarray, ling_vec: np.ndarray
    ) -> tuple[str, bool, float]:
        prob = float(self.predict_proba_batch([masked_text], embedding.reshape(1, -1), ling_vec.reshape(1, -1))[0])
        decision = self.classify_3way_prob(prob)
        return decision, prob >= self.tau_f1_, prob

    def predict_one(self, masked_text: str, embedding: np.ndarray, ling_vec: np.ndarray) -> tuple[bool, float]:
        prob = float(self.predict_proba_batch([masked_text], embedding.reshape(1, -1), ling_vec.reshape(1, -1))[0])
        return prob >= self.tau_f1_, prob

    def save(self, path: Path | str) -> None:
        joblib.dump(self, Path(path), compress=3)

    @staticmethod
    def load(path: Path | str) -> GatekeeperV2:
        obj = joblib.load(Path(path))
        if not isinstance(obj, GatekeeperV2):
            raise TypeError(f"Expected GatekeeperV2 artifact, got {type(obj).__name__}")
        return obj
