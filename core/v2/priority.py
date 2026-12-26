"""ITIL Dual-Axis (Impact x Urgency) + 3-Head Ensemble Ordinal Priority Engine v2.1.

Strictly fitted via 5-fold Stratified Out-of-Fold CV on train.csv ONLY:
  - Head 1: Frank & Hall PAV-Monotonic Ordinal cumulative classifiers (<=P1, <=P2, <=P3)
      guaranteeing valid 4-class simplex PMF (0 <= q1 <= q2 <= q3 <= 1, sum == 1.0).
  - Head 2: Calibrated 4-class discriminative classifiers (Multi-class LR + Calibrated LinearSVC).
  - Head 3: Continuous ordinal Ridge Regression predicting tier y in {1, 2, 3, 4}
      (MSE-aligned directly with Quadratic Weighted Kappa).
  - Auxiliary Domain Features: 14 LinguisticSignals + 10 ITILAxes (Impact x Urgency)
      + read-only v1 PriorityEngine RULES_ONLY factor breakdown (zero v1 edits!).
  - Meta-Blend & Ordered Cutpoints (1.0 < t1 < t2 < t3 < 4.0 + direct P1 trigger tau_p1):
      optimized via multi-start scipy.optimize Nelder-Mead strictly on train.csv 5-fold OOF.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix, hstack
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from core.priority import (
    DEFAULT_ASYMMETRIC_COST_MATRIX,
    DEFAULT_PRIORITY_CONFIG_PATH,
    PRIORITY_LEVELS,
    PRIORITY_TO_IDX,
    PriorityEngine,
)
from core.seeds import DEFAULT_SEED
from core.v2.preprocess import LinguisticSignals, extract_itil_axes

SLA_MINUTES_BY_PRIORITY: dict[str, int] = {
    "P1": 30,
    "P2": 120,
    "P3": 480,
    "P4": 1440,
}

_TIER_VALUES = np.asarray([1.0, 2.0, 3.0, 4.0], dtype=np.float64)


def pav_monotone_cumulative(q_raw: np.ndarray) -> np.ndarray:
    """Apply Pool-Adjacent-Violators (PAV) isotonic projection on [q1, q2, q3] -> 0 <= q1 <= q2 <= q3 <= 1."""
    arr = np.clip(np.asarray(q_raw, dtype=np.float64), 0.0, 1.0).reshape(-1)
    if arr.size == 0:
        return arr
    blocks: list[list[float]] = []
    for val in arr:
        blocks.append([float(val), 1.0])
        while len(blocks) >= 2:
            prev_mean = blocks[-2][0] / blocks[-2][1]
            curr_mean = blocks[-1][0] / blocks[-1][1]
            if prev_mean <= curr_mean:
                break
            merged = [blocks[-2][0] + blocks[-1][0], blocks[-2][1] + blocks[-1][1]]
            blocks.pop()
            blocks[-1] = merged
    out = np.empty_like(arr)
    idx = 0
    for total, cnt in blocks:
        mean_val = float(np.clip(total / cnt, 0.0, 1.0))
        n_int = int(cnt)
        out[idx : idx + n_int] = mean_val
        idx += n_int
    return out


def cumulative_to_pmf(q_raw: np.ndarray) -> np.ndarray:
    """Project raw cumulative vector [q1, q2, q3] via PAV and return valid 4-class PMF summing to 1.0."""
    qm = pav_monotone_cumulative(q_raw)
    q1, q2, q3 = float(qm[0]), float(qm[1]), float(qm[2])
    pmf = np.asarray([q1, q2 - q1, q3 - q2, 1.0 - q3], dtype=np.float64)
    pmf = np.maximum(pmf, 0.0)
    total = float(np.sum(pmf))
    if total <= 0.0:
        return np.asarray([0.0, 0.0, 1.0, 0.0], dtype=np.float64)
    return pmf / total


def compute_priority_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    cost_matrix: np.ndarray = DEFAULT_ASYMMETRIC_COST_MATRIX,
) -> dict[str, Any]:
    yt = np.asarray(y_true, dtype=np.int32)
    yp = np.asarray(y_pred, dtype=np.int32)
    acc = float(accuracy_score(yt, yp))
    mf1 = float(f1_score(yt, yp, average="macro", zero_division=0))
    w1 = float(np.mean(np.abs(yt - yp) <= 1))
    qwk = float(cohen_kappa_score(yt, yp, weights="quadratic")) if len(set(yt.tolist()) | set(yp.tolist())) > 1 else 0.0
    p1_mask = yt == 0
    p1_rec = float(np.mean(yp[p1_mask] == 0)) if np.any(p1_mask) else 0.0
    under = float(np.mean(yp[p1_mask] >= 2)) if np.any(p1_mask) else 0.0
    exp_cost = float(np.mean(cost_matrix[yt, yp]))
    maj_cost = float(np.mean(cost_matrix[yt, PRIORITY_TO_IDX["P3"]]))
    cost_red_pct = ((maj_cost - exp_cost) / max(maj_cost, 1e-9)) * 100.0
    return {
        "exact_accuracy": round(acc, 6),
        "macro_f1": round(mf1, 6),
        "within_1_tier_accuracy": round(w1, 6),
        "qwk": round(qwk, 6),
        "p1_recall": round(p1_rec, 6),
        "critical_under_triage_rate": round(under, 6),
        "expected_sla_cost": round(exp_cost, 6),
        "majority_p3_cost": round(maj_cost, 6),
        "sla_cost_reduction_pct": round(cost_red_pct, 4),
    }


def _fast_objective_j(
    yt: np.ndarray,
    yp: np.ndarray,
    cost_matrix: np.ndarray,
) -> float:
    """Vectorized composite QWK + P1 Recall + Within1 + Exact - SLA Cost - UnderTriage penalty."""
    n = int(yt.size)
    cm = np.bincount(yt * 4 + yp, minlength=16).reshape(4, 4).astype(np.float64)
    exact = float(np.trace(cm) / n)
    w1 = float(np.mean(np.abs(yt - yp) <= 1))

    # Exact QWK
    w_mat = np.asarray(
        [[((i - j) ** 2) / 9.0 for j in range(4)] for i in range(4)],
        dtype=np.float64,
    )
    row_s = cm.sum(axis=1)
    col_s = cm.sum(axis=0)
    exp_m = np.outer(row_s, col_s) / max(n, 1)
    denom = float(np.sum(w_mat * exp_m))
    qwk = float(1.0 - np.sum(w_mat * cm) / denom) if denom > 0.0 else 0.0

    p1_n = max(1.0, float(row_s[0]))
    p1_rec = float(cm[0, 0] / p1_n)
    under = float((cm[0, 2] + cm[0, 3]) / p1_n)
    sla_cost = float(np.sum(cm * cost_matrix) / n)
    return (
        qwk
        + 0.35 * p1_rec
        + 0.25 * w1
        + 0.20 * exact
        - 0.15 * sla_cost
        - 2.5 * max(0.0, under - 0.03)
    )


def _split_subj_body(combined_text: str) -> tuple[str, str]:
    txt = str(combined_text)
    if "\n" in txt:
        s, b = txt.split("\n", 1)
        return s, b
    return txt, ""


@dataclass(frozen=True)
class PriorityResultV2:
    priority_level: str
    priority_score: float
    sla_target_minutes: int
    probabilities: dict[str, float]
    cumulative_q_pav: tuple[float, float, float]
    expected_cost: float
    hard_floor_applied: bool
    negation_suppressed: bool
    decision_reason: str
    continuous_severity: float = 3.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "priority_level": self.priority_level,
            "priority_score": round(float(self.priority_score), 5),
            "sla_target_minutes": int(self.sla_target_minutes),
            "probabilities": {k: round(float(v), 5) for k, v in self.probabilities.items()},
            "cumulative_q_pav": [round(float(x), 5) for x in self.cumulative_q_pav],
            "expected_cost": round(float(self.expected_cost), 4),
            "hard_floor_applied": bool(self.hard_floor_applied),
            "negation_suppressed": bool(self.negation_suppressed),
            "decision_reason": self.decision_reason,
            "continuous_severity": round(float(self.continuous_severity), 4),
        }


class OrdinalPriorityEngineV2:
    """ITIL Dual-Axis + 3-Head Ensemble (PAV Ordinal + 4-Class Discrim + Ridge) with OOF cutpoints."""

    def __init__(
        self,
        *,
        seed: int = DEFAULT_SEED,
        n_splits: int = 5,
        cost_matrix: np.ndarray = DEFAULT_ASYMMETRIC_COST_MATRIX,
    ) -> None:
        self.seed = int(seed)
        self.n_splits = int(n_splits)
        self.cost_matrix = np.asarray(cost_matrix, dtype=np.float64)

        self._v1_rule_engine: PriorityEngine = PriorityEngine(config_path=DEFAULT_PRIORITY_CONFIG_PATH)
        self.word_vec_: TfidfVectorizer | None = None
        self.char_vec_: TfidfVectorizer | None = None
        self.aux_scaler_: StandardScaler | None = None

        # Head 1: Frank & Hall PAV-Monotonic Ordinal (3 binary thresholds)
        self.ord_dense_clfs_: list[LogisticRegression] = []
        self.ord_lex_clfs_: list[LogisticRegression] = []
        # Head 2: Calibrated 4-class discriminative (Dense LR + Lexical Calibrated LinearSVC)
        self.mc_dense_clf_: LogisticRegression | None = None
        self.mc_lex_clf_: CalibratedClassifierCV | None = None
        # Head 3: Continuous severity Ridge regression predicting y in {1, 2, 3, 4}
        self.reg_dense_: Ridge | None = None
        self.reg_lex_: Ridge | None = None

        self.blend_weights_: tuple[float, float, float, float] = (0.25, 0.25, 0.25, 0.25)
        self.ordered_cutpoints_: tuple[float, float, float] = (1.65, 2.45, 3.35)
        self.tau_p1_: float = 0.35
        self.is_fitted_: bool = False

    def _build_aux_matrix(
        self,
        texts: Sequence[str],
        ling_matrix: np.ndarray,
        signals_list: Sequence[LinguisticSignals],
    ) -> np.ndarray:
        """Fuse 14 LinguisticSignals + 10 ITILAxes + 6 read-only v1 ITIL rule factors (30-D)."""
        n = len(texts)
        itil_mat = np.zeros((n, 10), dtype=np.float32)
        rule_mat = np.zeros((n, 6), dtype=np.float32)
        for i in range(n):
            txt = str(texts[i])
            axes = extract_itil_axes(txt, signals_list[i])
            itil_mat[i] = axes.to_vector()
            subj, body = _split_subj_body(txt)
            ra = self._v1_rule_engine.score_email(subj, body, mode="RULES_ONLY")
            fb = ra.factor_breakdown
            rule_mat[i] = np.asarray(
                [
                    float(fb.get("severity", 0.0)) / 40.0,
                    float(fb.get("blast_radius", 0.0)) / 25.0,
                    float(fb.get("critical_asset", 0.0)) / 20.0,
                    1.0 if ra.deescalation_active else 0.0,
                    float(ra.rule_subtotal) / 100.0,
                    1.0 if ra.hard_floor_applied is not None else 0.0,
                ],
                dtype=np.float32,
            )
        return np.hstack([np.asarray(ling_matrix, dtype=np.float32), itil_mat, rule_mat])

    def _apply_cutpoints_and_guards(
        self,
        s_cont: float,
        p_p1_combined: float,
        pmf_pav: np.ndarray,
        signals: LinguisticSignals,
    ) -> tuple[int, float, bool, bool, str]:
        """Map blended continuous severity + direct P1 trigger -> tier + safety floors."""
        t1, t2, t3 = self.ordered_cutpoints_
        if s_cont <= t1 or p_p1_combined >= self.tau_p1_:
            best_idx = 0
        elif s_cont <= t2:
            best_idx = 1
        elif s_cont <= t3:
            best_idx = 2
        else:
            best_idx = 3

        expected_costs = pmf_pav @ self.cost_matrix
        exp_cost = float(expected_costs[best_idx])

        negated = signals.negated_urgency_count > 0.0
        has_active_sec = signals.active_security_score > 0.0
        has_org_outage = signals.org_wide_blast_score > 0.0 and signals.active_outage_score > 0.0

        hard_floor = False
        neg_suppressed = False
        reason = "ITIL_3HEAD_ORDERED_CUTPOINT"

        if (has_active_sec or has_org_outage) and not negated:
            hard_floor = True
            if best_idx > 0:
                best_idx = 0
                exp_cost = float(expected_costs[0])
            reason = "HARD_FLOOR_ACTIVE_SECURITY" if has_active_sec else "HARD_FLOOR_ORG_WIDE_OUTAGE"
        elif negated and not has_active_sec and best_idx == 0 and float(pmf_pav[0]) < 0.70:
            best_idx = 2 if float(pmf_pav[2]) >= float(pmf_pav[1]) else 1
            exp_cost = float(expected_costs[best_idx])
            neg_suppressed = True
            reason = "NEGATION_SUPPRESSED_FALSE_P1"

        return best_idx, exp_cost, hard_floor, neg_suppressed, reason

    def _optimize_cutpoints_oof(
        self,
        y: np.ndarray,
        s_ord: np.ndarray,
        s_mc: np.ndarray,
        s_reg: np.ndarray,
        s_rule: np.ndarray,
        p_p1_comb: np.ndarray,
        signals_list: Sequence[LinguisticSignals],
    ) -> tuple[tuple[float, float, float, float], tuple[float, float, float], float]:
        """Grid 4-signal blend weights + multi-start Nelder-Mead ordered cutpoints (t1<t2<t3) strictly on train OOF."""
        neg_arr = np.asarray([s.negated_urgency_count > 0.0 for s in signals_list], dtype=bool)
        sec_arr = np.asarray([s.active_security_score > 0.0 for s in signals_list], dtype=bool)
        org_arr = np.asarray(
            [(s.org_wide_blast_score > 0.0 and s.active_outage_score > 0.0) for s in signals_list],
            dtype=bool,
        )
        floor_mask = (sec_arr | org_arr) & (~neg_arr)

        def _predict_vec(s_c: np.ndarray, t1: float, t2: float, t3: float, tp1: float) -> np.ndarray:
            yp = np.where((s_c <= t1) | (p_p1_comb >= tp1), 0, np.where(s_c <= t2, 1, np.where(s_c <= t3, 2, 3)))
            yp = np.where(floor_mask, 0, yp)
            yp = np.where(neg_arr & (~sec_arr) & (yp == 0) & (p_p1_comb < 0.70), 2, yp)
            return yp.astype(np.int32)

        # Coarse 4-component blend search: (ordinal_pav, multiclass, ridge, itil_rule_prior)
        weight_cands = [
            (0.35, 0.25, 0.40, 0.00),
            (0.25, 0.20, 0.35, 0.20),
            (0.20, 0.15, 0.30, 0.35),
            (0.25, 0.15, 0.25, 0.35),
            (0.20, 0.10, 0.20, 0.50),
            (0.15, 0.15, 0.25, 0.45),
            (0.30, 0.10, 0.20, 0.40),
            (0.15, 0.10, 0.20, 0.55),
        ]
        best_w = (0.20, 0.15, 0.30, 0.35)
        best_j = -1e9
        for w1, w2, w3, w4 in weight_cands:
            sc = w1 * s_ord + w2 * s_mc + w3 * s_reg + w4 * s_rule
            t1_0 = float(np.quantile(sc, 0.16))
            t2_0 = float(np.quantile(sc, 0.38))
            t3_0 = float(np.quantile(sc, 0.90))
            yp = _predict_vec(sc, t1_0, t2_0, t3_0, 0.36)
            j_val = _fast_objective_j(y, yp, self.cost_matrix)
            if j_val > best_j:
                best_j = j_val
                best_w = (w1, w2, w3, w4)

        s_blend = best_w[0] * s_ord + best_w[1] * s_mc + best_w[2] * s_reg + best_w[3] * s_rule
        # Anchor t3 strictly within real data support so P4 never collapses to 0!
        t3_lo = float(np.quantile(s_blend, 0.72))
        t3_hi = float(np.quantile(s_blend, 0.95))
        min_p4_cnt = max(5, int(0.03 * len(y)))

        def _loss(params: np.ndarray) -> float:
            t1, t2, t3, tp1 = float(params[0]), float(params[1]), float(params[2]), float(params[3])
            if not (1.05 < t1 < t2 < t3 < 3.95 and t3_lo <= t3 <= t3_hi and 0.22 <= tp1 <= 0.72):
                return 1e6
            if (t2 - t1) < 0.20 or (t3 - t2) < 0.20:
                return 1e6
            yp = _predict_vec(s_blend, t1, t2, t3, tp1)
            p4_cnt = int(np.sum(yp == 3))
            p4_pen = 1.5 if p4_cnt < min_p4_cnt else 0.0
            return -_fast_objective_j(y, yp, self.cost_matrix) + p4_pen

        rng = np.random.default_rng(self.seed)
        q1 = float(np.clip(np.quantile(s_blend, 0.16), 1.15, max(1.25, t3_lo - 0.50)))
        q2 = float(np.clip(np.quantile(s_blend, 0.40), q1 + 0.25, max(q1 + 0.30, t3_lo - 0.25)))
        q3 = float(np.clip(np.quantile(s_blend, 0.90), t3_lo, t3_hi))
        starts = [
            np.asarray([q1, q2, q3, 0.36]),
            np.asarray([q1, q2, 0.5 * (t3_lo + t3_hi), 0.32]),
            np.asarray([max(1.10, q1 - 0.15), q2, min(t3_hi, q3), 0.42]),
            np.asarray([min(q2 - 0.25, q1 + 0.15), q2, max(t3_lo, q3 - 0.10), 0.48]),
        ]
        for _ in range(4):
            t3_s = float(rng.uniform(t3_lo, t3_hi))
            t2_s = float(rng.uniform(max(1.40, t3_s - 0.90), max(1.45, t3_s - 0.25)))
            t1_s = float(rng.uniform(1.10, max(1.15, t2_s - 0.25)))
            starts.append(np.asarray([t1_s, t2_s, t3_s, float(rng.uniform(0.28, 0.55))]))

        best_res_val = 1e9
        best_cuts = (round(q1, 4), round(q2, 4), round(q3, 4))
        best_tp1 = 0.36
        for x0 in starts:
            opt = minimize(_loss, x0, method="Nelder-Mead", options={"maxiter": 350, "xatol": 1e-3})
            if opt.fun < best_res_val:
                t1, t2, t3, tp1 = float(opt.x[0]), float(opt.x[1]), float(opt.x[2]), float(opt.x[3])
                if 1.05 < t1 < t2 < t3 < 3.95 and t3_lo <= t3 <= t3_hi:
                    best_res_val = float(opt.fun)
                    best_cuts = (round(t1, 4), round(t2, 4), round(t3, 4))
                    best_tp1 = round(float(np.clip(tp1, 0.22, 0.72)), 4)

        return best_w, best_cuts, best_tp1

    def fit_oof(
        self,
        texts: Sequence[str],
        embeddings: np.ndarray,
        ling_matrix: np.ndarray,
        signals_list: Sequence[LinguisticSignals],
        y_priority: np.ndarray,
    ) -> dict[str, Any]:
        """Fit all 3 heads, blend weights, ordered cutpoints & tau_p1 strictly via 5-fold Stratified OOF."""
        txts = [str(t) for t in texts]
        emb = np.asarray(embeddings, dtype=np.float32)
        aux = self._build_aux_matrix(txts, ling_matrix, signals_list)
        y = np.asarray(y_priority, dtype=np.int32)
        y_cont = (y + 1).astype(np.float64)  # {1.0, 2.0, 3.0, 4.0}
        n = len(y)

        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.seed)
        oof_q_dense = np.zeros((n, 3), dtype=np.float64)
        oof_q_lex = np.zeros((n, 3), dtype=np.float64)
        oof_mc_dense = np.zeros((n, 4), dtype=np.float64)
        oof_mc_lex = np.zeros((n, 4), dtype=np.float64)
        oof_reg_dense = np.zeros(n, dtype=np.float64)
        oof_reg_lex = np.zeros(n, dtype=np.float64)

        for tr_idx, va_idx in skf.split(np.zeros(n), y):
            wvec = TfidfVectorizer(ngram_range=(1, 2), max_features=8000, sublinear_tf=True, min_df=2)
            cvec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=10000, sublinear_tf=True, min_df=2)
            asc = StandardScaler()

            tr_txt = [txts[i] for i in tr_idx]
            va_txt = [txts[i] for i in va_idx]
            Xlex_tr = hstack([wvec.fit_transform(tr_txt), cvec.fit_transform(tr_txt)]).tocsr()
            Xlex_va = hstack([wvec.transform(va_txt), cvec.transform(va_txt)]).tocsr()
            Xaux_tr = asc.fit_transform(aux[tr_idx])
            Xaux_va = asc.transform(aux[va_idx])

            Xd_tr = np.hstack([emb[tr_idx], Xaux_tr * 0.30])
            Xd_va = np.hstack([emb[va_idx], Xaux_va * 0.30])
            Xl_tr = hstack([Xlex_tr, csr_matrix(Xaux_tr * 0.30)]).tocsr()
            Xl_va = hstack([Xlex_va, csr_matrix(Xaux_va * 0.30)]).tocsr()

            # Head 1: Frank & Hall ordinal cumulative classifiers (unweighted for true calibration!)
            for k in range(3):
                yk_tr = (y[tr_idx] <= k).astype(np.int32)
                dc = LogisticRegression(C=0.6, max_iter=1000, random_state=self.seed)
                lc = LogisticRegression(C=0.6, max_iter=1000, random_state=self.seed)
                dc.fit(Xd_tr, yk_tr)
                lc.fit(Xl_tr, yk_tr)
                oof_q_dense[va_idx, k] = dc.predict_proba(Xd_va)[:, 1]
                oof_q_lex[va_idx, k] = lc.predict_proba(Xl_va)[:, 1]

            # Head 2: Calibrated 4-class discriminative classifiers
            mcd = LogisticRegression(C=0.6, max_iter=1000, random_state=self.seed)
            mcl = CalibratedClassifierCV(
                estimator=LinearSVC(C=0.35, random_state=self.seed, max_iter=3000),
                cv=3,
                method="sigmoid",
            )
            mcd.fit(Xd_tr, y[tr_idx])
            mcl.fit(Xl_tr, y[tr_idx])
            oof_mc_dense[va_idx] = mcd.predict_proba(Xd_va)
            oof_mc_lex[va_idx] = mcl.predict_proba(Xl_va)

            # Head 3: Continuous severity Ridge regressors (aligned with QWK squared error!)
            rd = Ridge(alpha=15.0)
            rl = Ridge(alpha=15.0)
            rd.fit(Xd_tr, y_cont[tr_idx])
            rl.fit(Xl_tr, y_cont[tr_idx])
            oof_reg_dense[va_idx] = np.clip(rd.predict(Xd_va), 1.0, 4.0)
            oof_reg_lex[va_idx] = np.clip(rl.predict(Xl_va), 1.0, 4.0)

        # Combine dense & lexical views within each head
        oof_q = 0.50 * oof_q_dense + 0.50 * oof_q_lex
        oof_pmf_ord = np.vstack([cumulative_to_pmf(oof_q[i]) for i in range(n)])
        oof_s_ord = oof_pmf_ord @ _TIER_VALUES

        oof_pmf_mc = 0.50 * oof_mc_dense + 0.50 * oof_mc_lex
        oof_s_mc = oof_pmf_mc @ _TIER_VALUES

        oof_s_reg = np.clip(0.50 * oof_reg_dense + 0.50 * oof_reg_lex, 1.0, 4.0)
        # Continuous ITIL rule prior mapped from rule_subtotal (aux[:, -2] in [0, 1]) -> [4.0, 1.0]
        s_rule = np.clip(4.0 - 3.0 * aux[:, -2].astype(np.float64), 1.0, 4.0)
        oof_p_p1_comb = 0.50 * oof_pmf_ord[:, 0] + 0.50 * oof_pmf_mc[:, 0]

        best_w, best_cuts, best_tp1 = self._optimize_cutpoints_oof(
            y, oof_s_ord, oof_s_mc, oof_s_reg, s_rule, oof_p_p1_comb, signals_list
        )
        self.blend_weights_ = best_w
        self.ordered_cutpoints_ = best_cuts
        self.tau_p1_ = best_tp1

        oof_s_blend = best_w[0] * oof_s_ord + best_w[1] * oof_s_mc + best_w[2] * oof_s_reg + best_w[3] * s_rule
        oof_preds = np.empty(n, dtype=np.int32)
        for i in range(n):
            pidx, _, _, _, _ = self._apply_cutpoints_and_guards(
                float(oof_s_blend[i]), float(oof_p_p1_comb[i]), oof_pmf_ord[i], signals_list[i]
            )
            oof_preds[i] = pidx
        oof_metrics = compute_priority_metrics(y, oof_preds, self.cost_matrix)

        # Fit final production 3-head ensemble on full train.csv
        wvec = TfidfVectorizer(ngram_range=(1, 2), max_features=8000, sublinear_tf=True, min_df=2)
        cvec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=10000, sublinear_tf=True, min_df=2)
        asc = StandardScaler()
        Xlex_full = hstack([wvec.fit_transform(txts), cvec.fit_transform(txts)]).tocsr()
        Xaux_full = asc.fit_transform(aux)
        Xd_full = np.hstack([emb, Xaux_full * 0.30])
        Xl_full = hstack([Xlex_full, csr_matrix(Xaux_full * 0.30)]).tocsr()

        ord_d: list[LogisticRegression] = []
        ord_l: list[LogisticRegression] = []
        for k in range(3):
            yk = (y <= k).astype(np.int32)
            dc = LogisticRegression(C=0.6, max_iter=1000, random_state=self.seed).fit(Xd_full, yk)
            lc = LogisticRegression(C=0.6, max_iter=1000, random_state=self.seed).fit(Xl_full, yk)
            ord_d.append(dc)
            ord_l.append(lc)

        mc_d = LogisticRegression(C=0.6, max_iter=1000, random_state=self.seed).fit(Xd_full, y)
        mc_l = CalibratedClassifierCV(
            estimator=LinearSVC(C=0.35, random_state=self.seed, max_iter=3000),
            cv=3,
            method="sigmoid",
        ).fit(Xl_full, y)
        reg_d = Ridge(alpha=15.0).fit(Xd_full, y_cont)
        reg_l = Ridge(alpha=15.0).fit(Xl_full, y_cont)

        self.word_vec_ = wvec
        self.char_vec_ = cvec
        self.aux_scaler_ = asc
        self.ord_dense_clfs_ = ord_d
        self.ord_lex_clfs_ = ord_l
        self.mc_dense_clf_ = mc_d
        self.mc_lex_clf_ = mc_l
        self.reg_dense_ = reg_d
        self.reg_lex_ = reg_l
        self.is_fitted_ = True

        return {
            "blend_weights": {"ordinal_pav": best_w[0], "multiclass": best_w[1], "ridge": best_w[2], "itil_rule": best_w[3]},
            "ordered_cutpoints": list(best_cuts),
            "tau_p1": best_tp1,
            "oof_metrics": oof_metrics,
            "oof_preds": oof_preds,
            "oof_pred_dist": {lvl: int(np.sum(oof_preds == j)) for j, lvl in enumerate(PRIORITY_LEVELS)},
        }

    def predict_batch(
        self,
        texts: Sequence[str],
        embeddings: np.ndarray,
        ling_matrix: np.ndarray,
        signals_list: Sequence[LinguisticSignals],
    ) -> list[PriorityResultV2]:
        if not self.is_fitted_:
            raise RuntimeError("OrdinalPriorityEngineV2 must be fitted before predict_batch().")
        assert self.word_vec_ is not None and self.char_vec_ is not None and self.aux_scaler_ is not None
        assert self.mc_dense_clf_ is not None and self.mc_lex_clf_ is not None
        assert self.reg_dense_ is not None and self.reg_lex_ is not None

        txts = [str(t) for t in texts]
        emb = np.asarray(embeddings, dtype=np.float32)
        if emb.ndim == 1:
            emb = emb.reshape(1, -1)
        ling = np.asarray(ling_matrix, dtype=np.float32)
        if ling.ndim == 1:
            ling = ling.reshape(1, -1)
        aux = self._build_aux_matrix(txts, ling, signals_list)
        Xlex = hstack([self.word_vec_.transform(txts), self.char_vec_.transform(txts)]).tocsr()
        Xaux = self.aux_scaler_.transform(aux)
        Xd = np.hstack([emb, Xaux * 0.30])
        Xl = hstack([Xlex, csr_matrix(Xaux * 0.30)]).tocsr()

        n = len(txts)
        q_mat = np.zeros((n, 3), dtype=np.float64)
        for k in range(3):
            qd = self.ord_dense_clfs_[k].predict_proba(Xd)[:, 1]
            ql = self.ord_lex_clfs_[k].predict_proba(Xl)[:, 1]
            q_mat[:, k] = 0.50 * qd + 0.50 * ql

        pmf_mc = 0.50 * self.mc_dense_clf_.predict_proba(Xd) + 0.50 * self.mc_lex_clf_.predict_proba(Xl)
        s_mc = pmf_mc @ _TIER_VALUES
        s_reg = np.clip(0.50 * self.reg_dense_.predict(Xd) + 0.50 * self.reg_lex_.predict(Xl), 1.0, 4.0)

        w1, w2, w3, w4 = self.blend_weights_
        s_rule = np.clip(4.0 - 3.0 * aux[:, -2].astype(np.float64), 1.0, 4.0)
        results: list[PriorityResultV2] = []
        for i in range(n):
            qm = pav_monotone_cumulative(q_mat[i])
            pmf_ord = cumulative_to_pmf(qm)
            s_ord = float(pmf_ord @ _TIER_VALUES)
            s_cont = float(np.clip(w1 * s_ord + w2 * s_mc[i] + w3 * s_reg[i] + w4 * s_rule[i], 1.0, 4.0))
            p_p1_comb = float(0.50 * pmf_ord[0] + 0.50 * pmf_mc[i, 0])

            best_idx, exp_cost, hard_floor, neg_supp, reason = self._apply_cutpoints_and_guards(
                s_cont, p_p1_comb, pmf_ord, signals_list[i]
            )
            level = PRIORITY_LEVELS[best_idx]
            score = float(np.clip((4.0 - s_cont) / 3.0, 0.0, 1.0))
            if hard_floor:
                score = max(score, 0.90)
            results.append(
                PriorityResultV2(
                    priority_level=level,
                    priority_score=score,
                    sla_target_minutes=SLA_MINUTES_BY_PRIORITY[level],
                    probabilities={lvl: float(pmf_ord[j]) for j, lvl in enumerate(PRIORITY_LEVELS)},
                    cumulative_q_pav=(float(qm[0]), float(qm[1]), float(qm[2])),
                    expected_cost=exp_cost,
                    hard_floor_applied=hard_floor,
                    negation_suppressed=neg_supp,
                    decision_reason=reason,
                    continuous_severity=s_cont,
                )
            )
        return results

    def predict_one(
        self,
        combined_text: str,
        embedding: np.ndarray,
        signals: LinguisticSignals,
    ) -> PriorityResultV2:
        return self.predict_batch(
            [combined_text],
            embedding.reshape(1, -1),
            signals.to_vector().reshape(1, -1),
            [signals],
        )[0]

    def save(self, path: Path | str) -> None:
        joblib.dump(self, Path(path), compress=3)

    @staticmethod
    def load(path: Path | str) -> OrdinalPriorityEngineV2:
        obj = joblib.load(Path(path))
        if not isinstance(obj, OrdinalPriorityEngineV2):
            raise TypeError(f"Expected OrdinalPriorityEngineV2 artifact, got {type(obj).__name__}")
        return obj
