"""v5.1 Phase 3 — Deterministic 5-Fold Train-OOF Mondrian-RAPS Calibration (Zero Leakage).

Strictly uses data/train_v3_6dept_real.jsonl (N=6,637, SEED=42) on ONNX INT8 CPU backend.
NEVER touches data/locked_test_v3_6dept.jsonl!

Fits:
  1. Temperature scalar T* minimizing Train-OOF NLL on softmax(CRS / T*)
  2. C1: Marginal-APS global quantiles (eps in {0.10, 0.05, 0.02})
  3. C2: Mondrian-LAC per-class finite-sample quantiles
  4. C3: Mondrian-RAPS (Angelopoulos et al., ICLR 2021) with inner-split tuned (lambda_reg, k_reg)

Saves frozen artifact + SHA-256 provenance to:
  results/models/v5_onnx/mondrian_raps_oof.json
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.sparse import csr_matrix, hstack
from scipy.special import softmax
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.ml_v3.engine import DEPTS_V3, _SOFT_RULES  # noqa: E402
from api.ml_v3.onnx_embedder import DEFAULT_ONNX_DIR, OnnxMiniLMEmbedder  # noqa: E402

SEED = 42
TRAIN_JSONL = ROOT / "data" / "train_v3_6dept_real.jsonl"
MODELS_V3 = ROOT / "results" / "models" / "v3_6dept"
OUT_JSON = ROOT / "results" / "models" / "v5_onnx" / "mondrian_raps_oof.json"
EPSILONS = (0.10, 0.05, 0.02)
ALPHA, BETA, GAMMA = 0.60, 0.28, 0.12


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def finite_sample_quantile(scores: np.ndarray, eps: float) -> float:
    s = np.sort(np.asarray(scores, dtype=np.float64))
    n = len(s)
    if n == 0:
        return 1.0
    level = min(1.0, math.ceil((n + 1) * (1.0 - eps)) / float(n))
    idx = min(n - 1, max(0, math.ceil(level * n) - 1))
    return float(s[idx])


def aps_scores_matrix(probs: np.ndarray) -> np.ndarray:
    """Cumulative probability score S_APS(x, c) = sum_{d: p(d)>=p(c)} p(d)."""
    n, k = probs.shape
    out = np.zeros((n, k), dtype=np.float64)
    order = np.argsort(-probs, axis=1)
    sorted_p = np.take_along_axis(probs, order, axis=1)
    csum = np.cumsum(sorted_p, axis=1)
    # Assign back to original class positions
    for r in range(n):
        out[r, order[r]] = csum[r]
    return out


def raps_scores_matrix(probs: np.ndarray, lam_reg: float, k_reg: int) -> np.ndarray:
    """S_RAPS(x, c) = S_APS(x, c) + lam_reg * max(0, rank(c|x) - k_reg)."""
    n, k = probs.shape
    order = np.argsort(-probs, axis=1)
    sorted_p = np.take_along_axis(probs, order, axis=1)
    csum = np.cumsum(sorted_p, axis=1)
    ranks = np.arange(1, k + 1, dtype=np.float64)
    pen = float(lam_reg) * np.maximum(0.0, ranks - float(k_reg))
    tot = csum + pen[None, :]
    out = np.zeros((n, k), dtype=np.float64)
    for r in range(n):
        out[r, order[r]] = tot[r]
    return out


def _compute_soft_rules_matrix(texts: list[str]) -> np.ndarray:
    out = np.zeros((len(texts), len(DEPTS_V3)), dtype=np.float64)
    for i, txt in enumerate(texts):
        low = txt.lower()
        sc = np.array([float(sum(1.0 for kw in _SOFT_RULES[d] if kw in low)) for d in DEPTS_V3], dtype=np.float64)
        rs = float(sc.sum())
        out[i] = (sc / rs) if rs > 0 else (1.0 / len(DEPTS_V3))
    return out


def main() -> int:
    t0 = time.perf_counter()
    print("=" * 80, flush=True)
    print("v5.1 PHASE 3 — 5-FOLD TRAIN-OOF MONDRIAN-RAPS CALIBRATION (ZERO LEAKAGE)", flush=True)
    print("=" * 80, flush=True)

    train_sha = sha256_file(TRAIN_JSONL)
    rows = [json.loads(l) for l in TRAIN_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    dept_to_i = {d: i for i, d in enumerate(DEPTS_V3)}
    texts = [str(r["text"]) for r in rows]
    y = np.array([dept_to_i[str(r["department"])] for r in rows], dtype=np.int64)
    print(f"Loaded N={len(texts)} Train rows (SHA256={train_sha[:12]}...)", flush=True)

    meta = json.loads((MODELS_V3 / "model_meta.json").read_text(encoding="utf-8"))
    dense_scale = float(meta.get("dense_scale", 1.70))
    sparse_scale = float(meta.get("sparse_scale", 0.65))
    tfidf_union = joblib.load(MODELS_V3 / "tfidf_union.joblib")
    base_clf = joblib.load(MODELS_V3 / "dept_clf.joblib")
    dept_centroids = np.asarray(np.load(MODELS_V3 / "dept_centroids.npy"), dtype=np.float32)

    print("Encoding Train corpus in batched ONNX INT8 (zero torch)...", flush=True)
    embedder = OnnxMiniLMEmbedder(model_dir=DEFAULT_ONNX_DIR, verify_hash=True)
    emb = np.asarray(embedder.encode(texts, batch_size=64), dtype=np.float32)
    emb = emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8, None)
    print(f"  ONNX encode done in {time.perf_counter() - t0:.1f}s | shape={emb.shape}", flush=True)

    # Precompute static S(d) (class-unsupervised fold-safe: compute fold centroids cleanly!) & R(d)
    r_mat = _compute_soft_rules_matrix(texts)
    x_tf = tfidf_union.transform(texts)
    x_all = hstack([csr_matrix(emb * dense_scale), x_tf * sparse_scale]).tocsr()

    # 5-fold stratified leak-free OOF CRS matrix
    print("Computing 5-fold stratified OOF raw CRS(d)...", flush=True)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_crs = np.zeros((len(texts), len(DEPTS_V3)), dtype=np.float64)
    for fold, (tr_idx, va_idx) in enumerate(skf.split(emb, y), start=1):
        clf_f = clone(base_clf)
        clf_f.fit(x_all[tr_idx], y[tr_idx])
        p_va = clf_f.predict_proba(x_all[va_idx]).astype(np.float64)
        p_va = p_va / np.maximum(p_va.sum(axis=1, keepdims=True), 1e-12)
        # Fold-safe class centroids (zero leakage!)
        c_fold = np.zeros((len(DEPTS_V3), emb.shape[1]), dtype=np.float32)
        for ci in range(len(DEPTS_V3)):
            mask = y[tr_idx] == ci
            mv = emb[tr_idx][mask].mean(axis=0)
            c_fold[ci] = mv / max(1e-8, float(np.linalg.norm(mv)))
        s_va = softmax((emb[va_idx] @ c_fold.T) / 0.14, axis=1)
        crs_va = ALPHA * p_va + BETA * s_va + GAMMA * r_mat[va_idx]
        oof_crs[va_idx] = crs_va / np.maximum(crs_va.sum(axis=1, keepdims=True), 1e-12)
        print(f"  Fold {fold}/5 complete ({time.perf_counter() - t0:.1f}s)", flush=True)

    # Fit 1-parameter temperature T* minimizing Train-OOF NLL
    def _nll(temp: float) -> float:
        probs = softmax(oof_crs / temp, axis=1)
        p_true = np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)
        return float(-np.mean(np.log(p_true)))

    opt = minimize_scalar(_nll, bounds=(0.04, 1.50), method="bounded")
    t_star = float(opt.x)
    p_cal = softmax(oof_crs / t_star, axis=1)
    oof_acc = float(np.mean(np.argmax(p_cal, axis=1) == y))
    print(f"Fitted T*={t_star:.5f} | Train-OOF NLL={opt.fun:.4f} | OOF Top-1 Acc={oof_acc:.4f}", flush=True)

    # Compute quantiles across eps in {0.10, 0.05, 0.02}
    aps_mat = aps_scores_matrix(p_cal)
    aps_true = aps_mat[np.arange(len(y)), y]
    lac_true = 1.0 - p_cal[np.arange(len(y)), y]

    marginal_aps_q: dict[str, float] = {}
    mondrian_lac_q: dict[str, dict[str, float]] = {}
    for eps in EPSILONS:
        ek = f"{eps:.2f}"
        marginal_aps_q[ek] = round(finite_sample_quantile(aps_true, eps), 6)
        mondrian_lac_q[ek] = {
            DEPTS_V3[ci]: round(finite_sample_quantile(lac_true[y == ci], eps), 6)
            for ci in range(len(DEPTS_V3))
        }

    # Tune RAPS (lambda_reg, k_reg) on inner 50/50 stratified Train-OOF split to minimize avg set size
    # while keeping worst-class coverage >= 0.95 (for eps=0.05)
    inner_skf = StratifiedKFold(n_splits=2, shuffle=True, random_state=SEED)
    i_cal, i_val = next(inner_skf.split(p_cal, y))
    best_raps = (0.0, 1)
    best_size = 1e9
    best_wc = -1.0
    for lam in (0.0, 0.01, 0.05, 0.10, 0.20):
        for k_reg in (1, 2):
            rmat = raps_scores_matrix(p_cal, lam, k_reg)
            qc = {
                ci: finite_sample_quantile(rmat[i_cal][y[i_cal] == ci, ci], 0.05)
                for ci in range(len(DEPTS_V3))
            }
            sets = rmat[i_val] <= np.array([qc[ci] for ci in range(len(DEPTS_V3))])[None, :]
            avg_sz = float(np.mean(np.sum(sets, axis=1)))
            wc = min(
                float(np.mean(sets[y[i_val] == ci, ci]))
                for ci in range(len(DEPTS_V3))
            )
            if wc >= 0.945 and avg_sz < best_size:
                best_size = avg_sz
                best_wc = wc
                best_raps = (lam, k_reg)
            elif best_size > 1e8 and wc > best_wc:
                best_wc = wc
                best_raps = (lam, k_reg)

    raps_lam, raps_k = best_raps
    raps_mat = raps_scores_matrix(p_cal, raps_lam, raps_k)
    mondrian_raps_q: dict[str, dict[str, float]] = {}
    for eps in EPSILONS:
        ek = f"{eps:.2f}"
        mondrian_raps_q[ek] = {
            DEPTS_V3[ci]: round(finite_sample_quantile(raps_mat[y == ci, ci], eps), 6)
            for ci in range(len(DEPTS_V3))
        }

    # Pick active_method = highest-efficiency Mondrian variant on Train-OOF at eps=0.05
    lac_sets = (1.0 - p_cal) <= np.array([mondrian_lac_q["0.05"][d] for d in DEPTS_V3])[None, :]
    raps_sets = raps_mat <= np.array([mondrian_raps_q["0.05"][d] for d in DEPTS_V3])[None, :]
    lac_sz = float(np.mean(np.sum(lac_sets, axis=1)))
    raps_sz = float(np.mean(np.sum(raps_sets, axis=1)))
    active_method = "MONDRIAN_RAPS" if raps_sz <= lac_sz else "MONDRIAN_LAC"

    torch_loaded = ("torch" in sys.modules) or ("sentence_transformers" in sys.modules)
    out = {
        "schema_version": "v5.1-mondrian-raps-oof",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "train_jsonl": str(TRAIN_JSONL.relative_to(ROOT)).replace("\\", "/"),
        "train_sha256": train_sha,
        "n_train": len(texts),
        "locked_test_touched": False,
        "torch_loaded": torch_loaded,
        "depts_order": list(DEPTS_V3),
        "crs_weights": {"alpha": ALPHA, "beta": BETA, "gamma": GAMMA},
        "T_star": round(t_star, 6),
        "train_oof_nll": round(float(opt.fun), 5),
        "train_oof_acc": round(oof_acc, 5),
        "raps_lambda": float(raps_lam),
        "raps_k_reg": int(raps_k),
        "per_class_n": {DEPTS_V3[ci]: int(np.sum(y == ci)) for ci in range(len(DEPTS_V3))},
        "marginal_aps_quantiles": marginal_aps_q,
        "mondrian_lac_quantiles": mondrian_lac_q,
        "mondrian_raps_quantiles": mondrian_raps_q,
        "train_oof_avg_set_size_05": {"MONDRIAN_LAC": round(lac_sz, 4), "MONDRIAN_RAPS": round(raps_sz, 4)},
        "active_method": active_method,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"ACTIVE={active_method} | RAPS(lam={raps_lam}, k={raps_k}) | LAC_sz={lac_sz:.4f} vs RAPS_sz={raps_sz:.4f}", flush=True)
    print(f"Mondrian-RAPS q(0.05) = {mondrian_raps_q['0.05']}", flush=True)
    print(f"Saved -> {OUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
