"""v5.1 Phase 4 — Frozen Train-Only 2D Semantic Manifold Calibration (Zero Leakage).

Strictly uses data/train_v3_6dept_real.jsonl (N=6,637, SEED=42) + fixed 35 sub-cluster centroids.
Compares 3 deterministic O(L) out-of-sample 2D projectors on a 20% Train validation split:
  - P0: Linear-PCA-2D
  - P1: PSD-Safe Nystrom-Cosine-Landmark-MDS (exact angular distance arccos/pi, asserts lambda_2 > 1e-8)
  - P2: RBF-KernelPCA-Landmarks (median-heuristic gamma)

Applies anti-crushing radial log-compression (never hard wall-stacks OOD dots!).
Saves:
  - results/models/v5_onnx/cluster_map_projector.npz
  - results/models/v5_onnx/cluster_map_manifest.json (with SHA-256 integrity hash)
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
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.decomposition import KernelPCA, PCA
from sklearn.manifold import trustworthiness
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.ml_v3.engine import DEPTS_V3  # noqa: E402
from api.ml_v3.onnx_embedder import DEFAULT_ONNX_DIR, OnnxMiniLMEmbedder  # noqa: E402

SEED = 42
TRAIN_JSONL = ROOT / "data" / "train_v3_6dept_real.jsonl"
MODELS_V3 = ROOT / "results" / "models" / "v3_6dept"
OUT_NPZ = ROOT / "results" / "models" / "v5_onnx" / "cluster_map_projector.npz"
OUT_MANIFEST = ROOT / "results" / "models" / "v5_onnx" / "cluster_map_manifest.json"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def angular_dist_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    cos = np.clip(a @ b.T, -1.0, 1.0)
    return np.arccos(cos) / np.pi


def continuity_score(x_hi: np.ndarray, x_lo: np.ndarray, n_neighbors: int = 10) -> float:
    """Exact Venna-Kaski Continuity C(k) matching trustworthiness symmetry."""
    n = x_hi.shape[0]
    k = min(n_neighbors, n - 2)
    d_hi = squareform(pdist(x_hi, metric="cosine"))
    d_lo = squareform(pdist(x_lo, metric="euclidean"))
    np.fill_diagonal(d_hi, np.inf)
    np.fill_diagonal(d_lo, np.inf)
    rank_lo = np.argsort(np.argsort(d_lo, axis=1), axis=1) + 1
    nn_hi = np.argsort(d_hi, axis=1)[:, :k]
    miss_sum = 0.0
    for i in range(n):
        nn_lo_set = set(np.argsort(d_lo[i])[:k].tolist())
        for j in nn_hi[i]:
            if int(j) not in nn_lo_set:
                miss_sum += float(rank_lo[i, j] - k)
    denom = float(n * k * (2 * n - 3 * k - 1))
    return float(1.0 - (2.0 / max(denom, 1.0)) * miss_sum)


def radial_log_compress(z: np.ndarray, center: np.ndarray, r98: float) -> np.ndarray:
    v = z - center[None, :]
    r = np.linalg.norm(v, axis=1, keepdims=True)
    scale = 0.18 * max(float(r98), 1e-6)
    r_new = np.where(
        r > r98,
        r98 + scale * np.log1p(np.maximum(0.0, r - r98) / scale),
        r,
    )
    fac = np.where(r > 1e-12, r_new / np.maximum(r, 1e-12), 1.0)
    zc = center[None, :] + v * fac
    span = 1.45 * max(float(r98), 1e-6)
    lo = center - span
    xy = 0.04 + 0.92 * ((zc - lo[None, :]) / (2.0 * span))
    return np.clip(xy, 0.02, 0.98)


def eval_2d(emb_val: np.ndarray, z_raw: np.ndarray) -> dict[str, float]:
    # Subsample deterministically to 400 pts for fast exact T(10)/C(10)/Shepard
    n = min(400, len(emb_val))
    rng = np.random.RandomState(SEED)
    idx = rng.choice(len(emb_val), size=n, replace=False) if len(emb_val) > n else np.arange(len(emb_val))
    eh = emb_val[idx]
    zl = z_raw[idx]
    t10 = float(trustworthiness(eh, zl, n_neighbors=10, metric="cosine"))
    c10 = continuity_score(eh, zl, n_neighbors=10)
    dh = pdist(eh, metric="cosine")
    dl = pdist(zl, metric="euclidean")
    rho = float(spearmanr(dh, dl).statistic)
    if math.isnan(rho):
        rho = 0.0
    score = 0.45 * t10 + 0.35 * c10 + 0.20 * rho
    return {"T10": round(t10, 4), "C10": round(c10, 4), "shepard_rho": round(rho, 4), "score": round(score, 4)}


def main() -> int:
    t0 = time.perf_counter()
    print("=" * 80, flush=True)
    print("v5.1 PHASE 4 — FROZEN 2D MANIFOLD CALIBRATION (P0 vs P1 vs P2)", flush=True)
    print("=" * 80, flush=True)

    train_sha = sha256_file(TRAIN_JSONL)
    rows = [json.loads(l) for l in TRAIN_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    dept_to_i = {d: i for i, d in enumerate(DEPTS_V3)}
    texts = [str(r["text"]) for r in rows]
    y = np.array([dept_to_i[str(r["department"])] for r in rows], dtype=np.int64)

    embedder = OnnxMiniLMEmbedder(model_dir=DEFAULT_ONNX_DIR, verify_hash=True)
    emb = np.asarray(embedder.encode(texts, batch_size=64), dtype=np.float32)
    emb = emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8, None)

    e_fit, e_val, y_fit, y_val = train_test_split(emb, y, test_size=0.20, stratify=y, random_state=SEED)
    print(f"Encoded N={len(emb)} Train rows (fit={len(e_fit)}, val={len(e_val)}) in {time.perf_counter()-t0:.1f}s", flush=True)

    # Load fixed 35 subcluster centroids
    sub_dict = joblib.load(MODELS_V3 / "subclusters.joblib")
    sub_cents_list = [np.asarray(sub_dict[d]["centroids"], dtype=np.float32) for d in DEPTS_V3]
    sub_cents = np.vstack(sub_cents_list)
    sub_cents = sub_cents / np.clip(np.linalg.norm(sub_cents, axis=1, keepdims=True), 1e-8, None)

    # Select L=96 stratified K-Means++ landmarks (16 per dept) + 35 fixed sub-cluster centroids = 131 landmarks
    lm_parts = []
    for ci in range(len(DEPTS_V3)):
        km = KMeans(n_clusters=16, init="k-means++", n_init=10, random_state=SEED)
        km.fit(e_fit[y_fit == ci])
        c = km.cluster_centers_.astype(np.float32)
        c = c / np.clip(np.linalg.norm(c, axis=1, keepdims=True), 1e-8, None)
        lm_parts.append(c)
    landmarks = np.vstack(lm_parts + [sub_cents]).astype(np.float64)
    landmarks = landmarks / np.clip(np.linalg.norm(landmarks, axis=1, keepdims=True), 1e-8, None)
    l_cnt = landmarks.shape[0]
    print(f"Built L={l_cnt} fixed unit landmarks (96 K-Means++ + {sub_cents.shape[0]} sub-clusters)", flush=True)

    # --- P0: Linear PCA-2D ---
    pca = PCA(n_components=2, random_state=SEED).fit(e_fit.astype(np.float64))
    z_val_p0 = pca.transform(e_val.astype(np.float64))
    m_p0 = eval_2d(e_val, z_val_p0)

    # --- P1: PSD-Safe Nystrom-Cosine-Landmark-MDS ---
    d_uu = angular_dist_matrix(landmarks, landmarks)
    d2_uu = d_uu ** 2
    h_mat = np.eye(l_cnt) - np.ones((l_cnt, l_cnt)) / float(l_cnt)
    b_gram = -0.5 * (h_mat @ d2_uu @ h_mat)
    b_gram = 0.5 * (b_gram + b_gram.T)
    eigvals, eigvecs = np.linalg.eigh(b_gram)
    order = np.argsort(-eigvals)
    lam2 = eigvals[order[:2]].astype(np.float64)
    v2 = eigvecs[:, order[:2]].astype(np.float64)
    assert lam2[0] >= lam2[1] > 1e-8, f"PSD-safe assertion failed: eigenvalues={lam2}"
    # Deterministic sign convention: largest-magnitude entry in each eigenvector is positive
    for k in range(2):
        idx_max = int(np.argmax(np.abs(v2[:, k])))
        if v2[idx_max, k] < 0:
            v2[:, k] = -v2[:, k]
    mean_d2_u = d2_uu.mean(axis=1)
    nystrom_proj_mat = -0.5 * (np.diag(1.0 / np.sqrt(lam2)) @ v2.T)  # (2, L)

    def _proj_p1(x_unit: np.ndarray) -> np.ndarray:
        dx = angular_dist_matrix(x_unit.astype(np.float64), landmarks) ** 2
        return (dx - mean_d2_u[None, :]) @ nystrom_proj_mat.T

    z_val_p1 = _proj_p1(e_val)
    m_p1 = eval_2d(e_val, z_val_p1)

    # --- P2: RBF-KernelPCA on Landmarks (median heuristic gamma) ---
    pw_d2 = pdist(landmarks, metric="sqeuclidean")
    med_d2 = float(np.median(pw_d2))
    gamma_rbf = 1.0 / max(2.0 * med_d2, 1e-6)
    kpca = KernelPCA(n_components=2, kernel="rbf", gamma=gamma_rbf, random_state=SEED).fit(landmarks)
    z_val_p2 = kpca.transform(e_val.astype(np.float64))
    m_p2 = eval_2d(e_val, z_val_p2)

    print(f"  P0 Linear-PCA-2D:   {m_p0}", flush=True)
    print(f"  P1 Nystrom-Cos-MDS: {m_p1} (lam={lam2.round(4).tolist()})", flush=True)
    print(f"  P2 RBF-KernelPCA:   {m_p2} (gamma={gamma_rbf:.4f})", flush=True)

    cands = [("P0_LINEAR_PCA", m_p0), ("P1_NYSTROM_COSINE_MDS", m_p1), ("P2_RBF_KERNEL_PCA", m_p2)]
    cands.sort(key=lambda z: -z[1]["score"])
    winner_name, winner_m = cands[0]

    # Fit frozen radial center & r98 strictly on Train fit projections of the winner
    if winner_name == "P0_LINEAR_PCA":
        z_fit_win = pca.transform(e_fit.astype(np.float64))
        proj_fn = lambda x: pca.transform(x.astype(np.float64))
    elif winner_name == "P1_NYSTROM_COSINE_MDS":
        z_fit_win = _proj_p1(e_fit)
        proj_fn = _proj_p1
    else:
        z_fit_win = kpca.transform(e_fit.astype(np.float64))
        proj_fn = lambda x: kpca.transform(x.astype(np.float64))

    center = z_fit_win.mean(axis=0).astype(np.float64)
    r_fit = np.linalg.norm(z_fit_win - center[None, :], axis=1)
    r98 = float(np.percentile(r_fit, 98))

    # Compute frozen 6-dept 2D anchor centroids & 1.5-sigma covariance ellipses
    xy_fit = radial_log_compress(z_fit_win, center, r98)
    dept_anchors: dict[str, dict[str, Any]] = {}
    for ci, d in enumerate(DEPTS_V3):
        pts = xy_fit[y_fit == ci]
        mu = pts.mean(axis=0)
        cov = np.cov(pts.T)
        ev, evec = np.linalg.eigh(cov)
        ord2 = np.argsort(-ev)
        ev = np.maximum(ev[ord2], 1e-6)
        evec = evec[:, ord2]
        ang = float(math.degrees(math.atan2(evec[1, 0], evec[0, 0])))
        dept_anchors[d] = {
            "x": round(float(mu[0]), 5),
            "y": round(float(mu[1]), 5),
            "rx": round(float(1.5 * math.sqrt(ev[0])), 5),
            "ry": round(float(1.5 * math.sqrt(ev[1])), 5),
            "angle_deg": round(ang, 2),
        }

    # Save exact NPZ arrays for ALL 3 projectors (so benchmark compares blindly from disk!) + winner metadata
    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_NPZ,
        landmarks=landmarks,
        nystrom_proj_mat=nystrom_proj_mat,
        mean_d2_u=mean_d2_u,
        lam2=lam2,
        pca_mean=pca.mean_,
        pca_components=pca.components_,
        kpca_X_fit=kpca.X_fit_,
        kpca_dual_coef=kpca.eigenvectors_ / np.sqrt(np.maximum(kpca.eigenvalues_, 1e-12))[None, :],
        kpca_gamma=np.array([gamma_rbf], dtype=np.float64),
        kpca_K_fit_rows=np.array(cdist(landmarks, landmarks, metric="sqeuclidean"), dtype=np.float64),
        center=center,
        r98=np.array([r98], dtype=np.float64),
    )
    npz_sha = sha256_file(OUT_NPZ)

    manifest = {
        "schema_version": "v5.1-cluster-map-projector",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "train_jsonl": str(TRAIN_JSONL.relative_to(ROOT)).replace("\\", "/"),
        "train_sha256": train_sha,
        "projector_npz": str(OUT_NPZ.relative_to(ROOT)).replace("\\", "/"),
        "projector_sha256": npz_sha,
        "n_landmarks": int(l_cnt),
        "selected_method": winner_name,
        "psd_eigenvalues_top2": [round(float(lam2[0]), 6), round(float(lam2[1]), 6)],
        "radial_center": [round(float(center[0]), 6), round(float(center[1]), 6)],
        "radial_r98": round(r98, 6),
        "train_val_metrics": {"P0_LINEAR_PCA": m_p0, "P1_NYSTROM_COSINE_MDS": m_p1, "P2_RBF_KERNEL_PCA": m_p2},
        "dept_anchors": dept_anchors,
        "locked_test_touched": False,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"WINNER={winner_name} (score={winner_m['score']}) | NPZ SHA256={npz_sha[:12]}...", flush=True)
    print(f"Saved -> {OUT_NPZ} & {OUT_MANIFEST}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
