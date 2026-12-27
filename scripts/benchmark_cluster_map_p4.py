"""v5.1 Phase 4 — Blind N=805 + 60 OOD 3-Way Manifold & Geometry Audit (P0 vs P1 vs P2).

STRICT ZERO-LEAKAGE:
- Uses frozen results/models/v5_onnx/cluster_map_projector.npz & manifest.
- ONE blind pass on data/locked_test_v3_6dept.jsonl (N=805) + 60 synthetic OOD probes.
- Saves results/paper_artifacts/cluster_map_benchmark.json & cluster_map_ablation.md.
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

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr
from sklearn.manifold import trustworthiness
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.cluster_map import (  # noqa: E402
    DEFAULT_MANIFEST_PATH,
    DEFAULT_NPZ_PATH,
    FrozenClusterMapProjector,
    compute_knn_and_distortion,
    spiral_deoverlap,
)
from api.ml_v3.engine import DEPTS_V3  # noqa: E402
from api.ml_v3.onnx_embedder import DEFAULT_ONNX_DIR, OnnxMiniLMEmbedder  # noqa: E402

LOCKED_TEST_JSONL = ROOT / "data" / "locked_test_v3_6dept.jsonl"
OUT_JSON = ROOT / "results" / "paper_artifacts" / "cluster_map_benchmark.json"
OUT_MD = ROOT / "results" / "paper_artifacts" / "cluster_map_ablation.md"

OOD_PROBES = [
    "Happy birthday team cake in pantry at 4pm!",
    "Weekend cricket match score updates and barbecue",
    "Best pasta recipe with garlic butter sauce",
    "dkh;qwv;fqdfviqcefiSHKJBBBBBBBF,L.WWWWWDFAE656",
    "fahhhhhhhh oiiiiiii haha lol random chatter",
    "Cheap luxury watches free shipping click now",
] * 10  # 60 probes


def continuity_score(x_hi: np.ndarray, x_lo: np.ndarray, n_neighbors: int = 10) -> float:
    n = x_hi.shape[0]
    k = min(n_neighbors, n - 2)
    d_hi = squareform(pdist(x_hi, metric="cosine"))
    d_lo = squareform(pdist(x_lo, metric="euclidean"))
    np.fill_diagonal(d_hi, np.inf)
    np.fill_diagonal(d_lo, np.inf)
    rank_lo = np.argsort(np.argsort(d_lo, axis=1), axis=1) + 1
    nn_hi = np.argsort(d_hi, axis=1)[:, :k]
    miss = 0.0
    for i in range(n):
        nn_lo = set(np.argsort(d_lo[i])[:k].tolist())
        for j in nn_hi[i]:
            if int(j) not in nn_lo:
                miss += float(rank_lo[i, j] - k)
    denom = float(n * k * (2 * n - 3 * k - 1))
    return float(1.0 - (2.0 / max(denom, 1.0)) * miss)


def eval_projector(
    proj: FrozenClusterMapProjector,
    emb_test: np.ndarray,
    y_test: np.ndarray,
    emb_ood: np.ndarray,
    method: str,
) -> dict[str, Any]:
    xy_test = proj.project_unit_box(emb_test, method_override=method)
    xy_ood = proj.project_unit_box(emb_ood, method_override=method)
    z_test = proj.project_raw(emb_test, method_override=method)

    t10 = float(trustworthiness(emb_test, xy_test, n_neighbors=10, metric="cosine"))
    c10 = continuity_score(emb_test, xy_test, n_neighbors=10)
    dh = pdist(emb_test, metric="cosine")
    dl = pdist(xy_test, metric="euclidean")
    rho = float(spearmanr(dh, dl).statistic)
    if math.isnan(rho):
        rho = 0.0
    sil = float(silhouette_score(xy_test, y_test))

    # OOD radial separation ratio (mean radius of OOD / mean radius of in-domain)
    mu_in = xy_test.mean(axis=0)
    r_in = float(np.mean(np.linalg.norm(xy_test - mu_in[None, :], axis=1)))
    r_ood = float(np.mean(np.linalg.norm(xy_ood - mu_in[None, :], axis=1)))
    ood_sep = r_ood / max(r_in, 1e-6)

    # OOD Border Clumping Rate: fraction of OOD pairs with 2D dist < 0.015 despite 384-d cos < 0.40
    d2_ood = squareform(pdist(xy_ood, metric="euclidean"))
    cos_ood = emb_ood @ emb_ood.T
    iu = np.triu_indices(len(emb_ood), k=1)
    unrel_mask = cos_ood[iu] < 0.40
    clump_rate = float(np.mean(d2_ood[iu][unrel_mask] < 0.015)) if np.any(unrel_mask) else 0.0

    # 500-ticket full backend latency benchmark (projection + spiral de-overlap + k-NN + distortion)
    e500 = emb_test[:500]
    tids500 = [f"#CP-{i}" for i in range(len(e500))]
    lats = []
    for _ in range(5):
        ts = time.perf_counter()
        xy5 = proj.project_unit_box(e500, method_override=method)
        xyp = spiral_deoverlap(xy5, tids500)
        compute_knn_and_distortion(e500, xyp, tids500)
        lats.append((time.perf_counter() - ts) * 1000.0)

    return {
        "method": method,
        "T10": round(t10, 4),
        "C10": round(c10, 4),
        "shepard_rho": round(rho, 4),
        "silhouette_2d": round(sil, 4),
        "ood_radial_sep_ratio": round(ood_sep, 4),
        "ood_border_clumping_rate": round(clump_rate, 4),
        "n500_latency_p50_ms": round(float(np.percentile(lats, 50)), 2),
        "n500_latency_p95_ms": round(float(np.percentile(lats, 95)), 2),
    }


def main() -> int:
    print("=" * 84, flush=True)
    print("v5.1 PHASE 4 — BLIND N=805 + 60 OOD 3-WAY MANIFOLD AUDIT (P0 vs P1 vs P2)", flush=True)
    print("=" * 84, flush=True)

    proj = FrozenClusterMapProjector(DEFAULT_NPZ_PATH, DEFAULT_MANIFEST_PATH)
    locked_sha = hashlib.sha256(LOCKED_TEST_JSONL.read_bytes()).hexdigest()
    rows = [json.loads(l) for l in LOCKED_TEST_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    d2i = {d: i for i, d in enumerate(DEPTS_V3)}
    texts = [str(r["text"]) for r in rows]
    y = np.array([d2i[str(r["department"])] for r in rows], dtype=np.int64)

    embedder = OnnxMiniLMEmbedder(model_dir=DEFAULT_ONNX_DIR, verify_hash=True)
    e_test = np.asarray(embedder.encode(texts, batch_size=64), dtype=np.float32)
    e_test = e_test / np.clip(np.linalg.norm(e_test, axis=1, keepdims=True), 1e-8, None)
    e_ood = np.asarray(embedder.encode(OOD_PROBES, batch_size=60), dtype=np.float32)
    e_ood = e_ood / np.clip(np.linalg.norm(e_ood, axis=1, keepdims=True), 1e-8, None)

    res = {}
    for m in ("P0_LINEAR_PCA", "P1_NYSTROM_COSINE_MDS", "P2_RBF_KERNEL_PCA"):
        res[m] = eval_projector(proj, e_test, y, e_ood, m)

    win = res[proj.method]
    torch_loaded = ("torch" in sys.modules) or ("sentence_transformers" in sys.modules)
    gates = {
        "T10_ge_080": win["T10"] >= 0.80,
        "C10_ge_080": win["C10"] >= 0.80,
        "shepard_ge_055": win["shepard_rho"] >= 0.55,
        "ood_sep_gt_115": win["ood_radial_sep_ratio"] > 1.15,
        "ood_clump_le_005": win["ood_border_clumping_rate"] <= 0.05,
        "n500_latency_le_40ms": win["n500_latency_p50_ms"] <= 40.0,
        "zero_torch_loaded": not torch_loaded,
    }

    report = {
        "schema_version": "v5.1-cluster-map-benchmark",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "locked_test_sha256": locked_sha,
        "projector_sha256": proj.manifest["projector_sha256"],
        "selected_method": proj.method,
        "torch_loaded": torch_loaded,
        "results": res,
        "gates": gates,
        "all_gates_passed": all(gates.values()),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = "\n".join([
        "# v5.1 Phase 4 — Blind N=805 + 60 OOD 2D Semantic Manifold Audit",
        "",
        f"- **Selected Projector:** `{proj.method}` (`SHA-256: {proj.manifest['projector_sha256'][:16]}...`, `Zero-Torch: {not torch_loaded}`)",
        "",
        "| Method | T(10) ↑ | C(10) ↑ | Shepard ρ ↑ | 2D Sil ↑ | OOD Sep ↑ | OOD Clump ↓ | N=500 p50 (ms) ↓ |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *[
            f"| {'**' + m['method'] + '**' if m['method'] == proj.method else m['method']} | {m['T10']:.4f} | {m['C10']:.4f} | {m['shepard_rho']:.4f} | {m['silhouette_2d']:.4f} | {m['ood_radial_sep_ratio']:.4f} | {m['ood_border_clumping_rate']:.4f} | {m['n500_latency_p50_ms']:.2f} |"
            for m in res.values()
        ],
        "",
        f"**Gates Passed:** `{sum(gates.values())}/{len(gates)}` — `{gates}`",
        "",
    ])
    OUT_MD.write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)
    return 0 if report["all_gates_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
