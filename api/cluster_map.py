"""v5.1 Phase 4 — Zero-Loophole Multi-Tenant 2D Semantic Cluster Map Backend.

Invariants:
- SHA-256 tamper verification on cluster_map_projector.npz against cluster_map_manifest.json.
- Frozen Train-only projection (ZERO live refit/rescaling -> zero axis-flipping & zero side-channel!).
- Golden-angle spiral de-overlapping preserves exact immutable (x_raw, y_raw) while fanning duplicates.
- Multi-tenant & Officer RBAC firewall (0 cross-tenant / cross-dept / OOD / EMO / split-arc leaks).
- SECURITY_HOLD payload redaction ("[SECURITY_HOLD — Restricted Payload]").
- Strong ETag / 304 Not Modified caching.
- Pure NumPy + SciPy + SQLite (ZERO torch / umap / plotly / d3).
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

from api.ml_v3.engine import DEPTS_V3
from core.pii_masker import mask_text

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_NPZ_PATH = ROOT / "results" / "models" / "v5_onnx" / "cluster_map_projector.npz"
DEFAULT_MANIFEST_PATH = ROOT / "results" / "models" / "v5_onnx" / "cluster_map_manifest.json"
GOLDEN_ANGLE = 2.399963229728653


class ModelIntegrityError(RuntimeError):
    """Raised when frozen cluster_map_projector.npz SHA-256 fails manifest check."""


class FrozenClusterMapProjector:
    """Thread-safe, SHA-256-verified, zero-refit 2D projector supporting P0/P1/P2."""

    def __init__(self, npz_path: Path = DEFAULT_NPZ_PATH, manifest_path: Path = DEFAULT_MANIFEST_PATH) -> None:
        if not npz_path.is_file() or not manifest_path.is_file():
            raise ModelIntegrityError(f"Cluster map artifacts missing: {npz_path} / {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        actual_sha = hashlib.sha256(npz_path.read_bytes()).hexdigest()
        expected_sha = str(manifest.get("projector_sha256") or "")
        if not expected_sha or actual_sha != expected_sha:
            raise ModelIntegrityError(
                f"SHA-256 mismatch for {npz_path.name}: expected {expected_sha[:12]}..., got {actual_sha[:12]}..."
            )
        z = np.load(npz_path, allow_pickle=False)
        self.manifest = manifest
        self.method = str(manifest["selected_method"])
        self.landmarks = np.asarray(z["landmarks"], dtype=np.float64)
        self.nystrom_proj_mat = np.asarray(z["nystrom_proj_mat"], dtype=np.float64)
        self.mean_d2_u = np.asarray(z["mean_d2_u"], dtype=np.float64)
        self.pca_mean = np.asarray(z["pca_mean"], dtype=np.float64)
        self.pca_components = np.asarray(z["pca_components"], dtype=np.float64)
        self.center = np.asarray(z["center"], dtype=np.float64)
        self.r98 = float(np.asarray(z["r98"]).reshape(-1)[0])
        self.dept_anchors: dict[str, dict[str, Any]] = dict(manifest.get("dept_anchors") or {})
        self.kpca_X_fit = np.asarray(z["kpca_X_fit"], dtype=np.float64)
        self.kpca_dual_coef = np.asarray(z["kpca_dual_coef"], dtype=np.float64)
        self.kpca_gamma = float(np.asarray(z["kpca_gamma"]).reshape(-1)[0])
        k_fit = np.exp(-self.kpca_gamma * np.asarray(z["kpca_K_fit_rows"], dtype=np.float64))
        self.kpca_col_means = k_fit.mean(axis=0)
        self.kpca_all_mean = float(k_fit.mean())

    def project_raw(self, emb: np.ndarray, *, method_override: str | None = None) -> np.ndarray:
        e = np.asarray(emb, dtype=np.float64)
        if e.ndim == 1:
            e = e.reshape(1, -1)
        if e.shape[0] == 0:
            return np.zeros((0, 2), dtype=np.float64)
        e = e / np.clip(np.linalg.norm(e, axis=1, keepdims=True), 1e-8, None)
        m = str(method_override or self.method)
        if m == "P0_LINEAR_PCA":
            return (e - self.pca_mean[None, :]) @ self.pca_components.T
        if m == "P2_RBF_KERNEL_PCA":
            sq = (
                np.sum(e * e, axis=1, keepdims=True)
                + np.sum(self.kpca_X_fit * self.kpca_X_fit, axis=1)[None, :]
                - 2.0 * (e @ self.kpca_X_fit.T)
            )
            k_new = np.exp(-self.kpca_gamma * np.maximum(sq, 0.0))
            k_centered = k_new - k_new.mean(axis=1, keepdims=True) - self.kpca_col_means[None, :] + self.kpca_all_mean
            return k_centered @ self.kpca_dual_coef
        # Default: P1 PSD-Safe Nystrom-Cosine-Landmark-MDS
        cos = np.clip(e @ self.landmarks.T, -1.0, 1.0)
        d2 = (np.arccos(cos) / np.pi) ** 2
        return (d2 - self.mean_d2_u[None, :]) @ self.nystrom_proj_mat.T

    def project_unit_box(self, emb: np.ndarray, *, method_override: str | None = None) -> np.ndarray:
        z = self.project_raw(emb, method_override=method_override)
        if z.shape[0] == 0:
            return z
        v = z - self.center[None, :]
        r = np.linalg.norm(v, axis=1, keepdims=True)
        scale = 0.18 * max(self.r98, 1e-6)
        r_new = np.where(r > self.r98, self.r98 + scale * np.log1p(np.maximum(0.0, r - self.r98) / scale), r)
        fac = np.where(r > 1e-12, r_new / np.maximum(r, 1e-12), 1.0)
        zc = self.center[None, :] + v * fac
        span = 1.45 * max(self.r98, 1e-6)
        lo = self.center - span
        xy = 0.04 + 0.92 * ((zc - lo[None, :]) / (2.0 * span))
        return np.clip(xy, 0.02, 0.98)


_PROJ_LOCK = threading.Lock()
_PROJ_SINGLETON: FrozenClusterMapProjector | None = None


def get_cluster_map_projector() -> FrozenClusterMapProjector:
    global _PROJ_SINGLETON
    with _PROJ_LOCK:
        if _PROJ_SINGLETON is None:
            _PROJ_SINGLETON = FrozenClusterMapProjector()
        return _PROJ_SINGLETON


# =============================================================================
# GOLDEN-ANGLE SPIRAL DE-OVERLAPPING & PADDED CONVEX HULL
# =============================================================================


def spiral_deoverlap(xy_raw: np.ndarray, ticket_ids: list[str], *, collide_radius: float = 0.010) -> np.ndarray:
    """Fan colliding duplicates along deterministic golden-angle spiral (preserves x_raw, y_raw!)."""
    n = xy_raw.shape[0]
    if n == 0:
        return xy_raw.copy()
    order = sorted(range(n), key=lambda i: str(ticket_ids[i]))
    placed = xy_raw.copy()
    acc = np.empty((n, 2), dtype=np.float64)
    cr2 = float(collide_radius) * float(collide_radius)
    n_acc = 0

    for idx in order:
        bx = float(xy_raw[idx, 0])
        by = float(xy_raw[idx, 1])
        cx, cy = bx, by
        if n_acc > 0:
            dx = acc[:n_acc, 0] - cx
            dy = acc[:n_acc, 1] - cy
            m = 0
            while float(np.min(dx * dx + dy * dy)) < cr2 and m < 64:
                m += 1
                theta = m * GOLDEN_ANGLE
                rad = 0.0085 * math.sqrt(float(m))
                cx = min(0.97, max(0.03, bx + rad * math.cos(theta)))
                cy = min(0.97, max(0.03, by + rad * math.sin(theta)))
                dx = acc[:n_acc, 0] - cx
                dy = acc[:n_acc, 1] - cy
        placed[idx, 0] = cx
        placed[idx, 1] = cy
        acc[n_acc, 0] = cx
        acc[n_acc, 1] = cy
        n_acc += 1
    return placed


def padded_convex_hull(points: np.ndarray, *, pad: float = 0.018) -> list[list[float]]:
    """Andrew's monotone chain convex hull with outward normal padding (works on collinear 3-pt clusters!)."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.shape[0] == 0:
        return []
    if pts.shape[0] == 1:
        x, y = float(pts[0, 0]), float(pts[0, 1])
        return [[round(x - pad, 4), round(y - pad, 4)], [round(x + pad, 4), round(y - pad, 4)],
                [round(x + pad, 4), round(y + pad, 4)], [round(x - pad, 4), round(y + pad, 4)]]
    mu = pts.mean(axis=0)
    # Build padded octagon cloud around every point so even collinear 2/3-pt clusters have real area!
    ring = []
    for p in pts:
        for k in range(6):
            ang = k * (math.pi / 3.0)
            ring.append((float(p[0] + pad * math.cos(ang)), float(p[1] + pad * math.sin(ang))))
    ring = sorted(set(ring))

    def _cross(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for p in ring:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, float]] = []
    for p in reversed(ring):
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    return [[round(min(0.98, max(0.02, x)), 4), round(min(0.98, max(0.02, y)), 4)] for x, y in hull]


# =============================================================================
# VECTORIZED 384-D k-NN EDGES & LOCAL 2D DISTORTION INDICATOR
# =============================================================================


def compute_knn_and_distortion(
    emb_unit: np.ndarray,
    xy_plot: np.ndarray,
    ticket_ids: list[str],
    *,
    knn_threshold: float = 0.72,
    max_edges: int = 300,
) -> tuple[list[dict[str, Any]], np.ndarray, list[bool]]:
    n = emb_unit.shape[0]
    if n < 2:
        return [], np.zeros(n, dtype=np.float64), [False] * n

    sim = emb_unit @ emb_unit.T
    np.fill_diagonal(sim, -2.0)

    # Capped undirected 384-d k-NN edges (top <=3 per node, cos >= knn_threshold, global cap 300)
    edge_map: dict[tuple[int, int], float] = {}
    for i in range(n):
        top_j = np.argsort(-sim[i])[: min(3, n - 1)]
        for j in top_j:
            sc = float(sim[i, j])
            if sc >= knn_threshold:
                a, b = (i, int(j)) if i < int(j) else (int(j), i)
                if (a, b) not in edge_map or sc > edge_map[(a, b)]:
                    edge_map[(a, b)] = sc

    sorted_edges = sorted(edge_map.items(), key=lambda z: -z[1])[:max_edges]
    edges = [
        {"source": ticket_ids[a], "target": ticket_ids[b], "cosine_384d": round(float(sc), 4)}
        for (a, b), sc in sorted_edges
    ]

    # Local 2D distortion check: compare top-5 2D Euclidean neighbors against true 384-d cosine
    diff = xy_plot[:, None, :] - xy_plot[None, :, :]
    d2d = np.linalg.norm(diff, axis=2)
    np.fill_diagonal(d2d, np.inf)
    k_loc = min(5, n - 1)
    stresses = np.zeros(n, dtype=np.float64)
    flags: list[bool] = []
    for i in range(n):
        nn_2d = np.argsort(d2d[i])[:k_loc]
        cos_nn = sim[i, nn_2d]
        min_cos = float(np.min(cos_nn))
        # Stress increases when 2D-closest neighbors have low true 384-d cosine similarity
        stresses[i] = round(max(0.0, 1.0 - float(np.mean(cos_nn))), 4)
        flags.append(bool(min_cos < 0.35))
    return edges, stresses, flags


# =============================================================================
# FULL ZERO-LOOPHOLE MAP BUILDER (WITH ETAG & MULTI-TENANT/OFFICER FIREWALL)
# =============================================================================


def build_cluster_map_payload(
    conn: sqlite3.Connection,
    *,
    is_admin: bool,
    officer_dept: str | None,
    tenant_id: str = "default",
    window_hours: int = 168,
    limit: int = 250,
    knn_threshold: float = 0.72,
    projector: FrozenClusterMapProjector | None = None,
) -> tuple[str, dict[str, Any]]:
    t0 = time.perf_counter()
    proj = projector or get_cluster_map_projector()
    tid = str(tenant_id or "default")
    win_h = max(1, min(int(window_hours), 720))
    lim = max(1, min(int(limit), 500))
    kth = max(0.30, min(0.99, float(knn_threshold)))
    cutoff = (datetime.now(timezone.utc) - timedelta(hours=win_h)).strftime("%Y-%m-%d %H:%M:%S")

    # Inspect optional columns cleanly for backward compat
    mtbl_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(ticket_enterprise_meta);").fetchall()}
    has_tenant = "tenant_id" in mtbl_cols
    has_xai = "xai_conformal_json" in mtbl_cols
    has_sg = "split_group_id" in mtbl_cols

    sel_tenant = "m.tenant_id" if has_tenant else "'default' AS tenant_id"
    sel_xai = "m.xai_conformal_json" if has_xai else "NULL AS xai_conformal_json"
    sel_sg = "m.split_group_id" if has_sg else "NULL AS split_group_id"

    where = ["m.is_deleted = 0", "m.embedding_vec IS NOT NULL", "m.received_at >= ?"]
    params: list[Any] = [cutoff]
    if has_tenant:
        where.append("COALESCE(m.tenant_id, 'default') = ?")
        params.append(tid)
    elif tid != "default":
        # Strict isolation when legacy schema has no tenant_id column
        where.append("1 = 0")

    if not is_admin:
        # Strict Officer Firewall: own department ONLY (zero OOD, zero other depts!)
        where.append("m.final_dept = ?")
        params.append(str(officer_dept or ""))

    rows = conn.execute(
        f"""
        SELECT m.complaint_id, m.ticket_code, {sel_tenant}, m.final_dept, m.routing_mode,
               m.routing_confidence, m.priority_level, m.ticket_status, m.security_hold,
               m.received_at, m.updated_at, m.embedding_vec, {sel_xai}, {sel_sg},
               c.masked_subject
        FROM ticket_enterprise_meta m
        JOIN complaints c ON c.complaint_id = m.complaint_id
        WHERE {' AND '.join(where)}
        ORDER BY m.received_at DESC, m.complaint_id DESC
        LIMIT ?;
        """,
        (*params, lim),
    ).fetchall()

    # Load tenant-scoped custom dynamic departments (from v5.0 tenant_departments)
    custom_anchors: list[dict[str, Any]] = []
    td_tbl = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='tenant_departments';"
    ).fetchone()
    if td_tbl is not None:
        td_rows = conn.execute(
            "SELECT dept_code, display_name, centroid_blob FROM tenant_departments WHERE tenant_id = ?;",
            (tid,),
        ).fetchall()
        for tdr in td_rows:
            if not is_admin and str(tdr["dept_code"]) != str(officer_dept):
                continue
            blob = tdr["centroid_blob"]
            if not blob:
                continue
            vec = np.frombuffer(blob, dtype=np.float32)
            if vec.size == 384:
                xy_c = proj.project_unit_box(vec)[0]
                custom_anchors.append({
                    "department": str(tdr["dept_code"]),
                    "display_name": str(tdr["display_name"]),
                    "x": round(float(xy_c[0]), 5),
                    "y": round(float(xy_c[1]), 5),
                    "rx": 0.065,
                    "ry": 0.055,
                    "angle_deg": 0.0,
                    "is_custom": True,
                })

    # Strong deterministic ETag
    max_upd = max((str(r["updated_at"]) for r in rows), default="")
    etag_src = f"{tid}|{'ADMIN' if is_admin else 'OFF'}|{officer_dept or ''}|{win_h}|{lim}|{kth:.2f}|{max_upd}|{len(rows)}|{len(custom_anchors)}|{proj.manifest.get('projector_sha256', '')[:12]}"
    etag = '"' + hashlib.sha256(etag_src.encode("utf-8")).hexdigest()[:24] + '"'

    # Canonical anchors strictly filtered by role
    anchors: list[dict[str, Any]] = []
    for d in DEPTS_V3:
        if not is_admin and d != str(officer_dept):
            continue
        if d in proj.dept_anchors:
            anchors.append({"department": d, **proj.dept_anchors[d], "is_custom": False})
    anchors.extend(custom_anchors)

    # Extract 384-d embeddings and project on frozen basis
    embs_list: list[np.ndarray] = []
    valid_rows: list[sqlite3.Row] = []
    for r in rows:
        blob = r["embedding_vec"]
        if not blob:
            continue
        vec = np.frombuffer(blob, dtype=np.float32)
        if vec.size != 384:
            continue
        vn = float(np.linalg.norm(vec))
        if vn < 1e-8:
            continue
        embs_list.append(vec / vn)
        valid_rows.append(r)

    if embs_list:
        emb_mat = np.vstack(embs_list).astype(np.float32)
        xy_raw = proj.project_unit_box(emb_mat)
        tcodes = [str(r["ticket_code"]) for r in valid_rows]
        xy_plot = spiral_deoverlap(xy_raw, tcodes)
        edges, stresses, dist_flags = compute_knn_and_distortion(emb_mat, xy_plot, tcodes, knn_threshold=kth)
    else:
        xy_raw = np.zeros((0, 2), dtype=np.float64)
        xy_plot = np.zeros((0, 2), dtype=np.float64)
        edges, stresses, dist_flags = [], np.zeros(0, dtype=np.float64), []

    dots: list[dict[str, Any]] = []
    by_tcode_xy: dict[str, list[float]] = {}
    split_groups_pts: dict[str, list[dict[str, Any]]] = {}
    live_dept_pts: dict[str, list[np.ndarray]] = {}
    for i, r in enumerate(valid_rows):
        is_hold = bool(r["security_hold"]) or str(r["routing_mode"]) == "SECURITY_HOLD_ESCALATION"
        if is_hold:
            subj_prev = "[SECURITY_HOLD — Restricted Payload]"
        else:
            subj_prev = mask_text(str(r["masked_subject"] or "")).masked_text[:120]
            subj_prev = subj_prev.replace("@", "[at]")

        conf_sz = 1
        conf_tier = None
        if r["xai_conformal_json"]:
            try:
                xc = json.loads(str(r["xai_conformal_json"]))
                co = xc.get("conformal") or {}
                if co:
                    conf_sz = int(co.get("set_size") or 1)
                    conf_tier = co.get("tier")
            except Exception:
                pass

        tcode = str(r["ticket_code"])
        dept = str(r["final_dept"])
        sg_id = (str(r["split_group_id"]) if (is_admin and r["split_group_id"]) else None)
        xp, yp = float(xy_plot[i, 0]), float(xy_plot[i, 1])
        xr, yr = float(xy_raw[i, 0]), float(xy_raw[i, 1])
        by_tcode_xy[tcode] = [xp, yp]
        if sg_id:
            split_groups_pts.setdefault(sg_id, []).append({"ticket_id": tcode, "x": xp, "y": yp, "department": dept})
        if dept in proj.dept_anchors:
            live_dept_pts.setdefault(dept, []).append(np.array([xr, yr], dtype=np.float64))

        dots.append({
            "complaint_id": int(r["complaint_id"]),
            "ticket_id": tcode,
            "department": dept,
            "priority_level": str(r["priority_level"]),
            "ticket_status": str(r["ticket_status"]),
            "routing_confidence": round(float(r["routing_confidence"] or 0.0), 4),
            "security_hold": is_hold,
            "is_ood": dept == "UNASSIGNED",
            "subject_preview": subj_prev,
            "x_raw": round(xr, 6),
            "y_raw": round(yr, 6),
            "x_plot": round(xp, 6),
            "y_plot": round(yp, 6),
            "conformal_set_size": conf_sz,
            "conformal_tier": conf_tier,
            "split_group_id": sg_id,
            "local_stress": round(float(stresses[i]), 4),
            "distortion_flag": bool(dist_flags[i]),
            "received_at": str(r["received_at"]),
        })

    # Admin-only Phase 1 split-group sibling arcs
    split_arcs: list[dict[str, Any]] = []
    if is_admin:
        for sg_id, items in split_groups_pts.items():
            if len(items) >= 2:
                for a in range(len(items) - 1):
                    split_arcs.append({
                        "split_group_id": sg_id,
                        "source": items[a]["ticket_id"],
                        "target": items[a + 1]["ticket_id"],
                    })

    # Admin-only Phase 2 EMO-* padded convex hulls
    emo_hulls: list[dict[str, Any]] = []
    if is_admin and tid == "default":
        try:
            from api.emerging_outage import detect_emerging_outages
            emo_res = detect_emerging_outages(conn, window_minutes=win_h * 60)
            for cl in (emo_res.get("clusters") or []):
                tids_cl = set(str(x) for x in (cl.get("ticket_codes") or []))
                pts_cl = [by_tcode_xy[tc] for tc in tids_cl if tc in by_tcode_xy]
                if len(pts_cl) >= 2:
                    emo_hulls.append({
                        "cluster_id": str(cl["cluster_id"]),
                        "label": mask_text(str(cl.get("label") or cl["cluster_id"])).masked_text[:60],
                        "ticket_count": int(cl.get("ticket_count") or len(pts_cl)),
                        "hull": padded_convex_hull(np.asarray(pts_cl, dtype=np.float64), pad=0.018),
                    })
        except Exception:
            pass

    # Temporal centroid drift vectors (n_live >= 2)
    temporal_drift: list[dict[str, Any]] = []
    for d, pts in live_dept_pts.items():
        if len(pts) < 2:
            continue
        live_mu = np.mean(np.vstack(pts), axis=0)
        anc = proj.dept_anchors[d]
        base_mu = np.array([float(anc["x"]), float(anc["y"])], dtype=np.float64)
        mag = float(np.linalg.norm(live_mu - base_mu))
        temporal_drift.append({
            "department": d,
            "n_live": len(pts),
            "baseline_xy": [round(float(base_mu[0]), 5), round(float(base_mu[1]), 5)],
            "live_xy": [round(float(live_mu[0]), 5), round(float(live_mu[1]), 5)],
            "drift_magnitude": round(mag, 5),
        })

    payload = {
        "tenant_id": tid,
        "scope": "ALL" if is_admin else str(officer_dept or ""),
        "window_hours": win_h,
        "knn_threshold": round(kth, 2),
        "projector_method": proj.method,
        "manifold_metrics": proj.manifest.get("train_val_metrics", {}).get(proj.method, {}),
        "anchors": anchors,
        "dots": dots,
        "knn_edges": edges,
        "split_arcs": split_arcs,
        "emo_hulls": emo_hulls,
        "temporal_drift": temporal_drift,
        "build_latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
    return etag, payload
