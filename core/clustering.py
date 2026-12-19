"""Spherical-equivalent K-Means++ clustering, K-sweep selection, and DB persistence."""

from __future__ import annotations

import json
import math
import numbers
import os
import re
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import (
    adjusted_rand_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)

from config.settings import IT_DEPARTMENTS
from core.calibration import CLASS_NAMES, CLASS_TO_IDX, encode_it_labels
from core.embedder import (
    EMBEDDING_DIM,
    EMBEDDING_DTYPE,
    EMBEDDING_MODEL_NAME,
    deserialize_vector_blob,
    serialize_vector_blob,
    validate_unit_embeddings,
)
from core.seeds import DEFAULT_SEED, SEEDS, set_global_seed

DEFAULT_K_GRID: tuple[int, ...] = (6, 9, 12, 15, 18, 21, 24)
DEFAULT_MIN_CLUSTER_SIZE: int = 15
DEFAULT_N_INIT: int = 20
DEFAULT_ARI_STABILITY_FLOOR: float = 0.70
SILHOUETTE_TIE_TOL: float = 0.005
ARTIFACT_SCHEMA_VERSION: str = "spherical_kmeans_v1"

PII_PLACEHOLDER_STOPWORDS: frozenset[str] = frozenset(
    {"auth_token", "password", "email", "ip_addr", "emp_id", "phone"}
)
UNIFORM_DEPT_SUPPORT: dict[str, float] = {
    d: 1.0 / len(IT_DEPARTMENTS) for d in IT_DEPARTMENTS
}

_COMBINED_STOPWORDS: list[str] = sorted(ENGLISH_STOP_WORDS | PII_PLACEHOLDER_STOPWORDS)
_PLACEHOLDER_TOKEN_RE = re.compile(
    r"\[(?:AUTH_TOKEN|PASSWORD|EMAIL|IP_ADDR|EMP_ID|PHONE)\]",
    re.IGNORECASE,
)

PER_SEED_KSWEEP_COLUMNS: list[str] = [
    "k",
    "seed",
    "cosine_silhouette",
    "davies_bouldin",
    "spherical_inertia",
    "euclidean_inertia",
    "nmi",
    "purity",
    "min_cluster_size",
    "max_cluster_size",
    "n_empty_clusters",
]

SUMMARY_KSWEEP_COLUMNS: list[str] = [
    "k",
    "n_seeds",
    "n_ari_pairs",
    "cosine_silhouette_mean",
    "cosine_silhouette_std",
    "davies_bouldin_mean",
    "davies_bouldin_std",
    "spherical_inertia_mean",
    "euclidean_inertia_mean",
    "nmi_mean",
    "purity_mean",
    "min_cluster_size_min",
    "min_cluster_size_mean",
    "cross_seed_ari_mean",
    "cross_seed_ari_std",
]

CATALOG_COLUMNS: list[str] = [
    "cluster_index",
    "label_name",
    "status",
    "member_count",
    "train_prior",
    "dominant_dept",
    "purity",
    "count_IT_ACCESS",
    "count_NETWORK",
    "count_APPLICATION",
    "S_IT_ACCESS",
    "S_NETWORK",
    "S_APPLICATION",
]


@dataclass(frozen=True)
class ClusterMetadata:
    """Immutable metadata and Laplace support priors for a validated cluster."""

    cluster_index: int
    label_name: str
    status: str
    member_count: int
    train_prior: float
    dominant_dept: str
    purity: float
    dept_counts: dict[str, int]
    laplace_support: dict[str, float]

    def to_catalog_row(self) -> dict[str, int | float | str]:
        """Convert metadata into a flat catalog row for reporting and export."""
        return {
            "cluster_index": int(self.cluster_index),
            "label_name": str(self.label_name),
            "status": str(self.status),
            "member_count": int(self.member_count),
            "train_prior": float(self.train_prior),
            "dominant_dept": str(self.dominant_dept),
            "purity": float(self.purity),
            "count_IT_ACCESS": int(self.dept_counts["IT_ACCESS"]),
            "count_NETWORK": int(self.dept_counts["NETWORK"]),
            "count_APPLICATION": int(self.dept_counts["APPLICATION"]),
            "S_IT_ACCESS": float(self.laplace_support["IT_ACCESS"]),
            "S_NETWORK": float(self.laplace_support["NETWORK"]),
            "S_APPLICATION": float(self.laplace_support["APPLICATION"]),
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize ClusterMetadata into plain JSON/joblib-safe Python primitives."""
        return {
            "cluster_index": int(self.cluster_index),
            "label_name": str(self.label_name),
            "status": str(self.status),
            "member_count": int(self.member_count),
            "train_prior": float(self.train_prior),
            "dominant_dept": str(self.dominant_dept),
            "purity": float(self.purity),
            "dept_counts": {k: int(v) for k, v in self.dept_counts.items()},
            "laplace_support": {k: float(v) for k, v in self.laplace_support.items()},
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ClusterMetadata:
        """Reconstruct and validate a ClusterMetadata instance from a dictionary."""
        return cls(
            cluster_index=int(raw["cluster_index"]),
            label_name=str(raw["label_name"]),
            status=str(raw["status"]),
            member_count=int(raw["member_count"]),
            train_prior=float(raw["train_prior"]),
            dominant_dept=str(raw["dominant_dept"]),
            purity=float(raw["purity"]),
            dept_counts={str(k): int(v) for k, v in raw["dept_counts"].items()},
            laplace_support={str(k): float(v) for k, v in raw["laplace_support"].items()},
        )


@dataclass(frozen=True)
class ClusterScoreResult:
    """Phase 4 S(d) & m(x) handoff result returned by SphericalKMeansClusterer."""

    cluster_index: int
    max_centroid_sim: float
    is_novel: bool
    s_scores: dict[str, float]
    dominant_dept: str
    cluster_label: str
    all_centroid_sims: tuple[float, ...]


@dataclass(frozen=True)
class KSweepSelection:
    """Selected optimal cluster count K and tier rationale from K-sweep."""

    selected_k: int
    selection_tier: str
    eligible_ks: tuple[int, ...]
    used_fallback: bool
    selection_criterion: str
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize selection details to JSON-safe dictionary."""
        return {
            "selected_k": int(self.selected_k),
            "selection_tier": str(self.selection_tier),
            "eligible_ks": [int(k) for k in self.eligible_ks],
            "used_fallback": bool(self.used_fallback),
            "selection_criterion": str(self.selection_criterion),
            "rationale": str(self.rationale),
        }


def normalize_centroids(centroids: np.ndarray) -> np.ndarray:
    """Renormalize centroid matrix to unit L2 float32 vectors matching EMBEDDING_DIM."""
    try:
        raw = np.asarray(centroids)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Centroids cannot be converted to ndarray: {exc}") from exc

    if raw.dtype == bool or not np.issubdtype(raw.dtype, np.number):
        raise ValueError(f"Centroids must be numeric, got dtype {raw.dtype}")

    arr = raw.astype(np.float64)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] != EMBEDDING_DIM:
        raise ValueError(
            f"Expected centroids shape (K>=1, {EMBEDDING_DIM}), got {arr.shape}"
        )
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("Centroids contain NaN or Inf")

    norms = np.linalg.norm(arr, axis=1)
    if bool(np.any(norms < 1e-12)):
        bad_idx = np.where(norms < 1e-12)[0].tolist()
        raise ValueError(f"Cannot normalize near-zero centroid vector(s) at index {bad_idx}")

    normed = (arr / norms[:, None]).astype(EMBEDDING_DTYPE)
    return validate_unit_embeddings(normed, arr.shape[0])


def compute_laplace_support(dept_counts: Mapping[str, int]) -> dict[str, float]:
    """Compute strictly positive Laplace-smoothed cluster support S(d | c)."""
    if not isinstance(dept_counts, Mapping):
        raise ValueError(f"dept_counts must be a Mapping, got {type(dept_counts).__name__}")
    expected_keys = set(IT_DEPARTMENTS)
    if set(dept_counts.keys()) != expected_keys:
        raise ValueError(
            f"dept_counts keys must equal {sorted(expected_keys)}, got {sorted(dept_counts.keys())}"
        )

    cleaned: dict[str, int] = {}
    for dept in IT_DEPARTMENTS:
        val = dept_counts[dept]
        if isinstance(val, bool) or not isinstance(val, numbers.Integral) or int(val) < 0:
            raise ValueError(f"Count for '{dept}' must be a non-negative integer, got {val!r}")
        cleaned[dept] = int(val)

    total = sum(cleaned.values())
    denom = float(total + len(IT_DEPARTMENTS))
    support = {dept: float((cleaned[dept] + 1.0) / denom) for dept in IT_DEPARTMENTS}
    if abs(sum(support.values()) - 1.0) >= 1e-9:
        raise ValueError("Laplace support probabilities failed unit-sum invariant")
    return support


def compute_cluster_purity(
    y_true_idx: np.ndarray,
    cluster_assignments: np.ndarray,
) -> float:
    """Compute weighted purity across clusters for 3-class IT ground truth."""
    y_arr = np.asarray(y_true_idx)
    c_arr = np.asarray(cluster_assignments)
    if y_arr.ndim != 1 or c_arr.ndim != 1 or len(y_arr) == 0 or len(y_arr) != len(c_arr):
        raise ValueError("y_true_idx and cluster_assignments must be non-empty 1D arrays of equal length")
    if y_arr.dtype == bool or not np.issubdtype(y_arr.dtype, np.integer):
        raise ValueError(f"y_true_idx must be integer array, got dtype {y_arr.dtype}")
    if c_arr.dtype == bool or not np.issubdtype(c_arr.dtype, np.integer):
        raise ValueError(f"cluster_assignments must be integer array, got dtype {c_arr.dtype}")
    if int(np.min(y_arr)) < 0 or int(np.max(y_arr)) >= len(CLASS_NAMES):
        raise ValueError(f"y_true_idx values must be in {{0, 1, 2}}, got min={np.min(y_arr)}, max={np.max(y_arr)}")
    if int(np.min(c_arr)) < 0:
        raise ValueError(f"cluster_assignments must be non-negative, got min={np.min(c_arr)}")

    correct_total = 0
    for cid in np.unique(c_arr):
        members_y = y_arr[c_arr == cid]
        counts = np.bincount(members_y, minlength=len(CLASS_NAMES))
        correct_total += int(np.max(counts))
    return float(correct_total / len(y_arr))


def compute_cross_seed_pairwise_ari(
    seed_labels: Mapping[int, np.ndarray],
) -> tuple[float, float, list[float]]:
    """Compute mean, std, and all pairwise Adjusted Rand Index scores across seeds."""
    if not isinstance(seed_labels, Mapping) or len(seed_labels) == 0:
        raise ValueError("seed_labels must be a non-empty mapping of seed -> label array")

    seed_keys = sorted(seed_labels.keys())
    expected_len: int | None = None
    arrays: dict[int, np.ndarray] = {}
    for seed in seed_keys:
        arr = np.asarray(seed_labels[seed])
        if arr.ndim != 1 or len(arr) == 0:
            raise ValueError(f"Seed {seed} labels must be a non-empty 1D array")
        if expected_len is None:
            expected_len = len(arr)
        elif len(arr) != expected_len:
            raise ValueError(
                f"Seed {seed} label length {len(arr)} != expected {expected_len}"
            )
        arrays[seed] = arr

    if len(seed_keys) == 1:
        return 1.0, 0.0, [1.0]

    aris: list[float] = []
    for i in range(len(seed_keys)):
        for j in range(i + 1, len(seed_keys)):
            ari = float(adjusted_rand_score(arrays[seed_keys[i]], arrays[seed_keys[j]]))
            aris.append(ari)

    return float(np.mean(aris)), float(np.std(aris, ddof=0)), aris


def generate_cluster_labels(
    cluster_assignments: np.ndarray,
    y_labels: Sequence[str],
    masked_texts: Sequence[str] | None,
    n_clusters: int,
    top_terms: int = 3,
) -> dict[int, str]:
    """Generate deterministic, privacy-safe cluster labels from masked TF-IDF terms."""
    if isinstance(n_clusters, bool) or not isinstance(n_clusters, numbers.Integral) or int(n_clusters) < 1:
        raise ValueError(f"n_clusters must be >= 1, got {n_clusters!r}")
    n_k = int(n_clusters)

    y_idx = encode_it_labels(y_labels)
    c_arr = np.asarray(cluster_assignments)
    if c_arr.ndim != 1 or len(c_arr) != len(y_idx):
        raise ValueError("cluster_assignments length must match y_labels length")

    if masked_texts is not None and len(masked_texts) != len(y_idx):
        raise ValueError(
            f"masked_texts length ({len(masked_texts)}) != labels length ({len(y_idx)})"
        )

    tfidf_matrix = None
    feature_names: np.ndarray | None = None
    if masked_texts is not None and len(masked_texts) > 0:
        sanitized_texts = [
            _PLACEHOLDER_TOKEN_RE.sub(" ", "" if t is None else str(t))
            for t in masked_texts
        ]
        vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words=_COMBINED_STOPWORDS,
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9_-]{2,}\b",
            sublinear_tf=True,
        )
        try:
            tfidf_matrix = vectorizer.fit_transform(sanitized_texts)
            feature_names = vectorizer.get_feature_names_out()
        except ValueError:
            tfidf_matrix = None
            feature_names = None

    descriptors: dict[int, str] = {}
    for cid in range(n_k):
        mask = c_arr == cid
        if not bool(np.any(mask)):
            dom_dept = CLASS_NAMES[0]
        else:
            counts = np.bincount(y_idx[mask], minlength=len(CLASS_NAMES))
            dom_dept = CLASS_NAMES[int(np.argmax(counts))]

        terms: list[str] = []
        if tfidf_matrix is not None and feature_names is not None and bool(np.any(mask)):
            mean_scores = np.asarray(tfidf_matrix[mask].mean(axis=0)).ravel()
            scored_indices = [
                (float(mean_scores[idx]), str(feature_names[idx]))
                for idx in np.where(mean_scores > 0.0)[0]
                if str(feature_names[idx]).lower() not in PII_PLACEHOLDER_STOPWORDS
                and not str(feature_names[idx]).isdigit()
                and len(str(feature_names[idx])) >= 3
            ]
            scored_indices.sort(key=lambda item: (-item[0], item[1]))
            terms = [term for _, term in scored_indices[: max(1, int(top_terms))]]

        if terms:
            raw_label = f"{dom_dept} :: {' / '.join(terms)}"
        else:
            raw_label = f"{dom_dept} :: cluster_{cid}"

        if len(raw_label) > 120:
            raw_label = raw_label[:120].rstrip(" /:")
        descriptors[cid] = raw_label

    return descriptors


def _validate_positive_int_sequence(
    values: Sequence[int],
    name: str,
) -> list[int]:
    if not values:
        raise ValueError(f"{name} cannot be empty")
    parsed: list[int] = []
    for v in values:
        if isinstance(v, bool) or not isinstance(v, numbers.Integral):
            raise ValueError(f"{name} must contain integers, got {v!r}")
        parsed.append(int(v))
    if len(set(parsed)) != len(parsed):
        raise ValueError(f"{name} must not contain duplicate values: {parsed}")
    return parsed


def run_k_sweep(
    X_train_emb: np.ndarray,
    y_train_labels: Sequence[str],
    k_values: Sequence[int] = DEFAULT_K_GRID,
    seeds: Sequence[int] = SEEDS,
    n_init: int = DEFAULT_N_INIT,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run deterministic multi-seed K-Means++ sweep across k_values on IT train vectors."""
    y_idx = encode_it_labels(y_train_labels)
    X = validate_unit_embeddings(np.asarray(X_train_emb), len(y_idx))

    ks = _validate_positive_int_sequence(k_values, "k_values")
    if ks != sorted(ks):
        raise ValueError(f"k_values must be sorted ascending, got {ks}")
    for k in ks:
        if k < 2 or k >= len(X):
            raise ValueError(
                f"Every k in k_values must satisfy 2 <= k < N ({len(X)}), got k={k}"
            )

    seed_list = _validate_positive_int_sequence(seeds, "seeds")
    if isinstance(n_init, bool) or not isinstance(n_init, numbers.Integral) or int(n_init) < 1:
        raise ValueError(f"n_init must be an integer >= 1, got {n_init!r}")
    n_init_int = int(n_init)

    per_seed_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    X_f64 = X.astype(np.float64)
    for k in ks:
        seed_label_map: dict[int, np.ndarray] = {}
        k_rows: list[dict[str, Any]] = []

        for seed in seed_list:
            set_global_seed(seed)
            km = KMeans(
                n_clusters=k,
                init="k-means++",
                n_init=n_init_int,
                random_state=seed,
            ).fit(X)
            unit_centroids = normalize_centroids(km.cluster_centers_)
            sims = np.clip(X_f64 @ unit_centroids.astype(np.float64).T, -1.0, 1.0)
            labels = np.argmax(sims, axis=1).astype(np.int64)
            seed_label_map[seed] = labels

            counts = np.bincount(labels, minlength=k)
            n_unique_nonempty = int(np.sum(counts > 0))
            n_empty = int(np.sum(counts == 0))

            if n_unique_nonempty >= 2:
                cos_sil = float(silhouette_score(X, labels, metric="cosine"))
                db_score = float(davies_bouldin_score(X, labels))
            else:
                cos_sil = float("nan")
                db_score = float("nan")

            sph_inertia = float(np.sum(1.0 - np.max(sims, axis=1)))
            euc_inertia = float(km.inertia_)
            nmi = float(normalized_mutual_info_score(y_idx, labels))
            purity = compute_cluster_purity(y_idx, labels)

            row = {
                "k": int(k),
                "seed": int(seed),
                "cosine_silhouette": cos_sil,
                "davies_bouldin": db_score,
                "spherical_inertia": sph_inertia,
                "euclidean_inertia": euc_inertia,
                "nmi": nmi,
                "purity": purity,
                "min_cluster_size": int(np.min(counts)),
                "max_cluster_size": int(np.max(counts)),
                "n_empty_clusters": n_empty,
            }
            per_seed_rows.append(row)
            k_rows.append(row)

        ari_mean, ari_std, ari_pairs = compute_cross_seed_pairwise_ari(seed_label_map)
        n_seeds = len(seed_list)
        ddof = 1 if n_seeds > 1 else 0

        sil_vals = [float(r["cosine_silhouette"]) for r in k_rows if math.isfinite(float(r["cosine_silhouette"]))]
        db_vals = [float(r["davies_bouldin"]) for r in k_rows if math.isfinite(float(r["davies_bouldin"]))]

        summary_rows.append(
            {
                "k": int(k),
                "n_seeds": int(n_seeds),
                "n_ari_pairs": int(len(ari_pairs)),
                "cosine_silhouette_mean": float(np.mean(sil_vals)) if sil_vals else float("nan"),
                "cosine_silhouette_std": float(np.std(sil_vals, ddof=1 if len(sil_vals) > 1 else 0)) if sil_vals else float("nan"),
                "davies_bouldin_mean": float(np.mean(db_vals)) if db_vals else float("nan"),
                "davies_bouldin_std": float(np.std(db_vals, ddof=1 if len(db_vals) > 1 else 0)) if db_vals else float("nan"),
                "spherical_inertia_mean": float(np.mean([r["spherical_inertia"] for r in k_rows])),
                "euclidean_inertia_mean": float(np.mean([r["euclidean_inertia"] for r in k_rows])),
                "nmi_mean": float(np.mean([r["nmi"] for r in k_rows])),
                "purity_mean": float(np.mean([r["purity"] for r in k_rows])),
                "min_cluster_size_min": int(min(r["min_cluster_size"] for r in k_rows)),
                "min_cluster_size_mean": float(np.mean([r["min_cluster_size"] for r in k_rows])),
                "cross_seed_ari_mean": float(ari_mean),
                "cross_seed_ari_std": float(ari_std),
            }
        )

    per_seed_df = pd.DataFrame(per_seed_rows, columns=PER_SEED_KSWEEP_COLUMNS)
    summary_df = pd.DataFrame(summary_rows, columns=SUMMARY_KSWEEP_COLUMNS)
    return per_seed_df, summary_df


def select_optimal_k(
    summary_df: pd.DataFrame,
    min_cluster_size_floor: int = DEFAULT_MIN_CLUSTER_SIZE,
    ari_stability_floor: float = DEFAULT_ARI_STABILITY_FLOOR,
) -> KSweepSelection:
    """Select optimal K deterministically using 3-tier Train-only stability/size rules."""
    required_cols = {
        "k",
        "cosine_silhouette_mean",
        "davies_bouldin_mean",
        "min_cluster_size_min",
        "cross_seed_ari_mean",
    }
    missing = sorted(required_cols - set(summary_df.columns))
    if missing:
        raise ValueError(f"summary_df missing required columns: {missing}")
    if len(summary_df) < 1:
        raise ValueError("summary_df cannot be empty")

    valid = summary_df[summary_df["cosine_silhouette_mean"].notna()].copy()
    valid = valid[np.isfinite(valid["cosine_silhouette_mean"].astype(float))].copy()
    if valid.empty:
        raise ValueError("summary_df contains no finite cosine_silhouette_mean values")

    tier1 = valid[
        (valid["min_cluster_size_min"] >= int(min_cluster_size_floor))
        & (valid["cross_seed_ari_mean"] >= float(ari_stability_floor))
    ]
    if not tier1.empty:
        eligible_ks = tuple(sorted(int(v) for v in tier1["k"].tolist()))
        max_sil = float(tier1["cosine_silhouette_mean"].max())
        near_tied = tier1[
            (max_sil - tier1["cosine_silhouette_mean"].astype(float)) <= SILHOUETTE_TIE_TOL + 1e-12
        ].copy()
        ordered = near_tied.sort_values(
            by=["cross_seed_ari_mean", "davies_bouldin_mean", "k"],
            ascending=[False, True, True],
        )
        winner = ordered.iloc[0]
        criterion = (
            "cosine_silhouette_mean_with_ari_tiebreak"
            if len(near_tied) > 1
            else "cosine_silhouette_mean"
        )
        selected_k = int(winner["k"])
        rationale = (
            f"Tier 1 strict selection chose K={selected_k} from eligible_ks={list(eligible_ks)}: "
            f"Cosine Silhouette={float(winner['cosine_silhouette_mean']):.4f}, "
            f"Cross-Seed ARI={float(winner['cross_seed_ari_mean']):.4f} (>={ari_stability_floor:.2f}), "
            f"Min Cluster Size={int(winner['min_cluster_size_min'])} (>={min_cluster_size_floor})."
        )
        return KSweepSelection(
            selected_k=selected_k,
            selection_tier="TIER1_STRICT_IDEAL",
            eligible_ks=eligible_ks,
            used_fallback=False,
            selection_criterion=criterion,
            rationale=rationale,
        )

    tier2 = valid[valid["min_cluster_size_min"] >= int(min_cluster_size_floor)].copy()
    if not tier2.empty:
        eligible_ks = tuple(sorted(int(v) for v in tier2["k"].tolist()))
        tier2["composite_score"] = (
            0.5 * tier2["cross_seed_ari_mean"].astype(float)
            + 0.5 * tier2["cosine_silhouette_mean"].astype(float)
        )
        ordered = tier2.sort_values(
            by=["composite_score", "davies_bouldin_mean", "k"],
            ascending=[False, True, True],
        )
        winner = ordered.iloc[0]
        selected_k = int(winner["k"])
        rationale = (
            f"Tier 2 size-safe fallback chose K={selected_k} from eligible_ks={list(eligible_ks)} "
            f"(no K met ARI>={ari_stability_floor:.2f}): "
            f"0.5*ARI+0.5*Sil={float(winner['composite_score']):.4f}, "
            f"Silhouette={float(winner['cosine_silhouette_mean']):.4f}, "
            f"ARI={float(winner['cross_seed_ari_mean']):.4f}, "
            f"Min Cluster Size={int(winner['min_cluster_size_min'])}."
        )
        return KSweepSelection(
            selected_k=selected_k,
            selection_tier="TIER2_SIZE_SAFE_FALLBACK",
            eligible_ks=eligible_ks,
            used_fallback=True,
            selection_criterion="composite_ari_silhouette_size_safe",
            rationale=rationale,
        )

    tier3 = valid[valid["min_cluster_size_min"] >= 2].copy()
    if tier3.empty:
        tier3 = valid[valid["min_cluster_size_min"] >= 1].copy()
    if tier3.empty:
        tier3 = valid.copy()

    eligible_ks = tuple(sorted(int(v) for v in tier3["k"].tolist()))
    ordered = tier3.sort_values(
        by=["cosine_silhouette_mean", "cross_seed_ari_mean", "k"],
        ascending=[False, False, True],
    )
    winner = ordered.iloc[0]
    selected_k = int(winner["k"])
    rationale = (
        f"Tier 3 small-fixture fallback chose K={selected_k} from eligible_ks={list(eligible_ks)} "
        f"(no K met min_cluster_size>={min_cluster_size_floor}): "
        f"Silhouette={float(winner['cosine_silhouette_mean']):.4f}, "
        f"ARI={float(winner['cross_seed_ari_mean']):.4f}, "
        f"Min Cluster Size={int(winner['min_cluster_size_min'])}."
    )
    return KSweepSelection(
        selected_k=selected_k,
        selection_tier="TIER3_SMALL_FIXTURE_FALLBACK",
        eligible_ks=eligible_ks,
        used_fallback=True,
        selection_criterion="small_fixture_cosine_silhouette",
        rationale=rationale,
    )


class SphericalKMeansClusterer:
    """Pure Spherical-equivalent K-Means++ semantic clusterer for 384-D unit vectors."""

    def __init__(
        self,
        n_clusters: int = 12,
        n_init: int = DEFAULT_N_INIT,
        seed: int = DEFAULT_SEED,
    ) -> None:
        if isinstance(n_clusters, bool) or not isinstance(n_clusters, numbers.Integral) or int(n_clusters) < 2:
            raise ValueError(f"n_clusters must be an integer >= 2, got {n_clusters!r}")
        if isinstance(n_init, bool) or not isinstance(n_init, numbers.Integral) or int(n_init) < 1:
            raise ValueError(f"n_init must be an integer >= 1, got {n_init!r}")
        if isinstance(seed, bool) or not isinstance(seed, numbers.Integral):
            raise ValueError(f"seed must be an integer, got {seed!r}")

        self.n_clusters: int = int(n_clusters)
        self.n_init: int = int(n_init)
        self.seed: int = int(seed)
        self.centroids_: np.ndarray | None = None
        self.cluster_metadata_: tuple[ClusterMetadata, ...] = ()
        self.metadata: dict[str, Any] = {}
        self.is_fitted: bool = False

    def fit(
        self,
        X_train_emb: np.ndarray,
        y_train_labels: Sequence[str],
        masked_texts: Sequence[str] | None = None,
    ) -> SphericalKMeansClusterer:
        """Fit K-Means++, renormalize centroids, sort canonically, and freeze S(d) priors."""
        set_global_seed(self.seed)
        y_idx = encode_it_labels(y_train_labels)
        X = validate_unit_embeddings(np.asarray(X_train_emb), len(y_idx))
        n_train = len(X)
        if n_train <= self.n_clusters:
            raise ValueError(
                f"Number of training vectors ({n_train}) must exceed n_clusters ({self.n_clusters})"
            )
        if masked_texts is not None and len(masked_texts) != n_train:
            raise ValueError(
                f"masked_texts length ({len(masked_texts)}) != X_train_emb rows ({n_train})"
            )

        km = KMeans(
            n_clusters=self.n_clusters,
            init="k-means++",
            n_init=self.n_init,
            random_state=self.seed,
        ).fit(X)
        raw_centroids = normalize_centroids(km.cluster_centers_)
        sims = np.clip(X.astype(np.float64) @ raw_centroids.astype(np.float64).T, -1.0, 1.0)
        raw_labels = np.argmax(sims, axis=1).astype(np.int64)

        counts = np.bincount(raw_labels, minlength=self.n_clusters)
        if int(np.min(counts)) < 1:
            raise RuntimeError(
                f"Empty cluster(s) produced after cosine reassignment: counts={counts.tolist()}"
            )

        raw_descriptors = generate_cluster_labels(
            cluster_assignments=raw_labels,
            y_labels=y_train_labels,
            masked_texts=masked_texts,
            n_clusters=self.n_clusters,
        )

        unsorted_records: list[tuple[tuple[int, int, float, str, int], int, dict[str, Any]]] = []
        for orig_cid in range(self.n_clusters):
            mask = raw_labels == orig_cid
            member_count = int(np.sum(mask))
            dept_bincount = np.bincount(y_idx[mask], minlength=len(CLASS_NAMES))
            dom_idx = int(np.argmax(dept_bincount))
            dominant_dept = CLASS_NAMES[dom_idx]
            dept_counts = {
                CLASS_NAMES[i]: int(dept_bincount[i]) for i in range(len(CLASS_NAMES))
            }
            purity = float(np.max(dept_bincount) / member_count)
            label_name = raw_descriptors[orig_cid]
            laplace_support = compute_laplace_support(dept_counts)
            sort_key = (
                CLASS_TO_IDX[dominant_dept],
                -member_count,
                -round(purity, 8),
                label_name,
                orig_cid,
            )
            unsorted_records.append(
                (
                    sort_key,
                    orig_cid,
                    {
                        "label_name": label_name,
                        "member_count": member_count,
                        "train_prior": float(member_count / n_train),
                        "dominant_dept": dominant_dept,
                        "purity": purity,
                        "dept_counts": dept_counts,
                        "laplace_support": laplace_support,
                    },
                )
            )

        unsorted_records.sort(key=lambda item: item[0])
        order = np.array([item[1] for item in unsorted_records], dtype=np.int64)
        sorted_centroids = normalize_centroids(raw_centroids[order])

        inv_perm = np.empty(self.n_clusters, dtype=np.int64)
        inv_perm[order] = np.arange(self.n_clusters, dtype=np.int64)
        sorted_labels = inv_perm[raw_labels]

        sorted_metadata: list[ClusterMetadata] = []
        for new_idx, (_, _, info) in enumerate(unsorted_records):
            sorted_metadata.append(
                ClusterMetadata(
                    cluster_index=new_idx,
                    label_name=str(info["label_name"]),
                    status="VALIDATED",
                    member_count=int(info["member_count"]),
                    train_prior=float(info["train_prior"]),
                    dominant_dept=str(info["dominant_dept"]),
                    purity=float(info["purity"]),
                    dept_counts=dict(info["dept_counts"]),
                    laplace_support=dict(info["laplace_support"]),
                )
            )

        if sum(m.member_count for m in sorted_metadata) != n_train:
            raise RuntimeError("Cluster member_count sum mismatch after canonical sort")
        if abs(sum(m.train_prior for m in sorted_metadata) - 1.0) >= 1e-9:
            raise RuntimeError("Cluster train_prior sum deviated from 1.0")

        cos_sil = float(silhouette_score(X, sorted_labels, metric="cosine"))
        db_score = float(davies_bouldin_score(X, sorted_labels))
        nmi = float(normalized_mutual_info_score(y_idx, sorted_labels))
        overall_purity = compute_cluster_purity(y_idx, sorted_labels)

        self.centroids_ = sorted_centroids
        self.cluster_metadata_ = tuple(sorted_metadata)
        self.metadata = {
            "schema_version": ARTIFACT_SCHEMA_VERSION,
            "n_clusters": int(self.n_clusters),
            "n_init": int(self.n_init),
            "seed": int(self.seed),
            "embedding_model_name": EMBEDDING_MODEL_NAME,
            "embedding_dim": int(EMBEDDING_DIM),
            "n_train": int(n_train),
            "min_cluster_size": int(min(m.member_count for m in sorted_metadata)),
            "max_cluster_size": int(max(m.member_count for m in sorted_metadata)),
            "cosine_silhouette": cos_sil,
            "davies_bouldin": db_score,
            "nmi": nmi,
            "purity": overall_purity,
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        self.is_fitted = True
        return self

    def compute_similarities(self, X_emb: np.ndarray) -> np.ndarray:
        """Compute exact (N, K) cosine similarity matrix against unit cluster centroids."""
        if not self.is_fitted or self.centroids_ is None:
            raise RuntimeError("SphericalKMeansClusterer is not fitted")
        arr = np.asarray(X_emb)
        X = validate_unit_embeddings(arr, len(arr))
        if len(X) == 0:
            return np.zeros((0, self.n_clusters), dtype=np.float64)
        return np.clip(X.astype(np.float64) @ self.centroids_.astype(np.float64).T, -1.0, 1.0)

    def predict_cluster_and_max_sim(self, X_emb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return nearest canonical cluster index (N,) and max cosine similarity (N,)."""
        sims = self.compute_similarities(X_emb)
        if len(sims) == 0:
            return np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.float64)
        indices = np.argmax(sims, axis=1).astype(np.int64)
        max_sims = np.max(sims, axis=1).astype(np.float64)
        return indices, max_sims

    def score_vector(
        self,
        vec: np.ndarray,
        tau_nov: float | None = None,
    ) -> ClusterScoreResult:
        """Score a single (384,) or (1, 384) unit vector with Phase 4 S(d) and m(x)."""
        if not self.is_fitted or self.centroids_ is None:
            raise RuntimeError("SphericalKMeansClusterer is not fitted")

        if tau_nov is not None:
            if (
                isinstance(tau_nov, bool)
                or not isinstance(tau_nov, numbers.Real)
                or not math.isfinite(float(tau_nov))
                or float(tau_nov) < -1.0
                or float(tau_nov) > 1.0
            ):
                raise ValueError(f"tau_nov must be finite in [-1.0, 1.0], got {tau_nov!r}")

        arr = np.asarray(vec)
        if arr.dtype == bool or not np.issubdtype(arr.dtype, np.number):
            raise ValueError(f"Expected numeric vector, got dtype {arr.dtype}")

        if arr.ndim == 1:
            if arr.shape != (EMBEDDING_DIM,):
                raise ValueError(f"Expected shape ({EMBEDDING_DIM},), got {arr.shape}")
            vec_1d = arr
        elif arr.ndim == 2:
            if arr.shape != (1, EMBEDDING_DIM):
                raise ValueError(f"Expected shape (1, {EMBEDDING_DIM}), got {arr.shape}")
            vec_1d = arr[0]
        else:
            raise ValueError(f"Expected 1D or 2D vector, got ndim={arr.ndim}")

        vec_f64 = vec_1d.astype(np.float64)
        if not bool(np.all(np.isfinite(vec_f64))):
            raise ValueError("Input vector contains NaN or Inf")
        norm = float(np.linalg.norm(vec_f64))
        if not bool(np.isclose(norm, 1.0, atol=1e-5)):
            raise ValueError(f"Input vector is not unit L2 normalized (norm={norm:.6g})")

        sims = np.clip(self.centroids_.astype(np.float64) @ vec_f64, -1.0, 1.0)
        c_star = int(np.argmax(sims))
        max_sim = float(sims[c_star])
        is_novel = bool(tau_nov is not None and max_sim < float(tau_nov))
        meta = self.cluster_metadata_[c_star]
        s_scores = dict(UNIFORM_DEPT_SUPPORT) if is_novel else dict(meta.laplace_support)

        return ClusterScoreResult(
            cluster_index=c_star,
            max_centroid_sim=max_sim,
            is_novel=is_novel,
            s_scores=s_scores,
            dominant_dept=meta.dominant_dept,
            cluster_label=meta.label_name,
            all_centroid_sims=tuple(float(v) for v in sims.tolist()),
        )

    def get_cluster_catalog_df(self) -> pd.DataFrame:
        """Export full canonical cluster catalog table ordered 0..K-1."""
        if not self.is_fitted:
            raise RuntimeError("SphericalKMeansClusterer is not fitted")
        rows = [meta.to_catalog_row() for meta in self.cluster_metadata_]
        return pd.DataFrame(rows, columns=CATALOG_COLUMNS)

    def save_clusters_to_db(
        self,
        conn: sqlite3.Connection,
        model_version_id: int,
        commit: bool = True,
    ) -> list[int]:
        """Atomically persist all K centroids and Laplace priors into SQLite clusters table."""
        if not self.is_fitted or self.centroids_ is None:
            raise RuntimeError("SphericalKMeansClusterer is not fitted")
        if isinstance(model_version_id, bool) or not isinstance(model_version_id, numbers.Integral):
            raise ValueError(f"model_version_id must be an integer, got {model_version_id!r}")
        mv_id = int(model_version_id)

        inserted_ids: list[int] = []
        conn.execute("SAVEPOINT sp_save_clusters")
        try:
            for meta in self.cluster_metadata_:
                centroid_blob = serialize_vector_blob(self.centroids_[meta.cluster_index])
                dept_dist_json = json.dumps(meta.laplace_support, sort_keys=True)
                cur = conn.execute(
                    """
                    INSERT INTO clusters (
                        model_version_id,
                        cluster_index,
                        label_name,
                        status,
                        dept_dist_json,
                        member_count,
                        centroid_blob
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        mv_id,
                        int(meta.cluster_index),
                        str(meta.label_name),
                        str(meta.status),
                        dept_dist_json,
                        int(meta.member_count),
                        centroid_blob,
                    ),
                )
                inserted_ids.append(int(cur.lastrowid))
            conn.execute("RELEASE SAVEPOINT sp_save_clusters")
        except Exception:
            conn.execute("ROLLBACK TO SAVEPOINT sp_save_clusters")
            conn.execute("RELEASE SAVEPOINT sp_save_clusters")
            raise

        if commit:
            conn.commit()
        return inserted_ids

    @staticmethod
    def load_centroids_from_db(
        conn: sqlite3.Connection,
        model_version_id: int,
    ) -> tuple[np.ndarray, list[dict[str, Any]]]:
        """Load and validate ordered unit centroids and cluster rows from SQLite."""
        if isinstance(model_version_id, bool) or not isinstance(model_version_id, numbers.Integral):
            raise ValueError(f"model_version_id must be an integer, got {model_version_id!r}")
        mv_id = int(model_version_id)

        rows = conn.execute(
            """
            SELECT cluster_id, cluster_index, label_name, status,
                   dept_dist_json, member_count, centroid_blob
            FROM clusters
            WHERE model_version_id = ?
            ORDER BY cluster_index ASC
            """,
            (mv_id,),
        ).fetchall()
        if not rows:
            raise ValueError(f"No clusters found in database for model_version_id={mv_id}")

        vectors: list[np.ndarray] = []
        parsed_rows: list[dict[str, Any]] = []
        for row in rows:
            vec = deserialize_vector_blob(bytes(row["centroid_blob"]))
            vectors.append(vec)
            parsed_rows.append(
                {
                    "cluster_id": int(row["cluster_id"]),
                    "cluster_index": int(row["cluster_index"]),
                    "label_name": str(row["label_name"]),
                    "status": str(row["status"]),
                    "dept_dist": json.loads(str(row["dept_dist_json"])),
                    "member_count": int(row["member_count"]),
                }
            )

        centroids = validate_unit_embeddings(
            np.vstack(vectors).astype(EMBEDDING_DTYPE),
            len(parsed_rows),
        )
        return centroids, parsed_rows

    def save(self, path: Path | str) -> Path:
        """Atomically persist lightweight centroids and metadata (< 200 KB) to disk."""
        if not self.is_fitted or self.centroids_ is None:
            raise RuntimeError("Cannot save an unfitted SphericalKMeansClusterer")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(".tmp.joblib")
        payload = {
            "metadata": dict(self.metadata),
            "centroids": np.asarray(self.centroids_, dtype=EMBEDDING_DTYPE),
            "cluster_metadata": [m.to_dict() for m in self.cluster_metadata_],
        }
        joblib.dump(payload, tmp_path)
        os.replace(tmp_path, out_path)
        return out_path

    @classmethod
    def load(cls, path: Path | str) -> SphericalKMeansClusterer:
        """Load persisted SphericalKMeansClusterer and verify schema and unit centroids."""
        payload = joblib.load(Path(path))
        if (
            not isinstance(payload, dict)
            or "metadata" not in payload
            or "centroids" not in payload
            or "cluster_metadata" not in payload
        ):
            raise ValueError("Invalid SphericalKMeansClusterer artifact structure")

        meta = payload["metadata"]
        if not isinstance(meta, dict):
            raise ValueError("Invalid artifact metadata type")
        if meta.get("schema_version") != ARTIFACT_SCHEMA_VERSION:
            raise ValueError(
                f"Incompatible schema_version '{meta.get('schema_version')}', "
                f"expected '{ARTIFACT_SCHEMA_VERSION}'"
            )
        if meta.get("embedding_model_name") != EMBEDDING_MODEL_NAME:
            raise ValueError(
                f"Embedding model mismatch: artifact has '{meta.get('embedding_model_name')}', "
                f"expected '{EMBEDDING_MODEL_NAME}'"
            )

        raw_centroids = np.asarray(payload["centroids"])
        n_clusters = int(meta["n_clusters"])
        centroids = validate_unit_embeddings(raw_centroids, n_clusters)

        raw_cluster_meta = payload["cluster_metadata"]
        if not isinstance(raw_cluster_meta, list) or len(raw_cluster_meta) != n_clusters:
            raise ValueError(
                f"cluster_metadata length ({len(raw_cluster_meta) if isinstance(raw_cluster_meta, list) else 'invalid'}) "
                f"!= n_clusters ({n_clusters})"
            )

        instance = cls(
            n_clusters=n_clusters,
            n_init=int(meta["n_init"]),
            seed=int(meta["seed"]),
        )
        instance.centroids_ = centroids
        instance.cluster_metadata_ = tuple(
            ClusterMetadata.from_dict(item) for item in raw_cluster_meta
        )
        instance.metadata = dict(meta)
        instance.is_fitted = True
        return instance
