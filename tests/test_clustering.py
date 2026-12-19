"""Adversarial unit and SQLite persistence tests for core/clustering.py."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from config.settings import IT_DEPARTMENTS
from core.calibration import CLASS_TO_IDX
from core.clustering import (
    ARTIFACT_SCHEMA_VERSION,
    PER_SEED_KSWEEP_COLUMNS,
    SUMMARY_KSWEEP_COLUMNS,
    UNIFORM_DEPT_SUPPORT,
    SphericalKMeansClusterer,
    compute_laplace_support,
    generate_cluster_labels,
    normalize_centroids,
    run_k_sweep,
    select_optimal_k,
)
from core.db import db_session, init_database
from core.embedder import EMBEDDING_DIM, EMBEDDING_MODEL_NAME, VECTOR_BLOB_BYTES
from core.seeds import SEEDS


def _make_six_cluster_unit_dataset(
    samples_per_cluster: int = 20,
    seed: int = 42,
) -> tuple[np.ndarray, list[str], list[str], np.ndarray]:
    """Build deterministic 6-cluster (2 per IT dept) 384-D unit-vector dataset."""
    rng = np.random.default_rng(seed)
    anchors: list[np.ndarray] = []
    # Build 6 mutually orthogonal 384-D unit directions across disjoint blocks
    for c_idx in range(6):
        base = np.zeros(EMBEDDING_DIM, dtype=np.float64)
        start = c_idx * 40
        base[start : start + 40] = 1.0
        base /= np.linalg.norm(base)
        anchors.append(base)

    dept_texts = [
        ("IT_ACCESS", "sso okta login password lockout access denied"),
        ("IT_ACCESS", "active directory mfa token enrollment failed"),
        ("NETWORK", "corporate vpn tunnel drops every five minutes"),
        ("NETWORK", "internal dns resolution timeout vlan routing"),
        ("APPLICATION", "desktop billing erp invoice export crash error"),
        ("APPLICATION", "crm customer form throws null exception"),
    ]

    vectors: list[np.ndarray] = []
    labels: list[str] = []
    texts: list[str] = []
    for c_idx, (dept, phrase) in enumerate(dept_texts):
        for n in range(samples_per_cluster):
            noise = rng.normal(loc=0.0, scale=0.025, size=EMBEDDING_DIM)
            vec = anchors[c_idx] + noise
            vec /= np.linalg.norm(vec)
            vectors.append(vec.astype(np.float32))
            labels.append(dept)
            texts.append(f"{phrase} ticket_{c_idx}_{n}")

    X = np.vstack(vectors).astype(np.float32)
    return X, labels, texts, np.vstack(anchors).astype(np.float32)


def test_centroids_renormalized_exact_unit_norm_and_train_serving_consistency() -> None:
    """Fitted centroids must be exact unit float32 and match score_vector assignments 100%."""
    X, y, texts, _ = _make_six_cluster_unit_dataset(samples_per_cluster=20, seed=42)
    clusterer = SphericalKMeansClusterer(n_clusters=6, n_init=20, seed=42).fit(X, y, texts)

    assert clusterer.centroids_ is not None
    assert clusterer.centroids_.dtype == np.float32
    assert clusterer.centroids_.shape == (6, EMBEDDING_DIM)
    norms = np.linalg.norm(clusterer.centroids_, axis=1)
    assert np.all(np.abs(norms - 1.0) < 1e-5)

    catalog = clusterer.get_cluster_catalog_df()
    rescored_counts = np.zeros(6, dtype=np.int64)
    for row_idx in range(len(X)):
        res = clusterer.score_vector(X[row_idx])
        rescored_counts[res.cluster_index] += 1

    assert rescored_counts.tolist() == catalog["member_count"].tolist()


def test_canonical_cluster_ordering_is_deterministic_and_grouped_by_dept() -> None:
    """Canonical ordering sorts by IT_ACCESS -> NETWORK -> APPLICATION and descending size."""
    X, y, texts, _ = _make_six_cluster_unit_dataset(samples_per_cluster=20, seed=7)
    c1 = SphericalKMeansClusterer(n_clusters=6, n_init=20, seed=42).fit(X, y, texts)
    c2 = SphericalKMeansClusterer(n_clusters=6, n_init=20, seed=42).fit(X, y, texts)

    assert c1.centroids_ is not None and c2.centroids_ is not None
    assert np.array_equal(c1.centroids_, c2.centroids_)
    assert c1.cluster_metadata_ == c2.cluster_metadata_

    dept_order = [CLASS_TO_IDX[m.dominant_dept] for m in c1.cluster_metadata_]
    assert dept_order == sorted(dept_order)
    for dept in IT_DEPARTMENTS:
        dept_sizes = [m.member_count for m in c1.cluster_metadata_ if m.dominant_dept == dept]
        assert dept_sizes == sorted(dept_sizes, reverse=True)


def test_laplace_support_exact_hand_calculation_and_strict_positivity() -> None:
    """Verify exact Laplace S(d) = (N_d + 1) / (N + 3) and strict input checks."""
    support = compute_laplace_support({"IT_ACCESS": 10, "NETWORK": 0, "APPLICATION": 2})
    assert np.isclose(support["IT_ACCESS"], 11.0 / 15.0, atol=1e-12)
    assert np.isclose(support["NETWORK"], 1.0 / 15.0, atol=1e-12)
    assert np.isclose(support["APPLICATION"], 3.0 / 15.0, atol=1e-12)
    assert all(v > 0.0 for v in support.values())
    assert abs(sum(support.values()) - 1.0) < 1e-12

    with pytest.raises(ValueError):
        compute_laplace_support({"IT_ACCESS": -1, "NETWORK": 0, "APPLICATION": 2})
    with pytest.raises(ValueError):
        compute_laplace_support({"IT_ACCESS": 1, "NETWORK": 2})
    with pytest.raises(ValueError):
        compute_laplace_support({"IT_ACCESS": True, "NETWORK": 0, "APPLICATION": 2})  # type: ignore[dict-item]


def test_train_priors_sum_to_one_and_match_member_counts() -> None:
    """Cluster catalog member_counts sum to N=120 and train_priors sum to 1.0."""
    X, y, texts, _ = _make_six_cluster_unit_dataset(samples_per_cluster=20, seed=42)
    clusterer = SphericalKMeansClusterer(n_clusters=6, n_init=20, seed=42).fit(X, y, texts)
    catalog = clusterer.get_cluster_catalog_df()

    assert int(catalog["member_count"].sum()) == 120
    assert abs(float(catalog["train_prior"].sum()) - 1.0) < 1e-9
    for _, row in catalog.iterrows():
        assert np.isclose(row["train_prior"], row["member_count"] / 120.0, atol=1e-12)


def test_score_vector_known_vs_novel_uniform_fallback_and_strict_boundary() -> None:
    """Novelty flag uses strict < tau_nov and overrides s_scores to uniform 1/3."""
    X, y, texts, _ = _make_six_cluster_unit_dataset(samples_per_cluster=20, seed=42)
    clusterer = SphericalKMeansClusterer(n_clusters=6, n_init=20, seed=42).fit(X, y, texts)

    # Known vector close to cluster 0
    known_res = clusterer.score_vector(X[0], tau_nov=0.50)
    assert not known_res.is_novel
    expected_laplace = clusterer.cluster_metadata_[known_res.cluster_index].laplace_support
    assert known_res.s_scores == expected_laplace

    # Orthogonal novel vector sitting outside the first 240 dims used by the 6 clusters
    novel_vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    novel_vec[300:] = 1.0
    novel_vec = (novel_vec / np.linalg.norm(novel_vec)).astype(np.float32)
    novel_res = clusterer.score_vector(novel_vec, tau_nov=0.50)
    assert novel_res.is_novel
    for dept in IT_DEPARTMENTS:
        assert abs(novel_res.s_scores[dept] - UNIFORM_DEPT_SUPPORT[dept]) < 1e-9

    # Strict < inequality boundary: tau_nov == max_centroid_sim -> NOT novel
    boundary_res = clusterer.score_vector(X[0], tau_nov=known_res.max_centroid_sim)
    assert not boundary_res.is_novel


def test_run_k_sweep_peaks_at_true_k_and_computes_exact_10_seed_pairs() -> None:
    """K-sweep over 5 seeds computes C(5,2)=10 ARI pairs and peaks cleanly at K=6."""
    X, y, _, _ = _make_six_cluster_unit_dataset(samples_per_cluster=20, seed=42)
    per_seed_df, summary_df = run_k_sweep(
        X,
        y,
        k_values=[3, 6, 9],
        seeds=SEEDS,
        n_init=10,
    )

    assert per_seed_df.columns.tolist() == PER_SEED_KSWEEP_COLUMNS
    assert summary_df.columns.tolist() == SUMMARY_KSWEEP_COLUMNS
    assert len(per_seed_df) == 3 * len(SEEDS)
    assert len(summary_df) == 3
    assert set(summary_df["n_ari_pairs"].tolist()) == {10}

    row_k6 = summary_df.loc[summary_df["k"] == 6].iloc[0]
    best_sil_k = int(summary_df.loc[summary_df["cosine_silhouette_mean"].idxmax(), "k"])
    assert best_sil_k == 6
    assert float(row_k6["cross_seed_ari_mean"]) > 0.90


def test_select_optimal_k_all_three_tiers_and_tiebreak() -> None:
    """Verify Tier 1 (with 0.005 Silhouette ARI tiebreak), Tier 2, and Tier 3 fallbacks."""
    # Tier 1: K=6 and K=9 within 0.005 Silhouette, K=9 wins by higher cross_seed_ari_mean
    df_t1 = pd.DataFrame(
        [
            {"k": 6, "cosine_silhouette_mean": 0.450, "davies_bouldin_mean": 1.1, "min_cluster_size_min": 18, "cross_seed_ari_mean": 0.78},
            {"k": 9, "cosine_silhouette_mean": 0.447, "davies_bouldin_mean": 1.2, "min_cluster_size_min": 16, "cross_seed_ari_mean": 0.92},
            {"k": 12, "cosine_silhouette_mean": 0.600, "davies_bouldin_mean": 0.8, "min_cluster_size_min": 10, "cross_seed_ari_mean": 0.95},
        ]
    )
    sel1 = select_optimal_k(df_t1)
    assert sel1.selection_tier == "TIER1_STRICT_IDEAL"
    assert not sel1.used_fallback
    assert sel1.selected_k == 9
    assert sel1.eligible_ks == (6, 9)

    # Tier 2: all size-safe Ks have ARI < 0.70
    df_t2 = pd.DataFrame(
        [
            {"k": 6, "cosine_silhouette_mean": 0.30, "davies_bouldin_mean": 1.4, "min_cluster_size_min": 20, "cross_seed_ari_mean": 0.50},
            {"k": 9, "cosine_silhouette_mean": 0.42, "davies_bouldin_mean": 1.1, "min_cluster_size_min": 16, "cross_seed_ari_mean": 0.66},
            {"k": 12, "cosine_silhouette_mean": 0.55, "davies_bouldin_mean": 0.9, "min_cluster_size_min": 8, "cross_seed_ari_mean": 0.85},
        ]
    )
    sel2 = select_optimal_k(df_t2)
    assert sel2.selection_tier == "TIER2_SIZE_SAFE_FALLBACK"
    assert sel2.used_fallback
    assert sel2.selected_k == 9

    # Tier 3: no K meets min_cluster_size_min >= 15
    df_t3 = pd.DataFrame(
        [
            {"k": 6, "cosine_silhouette_mean": 0.52, "davies_bouldin_mean": 0.9, "min_cluster_size_min": 8, "cross_seed_ari_mean": 0.88},
            {"k": 9, "cosine_silhouette_mean": 0.40, "davies_bouldin_mean": 1.2, "min_cluster_size_min": 5, "cross_seed_ari_mean": 0.91},
        ]
    )
    sel3 = select_optimal_k(df_t3)
    assert sel3.selection_tier == "TIER3_SMALL_FIXTURE_FALLBACK"
    assert sel3.used_fallback
    assert sel3.selected_k == 6


def test_sqlite_clusters_blob_persistence_reload_and_duplicate_version_guard(
    tmp_path: Path,
) -> None:
    """Save K centroids as 1536-byte BLOBs, reload bit-identically, and block overwrites."""
    db_path = tmp_path / "clustering_test.db"
    init_database(db_path)

    X, y, texts, _ = _make_six_cluster_unit_dataset(samples_per_cluster=20, seed=42)
    clusterer = SphericalKMeansClusterer(n_clusters=6, n_init=20, seed=42).fit(X, y, texts)
    assert clusterer.centroids_ is not None

    with db_session(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO model_versions (
                version_tag, embedding_model, classifier_type, calibrator_type,
                clustering_k, alpha, beta, gamma,
                tau_high, tau_margin, tau_multi, tau_conflict, tau_sop, tau_novelty,
                rule_version, val_macro_f1, val_aurc, val_ece, is_active
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "v1_test_cluster",
                EMBEDDING_MODEL_NAME,
                "LINEAR_SVM",
                "PLATT_SIGMOID_CV5",
                6,
                0.5,
                0.3,
                0.2,
                0.80,
                0.15,
                0.10,
                0.25,
                0.55,
                0.45,
                "rules_v1",
                0.90,
                0.05,
                0.03,
                1,
            ),
        )
        mv_id = int(cur.lastrowid)

        cluster_ids = clusterer.save_clusters_to_db(conn, mv_id, commit=False)
        assert len(cluster_ids) == 6

        raw_blobs = conn.execute(
            "SELECT centroid_blob FROM clusters WHERE model_version_id = ? ORDER BY cluster_index ASC",
            (mv_id,),
        ).fetchall()
        assert len(raw_blobs) == 6
        assert all(len(bytes(r["centroid_blob"])) == VECTOR_BLOB_BYTES for r in raw_blobs)

        reloaded_centroids, reloaded_rows = SphericalKMeansClusterer.load_centroids_from_db(
            conn, mv_id
        )
        assert np.array_equal(reloaded_centroids, clusterer.centroids_)
        assert [r["cluster_index"] for r in reloaded_rows] == list(range(6))

        with pytest.raises(sqlite3.IntegrityError):
            clusterer.save_clusters_to_db(conn, mv_id, commit=False)

        with pytest.raises(ValueError, match="No clusters found"):
            SphericalKMeansClusterer.load_centroids_from_db(conn, 99999)


def test_save_load_joblib_bit_identical_and_tiny_artifact_under_200kb(
    tmp_path: Path,
) -> None:
    """Saved joblib artifact stays < 200 KB and reloads with identical scoring."""
    X, y, texts, _ = _make_six_cluster_unit_dataset(samples_per_cluster=20, seed=42)
    clusterer = SphericalKMeansClusterer(n_clusters=6, n_init=20, seed=42).fit(X, y, texts)

    out_path = tmp_path / "clusterer.joblib"
    clusterer.save(out_path)
    assert out_path.exists()
    assert out_path.stat().st_size < 200 * 1024

    reloaded = SphericalKMeansClusterer.load(out_path)
    assert reloaded.centroids_ is not None and clusterer.centroids_ is not None
    assert np.array_equal(reloaded.centroids_, clusterer.centroids_)
    assert reloaded.score_vector(X[3], tau_nov=0.4) == clusterer.score_vector(X[3], tau_nov=0.4)
    pd.testing.assert_frame_equal(
        reloaded.get_cluster_catalog_df(),
        clusterer.get_cluster_catalog_df(),
    )


def test_generate_cluster_labels_excludes_pii_placeholders_and_is_deterministic() -> None:
    """Cluster descriptor builder must never emit PII placeholder tokens."""
    assignments = np.array([0, 0, 1, 1], dtype=np.int64)
    y_labels = ["NETWORK", "NETWORK", "IT_ACCESS", "IT_ACCESS"]
    masked_texts = [
        "[PASSWORD] [AUTH_TOKEN] [IP_ADDR] vpn tunnel drops",
        "[EMP_ID] [PHONE] [EMAIL] vpn tunnel timeout",
        "[PASSWORD] okta account locked login",
        "[AUTH_TOKEN] okta mfa prompt failed",
    ]

    labels_a = generate_cluster_labels(assignments, y_labels, masked_texts, n_clusters=2)
    labels_b = generate_cluster_labels(assignments, y_labels, masked_texts, n_clusters=2)
    assert labels_a == labels_b

    for desc in labels_a.values():
        lowered = desc.lower()
        for banned in ("password", "auth_token", "ip_addr", "emp_id", "phone", "email"):
            assert banned not in lowered


def test_rejects_non_it_labels_and_unnormalized_embeddings() -> None:
    """Both fit and run_k_sweep must reject NON_IT labels and non-unit vectors."""
    X, y, _, _ = _make_six_cluster_unit_dataset(samples_per_cluster=10, seed=42)
    y_bad = list(y)
    y_bad[0] = "NON_IT"

    with pytest.raises(ValueError):
        SphericalKMeansClusterer(n_clusters=3, n_init=5, seed=42).fit(X, y_bad)

    X_bad = X.copy()
    X_bad[0] *= 3.0
    with pytest.raises(ValueError, match="unit L2 normalized"):
        SphericalKMeansClusterer(n_clusters=3, n_init=5, seed=42).fit(X_bad, y)

    with pytest.raises(ValueError):
        run_k_sweep(X, y_bad, k_values=[3], seeds=[42], n_init=5)


def test_unfitted_methods_raise_runtime_error(tmp_path: Path) -> None:
    """Calling inference or export methods before fit() must raise RuntimeError."""
    clusterer = SphericalKMeansClusterer(n_clusters=4)
    vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    vec[0] = 1.0

    with pytest.raises(RuntimeError):
        clusterer.compute_similarities(vec.reshape(1, -1))
    with pytest.raises(RuntimeError):
        clusterer.predict_cluster_and_max_sim(vec.reshape(1, -1))
    with pytest.raises(RuntimeError):
        clusterer.score_vector(vec)
    with pytest.raises(RuntimeError):
        clusterer.get_cluster_catalog_df()
    with pytest.raises(RuntimeError):
        with sqlite3.connect(str(tmp_path / "empty.db")) as conn:
            clusterer.save_clusters_to_db(conn, 1)
    with pytest.raises(RuntimeError):
        clusterer.save(tmp_path / "unfitted.joblib")


def test_load_rejects_tampered_schema_version_or_embedding_model(tmp_path: Path) -> None:
    """Tampered schema_version or embedding_model_name must fail fast on load()."""
    X, y, texts, _ = _make_six_cluster_unit_dataset(samples_per_cluster=10, seed=42)
    clusterer = SphericalKMeansClusterer(n_clusters=6, n_init=10, seed=42).fit(X, y, texts)
    artifact = tmp_path / "valid.joblib"
    clusterer.save(artifact)

    payload = joblib.load(artifact)
    bad_schema = dict(payload)
    bad_schema["metadata"] = {**payload["metadata"], "schema_version": "tampered_v99"}
    bad_schema_path = tmp_path / "bad_schema.joblib"
    joblib.dump(bad_schema, bad_schema_path)
    with pytest.raises(ValueError, match="schema_version"):
        SphericalKMeansClusterer.load(bad_schema_path)

    bad_model = dict(payload)
    bad_model["metadata"] = {**payload["metadata"], "embedding_model_name": "bge-small"}
    bad_model_path = tmp_path / "bad_model.joblib"
    joblib.dump(bad_model, bad_model_path)
    with pytest.raises(ValueError, match="Embedding model mismatch"):
        SphericalKMeansClusterer.load(bad_model_path)

    assert ARTIFACT_SCHEMA_VERSION == payload["metadata"]["schema_version"]


def test_normalize_centroids_rejects_zero_vector_nan_and_wrong_dim() -> None:
    """normalize_centroids must reject zero rows, NaNs, and wrong dimensions."""
    zero_mat = np.zeros((2, EMBEDDING_DIM), dtype=np.float32)
    with pytest.raises(ValueError, match="near-zero centroid"):
        normalize_centroids(zero_mat)

    nan_mat = np.ones((2, EMBEDDING_DIM), dtype=np.float32)
    nan_mat[1, 5] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        normalize_centroids(nan_mat)

    wrong_dim = np.ones((2, 128), dtype=np.float32)
    with pytest.raises(ValueError, match="384"):
        normalize_centroids(wrong_dim)


def test_invalid_init_and_k_sweep_bounds_raise_value_error() -> None:
    """Invalid init args and invalid K-sweep grids must raise ValueError."""
    with pytest.raises(ValueError):
        SphericalKMeansClusterer(n_clusters=1)
    with pytest.raises(ValueError):
        SphericalKMeansClusterer(n_clusters=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SphericalKMeansClusterer(n_clusters=4, n_init=0)

    X, y, _, _ = _make_six_cluster_unit_dataset(samples_per_cluster=4, seed=42)
    with pytest.raises(ValueError):
        run_k_sweep(X, y, k_values=[], seeds=[42], n_init=5)
    with pytest.raises(ValueError):
        run_k_sweep(X, y, k_values=[1, 3], seeds=[42], n_init=5)
    with pytest.raises(ValueError):
        run_k_sweep(X, y, k_values=[3, 3], seeds=[42], n_init=5)
    with pytest.raises(ValueError):
        run_k_sweep(X, y, k_values=[len(X)], seeds=[42], n_init=5)
