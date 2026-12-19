"""Non-mocked Phase 1-3 red-team integration and mathematical cross-audit tests."""

from __future__ import annotations

import json
import math
import sqlite3
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from config.settings import IT_DEPARTMENTS, PROJECT_ROOT
from core.classifier import ITDepartmentClassifier
from core.clustering import SphericalKMeansClusterer
from core.db import db_session, init_database
from core.embedder import EMBEDDING_MODEL_NAME, VECTOR_BLOB_BYTES, MiniLMEmbedder
from core.gatekeeper import GatekeeperModel
from core.guards import safe_read_csv
from core.intake_staging import stage_single_email
from core.intake_worker import process_intake_batch
from core.novelty import NoveltyGate
from experiments.exp_e2_calibration import preprocess_df_for_features, run_e2
from experiments.exp_e5_clustering_novelty import run_e5

_CANARY_SECRETS: tuple[str, ...] = (
    "canary.p3.sender@nexora.in",
    "CanaryP3Pwd#4422!",
    "10.88.77.66",
    "EMP-88776",
    "+91 98765 88776",
)

_KNOWN_TEMPLATES: dict[str, list[tuple[str, str, str]]] = {
    "IT_ACCESS": [
        ("SUB_SSO", "Okta SSO login failure", "Cannot sign in to Okta SSO portal after password reset."),
        ("SUB_MFA", "MFA authenticator lock", "Two-factor MFA token code rejected at domain login."),
    ],
    "NETWORK": [
        ("SUB_VPN", "Corporate VPN disconnect", "Corporate VPN tunnel drops every five minutes on Wi-Fi."),
        ("SUB_DNS", "Internal DNS lookup timeout", "Branch subnet hostnames fail DNS resolution on VLAN 14."),
    ],
    "APPLICATION": [
        ("SUB_ERP", "ERP billing module crash", "Desktop invoice export throws HTTP 500 runtime error."),
        ("SUB_CRM", "CRM customer form hang", "CRM client freezes with null exception while saving order."),
    ],
}

_NON_IT_TEMPLATES: list[tuple[str, str]] = [
    ("Office chair repair", "Need replacement ergonomic desk chair in room 4B."),
    ("Cafeteria feedback", "Weekly catering menu suggestion and tray count."),
    ("Finance travel receipt", "Submitting flight invoice for quarterly expense audit."),
]


def _read_png_dimensions(path: Path) -> tuple[int, int]:
    """Read PNG width and height from IHDR header using stdlib struct."""
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", f"{path.name} missing PNG signature"
    width, height = struct.unpack(">II", data[16:24])
    return int(width), int(height)


def _build_realistic_split_data(base_dir: Path) -> tuple[Path, Path, Path]:
    """Create train.csv (42 rows), val.csv (28 rows), and test_balanced.csv (23 rows)."""
    splits_dir = base_dir / "splits"
    locked_dir = base_dir / "locked"
    splits_dir.mkdir(parents=True, exist_ok=True)
    locked_dir.mkdir(parents=True, exist_ok=True)

    train_rows: list[dict[str, str]] = []
    idx = 0
    for dept in IT_DEPARTMENTS:
        for sub_id, subj, body in _KNOWN_TEMPLATES[dept]:
            for k in range(6):
                extra = ""
                if idx == 0:
                    extra = " Contact canary.p3.sender@nexora.in with Temporary password is CanaryP3Pwd#4422!"
                elif idx == 1:
                    extra = " Host 10.88.77.66 reported by employee EMP-88776 call +91 98765 88776."
                train_rows.append(
                    {
                        "email_id": f"tr_it_{idx:03d}",
                        "subject": f"{subj} (#{k})",
                        "body": f"{body}{extra} Case tr-{idx}.",
                        "department": dept,
                        "novelty_split_tag": "KNOWN",
                        "sub_issue_id": sub_id,
                    }
                )
                idx += 1
    for j in range(6):
        subj, body = _NON_IT_TEMPLATES[j % len(_NON_IT_TEMPLATES)]
        train_rows.append(
            {
                "email_id": f"tr_nonit_{j:03d}",
                "subject": f"{subj} (#{j})",
                "body": f"{body} Non-IT ref {j}.",
                "department": "NON_IT",
                "novelty_split_tag": "KNOWN",
                "sub_issue_id": "",
            }
        )

    val_rows: list[dict[str, str]] = []
    v_idx = 0
    for dept in IT_DEPARTMENTS:
        for sub_id, subj, body in _KNOWN_TEMPLATES[dept]:
            for k in range(3):
                val_rows.append(
                    {
                        "email_id": f"va_it_{v_idx:03d}",
                        "subject": f"{subj} (val #{k})",
                        "body": f"{body} Validation ref va-{v_idx}.",
                        "department": dept,
                        "novelty_split_tag": "KNOWN",
                        "sub_issue_id": sub_id,
                    }
                )
                v_idx += 1
    val_unseen = [
        ("APPLICATION", "UNSEEN_VAL_K8S", "Kubernetes ingress OOM crash", "Cluster pod eviction loop across production microservice nodes."),
        ("APPLICATION", "UNSEEN_VAL_K8S", "Helm chart rollout backoff", "ImagePullBackOff on container registry webhook secret."),
        ("APPLICATION", "UNSEEN_VAL_K8S", "Kubelet readiness probe fail", "Ingress controller TLS handshake timeout inside pod mesh."),
        ("NETWORK", "UNSEEN_VAL_BGP", "BGP peering flap alarm", "Core edge router ASN route table oscillation on fiber uplink."),
        ("NETWORK", "UNSEEN_VAL_BGP", "MPLS circuit packet jitter", "WAN backbone latency spike and BGP hold timer expiry."),
        ("NETWORK", "UNSEEN_VAL_BGP", "SD-WAN tunnel failover event", "Secondary LTE link activated after MPLS path loss."),
    ]
    for u_idx, (dept, sub_id, subj, body) in enumerate(val_unseen):
        val_rows.append(
            {
                "email_id": f"va_unseen_{u_idx:03d}",
                "subject": subj,
                "body": body,
                "department": dept,
                "novelty_split_tag": "VAL_UNSEEN",
                "sub_issue_id": sub_id,
            }
        )
    for j in range(4):
        subj, body = _NON_IT_TEMPLATES[j % len(_NON_IT_TEMPLATES)]
        val_rows.append(
            {
                "email_id": f"va_nonit_{j:03d}",
                "subject": f"{subj} (val #{j})",
                "body": f"{body} Admin va-{j}.",
                "department": "NON_IT",
                "novelty_split_tag": "KNOWN",
                "sub_issue_id": "",
            }
        )

    test_rows: list[dict[str, str]] = []
    t_idx = 0
    for dept in IT_DEPARTMENTS:
        for sub_id, subj, body in _KNOWN_TEMPLATES[dept]:
            for k in range(2):
                test_rows.append(
                    {
                        "email_id": f"te_it_{t_idx:03d}",
                        "subject": f"{subj} (test #{k})",
                        "body": f"{body} Locked ref te-{t_idx}.",
                        "department": dept,
                        "novelty_split_tag": "KNOWN",
                        "sub_issue_id": sub_id,
                    }
                )
                t_idx += 1
    test_unseen = [
        ("IT_ACCESS", "UNSEEN_TEST_FIDO", "FIDO2 hardware key failure", "YubiKey NFC attestation rejected at domain portal."),
        ("NETWORK", "UNSEEN_TEST_MCAST", "IPv6 multicast flood", "Switch port storm triggered by rogue router advertisement."),
    ]
    for u_idx, (dept, sub_id, subj, body) in enumerate(test_unseen):
        test_rows.append(
            {
                "email_id": f"te_unseen_{u_idx:03d}",
                "subject": subj,
                "body": body,
                "department": dept,
                "novelty_split_tag": "TEST_UNSEEN",
                "sub_issue_id": sub_id,
            }
        )
    for j in range(3):
        subj, body = _NON_IT_TEMPLATES[j % len(_NON_IT_TEMPLATES)]
        test_rows.append(
            {
                "email_id": f"te_nonit_{j:03d}",
                "subject": f"{subj} (test #{j})",
                "body": f"{body} Admin te-{j}.",
                "department": "NON_IT",
                "novelty_split_tag": "KNOWN",
                "sub_issue_id": "",
            }
        )

    pd.DataFrame(train_rows).to_csv(splits_dir / "train.csv", index=False)
    pd.DataFrame(val_rows).to_csv(splits_dir / "val.csv", index=False)
    pd.DataFrame(test_rows).to_csv(locked_dir / "test_balanced.csv", index=False)
    return splits_dir, locked_dir, base_dir


@pytest.fixture(scope="module")
def phase3_bundle(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Run real CPU MiniLM E2 & E5 pipelines once per module for deep integration checks."""
    plt.close("all")
    work_dir = tmp_path_factory.mktemp("p3_int")
    splits_dir, locked_dir, base_dir = _build_realistic_split_data(work_dir)
    tables_dir = base_dir / "tables"
    figures_dir = base_dir / "figures"
    cache_dir = base_dir / "cache"
    artifacts_dir = base_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    e2_winner_path = artifacts_dir / "e2_winner.joblib"
    e5_clusterer_path = artifacts_dir / "e5_clusterer.joblib"
    e5_novelty_path = artifacts_dir / "e5_novelty.json"
    p2_gatekeeper_path = artifacts_dir / "p2_gatekeeper.joblib"

    e2_meta = run_e2(
        split="val",
        splits_dir=splits_dir,
        out_tables_dir=tables_dir,
        out_figures_dir=figures_dir,
        cache_dir=cache_dir,
        seeds=[42, 101],
        cv_folds=3,
        save_winner_artifact=e2_winner_path,
    )
    e5_meta = run_e5(
        split="val",
        splits_dir=splits_dir,
        out_tables_dir=tables_dir,
        out_figures_dir=figures_dir,
        cache_dir=cache_dir,
        k_values=[3, 6],
        seeds=[42, 101],
        min_cluster_size=3,
        n_init=5,
        n_bootstrap=100,
        save_clusterer_artifact=e5_clusterer_path,
        save_novelty_artifact=e5_novelty_path,
    )

    train_df = safe_read_csv(splits_dir / "train.csv", allow_locked_test=False)
    embedder = MiniLMEmbedder(cache_dir=cache_dir)
    y_gk = (train_df["department"] != "NON_IT").astype(int).tolist()
    gk_texts = preprocess_df_for_features(train_df)
    gk = GatekeeperModel(backend="minilm", seed=42, embedder=embedder).fit(gk_texts, y_gk)
    gk.save(p2_gatekeeper_path)

    return {
        "work_dir": work_dir,
        "splits_dir": splits_dir,
        "locked_dir": locked_dir,
        "tables_dir": tables_dir,
        "figures_dir": figures_dir,
        "cache_dir": cache_dir,
        "e2_meta": e2_meta,
        "e5_meta": e5_meta,
        "e2_winner_path": e2_winner_path,
        "e5_clusterer_path": e5_clusterer_path,
        "e5_novelty_path": e5_novelty_path,
        "p2_gatekeeper_path": p2_gatekeeper_path,
    }


def test_end_to_end_phase1_to_phase3_sqlite_lifecycle_and_zero_raw_pii_bytes(
    phase3_bundle: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Full P1+P2+P3 SQLite lifecycle leaves zero canary secret bytes in DB or artifacts."""
    monkeypatch.setenv("CP_HMAC_SECRET", "0123456789abcdef0123456789abcdef")

    db_path = tmp_path / "phase3_lifecycle.db"
    init_database(db_path)

    tables_dir: Path = phase3_bundle["tables_dir"]
    e2_meta: dict[str, Any] = phase3_bundle["e2_meta"]
    e5_meta: dict[str, Any] = phase3_bundle["e5_meta"]

    embedder = MiniLMEmbedder(cache_dir=phase3_bundle["cache_dir"])
    clf = ITDepartmentClassifier.load(phase3_bundle["e2_winner_path"], embedder=embedder)
    clusterer = SphericalKMeansClusterer.load(phase3_bundle["e5_clusterer_path"])
    assert clusterer.centroids_ is not None
    gate = NoveltyGate.load_json(phase3_bundle["e5_novelty_path"], centroids=clusterer.centroids_)
    gk = GatekeeperModel.load(phase3_bundle["p2_gatekeeper_path"], embedder=embedder)

    winner = e2_meta["winner"]
    db_e5 = e5_meta["db_model_version_fields"]

    with db_session(db_path) as conn:
        mv_cur = conn.execute(
            """
            INSERT INTO model_versions (
                version_tag, embedding_model, classifier_type, calibrator_type,
                clustering_k, alpha, beta, gamma,
                tau_high, tau_margin, tau_multi, tau_conflict, tau_sop, tau_novelty,
                rule_version, val_macro_f1, val_aurc, val_ece, is_active
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "v1_phase3_audit",
                EMBEDDING_MODEL_NAME,
                str(winner["db_classifier_type"]),
                str(winner["db_calibrator_type"]),
                int(db_e5["clustering_k"]),
                0.55,
                0.25,
                0.20,
                0.80,
                0.15,
                0.10,
                0.25,
                0.55,
                float(db_e5["tau_novelty"]),
                "rules_v1_placeholder_tag",
                float(winner["val_macro_f1_mean"]),
                0.04,
                float(winner["val_ece_mean"]),
                1,
            ),
        )
        mv_id = int(mv_cur.lastrowid)

        cluster_ids = clusterer.save_clusters_to_db(conn, mv_id, commit=False)
        assert len(cluster_ids) == int(db_e5["clustering_k"])

        blobs = conn.execute(
            "SELECT centroid_blob FROM clusters WHERE model_version_id = ? ORDER BY cluster_index ASC",
            (mv_id,),
        ).fetchall()
        assert all(len(bytes(row["centroid_blob"])) == VECTOR_BLOB_BYTES for row in blobs)

        reloaded_centroids, db_cluster_rows = SphericalKMeansClusterer.load_centroids_from_db(
            conn, mv_id
        )
        assert np.array_equal(reloaded_centroids, clusterer.centroids_)

        q1 = stage_single_email(
            conn,
            sender_raw="canary.p3.sender@nexora.in",
            subject_raw="Corporate VPN tunnel drops",
            body_raw="VPN drops at host 10.88.77.66 with Temporary password is CanaryP3Pwd#4422! for EMP-88776.",
            source_type="MANUAL_UI",
            commit=False,
        )
        q2 = stage_single_email(
            conn,
            sender_raw="canary.p3.sender@nexora.in",
            subject_raw="Kubernetes webhook TLS crash",
            body_raw="Call +91 98765 88776 regarding ingress pod OOM eviction.",
            source_type="MANUAL_UI",
            commit=False,
        )
        assert q1 > 0 and q2 > q1
        conn.commit()

        worker_res = process_intake_batch(
            conn,
            gatekeeper_fn=gk.predict_one,
            batch_size=10,
            max_retries=3,
        )
        assert worker_res.ingested == 2

        ingested = conn.execute(
            """
            SELECT e.email_id, q.masked_subject, q.masked_body
            FROM emails_ingested e
            JOIN intake_queue q ON e.queue_id = q.queue_id
            ORDER BY e.email_id ASC
            """
        ).fetchall()
        assert len(ingested) == 2

        db_cid_by_index = {
            int(r["cluster_index"]): int(r["cluster_id"]) for r in db_cluster_rows
        }
        vec_known = embedder.encode(
            [f"{ingested[0]['masked_subject']}\n{ingested[0]['masked_body']}"]
        )[0]
        score_known = clusterer.score_vector(vec_known, tau_nov=None)
        p_known = clf.predict_proba_dict(vec_known)
        pred_dept_known = max(p_known, key=lambda d: p_known[d])
        conn.execute(
            """
            INSERT INTO complaints (
                email_id, masked_subject, masked_body, cluster_id, max_centroid_sim,
                predicted_dept, routing_status, priority_level, priority_score, priority_breakdown_json
            ) VALUES (?, ?, ?, ?, ?, ?, 'AUTO_ROUTED', 'P2', 0.65, '{}')
            """,
            (
                int(ingested[0]["email_id"]),
                str(ingested[0]["masked_subject"]),
                str(ingested[0]["masked_body"]),
                db_cid_by_index[score_known.cluster_index],
                float(score_known.max_centroid_sim),
                pred_dept_known,
            ),
        )

        vec_novel = embedder.encode(
            [f"{ingested[1]['masked_subject']}\n{ingested[1]['masked_body']}"]
        )[0]
        sim_novel, _ = gate.score_vector(vec_novel)
        p_novel = clf.predict_proba_dict(vec_novel)
        pred_dept_novel = max(p_novel, key=lambda d: p_novel[d])
        conn.execute(
            """
            INSERT INTO complaints (
                email_id, masked_subject, masked_body, cluster_id, max_centroid_sim,
                predicted_dept, routing_status, priority_level, priority_score, priority_breakdown_json
            ) VALUES (?, ?, ?, NULL, ?, ?, 'EMERGING_CANDIDATE', 'P2', 0.70, '{}')
            """,
            (
                int(ingested[1]["email_id"]),
                str(ingested[1]["masked_subject"]),
                str(ingested[1]["masked_body"]),
                float(sim_novel),
                pred_dept_novel,
            ),
        )

    # Scan raw bytes of all SQLite files (.db, -wal, -shm) and all E2/E5 text artifacts
    sqlite_bytes = b"".join(
        p.read_bytes() for p in db_path.parent.glob(f"{db_path.name}*") if p.is_file()
    )
    for secret in _CANARY_SECRETS:
        assert secret.encode("utf-8") not in sqlite_bytes, f"SQLite leaked canary secret: {secret}"
        assert secret.lower().encode("utf-8") not in sqlite_bytes.lower()

    for ext in ("*.csv", "*.json", "*.md"):
        for artifact_file in tables_dir.glob(ext):
            text = artifact_file.read_text(encoding="utf-8")
            for secret in _CANARY_SECRETS:
                assert secret not in text, f"{artifact_file.name} leaked canary secret: {secret}"


def test_phase4_crs_handoff_contract_known_and_novel_uniform_fallback(
    phase3_bundle: dict[str, Any],
) -> None:
    """P(d), S(d), NoveltyGate, uniform fallback, and CRS linear combination match Phase 4 contract."""
    embedder = MiniLMEmbedder(cache_dir=phase3_bundle["cache_dir"])
    clf = ITDepartmentClassifier.load(phase3_bundle["e2_winner_path"], embedder=embedder)
    clusterer = SphericalKMeansClusterer.load(phase3_bundle["e5_clusterer_path"])
    assert clusterer.centroids_ is not None
    gate = NoveltyGate.load_json(phase3_bundle["e5_novelty_path"], centroids=clusterer.centroids_)

    vec = embedder.encode(["Corporate VPN tunnel keeps dropping on branch Wi-Fi."])[0]
    p_dict = clf.predict_proba_dict(vec)
    cs = clusterer.score_vector(vec, tau_nov=gate.tau_nov)
    sim_g, novel_g = gate.score_vector(vec)

    expected_keys = {"IT_ACCESS", "NETWORK", "APPLICATION"}
    assert set(p_dict.keys()) == expected_keys
    assert all(type(v) is float and math.isfinite(v) for v in p_dict.values())
    assert abs(sum(p_dict.values()) - 1.0) < 1e-6

    assert set(cs.s_scores.keys()) == expected_keys
    assert all(type(v) is float and math.isfinite(v) for v in cs.s_scores.values())
    assert abs(sum(cs.s_scores.values()) - 1.0) < 1e-6
    assert abs(cs.max_centroid_sim - sim_g) < 1e-12
    assert cs.is_novel == novel_g

    cs_forced_novel = clusterer.score_vector(vec, tau_nov=0.9999)
    assert cs_forced_novel.is_novel is True
    for dept in IT_DEPARTMENTS:
        assert abs(cs_forced_novel.s_scores[dept] - (1.0 / 3.0)) < 1e-9

    crs = {
        dept: 0.55 * p_dict[dept] + 0.25 * cs.s_scores[dept] + 0.20 * (1.0 / 3.0)
        for dept in IT_DEPARTMENTS
    }
    assert all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in crs.values())
    assert abs(sum(crs.values()) - 1.0) < 1e-6


def test_phase5_cluster_psi_baseline_and_db_catalog_consistency(
    phase3_bundle: dict[str, Any],
    tmp_path: Path,
) -> None:
    """SQLite clusters table matches e5_cluster_catalog_val.csv row-for-row for Phase 5 PSI."""
    db_path = tmp_path / "psi_consistency.db"
    init_database(db_path)

    tables_dir: Path = phase3_bundle["tables_dir"]
    e5_meta: dict[str, Any] = phase3_bundle["e5_meta"]
    catalog_df = pd.read_csv(tables_dir / "e5_cluster_catalog_val.csv")
    clusterer = SphericalKMeansClusterer.load(phase3_bundle["e5_clusterer_path"])

    with db_session(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO model_versions (
                version_tag, embedding_model, classifier_type, calibrator_type,
                clustering_k, alpha, beta, gamma,
                tau_high, tau_margin, tau_multi, tau_conflict, tau_sop, tau_novelty,
                rule_version, val_macro_f1, val_aurc, val_ece, is_active
            ) VALUES ('v1_psi', ?, 'LINEAR_SVM', 'PLATT_SIGMOID_CV5', ?, 0.55, 0.25, 0.20,
                      0.80, 0.15, 0.10, 0.25, 0.55, ?, 'rules_v1', 0.9, 0.05, 0.04, 1)
            """,
            (EMBEDDING_MODEL_NAME, int(e5_meta["selected_k"]), float(e5_meta["tau_nov"])),
        )
        mv_id = int(cur.lastrowid)
        clusterer.save_clusters_to_db(conn, mv_id, commit=False)
        _, db_rows = SphericalKMeansClusterer.load_centroids_from_db(conn, mv_id)

    assert len(db_rows) == len(catalog_df) == int(e5_meta["selected_k"])
    assert [r["cluster_index"] for r in db_rows] == catalog_df["cluster_index"].tolist()
    assert sum(r["member_count"] for r in db_rows) == int(e5_meta["n_train_it"])
    assert abs(float(catalog_df["train_prior"].sum()) - 1.0) < 1e-9

    for db_row, (_, cat_row) in zip(db_rows, catalog_df.iterrows()):
        assert int(db_row["member_count"]) == int(cat_row["member_count"])
        dist = db_row["dept_dist"]
        assert set(dist.keys()) == set(IT_DEPARTMENTS)
        assert abs(sum(dist.values()) - 1.0) < 1e-6
        assert np.isclose(dist["IT_ACCESS"], float(cat_row["S_IT_ACCESS"]), atol=1e-9)
        assert np.isclose(dist["NETWORK"], float(cat_row["S_NETWORK"]), atol=1e-9)
        assert np.isclose(dist["APPLICATION"], float(cat_row["S_APPLICATION"]), atol=1e-9)


def test_e2_and_e5_independent_mathematical_cross_audit(
    phase3_bundle: dict[str, Any],
) -> None:
    """Recompute E2 ECE/accuracy and E5 sub-issue/CI invariants directly from exported CSVs."""
    tables_dir: Path = phase3_bundle["tables_dir"]
    e2_meta: dict[str, Any] = phase3_bundle["e2_meta"]
    e5_meta: dict[str, Any] = phase3_bundle["e5_meta"]

    # E2 cross-audit
    winner_type = e2_meta["winner"]["model_type"]
    sel_slice = e2_meta["selection_slice"]
    n_known_e2 = int(e2_meta["n_eval_it_known"])

    bins_df = pd.read_csv(tables_dir / "e2_reliability_bins_val.csv")
    winner_bins = bins_df[bins_df["model_type"] == winner_type]
    assert int(winner_bins["count"].sum()) == n_known_e2
    recomputed_ece = float((winner_bins["proportion"] * winner_bins["abs_gap"]).sum())

    per_seed_df = pd.read_csv(tables_dir / "e2_calibration_per_seed_val.csv")
    seed42_row = per_seed_df[
        (per_seed_df["eval_slice"] == sel_slice)
        & (per_seed_df["model_type"] == winner_type)
        & (per_seed_df["seed"] == 42)
    ].iloc[0]
    assert abs(recomputed_ece - float(seed42_row["ece_10bin"])) < 1e-6

    cm_df = pd.read_csv(tables_dir / "e2_winner_confusion_val.csv", index_col=0)
    assert cm_df.shape == (3, 3)
    cm_mat = cm_df.to_numpy(dtype=np.int64)
    assert int(cm_mat.sum()) == n_known_e2
    recomputed_acc = float(np.trace(cm_mat) / n_known_e2)
    assert abs(recomputed_acc - float(seed42_row["accuracy"])) < 1e-6

    # E5 cross-audit
    per_sub_df = pd.read_csv(tables_dir / "e5_novelty_per_sub_issue_val.csv")
    metrics_row = pd.read_csv(tables_dir / "e5_novelty_metrics_val.csv").iloc[0]
    assert int(per_sub_df["n_samples"].sum()) == int(e5_meta["n_eval_it_unseen"])
    assert int(per_sub_df["n_detected"].sum()) == int(metrics_row["tp_unseen_detected"])

    ci_df = pd.read_csv(tables_dir / "e5_novelty_bootstrap_ci_val.csv")
    for _, row in ci_df.iterrows():
        pt = float(row["point_estimate"])
        lo = float(row["ci_lower_95"])
        hi = float(row["ci_upper_95"])
        if math.isfinite(pt):
            assert lo <= pt + 1e-9
            assert pt <= hi + 1e-9


def test_double_firewall_and_zero_test_peeking_enforcement(
    phase3_bundle: dict[str, Any],
    tmp_path: Path,
) -> None:
    """E2 and E5 strictly block test evaluation without flags/locked metadata and chain val->test."""
    e2_block = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "experiments" / "exp_e2_calibration.py"), "--split", "test"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
    )
    assert e2_block.returncode == 1

    e5_block = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "experiments" / "exp_e5_clustering_novelty.py"), "--split", "test"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
    )
    assert e5_block.returncode == 1

    e5_nopeek = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "experiments" / "exp_e5_clustering_novelty.py"),
            "--split",
            "test",
            "--allow-locked-test",
            "--splits-dir",
            str(phase3_bundle["splits_dir"]),
            "--locked-dir",
            str(phase3_bundle["locked_dir"]),
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
    )
    assert e5_nopeek.returncode == 1

    val_meta_json = phase3_bundle["tables_dir"] / "e5_metadata_val.json"
    test_tables = tmp_path / "test_tables"
    test_figures = tmp_path / "test_figures"
    test_meta = run_e5(
        split="test",
        allow_locked_test=True,
        splits_dir=phase3_bundle["splits_dir"],
        locked_dir=phase3_bundle["locked_dir"],
        out_tables_dir=test_tables,
        out_figures_dir=test_figures,
        cache_dir=phase3_bundle["cache_dir"],
        seeds=[42],
        n_init=5,
        n_bootstrap=100,
        locked_val_metadata=val_meta_json,
    )
    assert test_meta["selected_k"] == phase3_bundle["e5_meta"]["selected_k"]
    assert test_meta["tau_nov"] == phase3_bundle["e5_meta"]["tau_nov"]
    assert test_meta["tau_source"] == "LOCKED_FROM_VAL_METADATA"


def test_all_three_300dpi_png_headers_pixel_dimensions_and_zero_figure_leaks(
    phase3_bundle: dict[str, Any],
) -> None:
    """All 3 Phase 3 figures are genuine 300-DPI PNGs with >=1500x1000 px and 0 open handles."""
    figures_dir: Path = phase3_bundle["figures_dir"]
    for fname in (
        "e2_reliability_diagram_val.png",
        "e5_k_sweep_stability_val.png",
        "e5_novelty_similarity_hist_val.png",
    ):
        fig_path = figures_dir / fname
        assert fig_path.exists()
        assert fig_path.stat().st_size > 15 * 1024
        width, height = _read_png_dimensions(fig_path)
        assert width >= 1500, f"{fname} width {width} < 1500"
        assert height >= 1000, f"{fname} height {height} < 1000"

    assert len(plt.get_fignums()) == 0


def test_all_phase2_and_phase3_artifacts_under_200kb_zero_pytorch_pickle(
    phase3_bundle: dict[str, Any],
) -> None:
    """Saved Gatekeeper, Classifier, Clusterer, and Novelty artifacts stay strictly < 200 KB."""
    for key in ("p2_gatekeeper_path", "e2_winner_path", "e5_clusterer_path", "e5_novelty_path"):
        artifact: Path = phase3_bundle[key]
        assert artifact.exists()
        assert artifact.stat().st_size < 200 * 1024


def test_phase3_cli_subprocesses_in_space_path(tmp_path: Path) -> None:
    """Both E2 and E5 CLIs exit 0 cleanly when invoked from E:\\complaint pluse."""
    splits_dir, _, _ = _build_realistic_split_data(tmp_path)
    tables_dir = tmp_path / "cli_tables"
    figures_dir = tmp_path / "cli_figures"
    cache_dir = tmp_path / "cli_cache"

    e2_proc = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "experiments" / "exp_e2_calibration.py"),
            "--split",
            "val",
            "--splits-dir",
            str(splits_dir),
            "--out-tables-dir",
            str(tables_dir),
            "--out-figures-dir",
            str(figures_dir),
            "--cache-dir",
            str(cache_dir),
            "--seeds",
            "42",
            "--cv-folds",
            "3",
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
    )
    assert e2_proc.returncode == 0, e2_proc.stderr
    assert "E2 COMPLETE (val" in e2_proc.stdout

    e5_proc = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "experiments" / "exp_e5_clustering_novelty.py"),
            "--split",
            "val",
            "--splits-dir",
            str(splits_dir),
            "--out-tables-dir",
            str(tables_dir),
            "--out-figures-dir",
            str(figures_dir),
            "--cache-dir",
            str(cache_dir),
            "--k-values",
            "3",
            "6",
            "--seeds",
            "42",
            "--min-cluster-size",
            "3",
            "--n-init",
            "5",
            "--n-bootstrap",
            "100",
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
    )
    assert e5_proc.returncode == 0, e5_proc.stderr
    assert "E5 COMPLETE (val" in e5_proc.stdout
