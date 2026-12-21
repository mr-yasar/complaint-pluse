"""Real non-mocked end-to-end tests for experiments/exp_e4_risk_coverage.py."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from core.db import db_session, init_database
from core.embedder import MiniLMEmbedder
from core.router import CompositeRouter, RoutingConfig
from core.rules import RuleEngine
from experiments.exp_e3_ablations import run_e3_experiment
from experiments.exp_e4_risk_coverage import main as e4_main
from experiments.exp_e4_risk_coverage import run_e4_experiment
from tests.test_exp_e3 import _build_isolated_fixture


def _png_dimensions(path: Path) -> tuple[int, int]:
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    return struct.unpack(">II", data[16:24])


def _prepare_e3_and_e4_fx(tmp_path: Path) -> dict[str, Path]:
    fx = _build_isolated_fixture(tmp_path)
    run_e3_experiment(
        split="val",
        train_csv=fx["train_csv"],
        eval_csv=fx["val_csv"],
        classifier_artifact=fx["clf"],
        clusterer_artifact=fx["clu"],
        novelty_artifact=fx["nov"],
        out_tables_dir=fx["tables"],
        out_figures_dir=fx["figures"],
        cache_dir=fx["cache"],
        step=0.25,
        n_bootstrap_stats=25,
        n_bootstrap_stability=12,
        seed=42,
        locked_dir=fx["locked_dir"],
    )
    fx["e3_meta"] = fx["tables"] / "e3_metadata_val.json"
    fx["cfg_out"] = tmp_path / "e4_routing_config.json"
    return fx


def test_e4_blocks_test_split_without_allow_locked_test() -> None:
    """Running E4 on --split test without --allow-locked-test fails loudly (exit 1)."""
    rc = e4_main(["--split", "test"])
    assert rc == 1
    with pytest.raises(PermissionError):
        run_e4_experiment(split="test", allow_locked_test=False)


def test_e4_test_split_refuses_to_retune_without_locked_routing_config() -> None:
    """Locked test E4 refuses to execute without --locked-routing-config."""
    with pytest.raises(ValueError, match="locked-routing-config"):
        run_e4_experiment(split="test", allow_locked_test=True, locked_routing_config=None)


def test_e4_val_end_to_end_produces_all_artifacts_locked_config_and_300dpi_pngs(tmp_path: Path) -> None:
    """E4 val run produces all tables, JSONs, MD, locked RoutingConfig, and 3 >=1500px PNGs."""
    fx = _prepare_e3_and_e4_fx(tmp_path)
    meta = run_e4_experiment(
        split="val",
        e3_metadata_path=fx["e3_meta"],
        train_csv=fx["train_csv"],
        eval_csv=fx["val_csv"],
        classifier_artifact=fx["clf"],
        clusterer_artifact=fx["clu"],
        novelty_artifact=fx["nov"],
        save_routing_config=fx["cfg_out"],
        out_tables_dir=fx["tables"],
        out_figures_dir=fx["figures"],
        cache_dir=fx["cache"],
        seed=42,
        locked_dir=fx["locked_dir"],
    )
    assert meta["config_source"] == "TUNED_ON_VAL"
    assert fx["cfg_out"].exists()
    for fname in (
        "e4_gate_sweep_val.csv",
        "e4_dual_sla_coverage_val.csv",
        "e4_dual_sla_accuracy_val.csv",
        "e4_dept_equity_val.csv",
        "e4_cost_sensitivity_val.csv",
        "e4_unseen_rescue_per_sub_issue_val.csv",
        "e4_error_catalog_val.csv",
        "e4_summary_val.md",
        "e4_metadata_val.json",
    ):
        assert (fx["tables"] / fname).exists(), f"Missing {fname}"

    for figname in (
        "e4_risk_coverage_val.png",
        "e4_gate_waterfall_val.png",
        "e4_cost_coverage_pareto_val.png",
    ):
        fp = fx["figures"] / figname
        assert fp.exists()
        w, h = _png_dimensions(fp)
        assert w >= 1500 and h >= 900


def test_e4_locked_config_reloads_into_router_and_inserts_sqlite_complaints_cleanly(tmp_path: Path) -> None:
    """Saved e4_routing_config.json reloads into CompositeRouter and passes SQLite FK/CHECK."""
    fx = _prepare_e3_and_e4_fx(tmp_path)
    run_e4_experiment(
        split="val",
        e3_metadata_path=fx["e3_meta"],
        train_csv=fx["train_csv"],
        eval_csv=fx["val_csv"],
        classifier_artifact=fx["clf"],
        clusterer_artifact=fx["clu"],
        novelty_artifact=fx["nov"],
        save_routing_config=fx["cfg_out"],
        out_tables_dir=fx["tables"],
        out_figures_dir=fx["figures"],
        cache_dir=fx["cache"],
        seed=42,
        locked_dir=fx["locked_dir"],
    )
    cfg = RoutingConfig.load_json(fx["cfg_out"])
    from core.classifier import ITDepartmentClassifier
    from core.clustering import SphericalKMeansClusterer

    embedder = MiniLMEmbedder(cache_dir=fx["cache"])
    clf = ITDepartmentClassifier.load(fx["clf"], embedder=embedder)
    clu = SphericalKMeansClusterer.load(fx["clu"])
    router = CompositeRouter(clf, clu, RuleEngine(), config=cfg)
    dec = router.route_email_text("Okta MFA blocked", "My AD password is expired and MFA failed.", embedder=embedder)

    db_path = tmp_path / "e4_check.db"
    init_database(db_path=db_path, reset=True)
    with db_session(db_path) as conn:
        mv_id = int(
            conn.execute(
                """
                INSERT INTO model_versions (
                    version_tag, embedding_model, classifier_type, calibrator_type,
                    clustering_k, alpha, beta, gamma, tau_high, tau_margin,
                    tau_multi, tau_conflict, tau_sop, tau_novelty, rule_version,
                    val_macro_f1, val_aurc, val_ece, is_active
                ) VALUES (
                    'e4_v1', 'sentence-transformers/all-MiniLM-L6-v2', 'LINEAR_SVM',
                    'PLATT_SIGMOID_CV5', 3, ?, ?, ?, ?, ?, ?, ?, 0.65, ?, '1.0.0', 0.90, 0.05, 0.07, 1
                )
                """,
                (cfg.alpha, cfg.beta, cfg.gamma, cfg.tau_conf, cfg.tau_margin, cfg.tau_multi_margin, cfg.tau_disagree_override_conf, cfg.tau_nov),
            ).lastrowid
        )
        c_ids = clu.save_clusters_to_db(conn, model_version_id=mv_id, commit=False)
        c_map = {idx: cid for idx, cid in enumerate(c_ids)}
        email_id = int(
            conn.execute(
                """
                INSERT INTO emails_ingested (
                    sender_hash, content_sha256, time_bucket, received_at,
                    is_it, gatekeeper_prob, source_type, pii_redaction_count
                ) VALUES ('s1', 'h1', '2026-12-21T10', '2026-12-21T10:00:00Z', 1, 0.96, 'MANUAL_UI', 0)
                """
            ).lastrowid
        )
        fields = dec.to_db_complaint_fields(cluster_id_map=c_map)
        conn.execute(
            """
            INSERT INTO complaints (
                email_id, masked_subject, masked_body, cluster_id,
                max_centroid_sim, predicted_dept, final_dept, routing_status,
                priority_level, priority_score, priority_breakdown_json
            ) VALUES (?, 'Okta MFA', 'Password expired', ?, ?, ?, ?, ?, 'P2', 0.65, '{}')
            """,
            (email_id, fields["cluster_id"], fields["max_centroid_sim"], fields["predicted_dept"], fields["final_dept"], fields["routing_status"]),
        )
        assert conn.execute("SELECT COUNT(*) FROM complaints").fetchone()[0] == 1


def test_e4_frozen_test_run_chains_locked_config_and_error_catalog_zero_pii(tmp_path: Path) -> None:
    """Frozen test E4 chains locked config with zero retuning and zero raw PII in error catalog."""
    fx = _prepare_e3_and_e4_fx(tmp_path)
    run_e4_experiment(
        split="val",
        e3_metadata_path=fx["e3_meta"],
        train_csv=fx["train_csv"],
        eval_csv=fx["val_csv"],
        classifier_artifact=fx["clf"],
        clusterer_artifact=fx["clu"],
        novelty_artifact=fx["nov"],
        save_routing_config=fx["cfg_out"],
        out_tables_dir=fx["tables"],
        out_figures_dir=fx["figures"],
        cache_dir=fx["cache"],
        seed=42,
        locked_dir=fx["locked_dir"],
    )
    t_meta = run_e4_experiment(
        split="test",
        allow_locked_test=True,
        e3_metadata_path=fx["e3_meta"],
        train_csv=fx["train_csv"],
        eval_csv=fx["test_csv"],
        classifier_artifact=fx["clf"],
        clusterer_artifact=fx["clu"],
        novelty_artifact=fx["nov"],
        locked_routing_config=fx["cfg_out"],
        save_routing_config=None,
        out_tables_dir=fx["tables"],
        out_figures_dir=fx["figures"],
        cache_dir=fx["cache"],
        seed=42,
        locked_dir=fx["locked_dir"],
    )
    assert t_meta["config_source"] == "FROZEN_FROM_VAL_CONFIG"
    for p in fx["tables"].glob("e4_*"):
        txt = p.read_text(encoding="utf-8")
        for canary in ("CanaryPass!991", "victim.user@nexora.example", "198.51.100.42"):
            assert canary not in txt
        if p.suffix == ".json":
            json.loads(txt)


def test_e4_zero_leaked_matplotlib_figures_and_cost_sensitivity_monotonic(tmp_path: Path) -> None:
    """Cost sensitivity EOC rises monotonically across Mild->Critical_SLA with zero figure leaks."""
    fx = _prepare_e3_and_e4_fx(tmp_path)
    run_e4_experiment(
        split="val",
        e3_metadata_path=fx["e3_meta"],
        train_csv=fx["train_csv"],
        eval_csv=fx["val_csv"],
        classifier_artifact=fx["clf"],
        clusterer_artifact=fx["clu"],
        novelty_artifact=fx["nov"],
        save_routing_config=fx["cfg_out"],
        out_tables_dir=fx["tables"],
        out_figures_dir=fx["figures"],
        cache_dir=fx["cache"],
        seed=42,
        locked_dir=fx["locked_dir"],
    )
    cdf = pd.read_csv(fx["tables"] / "e4_cost_sensitivity_val.csv")
    eocs = cdf["eoc_per_1000"].tolist()
    assert len(eocs) == 4
    assert all(eocs[i] <= eocs[i + 1] + 1e-9 for i in range(3))
    assert len(plt.get_fignums()) == 0
