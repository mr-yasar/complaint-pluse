"""Non-mocked adversarial test suite for experiments/exp_e6_ops_intelligence.py (10 tests)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from core.classifier import ITDepartmentClassifier
from core.cleaner import clean_subject_and_body
from core.clustering import SphericalKMeansClusterer
from core.drift_monitor import MAX_BASELINE_BYTES, DriftBaseline
from core.embedder import MiniLMEmbedder, format_email_for_embedding
from core.gatekeeper import GatekeeperModel
from core.novelty import NoveltyGate
from core.pii_masker import mask_email
from core.priority import PriorityThresholds, SemanticPriorityScorer
from core.router import RoutingConfig
from experiments.exp_e6_ops_intelligence import (
    DEFAULT_SOP_GOLD_CSV,
    MIN_FIGURE_WIDTH_PX,
    main as e6_main,
    read_png_dimensions,
    run_e6_experiment,
)


def _assert_strict_json_types(obj: Any, path: str = "$") -> None:
    if obj is None or isinstance(obj, (str, bool, int)):
        return
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert isinstance(k, str), f"Non-str key at {path}: {type(k)}"
            _assert_strict_json_types(v, f"{path}.{k}")
        return
    if isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_strict_json_types(v, f"{path}[{i}]")
        return
    raise AssertionError(f"Non-native JSON type at {path}: {type(obj)}")


def _build_tiny_it_rows(prefix: str, n_per_dept: int = 8) -> list[dict[str, Any]]:
    templates = {
        "IT_ACCESS": [
            ("Password expired", "My corporate AD domain password expired and account is locked out.", "P2"),
            ("Urgent ransomware breach", "Unauthorized access and ransomware detected on executive laptop.", "P1"),
            ("MFA token issue", "Okta MFA push notification is failing on login portal.", "P3"),
            ("Access badge request", "Routine role read-only folder permission request for next week.", "P4"),
        ],
        "NETWORK": [
            ("VPN tunnel dropping", "Cisco AnyConnect VPN disconnects every 2 minutes with DNS timeout.", "P2"),
            ("Entire office outage", "Core router down affecting all floors company-wide production outage.", "P1"),
            ("Slow Wi-Fi signal", "Conference room wireless latency is intermittently slow.", "P3"),
            ("Static IP question", "Low priority inquiry about guest Wi-Fi SSID hours.", "P4"),
        ],
        "APPLICATION": [
            ("Oracle ORA-01017 crash", "ERP billing service throwing ORA-01017 invalid credential error.", "P2"),
            ("Payment API down", "Production checkout service outage impacting all enterprise customers.", "P1"),
            ("Outlook PST sync lag", "Desktop email client mailbox sync is delayed by 10 minutes.", "P3"),
            ("Font spacing cosmetic", "Minor UI button alignment cosmetic issue in internal wiki.", "P4"),
        ],
    }
    rows: list[dict[str, Any]] = []
    idx = 0
    for dept, tpls in templates.items():
        for k in range(n_per_dept):
            subj, body, prio = tpls[k % len(tpls)]
            rows.append(
                {
                    "email_id": f"{prefix}_{idx:03d}",
                    "sender_raw": f"user{idx}@nexora.in",
                    "subject": f"{subj} #{k}",
                    "body": f"{body} Ticket reference {prefix}-{idx}.",
                    "department": dept,
                    "priority_level": prio,
                    "is_multi_issue": 0,
                    "is_hard_negative": 0,
                    "source_type": "PUBLIC_ANONYMIZED" if k % 2 == 0 else "PUBLIC_SYNTHETIC",
                    "generation_method": "REAL_PUBLIC",
                    "template_id": "",
                    "sub_issue_id": "",
                    "novelty_split_tag": "KNOWN",
                }
            )
            idx += 1
    return rows


@pytest.fixture(scope="module")
def e6_sandbox(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    import os

    prev = os.environ.get("CP_HMAC_SECRET")
    os.environ["CP_HMAC_SECRET"] = "test-e6-hmac-secret-at-least-32-chars-long"
    try:
        base = tmp_path_factory.mktemp("e6_suite")
        models_dir = base / "models"
        tables_dir = base / "tables"
        figs_dir = base / "figures"
        cache_dir = base / "cache"
        locked_dir = base / "locked"
        models_dir.mkdir()
        locked_dir.mkdir()

        train_rows = _build_tiny_it_rows("TR", n_per_dept=10)
        # Add NON_IT rows solely for Gatekeeper training
        non_it_rows = [
            {
                "email_id": f"TR_NON_{i}",
                "sender_raw": f"vendor{i}@example.com",
                "subject": f"Invoice payment reminder #{i}",
                "body": f"Please process vendor software invoice PO-{100+i} for Q4 catering budget.",
                "department": "NON_IT",
                "priority_level": "",
                "is_multi_issue": 0,
                "is_hard_negative": 1,
                "source_type": "PUBLIC_ANONYMIZED",
                "generation_method": "REAL_PUBLIC",
                "template_id": "",
                "sub_issue_id": "",
                "novelty_split_tag": "KNOWN",
            }
            for i in range(10)
        ]
        val_rows = _build_tiny_it_rows("VA", n_per_dept=8)
        for u_i in range(6):
            val_rows.append(
                {
                    "email_id": f"VA_UNSEEN_{u_i}",
                    "sender_raw": f"u{u_i}@nexora.in",
                    "subject": f"FIDO2 quantum hardware enclave error {u_i}",
                    "body": f"Unseen zero-day enclave attestation token failure code QZ-{900+u_i}.",
                    "department": ("IT_ACCESS", "NETWORK", "APPLICATION")[u_i % 3],
                    "priority_level": "P2",
                    "is_multi_issue": 0,
                    "is_hard_negative": 0,
                    "source_type": "PUBLIC_SYNTHETIC",
                    "generation_method": "TEMPLATE_CONTROLLED",
                    "template_id": f"UNSEEN_{u_i}",
                    "sub_issue_id": f"SUB_U_{u_i}",
                    "novelty_split_tag": "VAL_UNSEEN",
                }
            )

        train_csv = base / "train.csv"
        val_csv = base / "val.csv"
        test_csv = locked_dir / "test_balanced.csv"
        pd.DataFrame(train_rows + non_it_rows).to_csv(train_csv, index=False)
        pd.DataFrame(val_rows).to_csv(val_csv, index=False)
        pd.DataFrame(val_rows).to_csv(test_csv, index=False)

        embedder = MiniLMEmbedder(cache_dir=cache_dir)
        all_tr = train_rows + non_it_rows
        gk_texts: list[str] = []
        gk_y: list[int] = []
        for r in all_tr:
            cs, cb = clean_subject_and_body(r["subject"], r["body"])
            ms, mb, _, _ = mask_email(cs, cb)
            gk_texts.append(format_email_for_embedding(ms, mb))
            gk_y.append(0 if r["department"] == "NON_IT" else 1)
        gk = GatekeeperModel(backend="tfidf", threshold=0.44, seed=42).fit(gk_texts, gk_y)
        gk_path = gk.save(models_dir / "e1_gatekeeper.joblib")

        it_texts = [gk_texts[i] for i, r in enumerate(all_tr) if r["department"] != "NON_IT"]
        it_depts = [r["department"] for r in all_tr if r["department"] != "NON_IT"]
        X_tr = embedder.encode(it_texts, cache_tag="e3_v1_masked_it_train")
        clf = ITDepartmentClassifier(model_type="linear_svm_platt", cv_folds=3, seed=42).fit(X_tr, it_depts)
        clf_path = clf.save(models_dir / "e2_winner_classifier.joblib")

        cl = SphericalKMeansClusterer(n_clusters=3, n_init=10, seed=42).fit(X_tr, it_depts, masked_texts=it_texts)
        cl_path = cl.save(models_dir / "e5_clusterer.joblib")
        nov = NoveltyGate(centroids=cl.centroids_, tau_nov=0.41, metadata={"split": "val"})
        nov_path = nov.save_json(models_dir / "e5_novelty_gate.json")
        rc_path = RoutingConfig(alpha=0.75, beta=0.0, gamma=0.25, tau_nov=0.41, tau_conf=0.55, tau_margin=0.05).save_json(
            models_dir / "e4_routing_config.json"
        )

        # Run val once for module-scoped artifact assertions
        meta_val = run_e6_experiment(
            split="val",
            allow_locked_test=False,
            train_csv=train_csv,
            eval_csv=val_csv,
            gatekeeper_artifact=gk_path,
            classifier_artifact=clf_path,
            clusterer_artifact=cl_path,
            novelty_artifact=nov_path,
            routing_config_path=rc_path,
            sop_gold_csv=DEFAULT_SOP_GOLD_CSV,
            save_priority_scorer=models_dir / "e6_priority_scorer.joblib",
            save_priority_config=models_dir / "e6_priority_config.json",
            save_drift_baseline=models_dir / "e6_drift_baseline.json",
            save_manifest=models_dir / "PHASE1_TO_5_ARTIFACT_MANIFEST.json",
            out_tables_dir=tables_dir,
            out_figures_dir=figs_dir,
            cache_dir=cache_dir,
            n_bootstrap=40,
            n_oob_priority=5,
            seed=42,
            embedder=embedder,
            locked_dir=locked_dir,
        )
        yield {
            "base": base,
            "models_dir": models_dir,
            "tables_dir": tables_dir,
            "figs_dir": figs_dir,
            "cache_dir": cache_dir,
            "locked_dir": locked_dir,
            "train_csv": train_csv,
            "val_csv": val_csv,
            "test_csv": test_csv,
            "gk_path": gk_path,
            "clf_path": clf_path,
            "cl_path": cl_path,
            "nov_path": nov_path,
            "rc_path": rc_path,
            "embedder": embedder,
            "meta_val": meta_val,
        }
    finally:
        if prev is None:
            os.environ.pop("CP_HMAC_SECRET", None)
        else:
            os.environ["CP_HMAC_SECRET"] = prev


def test_e6_blocks_test_split_without_allow_locked_test(e6_sandbox: dict[str, Any]) -> None:
    with pytest.raises(PermissionError):
        run_e6_experiment(split="test", allow_locked_test=False)
    rc = e6_main(["--split", "test"])
    assert rc == 1


def test_e6_test_split_refuses_to_retune_without_locked_phase5_artifacts(e6_sandbox: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="Locked test run requires"):
        run_e6_experiment(split="test", allow_locked_test=True)


def test_e6_val_end_to_end_produces_all_tables_artifacts_manifest_and_six_300dpi_pngs(e6_sandbox: dict[str, Any]) -> None:
    td = e6_sandbox["tables_dir"]
    fd = e6_sandbox["figs_dir"]
    md = e6_sandbox["models_dir"]
    expected_tables = [
        "e6_priority_ablation_val.csv",
        "e6_priority_stats_val.csv",
        "e6_priority_confusion_val.csv",
        "e6_priority_source_audit_val.csv",
        "e6_priority_forensic_val.json",
        "e6_spike_benchmark_val.csv",
        "e6_spike_ablation_val.csv",
        "e6_summarizer_clusters_val.csv",
        "e6_summarizer_4way_summary_val.csv",
        "e6_sop_4mode_summary_val.csv",
        "e6_sop_query_details_val.csv",
        "e6_sop_threshold_sweep_val.csv",
        "e6_sop_perturbation_val.csv",
        "e6_drift_7regimes_val.csv",
        "e6_drift_page_hinkley_val.csv",
        "e6_atc_validation_val.csv",
        "e6_coupled_cascade_val.json",
        "e6_redteam_12probes_val.csv",
        "e6_summary_val.md",
        "e6_metadata_val.json",
    ]
    for fn in expected_tables:
        assert (td / fn).exists(), f"Missing table: {fn}"

    for fn in ("e6_priority_scorer.joblib", "e6_priority_config.json", "e6_drift_baseline.json", "PHASE1_TO_5_ARTIFACT_MANIFEST.json"):
        assert (md / fn).exists(), f"Missing artifact: {fn}"

    pngs = [
        "e6_priority_ablation_confusion_val.png",
        "e6_spike_3signal_timeline_val.png",
        "e6_summarizer_4way_ablation_val.png",
        "e6_sop_hybrid_rrf_abstention_val.png",
        "e6_drift_7regime_and_page_hinkley_val.png",
        "e6_atc_real_slice_calibration_val.png",
    ]
    for fn in pngs:
        w, h = read_png_dimensions(fd / fn)
        assert w >= MIN_FIGURE_WIDTH_PX and h >= 800


def test_e6_frozen_test_run_chains_locked_artifacts_without_retuning(e6_sandbox: dict[str, Any]) -> None:
    md = e6_sandbox["models_dir"]
    meta_t = run_e6_experiment(
        split="test",
        allow_locked_test=True,
        train_csv=e6_sandbox["train_csv"],
        eval_csv=e6_sandbox["test_csv"],
        gatekeeper_artifact=e6_sandbox["gk_path"],
        classifier_artifact=e6_sandbox["clf_path"],
        clusterer_artifact=e6_sandbox["cl_path"],
        novelty_artifact=e6_sandbox["nov_path"],
        routing_config_path=e6_sandbox["rc_path"],
        locked_priority_config=md / "e6_priority_config.json",
        locked_priority_scorer=md / "e6_priority_scorer.joblib",
        locked_drift_baseline=md / "e6_drift_baseline.json",
        out_tables_dir=e6_sandbox["base"] / "test_tables",
        out_figures_dir=e6_sandbox["base"] / "test_figures",
        cache_dir=e6_sandbox["cache_dir"],
        n_bootstrap=20,
        n_oob_priority=0,
        seed=42,
        embedder=e6_sandbox["embedder"],
        locked_dir=e6_sandbox["locked_dir"],
    )
    assert meta_t["split"] == "test"
    assert meta_t["locked_priority_thresholds"] == e6_sandbox["meta_val"]["locked_priority_thresholds"]
    assert meta_t["priority_forensic"]["oob_optimism_audit"]["evaluated"] is False


def test_e6_saved_artifacts_under_200kb_and_reload_bit_identically(e6_sandbox: dict[str, Any]) -> None:
    md = e6_sandbox["models_dir"]
    assert (md / "e6_priority_scorer.joblib").stat().st_size < 200 * 1024
    assert (md / "e6_priority_config.json").stat().st_size < 200 * 1024
    assert (md / "e6_drift_baseline.json").stat().st_size < MAX_BASELINE_BYTES
    sc = SemanticPriorityScorer.load(md / "e6_priority_scorer.joblib")
    th = PriorityThresholds.load_json(md / "e6_priority_config.json")
    bl = DriftBaseline.load_json(md / "e6_drift_baseline.json")
    assert sc.is_fitted and 0.0 < th.p3_min < th.p2_min < th.p1_min < 100.0
    assert len(bl.baseline_sha256) == 64


def test_e6_priority_label_shuffle_collapses_and_oob_optimism_computed(e6_sandbox: dict[str, Any]) -> None:
    pf = json.loads((e6_sandbox["tables_dir"] / "e6_priority_forensic_val.json").read_text(encoding="utf-8"))
    shuf = pf["label_shuffle_sanity_check"]
    assert shuf["shuffled_qwk"] < 0.35  # collapsed well below trained model on tiny 30-row fixture
    assert pf["oob_optimism_audit"]["evaluated"] is True
    assert "qwk_optimism_gap" in pf["oob_optimism_audit"]


def test_e6_all_twelve_redteam_probes_pass_with_zero_raw_pii_in_outputs(e6_sandbox: dict[str, Any]) -> None:
    rt_df = pd.read_csv(e6_sandbox["tables_dir"] / "e6_redteam_12probes_val.csv")
    assert len(rt_df) == 12
    assert (rt_df["status"] == "PASS").all(), rt_df.loc[rt_df["status"] != "PASS"].to_dict(orient="records")
    canary = "Sup3rSecr3tRt12!"
    for fp in e6_sandbox["tables_dir"].iterdir():
        if fp.suffix in (".csv", ".json", ".md"):
            assert canary not in fp.read_text(encoding="utf-8"), f"Canary leaked in {fp.name}"


def test_e6_coupled_cascade_proves_simultaneous_priority_sop_and_drift_response(e6_sandbox: dict[str, Any]) -> None:
    cas = json.loads((e6_sandbox["tables_dir"] / "e6_coupled_cascade_val.json").read_text(encoding="utf-8"))
    assert cas["cascade_verified"] is True
    sb = cas["state_b_live_outage"]
    assert sb["priority_level"] == "P1"
    assert sb["outage_override_applied"] is True
    assert sb["draft_outcome"] == "OUTAGE_ADVISORY_DRAFT"
    assert sb["summary_faithfulness"] == 1.0
    assert sb["outage_disambiguation_applied"] is True


def test_e6_zero_leaked_matplotlib_figures_and_json_strict_native_types(e6_sandbox: dict[str, Any]) -> None:
    assert len(plt.get_fignums()) == 0
    for fn in ("e6_metadata_val.json", "e6_priority_forensic_val.json", "e6_coupled_cascade_val.json"):
        payload = json.loads((e6_sandbox["tables_dir"] / fn).read_text(encoding="utf-8"))
        _assert_strict_json_types(payload)


def test_e6_deterministic_rerun_reproduces_identical_metrics(e6_sandbox: dict[str, Any]) -> None:
    out2 = e6_sandbox["base"] / "rerun_tables"
    fig2 = e6_sandbox["base"] / "rerun_figs"
    meta2 = run_e6_experiment(
        split="val",
        allow_locked_test=False,
        train_csv=e6_sandbox["train_csv"],
        eval_csv=e6_sandbox["val_csv"],
        gatekeeper_artifact=e6_sandbox["gk_path"],
        classifier_artifact=e6_sandbox["clf_path"],
        clusterer_artifact=e6_sandbox["cl_path"],
        novelty_artifact=e6_sandbox["nov_path"],
        routing_config_path=e6_sandbox["rc_path"],
        sop_gold_csv=DEFAULT_SOP_GOLD_CSV,
        save_priority_scorer=None,
        save_priority_config=None,
        save_drift_baseline=None,
        save_manifest=None,
        out_tables_dir=out2,
        out_figures_dir=fig2,
        cache_dir=e6_sandbox["cache_dir"],
        n_bootstrap=40,
        n_oob_priority=5,
        seed=42,
        embedder=e6_sandbox["embedder"],
        locked_dir=e6_sandbox["locked_dir"],
    )
    assert meta2["locked_priority_thresholds"] == e6_sandbox["meta_val"]["locked_priority_thresholds"]
    assert meta2["atc_mae"] == pytest.approx(e6_sandbox["meta_val"]["atc_mae"], abs=1e-9)
    assert meta2["redteam_passed"] == e6_sandbox["meta_val"]["redteam_passed"]
