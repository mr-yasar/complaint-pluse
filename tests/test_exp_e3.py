"""Real non-mocked end-to-end tests for experiments/exp_e3_ablations.py."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from core.classifier import ITDepartmentClassifier
from core.clustering import SphericalKMeansClusterer
from core.embedder import MiniLMEmbedder, format_email_for_embedding
from core.novelty import NoveltyGate
from experiments.exp_e3_ablations import main as e3_main
from experiments.exp_e3_ablations import run_e3_experiment


def _png_dimensions(path: Path) -> tuple[int, int]:
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    return struct.unpack(">II", data[16:24])


def _build_isolated_fixture(tmp_path: Path) -> dict[str, Path]:
    """Create tiny isolated train/val/locked_test fixture + fitted real CPU MiniLM artifacts."""
    train_rows = [
        ("T01", "Password reset", "Active directory password expired and Okta MFA push failed.", "IT_ACCESS", "KNOWN", "", 0),
        ("T02", "Account locked", "Locked out of corporate SSO after wrong OTP code.", "IT_ACCESS", "KNOWN", "", 0),
        ("T03", "RBAC access", "Need administrator rights and security group permission upgrade.", "IT_ACCESS", "KNOWN", "", 0),
        ("T04", "Shared mailbox", "Folder permissions revoked and mailbox delegation missing.", "IT_ACCESS", "KNOWN", "", 0),
        ("T05", "VPN drop", "Cisco AnyConnect VPN tunnel disconnects with packet loss.", "NETWORK", "KNOWN", "", 0),
        ("T06", "Wi-Fi issue", "Office wireless SSID drops with high latency on floor 3.", "NETWORK", "KNOWN", "", 0),
        ("T07", "DNS error", "Internal nameserver returns NXDOMAIN on branch subnet.", "NETWORK", "KNOWN", "", 0),
        ("T08", "Firewall block", "Outbound port 443 blocked causing ping timeout.", "NETWORK", "KNOWN", "", 0),
        ("T09", "SAP crash", "SAP ERP billing portal throws HTTP 500 server error.", "APPLICATION", "KNOWN", "", 0),
        ("T10", "DB error", "Oracle ORA-01017 deadlock on nightly batch posting.", "APPLICATION", "KNOWN", "", 0),
        ("T11", "Jira bug", "Jira board throws unhandled exception and freezes UI.", "APPLICATION", "KNOWN", "", 0),
        ("T12", "Excel crash", "Excel macro workbook crashes with null reference error.", "APPLICATION", "KNOWN", "", 0),
    ]
    val_rows = [
        ("V01", "Okta login", "Temporary password is CanaryPass!991 for victim.user@nexora.example.", "IT_ACCESS", "KNOWN", "", 0),
        ("V02", "MFA push", "Two-factor authenticator app stopped sending OTP code.", "IT_ACCESS", "KNOWN", "", 0),
        ("V03", "VPN unstable", "VPN tunnel resets on 198.51.100.42:8443 with latency.", "NETWORK", "KNOWN", "", 0),
        ("V04", "DNS timeout", "DHCP subnet cannot resolve intranet hostnames via DNS.", "NETWORK", "KNOWN", "", 0),
        ("V05", "ERP HTTP 503", "ERP portal returns HTTP 503 during invoice export.", "APPLICATION", "KNOWN", "", 0),
        ("V06", "SQL timeout", "Stored procedure throws SQLSTATE deadlock timeout.", "APPLICATION", "KNOWN", "", 0),
        ("V09", "AD lockout", "User account locked out after password expiry in Active Directory.", "IT_ACCESS", "KNOWN", "", 0),
        ("V10", "Admin role", "Need elevated RBAC group membership and SSO role assignment.", "IT_ACCESS", "KNOWN", "", 0),
        ("V11", "Wi-Fi drop", "Floor 4 corporate wireless SSID disconnects with packet loss.", "NETWORK", "KNOWN", "", 0),
        ("V12", "Firewall port", "Outbound firewall rule blocks port 443 causing ping timeout.", "NETWORK", "KNOWN", "", 0),
        ("V13", "Jira exception", "Jira sprint board throws unhandled null pointer exception.", "APPLICATION", "KNOWN", "", 0),
        ("V14", "SAP ORA error", "SAP finance module fails with ORA-01403 during batch run.", "APPLICATION", "KNOWN", "", 0),
        ("V07", "Exotic quantum badge", "Holographic smartcard emitter drifted in lab chamber 9.", "IT_ACCESS", "VAL_UNSEEN", "UNSEEN_VAL_A", 0),
        ("V08", "Non-IT noise", "Annual HR picnic catering budget invoice approval.", "NON_IT", "KNOWN", "", 0),
    ]
    test_rows = [
        ("X01", "SSO failure", "SAML assertion rejected on Okta identity provider.", "IT_ACCESS", "KNOWN", "", 0),
        ("X02", "Switch flap", "Ethernet wall jack drops due to router duplex mismatch.", "NETWORK", "KNOWN", "", 0),
        ("X03", "Portal crash", "SharePoint portal renders blank with JavaScript exception.", "APPLICATION", "KNOWN", "", 0),
        ("X04", "Satellite laser link", "Orbital transceiver alignment failed on rooftop dish.", "NETWORK", "TEST_UNSEEN", "UNSEEN_TEST_A", 0),
    ]

    cols = ["email_id", "subject", "body", "department", "novelty_split_tag", "sub_issue_id", "is_multi_issue"]
    train_csv = tmp_path / "train.csv"
    val_csv = tmp_path / "val.csv"
    locked_dir = tmp_path / "locked_test"
    locked_dir.mkdir(parents=True, exist_ok=True)
    test_csv = locked_dir / "test_balanced.csv"
    pd.DataFrame(train_rows, columns=cols).to_csv(train_csv, index=False)
    pd.DataFrame(val_rows, columns=cols).to_csv(val_csv, index=False)
    pd.DataFrame(test_rows, columns=cols).to_csv(test_csv, index=False)

    embedder = MiniLMEmbedder(cache_dir=tmp_path / "emb_cache")
    train_texts = [format_email_for_embedding(r[1], r[2]) for r in train_rows]
    train_labels = [r[3] for r in train_rows]
    X_tr = embedder.encode(train_texts, cache_tag="fixture_tr")

    clf = ITDepartmentClassifier(model_type="linear_svm_platt", cv_folds=2, seed=42).fit(X_tr, train_labels)
    clu = SphericalKMeansClusterer(n_clusters=3, n_init=5, seed=42).fit(X_tr, train_labels, masked_texts=train_texts)
    clf_path = tmp_path / "clf.joblib"
    clu_path = tmp_path / "clu.joblib"
    nov_path = tmp_path / "nov.json"
    clf.save(clf_path)
    clu.save(clu_path)
    NoveltyGate(centroids=clu.centroids_, tau_nov=0.40, metadata={"split": "val"}).save_json(nov_path)

    return {
        "train_csv": train_csv,
        "val_csv": val_csv,
        "test_csv": test_csv,
        "locked_dir": locked_dir,
        "clf": clf_path,
        "clu": clu_path,
        "nov": nov_path,
        "tables": tmp_path / "tables",
        "figures": tmp_path / "figures",
        "cache": tmp_path / "emb_cache",
    }


def test_e3_blocks_test_split_without_allow_locked_test() -> None:
    """Running E3 on --split test without --allow-locked-test fails loudly (exit 1)."""
    rc = e3_main(["--split", "test"])
    assert rc == 1
    with pytest.raises(PermissionError):
        run_e3_experiment(split="test", allow_locked_test=False)


def test_e3_test_split_refuses_to_retune_without_locked_val_metadata() -> None:
    """Locked test E3 refuses to execute without --locked-val-metadata."""
    with pytest.raises(ValueError, match="locked-val-metadata"):
        run_e3_experiment(split="test", allow_locked_test=True, locked_val_metadata=None)


def test_e3_val_end_to_end_real_minilm_produces_all_artifacts_and_300dpi_pngs(tmp_path: Path) -> None:
    """Real CPU MiniLM E3 val run creates all 9 tables/JSON/MD and both >=1500px PNGs."""
    fx = _build_isolated_fixture(tmp_path)
    meta = run_e3_experiment(
        split="val",
        train_csv=fx["train_csv"],
        eval_csv=fx["val_csv"],
        classifier_artifact=fx["clf"],
        clusterer_artifact=fx["clu"],
        novelty_artifact=fx["nov"],
        out_tables_dir=fx["tables"],
        out_figures_dir=fx["figures"],
        cache_dir=fx["cache"],
        step=0.20,
        n_bootstrap_stats=40,
        n_bootstrap_stability=15,
        seed=42,
        locked_dir=fx["locked_dir"],
    )
    assert meta["weights_source"] == "TUNED_ON_VAL"
    for fname in (
        "e3_ablation_summary_val.csv",
        "e3_simplex_grid_val.csv",
        "e3_weight_stability_val.csv",
        "e3_gate_ablation_val.csv",
        "e3_uncertainty_ranking_val.csv",
        "e3_rule_diagnostics_val.json",
        "e3_pairwise_stats_val.csv",
        "e3_summary_val.md",
        "e3_metadata_val.json",
    ):
        assert (fx["tables"] / fname).exists(), f"Missing {fname}"

    for figname in ("e3_simplex_stability_val.png", "e3_ablation_comparison_val.png"):
        fp = fx["figures"] / figname
        assert fp.exists()
        w, h = _png_dimensions(fp)
        assert w >= 1500 and h >= 900


def test_e3_frozen_test_run_chains_val_weights_without_retuning(tmp_path: Path) -> None:
    """Frozen test run loads exact val weights without touching tuning."""
    fx = _build_isolated_fixture(tmp_path)
    val_meta = run_e3_experiment(
        split="val",
        train_csv=fx["train_csv"],
        eval_csv=fx["val_csv"],
        classifier_artifact=fx["clf"],
        clusterer_artifact=fx["clu"],
        novelty_artifact=fx["nov"],
        out_tables_dir=fx["tables"],
        out_figures_dir=fx["figures"],
        cache_dir=fx["cache"],
        step=0.20,
        n_bootstrap_stats=30,
        n_bootstrap_stability=15,
        seed=42,
        locked_dir=fx["locked_dir"],
    )
    test_meta = run_e3_experiment(
        split="test",
        allow_locked_test=True,
        train_csv=fx["train_csv"],
        eval_csv=fx["test_csv"],
        classifier_artifact=fx["clf"],
        clusterer_artifact=fx["clu"],
        novelty_artifact=fx["nov"],
        locked_val_metadata=fx["tables"] / "e3_metadata_val.json",
        out_tables_dir=fx["tables"],
        out_figures_dir=fx["figures"],
        cache_dir=fx["cache"],
        step=0.20,
        n_bootstrap_stats=30,
        n_bootstrap_stability=15,
        seed=42,
        locked_dir=fx["locked_dir"],
    )
    assert test_meta["weights_source"] == "FROZEN_FROM_VAL_METADATA"
    assert test_meta["weights"]["Full_CRS"] == val_meta["weights"]["Full_CRS"]


def test_e3_outputs_contain_zero_raw_pii_and_json_clean(tmp_path: Path) -> None:
    """Canary password/email/IP never leak into any E3 table, JSON, or Markdown output."""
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
        n_bootstrap_stats=20,
        n_bootstrap_stability=12,
        seed=42,
        locked_dir=fx["locked_dir"],
    )
    for path in fx["tables"].iterdir():
        text = path.read_text(encoding="utf-8")
        for canary in ("CanaryPass!991", "victim.user@nexora.example", "198.51.100.42"):
            assert canary not in text, f"Canary leaked in {path.name}"
        if path.suffix == ".json":
            json.loads(text)


def test_e3_zero_leaked_matplotlib_figures_and_deterministic_rerun(tmp_path: Path) -> None:
    """Repeated E3 runs produce identical weights/metrics and leak zero open matplotlib figures."""
    fx = _build_isolated_fixture(tmp_path)
    m1 = run_e3_experiment(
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
    m2 = run_e3_experiment(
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
    assert m1["weights"] == m2["weights"]
    assert m1["weight_stability"] == m2["weight_stability"]
    assert len(plt.get_fignums()) == 0
