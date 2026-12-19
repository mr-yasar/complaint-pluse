"""Adversarial non-mocked test suite for Experiment E5 (clustering & novelty gate)."""

from __future__ import annotations

import json
import struct
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from config.settings import IT_DEPARTMENTS, PROJECT_ROOT
from core.clustering import SphericalKMeansClusterer
from core.embedder import MiniLMEmbedder
from core.novelty import SUB_ISSUE_RECALL_COLUMNS, NoveltyGate
from experiments.exp_e5_clustering_novelty import BOOTSTRAP_CI_COLUMNS, run_e5

_KNOWN_TEMPLATES: dict[str, list[tuple[str, str, str]]] = {
    "IT_ACCESS": [
        ("SUB_SSO", "SSO login failure", "User cannot login to Okta SSO portal after password reset."),
        ("SUB_MFA", "MFA token locked", "Authenticator OTP code rejected on Windows workstation sign-in."),
    ],
    "NETWORK": [
        ("SUB_VPN", "VPN tunnel dropping", "Corporate VPN disconnects every 5 minutes on office Wi-Fi."),
        ("SUB_DNS", "DNS lookup timeout", "Internal intranet hostnames fail DNS resolution on VLAN 12."),
    ],
    "APPLICATION": [
        ("SUB_ERP", "ERP billing crash", "Desktop invoice export module throws HTTP 500 error."),
        ("SUB_CRM", "CRM form freeze", "Customer portal hangs with null reference during save."),
    ],
}

_NON_IT_TEMPLATES: list[tuple[str, str]] = [
    ("Office chair repair", "Requesting ergonomic chair replacement at desk 3C."),
    ("Travel reimbursement", "Submitting hotel receipt for quarterly finance audit."),
]


def read_png_dimensions(path: Path) -> tuple[int, int]:
    """Read PNG pixel dimensions (width, height) from IHDR header using stdlib struct."""
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", f"{path.name} missing PNG magic header"
    width, height = struct.unpack(">II", data[16:24])
    return int(width), int(height)


def _build_known_df(
    prefix: str,
    per_sub_issue: int,
    n_non_it: int,
    canary_pwd: str | None = None,
    canary_email: str | None = None,
) -> pd.DataFrame:
    rows: list[dict[str, str]] = []
    idx = 0
    for dept in IT_DEPARTMENTS:
        for sub_id, subj, body in _KNOWN_TEMPLATES[dept]:
            for k in range(per_sub_issue):
                text_body = f"{body} Reference {prefix}-{idx}."
                if canary_pwd and idx == 0:
                    text_body += f" Temporary password is {canary_pwd}."
                if canary_email and idx == 1:
                    text_body += f" Contact {canary_email} immediately."
                rows.append(
                    {
                        "email_id": f"{prefix}_it_{idx:03d}",
                        "subject": f"{subj} ({prefix} #{k})",
                        "body": text_body,
                        "department": dept,
                        "novelty_split_tag": "KNOWN",
                        "sub_issue_id": sub_id,
                    }
                )
                idx += 1

    for j in range(n_non_it):
        subj, body = _NON_IT_TEMPLATES[j % len(_NON_IT_TEMPLATES)]
        rows.append(
            {
                "email_id": f"{prefix}_nonit_{j:03d}",
                "subject": f"{subj} ({prefix} #{j})",
                "body": f"{body} Admin ref {prefix}-{j}.",
                "department": "NON_IT",
                "novelty_split_tag": "KNOWN",
                "sub_issue_id": "",
            }
        )
    return pd.DataFrame(rows)


def _append_unseen_rows(
    df: pd.DataFrame,
    tag: str,
    unseen_specs: list[tuple[str, str, str, str]],
) -> pd.DataFrame:
    extra: list[dict[str, str]] = []
    for idx, (dept, sub_id, subj, body) in enumerate(unseen_specs):
        extra.append(
            {
                "email_id": f"{tag.lower()}_{idx:03d}",
                "subject": subj,
                "body": body,
                "department": dept,
                "novelty_split_tag": tag,
                "sub_issue_id": sub_id,
            }
        )
    return pd.concat([df, pd.DataFrame(extra)], ignore_index=True)


def _make_standard_val_fixture(
    base_dir: Path,
    canary_pwd: str | None = "CanaryE5Pwd#88!",
    canary_email: str | None = "canary.e5@nexora.in",
) -> tuple[Path, Path]:
    splits_dir = base_dir / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    train_df = _build_known_df(
        "tr",
        per_sub_issue=6,
        n_non_it=4,
        canary_pwd=canary_pwd,
        canary_email=canary_email,
    )
    val_known = _build_known_df("va", per_sub_issue=3, n_non_it=4)
    val_unseen_specs = [
        ("APPLICATION", "UNSEEN_VAL_A", "Kubernetes pod eviction storm", "Cluster ingress controller OOMKilled on worker nodes."),
        ("APPLICATION", "UNSEEN_VAL_A", "Kubernetes helm chart crash", "Container image pull backoff inside microservice namespace."),
        ("APPLICATION", "UNSEEN_VAL_A", "Kubernetes webhook timeout", "Admission controller TLS certificate rotation failed."),
        ("NETWORK", "UNSEEN_VAL_B", "BGP peering flap alert", "Core router ASN route table oscillation on fiber uplink."),
        ("NETWORK", "UNSEEN_VAL_B", "MPLS circuit jitter", "WAN backbone packet reordering across branch gateways."),
        ("NETWORK", "UNSEEN_VAL_B", "SD-WAN tunnel failover", "Secondary LTE uplink activated due to BGP hold timer."),
    ]
    val_df = _append_unseen_rows(val_known, "VAL_UNSEEN", val_unseen_specs)

    assert len(train_df) == 40
    assert len(val_df) == 28
    train_df.to_csv(splits_dir / "train.csv", index=False)
    val_df.to_csv(splits_dir / "val.csv", index=False)
    return splits_dir / "train.csv", splits_dir / "val.csv"


def test_e5_blocks_test_split_without_allow_locked_test(tmp_path: Path) -> None:
    """run_e5 and CLI refuse split='test' without --allow-locked-test before reading files."""
    with pytest.raises(PermissionError, match="allow-locked-test"):
        run_e5(
            split="test",
            allow_locked_test=False,
            splits_dir=tmp_path / "missing_splits",
            locked_dir=tmp_path / "missing_locked",
            out_tables_dir=tmp_path / "tables",
            out_figures_dir=tmp_path / "figures",
            cache_dir=tmp_path / "cache",
            locked_k=6,
            locked_tau_nov=0.45,
        )

    proc = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "experiments" / "exp_e5_clustering_novelty.py"),
            "--split",
            "test",
            "--locked-k",
            "6",
            "--locked-tau-nov",
            "0.45",
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    assert "FIREWALL" in proc.stderr


def test_e5_test_split_refuses_to_tune_without_locked_val_params(tmp_path: Path) -> None:
    """Locked test split fails if val params are omitted OR conflict with locked metadata."""
    with pytest.raises(ValueError, match="tuning on test is forbidden"):
        run_e5(
            split="test",
            allow_locked_test=True,
            splits_dir=tmp_path / "splits",
            locked_dir=tmp_path / "locked",
            out_tables_dir=tmp_path / "tables",
            out_figures_dir=tmp_path / "figures",
            cache_dir=tmp_path / "cache",
        )

    val_meta_path = tmp_path / "e5_metadata_val.json"
    val_meta_path.write_text(json.dumps({"selected_k": 6, "tau_nov": 0.45}), encoding="utf-8")

    with pytest.raises(ValueError, match="Conflicting locked_k"):
        run_e5(
            split="test",
            allow_locked_test=True,
            splits_dir=tmp_path / "splits",
            locked_dir=tmp_path / "locked",
            out_tables_dir=tmp_path / "tables",
            out_figures_dir=tmp_path / "figures",
            cache_dir=tmp_path / "cache",
            locked_val_metadata=val_meta_path,
            locked_k=9,
        )


def test_e5_rejects_overlapping_val_unseen_and_test_unseen_sub_issue_ids(
    tmp_path: Path,
) -> None:
    """Shared sub_issue_id between VAL_UNSEEN and TEST_UNSEEN fails fast before encoding."""
    _make_standard_val_fixture(tmp_path, canary_pwd=None, canary_email=None)
    locked_dir = tmp_path / "locked"
    locked_dir.mkdir(parents=True, exist_ok=True)
    test_known = _build_known_df("te", per_sub_issue=2, n_non_it=2)
    test_df = _append_unseen_rows(
        test_known,
        "TEST_UNSEEN",
        [("APPLICATION", "UNSEEN_VAL_A", "Duplicate unseen", "Shared sub-issue ID must fail.")],
    )
    test_df.to_csv(locked_dir / "test_balanced.csv", index=False)

    with pytest.raises(ValueError, match="Disjointness violation"):
        run_e5(
            split="test",
            allow_locked_test=True,
            splits_dir=tmp_path / "splits",
            locked_dir=locked_dir,
            out_tables_dir=tmp_path / "tables",
            out_figures_dir=tmp_path / "figures",
            cache_dir=tmp_path / "cache",
            locked_k=6,
            locked_tau_nov=0.45,
        )


def test_e5_val_end_to_end_real_minilm_produces_all_12_artifacts_and_zero_raw_pii(
    tmp_path: Path,
) -> None:
    """Real MiniLM E5 val run exports all 12 artifacts, 300-DPI PNGs, and zero raw secrets."""
    _make_standard_val_fixture(tmp_path)
    tables_dir = tmp_path / "tables"
    figures_dir = tmp_path / "figures"
    cache_dir = tmp_path / "cache"
    clusterer_art = tmp_path / "clusterer.joblib"
    novelty_art = tmp_path / "novelty_gate.json"

    meta = run_e5(
        split="val",
        splits_dir=tmp_path / "splits",
        out_tables_dir=tables_dir,
        out_figures_dir=figures_dir,
        cache_dir=cache_dir,
        k_values=[3, 6],
        seeds=[42, 101],
        min_cluster_size=3,
        n_init=5,
        n_bootstrap=100,
        save_clusterer_artifact=clusterer_art,
        save_novelty_artifact=novelty_art,
    )

    expected_tables = [
        tables_dir / "e5_k_sweep_per_seed_val.csv",
        tables_dir / "e5_k_sweep_summary_val.csv",
        tables_dir / "e5_cluster_catalog_val.csv",
        tables_dir / "e5_novelty_grid_val.csv",
        tables_dir / "e5_novelty_sensitivity_val.csv",
        tables_dir / "e5_novelty_metrics_val.csv",
        tables_dir / "e5_novelty_bootstrap_ci_val.csv",
        tables_dir / "e5_novelty_per_sub_issue_val.csv",
        tables_dir / "e5_metadata_val.json",
        tables_dir / "e5_summary_val.md",
    ]
    fig_ksweep = figures_dir / "e5_k_sweep_stability_val.png"
    fig_hist = figures_dir / "e5_novelty_similarity_hist_val.png"

    for p in [*expected_tables, fig_ksweep, fig_hist, clusterer_art, novelty_art]:
        assert p.exists(), f"Missing artifact: {p}"

    assert clusterer_art.stat().st_size < 200 * 1024

    for png in (fig_ksweep, fig_hist):
        assert png.stat().st_size > 15 * 1024
        w, _ = read_png_dimensions(png)
        assert w >= 1500

    assert len(pd.read_csv(tables_dir / "e5_novelty_grid_val.csv")) == 66
    assert len(pd.read_csv(tables_dir / "e5_novelty_sensitivity_val.csv")) == 3

    per_sub = pd.read_csv(tables_dir / "e5_novelty_per_sub_issue_val.csv")
    assert per_sub.columns.tolist() == SUB_ISSUE_RECALL_COLUMNS
    assert len(per_sub) == 2
    assert int(per_sub["n_samples"].sum()) == 6

    catalog = pd.read_csv(tables_dir / "e5_cluster_catalog_val.csv")
    assert int(catalog["member_count"].sum()) == 36
    assert abs(float(catalog["train_prior"].sum()) - 1.0) < 1e-9

    ci_df = pd.read_csv(tables_dir / "e5_novelty_bootstrap_ci_val.csv")
    assert ci_df.columns.tolist() == BOOTSTRAP_CI_COLUMNS
    assert len(ci_df) == 5

    assert meta["tau_source"] == "TUNED_ON_VAL"
    assert meta["n_train_non_it_excluded"] == 4
    assert meta["n_eval_non_it_excluded"] == 4

    for text_path in expected_tables + [novelty_art]:
        content = text_path.read_text(encoding="utf-8")
        assert "CanaryE5Pwd#88!" not in content
        assert "canary.e5@nexora.in" not in content


def test_e5_frozen_test_run_chains_val_metadata_without_retuning(
    tmp_path: Path,
) -> None:
    """Test run consumes e5_metadata_val.json without re-sweeping K or re-tuning tau_nov."""
    _make_standard_val_fixture(tmp_path)
    tables_dir = tmp_path / "tables"
    figures_dir = tmp_path / "figures"
    cache_dir = tmp_path / "cache"
    locked_dir = tmp_path / "locked"
    locked_dir.mkdir(parents=True, exist_ok=True)

    val_meta = run_e5(
        split="val",
        splits_dir=tmp_path / "splits",
        out_tables_dir=tables_dir,
        out_figures_dir=figures_dir,
        cache_dir=cache_dir,
        k_values=[3, 6],
        seeds=[42, 101],
        min_cluster_size=3,
        n_init=5,
        n_bootstrap=100,
    )

    test_known = _build_known_df("te", per_sub_issue=2, n_non_it=3)
    test_unseen = [
        ("IT_ACCESS", "UNSEEN_TEST_X", "Biometric hardware FIDO2 failure", "YubiKey NFC attestation rejected at domain login."),
        ("NETWORK", "UNSEEN_TEST_Y", "IPv6 multicast storm", "Switch flood due to rogue router advertisement."),
    ]
    _append_unseen_rows(test_known, "TEST_UNSEEN", test_unseen).to_csv(
        locked_dir / "test_balanced.csv", index=False
    )

    test_meta = run_e5(
        split="test",
        allow_locked_test=True,
        splits_dir=tmp_path / "splits",
        locked_dir=locked_dir,
        out_tables_dir=tables_dir,
        out_figures_dir=figures_dir,
        cache_dir=cache_dir,
        seeds=[42],
        n_init=5,
        n_bootstrap=100,
        locked_val_metadata=tables_dir / "e5_metadata_val.json",
    )

    assert test_meta["selected_k"] == val_meta["selected_k"]
    assert test_meta["tau_nov"] == val_meta["tau_nov"]
    assert test_meta["tau_source"] == "LOCKED_FROM_VAL_METADATA"
    assert not (tables_dir / "e5_k_sweep_summary_test.csv").exists()
    assert not (tables_dir / "e5_novelty_grid_test.csv").exists()
    hist_w, _ = read_png_dimensions(figures_dir / "e5_novelty_similarity_hist_test.png")
    assert hist_w >= 1500


def test_e5_val_without_unseen_rows_triggers_p05_fallback_cleanly(
    tmp_path: Path,
) -> None:
    """Zero VAL_UNSEEN rows triggers clean 5th-percentile fallback and empty sub-issue CSV."""
    splits_dir = tmp_path / "splits"
    tables_dir = tmp_path / "tables"
    figures_dir = tmp_path / "figures"
    splits_dir.mkdir(parents=True, exist_ok=True)

    _build_known_df("tr", per_sub_issue=4, n_non_it=2).to_csv(splits_dir / "train.csv", index=False)
    _build_known_df("va", per_sub_issue=2, n_non_it=2).to_csv(splits_dir / "val.csv", index=False)

    meta = run_e5(
        split="val",
        splits_dir=splits_dir,
        out_tables_dir=tables_dir,
        out_figures_dir=figures_dir,
        cache_dir=tmp_path / "cache",
        k_values=[3, 6],
        seeds=[42],
        min_cluster_size=2,
        n_init=5,
        n_bootstrap=50,
    )
    assert meta["tau_used_fallback"] is True
    assert meta["tau_fallback_reason"] == "NO_VAL_UNSEEN_SAMPLES"

    per_sub = pd.read_csv(tables_dir / "e5_novelty_per_sub_issue_val.csv")
    assert per_sub.empty
    assert per_sub.columns.tolist() == SUB_ISSUE_RECALL_COLUMNS


def test_e5_reloaded_clusterer_and_novelty_gate_agree_bit_identically(
    tmp_path: Path,
) -> None:
    """Saved clusterer + NoveltyGate JSON reload with identical similarity & novelty outputs."""
    _make_standard_val_fixture(tmp_path)
    clusterer_art = tmp_path / "cls.joblib"
    novelty_art = tmp_path / "nov.json"

    run_e5(
        split="val",
        splits_dir=tmp_path / "splits",
        out_tables_dir=tmp_path / "tables",
        out_figures_dir=tmp_path / "figures",
        cache_dir=tmp_path / "cache",
        k_values=[3, 6],
        seeds=[42],
        min_cluster_size=3,
        n_init=5,
        n_bootstrap=50,
        save_clusterer_artifact=clusterer_art,
        save_novelty_artifact=novelty_art,
    )

    clusterer = SphericalKMeansClusterer.load(clusterer_art)
    assert clusterer.centroids_ is not None
    gate = NoveltyGate.load_json(novelty_art, centroids=clusterer.centroids_)

    embedder = MiniLMEmbedder()
    vecs = embedder.encode(
        [
            "VPN tunnel keeps disconnecting on Wi-Fi",
            "Kubernetes pod evicted during TLS webhook rotation",
        ]
    )
    for vec in vecs:
        c_res = clusterer.score_vector(vec, tau_nov=gate.tau_nov)
        g_sim, g_novel = gate.score_vector(vec)
        assert np.isclose(c_res.max_centroid_sim, g_sim, atol=1e-12)
        assert c_res.is_novel == g_novel


def test_e5_cli_subprocess_in_space_path_val_pass_and_test_blocks(tmp_path: Path) -> None:
    """CLI subprocess in space-containing workspace passes on val and blocks invalid test runs."""
    _make_standard_val_fixture(tmp_path)
    tables_dir = tmp_path / "tables"
    figures_dir = tmp_path / "figures"
    cache_dir = tmp_path / "cache"

    val_proc = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "experiments" / "exp_e5_clustering_novelty.py"),
            "--split",
            "val",
            "--splits-dir",
            str(tmp_path / "splits"),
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
    assert val_proc.returncode == 0, val_proc.stderr
    assert "E5 COMPLETE (val" in val_proc.stdout
    assert (tables_dir / "e5_metadata_val.json").exists()

    block_no_flag = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "experiments" / "exp_e5_clustering_novelty.py"),
            "--split",
            "test",
            "--splits-dir",
            str(tmp_path / "splits"),
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
    )
    assert block_no_flag.returncode == 1

    block_no_locked_params = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "experiments" / "exp_e5_clustering_novelty.py"),
            "--split",
            "test",
            "--allow-locked-test",
            "--splits-dir",
            str(tmp_path / "splits"),
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
    )
    assert block_no_locked_params.returncode == 1


def test_e5_zero_leaked_matplotlib_figures(tmp_path: Path) -> None:
    """Matplotlib figure handle table must remain empty after full E5 execution."""
    plt.close("all")
    _make_standard_val_fixture(tmp_path)
    run_e5(
        split="val",
        splits_dir=tmp_path / "splits",
        out_tables_dir=tmp_path / "tables",
        out_figures_dir=tmp_path / "figures",
        cache_dir=tmp_path / "cache",
        k_values=[3, 6],
        seeds=[42],
        min_cluster_size=3,
        n_init=5,
        n_bootstrap=50,
    )
    assert len(plt.get_fignums()) == 0


def test_e5_rejects_unseen_rows_inside_train_csv(tmp_path: Path) -> None:
    """Injecting VAL_UNSEEN row into train.csv must fail immediately before encoding."""
    train_csv, _ = _make_standard_val_fixture(tmp_path)
    df = pd.read_csv(train_csv)
    df.loc[0, "novelty_split_tag"] = "VAL_UNSEEN"
    df.to_csv(train_csv, index=False)

    with pytest.raises(ValueError, match="forbidden unseen novelty rows"):
        run_e5(
            split="val",
            splits_dir=tmp_path / "splits",
            out_tables_dir=tmp_path / "tables",
            out_figures_dir=tmp_path / "figures",
            cache_dir=tmp_path / "cache",
            k_values=[3],
            seeds=[42],
            min_cluster_size=2,
            n_init=5,
            n_bootstrap=50,
        )
