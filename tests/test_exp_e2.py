"""Adversarial test suite for Experiment E2 (calibration & winner selection)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from config.settings import IT_DEPARTMENTS, PROJECT_ROOT
from core.classifier import CALIBRATED_PRODUCTION_ELIGIBLE, ITDepartmentClassifier
from core.embedder import MiniLMEmbedder
from experiments.exp_e2_calibration import (
    PER_SEED_COLUMNS,
    RELIABILITY_BIN_COLUMNS,
    SUMMARY_COLUMNS,
    run_e2,
    select_winning_calibrated_model,
)

_IT_TEXTS: dict[str, list[tuple[str, str]]] = {
    "IT_ACCESS": [
        ("SSO account locked", "User cannot login after password reset and MFA prompt fails."),
        ("Active Directory group access", "Need RBAC role permission for payroll portal login."),
        ("Okta MFA token expired", "Two-factor authenticator code rejected at SSO sign-in."),
        ("Account unlock required", "Locked out of Windows domain workstation after attempts."),
    ],
    "NETWORK": [
        ("VPN tunnel dropping", "Corporate VPN disconnects every 5 minutes on Wi-Fi."),
        ("DNS resolution timeout", "Internal intranet hostnames fail DNS lookup on VLAN 20."),
        ("Office Wi-Fi packet loss", "High latency and packet drops on third floor switch."),
        ("Firewall port blocked", "Routing timeout reaching internal subnet gateway 10.20.1.1."),
    ],
    "APPLICATION": [
        ("ERP invoice crash", "Desktop billing module throws HTTP 500 exception on export."),
        ("CRM null pointer error", "Application freezes when saving customer record form."),
        ("Report generator bug", "Excel export button hangs in inventory desktop client."),
        ("SAP GUI runtime dump", "Patch update broke PDF preview inside finance application."),
    ],
}

_NON_IT_TEXTS: list[tuple[str, str]] = [
    ("Office chair replacement", "Requesting ergonomic chair repair for desk 4B."),
    ("Cafeteria lunch menu", "Weekly catering schedule and dietary feedback."),
    ("Travel reimbursement form", "Submitting hotel receipt for finance approval."),
    ("Parking badge renewal", "Need basement garage sticker for next quarter."),
]


def _make_split_df(
    prefix: str,
    per_it_dept: int,
    n_non_it: int,
    n_unseen_per_dept: int = 0,
    canary_secret: str | None = None,
) -> pd.DataFrame:
    rows: list[dict[str, str]] = []
    idx = 0
    for dept in IT_DEPARTMENTS:
        templates = _IT_TEXTS[dept]
        for k in range(per_it_dept):
            subj, body = templates[k % len(templates)]
            if canary_secret and idx == 0:
                body = f"{body} Temporary VPN password is {canary_secret} for troubleshooting."
            rows.append(
                {
                    "email_id": f"{prefix}_it_{idx:03d}",
                    "subject": f"{subj} ({prefix} #{k})",
                    "body": f"{body} Reference case {prefix}-{idx}.",
                    "department": dept,
                    "novelty_split_tag": "KNOWN",
                }
            )
            idx += 1
        for u in range(n_unseen_per_dept):
            subj, body = templates[(per_it_dept + u) % len(templates)]
            rows.append(
                {
                    "email_id": f"{prefix}_unseen_{idx:03d}",
                    "subject": f"{subj} unseen cluster ({prefix} #{u})",
                    "body": f"{body} Unseen sub-issue variant {prefix}-{idx}.",
                    "department": dept,
                    "novelty_split_tag": "VAL_UNSEEN",
                }
            )
            idx += 1

    for j in range(n_non_it):
        subj, body = _NON_IT_TEXTS[j % len(_NON_IT_TEXTS)]
        rows.append(
            {
                "email_id": f"{prefix}_nonit_{j:03d}",
                "subject": f"{subj} ({prefix} #{j})",
                "body": f"{body} Admin request {prefix}-{j}.",
                "department": "NON_IT",
                "novelty_split_tag": "KNOWN",
            }
        )
    return pd.DataFrame(rows)


def test_e2_blocks_test_split_without_allow_locked_test(tmp_path: Path) -> None:
    """run_e2 and CLI must reject split='test' unless allow_locked_test=True."""
    with pytest.raises(PermissionError, match="allow-locked-test"):
        run_e2(
            split="test",
            allow_locked_test=False,
            splits_dir=tmp_path / "missing_splits",
            locked_dir=tmp_path / "missing_locked",
            out_tables_dir=tmp_path / "tables",
            out_figures_dir=tmp_path / "figures",
            cache_dir=tmp_path / "cache",
            seeds=[42],
        )

    proc = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "experiments" / "exp_e2_calibration.py"),
            "--split",
            "test",
            "--splits-dir",
            str(tmp_path / "missing_splits"),
            "--locked-dir",
            str(tmp_path / "missing_locked"),
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    assert "FIREWALL BLOCK" in proc.stderr


def test_e2_rejects_unseen_novelty_rows_inside_train_csv(tmp_path: Path) -> None:
    """train.csv containing VAL_UNSEEN or TEST_UNSEEN rows must fail immediately."""
    splits_dir = tmp_path / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    train_df = _make_split_df("tr", per_it_dept=4, n_non_it=2)
    train_df.loc[0, "novelty_split_tag"] = "VAL_UNSEEN"
    val_df = _make_split_df("va", per_it_dept=2, n_non_it=1)

    train_df.to_csv(splits_dir / "train.csv", index=False)
    val_df.to_csv(splits_dir / "val.csv", index=False)

    with pytest.raises(ValueError, match="forbidden unseen novelty rows"):
        run_e2(
            split="val",
            splits_dir=splits_dir,
            out_tables_dir=tmp_path / "tables",
            out_figures_dir=tmp_path / "figures",
            cache_dir=tmp_path / "cache",
            seeds=[42],
            cv_folds=2,
        )


def test_e2_winner_selection_never_picks_uncal_and_obeys_tiebreak_hierarchy() -> None:
    """Uncalibrated SVM is strictly excluded and tie-breaks follow ECE -> Brier -> F1 -> NLL."""
    def _make_tables(rows: list[dict[str, object]]) -> tuple[pd.DataFrame, pd.DataFrame]:
        summary_df = pd.DataFrame(rows)
        per_seed_rows = []
        for r in rows:
            per_seed_rows.append(
                {
                    "eval_slice": r["eval_slice"],
                    "model_type": r["model_type"],
                    "seed": 42,
                    "ece_10bin": r["ece_10bin_mean"],
                    "brier_score": r["brier_score_mean"],
                }
            )
        return summary_df, pd.DataFrame(per_seed_rows)

    # Case 1: linear_svm_uncal has lowest ECE (0.01) but must be rejected; ECE decides winner
    s1, p1 = _make_tables(
        [
            {"eval_slice": "known_it_only", "model_type": "linear_svm_uncal", "ece_10bin_mean": 0.010, "brier_score_mean": 0.05, "macro_f1_mean": 0.99, "log_loss_nll_mean": 0.10},
            {"eval_slice": "known_it_only", "model_type": "l2_lr", "ece_10bin_mean": 0.080, "brier_score_mean": 0.15, "macro_f1_mean": 0.90, "log_loss_nll_mean": 0.30},
            {"eval_slice": "known_it_only", "model_type": "linear_svm_platt", "ece_10bin_mean": 0.040, "brier_score_mean": 0.18, "macro_f1_mean": 0.88, "log_loss_nll_mean": 0.35},
        ]
    )
    res1 = select_winning_calibrated_model(s1, p1)
    assert res1["winner_model_type"] == "linear_svm_platt"
    assert res1["winner_model_type"] in CALIBRATED_PRODUCTION_ELIGIBLE
    assert res1["deciding_criterion"] == "ece_10bin_mean"

    # Case 2: ECE tied within 0.005 -> Brier breaks tie
    s2, p2 = _make_tables(
        [
            {"eval_slice": "all_it", "model_type": "l2_lr", "ece_10bin_mean": 0.050, "brier_score_mean": 0.110, "macro_f1_mean": 0.88, "log_loss_nll_mean": 0.30},
            {"eval_slice": "all_it", "model_type": "linear_svm_platt", "ece_10bin_mean": 0.053, "brier_score_mean": 0.140, "macro_f1_mean": 0.92, "log_loss_nll_mean": 0.25},
        ]
    )
    res2 = select_winning_calibrated_model(s2, p2)
    assert res2["winner_model_type"] == "l2_lr"
    assert res2["deciding_criterion"] == "brier_score_mean"

    # Case 3: ECE & Brier tied within 0.005 -> Macro-F1 breaks tie
    s3, p3 = _make_tables(
        [
            {"eval_slice": "all_it", "model_type": "l2_lr", "ece_10bin_mean": 0.050, "brier_score_mean": 0.120, "macro_f1_mean": 0.880, "log_loss_nll_mean": 0.25},
            {"eval_slice": "all_it", "model_type": "linear_svm_platt", "ece_10bin_mean": 0.054, "brier_score_mean": 0.124, "macro_f1_mean": 0.910, "log_loss_nll_mean": 0.28},
        ]
    )
    res3 = select_winning_calibrated_model(s3, p3)
    assert res3["winner_model_type"] == "linear_svm_platt"
    assert res3["deciding_criterion"] == "macro_f1_mean"

    # Case 4: ECE, Brier & Macro-F1 tied within 0.005 -> Log-Loss breaks tie
    s4, p4 = _make_tables(
        [
            {"eval_slice": "all_it", "model_type": "l2_lr", "ece_10bin_mean": 0.050, "brier_score_mean": 0.120, "macro_f1_mean": 0.900, "log_loss_nll_mean": 0.220},
            {"eval_slice": "all_it", "model_type": "linear_svm_platt", "ece_10bin_mean": 0.052, "brier_score_mean": 0.122, "macro_f1_mean": 0.902, "log_loss_nll_mean": 0.260},
        ]
    )
    res4 = select_winning_calibrated_model(s4, p4)
    assert res4["winner_model_type"] == "l2_lr"
    assert res4["deciding_criterion"] == "log_loss_nll_mean"


def test_e2_val_end_to_end_real_minilm_with_val_unseen_slice_and_all_7_artifacts(
    tmp_path: Path,
) -> None:
    """Full real-MiniLM E2 val run isolates VAL_UNSEEN, exports 7 artifacts, and leaks 0 secrets."""
    splits_dir = tmp_path / "splits"
    tables_dir = tmp_path / "tables"
    figures_dir = tmp_path / "figures"
    cache_dir = tmp_path / "cache"
    artifact_path = tmp_path / "e2_winner.joblib"
    splits_dir.mkdir(parents=True, exist_ok=True)

    canary = "CanaryE2Secret#99!"
    train_df = _make_split_df("tr", per_it_dept=12, n_non_it=6, n_unseen_per_dept=0, canary_secret=canary)
    val_df = _make_split_df("va", per_it_dept=6, n_non_it=4, n_unseen_per_dept=1)
    assert len(train_df) == 42
    assert len(val_df) == 25

    train_df.to_csv(splits_dir / "train.csv", index=False)
    val_df.to_csv(splits_dir / "val.csv", index=False)

    meta = run_e2(
        split="val",
        splits_dir=splits_dir,
        out_tables_dir=tables_dir,
        out_figures_dir=figures_dir,
        cache_dir=cache_dir,
        seeds=[42, 101],
        cv_folds=3,
        save_winner_artifact=artifact_path,
    )

    per_seed_csv = tables_dir / "e2_calibration_per_seed_val.csv"
    summary_csv = tables_dir / "e2_calibration_summary_val.csv"
    bins_csv = tables_dir / "e2_reliability_bins_val.csv"
    confusion_csv = tables_dir / "e2_winner_confusion_val.csv"
    meta_json = tables_dir / "e2_winner_metadata_val.json"
    summary_md = tables_dir / "e2_summary_val.md"
    diagram_png = figures_dir / "e2_reliability_diagram_val.png"

    for path in (
        per_seed_csv,
        summary_csv,
        bins_csv,
        confusion_csv,
        meta_json,
        summary_md,
        diagram_png,
        artifact_path,
    ):
        assert path.exists(), f"Missing output artifact: {path}"

    assert artifact_path.stat().st_size < 200 * 1024

    per_seed_df = pd.read_csv(per_seed_csv)
    assert per_seed_df.columns.tolist() == PER_SEED_COLUMNS
    assert len(per_seed_df) == 2 * 3 * 2  # 2 slices x 3 models x 2 seeds

    summary_df = pd.read_csv(summary_csv)
    assert summary_df.columns.tolist() == SUMMARY_COLUMNS
    assert set(summary_df["eval_slice"].unique()) == {"all_it", "known_it_only"}
    assert int(summary_df["is_winner"].sum()) == 1

    bins_df = pd.read_csv(bins_csv)
    assert bins_df.columns.tolist() == RELIABILITY_BIN_COLUMNS
    assert set(bins_df["eval_slice"].unique()) == {"known_it_only"}
    assert len(bins_df) == 3 * 10

    cm_df = pd.read_csv(confusion_csv, index_col=0)
    assert cm_df.shape == (3, 3)
    assert int(cm_df.to_numpy().sum()) == 18

    loaded_meta = json.loads(meta_json.read_text(encoding="utf-8"))
    assert loaded_meta["selection_slice"] == "known_it_only"
    assert loaded_meta["n_eval_it_unseen"] == 3
    assert loaded_meta["n_eval_it_known"] == 18
    assert loaded_meta["n_eval_it_all"] == 21
    assert loaded_meta["n_train_non_it_excluded"] == 6
    assert loaded_meta["n_eval_non_it_excluded"] == 4
    assert loaded_meta["winner"]["model_type"] in CALIBRATED_PRODUCTION_ELIGIBLE
    assert loaded_meta["artifact_path"] == str(artifact_path)
    assert meta["winner"]["model_type"] == loaded_meta["winner"]["model_type"]

    png_bytes = diagram_png.read_bytes()
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(png_bytes) > 15 * 1024

    for text_artifact in (per_seed_csv, summary_csv, bins_csv, confusion_csv, meta_json, summary_md):
        content = text_artifact.read_text(encoding="utf-8")
        assert canary not in content, f"Canary secret leaked into {text_artifact.name}"


def test_e2_val_without_unseen_rows_uses_all_it_slice_cleanly(tmp_path: Path) -> None:
    """When n_eval_it_unseen == 0, selection_slice must be 'all_it' without duplicate slices."""
    splits_dir = tmp_path / "splits"
    tables_dir = tmp_path / "tables"
    figures_dir = tmp_path / "figures"
    splits_dir.mkdir(parents=True, exist_ok=True)

    _make_split_df("tr", per_it_dept=6, n_non_it=2).to_csv(splits_dir / "train.csv", index=False)
    _make_split_df("va", per_it_dept=4, n_non_it=2, n_unseen_per_dept=0).to_csv(
        splits_dir / "val.csv", index=False
    )

    meta = run_e2(
        split="val",
        splits_dir=splits_dir,
        out_tables_dir=tables_dir,
        out_figures_dir=figures_dir,
        cache_dir=tmp_path / "cache",
        seeds=[42],
        cv_folds=2,
    )
    assert meta["n_eval_it_unseen"] == 0
    assert meta["selection_slice"] == "all_it"

    summary_df = pd.read_csv(tables_dir / "e2_calibration_summary_val.csv")
    assert summary_df["eval_slice"].unique().tolist() == ["all_it"]


def test_e2_cli_subprocess_in_space_path_val_pass_and_test_block(tmp_path: Path) -> None:
    """CLI subprocess in space-containing workspace passes on val and blocks locked test."""
    splits_dir = tmp_path / "splits"
    tables_dir = tmp_path / "tables"
    figures_dir = tmp_path / "figures"
    cache_dir = tmp_path / "cache"
    splits_dir.mkdir(parents=True, exist_ok=True)

    _make_split_df("tr", per_it_dept=6, n_non_it=2).to_csv(splits_dir / "train.csv", index=False)
    _make_split_df("va", per_it_dept=4, n_non_it=2).to_csv(splits_dir / "val.csv", index=False)

    val_proc = subprocess.run(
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
    assert val_proc.returncode == 0, val_proc.stderr
    assert "E2 COMPLETE (val" in val_proc.stdout
    assert (tables_dir / "e2_winner_metadata_val.json").exists()

    test_proc = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "experiments" / "exp_e2_calibration.py"),
            "--split",
            "test",
            "--splits-dir",
            str(splits_dir),
            "--seeds",
            "42",
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
    )
    assert test_proc.returncode == 1
    assert "FIREWALL BLOCK" in test_proc.stderr


def test_e2_reloads_saved_winner_artifact_and_matches_phase4_dict_contract(
    tmp_path: Path,
) -> None:
    """Saved winner joblib artifact reloads cleanly and returns valid Phase 4 P(d) dict."""
    splits_dir = tmp_path / "splits"
    tables_dir = tmp_path / "tables"
    figures_dir = tmp_path / "figures"
    artifact_path = tmp_path / "winner_model.joblib"
    splits_dir.mkdir(parents=True, exist_ok=True)

    _make_split_df("tr", per_it_dept=6, n_non_it=2).to_csv(splits_dir / "train.csv", index=False)
    _make_split_df("va", per_it_dept=4, n_non_it=2).to_csv(splits_dir / "val.csv", index=False)

    meta = run_e2(
        split="val",
        splits_dir=splits_dir,
        out_tables_dir=tables_dir,
        out_figures_dir=figures_dir,
        cache_dir=tmp_path / "cache",
        seeds=[42],
        cv_folds=3,
        save_winner_artifact=artifact_path,
    )

    embedder = MiniLMEmbedder()
    loaded_clf = ITDepartmentClassifier.load(artifact_path, embedder=embedder)
    assert loaded_clf.model_type == meta["winner"]["model_type"]

    vec = embedder.encode(["VPN drops continuously when switching Wi-Fi access points"])[0]
    proba_dict = loaded_clf.predict_proba_dict(vec)
    assert set(proba_dict.keys()) == set(IT_DEPARTMENTS)
    assert all(type(v) is float and 0.0 <= v <= 1.0 for v in proba_dict.values())
    assert np.isclose(sum(proba_dict.values()), 1.0, atol=1e-6)


def test_e2_creates_embedding_cache_and_allows_test_split_with_explicit_flag(
    tmp_path: Path,
) -> None:
    """Single-pass cache files are created and test split executes when allow_locked_test=True."""
    splits_dir = tmp_path / "splits"
    locked_dir = tmp_path / "locked"
    tables_dir = tmp_path / "tables"
    figures_dir = tmp_path / "figures"
    cache_dir = tmp_path / "cache"
    splits_dir.mkdir(parents=True, exist_ok=True)
    locked_dir.mkdir(parents=True, exist_ok=True)

    _make_split_df("tr", per_it_dept=6, n_non_it=2).to_csv(splits_dir / "train.csv", index=False)
    _make_split_df("te", per_it_dept=4, n_non_it=2).to_csv(
        locked_dir / "test_balanced.csv", index=False
    )

    meta = run_e2(
        split="test",
        allow_locked_test=True,
        splits_dir=splits_dir,
        locked_dir=locked_dir,
        out_tables_dir=tables_dir,
        out_figures_dir=figures_dir,
        cache_dir=cache_dir,
        seeds=[42, 101],
        cv_folds=3,
    )
    assert meta["split"] == "test"
    cached_files = [p.name for p in cache_dir.glob("*.npy")]
    assert any("e2_v1_masked_it_train" in name for name in cached_files)
    assert any("e2_v1_masked_it_test" in name for name in cached_files)
    assert (tables_dir / "e2_winner_metadata_test.json").exists()
    assert (figures_dir / "e2_reliability_diagram_test.png").exists()
