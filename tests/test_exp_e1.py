"""Adversarial tests for Experiment E1 (firewall, hard-negative FPR, zero-PII FN catalog, MiniLM)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from config.settings import ALL_CLASSES
from core.pii_masker import PII_ENTITY_TYPES
from experiments.exp_e1_gatekeeper_pii import (
    main as e1_cli_main,
    preprocess_df_for_features,
    run_e1,
)


def _sample_text_for_dept(dept: str, idx: int) -> tuple[str, str]:
    """Generate realistic IT vs NON_IT complaint and hard-negative subjects/bodies."""
    if dept == "IT_ACCESS":
        return (
            f"Okta MFA locked out #{idx}",
            f"Cannot complete SSO login for EMP-10{idx:02d}; authenticator token failed.",
        )
    if dept == "NETWORK":
        return (
            f"Corporate VPN gateway drops #{idx}",
            f"DNS resolution fails from host 10.20.1.{idx + 1}:8443 on campus Wi-Fi.",
        )
    if dept == "APPLICATION":
        return (
            f"ERP payroll crash #{idx}",
            f"Ledger export throws HTTP 500.12 unhandled exception in v3.14.{idx}.",
        )
    return (
        f"Townhall catering notice #{idx}",
        f"Please confirm lunch count for quarterly all-hands meeting #{idx}.",
    )


def _build_e1_fixture(
    base_dir: Path,
    *,
    n_train_per_class: int = 10,
    n_val_per_class: int = 6,
    include_hard_negatives: bool = True,
    populate_locked_test: bool = False,
) -> tuple[Path, Path, Path, Path, list[str]]:
    """Build train.csv, val.csv, pii_dev_100.csv (and optional locked_test) in base_dir."""
    splits_dir = base_dir / "splits"
    pii_dir = base_dir / "pii_eval"
    locked_dir = base_dir / "locked_test"
    out_dir = base_dir / "results"
    splits_dir.mkdir(parents=True, exist_ok=True)
    pii_dir.mkdir(parents=True, exist_ok=True)
    locked_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    def _make_split(n_per_class: int, prefix: str, add_hn: bool) -> pd.DataFrame:
        rows: list[dict] = []
        idx = 1
        for dept in ALL_CLASSES:
            for offset in range(n_per_class):
                subj, body = _sample_text_for_dept(dept, offset)
                is_hn = 0
                if dept == "NON_IT" and add_hn and offset < min(4, n_per_class):
                    is_hn = 1
                    subj = f"Vendor software invoice PO-90{offset}"
                    body = f"Approve HR laptop procurement and SaaS billing invoice #{offset}."
                rows.append(
                    {
                        "email_id": f"{prefix}_{idx:04d}",
                        "subject": subj,
                        "body": body,
                        "department": dept,
                        "priority_level": "P4" if dept == "NON_IT" else "P2",
                        "is_hard_negative": is_hn,
                    }
                )
                idx += 1
        return pd.DataFrame(rows)

    train_df = _make_split(n_train_per_class, "TR", add_hn=True)
    val_df = _make_split(n_val_per_class, "VA", add_hn=include_hard_negatives)
    train_df.to_csv(splits_dir / "train.csv", index=False)
    val_df.to_csv(splits_dir / "val.csv", index=False)

    canary_secrets = [
        "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJjYW5hcnkxMjMifQ.sigCanarySecret01",
        "CanaryPass!9876",
        "canary.dev.user@nexora.in",
        "10.88.77.66",
        "EMP-88776",
        "+91 98765 44556",
        "O b f u s 9 9 !",
    ]
    pii_rows = [
        {
            "email_id": "PII_001",
            "subject": f"Token fail for {canary_secrets[4]}",
            "body": f"JWT {canary_secrets[0]} rejected for {canary_secrets[2]}.",
            "pii_entities_json": json.dumps(
                [
                    {"type": "EMP_ID", "value": canary_secrets[4]},
                    {"type": "AUTH_TOKEN", "value": canary_secrets[0]},
                    {"type": "EMAIL", "value": canary_secrets[2]},
                ]
            ),
        },
        {
            "email_id": "PII_002",
            "subject": "VPN credential lockout",
            "body": f"Temporary password is {canary_secrets[1]} from {canary_secrets[3]}:8443.",
            "pii_entities_json": json.dumps(
                [
                    {"type": "PASSWORD", "value": canary_secrets[1]},
                    {"type": "IP_ADDR", "value": canary_secrets[3]},
                ]
            ),
        },
        {
            "email_id": "PII_003",
            "subject": "Callback requested",
            "body": f"Please call {canary_secrets[5]} regarding ERP access.",
            "pii_entities_json": json.dumps([{"type": "PHONE", "value": canary_secrets[5]}]),
        },
        {
            "email_id": "PII_004",
            "subject": "Obfuscated secret probe",
            "body": f"My p a s s = {canary_secrets[6]} please check.",
            "pii_entities_json": json.dumps([{"type": "PASSWORD", "value": canary_secrets[6]}]),
        },
    ]
    for extra in range(5, 9):
        email_v = f"extra{extra}@nexora.in"
        canary_secrets.append(email_v)
        pii_rows.append(
            {
                "email_id": f"PII_{extra:03d}",
                "subject": f"Access check {extra}",
                "body": f"Reply to {email_v} today.",
                "pii_entities_json": json.dumps([{"type": "EMAIL", "value": email_v}]),
            }
        )

    pii_df = pd.DataFrame(pii_rows)
    pii_df.to_csv(pii_dir / "pii_dev_100.csv", index=False)

    if populate_locked_test:
        test_df = _make_split(n_val_per_class, "TE", add_hn=True)
        test_df.to_csv(locked_dir / "test_balanced.csv", index=False)
        pii_df.to_csv(locked_dir / "pii_final_100.csv", index=False)

    return splits_dir, pii_dir, locked_dir, out_dir, canary_secrets


def test_e1_blocks_test_split_without_allow_locked_test(tmp_path: Path) -> None:
    """run_e1 and CLI reject --split test without --allow-locked-test before reading files."""
    splits_dir, pii_dir, locked_dir, out_dir, _ = _build_e1_fixture(tmp_path)

    with pytest.raises(PermissionError, match="allow-locked-test"):
        run_e1(
            split="test",
            allow_locked_test=False,
            splits_dir=splits_dir,
            pii_eval_dir=pii_dir,
            locked_dir=locked_dir,
            out_dir=out_dir,
            cache_dir=tmp_path / "cache",
            seeds=[42],
            skip_minilm=True,
        )

    rc = e1_cli_main(
        [
            "--split", "test",
            "--splits-dir", str(splits_dir),
            "--pii-eval-dir", str(pii_dir),
            "--locked-dir", str(locked_dir),
            "--out-dir", str(out_dir),
            "--skip-minilm",
        ]
    )
    assert rc == 1


def test_e1_val_end_to_end_outputs_metrics_and_hard_negative_fpr(tmp_path: Path) -> None:
    """End-to-end val run produces all 6 files, valid hard-negative FPR, and 7 PII rows."""
    splits_dir, pii_dir, locked_dir, out_dir, _ = _build_e1_fixture(
        tmp_path, n_train_per_class=10, n_val_per_class=6, include_hard_negatives=True
    )

    result = run_e1(
        split="val",
        allow_locked_test=False,
        splits_dir=splits_dir,
        pii_eval_dir=pii_dir,
        locked_dir=locked_dir,
        out_dir=out_dir,
        cache_dir=tmp_path / "cache",
        seeds=[42, 101],
        skip_minilm=True,
    )

    for key in ("per_seed", "summary", "pii_metrics", "fn_catalog", "summary_md", "metadata"):
        assert result["outputs"][key].exists()

    per_seed_df = pd.read_csv(result["outputs"]["per_seed"])
    assert len(per_seed_df) == 2
    for val in per_seed_df["gk_hard_negative_fpr"].tolist():
        assert np.isfinite(val)
        assert 0.0 <= float(val) <= 1.0

    pii_metrics_df = pd.read_csv(result["outputs"]["pii_metrics"])
    assert list(pii_metrics_df["entity_type"]) == list(PII_ENTITY_TYPES) + ["OVERALL_MICRO"]


def test_e1_fn_catalog_and_all_outputs_contain_zero_raw_secrets(tmp_path: Path) -> None:
    """Every output CSV/MD/JSON contains ZERO raw canary secrets while recording FN shape."""
    splits_dir, pii_dir, locked_dir, out_dir, canary_secrets = _build_e1_fixture(tmp_path)

    result = run_e1(
        split="val",
        allow_locked_test=False,
        splits_dir=splits_dir,
        pii_eval_dir=pii_dir,
        locked_dir=locked_dir,
        out_dir=out_dir,
        cache_dir=tmp_path / "cache",
        seeds=[42],
        skip_minilm=True,
    )

    fn_df = pd.read_csv(result["outputs"]["fn_catalog"])
    assert len(fn_df) == 1
    assert fn_df.iloc[0]["email_id"] == "PII_004"
    assert fn_df.iloc[0]["missed_type"] == "PASSWORD"
    assert fn_df.iloc[0]["pattern_shape"] == "a a a a a d d !"

    for out_file in result["outputs"].values():
        content = out_file.read_text(encoding="utf-8")
        for secret in canary_secrets:
            assert secret not in content, f"Secret leaked in {out_file.name}"
            assert secret.lower() not in content.lower(), f"Secret leaked in {out_file.name}"


def test_e1_zero_hard_negatives_fixture_does_not_crash(tmp_path: Path) -> None:
    """Eval split with zero is_hard_negative=1 rows yields NaN cleanly without ZeroDivisionError."""
    splits_dir, pii_dir, locked_dir, out_dir, _ = _build_e1_fixture(
        tmp_path, include_hard_negatives=False
    )

    result = run_e1(
        split="val",
        allow_locked_test=False,
        splits_dir=splits_dir,
        pii_eval_dir=pii_dir,
        locked_dir=locked_dir,
        out_dir=out_dir,
        cache_dir=tmp_path / "cache",
        seeds=[42],
        skip_minilm=True,
    )

    summary_df = pd.read_csv(result["outputs"]["summary"])
    assert np.isnan(summary_df.loc[0, "gk_hard_negative_fpr_mean"])


def test_e1_with_real_minilm_smoke_on_tiny_split(tmp_path: Path) -> None:
    """Real MiniLM E1 smoke run produces both tfidf and minilm rows plus latency stats."""
    splits_dir, pii_dir, locked_dir, out_dir, _ = _build_e1_fixture(
        tmp_path, n_train_per_class=4, n_val_per_class=4, include_hard_negatives=True
    )

    result = run_e1(
        split="val",
        allow_locked_test=False,
        splits_dir=splits_dir,
        pii_eval_dir=pii_dir,
        locked_dir=locked_dir,
        out_dir=out_dir,
        cache_dir=tmp_path / "cache",
        seeds=[42],
        skip_minilm=False,
    )

    summary_df = pd.read_csv(result["outputs"]["summary"])
    assert set(summary_df["backend"]) == {"tfidf", "minilm"}
    meta = json.loads(result["outputs"]["metadata"].read_text(encoding="utf-8"))
    assert meta["skip_minilm"] is False
    assert isinstance(meta["minilm_latency_ms"], dict)
    assert meta["minilm_latency_ms"]["median_ms"] > 0.0


def test_e1_cli_main_exits_0_on_val_and_allows_test_with_flag(tmp_path: Path) -> None:
    """CLI exits 0 on --split val and runs --split test only when --allow-locked-test is passed."""
    splits_dir, pii_dir, locked_dir, out_dir, _ = _build_e1_fixture(
        tmp_path, n_train_per_class=4, n_val_per_class=4, populate_locked_test=True
    )

    art_path = tmp_path / "e1_gk.joblib"
    rc_val = e1_cli_main(
        [
            "--split", "val",
            "--splits-dir", str(splits_dir),
            "--pii-eval-dir", str(pii_dir),
            "--locked-dir", str(locked_dir),
            "--out-dir", str(out_dir),
            "--cache-dir", str(tmp_path / "cache"),
            "--seeds", "42",
            "--skip-minilm",
            "--save-gatekeeper-artifact", str(art_path),
        ]
    )
    assert rc_val == 0
    assert art_path.exists()
    assert (out_dir / "e1_summary_val.md").exists()

    rc_test = e1_cli_main(
        [
            "--split", "test",
            "--allow-locked-test",
            "--locked-gatekeeper-artifact", str(art_path),
            "--splits-dir", str(splits_dir),
            "--pii-eval-dir", str(pii_dir),
            "--locked-dir", str(locked_dir),
            "--out-dir", str(out_dir),
            "--cache-dir", str(tmp_path / "cache"),
            "--seeds", "42",
            "--skip-minilm",
        ]
    )
    assert rc_test == 0
    assert (out_dir / "e1_summary_test.md").exists()


def test_e1_test_split_refuses_to_retune_without_locked_gatekeeper_artifact(tmp_path: Path) -> None:
    """Locked test E1 refuses to execute without --locked-gatekeeper-artifact."""
    splits_dir, pii_dir, locked_dir, out_dir, _ = _build_e1_fixture(
        tmp_path, n_train_per_class=4, n_val_per_class=4, populate_locked_test=True
    )
    with pytest.raises(ValueError, match="locked-gatekeeper-artifact"):
        run_e1(
            split="test",
            allow_locked_test=True,
            splits_dir=splits_dir,
            pii_eval_dir=pii_dir,
            locked_dir=locked_dir,
            out_dir=out_dir,
            cache_dir=tmp_path / "cache",
            seeds=[42],
            skip_minilm=True,
            locked_gatekeeper_artifact=None,
        )


def test_e1_val_threshold_calibration_and_artifact_reload_applies_tuned_tau(tmp_path: Path) -> None:
    """Saving E1 winner artifact embeds tuned tau_gk* and GatekeeperModel.load applies it."""
    from core.gatekeeper import GatekeeperModel

    splits_dir, pii_dir, locked_dir, out_dir, _ = _build_e1_fixture(
        tmp_path, n_train_per_class=8, n_val_per_class=6, include_hard_negatives=True
    )
    art_path = tmp_path / "winner_gk.joblib"
    result = run_e1(
        split="val",
        splits_dir=splits_dir,
        pii_eval_dir=pii_dir,
        locked_dir=locked_dir,
        out_dir=out_dir,
        cache_dir=tmp_path / "cache",
        seeds=[42],
        skip_minilm=True,
        save_gatekeeper_artifact=art_path,
    )
    assert art_path.exists()
    assert art_path.stat().st_size < 200 * 1024
    assert (out_dir / "e1_threshold_sweep_val.csv").exists()
    loaded = GatekeeperModel.load(art_path)
    expected_tau = float(result["metadata"]["winner_gatekeeper"]["threshold"])
    assert loaded.threshold == pytest.approx(expected_tau, abs=1e-9)
    assert loaded.metadata["threshold_source"] == "TUNED_ON_VAL"
    pred, prob = loaded.predict_one("Okta MFA locked out", "SSO authenticator token failed.")
    assert pred == int(prob >= expected_tau)


def test_preprocess_df_for_features_strips_html_and_masks_raw_pii() -> None:
    """preprocess_df_for_features strips HTML/signatures and masks PII while keeping IT signals."""
    df = pd.DataFrame(
        [
            {
                "subject": "Re: <b>VPN</b> crash",
                "body": "<p>Host 10.24.5.19:8443 failed for user@nexora.in.</p>\nBest regards,\nArun",
            }
        ]
    )
    out = preprocess_df_for_features(df)
    assert len(out) == 1
    assert "[IP_ADDR]:8443" in out[0]
    assert "[EMAIL]" in out[0]
    assert "user@nexora.in" not in out[0]
    assert "10.24.5.19" not in out[0]
    assert "Best regards" not in out[0]
