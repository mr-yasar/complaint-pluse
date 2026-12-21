"""End-to-end non-mocked tests for scripts/run_heavy_email_sandbox.py."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from config.settings import LOCKED_TEST_DIR, PII_EVAL_DIR, RAW_DIR, SPLITS_DIR
from core.classifier import ITDepartmentClassifier
from core.clustering import SphericalKMeansClusterer
from core.gatekeeper import GatekeeperModel
from core.novelty import NoveltyGate
from scripts.run_heavy_email_sandbox import (
    HEAVY_STRESS_EMAILS,
    add_labeled_email_to_sandbox,
    run_heavy_sandbox,
    train_sandbox_models,
)


def test_heavy_7_sandbox_runs_end_to_end_with_zero_pii_leaks(tmp_path: Path) -> None:
    """7 heavy adversarial emails run cleanly on real CPU MiniLM + SQLite with 0 PII leaks."""
    sandbox_dir = tmp_path / "sandbox"
    report = run_heavy_sandbox(sandbox_dir=sandbox_dir, reset=True)

    assert report["canary_pii_leaks"] == 0
    cases = {row["case_id"]: row for row in report["cases"]}
    assert len(cases) == 7

    assert cases["HEAVY_01"]["gatekeeper_is_it"] == 1
    assert cases["HEAVY_01"]["predicted_department"] == "IT_ACCESS"
    assert cases["HEAVY_01"]["pii_redaction_count"] >= 6

    assert cases["HEAVY_02"]["gatekeeper_is_it"] == 1
    assert cases["HEAVY_02"]["predicted_department"] == "NETWORK"

    assert cases["HEAVY_03"]["gatekeeper_is_it"] == 1
    assert cases["HEAVY_03"]["predicted_department"] == "APPLICATION"

    assert cases["HEAVY_04"]["gatekeeper_is_it"] == 0
    assert cases["HEAVY_05"]["gatekeeper_is_it"] == 0
    assert "EMP_ID" in cases["HEAVY_05"]["pii_types"]

    if cases["HEAVY_06"]["is_novel"]:
        for key in ("S_IT_ACCESS", "S_NETWORK", "S_APPLICATION"):
            assert abs(cases["HEAVY_06"][key] - (1.0 / 3.0)) < 1e-5

    with sqlite3.connect(str(sandbox_dir / "sandbox.db")) as conn:
        rows = conn.execute(
            "SELECT masked_subject, masked_body FROM intake_queue ORDER BY queue_id ASC"
        ).fetchall()
    assert len(rows) == 7
    body_h1 = rows[0][1]
    body_h2 = rows[1][1]
    body_h3 = rows[2][1]
    assert "password is expired" in body_h1.lower()
    assert ":8443" in body_h2
    assert "HTTP 500.12" in body_h2
    assert "999.999.1.1" in body_h2
    assert "ORA-01017" in body_h3
    assert "INC-55210" in body_h3

    raw_db_bytes = b"".join(p.read_bytes() for p in sandbox_dir.glob("sandbox.db*") if p.is_file())
    report_text = (sandbox_dir / "heavy_7_report.json").read_text(encoding="utf-8")
    for case in HEAVY_STRESS_EMAILS:
        for secret in case.canary_secrets:
            assert secret.encode("utf-8") not in raw_db_bytes
            assert secret not in report_text


def test_incremental_add_email_masks_pii_and_retrains_cleanly(tmp_path: Path) -> None:
    """Adding a labeled email masks raw PII before saving CSV and retrains < 200 KB models."""
    sandbox_dir = tmp_path / "sandbox"
    run_heavy_sandbox(sandbox_dir=sandbox_dir, reset=True)

    train_csv = sandbox_dir / "sandbox_train.csv"
    before_n = len(pd.read_csv(train_csv))
    canary_pwd = "AddRetrainCanary#91!"

    add_labeled_email_to_sandbox(
        sandbox_dir=sandbox_dir,
        subject_raw="VPN concentrator disconnect alert",
        body_raw=f"Temporary password is {canary_pwd} on gateway 10.55.66.77.",
        label="NETWORK",
    )
    train_summary = train_sandbox_models(sandbox_dir=sandbox_dir)
    after_n = len(pd.read_csv(train_csv))

    assert after_n == before_n + 1
    assert train_summary["n_train_total"] == after_n
    assert canary_pwd not in train_csv.read_text(encoding="utf-8")
    assert "10.55.66.77" not in train_csv.read_text(encoding="utf-8")

    models_dir = sandbox_dir / "models"
    for fname in ("gatekeeper.joblib", "classifier.joblib", "clusterer.joblib", "novelty_gate.json"):
        fpath = models_dir / fname
        assert fpath.exists()
        assert fpath.stat().st_size < 200 * 1024

    gk = GatekeeperModel.load(models_dir / "gatekeeper.joblib")
    clf = ITDepartmentClassifier.load(models_dir / "classifier.joblib")
    clu = SphericalKMeansClusterer.load(models_dir / "clusterer.joblib")
    assert clu.centroids_ is not None
    gate = NoveltyGate.load_json(models_dir / "novelty_gate.json", centroids=clu.centroids_)
    assert gk.is_fitted and clf.is_fitted and clu.is_fitted and gate.tau_nov >= 0.20


def test_custom_single_email_scoring_returns_full_trace(tmp_path: Path) -> None:
    """Custom single-email scoring appends CUSTOM_01 trace without leaking custom_sender."""
    sandbox_dir = tmp_path / "sandbox"
    custom_sender = "custom.vip@nexora.in"
    report = run_heavy_sandbox(
        sandbox_dir=sandbox_dir,
        reset=True,
        custom_subject="Corporate VPN dropping with HTTP 500.12",
        custom_body="AnyConnect tunnel keeps dropping on branch gateway 10.11.22.33:8443.",
        custom_sender=custom_sender,
    )
    cases = {row["case_id"]: row for row in report["cases"]}
    assert "CUSTOM_01" in cases
    custom = cases["CUSTOM_01"]
    assert custom["gatekeeper_is_it"] == 1
    assert custom["predicted_department"] == "NETWORK"
    assert abs(custom["P_IT_ACCESS"] + custom["P_NETWORK"] + custom["P_APPLICATION"] - 1.0) < 1e-4
    assert custom_sender not in json.dumps(report)


def test_sandbox_never_touches_real_data_directories(tmp_path: Path) -> None:
    """Sandbox execution leaves real data directories byte-identical and rejects protected paths."""
    with pytest.raises(ValueError, match="protected workspace path"):
        run_heavy_sandbox(sandbox_dir=RAW_DIR, reset=False)

    def _snapshot(folders: tuple[Path, ...]) -> dict[str, tuple[int, int]]:
        snap: dict[str, tuple[int, int]] = {}
        for folder in folders:
            for p in sorted(folder.rglob("*")):
                if p.is_file():
                    st = p.stat()
                    snap[str(p.resolve())] = (int(st.st_size), int(st.st_mtime_ns))
        return snap

    protected = (RAW_DIR, SPLITS_DIR, PII_EVAL_DIR, LOCKED_TEST_DIR)
    before = _snapshot(protected)
    run_heavy_sandbox(sandbox_dir=tmp_path / "isolated_sandbox", reset=True)
    after = _snapshot(protected)
    assert after == before, "Sandbox run modified or created files inside real data directories!"

