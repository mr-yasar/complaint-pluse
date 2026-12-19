"""Unit tests for Cohen's Kappa calculation, QWK, disagreement export, and validation."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from sklearn.metrics import cohen_kappa_score

from config.settings import ALL_CLASSES, PRIORITIES
from scripts.compute_kappa import compute_kappa_report, main as cli_main


def test_identical_labels_kappa_one_zero_disagreements(tmp_path: Path) -> None:
    """Identical primary and annotator2 labels yield kappa == 1.0 and 0 disagreements."""
    key_csv = tmp_path / "_dual_annotation_key.csv"
    dept_csv = tmp_path / "annotator2_dept.csv"
    prio_csv = tmp_path / "annotator2_prio.csv"
    out_dir = tmp_path / "tables"

    depts = ["IT_ACCESS", "NETWORK", "APPLICATION", "NON_IT"] * 4
    prios = ["P1", "P2", "P3", "P4"] * 4
    ids = [f"EML_{i:03d}" for i in range(1, len(depts) + 1)]

    pd.DataFrame(
        {
            "email_id": ids,
            "department": depts,
            "priority_level": prios,
            "is_multi_issue": [0] * len(ids),
        }
    ).to_csv(key_csv, index=False)

    pd.DataFrame(
        {
            "email_id": ids,
            "subject": [f"Sub {eid}" for eid in ids],
            "body": [f"Body {eid}" for eid in ids],
            "annotator2_department": depts,
        }
    ).to_csv(dept_csv, index=False)

    pd.DataFrame(
        {
            "email_id": ids,
            "subject": [f"Sub {eid}" for eid in ids],
            "body": [f"Body {eid}" for eid in ids],
            "annotator2_priority": prios,
        }
    ).to_csv(prio_csv, index=False)

    exit_code = cli_main(
        [
            "--primary-key",
            str(key_csv),
            "--annotator2-dept",
            str(dept_csv),
            "--annotator2-priority",
            str(prio_csv),
            "--out-dir",
            str(out_dir),
        ]
    )
    assert exit_code == 0

    summary = json.loads((out_dir / "kappa_summary.json").read_text(encoding="utf-8"))
    disagreements = pd.read_csv(out_dir / "dept_disagreements.csv")

    assert summary["department"]["kappa"] == 1.0
    assert summary["department"]["raw_agreement_pct"] == 100.0
    assert summary["department"]["status"] == "PASS"
    assert summary["department"]["disagreement_count"] == 0
    assert summary["priority"]["unweighted_kappa"] == 1.0
    assert summary["priority"]["quadratic_weighted_kappa"] == 1.0
    assert summary["priority"]["status"] == "PASS"
    assert summary["overall_status"] == "PASS"
    assert len(disagreements) == 0
    assert list(disagreements.columns) == [
        "email_id",
        "primary_dept",
        "annotator2_dept",
        "subject",
        "body",
        "adjudicated_dept",
        "adjudication_reason",
    ]


def test_known_disagreement_fixture_exact_kappa_and_rows(tmp_path: Path) -> None:
    """Known disagreement fixture produces exact sklearn kappa, QWK, and disagreement CSV rows."""
    key_csv = tmp_path / "key.csv"
    dept_csv = tmp_path / "dept.csv"
    prio_csv = tmp_path / "prio.csv"
    out_dir = tmp_path / "tables"

    ids = [f"EML_{i:03d}" for i in range(1, 13)]
    primary_depts = [
        "IT_ACCESS", "IT_ACCESS", "IT_ACCESS",
        "NETWORK", "NETWORK", "NETWORK",
        "APPLICATION", "APPLICATION", "APPLICATION",
        "NON_IT", "NON_IT", "NON_IT",
    ]
    ann2_depts = [
        "IT_ACCESS", "IT_ACCESS", "APPLICATION",
        "NETWORK", "NETWORK", "NETWORK",
        "APPLICATION", "APPLICATION", "IT_ACCESS",
        "NON_IT", "NON_IT", "NON_IT",
    ]
    primary_prios = ["P1", "P1", "P2", "P2", "P3", "P3", "P4", "P4"]
    ann2_prios = ["P1", "P2", "P2", "P2", "P3", "P4", "P4", "P4"]

    pd.DataFrame(
        {
            "email_id": ids,
            "department": primary_depts,
            "priority_level": primary_prios + ["P4"] * 4,
            "is_multi_issue": [0] * 12,
        }
    ).to_csv(key_csv, index=False)

    pd.DataFrame(
        {
            "email_id": ids,
            "subject": [f"Sub {i}" for i in ids],
            "body": [f"Body {i}" for i in ids],
            "annotator2_department": ann2_depts,
        }
    ).to_csv(dept_csv, index=False)

    pd.DataFrame(
        {
            "email_id": ids[:8],
            "annotator2_priority": ann2_prios,
        }
    ).to_csv(prio_csv, index=False)

    summary = compute_kappa_report(
        primary_key_path=key_csv,
        annotator2_dept_path=dept_csv,
        annotator2_priority_path=prio_csv,
        out_dir=out_dir,
    )

    expected_dept_kappa = round(
        float(cohen_kappa_score(primary_depts, ann2_depts, labels=list(ALL_CLASSES))), 6
    )
    expected_prio_kappa = round(
        float(cohen_kappa_score(primary_prios, ann2_prios, labels=list(PRIORITIES))), 6
    )
    expected_prio_qwk = round(
        float(
            cohen_kappa_score(
                primary_prios, ann2_prios, labels=list(PRIORITIES), weights="quadratic"
            )
        ),
        6,
    )

    assert summary["department"]["kappa"] == expected_dept_kappa
    assert summary["department"]["disagreement_count"] == 2
    assert summary["priority"]["unweighted_kappa"] == expected_prio_kappa
    assert summary["priority"]["quadratic_weighted_kappa"] == expected_prio_qwk

    dis_df = pd.read_csv(out_dir / "dept_disagreements.csv")
    assert len(dis_df) == 2
    assert set(dis_df["email_id"]) == {"EML_003", "EML_009"}


def test_invalid_label_raises_value_error(tmp_path: Path) -> None:
    """Invalid department enum label in annotator2 CSV raises ValueError."""
    key_csv = tmp_path / "key.csv"
    dept_csv = tmp_path / "dept_bad.csv"

    pd.DataFrame(
        {
            "email_id": ["EML_001", "EML_002"],
            "department": ["IT_ACCESS", "NETWORK"],
            "priority_level": ["P1", "P2"],
            "is_multi_issue": [0, 0],
        }
    ).to_csv(key_csv, index=False)

    pd.DataFrame(
        {
            "email_id": ["EML_001", "EML_002"],
            "annotator2_department": ["IT_ACCESS", "INVALID_DEPT"],
        }
    ).to_csv(dept_csv, index=False)

    with pytest.raises(ValueError, match="Invalid label"):
        compute_kappa_report(
            primary_key_path=key_csv,
            annotator2_dept_path=dept_csv,
            out_dir=tmp_path / "tables",
        )
