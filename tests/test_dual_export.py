"""Unit tests for blind dual-annotation CSV export and key verification."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from config.settings import ALL_CLASSES
from scripts.export_dual_annotation import (
    BLIND_DEPT_COLUMNS,
    BLIND_PRIORITY_COLUMNS,
    KEY_COLUMNS,
    PILOT_COLUMNS,
    main as cli_main,
)


def _build_balanced_fixture(path: Path, per_class: int = 50) -> pd.DataFrame:
    """Create a 200-row balanced canonical CSV fixture (50 per class)."""
    rows: list[dict] = []
    idx = 1
    for dept in ALL_CLASSES:
        for offset in range(per_class):
            rows.append(
                {
                    "email_id": f"EML_{idx:04d}",
                    "sender_raw": f"user{idx}@example.edu",
                    "subject": f"{dept} ticket subject {offset}",
                    "body": f"Complaint body details for {dept} case {offset}.",
                    "department": dept,
                    "priority_level": "P4" if dept == "NON_IT" else f"P{(offset % 4) + 1}",
                    "is_multi_issue": 1 if offset % 5 == 0 else 0,
                    "is_hard_negative": 1 if (dept == "NON_IT" and offset < 10) else 0,
                    "source_type": "PUBLIC_ANONYMIZED",
                    "generation_method": "REAL_PUBLIC",
                    "template_id": "",
                    "sub_issue_id": "",
                    "novelty_split_tag": "KNOWN",
                }
            )
            idx += 1

    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df


def test_blind_export_columns_disjointness_and_it_only_priority(tmp_path: Path) -> None:
    """Verify blind exports strip ground-truth columns, pilot/blind are disjoint, and priority is IT-only."""
    input_csv = tmp_path / "curated_200.csv"
    out_dir = tmp_path / "processed"
    _build_balanced_fixture(input_csv, per_class=50)

    exit_code = cli_main(
        [
            "--input",
            str(input_csv),
            "--out-dir",
            str(out_dir),
            "--pilot-size",
            "20",
            "--dept-size",
            "80",
            "--priority-size",
            "24",
            "--seed",
            "42",
        ]
    )
    assert exit_code == 0

    pilot_df = pd.read_csv(out_dir / "pilot_50.csv")
    blind_dept_df = pd.read_csv(out_dir / "blind_400_dept.csv")
    blind_prio_df = pd.read_csv(out_dir / "blind_80_priority.csv")
    key_df = pd.read_csv(out_dir / "_dual_annotation_key.csv")

    assert list(pilot_df.columns) == PILOT_COLUMNS
    assert list(blind_dept_df.columns) == BLIND_DEPT_COLUMNS
    assert list(blind_prio_df.columns) == BLIND_PRIORITY_COLUMNS
    assert list(key_df.columns) == KEY_COLUMNS

    assert len(pilot_df) == 20
    assert len(blind_dept_df) == 80
    assert len(blind_prio_df) == 24

    # 1. Assert primary label columns are NOT in blind CSVs
    for forbidden in ("department", "priority_level"):
        assert forbidden not in blind_dept_df.columns
        assert forbidden not in blind_prio_df.columns

    # 2. Assert 0 email_id overlap between pilot and blind sets
    pilot_ids = set(pilot_df["email_id"])
    dept_ids = set(blind_dept_df["email_id"])
    prio_ids = set(blind_prio_df["email_id"])

    assert pilot_ids.isdisjoint(dept_ids)
    assert pilot_ids.isdisjoint(prio_ids)
    assert prio_ids.issubset(dept_ids)

    # 3. Assert blind_80_priority.csv contains 0 NON_IT rows (verified via key)
    key_lookup = key_df.set_index("email_id")["department"].to_dict()
    prio_departments = [key_lookup[eid] for eid in blind_prio_df["email_id"]]
    assert "NON_IT" not in prio_departments
    assert set(prio_departments) == {"IT_ACCESS", "NETWORK", "APPLICATION"}
