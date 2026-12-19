"""Unit tests for canonical and suite-level dataset validation."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from config.settings import ALL_CLASSES
from core.data_validator import (
    validate_canonical_df,
    validate_core_suite,
    validate_pii_suite,
    validate_skewed_suite,
)
from scripts.validate_curated_data import main as cli_main


def _make_row(
    idx: int,
    *,
    department: str = "IT_ACCESS",
    priority_level: str | None = "P2",
    is_multi_issue: int = 0,
    is_hard_negative: int = 0,
    source_type: str = "PUBLIC_ANONYMIZED",
    generation_method: str = "REAL_PUBLIC",
    template_id: str | None = None,
    sub_issue_id: str | None = None,
    novelty_split_tag: str = "KNOWN",
) -> dict:
    """Build one canonical complaint row for tests."""
    return {
        "email_id": f"EML_{idx:05d}",
        "sender_raw": f"user{idx}@example.edu",
        "subject": f"Support ticket subject {idx}",
        "body": f"Detailed complaint body describing issue {idx}.",
        "department": department,
        "priority_level": priority_level,
        "is_multi_issue": is_multi_issue,
        "is_hard_negative": is_hard_negative,
        "source_type": source_type,
        "generation_method": generation_method,
        "template_id": template_id,
        "sub_issue_id": sub_issue_id,
        "novelty_split_tag": novelty_split_tag,
    }


def test_valid_canonical_df_passes() -> None:
    """A clean canonical DataFrame with valid IT and NON_IT rows passes."""
    rows = [
        _make_row(1, department="IT_ACCESS", priority_level="P1"),
        _make_row(2, department="NETWORK", priority_level="P2", is_multi_issue=1),
        _make_row(
            3,
            department="APPLICATION",
            priority_level="P3",
            source_type="SYNTHETIC_CONTROLLED",
            generation_method="TEMPLATE_CONTROLLED",
            template_id="TPL_APP_01",
            sub_issue_id="SUB_APP_CRASH",
        ),
        _make_row(4, department="NON_IT", priority_level="P4", is_hard_negative=1),
    ]
    df = pd.DataFrame(rows)
    report = validate_canonical_df(df, "unit_valid")
    assert report.passed is True
    assert report.errors == []
    assert report.summary["row_count"] == 4


def test_missing_template_id_on_synthetic_fails() -> None:
    """SYNTHETIC_CONTROLLED rows without template_id must fail validation."""
    df = pd.DataFrame(
        [
            _make_row(
                1,
                department="APPLICATION",
                priority_level="P2",
                source_type="SYNTHETIC_CONTROLLED",
                generation_method="TEMPLATE_CONTROLLED",
                template_id="",
                sub_issue_id="SUB_01",
            )
        ]
    )
    report = validate_canonical_df(df, "missing_tpl")
    assert report.passed is False
    assert any("template_id" in err for err in report.errors)


def test_hard_negative_on_network_fails() -> None:
    """is_hard_negative=1 with department='NETWORK' must fail validation."""
    df = pd.DataFrame(
        [
            _make_row(
                1,
                department="NETWORK",
                priority_level="P2",
                is_hard_negative=1,
            )
        ]
    )
    report = validate_canonical_df(df, "bad_hard_neg")
    assert report.passed is False
    assert any("is_hard_negative=1" in err and "NON_IT" in err for err in report.errors)


def test_duplicate_email_id_fails() -> None:
    """Duplicate email_id values must fail validation."""
    df = pd.DataFrame(
        [
            _make_row(1, department="IT_ACCESS", priority_level="P2"),
            _make_row(1, department="NETWORK", priority_level="P3"),
        ]
    )
    report = validate_canonical_df(df, "dup_id")
    assert report.passed is False
    assert any("duplicate" in err.lower() for err in report.errors)


def test_missing_priority_on_it_access_fails() -> None:
    """Missing priority_level on IT_ACCESS row must fail validation."""
    df = pd.DataFrame([_make_row(1, department="IT_ACCESS", priority_level=None)])
    report = validate_canonical_df(df, "missing_prio")
    assert report.passed is False
    assert any("priority_level" in err for err in report.errors)


def test_suite_validators_core_skewed_pii_and_cli(tmp_path: Path) -> None:
    """Verify exact target counts for Core, Skewed, and PII suites plus CLI exit codes."""
    # Core suite: 2,000 rows (500/class, 100 NON_IT hard negatives, 300 synthetic controlled)
    core_rows: list[dict] = []
    idx = 1
    synth_remaining = 300
    for dept in ALL_CLASSES:
        for offset in range(500):
            is_synth = synth_remaining > 0 and offset < 75
            if is_synth:
                synth_remaining -= 1
            hard_neg = 1 if (dept == "NON_IT" and offset < 120) else 0
            core_rows.append(
                _make_row(
                    idx,
                    department=dept,
                    priority_level="P4" if dept == "NON_IT" else "P2",
                    is_hard_negative=hard_neg,
                    source_type="SYNTHETIC_CONTROLLED" if is_synth else "PUBLIC_ANONYMIZED",
                    generation_method="TEMPLATE_CONTROLLED" if is_synth else "REAL_PUBLIC",
                    template_id=f"TPL_{dept}_{offset:03d}" if is_synth else None,
                    sub_issue_id=f"SUB_{dept}_{offset:03d}" if is_synth else None,
                )
            )
            idx += 1

    core_df = pd.DataFrame(core_rows)
    core_report = validate_core_suite(core_df)
    assert core_report.passed is True

    # Skewed suite: 500 rows (NON_IT=275, IT_ACCESS=100, APPLICATION=75, NETWORK=50, synth=100)
    skewed_spec = {"NON_IT": 275, "IT_ACCESS": 100, "APPLICATION": 75, "NETWORK": 50}
    skewed_rows: list[dict] = []
    synth_left = 100
    for dept, count in skewed_spec.items():
        for offset in range(count):
            is_synth = synth_left > 0
            if is_synth:
                synth_left -= 1
            skewed_rows.append(
                _make_row(
                    idx,
                    department=dept,
                    priority_level="P4" if dept == "NON_IT" else "P3",
                    source_type="SYNTHETIC_CONTROLLED" if is_synth else "PUBLIC_ANONYMIZED",
                    generation_method="TEMPLATE_CONTROLLED" if is_synth else "REAL_PUBLIC",
                    template_id=f"TPL_SK_{offset:03d}" if is_synth else None,
                    sub_issue_id=f"SUB_SK_{offset:03d}" if is_synth else None,
                )
            )
            idx += 1

    skewed_df = pd.DataFrame(skewed_rows)
    skewed_report = validate_skewed_suite(skewed_df)
    assert skewed_report.passed is True

    # PII suite: 200 rows + valid pii_entities_json list
    pii_rows: list[dict] = []
    for offset in range(200):
        row = _make_row(
            idx,
            department="IT_ACCESS",
            priority_level="P2",
            source_type="SYNTHETIC_CONTROLLED",
            generation_method="HAND_AUTHORED",
            template_id=f"TPL_PII_{offset:03d}",
            sub_issue_id="SUB_PII_MASK",
        )
        email_val = f"alice{offset}@example.edu"
        row["body"] = f"Locked account reset requested for {email_val} in portal."
        row["pii_entities_json"] = json.dumps([{"type": "EMAIL", "value": email_val}])
        pii_rows.append(row)
        idx += 1

    pii_df = pd.DataFrame(pii_rows)
    assert validate_pii_suite(pii_df).passed is True

    core_csv = tmp_path / "core.csv"
    skewed_csv = tmp_path / "skewed.csv"
    pii_csv = tmp_path / "pii.csv"
    core_df.to_csv(core_csv, index=False)
    skewed_df.to_csv(skewed_csv, index=False)
    pii_df.to_csv(pii_csv, index=False)

    assert cli_main(["--core", str(core_csv), "--skewed", str(skewed_csv), "--pii", str(pii_csv)]) == 0

    # Corrupt one PII row with invalid JSON -> CLI must exit 1
    bad_pii_df = pii_df.copy()
    bad_pii_df.loc[0, "pii_entities_json"] = "{not-a-list"
    bad_pii_csv = tmp_path / "bad_pii.csv"
    bad_pii_df.to_csv(bad_pii_csv, index=False)
    assert cli_main(["--pii", str(bad_pii_csv)]) == 1
