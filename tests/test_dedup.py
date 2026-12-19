"""Unit tests for deterministic exact and TF-IDF near-duplicate removal."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from core.dedup import DROPPED_COLUMNS, normalize_for_dedup, remove_near_duplicates
from scripts.deduplicate_corpus import main as cli_main


def test_exact_duplicate_dropped_with_reason_exact() -> None:
    """Exact duplicates differing only in HTML tags, casing, and whitespace drop with EXACT."""
    df = pd.DataFrame(
        [
            {
                "email_id": "EML_0002",
                "subject": "<p>VPN   Access   Locked</p>",
                "body": "My account is locked after <b>three</b> attempts.\nPlease reset.",
            },
            {
                "email_id": "EML_0001",
                "subject": "vpn access locked",
                "body": "my account is locked after three attempts. please reset.",
            },
        ]
    )
    assert normalize_for_dedup(df.loc[0, "subject"], df.loc[0, "body"]) == normalize_for_dedup(
        df.loc[1, "subject"], df.loc[1, "body"]
    )

    clean_df, dropped_df = remove_near_duplicates(df, threshold=0.92)
    assert len(clean_df) == 1
    assert clean_df.iloc[0]["email_id"] == "EML_0001"
    assert list(dropped_df.columns) == DROPPED_COLUMNS
    assert len(dropped_df) == 1
    assert dropped_df.iloc[0]["kept_email_id"] == "EML_0001"
    assert dropped_df.iloc[0]["dropped_email_id"] == "EML_0002"
    assert dropped_df.iloc[0]["reason"] == "EXACT"


def test_near_duplicate_dropped_with_reason_near_dup() -> None:
    """Near-identical pair (> 0.92 cosine) drops the higher email_id with NEAR_DUP."""
    base_body = (
        "When attempting to sign into the corporate portal using SSO this morning "
        "my MFA authenticator push notification times out repeatedly and blocks access "
        "to the finance dashboard for the entire operations team."
    )
    near_body = (
        "When attempting to sign into the corporate portal using SSO this morning "
        "my MFA authenticator push notification times out repeatedly and blocks access "
        "to the finance dashboard for the operations team."
    )
    df = pd.DataFrame(
        [
            {
                "email_id": "EML_0020",
                "subject": "SSO MFA timeout blocking portal login",
                "body": near_body,
            },
            {
                "email_id": "EML_0010",
                "subject": "SSO MFA timeout blocking portal login",
                "body": base_body,
            },
        ]
    )

    clean_df, dropped_df = remove_near_duplicates(df, threshold=0.92)
    assert len(clean_df) == 1
    assert clean_df.iloc[0]["email_id"] == "EML_0010"
    assert len(dropped_df) == 1
    assert dropped_df.iloc[0]["kept_email_id"] == "EML_0010"
    assert dropped_df.iloc[0]["dropped_email_id"] == "EML_0020"
    assert dropped_df.iloc[0]["cosine_sim"] > 0.92
    assert dropped_df.iloc[0]["reason"] == "NEAR_DUP"


def test_distinct_it_tickets_preserved_100_percent(tmp_path: Path) -> None:
    """Distinct IT tickets across departments are preserved 100% and CLI writes outputs."""
    df = pd.DataFrame(
        [
            {
                "email_id": "EML_0101",
                "subject": "Okta MFA token locked out",
                "body": "Need an administrator to reset my Okta hardware token after phone replacement.",
            },
            {
                "email_id": "EML_0102",
                "subject": "Building B Wi-Fi DNS failures",
                "body": "Wireless packets drop every two minutes on the third floor subnet gateway.",
            },
            {
                "email_id": "EML_0103",
                "subject": "ERP payroll export HTTP 500 error",
                "body": "Clicking generate quarterly ledger throws an unhandled exception in the web portal.",
            },
            {
                "email_id": "EML_0104",
                "subject": "Q4 cloud vendor invoice approval",
                "body": "Please sign attached purchase order PO-88412 for annual software licensing renewal.",
            },
        ]
    )

    clean_df, dropped_df = remove_near_duplicates(df, threshold=0.92)
    assert len(clean_df) == 4
    assert len(dropped_df) == 0
    assert list(dropped_df.columns) == DROPPED_COLUMNS

    input_csv = tmp_path / "raw_curated.csv"
    output_csv = tmp_path / "clean.csv"
    log_csv = tmp_path / "dropped_duplicates.csv"
    df.to_csv(input_csv, index=False)

    exit_code = cli_main(
        [
            "--input",
            str(input_csv),
            "--output",
            str(output_csv),
            "--dropped-log",
            str(log_csv),
        ]
    )
    assert exit_code == 0
    assert output_csv.exists()
    assert log_csv.exists()
    assert len(pd.read_csv(output_csv)) == 4
