"""Adversarial unit tests for stdlib email cleaner."""

from __future__ import annotations

from core.cleaner import (
    clean_email_text,
    clean_email_text_with_stats,
    clean_subject_and_body,
)


def test_html_email_with_script_style_and_tables() -> None:
    """HTML styles/scripts are discarded and block tags separate lines cleanly."""
    raw = (
        "<style>body{color:red}</style>"
        "<script>alert('xss')</script>"
        "<div><p>VPN&nbsp;drops</p><p>Error HTTP 500.12</p></div>"
    )
    cleaned, stats = clean_email_text_with_stats(raw)
    assert cleaned == "VPN drops\nError HTTP 500.12"
    assert stats.html_stripped is True


def test_non_html_angle_brackets_preserved() -> None:
    """Technical angle brackets and comparisons survive without HTML false positives."""
    raw = "Latency < 200ms and value > 50, returned <null>"
    cleaned, stats = clean_email_text_with_stats(raw)
    assert cleaned == raw
    assert stats.html_stripped is False


def test_gmail_and_outlook_reply_chains_truncated() -> None:
    """Single-line Gmail, 2-line wrapped Gmail, Outlook dividers, and '>' quotes are removed."""
    gmail_single = (
        "VPN drops every 5 minutes on floor 3.\n\n"
        "On Mon, Dec 18, 2026 at 10:15 AM Support <help@nexora.in> wrote:\n"
        "> Previous ticket details here."
    )
    cleaned_g1, stats_g1 = clean_email_text_with_stats(gmail_single)
    assert cleaned_g1 == "VPN drops every 5 minutes on floor 3."
    assert stats_g1.reply_chain_removed is True

    gmail_wrapped = (
        "Okta MFA push timed out again.\n\n"
        "On Mon, Dec 18, 2026 at 10:15 AM Helpdesk <help@nexora.in>\n"
        "wrote:\n"
        "Old thread body."
    )
    cleaned_g2, stats_g2 = clean_email_text_with_stats(gmail_wrapped)
    assert cleaned_g2 == "Okta MFA push timed out again."
    assert stats_g2.reply_chain_removed is True

    outlook = (
        "Cannot export payroll ledger from ERP.\n\n"
        "-----Original Message-----\n"
        "From: Alice <alice@nexora.in>\n"
        "Sent: Monday, December 18, 2026 9:00 AM\n"
        "To: IT Support <support@nexora.in>\n"
        "Old message content."
    )
    cleaned_o, stats_o = clean_email_text_with_stats(outlook)
    assert cleaned_o == "Cannot export payroll ledger from ERP."
    assert stats_o.reply_chain_removed is True


def test_mid_body_thanks_not_over_stripped() -> None:
    """Mid-body 'Thanks,' must not truncate lines 4..12; trailing sign-off IS stripped."""
    lines = [
        "Unable to connect to production database.",
        "Hi team,",
        "Thanks,",
        "Here are the exact diagnostics:",
        "Step 1: Opened VPN client v3.14.2.",
        "Step 2: Connected to gateway.",
        "Step 3: Ran query tool.",
        "Step 4: Saw socket reset.",
        "Step 5: Retried authentication.",
        "Stack error ORA-01017 from 10.24.5.19:8443.",
        "Step 6: Verified local firewall.",
        "Please investigate urgently.",
        "Best regards,",
        "Arun",
        "Senior Analyst",
    ]
    cleaned, stats = clean_email_text_with_stats("\n".join(lines))
    assert "Stack error ORA-01017 from 10.24.5.19:8443." in cleaned
    assert "Please investigate urgently." in cleaned
    assert "Best regards" not in cleaned
    assert "Senior Analyst" not in cleaned
    assert stats.signature_removed is True


def test_confidentiality_disclaimer_removed() -> None:
    """Trailing corporate confidentiality disclaimer is stripped cleanly."""
    raw = (
        "SSO portal throws HTTP 500 after login.\n\n"
        "CONFIDENTIALITY NOTICE: This email and any attachments are confidential "
        "and intended solely for the use of the individual addressed."
    )
    cleaned, stats = clean_email_text_with_stats(raw)
    assert cleaned == "SSO portal throws HTTP 500 after login."
    assert stats.disclaimer_removed is True


def test_it_diagnostic_tokens_and_raw_pii_preserved_for_masker() -> None:
    """Diagnostic codes and raw PII entities survive cleaner intact for downstream masking."""
    raw = (
        "App crash HTTP 500.12 on client v3.14.2 with ORA-01017 at 10.24.5.19:8443.\n"
        "Reporter: user@nexora.in (EMP-44210), phone +91 98765 43210."
    )
    cleaned = clean_email_text(raw)
    for token in (
        "HTTP 500.12",
        "v3.14.2",
        "ORA-01017",
        "10.24.5.19:8443",
        "user@nexora.in",
        "EMP-44210",
        "+91 98765 43210",
    ):
        assert token in cleaned


def test_subject_re_fwd_normalization_and_single_line() -> None:
    """Subject strips HTML, collapses newlines, and removes repeated Re:/Fwd: prefixes."""
    subj, body = clean_subject_and_body("Re: Fwd:  <b>VPN</b>\nDown ", "Tunnel dropped.")
    assert subj == "VPN Down"
    assert body == "Tunnel dropped."


def test_unicode_bom_and_zero_width_chars_cleaned() -> None:
    """BOM, zero-width spaces, and NBSP are normalized cleanly."""
    assert clean_email_text("\ufeff\u200bHello\xa0World\u200c!") == "Hello World!"


def test_none_empty_and_quote_only_inputs_safe() -> None:
    """None, empty, whitespace, and quote-only inputs never crash."""
    assert clean_email_text(None) == ""
    assert clean_email_text("") == ""
    assert clean_email_text("   \n\t  ") == ""
    assert clean_email_text("> quoted line 1\n> quoted line 2") == ""


def test_idempotency() -> None:
    """Repeated cleaning produces identical output across diverse email shapes."""
    samples = [
        "<p>VPN&nbsp;down</p><p>Error 500</p>\nBest regards,\nArun",
        "Ticket <null> check.\n\nOn Mon, Dec 18, 2026 Help wrote:\n> old",
        "\ufeff  Hello\u200b   world\n\n\n\nCONFIDENTIALITY NOTICE: Do not share.",
        "Simple clean ticket without noise.",
    ]
    for sample in samples:
        once = clean_email_text(sample)
        twice = clean_email_text(once)
        assert twice == once
