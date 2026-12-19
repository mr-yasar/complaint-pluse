"""Adversarial unit tests for 6-entity PII masking and HMAC sender pseudonymization."""

from __future__ import annotations

import pytest

from core.pii_masker import (
    abstract_pattern_shape,
    hash_sender,
    is_secret_leaked,
    mask_email,
    mask_text,
)


def test_hash_sender_determinism_normalization_and_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HMAC sender hashing normalizes case/whitespace/NFKC and fails fast on bad secret/input."""
    monkeypatch.setenv("CP_HMAC_SECRET", "0123456789abcdef0123456789abcdef")

    h1 = hash_sender("  Alice@Nexora.IN ")
    h2 = hash_sender("alice@nexora.in")
    assert h1 == h2
    assert len(h1) == 64
    assert all(ch in "0123456789abcdef" for ch in h1)

    with pytest.raises(ValueError, match="non-empty string"):
        hash_sender("   ")

    monkeypatch.delenv("CP_HMAC_SECRET", raising=False)
    with pytest.raises(RuntimeError, match="CP_HMAC_SECRET must be set and >= 16 chars"):
        hash_sender("alice@nexora.in")

    monkeypatch.setenv("CP_HMAC_SECRET", "too_short")
    with pytest.raises(RuntimeError, match="CP_HMAC_SECRET must be set and >= 16 chars"):
        hash_sender("alice@nexora.in")


def test_all_6_pii_entities_masked_in_single_realistic_email() -> None:
    """Mixed email redacts all 6 PII entity types with zero surviving raw secrets."""
    jwt_tok = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiI5ODc2NTQzMjEwIn0.abc123def456"
    pwd_val = "Nexora@2026!"
    email_val = "priya.nair@nexora.in"
    ip_val = "10.24.5.19"
    emp_val = "EMP-44210"
    phone_val = "+91 98765 43210"

    raw = (
        f"Hi IT, token {jwt_tok} failed. Temporary password is {pwd_val}. "
        f"Reply to {email_val} from host {ip_val}:8443. "
        f"Reporter {emp_val}, callback {phone_val}."
    )
    res = mask_text(raw)

    assert res.redaction_count == 6
    assert res.pii_types == {
        "AUTH_TOKEN": 1,
        "EMAIL": 1,
        "EMP_ID": 1,
        "IP_ADDR": 1,
        "PASSWORD": 1,
        "PHONE": 1,
    }
    assert sum(res.pii_types.values()) == res.redaction_count
    assert "[IP_ADDR]:8443" in res.masked_text

    for secret in (jwt_tok, pwd_val, email_val, ip_val, emp_val, phone_val):
        assert is_secret_leaked(res.masked_text, secret) is False


def test_password_routing_cues_preserved_while_secrets_masked() -> None:
    """Non-secret password status phrases stay unmasked; actual passwords are masked."""
    cue_text = "My AD password is expired and password reset failed"
    cue_res = mask_text(cue_text)
    assert cue_res.redaction_count == 0
    assert cue_res.pii_types == {}
    assert cue_res.masked_text == cue_text

    secret_text = "My temp password is Nexora@99! please check"
    secret_res = mask_text(secret_text)
    assert secret_res.masked_text == "My temp password is [PASSWORD] please check"
    assert secret_res.redaction_count == 1
    assert secret_res.pii_types == {"PASSWORD": 1}


def test_auth_token_variants_jwt_bearer_aws_contextual() -> None:
    """JWT, Bearer, AWS AKIA, and contextual API key tokens mask cleanly without phone/emp collisions."""
    jwt_tok = "eyJhbGciOiJIUzI1NiJ9.eyJ1aWQiOiIxMjM0NTY3ODkwIn0.sig9876543210"
    bearer_tok = "Bearer AbCdEf1234567890XyZ987654"
    aws_key = "AKIAIOSFODNN7EXAMPLE"
    ctx_secret = "token_9876543210_secret_xyz"

    raw = (
        f"Header: {bearer_tok}; JWT: {jwt_tok}; "
        f"AWS: {aws_key}; api_key={ctx_secret}"
    )
    res = mask_text(raw)

    assert res.redaction_count == 4
    assert res.pii_types == {"AUTH_TOKEN": 4}
    assert "Bearer [AUTH_TOKEN]" in res.masked_text
    assert "api_key=[AUTH_TOKEN]" in res.masked_text
    assert "[PHONE]" not in res.masked_text
    assert "[EMP_ID]" not in res.masked_text
    for raw_tok in (jwt_tok, "AbCdEf1234567890XyZ987654", aws_key, ctx_secret):
        assert is_secret_leaked(res.masked_text, raw_tok) is False


def test_ip_v4_port_preservation_and_v6_masking() -> None:
    """IPv4 keeps diagnostic port; valid IPv6 masks cleanly; timestamps stay intact."""
    res_v4 = mask_text("Gateway 10.24.5.19:8443 timed out.")
    assert res_v4.masked_text == "Gateway [IP_ADDR]:8443 timed out."
    assert res_v4.pii_types == {"IP_ADDR": 1}

    res_v6 = mask_text("Node fe80::1ff:fe23:4567:890a and 2001:0db8:85a3::8a2e:0370:7334 at 12:30:45")
    assert res_v6.masked_text == "Node [IP_ADDR] and [IP_ADDR] at 12:30:45"
    assert res_v6.pii_types == {"IP_ADDR": 2}


def test_negative_false_positives_versions_errors_tickets_dates() -> None:
    """Software versions, HTTP/ORA codes, ticket IDs, dates, and invalid IPs are never masked."""
    text = (
        "Upgraded to v3.14.2 and version 10.0.19045.1, got HTTP 500.12 on "
        "INC-123456 / TKT-9081 / ORA-01017 on 2026-12-18 (invalid IP 999.999.1.1)"
    )
    res = mask_text(text)
    assert res.redaction_count == 0
    assert res.pii_types == {}
    assert res.masked_text == text


def test_phone_indian_and_international_formats_plus_epoch_guard() -> None:
    """Indian, standalone 10-digit, and US phones mask while epochs and 14-digit IDs do not."""
    res = mask_text("Call +91 98765 43210, 9876543210, or (415) 555-2671.")
    assert res.redaction_count == 3
    assert res.pii_types == {"PHONE": 3}
    assert res.masked_text == "Call [PHONE], [PHONE], or [PHONE]."

    guard_text = "Log epoch 1766068200 and invoice 98765432101234 at 14:30:00"
    guard_res = mask_text(guard_text)
    assert guard_res.redaction_count == 0
    assert guard_res.masked_text == guard_text


def test_emp_id_variants_and_ticket_prefix_guard() -> None:
    """Employee ID prefixes mask while IT ticket/SOP prefixes remain untouched."""
    res = mask_text("Users EMP-44210, EID9081, ID#12345 hit INC-44210, REQ-9081, SOP-1004.")
    assert res.redaction_count == 3
    assert res.pii_types == {"EMP_ID": 3}
    assert res.masked_text == "Users [EMP_ID], [EMP_ID], [EMP_ID] hit INC-44210, REQ-9081, SOP-1004."


def test_mask_email_merges_subject_and_body_counts_accurately() -> None:
    """mask_email masks subject and body separately and sums entity counts cleanly."""
    subj, body, total, merged = mask_email(
        "Access for EMP-12345",
        "Contact user@nexora.in or +91 98765 43210; host 10.0.0.5 down.",
    )
    assert subj == "Access for [EMP_ID]"
    assert body == "Contact [EMAIL] or [PHONE]; host [IP_ADDR] down."
    assert total == 4
    assert merged == {"EMAIL": 1, "EMP_ID": 1, "IP_ADDR": 1, "PHONE": 1}


def test_abstract_pattern_shape_contains_zero_original_alphanumerics() -> None:
    """Pattern shape abstraction replaces all letters/digits and leaks zero secret characters."""
    assert abstract_pattern_shape("+91-98765-43210") == "+dd-ddddd-ddddd"
    assert abstract_pattern_shape("EMP-12345") == "aaa-ddddd"
    assert abstract_pattern_shape("Alice99@Nexora.in") == "aaaaadd@aaaaaa.aa"


def test_idempotency() -> None:
    """Second masking pass leaves placeholders unchanged and records redaction_count == 0."""
    samples = [
        "My AD password is Nexora@2026! and IP is 10.24.5.19:8443.",
        "Bearer AbCdEf1234567890XyZ987654 for user@nexora.in (EMP-44210).",
        "My AD password is expired on INC-12345.",
        "",
    ]
    for sample in samples:
        first = mask_text(sample)
        second = mask_text(first.masked_text)
        assert second.masked_text == first.masked_text
        assert second.redaction_count == 0
        assert second.pii_types == {}


def test_mask_text_none_and_empty_safe() -> None:
    """None and empty string return empty MaskResult without error."""
    assert mask_text(None).masked_text == ""
    assert mask_text(None).redaction_count == 0
    assert mask_text("").pii_types == {}


def test_email_mailto_and_github_slack_tokens_masked() -> None:
    """mailto: links and GitHub/Open-format/Slack prefix tokens mask without leaking secrets."""
    ghp = "ghp_1234567890abcdefghij1234567890"
    slack = "xoxb-1234567890-abcdef"
    raw = f"Send report to mailto:ops@nexora.in with {ghp} and {slack}."
    res = mask_text(raw)
    assert res.redaction_count == 3
    assert res.pii_types == {"AUTH_TOKEN": 2, "EMAIL": 1}
    assert res.masked_text == "Send report to [EMAIL] with [AUTH_TOKEN] and [AUTH_TOKEN]."
    assert not is_secret_leaked(res.masked_text, ghp)
    assert not is_secret_leaked(res.masked_text, slack)


def test_phone_zero_prefix_and_iso_date_guard() -> None:
    """0-prefixed 11-digit Indian mobile masks while ISO dates and epoch/invoice prefixes stay safe."""
    res = mask_text("Call 09876543210 on 2026-12-18; epoch 9876543210.")
    assert res.redaction_count == 1
    assert res.pii_types == {"PHONE": 1}
    assert res.masked_text == "Call [PHONE] on 2026-12-18; epoch 9876543210."


def test_ipv4_version_prefix_variations_not_masked() -> None:
    """Version strings (v / ver / version) survive while real IPv4 addresses mask cleanly."""
    res = mask_text("Client v10.2.3.4 / ver 10.2.3.4 / version 2.14.0.1 hit 192.168.1.50.")
    assert res.redaction_count == 1
    assert res.pii_types == {"IP_ADDR": 1}
    assert res.masked_text == "Client v10.2.3.4 / ver 10.2.3.4 / version 2.14.0.1 hit [IP_ADDR]."
