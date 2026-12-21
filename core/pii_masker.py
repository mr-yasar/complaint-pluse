"""Collision-proof 6-entity PII masker and HMAC-SHA256 sender pseudonymizer."""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import re
import unicodedata
from dataclasses import dataclass

from config.settings import get_hmac_secret

PII_ENTITY_TYPES: tuple[str, ...] = (
    "AUTH_TOKEN",
    "PASSWORD",
    "EMAIL",
    "IP_ADDR",
    "EMP_ID",
    "PHONE",
)
PII_PLACEHOLDERS: dict[str, str] = {t: f"[{t}]" for t in PII_ENTITY_TYPES}

_NON_SECRET_PASSWORD_WORDS: frozenset[str] = frozenset(
    {
        "expired",
        "locked",
        "reset",
        "failing",
        "broken",
        "invalid",
        "incorrect",
        "rejected",
        "wrong",
        "missing",
        "not",
        "working",
        "blocked",
        "required",
        "changed",
        "updated",
        "unknown",
        "blank",
        "empty",
    }
)
_PLACEHOLDER_PREFIXES: tuple[str, ...] = tuple(f"[{t}" for t in PII_ENTITY_TYPES)

# Order 1: AUTH_TOKEN patterns
_JWT_RE = re.compile(
    r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]{6,}={0,2}(?![A-Za-z0-9_-])"
)
_BEARER_RE = re.compile(r"(?i)(\bBearer\s+)[A-Za-z0-9_\-\.=+/]{16,}")
_KNOWN_KEY_PREFIX_RE = re.compile(
    r"\b(?:AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"
    r"|sk-[A-Za-z0-9_-]{20,}|xox[baprs]-[A-Za-z0-9-]{10,})\b"
)
_CONTEXT_SECRET_RE = re.compile(
    r"(?i)(\b(?:api[_-]?key|access[_-]?token|auth[_-]?token|refresh[_-]?token"
    r"|secret[_-]?key|session[_-]?token|x-api-key|client[_-]?secret)"
    r"\s*(?:is|:|=)\s*['\"]?)[A-Za-z0-9_\-\.=+/]{12,}(['\"]?)"
)

# Order 2: PASSWORD pattern (contextual disclosure with non-secret word guard)
_PASSWORD_RE = re.compile(
    r"(?i)(\b(?:temp(?:orary)?\s+pass(?:word|wd|code)?|new\s+pass(?:word|wd|code)?|current\s+pass(?:word|wd|code)?"
    r"|ad\s+pass(?:word|wd|code)?|vpn\s+pass(?:word|wd|code)?|password|passwd|pwd|passcode|pass|pin)"
    r"\s*(?:is|was|:|=)\s*['\"]?)([^\s,;'\")\]]{4,})(['\"]?)"
)

# Order 3: EMAIL pattern
_EMAIL_RE = re.compile(r"(?i)(?:mailto:)?\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

# Order 4: IP_ADDR patterns (IPv4 with version guard + RFC-validated IPv6)
_IPV4_RE = re.compile(
    r"(?<![\w.])(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}"
    r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?!\.\w|\w)"
)
_VERSION_PREFIX_RE = re.compile(r"(?i)\b(?:v|ver|version)\s*[:.]?\s*$")
_IPV6_RE = re.compile(
    r"(?<![:\w])(?:"
    r"(?:[0-9A-Fa-f]{1,4}:){7}[0-9A-Fa-f]{1,4}"
    r"|(?:[0-9A-Fa-f]{1,4}:){1,7}:"
    r"|(?:[0-9A-Fa-f]{1,4}:){1,6}:[0-9A-Fa-f]{1,4}"
    r"|(?:[0-9A-Fa-f]{1,4}:){1,5}(?::[0-9A-Fa-f]{1,4}){1,2}"
    r"|(?:[0-9A-Fa-f]{1,4}:){1,4}(?::[0-9A-Fa-f]{1,4}){1,3}"
    r"|(?:[0-9A-Fa-f]{1,4}:){1,3}(?::[0-9A-Fa-f]{1,4}){1,4}"
    r"|(?:[0-9A-Fa-f]{1,4}:){1,2}(?::[0-9A-Fa-f]{1,4}){1,5}"
    r"|[0-9A-Fa-f]{1,4}:(?::[0-9A-Fa-f]{1,4}){1,6}"
    r"|:(?::[0-9A-Fa-f]{1,4}){1,7}"
    r")(?![:\w])"
)

# Order 5: EMP_ID patterns
_EMP_ID_RE = re.compile(
    r"(?i)\b(?:(?:EMP|EMPID|EID|STAFF|ASSOCIATE)[-_#]?\d{4,8}|ID#\d{4,8})\b"
)

# Order 6: PHONE patterns (ordered most-specific to least-specific in one pass)
_PHONE_RE = re.compile(
    r"(?<!\w)(?:"
    r"(?:\+91|0091)[\s.-]?[6-9]\d{4}[\s.-]?\d{5}"
    r"|\+[1-9]\d{0,2}[\s.-]?\(?\d{2,4}\)?[\s.-]?\d{3,4}[\s.-]?\d{3,4}"
    r"|\(\d{3}\)\s?\d{3}[-.\s]\d{4}"
    r"|0[6-9]\d{9}"
    r"|[6-9]\d{4}[\s.-]?\d{5}"
    r")(?!\w)"
)
_PHONE_NOISE_PREFIX_RE = re.compile(
    r"(?i)\b(?:timestamp|epoch|order|invoice|po|ref|ticket)\s*[:#=-]?\s*$"
)


@dataclass(frozen=True)
class MaskResult:
    """Immutable redaction output and per-entity counts for masked text."""

    masked_text: str
    redaction_count: int
    pii_types: dict[str, int]


def hash_sender(sender_email: str) -> str:
    """Return 64-char lowercase HMAC-SHA256 hex digest for a normalized sender address."""
    if not isinstance(sender_email, str) or sender_email.strip() == "":
        raise ValueError("sender_email must be a non-empty string")
    normalized = unicodedata.normalize("NFKC", sender_email).strip().lower()
    secret = get_hmac_secret()
    return hmac.new(secret, normalized.encode("utf-8"), hashlib.sha256).hexdigest()


def mask_text(text: str | None) -> MaskResult:
    """Mask all 6 PII entity classes in collision-proof order while keeping IT cues."""
    if text is None or text == "":
        return MaskResult(masked_text="", redaction_count=0, pii_types={})

    counts: dict[str, int] = {}
    working = str(text)

    def _bump(entity: str) -> None:
        counts[entity] = counts.get(entity, 0) + 1

    # Order 1: AUTH_TOKEN
    def _sub_auth_simple(match: re.Match[str]) -> str:
        _bump("AUTH_TOKEN")
        return PII_PLACEHOLDERS["AUTH_TOKEN"]

    def _sub_auth_group1(match: re.Match[str]) -> str:
        _bump("AUTH_TOKEN")
        return f"{match.group(1)}{PII_PLACEHOLDERS['AUTH_TOKEN']}"

    def _sub_auth_wrapped(match: re.Match[str]) -> str:
        _bump("AUTH_TOKEN")
        return f"{match.group(1)}{PII_PLACEHOLDERS['AUTH_TOKEN']}{match.group(2)}"

    working = _JWT_RE.sub(_sub_auth_simple, working)
    working = _KNOWN_KEY_PREFIX_RE.sub(_sub_auth_simple, working)
    working = _BEARER_RE.sub(_sub_auth_group1, working)
    working = _CONTEXT_SECRET_RE.sub(_sub_auth_wrapped, working)

    # Order 2: PASSWORD (with non-secret English word & placeholder guards)
    def _sub_password(match: re.Match[str]) -> str:
        candidate = match.group(2)
        stripped_word = candidate.lower().rstrip(".!?")
        if stripped_word in _NON_SECRET_PASSWORD_WORDS:
            return match.group(0)
        if candidate.upper().startswith(_PLACEHOLDER_PREFIXES):
            return match.group(0)
        _bump("PASSWORD")
        return f"{match.group(1)}{PII_PLACEHOLDERS['PASSWORD']}{match.group(3)}"

    working = _PASSWORD_RE.sub(_sub_password, working)

    # Order 3: EMAIL
    def _sub_email(match: re.Match[str]) -> str:
        _bump("EMAIL")
        return PII_PLACEHOLDERS["EMAIL"]

    working = _EMAIL_RE.sub(_sub_email, working)

    # Order 4: IP_ADDR (IPv4 version-guarded, then RFC-valid IPv6)
    def _sub_ipv4(match: re.Match[str]) -> str:
        prefix = working[max(0, match.start() - 16) : match.start()]
        if _VERSION_PREFIX_RE.search(prefix):
            return match.group(0)
        _bump("IP_ADDR")
        return PII_PLACEHOLDERS["IP_ADDR"]

    def _sub_ipv6(match: re.Match[str]) -> str:
        candidate = match.group(0)
        if candidate.count(":") < 2:
            return candidate
        try:
            ipaddress.IPv6Address(candidate)
        except ValueError:
            return candidate
        _bump("IP_ADDR")
        return PII_PLACEHOLDERS["IP_ADDR"]

    working = _IPV4_RE.sub(_sub_ipv4, working)
    working = _IPV6_RE.sub(_sub_ipv6, working)

    # Order 5: EMP_ID
    def _sub_emp_id(match: re.Match[str]) -> str:
        _bump("EMP_ID")
        return PII_PLACEHOLDERS["EMP_ID"]

    working = _EMP_ID_RE.sub(_sub_emp_id, working)

    # Order 6: PHONE (with epoch/invoice/order prefix guard)
    def _sub_phone(match: re.Match[str]) -> str:
        prefix = working[max(0, match.start() - 20) : match.start()]
        if _PHONE_NOISE_PREFIX_RE.search(prefix):
            return match.group(0)
        _bump("PHONE")
        return PII_PLACEHOLDERS["PHONE"]

    working = _PHONE_RE.sub(_sub_phone, working)

    sorted_counts = {k: counts[k] for k in sorted(counts) if counts[k] > 0}
    total = sum(sorted_counts.values())
    return MaskResult(masked_text=working, redaction_count=total, pii_types=sorted_counts)


def mask_email(
    subject: str | None,
    body: str | None,
) -> tuple[str, str, int, dict[str, int]]:
    """Mask subject and body independently and return merged entity counts."""
    subj_res = mask_text(subject)
    body_res = mask_text(body)

    merged: dict[str, int] = {}
    for source in (subj_res.pii_types, body_res.pii_types):
        for key, val in source.items():
            if val > 0:
                merged[key] = merged.get(key, 0) + val

    sorted_merged = {k: merged[k] for k in sorted(merged)}
    total = subj_res.redaction_count + body_res.redaction_count
    return subj_res.masked_text, body_res.masked_text, total, sorted_merged


def abstract_pattern_shape(raw_value: str) -> str:
    """Convert raw secret into a privacy-safe character-class shape (no raw alphanumerics)."""
    out: list[str] = []
    for ch in raw_value:
        if ch.isascii() and ch.isalpha():
            out.append("a")
        elif ch.isascii() and ch.isdigit():
            out.append("d")
        elif ch.isspace():
            out.append(" ")
        elif ch.isalnum():
            out.append("x")
        else:
            out.append(ch)
    return "".join(out)


def is_secret_leaked(masked_text: str, raw_value: str) -> bool:
    """Return True if raw_value (case-insensitive) survives inside masked_text."""
    needle = raw_value.strip().lower()
    if not needle:
        return False
    return needle in masked_text.lower()
