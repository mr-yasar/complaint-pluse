"""Collision-proof, Unicode-safe, ReDoS-proof 6-entity PII masker and HMAC-SHA256 pseudonymizer."""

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

# Unicode zero-width evasion strip + full-width ASCII punctuation normalization
_ZERO_WIDTH_TRANS = str.maketrans(
    {
        "\u200b": None,
        "\u200c": None,
        "\u200d": None,
        "\ufeff": None,
        "\u2060": None,
        "\uff20": "@",  # ＠
        "\uff0e": ".",  # ．
        "\uff1a": ":",  # ：
        "\uff0d": "-",  # －
        "\uff0b": "+",  # ＋
        "\uff08": "(",  # （
        "\uff09": ")",  # ）
        "\uff3b": "[",  # ［
        "\uff3d": "]",  # ］
        "\uff1d": "=",  # ＝
        "\uff1e": ">",  # ＞
    }
)
_FAST_DIGIT_RE = re.compile(r"[0-9]")

# Order 1: AUTH_TOKEN patterns (strictly bounded for linear O(N) ReDoS safety)
_JWT_RE = re.compile(
    r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{6,256}\.[A-Za-z0-9_-]{6,256}\.[A-Za-z0-9_-]{6,256}={0,2}(?![A-Za-z0-9_-])"
)
_BEARER_RE = re.compile(r"(?i)(\bBearer[ \t]{1,8})[A-Za-z0-9_\-\.=+/]{16,256}")
_KNOWN_KEY_PREFIX_RE = re.compile(
    r"\b(?:AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{20,128}|github_pat_[A-Za-z0-9_]{20,128}"
    r"|sk-[A-Za-z0-9_-]{20,128}|xox[baprs]-[A-Za-z0-9-]{10,128})\b"
)
_CONTEXT_SECRET_RE = re.compile(
    r"(?i)(\b(?:api[_-]?key|access[_-]?token|auth[_-]?token|refresh[_-]?token"
    r"|secret[_-]?key|session[_-]?token|x-api-key|client[_-]?secret)"
    r"[ \t]{0,4}(?:is|was|:|=|->|=>)[ \t]{0,4}['\"]?)[A-Za-z0-9_\-\.=+/]{12,256}(['\"]?)"
)
_SPACED_TOKEN_RE = re.compile(
    r"(?i)(\b(?:header[ \t]{1,4}chunk|token|auth[ \t]{1,4}token|access[ \t]{1,4}token"
    r"|api[_-]?key|secret[ \t]{0,4}key|session[ \t]{0,4}token)"
    r"(?:[ \t]{0,4}\([^()\r\n]{1,32}\))?[ \t]{0,4}(?:is|was|:|=|->|=>)[ \t]{0,4}['\"]?)"
    r"([A-Za-z]{2,8}_[A-Za-z0-9]{2,8}(?:[ \t][A-Za-z0-9]{4,8}){2,6})(['\"]?)"
)

# Order 2: PASSWORD pattern (contextual disclosure with passphrase, arrow, and non-secret guards)
_PASSWORD_RE = re.compile(
    r"(?i)(\b(?:temp(?:orary)?[ \t]{1,4}pass(?:word|wd|code|phrase)?"
    r"|new[ \t]{1,4}pass(?:word|wd|code|phrase)?"
    r"|current[ \t]{1,4}pass(?:word|wd|code|phrase)?"
    r"|ad[ \t]{1,4}pass(?:word|wd|code|phrase)?"
    r"|vpn[ \t]{1,4}pass(?:word|wd|code|phrase)?"
    r"|login[ \t]{1,4}passphrase|passphrase|password|passwd|pwd|passcode|pass|pin)"
    r"(?:[ \t]{1,4}[A-Za-z]{1,16}){0,4}"
    r"[ \t]{0,4}(?:is|was|:|=|->|=>)[ \t]{0,4}['\"]?)([^\s,;'\")\]]{4,128})(['\"]?)"
)

# Order 3: EMAIL patterns (standard + obfuscated [at]/(at)/{at} & [dot]/(dot)/{dot})
_EMAIL_RE = re.compile(r"(?i)(?:mailto:)?\b[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,128}\.[A-Za-z]{2,24}\b")
_OBFUSCATED_EMAIL_RE = re.compile(
    r"(?i)\b[A-Za-z0-9._%+-]{1,64}[ \t]{0,2}(?:\[[ \t]*at[ \t]*\]|\([ \t]*at[ \t]*\)|\{[ \t]*at[ \t]*\})"
    r"[ \t]{0,2}[A-Za-z0-9-]{1,63}"
    r"(?:(?:\.|[ \t]{0,2}(?:\[[ \t]*dot[ \t]*\]|\([ \t]*dot[ \t]*\)|\{[ \t]*dot[ \t]*\})[ \t]{0,2})[A-Za-z0-9-]{1,63}){1,4}\b"
)

# Order 4: IP_ADDR patterns (IPv4 with version guard + RFC-validated IPv6)
_IPV4_RE = re.compile(
    r"(?<![\w.])(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}"
    r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?!\.\w|\w)"
)
_VERSION_PREFIX_RE = re.compile(r"(?i)\b(?:v|ver|version)[ \t]*[:.]?[ \t]*$")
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

# Order 5: EMP_ID patterns (handles hyphen/underscore/hash/space for staff & badge IDs)
_EMP_ID_RE = re.compile(
    r"(?i)\b(?:(?:EMP|EMPID|EID|STAFF|ASSOCIATE|BADGE)[-_#\s]?\d{4,8}|ID#\d{4,8})\b"
)

# Order 6: PHONE patterns (ordered most-specific to least-specific, strictly bounded)
_PHONE_RE = re.compile(
    r"(?<!\w)(?:"
    r"(?:\+91|0091)[\s.-]?[6-9]\d{4}[\s.-]?\d{5}"
    r"|\+[1-9]\d{0,2}[\s.-]?\(?\d{2,4}\)?[\s.-]?\d{3,4}[\s.-]?\d{3,4}"
    r"|\(\d{3}\)[ \t]?\d{3}[-.\s]\d{4}"
    r"|(?:0\d{3}|\d{4})[ \t.-]\d{3}[ \t.-]\d{4}"
    r"|0[6-9]\d{9}"
    r"|[6-9]\d{4}[\s.-]?\d{5}"
    r")(?!\w)"
)
_PHONE_NOISE_PREFIX_RE = re.compile(
    r"(?i)\b(?:timestamp|epoch|order|invoice|po|ref|ticket|inc|tkt|chg|prb|kb)[ \t]*[:#=-]?[ \t]*$"
)


@dataclass(frozen=True)
class MaskResult:
    """Immutable redaction output and per-entity counts for masked text."""

    masked_text: str
    redaction_count: int
    pii_types: dict[str, int]


def normalize_unicode_evasion(text: str) -> str:
    """Strip zero-width characters and fold full-width ASCII punctuation before regex masking."""
    return text.translate(_ZERO_WIDTH_TRANS)


def hash_sender(sender_email: str) -> str:
    """Return 64-char lowercase HMAC-SHA256 hex digest for a normalized sender address."""
    if not isinstance(sender_email, str) or sender_email.strip() == "":
        raise ValueError("sender_email must be a non-empty string")
    normalized = unicodedata.normalize("NFKC", normalize_unicode_evasion(sender_email)).strip().lower()
    secret = get_hmac_secret()
    return hmac.new(secret, normalized.encode("utf-8"), hashlib.sha256).hexdigest()


def mask_text(text: str | None) -> MaskResult:
    """Mask all 6 PII entity classes in collision-proof, Unicode-safe, linear-time order."""
    if text is None or text == "":
        return MaskResult(masked_text="", redaction_count=0, pii_types={})

    counts: dict[str, int] = {}
    raw_s = str(text)
    working = raw_s if raw_s.isascii() else normalize_unicode_evasion(raw_s)
    lower = working.lower()
    has_digit = bool(_FAST_DIGIT_RE.search(working))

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

    def _sub_spaced_token(match: re.Match[str]) -> str:
        _bump("AUTH_TOKEN")
        return f"{match.group(1)}{PII_PLACEHOLDERS['AUTH_TOKEN']}{match.group(3)}"

    if "eyJ" in working:
        working = _JWT_RE.sub(_sub_auth_simple, working)
    if (
        "AKIA" in working
        or "ghp_" in working
        or "github_pat_" in working
        or "sk-" in working
        or "xox" in working
    ):
        working = _KNOWN_KEY_PREFIX_RE.sub(_sub_auth_simple, working)
    if "bearer" in lower:
        working = _BEARER_RE.sub(_sub_auth_group1, working)
    if "key" in lower or "token" in lower or "secret" in lower or "chunk" in lower:
        working = _CONTEXT_SECRET_RE.sub(_sub_auth_wrapped, working)
        working = _SPACED_TOKEN_RE.sub(_sub_spaced_token, working)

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

    if "pass" in lower or "pwd" in lower or "pin" in lower:
        working = _PASSWORD_RE.sub(_sub_password, working)

    # Order 3: EMAIL (standard + obfuscated [at]/(at)/{at} & [dot]/(dot)/{dot})
    def _sub_email(match: re.Match[str]) -> str:
        _bump("EMAIL")
        return PII_PLACEHOLDERS["EMAIL"]

    if "@" in working:
        working = _EMAIL_RE.sub(_sub_email, working)
    if "at" in lower and ("[" in working or "(" in working or "{" in working):
        working = _OBFUSCATED_EMAIL_RE.sub(_sub_email, working)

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

    if has_digit and "." in working:
        working = _IPV4_RE.sub(_sub_ipv4, working)
    if working.count(":") >= 2:
        working = _IPV6_RE.sub(_sub_ipv6, working)

    # Order 5: EMP_ID
    def _sub_emp_id(match: re.Match[str]) -> str:
        _bump("EMP_ID")
        return PII_PLACEHOLDERS["EMP_ID"]

    if has_digit and (
        "emp" in lower
        or "eid" in lower
        or "staff" in lower
        or "associate" in lower
        or "badge" in lower
        or "id#" in lower
    ):
        working = _EMP_ID_RE.sub(_sub_emp_id, working)

    # Order 6: PHONE (with epoch/invoice/order/ticket prefix guard)
    def _sub_phone(match: re.Match[str]) -> str:
        prefix = working[max(0, match.start() - 20) : match.start()]
        if _PHONE_NOISE_PREFIX_RE.search(prefix):
            return match.group(0)
        _bump("PHONE")
        return PII_PLACEHOLDERS["PHONE"]

    if has_digit:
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
    needle = normalize_unicode_evasion(raw_value).strip().lower()
    if not needle:
        return False
    return needle in normalize_unicode_evasion(masked_text).lower()
