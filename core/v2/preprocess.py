"""Hardened v2 email preprocessing, NFKC/ZWJ/BiDi armor, negation scope & linguistic features.

Closes v1 P3-1 (fullwidth/zero-width PII folding prior to masking) and P3-2
(multi-line corporate confidentiality footer removal) in strictly linear O(N) time.
"""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass
from typing import Any

import numpy as np

from core.cleaner import (
    strip_disclaimers_and_signatures,
    strip_html,
    strip_reply_chains,
)
from core.pii_masker import mask_email

# Strip zero-width, directional marks, BiDi overrides, BOM & soft hyphens BEFORE NFKC + masking
_INVISIBLE_BIDI_TRANS = str.maketrans(
    {
        "\u00ad": None,
        "\u200b": None,
        "\u200c": None,
        "\u200d": None,
        "\u200e": None,
        "\u200f": None,
        "\u202a": None,
        "\u202b": None,
        "\u202c": None,
        "\u202d": None,
        "\u202e": None,
        "\u2060": None,
        "\u2066": None,
        "\u2067": None,
        "\u2068": None,
        "\u2069": None,
        "\ufeff": None,
    }
)

# Multi-line corporate footer cut triggers (evaluated line-by-line -> strictly linear O(N))
_FOOTER_START_RE = re.compile(
    r"(?i)^(?:[-=_*]{3,}\s*)?(?:"
    r"confidentiality\s+notice\b"
    r"|legal\s+disclaimer\b"
    r"|disclaimer\s*:"
    r"|this\s+(?:e-?mail|message|transmission)\s+(?:and\s+any\s+attachments?\s+)?(?:is|are)\s+(?:intended\s+solely|confidential|privileged)\b"
    r"|if\s+you\s+(?:are\s+not|have\s+received\s+this)\s+(?:the\s+intended\s+recipient|in\s+error)\b"
    r"|please\s+consider\s+the\s+environment\s+before\s+printing\b"
    r"|forwarded\s+message\s*-*"
    r")"
)
_FORWARD_HEADER_RE = re.compile(
    r"(?i)^(?:from|sent|date|to|cc|subject)\s*:\s*\S"
)
_MULTI_WS_RE = re.compile(r"[ \t]{1,64}")
_MULTI_BLANK_RE = re.compile(r"\n{3,}")
_SUBJ_PREFIX_RE = re.compile(r"^(?:(?:re|fwd?|fw)\s*:\s*)+", re.IGNORECASE)
_ALPHA_RE = re.compile(r"[A-Za-z]")
_UPPER_RE = re.compile(r"[A-Z]")
_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/-]{0,31}")

# Diagnostic / slot extraction regexes (strictly bounded, linear-time)
_ERROR_CODE_RE = re.compile(
    r"\b(?:ORA-\d{4,5}|ERR[-_][A-Z0-9]{2,12}|SQLSTATE\s?[0-9A-Z]{5}|0x[0-9A-Fa-f]{4,8}|AADSTS\d{4,6})\b",
    re.IGNORECASE,
)
_HTTP_STATUS_RE = re.compile(
    r"\b(?:HTTP\s?/?\s?[12](?:\.\d)?\s?)?(401|403|404|408|429|500|502|503|504)\b",
    re.IGNORECASE,
)
_SYSTEM_KEYWORDS: tuple[str, ...] = (
    "active directory",
    "okta",
    "entra",
    "saml",
    "mfa",
    "sso",
    "vpn",
    "anyconnect",
    "dns",
    "dhcp",
    "wifi",
    "wi-fi",
    "802.1x",
    "firewall",
    "proxy",
    "ssl",
    "tls",
    "erp",
    "sap",
    "oracle",
    "sql server",
    "jira",
    "crm",
    "outlook",
    "exchange",
    "sharepoint",
    "payroll",
    "billing",
    "ldap",
)

# Negation-scope cue windows (5 forward + 3 backward tokens)
_NEGATION_CUES: tuple[str, ...] = (
    "not",
    "no",
    "never",
    "without",
    "no longer",
    "already resolved",
    "already fixed",
    "false alarm",
    "back up",
    "working fine",
    "resolved now",
    "fixed now",
    "tabletop",
    "drill",
    "test only",
    "simulated",
    "whenever you get",
    "no rush",
    "low priority",
)
_NEGATION_SINGLE: frozenset[str] = frozenset({"not", "no", "never", "without", "non", "none", "resolved", "fixed"})
_PHRASE_NEG_CUES: tuple[str, ...] = (
    "no longer",
    "already resolved",
    "already fixed",
    "false alarm",
    "no impact",
    "back up now",
    "working fine now",
    "tabletop",
    "fire drill",
    "not an actual outage",
    "low priority",
    "no rush",
)
_URGENCY_CUES: frozenset[str] = frozenset(
    {
        "urgent",
        "urgently",
        "critical",
        "asap",
        "immediately",
        "emergency",
        "blocker",
        "blocking",
        "outage",
        "down",
        "offline",
        "unreachable",
        "crash",
        "crashed",
        "stopped",
        "halted",
        "sev1",
        "p1",
    }
)
_OUTAGE_CUES: tuple[str, ...] = (
    "outage",
    "production down",
    "prod down",
    "service down",
    "system down",
    "gateway down",
    "unreachable",
    "complete failure",
    "cannot access",
    "totally down",
    "502 bad gateway",
    "503 service unavailable",
    "504 gateway timeout",
    "connection refused",
    "stopped working",
)
_SECURITY_CUES: tuple[str, ...] = (
    "ransomware",
    "malware",
    "phishing",
    "data breach",
    "breach",
    "unauthorized access",
    "compromised",
    "stolen credential",
    "suspicious login",
    "exfiltration",
    "ddos",
    "intrusion",
    "infected",
    "account takeover",
    "brute force",
)
_ORG_BLAST_CUES: tuple[str, ...] = (
    "entire floor",
    "all employees",
    "all users",
    "company-wide",
    "company wide",
    "organization-wide",
    "org-wide",
    "everyone",
    "entire company",
    "all branches",
    "all offices",
    "production down",
    "whole team blocked",
    "hundreds of users",
    "all departments",
)
_TEAM_BLAST_CUES: tuple[str, ...] = (
    "our team",
    "multiple users",
    "several users",
    "department",
    "finance team",
    "hr team",
    "branch office",
    "conference room",
    "floor ",
    "colleagues",
    "everyone on",
    "group of users",
)
_SINGLE_USER_CUES: tuple[str, ...] = (
    "my account",
    "my laptop",
    "my password",
    "my desktop",
    "my outlook",
    "i cannot",
    "i can't",
    "just me",
    "only my",
    "personal",
)
_WORKAROUND_CUES: tuple[str, ...] = (
    "workaround",
    "temporary fix",
    "temporarily using",
    "using mobile",
    "hotspot works",
    "can still use",
    "able to continue",
    "partial access",
    "alternate",
)
_DEADLINE_CUES: tuple[str, ...] = (
    "deadline",
    "sla",
    "client demo",
    "board meeting",
    "audit due",
    "payroll cutoff",
    "end of day",
    "eod",
    "before noon",
    "go-live",
    "production release",
    "within the hour",
)
_DIAGNOSTIC_TOKENS: tuple[str, ...] = (
    "err-",
    "ora-",
    "http 5",
    "http 4",
    "500",
    "502",
    "503",
    "504",
    "401",
    "403",
    "429",
    "ssl",
    "tls",
    "dns",
    "vpn",
    "sso",
    "mfa",
    "ldap",
    "saml",
    "802.1x",
    "kerberos",
    "dhcp",
    "timeout",
    "stack trace",
    "exception",
    "nullpointer",
    "deadlock",
)
_NON_IT_DOMAIN_CUES: tuple[str, ...] = (
    "invoice",
    "purchase order",
    "procurement",
    "vendor payment",
    "reimbursement",
    "salary",
    "payslip",
    "leave request",
    "vacation",
    "onboarding policy",
    "training schedule",
    "workshop invite",
    "cafeteria",
    "lunch",
    "catering",
    "parking",
    "ergonomic chair",
    "air conditioning",
    "hvac",
    "plumbing",
    "cleaning",
    "facility",
    "facilities",
    "marketing newsletter",
    "unsubscribe",
    "gift card",
    "prize",
    "discount offer",
    "webinar",
    "budget approval",
    "contract renewal",
    "hr policy",
    "benefits enrollment",
    "office supplies",
    "badge photo",
    "holiday calendar",
)
_IT_TECH_CUES: tuple[str, ...] = (
    "password",
    "locked out",
    "account locked",
    "login",
    "sign-in",
    "signin",
    "mfa",
    "okta",
    "sso",
    "saml",
    "rbac",
    "permission",
    "active directory",
    "vpn",
    "anyconnect",
    "dns",
    "wi-fi",
    "wifi",
    "network",
    "packet loss",
    "firewall",
    "proxy",
    "switch",
    "subnet",
    "latency",
    "erp",
    "sap",
    "oracle",
    "crm",
    "jira",
    "outlook",
    "exchange",
    "sharepoint",
    "api",
    "crash",
    "freeze",
    "bug",
    "error",
    "exception",
    "server",
    "database",
    "sql",
    "timeout",
    "certificate",
    "mailbox",
    "token",
    "authenticator",
    "ransomware",
    "malware",
    "endpoint",
)

_INCIDENT_VERB_RE = re.compile(r"\b(?:error|fail|down|crash|locked|unable|cannot|blocked|timeout|broken|denied)\b")

LINGUISTIC_FEATURE_NAMES: tuple[str, ...] = (
    "negated_urgency_count",
    "active_outage_score",
    "active_security_score",
    "org_wide_blast_score",
    "team_blast_score",
    "single_user_score",
    "workaround_present",
    "deadline_sla_pressure",
    "diagnostic_code_count",
    "non_it_domain_score",
    "it_technical_density",
    "word_count_log",
    "uppercase_ratio",
    "question_vs_incident_ratio",
)

# ITIL Dual-Axis (Impact x Urgency) lexicons — strictly non-negated linear scans
_ITIL_MULTI_DEPT_CUES: tuple[str, ...] = (
    "multiple departments",
    "several departments",
    "multiple teams",
    "multiple offices",
    "multiple sites",
    "branch office",
    "entire building",
    "whole department",
    "entire department",
    "remote workforce",
)
_ITIL_REV_ERP_CUES: tuple[str, ...] = (
    "payroll",
    "billing",
    "payment gateway",
    "checkout",
    "invoice processing",
    "general ledger",
    "customer portal",
    "erp",
    "sap",
    "oracle db",
    "production database",
    "prod db",
    "active directory",
    "domain controller",
    "pos terminal",
    "revenue",
)
_ITIL_COSMETIC_INFO_CUES: tuple[str, ...] = (
    "cosmetic",
    "typo",
    "minor question",
    "general question",
    "how do i",
    "how can i",
    "feature request",
    "enhancement request",
    "documentation update",
    "informational",
    "alignment",
    "font",
    "spacing",
)
_ITIL_HARD_BLOCKER_CUES: tuple[str, ...] = (
    "work stopped",
    "unable to work",
    "completely blocked",
    "cannot proceed",
    "halted",
    "cannot log in",
    "cannot login",
    "unable to login",
    "locked out",
    "hard down",
    "production down",
    "prod down",
    "outage",
    "immediately",
    "asap",
    "emergency",
    "sev1",
    "sev-1",
    "p1 incident",
)
_ITIL_DEGRADED_CUES: tuple[str, ...] = (
    "intermittent",
    "slow",
    "high latency",
    "packet loss",
    "degraded",
    "flapping",
    "occasional",
    "sometimes",
    "lag",
)
_ITIL_LOW_URGENCY_CUES: tuple[str, ...] = (
    "no rush",
    "whenever possible",
    "whenever you get",
    "when you have time",
    "fyi",
    "low priority",
    "minor question",
    "not urgent",
    "non-urgent",
    "no immediate action",
    "planned maintenance",
    "scheduled maintenance",
    "next week",
    "no deadline",
)


@dataclass(frozen=True)
class ITILAxes:
    """ITIL v4 Dual-Axis (Impact x Urgency) decomposition strictly from masked text."""

    impact_score: float
    urgency_score: float
    itil_severity_index: float
    org_wide_outage: float
    multi_dept_impact: float
    revenue_payroll_erp_critical: float
    security_compromise_active: float
    single_user_inconvenience: float
    cosmetic_info_request: float
    low_urgency_explicit: float

    def to_vector(self) -> np.ndarray:
        return np.asarray(
            [
                self.impact_score,
                self.urgency_score,
                self.itil_severity_index,
                self.org_wide_outage,
                self.multi_dept_impact,
                self.revenue_payroll_erp_critical,
                self.security_compromise_active,
                self.single_user_inconvenience,
                self.cosmetic_info_request,
                self.low_urgency_explicit,
            ],
            dtype=np.float32,
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "impact_score": round(float(self.impact_score), 4),
            "urgency_score": round(float(self.urgency_score), 4),
            "itil_severity_index": round(float(self.itil_severity_index), 4),
            "org_wide_outage": round(float(self.org_wide_outage), 4),
            "multi_dept_impact": round(float(self.multi_dept_impact), 4),
            "revenue_payroll_erp_critical": round(float(self.revenue_payroll_erp_critical), 4),
            "security_compromise_active": round(float(self.security_compromise_active), 4),
            "single_user_inconvenience": round(float(self.single_user_inconvenience), 4),
            "cosmetic_info_request": round(float(self.cosmetic_info_request), 4),
            "low_urgency_explicit": round(float(self.low_urgency_explicit), 4),
        }


@dataclass(frozen=True)
class LinguisticSignals:
    """14 interpretable linguistic, negation-scoped severity & domain features."""

    negated_urgency_count: float
    active_outage_score: float
    active_security_score: float
    org_wide_blast_score: float
    team_blast_score: float
    single_user_score: float
    workaround_present: float
    deadline_sla_pressure: float
    diagnostic_code_count: float
    non_it_domain_score: float
    it_technical_density: float
    word_count_log: float
    uppercase_ratio: float
    question_vs_incident_ratio: float

    def to_vector(self) -> np.ndarray:
        return np.asarray(
            [
                self.negated_urgency_count,
                self.active_outage_score,
                self.active_security_score,
                self.org_wide_blast_score,
                self.team_blast_score,
                self.single_user_score,
                self.workaround_present,
                self.deadline_sla_pressure,
                self.diagnostic_code_count,
                self.non_it_domain_score,
                self.it_technical_density,
                self.word_count_log,
                self.uppercase_ratio,
                self.question_vs_incident_ratio,
            ],
            dtype=np.float32,
        )

    def to_dict(self) -> dict[str, float]:
        vec = self.to_vector()
        return {name: round(float(vec[i]), 5) for i, name in enumerate(LINGUISTIC_FEATURE_NAMES)}


@dataclass(frozen=True)
class StructuredSlots:
    """Safe non-PII diagnostic entities extracted strictly from masked text."""

    error_codes: tuple[str, ...]
    http_statuses: tuple[str, ...]
    affected_systems: tuple[str, ...]

    def to_dict(self) -> dict[str, list[str]]:
        return {
            "error_codes": list(self.error_codes),
            "http_statuses": list(self.http_statuses),
            "affected_systems": list(self.affected_systems),
        }


@dataclass(frozen=True)
class PreprocessedEmailV2:
    """Immutable cleaned, NFKC-folded, PII-masked email plus v2 linguistic features."""

    masked_subject: str
    masked_body: str
    combined_text: str
    pii_redaction_count: int
    pii_types: dict[str, int]
    footer_lines_removed: int
    signals: LinguisticSignals
    slots: StructuredSlots


def fold_unicode_and_strip_invisible(text: str | None) -> str:
    """Strip invisible/zero-width/BiDi controls and apply NFKC folding before PII masking."""
    if text is None or text == "":
        return ""
    stripped = str(text).translate(_INVISIBLE_BIDI_TRANS)
    folded = unicodedata.normalize("NFKC", stripped)
    return folded.replace("\r\n", "\n").replace("\r", "\n")


def strip_multiline_corporate_footers(text: str) -> tuple[str, int]:
    """Remove trailing multi-line confidentiality footers and forwarded headers in O(N) time."""
    if not text:
        return "", 0
    lines = text.split("\n")
    n = len(lines)
    cut_idx: int | None = None

    for idx, line in enumerate(lines):
        s = line.strip()
        if not s:
            continue
        if _FOOTER_START_RE.match(s):
            # Only cut if preceding body content exists (avoid emptying entire email)
            if any(prev.strip() for prev in lines[:idx]):
                cut_idx = idx
                break
        # Detect forwarded header block (>= 3 consecutive From/Sent/To/Subject lines)
        if idx > 0 and _FORWARD_HEADER_RE.match(s):
            header_run = 1
            for nxt in range(idx + 1, min(n, idx + 6)):
                ns = lines[nxt].strip()
                if _FORWARD_HEADER_RE.match(ns):
                    header_run += 1
                elif ns:
                    break
            if header_run >= 3 and any(prev.strip() for prev in lines[:idx]):
                cut_idx = idx
                break

    if cut_idx is None:
        return text, 0
    kept = "\n".join(lines[:cut_idx]).strip()
    if not kept:
        return text, 0
    return kept, n - cut_idx


def _is_negated_at(tokens: list[str], idx: int) -> bool:
    """Return True if token at idx falls inside a 3-backward / 5-forward negation window."""
    lo = max(0, idx - 3)
    hi = min(len(tokens), idx + 6)
    for j in range(lo, hi):
        if j == idx:
            continue
        if tokens[j] in _NEGATION_SINGLE:
            return True
    span_txt = " ".join(tokens[lo:hi])
    return any(cue in span_txt for cue in _NEGATION_CUES)


def extract_linguistic_signals(masked_text: str | None) -> LinguisticSignals:
    """Extract 14 deterministic negation-scoped severity, blast-radius & domain signals."""
    raw = "" if masked_text is None else str(masked_text)
    if not raw.strip():
        return LinguisticSignals(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    low = raw.lower()
    raw_tokens = _TOKEN_RE.findall(low)
    n_tok = max(1, len(raw_tokens))

    # Count negated vs active urgency tokens
    negated_urgency = 0.0
    for idx, tok in enumerate(raw_tokens):
        if tok in _URGENCY_CUES and _is_negated_at(raw_tokens, idx):
            negated_urgency += 1.0
    # Phrase-level negation cues (e.g. "no longer down", "false alarm", "already resolved")
    negated_urgency += float(sum(1 for cue in _PHRASE_NEG_CUES if cue in low))

    # Active outage score suppressed when negated
    outage_hits = 0.0
    for cue in _OUTAGE_CUES:
        pos = low.find(cue)
        if pos != -1:
            ctx = low[max(0, pos - 24) : pos + len(cue) + 24]
            if any(neg in ctx for neg in ("no longer", "not ", "resolved", "fixed", "drill", "test only", "false alarm", "not an actual")):
                continue
            outage_hits += 1.0

    # Active security threat score (suppressed only for explicit drills/tests)
    sec_hits = 0.0
    for cue in _SECURITY_CUES:
        pos = low.find(cue)
        if pos != -1:
            ctx = low[max(0, pos - 24) : pos + len(cue) + 24]
            if any(neg in ctx for neg in ("drill", "tabletop", "simulation", "simulated", "false alarm", "training", "no breach", "no malware")):
                continue
            sec_hits += 1.0

    org_blast = float(sum(1 for cue in _ORG_BLAST_CUES if cue in low))
    if org_blast > 0 and ("no impact" in low or "tabletop" in low or "drill" in low):
        org_blast = 0.0
    team_blast = float(sum(1 for cue in _TEAM_BLAST_CUES if cue in low))
    single_user = float(sum(1 for cue in _SINGLE_USER_CUES if cue in low))
    workaround = 1.0 if any(cue in low for cue in _WORKAROUND_CUES) else 0.0
    deadline = float(sum(1 for cue in _DEADLINE_CUES if cue in low))
    diag_cnt = float(sum(1 for cue in _DIAGNOSTIC_TOKENS if cue in low)) + float(len(_ERROR_CODE_RE.findall(raw)))

    non_it_hits = float(sum(1 for cue in _NON_IT_DOMAIN_CUES if cue in low))
    it_hits = float(sum(1 for cue in _IT_TECH_CUES if cue in low))
    it_density = it_hits / float(n_tok)

    sample_raw = raw if len(raw) <= 4096 else raw[:4096]
    n_alpha = len(_ALPHA_RE.findall(sample_raw))
    upper_ratio = (len(_UPPER_RE.findall(sample_raw)) / n_alpha) if n_alpha else 0.0
    q_marks = raw.count("?")
    exclam_or_inc = max(1, len(_INCIDENT_VERB_RE.findall(low)))
    q_ratio = min(5.0, float(q_marks) / float(exclam_or_inc))

    return LinguisticSignals(
        negated_urgency_count=min(10.0, negated_urgency),
        active_outage_score=min(5.0, outage_hits),
        active_security_score=min(5.0, sec_hits),
        org_wide_blast_score=min(5.0, org_blast),
        team_blast_score=min(5.0, team_blast),
        single_user_score=min(5.0, single_user),
        workaround_present=workaround,
        deadline_sla_pressure=min(5.0, deadline),
        diagnostic_code_count=min(12.0, diag_cnt),
        non_it_domain_score=min(10.0, non_it_hits),
        it_technical_density=min(1.0, it_density),
        word_count_log=math.log1p(float(len(raw_tokens))),
        uppercase_ratio=upper_ratio,
        question_vs_incident_ratio=q_ratio,
    )


def extract_itil_axes(
    masked_text: str | None,
    signals: LinguisticSignals | None = None,
) -> ITILAxes:
    """Compute negation-aware ITIL v4 Impact (0..3) x Urgency (0..3) severity decomposition."""
    raw = "" if masked_text is None else str(masked_text)
    if not raw.strip():
        return ITILAxes(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    sig = extract_linguistic_signals(raw) if signals is None else signals
    low = raw.lower()
    negated = sig.negated_urgency_count > 0.0

    sec_active = 1.0 if sig.active_security_score > 0.0 else 0.0
    org_outage = 1.0 if (sig.org_wide_blast_score > 0.0 and sig.active_outage_score > 0.0 and not negated) else 0.0
    multi_dept = 1.0 if (any(c in low for c in _ITIL_MULTI_DEPT_CUES) or sig.team_blast_score > 0.0) else 0.0
    rev_erp = 1.0 if any(c in low for c in _ITIL_REV_ERP_CUES) else 0.0
    single_user = 1.0 if sig.single_user_score > 0.0 else 0.0
    cosmetic_info = 1.0 if any(c in low for c in _ITIL_COSMETIC_INFO_CUES) else 0.0

    hard_blocker = 1.0 if (not negated and any(c in low for c in _ITIL_HARD_BLOCKER_CUES)) else 0.0
    deadline = 1.0 if (not negated and sig.deadline_sla_pressure > 0.0) else 0.0
    degraded = 1.0 if any(c in low for c in _ITIL_DEGRADED_CUES) else 0.0
    workaround = 1.0 if sig.workaround_present > 0.0 else 0.0
    low_urg = 1.0 if (negated or any(c in low for c in _ITIL_LOW_URGENCY_CUES)) else 0.0

    # Impact axis in [0.0, 3.0]
    impact = 1.0
    if sec_active > 0.0 or org_outage > 0.0:
        impact = 3.0
    elif multi_dept > 0.0 and rev_erp > 0.0:
        impact = 2.6
    elif multi_dept > 0.0 or rev_erp > 0.0:
        impact = 2.0 if not negated else 1.2
    elif single_user > 0.0:
        impact = 1.0
    if cosmetic_info > 0.0 and sec_active == 0.0 and org_outage == 0.0:
        impact = max(0.0, impact - 1.0)
    impact = float(min(3.0, max(0.0, impact)))

    # Urgency axis in [0.0, 3.0]
    urgency = 1.0
    if sec_active > 0.0 or (org_outage > 0.0 and hard_blocker > 0.0):
        urgency = 3.0
    elif hard_blocker > 0.0 and deadline > 0.0:
        urgency = 2.7
    elif hard_blocker > 0.0:
        urgency = 2.2
    elif deadline > 0.0 or degraded > 0.0:
        urgency = 1.6
    if workaround > 0.0 and sec_active == 0.0 and org_outage == 0.0:
        urgency -= 0.6
    if low_urg > 0.0 and sec_active == 0.0:
        urgency -= 1.0
    if cosmetic_info > 0.0 and sec_active == 0.0 and org_outage == 0.0:
        urgency -= 0.5
    urgency = float(min(3.0, max(0.0, urgency)))

    return ITILAxes(
        impact_score=impact,
        urgency_score=urgency,
        itil_severity_index=impact * urgency,
        org_wide_outage=org_outage,
        multi_dept_impact=multi_dept,
        revenue_payroll_erp_critical=rev_erp,
        security_compromise_active=sec_active,
        single_user_inconvenience=single_user,
        cosmetic_info_request=cosmetic_info,
        low_urgency_explicit=low_urg,
    )


def extract_structured_slots(masked_text: str | None) -> StructuredSlots:
    """Extract safe non-PII diagnostic codes, HTTP statuses & system names from masked text."""
    if not masked_text:
        return StructuredSlots((), (), ())
    txt = str(masked_text)
    low = txt.lower()
    err_codes = tuple(sorted({m.upper() for m in _ERROR_CODE_RE.findall(txt)})[:8])
    http_codes = tuple(sorted({m for m in _HTTP_STATUS_RE.findall(txt)})[:6])
    systems = tuple(sorted({kw.upper() for kw in _SYSTEM_KEYWORDS if kw in low})[:8])
    return StructuredSlots(err_codes, http_codes, systems)


def preprocess_email_v2(
    subject: str | None,
    body: str | None,
    *,
    max_body_chars: int = 50_000,
) -> PreprocessedEmailV2:
    """Run hardened v2 preprocessing: invisible strip -> NFKC -> HTML/footer clean -> PII mask -> features."""
    raw_subj = "" if subject is None else str(subject)[:2_000]
    raw_body = "" if body is None else str(body)[:max_body_chars]

    # Step 1: Strip invisible/BiDi + NFKC fold BEFORE PII masking (closes P3-1!)
    norm_subj = fold_unicode_and_strip_invisible(raw_subj)
    norm_body = fold_unicode_and_strip_invisible(raw_body)

    # Step 2: Strip HTML ONCE on subject & body so footer matching sees clean lines (closes P3-2!)
    html_clean_subj, _ = strip_html(norm_subj)
    subj_single = _MULTI_WS_RE.sub(" ", html_clean_subj.replace("\n", " ")).strip()
    subj_no_prefix = _SUBJ_PREFIX_RE.sub("", subj_single).strip()
    clean_subj = subj_no_prefix if subj_no_prefix else subj_single

    html_clean_body, _ = strip_html(norm_body)
    no_footer_body, footer_removed = strip_multiline_corporate_footers(html_clean_body)

    # Step 3: Reply-chain, disclaimer/signature & fast whitespace normalization (no redundant HTML/NFKC pass!)
    after_replies, _ = strip_reply_chains(no_footer_body)
    after_sigs, _, _ = strip_disclaimers_and_signatures(after_replies)
    clean_body = _MULTI_BLANK_RE.sub("\n\n", "\n".join(_MULTI_WS_RE.sub(" ", ln).strip() for ln in after_sigs.split("\n"))).strip()

    # Step 5: Linear-time PII masking on NFKC-folded clean text
    masked_subj, masked_body, redactions, pii_types = mask_email(clean_subj, clean_body)
    combined = f"{masked_subj}\n{masked_body}".strip() if (masked_subj and masked_body) else (masked_subj or masked_body)

    signals = extract_linguistic_signals(combined)
    slots = extract_structured_slots(combined)

    return PreprocessedEmailV2(
        masked_subject=masked_subj,
        masked_body=masked_body,
        combined_text=combined,
        pii_redaction_count=int(redactions),
        pii_types=dict(pii_types),
        footer_lines_removed=int(footer_removed),
        signals=signals,
        slots=slots,
    )
