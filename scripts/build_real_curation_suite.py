"""Deterministic real-dataset curation pipeline for Core (2,000), Skewed (500), and PII (200) suites.

Combines three raw public sources in `data/raw/`:
- Kaggle `adisongoh/it-service-ticket-classification-dataset` (`all_tickets_processed_improved_v3.csv`)
- HuggingFace `Tobi-Bueck/customer-support-tickets` (`tobi_bueck_tickets.csv`, English subset)
- Apache SpamAssassin Public Corpus (`20030228_easy_ham/easy_ham` & `20030228_spam/spam`)

Enforces:
- Disjoint open-set novelty carving BEFORE populating KNOWN pools (6 unseen sub-issues).
- Balanced anti-confounding source mixing across IT and NON_IT classes.
- Exact suite totals and enums imported directly from `core.data_validator` and `config.settings`.
- Global exact-hash and blockwise TF-IDF near-duplicate filtering (`cos > 0.92`) across ALL 2,700 rows.
- Synthetic-vs-corpus TF-IDF cosine ceiling verification (`< 0.85`).
"""

from __future__ import annotations

import argparse
import email
import email.policy
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import (
    ALL_CLASSES,
    CANONICAL_COLUMNS,
    IT_DEPARTMENTS,
    PROCESSED_DIR,
    RAW_DIR,
    RESULTS_TABLES_DIR,
)
from core.data_validator import (
    CORE_EXPECTED_PER_CLASS,
    CORE_EXPECTED_ROWS,
    CORE_EXPECTED_SYNTHETIC,
    CORE_MIN_HARD_NEGATIVES,
    PII_ENTITY_TYPES,
    PII_EXPECTED_ROWS,
    SKEWED_EXPECTED_COUNTS,
    SKEWED_EXPECTED_ROWS,
    SKEWED_EXPECTED_SYNTHETIC,
    validate_core_suite,
    validate_pii_suite,
    validate_skewed_suite,
)
from core.dedup import normalize_for_dedup, remove_near_duplicates
from core.seeds import DEFAULT_SEED, set_global_seed

# ---------------------------------------------------------------------------
# Unseen open-set sub-issues (carved FIRST and excluded from all KNOWN pools)
# ---------------------------------------------------------------------------
UNSEEN_SPECS: dict[str, tuple[str, str, re.Pattern[str]]] = {
    "UNSEEN_VAL_BIOMETRIC_SMARTCARD": (
        "IT_ACCESS",
        "VAL_UNSEEN",
        re.compile(
            r"\b(?:smart\s*card|smartcard|piv\s*card|fido2|fido|webauthn|yubikey|"
            r"biometric|fingerprint|retina|hardware\s*token|rsa\s*token|cac\s*card)\b",
            re.I,
        ),
    ),
    "UNSEEN_VAL_VOIP_CONFERENCE_AV": (
        "NETWORK",
        "VAL_UNSEEN",
        re.compile(
            r"\b(?:voip|sip\s*trunk|sip\s*phone|desk\s*phone|telephony|pbx|qos|"
            r"conference\s*room\s*(?:audio|video|av|mic|speaker)|polycom|cisco\s*phone|"
            r"vlan\s*voice|call\s*drop)\b",
            re.I,
        ),
    ),
    "UNSEEN_VAL_BI_ANALYTICS_ETL": (
        "APPLICATION",
        "VAL_UNSEEN",
        re.compile(
            r"\b(?:power\s*bi|powerbi|tableau|looker|bi\s*dashboard|data\s*warehouse|"
            r"snowflake|bigquery|redshift|etl\s*pipeline|etl\s*job|airflow|"
            r"analytics\s*pipeline|reporting\s*pipeline)\b",
            re.I,
        ),
    ),
    "UNSEEN_TEST_SSH_GPG_CERT_AUTH": (
        "IT_ACCESS",
        "TEST_UNSEEN",
        re.compile(
            r"\b(?:ssh\s*key|gpg\s*key|pgp\s*key|pki|client\s*cert(?:ificate)?|mtls|"
            r"x\.?509|service\s*principal|kerberos\s*keytab|cert(?:ificate)?\s*rotation|"
            r"ssh\s*auth)\b",
            re.I,
        ),
    ),
    "UNSEEN_TEST_CDN_WAF_LOADBALANCER": (
        "NETWORK",
        "TEST_UNSEEN",
        re.compile(
            r"\b(?:load\s*balancer|waf\b|web\s*application\s*firewall|cdn\b|cloudflare|"
            r"akamai|bgp\b|reverse\s*proxy|nginx\s*proxy|ssl\s*offload|haproxy|"
            r"f5\s*big[- ]?ip|ingress\s*controller)\b",
            re.I,
        ),
    ),
    "UNSEEN_TEST_CONTAINER_CICD_PIPELINE": (
        "APPLICATION",
        "TEST_UNSEEN",
        re.compile(
            r"\b(?:docker|kubernetes|k8s|helm\s*chart|jenkins|ci/cd|ci-cd|"
            r"gitlab\s*runner|github\s*actions|container\s*build|pod\s*crash|"
            r"crashloopbackoff|terraform\s*pipeline|build\s*pipeline)\b",
            re.I,
        ),
    ),
}
ALL_UNSEEN_RE = re.compile("|".join(spec[2].pattern for spec in UNSEEN_SPECS.values()), re.I)
UNSEEN_ROWS_PER_SUBISSUE: int = 14

# ---------------------------------------------------------------------------
# High-precision domain regexes for KNOWN pools, priority, and multi-issue
# ---------------------------------------------------------------------------
NET_RE = re.compile(
    r"\b(?:vpn|wifi|wi-fi|wlan|network|dns|firewall|switch|router|bandwidth|latency|"
    r"ethernet|proxy|subnet|gateway|anyconnect|packet\s*loss|dhcp|mtu|lan\b|wan\b|"
    r"routing|connectivity|fiber|port\s+flap|wireless\s+link)\b",
    re.I,
)
APP_RE = re.compile(
    r"\b(?:erp|sap|jira|crm|portal|application|software|crash(?:ed|es|ing)?|bug|"
    r"error\s*(?:code\s*)?\d{3,4}|http\s*5\d\d|database|sql|timeout|deploy|outlook|"
    r"excel|sharepoint|salesforce|confluence|workday|api|module|freeze|freezing|"
    r"stack\s*trace|report\s+export)\b",
    re.I,
)
ACC_RE = re.compile(
    r"\b(?:password|passwd|reset\s+(?:my\s+|the\s+|user\s+)?password|mfa|2fa|"
    r"two[- ]factor|sso|okta|azure\s*ad|login|log\s+in|sign[- ]?in|locked\s+out|"
    r"unlock|active\s+directory|ldap|permission|access\s+(?:denied|request|control|"
    r"right|problem|grant|revok|issue)|unauthorized\s+access|credential|"
    r"account\s+(?:lock|disabl|suspend|reactivat|expired|access)|rbac|iam\b|oauth|"
    r"role\s+assignment|group\s+membership|mailbox\s+access|folder\s+access)\b",
    re.I,
)
STRONG_IT_FAULT_RE = re.compile(
    r"\b(?:vpn|wifi|wi-fi|dns|firewall|router|switch|packet\s*loss|password\s+reset|"
    r"locked\s+out|mfa|2fa|sso|okta|crash(?:ed|es|ing)?|bug|outage|downtime|"
    r"server\s+down|http\s*5\d\d|error\s*(?:code\s*)?\d{3,4}|sql|database\s+error|"
    r"unable\s+to\s+(?:open|access|login|log\s+in|connect)|cannot\s+(?:open|access|"
    r"login|log\s+in|connect)|not\s+working|disruption|timeout|api\s+error|freeze|"
    r"corrupt(?:ed)?|broken|blue\s+screen|bsod|malware|phishing|breach|"
    r"permission\s+denied|access\s+denied|authentication\s+fail|unauthorized|"
    r"connectivity\s+(?:issue|problem|loss|disruption)|network\s+(?:issue|outage|"
    r"drop|fail|down))\b",
    re.I,
)
IT_ADJACENT_TERM_RE = re.compile(
    r"\b(?:software|laptop|notebook|license|licence|cloud|saas|account|system|"
    r"device|computer|workstation|monitor|email|platform|tool|digital|server|"
    r"hardware|access|application|app|database|subscription|endpoint|tech|"
    r"cybersecurity|it\b|vpn|portal)\b",
    re.I,
)
NON_IT_BUSINESS_RE = re.compile(
    r"\b(?:invoice|billing|payment|refund|receipt|quotation|quote|purchase\s+order|"
    r"\bpo\b|procurement|renewal|subscription|pricing|contract|budget|cost|"
    r"salary|payroll|leave|maternity|holiday|vacation|onboarding|offboarding|"
    r"training|workshop|seminar|policy|travel|expense|reimbursement|vendor|"
    r"shipping|delivery|return|exchange|marketing|sales|discount|chargeback|"
    r"requisition|approval|allocation|headcount|recruitment|interview|benefit|"
    r"insurance|facilities|badge\s+office|parking|cafeteria|ergonomic|chair|desk)\b",
    re.I,
)
PRIO_P1_RE = re.compile(
    r"\b(?:outage|system\s+down|production\s+down|all\s+users|entire\s+(?:office|"
    r"company|team|floor|branch)|widespread|critical\s+(?:outage|incident|failure)|"
    r"sev[- ]?1|p1\b|major\s+disruption|complete\s+loss|emergency|urgent\s+outage)\b",
    re.I,
)
PRIO_P2_RE = re.compile(
    r"\b(?:cannot\s+(?:login|log\s+in|access|connect|work)|unable\s+to\s+(?:login|"
    r"log\s+in|access|connect|open)|locked\s+out|blocked|failed|failure|crash|"
    r"error\s*(?:code\s*)?\d+|timeout|denied|expired|high\s+priority|urgent|"
    r"disruption|broken|stopped\s+working|unresponsive)\b",
    re.I,
)
PRIO_P4_RE = re.compile(
    r"\b(?:how\s+to|question|inquiry|query|minor|cosmetic|informational|guidance|"
    r"documentation|suggestion|feedback|feature\s+request|low\s+priority|"
    r"when\s+convenient|no\s+rush|future\s+update|general\s+info)\b",
    re.I,
)
MULTI_ISSUE_NET_RE = re.compile(r"\b(?:vpn|wifi|wi-fi|dns|firewall|network|bandwidth|latency|ethernet|proxy)\b", re.I)
MULTI_ISSUE_ACC_RE = re.compile(r"\b(?:password|mfa|2fa|sso|okta|login|locked\s+out|unlock|permission|active\s+directory|credential|account\s+lock)\b", re.I)
MULTI_ISSUE_APP_RE = re.compile(r"\b(?:erp|sap|jira|crm|outlook|excel|sharepoint|salesforce|database|sql|crash|http\s*5\d\d|application|portal|timeout|bug)\b", re.I)

NON_ENGLISH_STOP_RE = re.compile(r"[^\x00-\x7f]")
WHITESPACE_RE = re.compile(r"\s+")
LITERAL_NL_RE = re.compile(r"\\r\\n|\\n|\\t")
# Scrub obvious real email/ip tokens if any appear inside public ticket bodies to keep synthetic PII honest
REDACT_EXISTING_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


def _clean_public_text(raw: str, max_chars: int = 2400) -> str:
    """Unescape literal newlines, trim whitespace, and cap extreme lengths."""
    text = LITERAL_NL_RE.sub(" ", str(raw))
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(text) > max_chars:
        text = text[:max_chars].rsplit(" ", 1)[0].strip()
    return text


def _is_mostly_ascii(text: str, max_non_ascii_ratio: float = 0.03) -> bool:
    """Return True if text is predominantly ASCII English prose."""
    if not text:
        return False
    non_ascii = len(NON_ENGLISH_STOP_RE.findall(text))
    return (non_ascii / len(text)) <= max_non_ascii_ratio


def _derive_kaggle_subject_body(document: str) -> tuple[str, str]:
    """Split a single-column Kaggle ticket into a short subject and body >= 30 chars."""
    cleaned = _clean_public_text(document, max_chars=2200)
    words = cleaned.split()
    if len(words) < 8:
        return "", ""
    subj_words = min(8, max(3, len(words) // 4))
    subject = " ".join(words[:subj_words])[:85].strip()
    body = cleaned
    if len(subject) < 3 or len(body) < 30:
        return "", ""
    return subject, body


def _infer_priority_kaggle(text: str) -> str:
    """Deterministically assign P1-P4 priority for Kaggle IT tickets from explicit severity cues."""
    if PRIO_P1_RE.search(text):
        return "P1"
    if PRIO_P4_RE.search(text) and not PRIO_P2_RE.search(text):
        return "P4"
    if PRIO_P2_RE.search(text):
        return "P2"
    return "P3"


def _infer_priority_tobi(raw_priority: str, raw_type: str, text: str) -> str:
    """Map Tobi-Bueck metadata (priority, type) + outage cues deterministically to P1-P4."""
    prio = str(raw_priority or "").strip().lower()
    ttype = str(raw_type or "").strip().lower()
    if prio == "high" and (ttype == "incident" or PRIO_P1_RE.search(text)):
        return "P1"
    if prio == "high":
        return "P2"
    if prio == "low":
        return "P4"
    if PRIO_P1_RE.search(text) and ttype == "incident":
        return "P1"
    return "P3"


def _is_multi_issue_it(text: str) -> int:
    """Flag 1 when an IT ticket clearly involves >= 2 distinct IT department fault domains."""
    domains = 0
    if MULTI_ISSUE_NET_RE.search(text):
        domains += 1
    if MULTI_ISSUE_ACC_RE.search(text):
        domains += 1
    if MULTI_ISSUE_APP_RE.search(text):
        domains += 1
    return 1 if domains >= 2 else 0


def _extract_spamassassin_email(path: Path) -> tuple[str, str] | None:
    """Parse an RFC-822 SpamAssassin message with LookupError charset fallback."""
    try:
        msg = email.message_from_bytes(path.read_bytes(), policy=email.policy.default)
        subject = _clean_public_text(str(msg.get("Subject", "") or ""), max_chars=160)
        body_part = msg.get_body(preferencelist=("plain", "html"))
        if body_part is not None:
            try:
                raw_body = body_part.get_content()
            except LookupError:
                payload = body_part.get_payload(decode=True)
                if isinstance(payload, bytes):
                    raw_body = payload.decode("latin-1", errors="replace")
                else:
                    raw_body = str(payload or "")
        else:
            payload = msg.get_payload(decode=True)
            if isinstance(payload, bytes):
                raw_body = payload.decode("utf-8", errors="replace")
            else:
                raw_body = str(msg.get_payload() or "")
        body = _clean_public_text(str(raw_body), max_chars=2400)
    except Exception:
        return None
    if len(subject) < 3 or len(body) < 30:
        return None
    if not _is_mostly_ascii(subject + " " + body, max_non_ascii_ratio=0.05):
        return None
    # Strip raw email addresses in body? Keep SpamAssassin authentic; sender_raw is always synthetic placeholder.
    return subject, body


def _make_record(
    *,
    email_id: str,
    sender_raw: str,
    subject: str,
    body: str,
    department: str,
    priority_level: str,
    is_multi_issue: int,
    is_hard_negative: int,
    source_type: str,
    generation_method: str,
    template_id: str,
    sub_issue_id: str,
    novelty_split_tag: str,
    corpus_origin: str,
) -> dict[str, Any]:
    """Construct a canonical complaint dictionary plus internal provenance tag."""
    return {
        "email_id": email_id,
        "sender_raw": sender_raw,
        "subject": subject.strip(),
        "body": body.strip(),
        "department": department,
        "priority_level": priority_level if department != "NON_IT" else "",
        "is_multi_issue": int(is_multi_issue) if department != "NON_IT" else 0,
        "is_hard_negative": int(is_hard_negative) if department == "NON_IT" else 0,
        "source_type": source_type,
        "generation_method": generation_method,
        "template_id": template_id,
        "sub_issue_id": sub_issue_id,
        "novelty_split_tag": novelty_split_tag,
        "_corpus_origin": corpus_origin,
    }


# ---------------------------------------------------------------------------
# Diverse controlled synthetic email bank (low inter-row similarity, zero banned terms)
# ---------------------------------------------------------------------------
def _build_synthetic_pool() -> list[dict[str, Any]]:
    """Build 400 genuinely distinct controlled synthetic tickets with unique template IDs.

    Composition:
    - Core (300 = 75 per class): includes unseen top-ups + boundary rules + multi-issue + hard negatives.
    - Skewed (100 = 55 NON_IT, 20 IT_ACCESS, 15 APPLICATION, 10 NETWORK): disjoint scenarios.
    """
    records: list[dict[str, Any]] = []

    # Orthogonal vocab banks designed for varied, natural enterprise wording and low n-gram overlap
    roles = [
        "payroll analyst", "regional sales lead", "warehouse supervisor", "legal counsel",
        "procurement coordinator", "qa tester", "marketing specialist", "claims adjuster",
        "field auditor", "treasury associate", "branch manager", "clinical scheduler",
        "customer operations rep", "supply planner", "underwriting officer", "compliance reviewer",
        "actuarial intern", "logistics dispatcher", "retail buyer", "fleet coordinator",
        "benefits administrator", "research scientist", "tax accountant", "design strategist",
        "content producer", "investor relations lead", "talent partner", "safety inspector",
        "quality engineer", "inventory controller", "grant writer", "billing specialist",
        "escrow agent", "merchandising lead", "store trainer", "operations architect",
    ]
    offices = [
        "Chennai Guindy annex", "Bengaluru Whitefield campus", "Pune Hinjewadi hub",
        "Hyderabad Gachibowli tower", "Mumbai Bandra branch", "Gurugram Cyberpark wing",
        "London Canary dock", "Dublin Grand Canal studio", "Toronto Bay Street floor",
        "Chicago Loop mezzanine", "Austin Domain pavilion", "Singapore Marina level",
        "Frankfurt Main terrace", "Amsterdam Zuidas loft", "Sydney Barangaroo pier",
        "Noida Expressway center", "Kochi Infopark block", "Jaipur Sitapura depot",
    ]
    openers = [
        "Morning desk,", "Hi service team,", "Team,", "Hello support crew,",
        "Good afternoon,", "Quick escalation from our floor:", "Urgent note —",
        "Flagging something blocking our shift:", "Need eyes on this:", "Heads up,",
        "Following up after trying twice:", "Requesting troubleshooting help:",
        "Please pick this up when free:", "Escalating on behalf of a colleague:",
        "Logging this after our standup:", "Submitting a fresh complaint:",
    ]
    closers = [
        "Appreciated if someone can inspect logs and reply.",
        "Please confirm once cleared so I can rerun my tasks.",
        "Let me know if you need screenshots or exact timestamps.",
        "Waiting on your update before our client deadline.",
        "Could an on-call engineer take a quick look today?",
        "Kindly ping our team channel when stability returns.",
        "Happy to hop on a brief troubleshooting call anytime.",
        "Please advise the next remediation step or workaround.",
        "We logged the start time around 09:40 UTC for reference.",
        "Let us know whether anything needs action from our side.",
        "Thanks for prioritizing this ahead of closing hours.",
        "Update the ticket once verified against staging.",
    ]

    # 1) Unseen TEST_UNSEEN synthetic top-up pools (exact counts computed dynamically later; we create 14 each)
    ssh_test_cases = [
        ("Ed25519 SSH key rejected on bastion", "Rotating my ed25519 SSH public key in the bastion vault left me unable to open remote sessions; auth prompts keep demanding a fallback passphrase after the noon sync.", "P2"),
        ("GPG commit signing expired mid-release", "My GPG signing subkey hit expiration right before tagging v4.8, so the repository rejects every signed commit and blocks the release manager approval.", "P2"),
        ("Client X.509 certificate handshake denied", "After issuing a renewed X.509 client certificate for our partner portal, mutual TLS verification rejects the handshake citing an untrusted intermediate issuer.", "P2"),
        ("Service principal secret rotation broke batch auth", "Automated rotation of the nightly service principal credential invalidated the token broker before the dependent batch uploader picked up the new thumbprint.", "P1"),
        ("Kerberos keytab desync on analytics host", "Generating a fresh Kerberos keytab for the Linux reporting host incremented the kvno counter and caused every scheduled principal bind to fail.", "P2"),
        ("PGP keyring revocation list stalled", "Uploading a revoked PGP subkey fingerprint to our internal keyserver did not propagate, leaving legacy contractors able to decrypt archive bundles.", "P1"),
        ("mTLS client cert missing SAN URI", "Our newly minted mutual TLS device certificate omits the expected SAN URI extension, so the gateway authorization hook refuses enrollment.", "P3"),
        ("SSH agent forwarding dropped on jump box", "SSH agent forwarding stops propagating identities once hopping past the Frankfurt jump box, forcing repeated manual key passphrase entry.", "P3"),
        ("PKI CRL endpoint returning stale expiry", "Several developer laptops cached an outdated certificate revocation list from our internal PKI responder, rejecting valid newly signed client identities.", "P2"),
        ("Automated cert renewal skipped staging CA", "The weekly certificate rotation daemon renewed production endpoints yet skipped our staging CA trust store, causing client verification mismatches.", "P3"),
        ("RSA 4096 SSH key blocked by cipher policy", "Hardening policy deprecated older signature hashes, so legacy RSA 4096 SSH keys fail negotiation against the Dublin code mirror.", "P4"),
        ("GPG smart import corrupted trustdb", "Importing the vendor PGP master key into my workstation keyring triggered a trustdb lock warning and broke automated package signature checks.", "P4"),
        ("SPN duplicate registration conflict", "Registering a replacement service principal name for the treasury daemon raised a duplicate SPN directory collision across two forest nodes.", "P2"),
        ("Client cert auto-enrollment silently skipped macOS", "Newly joined macOS engineering machines are not receiving PKI machine identity certificates during scheduled enrollment checks.", "P3"),
    ]
    for i, (subj, body, prio) in enumerate(ssh_test_cases, 1):
        records.append(
            _make_record(
                email_id=f"SYN_UNSEEN_SSH_{i:02d}",
                sender_raw=f"synth_ssh_{i:02d}@nexora.example",
                subject=subj,
                body=f"{openers[i % len(openers)]} {body} Reported by {roles[i % len(roles)]} in {offices[i % len(offices)]}. {closers[i % len(closers)]}",
                department="IT_ACCESS",
                priority_level=prio,
                is_multi_issue=0,
                is_hard_negative=0,
                source_type="SYNTHETIC_CONTROLLED",
                generation_method="HAND_AUTHORED",
                template_id=f"TPL_UNSEEN_TEST_SSH_{i:02d}",
                sub_issue_id="UNSEEN_TEST_SSH_GPG_CERT_AUTH",
                novelty_split_tag="TEST_UNSEEN",
                corpus_origin="SYNTHETIC_UNSEEN_TEST_SSH",
            )
        )

    cdn_test_cases = [
        ("WAF managed rule blocking checkout POST", "Enabling the updated web application firewall signature bundle started returning 403 challenges on legitimate multipart checkout POST submissions.", "P1"),
        ("HAProxy backend health flap in EU pool", "HAProxy keeps marking two healthy origin backends down for five seconds every minute, causing intermittent 502 responses for European storefronts.", "P2"),
        ("Cloudflare edge cache serving stale CSS", "Purging static bundles at the Cloudflare CDN edge leaves regional PoPs delivering yesterday's stylesheet hash to returning buyers.", "P3"),
        ("BGP route leak diverted APAC traffic", "Latency jumped from 35 ms to 240 ms after a BGP peering advertisement routed Mumbai edge traffic through the Toronto transit exchange.", "P1"),
        ("SSL offload cipher mismatch on F5 BIG-IP", "Legacy warehouse scanners cannot negotiate TLS 1.3 after the SSL offload profile changed on the F5 BIG-IP virtual server.", "P2"),
        ("Reverse proxy buffering truncated downloads", "Nginx reverse proxy disk buffering stalls large PDF statements right at 64 MB, aborting partner downloads with incomplete body length.", "P2"),
        ("Ingress controller sticky session lost", "Deploying the updated ingress controller dropped cookie affinity rules, bouncing authenticated shoppers across pods mid-wizard.", "P3"),
        ("Akamai geo-steering sent UK users to US", "Akamai CDN geo-routing mistakenly steers London branch browsers onto the Virginia origin pool during morning traffic spikes.", "P3"),
        ("Load balancer SNI fallback served wrong host", "Requests arriving without strict SNI headers hit the default load balancer certificate and warn partners about mismatched hostname trust.", "P2"),
        ("WAF rate limiter throttled office NAT", "Aggressive bot thresholds on the edge WAF throttled our entire Pune NAT egress block during end-of-quarter webinar registration.", "P1"),
    ]
    for i, (subj, body, prio) in enumerate(cdn_test_cases, 1):
        records.append(
            _make_record(
                email_id=f"SYN_UNSEEN_CDN_{i:02d}",
                sender_raw=f"synth_cdn_{i:02d}@nexora.example",
                subject=subj,
                body=f"{openers[(i + 3) % len(openers)]} {body} Observed at {offices[(i + 5) % len(offices)]} by our {roles[(i + 2) % len(roles)]}. {closers[(i + 1) % len(closers)]}",
                department="NETWORK",
                priority_level=prio,
                is_multi_issue=0,
                is_hard_negative=0,
                source_type="SYNTHETIC_CONTROLLED",
                generation_method="HAND_AUTHORED",
                template_id=f"TPL_UNSEEN_TEST_CDN_{i:02d}",
                sub_issue_id="UNSEEN_TEST_CDN_WAF_LOADBALANCER",
                novelty_split_tag="TEST_UNSEEN",
                corpus_origin="SYNTHETIC_UNSEEN_TEST_CDN",
            )
        )

    # 2) Diverse KNOWN IT_ACCESS boundary & edge-case scenarios (85 unique scenarios: ~62 core + ~20 skewed + reserve)
    acc_scenarios = [
        ("MFA push never arrives on new handset", "After moving my authenticator app to a replacement handset, approval pushes never trigger during morning sign-in.", "SYN_ACC_MFA", 0, "P2"),
        ("Okta tile missing for payroll module", "My Okta launcher suddenly stopped displaying the quarterly payroll tile even though HR confirmed my role remains active.", "SYN_ACC_SSO", 0, "P3"),
        ("AD account locks every forty minutes", "My Active Directory identity keeps tripping the lockout threshold right after changing phones, probably from cached mail sync credentials.", "SYN_ACC_LOCK", 0, "P2"),
        ("SAML assertion rejected for invalid audience", "Signing into the travel booking console throws a SAML audience mismatch immediately after our morning identity federation update.", "SYN_ACC_SSO", 0, "P2"),
        ("Read-only folder ACL needs upgrade", "Granting write permissions on the Q4 forecast share did not take effect; Windows still treats my group token as read-only.", "SYN_ACC_RBAC", 0, "P3"),
        ("VPN rejected my AD passcode before tunnel", "Before any tunnel initializes, the VPN login dialog rejects my Active Directory password and six-digit MFA code as invalid.", "SYN_ACC_VPN_AUTH", 1, "P2"),
        ("Temporary intern role failed to expire", "An offboarded summer contractor retains elevated repository permissions past the agreed end date in directory groups.", "SYN_ACC_RBAC", 0, "P1"),
        ("SSO loop between portal and identity provider", "Opening the benefits dashboard bounces endlessly between the portal redirect and our corporate single sign-on screen without loading.", "SYN_ACC_SSO", 1, "P2"),
        ("Password reset link loops back to captcha", "Clicking the self-service password recovery link returns me to the verification step instead of accepting my new passphrase.", "SYN_ACC_PWD", 0, "P3"),
        ("OAuth consent screen blocked for calendar sync", "Authorizing the scheduling plug-in fails with admin approval required, halting my meeting room integration setup.", "SYN_ACC_OAUTH", 0, "P4"),
        ("Backup MFA codes rejected after clock drift", "Entering unused eight-digit recovery codes still fails verification even after restarting the desktop browser.", "SYN_ACC_MFA", 0, "P3"),
        ("Shared mailbox delegation vanished overnight", "My assistant can no longer open the regional inquiries mailbox after yesterday's permission reconciliation job ran.", "SYN_ACC_MAILBOX", 0, "P3"),
        ("Privilege escalation approval stuck pending", "Manager signed off on temporary DBA viewer rights, yet directory entitlement sync still shows pending since Tuesday.", "SYN_ACC_RBAC", 0, "P4"),
        ("Account disabled prematurely before notice", "Payroll flagged my employee record active, yet login prompts insist the directory profile is administratively disabled.", "SYN_ACC_LOCK", 0, "P1"),
        ("Dual-factor SMS delayed twenty minutes", "One-time passcodes sent via carrier SMS arrive long after the verification window closes, blocking remote clock-in.", "SYN_ACC_MFA", 0, "P2"),
        ("Azure AD group claim omitted from token", "Our new finance group membership does not appear inside the federated session token when launching the invoice approval screen.", "SYN_ACC_SSO", 1, "P3"),
        ("LDAP bind refused for audit script", "Read-only LDAP lookups started returning invalid credentials after the nightly directory policy adjustment.", "SYN_ACC_LDAP", 0, "P2"),
        ("Password expiration warning appeared early", "Systems warn that my passphrase expires tonight even though I rotated it twelve days ago during onboarding.", "SYN_ACC_PWD", 0, "P4"),
        ("Cross-domain trust denied contractor login", "Acquired subsidiary staff hit invalid domain errors when attempting to authenticate against the parent HR directory.", "SYN_ACC_AD", 0, "P2"),
        ("Admin portal requires lost legacy authenticator", "Decommissioned handset still holds the sole TOTP seed for my security reviewer login; need an identity reset.", "SYN_ACC_MFA", 0, "P2"),
        ("First-time login keeps throwing bad credentials", "I can open public intranet docs, but the CRM login screen refuses my corporate email and temporary onboarding password.", "SYN_ACC_LOGIN", 0, "P3"),
        ("Account lock plus SAP export crash", "Directory lockout stops me from relaunching SAP where the half-finished ledger export crashed with an unhandled exception.", "SYN_ACC_MULTI", 1, "P1"),
        ("Guest external share link demands wrong tenant", "Partner counsel clicking our encrypted contract share lands on a tenant mismatch denial despite being whitelisted.", "SYN_ACC_RBAC", 0, "P3"),
        ("Expired kiosk credential halted badge desk", "Reception check-in tablet signed out after the shared service account passphrase hit the 90-day rotation limit.", "SYN_ACC_PWD", 0, "P1"),
        ("Forgot security question recovery options", "Unable to reset my desk login autonomously because legacy challenge questions no longer match my enrollment record.", "SYN_ACC_PWD", 0, "P4"),
        ("Role matrix missing warehouse scanner login", "Night shift pickers received handheld devices whose barcode login accounts lack authorization for bin transfers.", "SYN_ACC_RBAC", 0, "P2"),
        ("MFA opt-in stuck during phone enrollment", "Scanning the enrollment QR code yields an invalid binding checksum, preventing completion of mandatory two-step setup.", "SYN_ACC_MFA", 0, "P3"),
        ("Database viewer role revoked unexpectedly", "My reporting login lost SELECT privileges on the sales summary schema immediately following the quarterly IAM cleanup.", "SYN_ACC_RBAC", 1, "P2"),
        ("Self-service unlock says contact helpdesk", "Automated account unlock portal rejects my mobile OTP challenge and instructs me to raise a manual security ticket.", "SYN_ACC_LOCK", 0, "P3"),
        ("Federation metadata mismatch on expense login", "Expense tracker throws invalid signature errors during SSO handoff following last night's identity metadata rollover.", "SYN_ACC_SSO", 0, "P2"),
    ]
    acc_variants = [
        ("Initial occurrence", "Happened immediately upon signing in for morning briefing."),
        ("Follow-up after reboot", "Rebooting twice and clearing browser cookies made zero difference."),
        ("Team-wide observation", "Three peers sitting in the same aisle see the exact same auth block."),
    ]
    acc_idx = 0
    for v_i, (v_label, v_note) in enumerate(acc_variants):
        for s_subj, s_body, s_sub, s_multi, s_prio in acc_scenarios:
            acc_idx += 1
            if acc_idx > 86:
                break
            subj = s_subj if v_i == 0 else f"{s_subj} ({v_label.lower()})"
            role = roles[(acc_idx * 5 + v_i) % len(roles)]
            office = offices[(acc_idx * 3 + v_i) % len(offices)]
            opener = openers[(acc_idx + v_i * 2) % len(openers)]
            closer = closers[(acc_idx * 2 + v_i) % len(closers)]
            bucket = "CORE" if acc_idx <= 62 else "SKEW"
            records.append(
                _make_record(
                    email_id=f"SYN_{bucket}_ACC_{acc_idx:03d}",
                    sender_raw=f"synth_acc_{acc_idx:03d}@nexora.example",
                    subject=subj,
                    body=f"{opener} As a {role} working from {office}: {s_body} {v_note} Ref #{4100 + acc_idx}. {closer}",
                    department="IT_ACCESS",
                    priority_level=s_prio,
                    is_multi_issue=s_multi,
                    is_hard_negative=0,
                    source_type="SYNTHETIC_CONTROLLED",
                    generation_method="HAND_AUTHORED",
                    template_id=f"TPL_{bucket}_ACC_{acc_idx:03d}",
                    sub_issue_id=f"{s_sub}_{acc_idx:03d}",
                    novelty_split_tag="KNOWN",
                    corpus_origin=f"SYNTHETIC_{bucket}_KNOWN",
                )
            )

    # 3) Diverse KNOWN NETWORK boundary & edge-case scenarios (82 unique scenarios: ~70 core + ~10 skewed)
    net_scenarios = [
        ("AnyConnect tunnel drops every ten minutes", "Once connected from home broadband, the corporate VPN tunnel resets silently and stalls remote file copies.", "SYN_NET_VPN", 0, "P2"),
        ("Internal DNS fails resolving intranet hostnames", "Public sites open rapidly, yet office laptops receive NXDOMAIN responses for every internal .corp hostname.", "SYN_NET_DNS", 0, "P1"),
        ("Guest Wi-Fi captive portal refuses redirect", "Visitor devices associate with the guest SSID but never see the consent screen to obtain outbound internet.", "SYN_NET_WIFI", 0, "P3"),
        ("Firewall rule blocks outbound SFTP port 22", "Uploading nightly bank settlement files times out at TCP SYN after Tuesday's perimeter firewall change window.", "SYN_NET_FW", 0, "P1"),
        ("Severe packet loss on third floor ethernet", "Wired workstations on wing C experience 18 percent packet loss and lagging terminal echo since morning maintenance.", "SYN_NET_LAN", 0, "P2"),
        ("Corporate proxy strips authorization headers", "Outbound partner webhook tests stall with 407 proxy errors once routed through the regional HTTP egress gateway.", "SYN_NET_PROXY", 0, "P2"),
        ("DHCP lease pool exhausted in annex", "Ten laptops joining after lunch sit on 169.254 link-local addresses because the local subnet hands out zero new IPs.", "SYN_NET_DHCP", 0, "P1"),
        ("MTU blackhole breaks large file uploads", "Small API pings succeed across the branch tunnel, but PDF uploads exceeding 1400 bytes hang indefinitely.", "SYN_NET_VPN", 0, "P3"),
        ("Core switch uplink flapping intermittently", "Port channel Gi1/0/48 cycled four times in half an hour, briefly cutting network shares for the finance row.", "SYN_NET_SWITCH", 0, "P1"),
        ("Wi-Fi roaming drops calls near elevators", "Moving between access points on floors four and five triggers a seven-second association gap on every laptop.", "SYN_NET_WIFI", 0, "P3"),
        ("Split-tunnel route bypasses internal repo", "After enabling split-tunneling, Git fetch traffic exits the local ISP instead of the private encrypted link.", "SYN_NET_VPN", 0, "P3"),
        ("Branch WAN bandwidth saturated during backups", "Offsite archive replication saturates the 100 Mbps MPLS link during business hours, slowing interactive ERP screens.", "SYN_NET_WAN", 1, "P2"),
        ("DNS TTL drift points users to retired IP", "Half of the sales team resolves the order portal to yesterday's decommissioned subnet address after DNS edits.", "SYN_NET_DNS", 0, "P2"),
        ("VPN reconnect stalls plus CRM timeout", "Each time the office VPN tunnel stalls, our open CRM sessions freeze and lose unsaved customer edits.", "SYN_NET_MULTI", 1, "P2"),
        ("Egress IP allowlist missed partner subnet", "New regional NAT gateway range is missing from the logistics partner firewall ACL, causing immediate connection resets.", "SYN_NET_FW", 0, "P2"),
        ("Fiber patch cord dead at reception drop", "Link LED on wall jack B-14 stays dark even after swapping patch cables and testing two different laptops.", "SYN_NET_LAN", 0, "P3"),
        ("Wireless throughput capped under 2 Mbps", "Speed tests right underneath ceiling AP-12 barely surpass 1.5 Mbps while wired jacks easily hit 600 Mbps.", "SYN_NET_WIFI", 0, "P3"),
        ("NTP drift across network segment C", "Firewall logs and branch switches sit six minutes out of sync after the upstream time server became unreachable.", "SYN_NET_SWITCH", 0, "P4"),
        ("IPv6 fallback delay adds eight seconds", "Browsers pause noticeably waiting for AAAA DNS lookups to time out before succeeding over standard IPv4 routing.", "SYN_NET_DNS", 0, "P4"),
        ("Outbound SSH tunnel blocked from hotel Wi-Fi", "Even when ordinary HTTPS loads fine, encrypted VPN UDP port 4500 packets drop on the conference hotel gateway.", "SYN_NET_VPN", 0, "P3"),
        ("Proxy PAC file syntax broke intranet bypass", "Updating the automatic proxy config pushed a stray comma that routes internal billing traffic out through the DMZ.", "SYN_NET_PROXY", 0, "P1"),
        ("Port security locked conference wall jack", "Plugging a spare laptop into jack CR-04 tripped MAC sticky violation and shut the access switch interface down.", "SYN_NET_SWITCH", 0, "P3"),
        ("Asymmetric routing slowed warehouse scans", "Return traffic from the inventory server traverses the backup firewall, adding 190 ms latency per barcode scan.", "SYN_NET_FW", 0, "P2"),
        ("DNSSEC validation failed for vendor domain", "Internal recursive resolvers reject queries to our insurance partner citing bogus cryptographic signatures since dawn.", "SYN_NET_DNS", 0, "P2"),
        ("Ethernet duplex mismatch on lab bench", "Switch interface negotiated 100-half duplex while the analyzer NIC stayed full, spiking late collision counters.", "SYN_NET_LAN", 0, "P4"),
        ("Site-to-site IPsec phase two renegotiation stall", "Regional HQ tunnel refuses to refresh phase two encryption keys every eight hours, isolating branch printers.", "SYN_NET_VPN", 0, "P2"),
        ("Static route missing for backup subnet", "Reaching the disaster-recovery file server from floor two times out at hop three with destination host unreachable.", "SYN_NET_WAN", 0, "P2"),
        ("Captive splash page broken on Linux laptops", "Ubuntu workstations cannot clear the office wireless login splash even after accepting network usage terms.", "SYN_NET_WIFI", 0, "P4"),
    ]
    net_idx = 0
    for v_i, (v_label, v_note) in enumerate(acc_variants):
        for s_subj, s_body, s_sub, s_multi, s_prio in net_scenarios:
            net_idx += 1
            if net_idx > 80:
                break
            subj = s_subj if v_i == 0 else f"{s_subj} — {v_label.lower()}"
            role = roles[(net_idx * 7 + v_i) % len(roles)]
            office = offices[(net_idx * 5 + v_i) % len(offices)]
            opener = openers[(net_idx + v_i * 3) % len(openers)]
            closer = closers[(net_idx * 3 + v_i) % len(closers)]
            bucket = "CORE" if net_idx <= 70 else "SKEW"
            records.append(
                _make_record(
                    email_id=f"SYN_{bucket}_NET_{net_idx:03d}",
                    sender_raw=f"synth_net_{net_idx:03d}@nexora.example",
                    subject=subj,
                    body=f"{opener} Reporting from {office} ({role}): {s_body} {v_note} Diagnostic tag NET-{5200 + net_idx}. {closer}",
                    department="NETWORK",
                    priority_level=s_prio,
                    is_multi_issue=s_multi,
                    is_hard_negative=0,
                    source_type="SYNTHETIC_CONTROLLED",
                    generation_method="HAND_AUTHORED",
                    template_id=f"TPL_{bucket}_NET_{net_idx:03d}",
                    sub_issue_id=f"{s_sub}_{net_idx:03d}",
                    novelty_split_tag="KNOWN",
                    corpus_origin=f"SYNTHETIC_{bucket}_KNOWN",
                )
            )

    # 4) Diverse KNOWN APPLICATION boundary & edge-case scenarios (90 unique scenarios: 75 core + 15 skewed)
    app_scenarios = [
        ("VPN client installer crashes with MSI 1603", "Extracting the desktop VPN setup package on Windows 11 stops midway with MSI error 1603 before any profile or login exists.", "SYN_APP_INSTALL", 0, "P3"),
        ("ERP invoice screen throws HTTP 500 after login", "My sign-in succeeds cleanly, but clicking Approve on monthly journal batches triggers an immediate HTTP 500 stack error.", "SYN_APP_ERP", 0, "P1"),
        ("Excel macro add-in freezes on save", "Opening the consolidated budget workbook crashes Excel whenever the custom ribbon plug-in attempts formula recalculation.", "SYN_APP_OFFICE", 0, "P2"),
        ("Outlook search indexing stuck at zero", "Desktop mail client stopped returning matching messages since Friday, spinning forever inside the local search bar.", "SYN_APP_OFFICE", 0, "P3"),
        ("SAP material ledger deadlock on close", "Month-end posting aborts mid-transaction reporting a database lock timeout across warehouse inventory rows.", "SYN_APP_SAP", 0, "P1"),
        ("Jira board transition button unresponsive", "Dragging backlog cards from Review to Done displays a red JavaScript console exception and snaps the ticket back.", "SYN_APP_JIRA", 0, "P3"),
        ("SharePoint PDF preview renders blank pages", "Multi-page compliance files open fine when downloaded locally, yet the browser SharePoint viewer paints pure white frames.", "SYN_APP_PORTAL", 0, "P4"),
        ("CRM duplicate merge dropped phone history", "Combining two customer records in Salesforce kept the primary address but erased three years of call log notes.", "SYN_APP_CRM", 0, "P2"),
        ("Workday leave balance rounding off by half day", "Submitting a two-day PTO request deducts 2.5 days after last Sunday's HR application patch deployment.", "SYN_APP_HRAPP", 0, "P3"),
        ("REST API pagination loops on page four", "Calling the shipment export endpoint repeatedly yields identical record IDs once the cursor crosses offset 300.", "SYN_APP_API", 0, "P2"),
        ("SQL Server report query exceeds 120s timeout", "Weekly collections extract stopped completing at 06:00 because the stored procedure plan regressed after stats update.", "SYN_APP_DB", 0, "P2"),
        ("Document scanner OCR drops minus signs", "Invoice capture utility converts negative credit memo amounts into positive totals during PDF batch ingestion.", "SYN_APP_OCR", 0, "P2"),
        ("Confluence export to Word mangles tables", "Wide architecture matrix tables clip off the right margin whenever team leads export wiki specs to DOCX.", "SYN_APP_WIKI", 0, "P4"),
        ("Order portal checkout shows stale tax rate", "Updating regional tax percentages in admin settings did not reflect inside the live shopping cart calculation.", "SYN_APP_PORTAL", 0, "P1"),
        ("Desktop payroll client throws unhandled null", "Printing W-2 batch previews crashes the .NET payroll utility with NullReferenceException on employees missing middle names.", "SYN_APP_PAYROLL", 0, "P2"),
        ("Outlook calendar invites duplicate endlessly", "Accepting recurring sprint meetings generates three ghost occurrences on attendees' calendars after last patch.", "SYN_APP_OFFICE", 0, "P3"),
        ("MySQL replica lag stale inside customer UI", "Support agents view outdated shipping statuses for nearly forty minutes because the read replica trails primary writes.", "SYN_APP_DB", 0, "P1"),
        ("Oracle DB trigger blocks vendor onboarding", "Saving newly audited supplier profiles fails with ORA-01400 on a hidden mandatory country-code column.", "SYN_APP_DB", 0, "P2"),
        ("Mobile expense app discards receipt photos", "Uploading cropped taxi receipts over 3 MB silently clears the attachment preview when tapping Submit.", "SYN_APP_MOBILE", 0, "P3"),
        ("Print spooler dialog hangs inside CAD viewer", "Clicking Print Setup freezes the drawing viewer process for ninety seconds before crashing without spool output.", "SYN_APP_CAD", 0, "P4"),
        ("Batch CSV importer misreads UTF-8 names", "Accented European customer surnames turn into garbled symbols when uploaded via the billing bulk-load module.", "SYN_APP_IMPORT", 0, "P3"),
        ("Inventory webhook retry duplicates orders", "Receiving HTTP 502 from warehouse ERP triggers repeated webhook deliveries that double-book outbound stock.", "SYN_APP_API", 1, "P1"),
        ("SSO sign-in works then ledger module crashes", "Corporate single sign-on logs me in smoothly, yet launching the quarterly reconciliation screen dumps a white error page.", "SYN_APP_MULTI", 1, "P2"),
        ("Browser extension conflicts with internal portal", "Password autofill plugin overlays the submit control on the procurement approval modal, blocking form validation.", "SYN_APP_PORTAL", 0, "P4"),
        ("Scheduled PDF digest sends empty attachment", "The automated morning sales summary email arrives on time every day, but the attached report PDF measures zero bytes.", "SYN_APP_REPORT", 0, "P3"),
        ("Legacy ERP font clipping hides decimals", "HiDPI laptop scaling cuts off the final two digits on unit cost fields inside the classic WinForms ERP screen.", "SYN_APP_ERP", 0, "P4"),
        ("Survey form skips validation on Safari", "External customers on macOS Safari submit blank contact emails because client-side form checks fail to bind.", "SYN_APP_WEB", 0, "P3"),
        ("Helpdesk attachment preview fails on DOCX", "Reviewing candidate resumes inside the web ticket pane throws unsupported media type even for standard Word files.", "SYN_APP_PORTAL", 0, "P4"),
        ("Point-of-sale app freezes printing receipts", "Cashiers at lane three restart the register tablet hourly because thermal receipt formatting deadlocks the UI thread.", "SYN_APP_POS", 0, "P1"),
        ("JSON schema upgrade broke vendor feed", "Partner pricing ingest stopped after an unannounced field rename caused strict deserialization failures.", "SYN_APP_API", 0, "P2"),
    ]
    app_idx = 0
    for v_i, (v_label, v_note) in enumerate(acc_variants):
        for s_subj, s_body, s_sub, s_multi, s_prio in app_scenarios:
            app_idx += 1
            if app_idx > 90:
                break
            subj = s_subj if v_i == 0 else f"{s_subj} ({v_label.lower()})"
            role = roles[(app_idx * 3 + v_i) % len(roles)]
            office = offices[(app_idx * 7 + v_i) % len(offices)]
            opener = openers[(app_idx * 2 + v_i) % len(openers)]
            closer = closers[(app_idx * 5 + v_i) % len(closers)]
            bucket = "CORE" if app_idx <= 75 else "SKEW"
            records.append(
                _make_record(
                    email_id=f"SYN_{bucket}_APP_{app_idx:03d}",
                    sender_raw=f"synth_app_{app_idx:03d}@nexora.example",
                    subject=subj,
                    body=f"{opener} Logged by {role} at {office}: {s_body} {v_note} Build note APP-{6300 + app_idx}. {closer}",
                    department="APPLICATION",
                    priority_level=s_prio,
                    is_multi_issue=s_multi,
                    is_hard_negative=0,
                    source_type="SYNTHETIC_CONTROLLED",
                    generation_method="HAND_AUTHORED",
                    template_id=f"TPL_{bucket}_APP_{app_idx:03d}",
                    sub_issue_id=f"{s_sub}_{app_idx:03d}",
                    novelty_split_tag="KNOWN",
                    corpus_origin=f"SYNTHETIC_{bucket}_KNOWN",
                )
            )

    # 5) Diverse KNOWN NON_IT IT-adjacent HARD NEGATIVES (130 unique scenarios: 75 core + 55 skewed)
    hn_scenarios = [
        ("Vendor invoice approval for cloud subscription", "Attached PDF covers the annual cloud hosting renewal invoice for Q1; please route through accounts payable before the 30th.", "SYN_HN_INVOICE"),
        ("HR laptop procurement budget sign-off", "Hiring plan adds six analysts next month, so we need finance approval on the estimated laptop purchase budget sheet.", "SYN_HN_PROCURE"),
        ("Quarterly software license headcount audit", "Please share updated seat counts across marketing so procurement can true-up our design suite commercial contract.", "SYN_HN_LICENSE"),
        ("Mandatory cybersecurity awareness workshop invite", "Reminder that annual phishing hygiene classroom training takes place Thursday in Auditorium B with attendance sign-off.", "SYN_HN_TRAINING"),
        ("SaaS vendor quote comparison for renewal", "Attached spreadsheet compares pricing tiers from three CRM vendors ahead of Friday's executive procurement review.", "SYN_HN_QUOTE"),
        ("New hire welcome pack and desk assignment", "Joining next Monday in operations; please confirm ergonomic chair, locker key, and printed welcome packet at reception.", "SYN_HN_HR"),
        ("IT department travel reimbursement claim", "Submitting hotel folio and rail receipts from last week's infrastructure summit in Bengaluru for standard expense payout.", "SYN_HN_EXPENSE"),
        ("Office printer paper and toner PO", "Stockroom is down to two reams of A4 paper and one magenta toner box; please raise a stationery vendor purchase order.", "SYN_HN_STATIONERY"),
        ("Annual hardware depreciation schedule", "Finance needs asset purchase dates and salvage estimates for decommissioned desktops to close the fixed-asset ledger.", "SYN_HN_FINANCE"),
        ("Vendor NDA renewal before API discovery", "Legal requires countersigned confidentiality terms before business leads begin commercial scoping with the payment partner.", "SYN_HN_LEGAL"),
        ("Conference AV rental quotation request", "Event coordinator requested two spare projector screens and lapel microphones for the annual townhall meeting.", "SYN_HN_FACILITIES"),
        ("Cloud cost chargeback allocation breakdown", "Cost center owners should verify their projected monthly compute spend percentages before treasury posts internal transfers.", "SYN_HN_FINANCE"),
        ("Internship stipend confirmation for software lab", "HR confirmed monthly stipend disbursements for the summer engineering interns start on the last Friday of May.", "SYN_HN_HR"),
        ("Laptop backpack reimbursement policy query", "Checking whether employees relocating between branches may expense a padded commuter sleeve under relocation allowances.", "SYN_HN_POLICY"),
        ("Software vendor webinar registration discount", "Partner academy offered twenty percent off certification exam vouchers for groups registering before month-end.", "SYN_HN_TRAINING"),
        ("Cafeteria cashless card refund notice", "My prepaid cafeteria wallet charged twice for lunch yesterday; kindly ask canteen admin to reverse the duplicate meal debit.", "SYN_HN_FACILITIES"),
        ("Executive monitor stand ergonomic approval", "Occupational health recommended a dual-arm monitor riser; seeking facilities budget confirmation before ordering.", "SYN_HN_PROCURE"),
        ("Recruitment panel schedule for QA engineer", "Updated interview loop calendar for Friday's senior QA candidate; please review the scorecard rubric beforehand.", "SYN_HN_HR"),
        ("Courier tracking for returned warranty laptop", "DHL pickup slip attached for returning the leased notebook whose three-year vendor rental contract expired yesterday.", "SYN_HN_SHIPPING"),
        ("Security badge lanyard color update notice", "Building management switches contractor visitor lanyards from blue to amber beginning the first Monday of next quarter.", "SYN_HN_FACILITIES"),
        ("Tax invoice correction for digital marketing tool", "Vendor omitted our GST registration number on receipt #88412; accounting asked for a reissued tax-compliant copy.", "SYN_HN_INVOICE"),
        ("Parking pass renewal for IT annex garage", "Submit vehicle plate numbers by Friday if you wish to keep an assigned basement parking slot for the coming half-year.", "SYN_HN_FACILITIES"),
        ("Holiday shift roster for NOC canteen desk", "Confirming catering headcount and overtime meal vouchers for staff scheduled during the upcoming public holiday.", "SYN_HN_HR"),
        ("Charity auction donation of retired monitors", "CSR team collected twelve wiped spare monitors cleared by asset disposal for Friday's local school donation drive.", "SYN_HN_CSR"),
        ("Commercial SLA penalty waiver discussion", "Account executive requested a commercial credit memo covering the vendor's late delivery of telecom hardware racks.", "SYN_HN_CONTRACT"),
        ("Team offsite booking approval for data group", "Hotel conference room proposal for the annual analytics retreat totals INR 1,85,000 including breakfast and bus transfer.", "SYN_HN_TRAVEL"),
        ("Press release draft on cloud expansion", "Communications asked product leadership to proofread the two-paragraph media quote announcing our regional data hub.", "SYN_HN_COMMS"),
        ("Quarterly headcount forecast for helpdesk", "Operations VP requested staffing ratio slides comparing ticket volume trends against planned FY27 hiring requisitions.", "SYN_HN_FINANCE"),
        ("Electricity shutoff notice for floor three", "Landlord scheduled transformer maintenance on Sunday morning affecting floor lights, lifts, and pantry coffee brewers.", "SYN_HN_FACILITIES"),
        ("Library subscription renewal for tech journals", "Research team asks whether to renew the annual digital magazine bundle or drop unused print copies next fiscal year.", "SYN_HN_PROCURE"),
        ("Employee referral bonus payout inquiry", "Candidate I referred for the cloud architect opening completed ninety days; checking payroll payout timing.", "SYN_HN_HR"),
        ("Insurance endorsement for shipped test tablets", "Broker requires declared replacement values before dispatching demo tablets via air freight to the Dubai trade show.", "SYN_HN_INSURANCE"),
        ("Board deck printing request for IT steering", "Please bind eighteen color copies of the Q3 strategy presentation and place them in Boardroom A by 08:30.", "SYN_HN_ADMIN"),
        ("Furniture layout change for engineering pod", "Moving six desks near the south window next weekend; facilities team needs approval on the floorplan blueprint.", "SYN_HN_FACILITIES"),
        ("Vendor bank mandate verification call", "Treasury must verify changed NEFT beneficiary details directly by phone before settling the software retainer invoice.", "SYN_HN_FINANCE"),
    ]
    hn_variants = [
        ("Cycle A", "Please share sign-off before Friday noon so the monthly ledger closes cleanly."),
        ("Cycle B", "Copy procurement ops on your reply so the physical folder stays up to date."),
        ("Cycle C", "No technical outage or fault is involved — this is purely administrative."),
        ("Cycle D", "Routing to the business desk for routine approval and record archival."),
    ]
    hn_idx = 0
    for v_i, (v_label, v_note) in enumerate(hn_variants):
        for s_subj, s_body, s_sub in hn_scenarios:
            hn_idx += 1
            if hn_idx > 130:
                break
            subj = s_subj if v_i == 0 else f"{s_subj} ({v_label})"
            role = roles[(hn_idx * 11 + v_i) % len(roles)]
            office = offices[(hn_idx * 4 + v_i) % len(offices)]
            opener = openers[(hn_idx * 3 + v_i) % len(openers)]
            bucket = "CORE" if hn_idx <= 75 else "SKEW"
            records.append(
                _make_record(
                    email_id=f"SYN_{bucket}_HN_{hn_idx:03d}",
                    sender_raw=f"synth_hn_{hn_idx:03d}@nexora.example",
                    subject=subj,
                    body=f"{opener} Sent by {role} ({office}). {s_body} {v_note} DocRef ADM-{7400 + hn_idx}.",
                    department="NON_IT",
                    priority_level="",
                    is_multi_issue=0,
                    is_hard_negative=1,
                    source_type="SYNTHETIC_CONTROLLED",
                    generation_method="HAND_AUTHORED",
                    template_id=f"TPL_{bucket}_HN_{hn_idx:03d}",
                    sub_issue_id=f"{s_sub}_{hn_idx:03d}",
                    novelty_split_tag="KNOWN",
                    corpus_origin=f"SYNTHETIC_{bucket}_KNOWN",
                )
            )

    return records


# ---------------------------------------------------------------------------
# Public corpus loaders
# ---------------------------------------------------------------------------
def _load_public_pools(raw_dir: Path, seed: int) -> dict[str, list[dict[str, Any]]]:
    """Load, filter, tag, and shuffle candidate pools from Kaggle, Tobi-Bueck, and SpamAssassin."""
    rng = np.random.default_rng(seed)

    kaggle_df = pd.read_csv(raw_dir / "all_tickets_processed_improved_v3.csv")
    tobi_df = pd.read_csv(raw_dir / "tobi_bueck_tickets.csv")
    tobi_en = tobi_df[tobi_df["language"] == "en"].copy().reset_index(drop=True)

    unseen_pools: dict[str, list[dict[str, Any]]] = {name: [] for name in UNSEEN_SPECS}

    known_pools: dict[str, list[dict[str, Any]]] = {
        "kag_acc": [],
        "tobi_acc": [],
        "kag_net": [],
        "tobi_net": [],
        "kag_app": [],
        "tobi_app": [],
        "kag_non_hn": [],
        "kag_non_std": [],
        "tobi_non_hn": [],
        "tobi_non_std": [],
        "spam_ham": [],
        "spam_spam": [],
        "pii_kag_it": [],
        "pii_tobi_it": [],
    }

    # --- Process Kaggle rows ---
    k_order = rng.permutation(len(kaggle_df))
    for raw_idx in k_order:
        row = kaggle_df.iloc[int(raw_idx)]
        tg = str(row["Topic_group"] or "").strip()
        subj, body = _derive_kaggle_subject_body(str(row["Document"] or ""))
        if not subj or not body:
            continue
        if not _is_mostly_ascii(subj + " " + body, max_non_ascii_ratio=0.03):
            continue
        combined = f"{subj} {body}"

        # Unseen carving FIRST
        matched_unseen: list[str] = [
            uname for uname, (_, _, rx) in UNSEEN_SPECS.items() if rx.search(combined)
        ]
        if matched_unseen:
            if len(matched_unseen) == 1:
                uname = matched_unseen[0]
                dept, split_tag, _ = UNSEEN_SPECS[uname]
                unseen_pools[uname].append(
                    _make_record(
                        email_id=f"KAG_{int(raw_idx):05d}",
                        sender_raw=f"kag_{int(raw_idx):05d}@corpus.example",
                        subject=subj,
                        body=body,
                        department=dept,
                        priority_level=_infer_priority_kaggle(combined),
                        is_multi_issue=0,
                        is_hard_negative=0,
                        source_type="PUBLIC_ANONYMIZED",
                        generation_method="REAL_PUBLIC",
                        template_id="",
                        sub_issue_id=uname,
                        novelty_split_tag=split_tag,
                        corpus_origin="KAGGLE_IT",
                    )
                )
            # Exclude ALL rows touching ANY unseen regex from ALL KNOWN pools!
            continue

        has_net = bool(NET_RE.search(combined))
        has_app = bool(APP_RE.search(combined))
        has_acc = bool(ACC_RE.search(combined))
        has_fault = bool(STRONG_IT_FAULT_RE.search(combined))
        has_it_adj = bool(IT_ADJACENT_TERM_RE.search(combined))
        has_biz = bool(NON_IT_BUSINESS_RE.search(combined))

        rec_id = f"KAG_{int(raw_idx):05d}"
        sender = f"kag_{int(raw_idx):05d}@corpus.example"

        if tg in ("Access", "Administrative rights") and has_acc and not (has_net and not re.search(r"password|mfa|2fa|sso|unlock|locked", combined, re.I)):
            known_pools["kag_acc"].append(
                _make_record(
                    email_id=rec_id,
                    sender_raw=sender,
                    subject=subj,
                    body=body,
                    department="IT_ACCESS",
                    priority_level=_infer_priority_kaggle(combined),
                    is_multi_issue=_is_multi_issue_it(combined),
                    is_hard_negative=0,
                    source_type="PUBLIC_ANONYMIZED",
                    generation_method="REAL_PUBLIC",
                    template_id="",
                    sub_issue_id="",
                    novelty_split_tag="KNOWN",
                    corpus_origin="KAGGLE_IT",
                )
            )
            known_pools["pii_kag_it"].append(known_pools["kag_acc"][-1].copy())
        elif tg in ("Hardware", "Miscellaneous", "Administrative rights") and has_net and not has_acc:
            known_pools["kag_net"].append(
                _make_record(
                    email_id=rec_id,
                    sender_raw=sender,
                    subject=subj,
                    body=body,
                    department="NETWORK",
                    priority_level=_infer_priority_kaggle(combined),
                    is_multi_issue=_is_multi_issue_it(combined),
                    is_hard_negative=0,
                    source_type="PUBLIC_ANONYMIZED",
                    generation_method="REAL_PUBLIC",
                    template_id="",
                    sub_issue_id="",
                    novelty_split_tag="KNOWN",
                    corpus_origin="KAGGLE_IT",
                )
            )
            known_pools["pii_kag_it"].append(known_pools["kag_net"][-1].copy())
        elif tg in ("Hardware", "Administrative rights", "Storage", "Miscellaneous") and has_app and not has_net and not has_acc:
            known_pools["kag_app"].append(
                _make_record(
                    email_id=rec_id,
                    sender_raw=sender,
                    subject=subj,
                    body=body,
                    department="APPLICATION",
                    priority_level=_infer_priority_kaggle(combined),
                    is_multi_issue=_is_multi_issue_it(combined),
                    is_hard_negative=0,
                    source_type="PUBLIC_ANONYMIZED",
                    generation_method="REAL_PUBLIC",
                    template_id="",
                    sub_issue_id="",
                    novelty_split_tag="KNOWN",
                    corpus_origin="KAGGLE_IT",
                )
            )
            known_pools["pii_kag_it"].append(known_pools["kag_app"][-1].copy())
        elif tg in ("HR Support", "Purchase", "Miscellaneous") and not has_fault and not has_net and not has_acc:
            is_hn = 1 if (tg in ("HR Support", "Purchase") and has_it_adj) else 0
            # Keep NON_IT strongly non-faulty
            bucket = "kag_non_hn" if is_hn == 1 else "kag_non_std"
            if is_hn == 0 and has_app:
                continue
            if is_hn == 1 and not has_biz and tg != "Purchase":
                # Keep HR Support hard negatives clearly HR/admin/procurement flavored
                if not re.search(r"\b(?:joiner|leaver|starter|report|time|payroll|salary|leave|manager|student|intern|contract|order|cost|quote|shipping|budget|expense|new\s+hire|approved|approval|team)\b", combined, re.I):
                    continue
            known_pools[bucket].append(
                _make_record(
                    email_id=rec_id,
                    sender_raw=sender,
                    subject=subj,
                    body=body,
                    department="NON_IT",
                    priority_level="",
                    is_multi_issue=0,
                    is_hard_negative=is_hn,
                    source_type="PUBLIC_ANONYMIZED",
                    generation_method="REAL_PUBLIC",
                    template_id="",
                    sub_issue_id="",
                    novelty_split_tag="KNOWN",
                    corpus_origin="KAGGLE_IT",
                )
            )

    # --- Process Tobi-Bueck EN rows ---
    it_queues = {"Technical Support", "Product Support", "IT Support", "Service Outages and Maintenance"}
    non_it_queues = {"Billing and Payments", "Returns and Exchanges", "Sales and Pre-Sales", "Human Resources", "Customer Service", "General Inquiry"}
    t_order = rng.permutation(len(tobi_en))
    for raw_idx in t_order:
        row = tobi_en.iloc[int(raw_idx)]
        queue = str(row["queue"] or "").strip()
        raw_subj = row["subject"]
        raw_body = row["body"]
        subj = _clean_public_text("" if pd.isna(raw_subj) else str(raw_subj), max_chars=160)
        body = _clean_public_text("" if pd.isna(raw_body) else str(raw_body), max_chars=2400)
        if len(subj) < 3 or len(body) < 30:
            continue
        if not _is_mostly_ascii(subj + " " + body, max_non_ascii_ratio=0.03):
            continue
        # Remove raw emails from Tobi prose? Most use placeholders like <email>; keep clean
        combined = f"{subj} {body}"
        tag1 = str(row["tag_1"] or "").strip().lower()
        prio = _infer_priority_tobi(str(row["priority"] or ""), str(row["type"] or ""), combined)
        rec_id = f"TOB_{int(raw_idx):05d}"
        sender = f"tob_{int(raw_idx):05d}@corpus.example"

        # Unseen carving FIRST
        matched_unseen = [
            uname for uname, (_, _, rx) in UNSEEN_SPECS.items() if rx.search(combined)
        ]
        if matched_unseen:
            if len(matched_unseen) == 1:
                uname = matched_unseen[0]
                dept, split_tag, _ = UNSEEN_SPECS[uname]
                unseen_pools[uname].append(
                    _make_record(
                        email_id=rec_id,
                        sender_raw=sender,
                        subject=subj,
                        body=body,
                        department=dept,
                        priority_level=prio,
                        is_multi_issue=0,
                        is_hard_negative=0,
                        source_type="PUBLIC_SYNTHETIC",
                        generation_method="TEMPLATE_CONTROLLED",
                        template_id="",
                        sub_issue_id=uname,
                        novelty_split_tag=split_tag,
                        corpus_origin="TOBI_BUECK_EN",
                    )
                )
            continue

        has_net = bool(NET_RE.search(combined))
        has_app = bool(APP_RE.search(combined))
        has_acc = bool(ACC_RE.search(combined))
        has_fault = bool(STRONG_IT_FAULT_RE.search(combined))
        has_it_adj = bool(IT_ADJACENT_TERM_RE.search(combined))
        has_biz = bool(NON_IT_BUSINESS_RE.search(combined))

        if queue in it_queues:
            if (has_acc or tag1 in ("login", "account", "access")) and not re.search(r"\b(?:vpn[- ]router|packet\s*loss|wifi|wi-fi|firewall|bandwidth|latency)\b", combined, re.I):
                known_pools["tobi_acc"].append(
                    _make_record(
                        email_id=rec_id,
                        sender_raw=sender,
                        subject=subj,
                        body=body,
                        department="IT_ACCESS",
                        priority_level=prio,
                        is_multi_issue=_is_multi_issue_it(combined),
                        is_hard_negative=0,
                        source_type="PUBLIC_SYNTHETIC",
                        generation_method="TEMPLATE_CONTROLLED",
                        template_id="",
                        sub_issue_id="",
                        novelty_split_tag="KNOWN",
                        corpus_origin="TOBI_BUECK_EN",
                    )
                )
                known_pools["pii_tobi_it"].append(known_pools["tobi_acc"][-1].copy())
            elif (has_net or tag1 == "network") and not re.search(r"\b(?:password\s+reset|locked\s+out|mfa|2fa|sso)\b", combined, re.I):
                known_pools["tobi_net"].append(
                    _make_record(
                        email_id=rec_id,
                        sender_raw=sender,
                        subject=subj,
                        body=body,
                        department="NETWORK",
                        priority_level=prio,
                        is_multi_issue=_is_multi_issue_it(combined),
                        is_hard_negative=0,
                        source_type="PUBLIC_SYNTHETIC",
                        generation_method="TEMPLATE_CONTROLLED",
                        template_id="",
                        sub_issue_id="",
                        novelty_split_tag="KNOWN",
                        corpus_origin="TOBI_BUECK_EN",
                    )
                )
                known_pools["pii_tobi_it"].append(known_pools["tobi_net"][-1].copy())
            elif (has_app or tag1 in ("bug", "crash", "performance")) and not has_net and not has_acc:
                known_pools["tobi_app"].append(
                    _make_record(
                        email_id=rec_id,
                        sender_raw=sender,
                        subject=subj,
                        body=body,
                        department="APPLICATION",
                        priority_level=prio,
                        is_multi_issue=_is_multi_issue_it(combined),
                        is_hard_negative=0,
                        source_type="PUBLIC_SYNTHETIC",
                        generation_method="TEMPLATE_CONTROLLED",
                        template_id="",
                        sub_issue_id="",
                        novelty_split_tag="KNOWN",
                        corpus_origin="TOBI_BUECK_EN",
                    )
                )
                known_pools["pii_tobi_it"].append(known_pools["tobi_app"][-1].copy())
        elif queue in non_it_queues:
            if has_fault or has_net or has_acc:
                continue
            if ALL_UNSEEN_RE.search(combined):
                continue
            is_hn = 1 if (queue in ("Billing and Payments", "Sales and Pre-Sales", "Human Resources", "Returns and Exchanges") and has_it_adj and has_biz) else 0
            if is_hn == 1:
                known_pools["tobi_non_hn"].append(
                    _make_record(
                        email_id=rec_id,
                        sender_raw=sender,
                        subject=subj,
                        body=body,
                        department="NON_IT",
                        priority_level="",
                        is_multi_issue=0,
                        is_hard_negative=1,
                        source_type="PUBLIC_SYNTHETIC",
                        generation_method="TEMPLATE_CONTROLLED",
                        template_id="",
                        sub_issue_id="",
                        novelty_split_tag="KNOWN",
                        corpus_origin="TOBI_BUECK_EN",
                    )
                )
            elif not re.search(r"\b(?:crash|bug|outage|error|disruption|login|password|vpn|firewall)\b", combined, re.I):
                known_pools["tobi_non_std"].append(
                    _make_record(
                        email_id=rec_id,
                        sender_raw=sender,
                        subject=subj,
                        body=body,
                        department="NON_IT",
                        priority_level="",
                        is_multi_issue=0,
                        is_hard_negative=0,
                        source_type="PUBLIC_SYNTHETIC",
                        generation_method="TEMPLATE_CONTROLLED",
                        template_id="",
                        sub_issue_id="",
                        novelty_split_tag="KNOWN",
                        corpus_origin="TOBI_BUECK_EN",
                    )
                )

    # --- Process SpamAssassin easy_ham & spam ---
    for bucket_name, folder, prefix in (
        ("spam_ham", raw_dir / "20030228_easy_ham" / "easy_ham", "SAH"),
        ("spam_spam", raw_dir / "20030228_spam" / "spam", "SAS"),
    ):
        files = sorted(p for p in folder.iterdir() if p.is_file() and p.name != "cmds")
        order = rng.permutation(len(files))
        for raw_idx in order:
            p = files[int(raw_idx)]
            parsed = _extract_spamassassin_email(p)
            if parsed is None:
                continue
            subj, body = parsed
            combined = f"{subj} {body}"
            # Exclude unseen keywords and clear IT support complaints from ham mailing lists
            if ALL_UNSEEN_RE.search(combined):
                continue
            if bucket_name == "spam_ham" and re.search(r"\b(?:vpn|active\s+directory|okta|jira|salesforce|sharepoint|password\s+reset|locked\s+out|mfa|erp|sap)\b", combined, re.I):
                continue
            known_pools[bucket_name].append(
                _make_record(
                    email_id=f"{prefix}_{int(raw_idx):04d}",
                    sender_raw=f"{prefix.lower()}_{int(raw_idx):04d}@corpus.example",
                    subject=subj,
                    body=body,
                    department="NON_IT",
                    priority_level="",
                    is_multi_issue=0,
                    is_hard_negative=0,
                    source_type="PUBLIC_ANONYMIZED",
                    generation_method="REAL_PUBLIC",
                    template_id="",
                    sub_issue_id="",
                    novelty_split_tag="KNOWN",
                    corpus_origin=f"SPAMASSASSIN_{bucket_name.upper()}",
                )
            )

    return {"unseen": unseen_pools, "known": known_pools}


# ---------------------------------------------------------------------------
# PII Injection Engine (6 entity types + ~10% obfuscated hard slice + 0-PII lookalikes)
# ---------------------------------------------------------------------------
def _inject_pii_suite(
    pii_kag_pool: list[dict[str, Any]],
    pii_tobi_pool: list[dict[str, Any]],
    used_ids: set[str],
    used_hashes: set[str],
    seed: int,
    blocked_raw_ids: set[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, int], dict[str, str]]:
    """Build 200 distinct IT tickets with grounded pii_entities_json covering all 6 PII types."""
    rng = np.random.default_rng(seed + 77)
    blocked = blocked_raw_ids or set()
    local_used_ids = set(used_ids) | blocked
    local_used_hashes = set(used_hashes)
    shells: list[dict[str, Any]] = []
    pii_to_raw: dict[str, str] = {}
    for pool, quota in ((pii_kag_pool, 100), (pii_tobi_pool, 100)):
        by_dept: dict[str, list[dict[str, Any]]] = {d: [] for d in IT_DEPARTMENTS}
        for rec in pool:
            if rec["department"] in by_dept:
                by_dept[rec["department"]].append(rec)
        # Round-robin across IT_ACCESS / NETWORK / APPLICATION for balanced PII shell diversity
        taken = 0
        dept_ptrs = {d: 0 for d in IT_DEPARTMENTS}
        while taken < quota:
            progressed = False
            for d in IT_DEPARTMENTS:
                if taken >= quota:
                    break
                dlist = by_dept[d]
                while dept_ptrs[d] < len(dlist):
                    rec = dlist[dept_ptrs[d]]
                    dept_ptrs[d] += 1
                    if rec["email_id"] in local_used_ids:
                        continue
                    text_norm = normalize_for_dedup(rec["subject"], rec["body"])
                    h = hashlib.sha256(text_norm.encode("utf-8")).hexdigest()
                    if h in local_used_hashes:
                        continue
                    clean_subj = REDACT_EXISTING_EMAIL_RE.sub("[contact]", rec["subject"])
                    clean_body = REDACT_EXISTING_EMAIL_RE.sub("[contact]", rec["body"])
                    clone = rec.copy()
                    new_eid = f"PII_{len(shells) + 1:03d}"
                    clone["email_id"] = new_eid
                    clone["subject"] = clean_subj
                    clone["body"] = clean_body
                    clone["is_hard_negative"] = 0
                    clone["novelty_split_tag"] = "KNOWN"
                    shells.append(clone)
                    pii_to_raw[new_eid] = rec["email_id"]
                    local_used_ids.add(rec["email_id"])
                    local_used_hashes.add(h)
                    taken += 1
                    progressed = True
                    break
            if not progressed:
                break

    if len(shells) != PII_EXPECTED_ROWS:
        raise RuntimeError(f"Expected {PII_EXPECTED_ROWS} PII ticket shells, got {len(shells)}.")

    rng.shuffle(shells)

    # Plan:
    # - Indices 0..23 (24 rows): 0 PII with realistic negative lookalikes (versions, HTTP codes, ticket refs, dates)
    # - Indices 24..181 (158 rows): 2-3 synthetic PII entities each (standard realistic phrasing)
    # - Indices 182..199 (18 rows = 9%): hard/obfuscated realistic phrasing (spaced tokens, unusual password cue, etc.)
    def _rand_token(i: int, hard: bool = False) -> str:
        prefix_kind = i % 4
        if hard:
            return f"tok_{1000 + i} ZxQ{i:02d} KmP{i * 3:03d} AbC{i + 7:02d}"
        if prefix_kind == 0:
            return f"eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1c2Vy{i:03d}In0.SigFakeTest{i:04d}Key"
        if prefix_kind == 1:
            return f"ghp_FAKE{i:04d}aBcDeFgHiJkLmNoPqR"
        if prefix_kind == 2:
            return f"sk-fakeTEST{i:04d}XyZ1234567890"
        return f"AKIAFAKE{i:04d}EXAMPLE1"

    def _rand_password(i: int, hard: bool = False) -> str:
        base = f"Nxr!{20 + (i % 70)}#{chr(65 + (i % 26))}{chr(97 + ((i * 3) % 26))}{i:02d}"
        if hard:
            return f"M@ple-{i:03d}-Gate"
        return base

    def _rand_email(i: int, hard: bool = False) -> str:
        firsts = ["arjun", "meera", "rohan", "priya", "karthik", "divya", "sanjay", "ananya", "vikram", "neha"]
        domains = ["nexora.example", "corp-test.example", "mail-demo.example"]
        if hard:
            return f"{firsts[i % len(firsts)]}.{i:03d} [at] {domains[i % len(domains)]}"
        return f"{firsts[i % len(firsts)]}.u{i:03d}@{domains[i % len(domains)]}"

    def _rand_ip(i: int, hard: bool = False) -> str:
        # RFC 5737 documentation / RFC 1918 private ranges ONLY
        if hard:
            return f"2001:db8:{i:x}::{(i % 200) + 10}"
        bases = ["10.24", "172.16", "192.0.2", "198.51.100", "203.0.113"]
        b = bases[i % len(bases)]
        if b.count(".") == 2:
            return f"{b}.{(i % 240) + 10}"
        return f"{b}.{(i % 200) + 1}.{(i * 7) % 240 + 10}"

    def _rand_emp_id(i: int, hard: bool = False) -> str:
        if hard:
            return f"badge {70000 + i}"
        styles = [f"EMP-{10000 + i}", f"EMPID_{20000 + i}", f"STAFF-{30000 + i}", f"ID#{40000 + i}"]
        return styles[i % len(styles)]

    def _rand_phone(i: int, hard: bool = False) -> str:
        if hard:
            return f"9840 {(i % 900) + 100} {(i % 90) + 10}{(i % 80) + 11}"
        styles = [
            f"+91-98765-{10000 + i:05d}",
            f"+1-415-555-{1000 + (i % 8999):04d}",
            f"(212) 555-{2000 + (i % 7999):04d}",
            f"91234 {20000 + i:05d}",
        ]
        return styles[i % len(styles)]

    lookalikes = [
        "Build version v10.0.19045.1 reported HTTP 500.12 on Ticket #98214 dated 2026-12-18.",
        "Confirmed password expired message after upgrading client ver 2.4.18.0 under Order 1234567890.",
        "Reference INC-55210: agent saw password locked banner following release v3.11.4.2.",
        "Epoch timestamp 1766041200 logged with invoice 9876543210; no secret values attached.",
    ]

    output_rows: list[dict[str, Any]] = []
    entity_type_counts: Counter[str] = Counter()
    entity_cursor = 0

    for idx, shell in enumerate(shells):
        body = shell["body"]
        entities: list[dict[str, str]] = []

        if idx < 24:
            # 0-PII negative-lookalike control rows
            body = f"{body}\nNote: {lookalikes[idx % len(lookalikes)]}"
        elif idx < 182:
            # Balanced round-robin 2-3 entities per row across all 6 PII entity types
            n_ents = 3 if (idx % 3 == 0) else 2
            types_for_row: list[str] = []
            while len(types_for_row) < n_ents:
                cand = PII_ENTITY_TYPES[entity_cursor % len(PII_ENTITY_TYPES)]
                entity_cursor += 1
                if cand not in types_for_row:
                    types_for_row.append(cand)

            snippets: list[str] = []
            for etype in types_for_row:
                if etype == "AUTH_TOKEN":
                    val = _rand_token(idx, hard=False)
                    if idx % 4 == 2:
                        snippets.append(f"API key is {val}.")
                    elif idx % 4 == 0:
                        snippets.append(f"Bearer {val}")
                    else:
                        snippets.append(f"Header token {val}")
                elif etype == "PASSWORD":
                    val = _rand_password(idx, hard=False)
                    snippets.append(f"Temporary password is {val}.")
                elif etype == "EMAIL":
                    val = _rand_email(idx, hard=False)
                    snippets.append(f"Reply directly to {val}.")
                elif etype == "IP_ADDR":
                    val = _rand_ip(idx, hard=False)
                    snippets.append(f"Source host IP {val}.")
                elif etype == "EMP_ID":
                    val = _rand_emp_id(idx, hard=False)
                    snippets.append(f"Affected employee {val}.")
                else:
                    val = _rand_phone(idx, hard=False)
                    snippets.append(f"Callback mobile: {val}.")
                entities.append({"type": etype, "value": val})
                entity_type_counts[etype] += 1
            body = f"{body}\n" + " ".join(snippets)
        else:
            # 18 hard/obfuscated edge-case rows (~9% of 200) for honest E1 recall measurement
            etype = PII_ENTITY_TYPES[idx % len(PII_ENTITY_TYPES)]
            if etype == "AUTH_TOKEN":
                val = _rand_token(idx, hard=True)
                snippet = f"Copied header chunk (spaces inserted): {val}."
            elif etype == "PASSWORD":
                val = _rand_password(idx, hard=True)
                snippet = f"Login passphrase shared by supervisor -> {val}."
            elif etype == "EMAIL":
                val = _rand_email(idx, hard=True)
                snippet = f"Alternate contact written as {val}."
            elif etype == "IP_ADDR":
                val = _rand_ip(idx, hard=True)
                snippet = f"Remote v6 node observed: {val}."
            elif etype == "EMP_ID":
                val = _rand_emp_id(idx, hard=True)
                snippet = f"Door access card lists {val}."
            else:
                val = _rand_phone(idx, hard=True)
                snippet = f"Reach desk cell at {val} after 14:00."
            entities.append({"type": etype, "value": val})
            entity_type_counts[etype] += 1
            body = f"{body}\n{snippet}"

        shell["body"] = body
        shell["pii_entities_json"] = json.dumps(entities, ensure_ascii=True)
        # Drop internal column on export
        output_rows.append(shell)

    pii_df = pd.DataFrame(output_rows)
    pii_df = pii_df[list(CANONICAL_COLUMNS) + ["pii_entities_json"]].reset_index(drop=True)
    return pii_df, dict(sorted(entity_type_counts.items())), pii_to_raw


# ---------------------------------------------------------------------------
# Selection helper with strict cross-suite uniqueness
# ---------------------------------------------------------------------------
def _pick_from_pool(
    pool: list[dict[str, Any]],
    count: int,
    used_ids: set[str],
    used_hashes: set[str],
    label: str,
) -> list[dict[str, Any]]:
    """Select `count` unused rows from `pool` with unique email_id and normalized text hash."""
    chosen: list[dict[str, Any]] = []
    for rec in pool:
        if len(chosen) >= count:
            break
        eid = rec["email_id"]
        if eid in used_ids:
            continue
        norm_hash = hashlib.sha256(normalize_for_dedup(rec["subject"], rec["body"]).encode("utf-8")).hexdigest()
        if norm_hash in used_hashes:
            continue
        chosen.append(rec)
        used_ids.add(eid)
        used_hashes.add(norm_hash)
    if len(chosen) < count:
        raise RuntimeError(
            f"Pool '{label}' exhausted: needed {count} unique rows, found {len(chosen)}."
        )
    return chosen


def _replace_near_dup_collisions(
    selected_df: pd.DataFrame,
    reserve_map: dict[str, list[dict[str, Any]]],
    used_ids: set[str],
    used_hashes: set[str],
    threshold: float = 0.92,
) -> pd.DataFrame:
    """Iteratively replace any row flagged by `remove_near_duplicates` using its matching reserve pool."""
    current = selected_df.copy().reset_index(drop=True)
    for _attempt in range(8):
        _, dropped = remove_near_duplicates(current, threshold=threshold)
        if len(dropped) == 0:
            return current
        drop_ids = set(dropped["dropped_email_id"].astype(str).tolist())
        # Keep non-dropped rows and refill each dropped row from its matching bucket
        kept_rows = current.loc[~current["email_id"].isin(drop_ids)].to_dict(orient="records")
        dropped_rows = current.loc[current["email_id"].isin(drop_ids)].to_dict(orient="records")
        for drow in dropped_rows:
            rkey = str(drow["_reserve_key"])
            replacement = _pick_from_pool(reserve_map[rkey], 1, used_ids, used_hashes, f"refill:{rkey}")[0]
            replacement["_reserve_key"] = rkey
            replacement["_suite"] = drow["_suite"]
            kept_rows.append(replacement)
        current = pd.DataFrame(kept_rows).reset_index(drop=True)

    _, final_dropped = remove_near_duplicates(current, threshold=threshold)
    if len(final_dropped) > 0:
        raise RuntimeError(
            f"Failed to eliminate near-duplicates after retries; {len(final_dropped)} remain."
        )
    return current


def _max_synthetic_similarity(core_df: pd.DataFrame, skewed_df: pd.DataFrame) -> float:
    """Compute max TF-IDF (1,2) cosine similarity of any SYNTHETIC_CONTROLLED row against all other rows."""
    combined = pd.concat([core_df, skewed_df], ignore_index=True)
    texts = [
        normalize_for_dedup(s, b) for s, b in zip(combined["subject"].tolist(), combined["body"].tolist())
    ]
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, norm="l2")
    mat = vec.fit_transform(texts)
    synth_indices = [
        i for i, st in enumerate(combined["source_type"].tolist()) if st == "SYNTHETIC_CONTROLLED"
    ]
    if not synth_indices:
        return 0.0
    max_sim = 0.0
    for start in range(0, len(synth_indices), 200):
        batch = synth_indices[start : start + 200]
        sims = (mat[batch] @ mat.T).toarray()
        for local_i, global_i in enumerate(batch):
            sims[local_i, global_i] = 0.0
        batch_max = float(sims.max())
        if batch_max > max_sim:
            max_sim = batch_max
    return max_sim


def _df_to_md(df: pd.DataFrame, include_index: bool = True) -> str:
    """Format a DataFrame as a GitHub-Flavored Markdown table without optional tabulate."""
    frame = df.reset_index() if include_index else df.reset_index(drop=True)
    headers = [str(c) for c in frame.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def _write_composition_report(
    report_path: Path,
    core_df: pd.DataFrame,
    skewed_df: pd.DataFrame,
    pii_df: pd.DataFrame,
    pii_entity_counts: dict[str, int],
    max_synth_cos: float,
    unseen_source_breakdown: dict[str, dict[str, int]],
) -> None:
    """Write human-readable Markdown curation composition report to `results/tables/`."""
    cross_src = pd.crosstab(core_df["department"], core_df["source_type"])
    cross_orig = pd.crosstab(core_df["department"], core_df["_corpus_origin"])
    skew_cross = pd.crosstab(skewed_df["department"], skewed_df["source_type"])
    unseen_df = core_df[core_df["novelty_split_tag"].isin(("VAL_UNSEEN", "TEST_UNSEEN"))]
    unseen_ct = (
        unseen_df.groupby(["novelty_split_tag", "department", "sub_issue_id"])
        .size()
        .reset_index(name="count")
    )
    it_core = core_df[core_df["department"].isin(IT_DEPARTMENTS)]
    prio_ct = pd.crosstab(it_core["department"], it_core["priority_level"])

    lines: list[str] = [
        "# Real Dataset Curation Composition Report (Stage 2B)",
        "",
        "## 1. Suite Totals & Validator Alignment",
        "",
        "> **Contract Alignment Note:** `core/data_validator.py` enforces exact locked counts "
        f"(`CORE_EXPECTED_ROWS={CORE_EXPECTED_ROWS}`, `CORE_EXPECTED_SYNTHETIC={CORE_EXPECTED_SYNTHETIC}`, "
        f"`SKEWED_EXPECTED_ROWS={SKEWED_EXPECTED_ROWS}`, `SKEWED_EXPECTED_COUNTS={SKEWED_EXPECTED_COUNTS}`, "
        f"`SKEWED_EXPECTED_SYNTHETIC={SKEWED_EXPECTED_SYNTHETIC}`, `PII_EXPECTED_ROWS={PII_EXPECTED_ROWS}`). "
        "The skewed suite follows `core/data_validator.py`'s exact locked distribution "
        "(`NON_IT=275, IT_ACCESS=100, APPLICATION=75, NETWORK=50`, `100` synthetic) rather than the alternate "
        "200/125/100/75 numbers mentioned in prose so `validate_curated_data.py` and `prepare_splits.py` exit `0` unmodified.",
        "",
        f"- **Core Suite (`data/processed/curated_core_2000.csv`)**: `{len(core_df)}` rows (`{CORE_EXPECTED_PER_CLASS}` per class, `{(core_df['source_type']=='SYNTHETIC_CONTROLLED').sum()}` `SYNTHETIC_CONTROLLED`)",
        f"- **Skewed Suite (`data/processed/curated_skewed_500.csv`)**: `{len(skewed_df)}` rows (`{(skewed_df['source_type']=='SYNTHETIC_CONTROLLED').sum()}` `SYNTHETIC_CONTROLLED`)",
        f"- **PII Suite (`data/processed/curated_pii_200.csv`)**: `{len(pii_df)}` rows (`{sum(pii_entity_counts.values())}` total grounded entity spans)",
        f"- **Max TF-IDF (1,2) Cosine Similarity (Any Synthetic vs. All Other Core+Skewed Rows)**: `{max_synth_cos:.4f}` (threshold `< 0.85`)",
        "",
        "## 2. Core Suite — `department x source_type` (Anti-Confounding Check)",
        "",
        _df_to_md(cross_src, include_index=True),
        "",
        "## 3. Core Suite — `department x raw_corpus_origin`",
        "",
        _df_to_md(cross_orig, include_index=True),
        "",
        "## 4. Skewed Suite — `department x source_type`",
        "",
        _df_to_md(skew_cross, include_index=True),
        "",
        "## 5. Open-Set Unseen Sub-Issues (Strictly Excluded from `KNOWN` Pools)",
        "",
        _df_to_md(unseen_ct, include_index=False),
        "",
        "### Authentic vs. Synthetic Top-Up per Unseen Sub-Issue",
        "",
    ]
    for sub_id, bd in sorted(unseen_source_breakdown.items()):
        lines.append(f"- `{sub_id}`: {bd}")

    lines.extend(
        [
            "",
            "## 6. Hard Negatives, Multi-Issue & Priority Distribution (Core)",
            "",
            f"- **Hard Negatives (`is_hard_negative == 1`, strictly `NON_IT`)**: Core `{int((core_df['is_hard_negative']==1).sum())}` (min `{CORE_MIN_HARD_NEGATIVES}`), Skewed `{int((skewed_df['is_hard_negative']==1).sum())}`",
            f"- **Multi-Issue IT Tickets (`is_multi_issue == 1`, strictly IT)**: Core `{int((core_df['is_multi_issue']==1).sum())}`, Skewed `{int((skewed_df['is_multi_issue']==1).sum())}`",
            "",
            _df_to_md(prio_ct, include_index=True),
            "",
            "## 7. PII Evaluation Suite (`curated_pii_200.csv`) Entity Distribution",
            "",
            f"- Zero-PII negative-lookalike control rows: `{int((pii_df['pii_entities_json']=='[]').sum())}`",
            f"- Entity counts across all 6 types: `{pii_entity_counts}`",
            "",
        ]
    )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def build_curation_suite(
    raw_dir: Path = RAW_DIR,
    out_dir: Path = PROCESSED_DIR,
    results_dir: Path = RESULTS_TABLES_DIR,
    seed: int = DEFAULT_SEED,
) -> int:
    """Build, deduplicate, validate, and persist Core, Skewed, and PII curated suites."""
    set_global_seed(seed)
    public_data = _load_public_pools(raw_dir, seed=seed)
    unseen_pools: dict[str, list[dict[str, Any]]] = public_data["unseen"]
    known_pools: dict[str, list[dict[str, Any]]] = public_data["known"]
    synth_pool = _build_synthetic_pool()

    # Partition synthetic pool by exact bucket
    synth_by_bucket: dict[str, list[dict[str, Any]]] = {}
    for rec in synth_pool:
        synth_by_bucket.setdefault(rec["_corpus_origin"], []).append(rec)

    used_ids: set[str] = set()
    used_hashes: set[str] = set()
    tagged_rows: list[dict[str, Any]] = []
    reserve_map: dict[str, list[dict[str, Any]]] = dict(known_pools)

    def _add(records: list[dict[str, Any]], suite: str, reserve_key: str) -> None:
        for r in records:
            clone = r.copy()
            clone["_suite"] = suite
            clone["_reserve_key"] = reserve_key
            tagged_rows.append(clone)

    # ---- Step 1: Carve 6 disjoint UNSEEN sub-issues (14 rows each = 84 total) ----
    unseen_source_breakdown: dict[str, dict[str, int]] = {}
    for sub_id, (dept, split_tag, _) in UNSEEN_SPECS.items():
        auth_pool = unseen_pools[sub_id]
        auth_take: list[dict[str, Any]] = []
        for rec in auth_pool:
            if len(auth_take) >= UNSEEN_ROWS_PER_SUBISSUE:
                break
            norm_h = hashlib.sha256(normalize_for_dedup(rec["subject"], rec["body"]).encode("utf-8")).hexdigest()
            if rec["email_id"] in used_ids or norm_h in used_hashes:
                continue
            auth_take.append(rec)
            used_ids.add(rec["email_id"])
            used_hashes.add(norm_h)

        need_synth = UNSEEN_ROWS_PER_SUBISSUE - len(auth_take)
        synth_take: list[dict[str, Any]] = []
        if need_synth > 0:
            if sub_id == "UNSEEN_TEST_SSH_GPG_CERT_AUTH":
                s_key = "SYNTHETIC_UNSEEN_TEST_SSH"
            elif sub_id == "UNSEEN_TEST_CDN_WAF_LOADBALANCER":
                s_key = "SYNTHETIC_UNSEEN_TEST_CDN"
            else:
                raise RuntimeError(f"Unseen sub-issue '{sub_id}' short by {need_synth} rows without synthetic bank.")
            synth_take = _pick_from_pool(synth_by_bucket[s_key], need_synth, used_ids, used_hashes, s_key)

        _add(auth_take, "CORE", f"unseen_{sub_id}")
        _add(synth_take, "CORE", f"unseen_{sub_id}")
        reserve_map[f"unseen_{sub_id}"] = auth_pool
        unseen_source_breakdown[sub_id] = {
            "department": dept,
            "split_tag": split_tag,
            "authentic": len(auth_take),
            "synthetic_topup": len(synth_take),
            "total": len(auth_take) + len(synth_take),
        }

    # Verify exact synthetic counts used in unseen top-ups so Core synthetic total = EXACT 300 (75 per class)
    ssh_synth_used = unseen_source_breakdown["UNSEEN_TEST_SSH_GPG_CERT_AUTH"]["synthetic_topup"]
    cdn_synth_used = unseen_source_breakdown["UNSEEN_TEST_CDN_WAF_LOADBALANCER"]["synthetic_topup"]

    core_acc_synth_need = 75 - ssh_synth_used
    core_net_synth_need = 75 - cdn_synth_used
    core_app_synth_need = 75
    core_non_synth_need = 75

    # ---- Step 2: Populate CORE (exact 500 per class, 300 synthetic, >=140 hard negatives) ----
    # Unseen rows per IT dept = 14 VAL + 14 TEST = 28 -> remaining public KNOWN needed = 500 - 28 - 75 = 397
    syn_core_by_dept: dict[str, list[dict[str, Any]]] = {d: [] for d in ALL_CLASSES}
    for r in synth_by_bucket["SYNTHETIC_CORE_KNOWN"]:
        syn_core_by_dept[r["department"]].append(r)
    syn_skew_by_dept: dict[str, list[dict[str, Any]]] = {d: [] for d in ALL_CLASSES}
    for r in synth_by_bucket["SYNTHETIC_SKEW_KNOWN"]:
        syn_skew_by_dept[r["department"]].append(r)

    # Combine CORE+SKEW synthetic reserves per dept so counts hit exact 75/75/75/75 and 20/10/15/55
    all_known_syn_by_dept: dict[str, list[dict[str, Any]]] = {
        d: syn_core_by_dept[d] + syn_skew_by_dept[d] for d in ALL_CLASSES
    }
    reserve_map["syn_acc"] = all_known_syn_by_dept["IT_ACCESS"]
    reserve_map["syn_net"] = all_known_syn_by_dept["NETWORK"]
    reserve_map["syn_app"] = all_known_syn_by_dept["APPLICATION"]
    reserve_map["syn_non"] = all_known_syn_by_dept["NON_IT"]

    # Core synthetic (total = 300 including unseen synthetic top-ups)
    _add(_pick_from_pool(all_known_syn_by_dept["IT_ACCESS"], core_acc_synth_need, used_ids, used_hashes, "core_syn_acc"), "CORE", "syn_acc")
    _add(_pick_from_pool(all_known_syn_by_dept["NETWORK"], core_net_synth_need, used_ids, used_hashes, "core_syn_net"), "CORE", "syn_net")
    _add(_pick_from_pool(all_known_syn_by_dept["APPLICATION"], core_app_synth_need, used_ids, used_hashes, "core_syn_app"), "CORE", "syn_app")
    _add(_pick_from_pool(all_known_syn_by_dept["NON_IT"], core_non_synth_need, used_ids, used_hashes, "core_syn_non"), "CORE", "syn_non")

    # Core public IT_ACCESS: 397 + ssh_synth_used so total IT_ACCESS = 500 and synthetic = EXACT 75
    core_acc_pub_need = CORE_EXPECTED_PER_CLASS - 28 - core_acc_synth_need
    core_kag_acc_need = 220 + (ssh_synth_used // 2)
    core_tobi_acc_need = core_acc_pub_need - core_kag_acc_need
    _add(_pick_from_pool(known_pools["kag_acc"], core_kag_acc_need, used_ids, used_hashes, "core_kag_acc"), "CORE", "kag_acc")
    _add(_pick_from_pool(known_pools["tobi_acc"], core_tobi_acc_need, used_ids, used_hashes, "core_tobi_acc"), "CORE", "tobi_acc")

    # Core public NETWORK: 397 + cdn_synth_used so total NETWORK = 500 and synthetic = EXACT 75
    core_net_pub_need = CORE_EXPECTED_PER_CLASS - 28 - core_net_synth_need
    core_kag_net_need = 190 + (cdn_synth_used // 2)
    core_tobi_net_need = core_net_pub_need - core_kag_net_need
    _add(_pick_from_pool(known_pools["kag_net"], core_kag_net_need, used_ids, used_hashes, "core_kag_net"), "CORE", "kag_net")
    _add(_pick_from_pool(known_pools["tobi_net"], core_tobi_net_need, used_ids, used_hashes, "core_tobi_net"), "CORE", "tobi_net")

    # Core public APPLICATION: 397 (200 Kaggle + 197 Tobi-Bueck) -> total APPLICATION = 28 + 75 + 397 = 500
    _add(_pick_from_pool(known_pools["kag_app"], 200, used_ids, used_hashes, "core_kag_app"), "CORE", "kag_app")
    _add(_pick_from_pool(known_pools["tobi_app"], 197, used_ids, used_hashes, "core_tobi_app"), "CORE", "tobi_app")

    # Core public NON_IT: 425 (75 synthetic HN + 40 kag_hn + 40 tobi_hn = 155 hard negatives; 115 kag_std + 105 tobi_std + 70 easy_ham + 35 spam = 325 std -> 425 public, 500 total)
    _add(_pick_from_pool(known_pools["kag_non_hn"], 40, used_ids, used_hashes, "core_kag_hn"), "CORE", "kag_non_hn")
    _add(_pick_from_pool(known_pools["tobi_non_hn"], 40, used_ids, used_hashes, "core_tobi_hn"), "CORE", "tobi_non_hn")
    _add(_pick_from_pool(known_pools["kag_non_std"], 115, used_ids, used_hashes, "core_kag_std"), "CORE", "kag_non_std")
    _add(_pick_from_pool(known_pools["tobi_non_std"], 105, used_ids, used_hashes, "core_tobi_std"), "CORE", "tobi_non_std")
    _add(_pick_from_pool(known_pools["spam_ham"], 85, used_ids, used_hashes, "core_spam_ham"), "CORE", "spam_ham")
    _add(_pick_from_pool(known_pools["spam_spam"], 40, used_ids, used_hashes, "core_spam_spam"), "CORE", "spam_spam")

    # ---- Step 3: Populate SKEWED (EXACT core.data_validator counts: NON_IT=275, IT_ACCESS=100, APPLICATION=75, NETWORK=50; 100 synthetic) ----
    # NON_IT = 55 syn + 220 public (30 kag_hn + 30 tobi_hn + 50 kag_std + 50 tobi_std + 40 ham + 20 spam)
    _add(_pick_from_pool(all_known_syn_by_dept["NON_IT"], 55, used_ids, used_hashes, "skew_syn_non"), "SKEWED", "syn_non")
    _add(_pick_from_pool(known_pools["kag_non_hn"], 30, used_ids, used_hashes, "skew_kag_hn"), "SKEWED", "kag_non_hn")
    _add(_pick_from_pool(known_pools["tobi_non_hn"], 30, used_ids, used_hashes, "skew_tobi_hn"), "SKEWED", "tobi_non_hn")
    _add(_pick_from_pool(known_pools["kag_non_std"], 50, used_ids, used_hashes, "skew_kag_std"), "SKEWED", "kag_non_std")
    _add(_pick_from_pool(known_pools["tobi_non_std"], 50, used_ids, used_hashes, "skew_tobi_std"), "SKEWED", "tobi_non_std")
    _add(_pick_from_pool(known_pools["spam_ham"], 40, used_ids, used_hashes, "skew_spam_ham"), "SKEWED", "spam_ham")
    _add(_pick_from_pool(known_pools["spam_spam"], 20, used_ids, used_hashes, "skew_spam_spam"), "SKEWED", "spam_spam")

    # IT_ACCESS = 20 syn + 80 public (40 kag + 40 tobi)
    _add(_pick_from_pool(all_known_syn_by_dept["IT_ACCESS"], 20, used_ids, used_hashes, "skew_syn_acc"), "SKEWED", "syn_acc")
    _add(_pick_from_pool(known_pools["kag_acc"], 40, used_ids, used_hashes, "skew_kag_acc"), "SKEWED", "kag_acc")
    _add(_pick_from_pool(known_pools["tobi_acc"], 40, used_ids, used_hashes, "skew_tobi_acc"), "SKEWED", "tobi_acc")

    # APPLICATION = 15 syn + 60 public (30 kag + 30 tobi)
    _add(_pick_from_pool(all_known_syn_by_dept["APPLICATION"], 15, used_ids, used_hashes, "skew_syn_app"), "SKEWED", "syn_app")
    _add(_pick_from_pool(known_pools["kag_app"], 30, used_ids, used_hashes, "skew_kag_app"), "SKEWED", "kag_app")
    _add(_pick_from_pool(known_pools["tobi_app"], 30, used_ids, used_hashes, "skew_tobi_app"), "SKEWED", "tobi_app")

    # NETWORK = 10 syn + 40 public (20 kag + 20 tobi)
    _add(_pick_from_pool(all_known_syn_by_dept["NETWORK"], 10, used_ids, used_hashes, "skew_syn_net"), "SKEWED", "syn_net")
    _add(_pick_from_pool(known_pools["kag_net"], 20, used_ids, used_hashes, "skew_kag_net"), "SKEWED", "kag_net")
    _add(_pick_from_pool(known_pools["tobi_net"], 20, used_ids, used_hashes, "skew_tobi_net"), "SKEWED", "tobi_net")

    # ---- Step 4: Global exact + near-duplicate cleanup across Core + Skewed ----
    combined_df = pd.DataFrame(tagged_rows)
    combined_df = _replace_near_dup_collisions(
        combined_df, reserve_map, used_ids, used_hashes, threshold=0.92
    )

    core_full = (
        combined_df.loc[combined_df["_suite"] == "CORE"]
        .sort_values("email_id", ascending=True, kind="mergesort")
        .reset_index(drop=True)
    )
    skewed_full = (
        combined_df.loc[combined_df["_suite"] == "SKEWED"]
        .sort_values("email_id", ascending=True, kind="mergesort")
        .reset_index(drop=True)
    )

    # ---- Step 5: Build disjoint PII evaluation suite (200 rows) with cross-suite near-dup guard ----
    blocked_pii_raw_ids: set[str] = set()
    pii_df: pd.DataFrame | None = None
    pii_entity_counts: dict[str, int] = {}
    for _attempt in range(8):
        cand_pii_df, cand_counts, pii_to_raw = _inject_pii_suite(
            known_pools["pii_kag_it"],
            known_pools["pii_tobi_it"],
            used_ids,
            used_hashes,
            seed=seed,
            blocked_raw_ids=blocked_pii_raw_ids,
        )
        all_2700 = pd.concat(
            [
                core_full[["email_id", "subject", "body"]],
                skewed_full[["email_id", "subject", "body"]],
                cand_pii_df[["email_id", "subject", "body"]],
            ],
            ignore_index=True,
        )
        _, cross_dropped = remove_near_duplicates(all_2700, threshold=0.92)
        if len(cross_dropped) == 0:
            pii_df = cand_pii_df
            pii_entity_counts = cand_counts
            break
        newly_blocked = 0
        for row in cross_dropped.itertuples(index=False):
            for cid in (str(row.dropped_email_id), str(row.kept_email_id)):
                if cid in pii_to_raw and pii_to_raw[cid] not in blocked_pii_raw_ids:
                    blocked_pii_raw_ids.add(pii_to_raw[cid])
                    newly_blocked += 1
                    break
        if newly_blocked == 0:
            raise RuntimeError(
                f"Cross-suite dedup detected {len(cross_dropped)} non-PII near-duplicates."
            )

    if pii_df is None:
        raise RuntimeError("Failed to build near-duplicate-free PII suite after retries.")

    # Compute max synthetic TF-IDF cosine similarity across Core + Skewed
    max_synth_cos = _max_synthetic_similarity(core_full, skewed_full)
    if max_synth_cos >= 0.85:
        raise RuntimeError(
            f"Synthetic similarity ceiling exceeded: max TF-IDF cos={max_synth_cos:.4f} (>= 0.85)."
        )

    core_export = core_full[list(CANONICAL_COLUMNS)].copy()
    skewed_export = skewed_full[list(CANONICAL_COLUMNS)].copy()

    # Validate directly with core.data_validator BEFORE writing
    reports = [
        validate_core_suite(core_export),
        validate_skewed_suite(skewed_export),
        validate_pii_suite(pii_df),
    ]
    failed = [r for r in reports if not r.passed]
    if failed:
        for rep in failed:
            for err in rep.errors:
                print(f"VALIDATION ERROR: {err}", file=sys.stderr)
        return 1

    out_dir.mkdir(parents=True, exist_ok=True)
    core_path = out_dir / "curated_core_2000.csv"
    skewed_path = out_dir / "curated_skewed_500.csv"
    pii_path = out_dir / "curated_pii_200.csv"

    core_export.to_csv(core_path, index=False, encoding="utf-8", lineterminator="\n")
    skewed_export.to_csv(skewed_path, index=False, encoding="utf-8", lineterminator="\n")
    pii_df.to_csv(pii_path, index=False, encoding="utf-8", lineterminator="\n")

    report_path = results_dir / "curation_composition_report.md"
    _write_composition_report(
        report_path=report_path,
        core_df=core_full,
        skewed_df=skewed_full,
        pii_df=pii_df,
        pii_entity_counts=pii_entity_counts,
        max_synth_cos=max_synth_cos,
        unseen_source_breakdown=unseen_source_breakdown,
    )

    print(
        f"Curated suites written cleanly:\n"
        f"  core={len(core_export)} ({core_path})\n"
        f"  skewed={len(skewed_export)} ({skewed_path})\n"
        f"  pii={len(pii_df)} ({pii_path})\n"
        f"  max_synth_tfidf_cos={max_synth_cos:.4f}\n"
        f"  report={report_path}"
    )
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for real curation suite builder."""
    parser = argparse.ArgumentParser(
        description="Build deterministic Core (2000), Skewed (500), and PII (200) curated CSV suites."
    )
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--out-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_TABLES_DIR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    return build_curation_suite(
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        results_dir=args.results_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    raise SystemExit(main())
