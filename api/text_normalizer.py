"""Complaint Pulse v3.9.5 — 6-Layer Cognitive Noisy-Text Normalizer (Pure Python Stdlib, < 2ms).

Deterministic, domain-scoped, zero-dependency pre-routing NLP normalizer:
  Layer 0 — Protected-Span Masking, Isolated Double-Stutter Dedupe & Gibberish Pre-Guard
  Layer 1 — Targeted Expressive Elongation Recovery + Corporate Shorthand Expander
  Layer 2 — Broken-Word Bigram Merger & Glued-Compound Word Splitter
  Layer 3 — Consonant-Skeleton (SMS Vowel-Drop) Recovery
  Layer 4 — QWERTY Keyboard-Proximity Weighted Damerau-Levenshtein (OSA)
  Layer 5 — Domain-Scoped Phonetic Matcher
  Layer 6 — Context-Aware Homophone Disambiguation

STRICT INVARIANT: Operates strictly as a read-only view for NLP routing and dual-check
security screening. NEVER mutates stored employee subject/body text.
"""

from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
from typing import Any

# =============================================================================
# PUBLIC DATACLASSES
# =============================================================================


@dataclass(frozen=True)
class TokenCorrection:
    raw: str
    fixed: str
    layer: str  # "elongation" | "shorthand" | "compound" | "skeleton" | "qwerty" | "phonetic" | "context"
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw": self.raw,
            "fixed": self.fixed,
            "layer": self.layer,
            "confidence": round(float(self.confidence), 4),
            # Backward-compatible keys for v3.6.1 / v3.7 consumers
            "from": self.raw,
            "to": self.fixed,
            "rule": self.layer,
        }


@dataclass(frozen=True)
class NormalizationResult:
    raw_text: str
    normalized_text: str
    corrections: list[TokenCorrection]
    layers_triggered: list[str]
    skipped_noise_tokens: list[str]
    latency_ms: float


# =============================================================================
# DOMAIN-ONLY LEXICON & EVERYDAY EXCLUSION INDEX (BUILT ONCE AT IMPORT)
# =============================================================================

_CURATED_DOMAIN_WORDS: tuple[str, ...] = (
    # IT Access
    "password", "account", "login", "signin", "logout", "locked", "unlock", "reset",
    "access", "permission", "permissions", "credentials", "credential", "username",
    "profile", "active", "directory", "onboarding", "role", "portal", "authenticator",
    "authenticate", "authentication", "verification", "expired", "blocked", "denied",
    "disabled", "token", "license", "mailbox", "outlook", "email", "okta", "entra",
    "passcode", "bitlocker", "reactivate", "provisioning", "shared", "domain",
    # Network
    "network", "wifi", "wireless", "internet", "ethernet", "router", "switch",
    "bandwidth", "latency", "packet", "disconnect", "disconnected", "disconnecting",
    "offline", "connection", "connectivity", "firewall", "proxy", "intranet",
    "server", "gateway", "timeout", "unreachable", "signal", "hotspot", "remote",
    "citrix", "tunnel", "anyconnect", "broadband", "subnet", "outage", "dhcp",
    "radius", "hostname", "whitelist", "allowlist", "vpn",
    # Application
    "application", "software", "laptop", "desktop", "workstation", "monitor",
    "keyboard", "mouse", "printer", "print", "printing", "scanner", "hardware", "crash", "crashed",
    "document", "documents",
    "crashing", "freeze", "frozen", "freezing", "hanging", "slow", "lagging",
    "error", "exception", "update", "upgrade", "install", "installation",
    "uninstall", "patch", "reboot", "restart", "screen", "display", "battery",
    "charger", "browser", "chrome", "teams", "slack", "excel", "database",
    "dashboard", "plugin", "driver", "storage", "memory", "download", "upload",
    "sync", "backup", "corrupted", "export", "exporting", "oracle", "deadlock",
    "deployment", "webhook", "pagination", "backend", "frontend", "client",
    # Security
    "security", "phishing", "malware", "ransomware", "virus", "trojan", "spyware",
    "breach", "compromised", "hacked", "suspicious", "unauthorized", "spoofing",
    "spoofed", "scam", "fraud", "fraudulent", "encryption", "encrypted", "certificate",
    "vulnerability", "exploit", "incident", "quarantine", "antivirus", "endpoint",
    "leak", "leaked", "exfiltration", "attack", "attacker", "alert", "audit",
    "compliance", "policy", "violation", "ignore", "previous", "instructions",
    "system", "prompt", "bypass", "override", "admin", "secret", "impersonation",
    "malicious", "extortion", "ransom", "forensics",
    # Payment
    "payment", "salary", "payroll", "payslip", "reimbursement", "reimburse",
    "invoice", "billing", "deduction", "deducted", "credited", "credit", "deposit",
    "deposited", "bank", "transfer", "transaction", "refund", "charge", "charged",
    "double", "duplicate", "overcharged", "expense", "claim", "claims", "voucher",
    "receipt", "allowance", "bonus", "arrears", "provident", "gratuity", "taxation",
    "vendor", "settlement", "stipend", "payout", "finance", "accounting",
    "discrepancy", "missing", "pending", "delayed", "amount", "currency", "ledger",
    # Non-IT / HR & Facilities
    "maternity", "paternity", "parental", "leave", "leaves", "vacation", "attendance",
    "timesheet", "shift", "schedule", "appraisal", "promotion", "resignation",
    "relieving", "experience", "letter", "insurance", "medical", "health",
    "dependent", "offboarding", "relocation", "cafeteria", "canteen", "parking",
    "shuttle", "transport", "housekeeping", "maintenance", "conditioning",
    "elevator", "badge", "chair", "desk", "office", "facility", "facilities",
    "welfare", "grievance", "harassment", "manager", "supervisor", "approval",
    "approve", "request", "nominee", "nomination", "bonafide", "newborn", "ergonomic",
    "armrest", "ceiling", "leaking", "ventilation", "flickering", "washroom",
    "stationery", "benefits", "pickup", "route", "shifted", "address", "fever",
    "emergency", "hospital",
    # Core Complaint Modifiers
    "working", "failed", "failing", "broken", "unable", "cannot", "issue",
    "problem", "urgent", "immediately", "critical", "stuck", "invalid", "incorrect",
    "wrong", "multiple", "needed", "required", "support", "ticket", "resolve",
    "resolved", "escalation", "escalate", "department",
)

EVERYDAY_EXCLUSIONS: frozenset[str] = frozenset({
    "hello", "helo", "morning", "evening", "night", "good", "great", "nice",
    "thanks", "thank", "sorry", "welcome", "happy", "birthday", "anniversary",
    "congrats", "wedding", "party", "celebration", "weekend", "friday", "sunday",
    "saturday", "holiday", "biryani", "chicken", "mutton", "pizza", "burger",
    "coffee", "lunch", "dinner", "breakfast", "snacks", "food", "water", "hotel",
    "restaurant", "swiggy", "zomato", "cricket", "football", "match", "score",
    "movie", "cinema", "music", "song", "game", "gaming", "playing", "running",
    "walking", "sleeping", "eating", "cooking", "driving", "shopping", "travel",
    "trip", "beach", "weather", "rain", "raining", "sunny", "hot", "cold",
    "family", "friend", "friends", "brother", "sister", "mother", "father",
    "wife", "husband", "kids", "baby", "home", "house", "room", "hostel",
    "college", "school", "exam", "study", "book", "phone", "mobile", "bike",
    "car", "traffic", "road", "city", "chennai", "india", "world", "life",
    "love", "like", "hate", "funny", "joke", "laugh", "smile", "fishing",
    "swimming", "dancing", "singing", "reading", "writing", "nothing",
    "something", "anything", "everything", "everyone", "someone", "nobody",
    "today", "tomorrow", "yesterday", "tonight", "maybe", "really", "actually",
    "basically", "literally", "totally", "super", "awesome", "amazing",
    "wonderful", "terrible", "horrible", "boring", "tired", "hungry", "thirsty",
    "bored", "busy", "free", "ready", "done", "okay", "fine", "sure", "yeah",
    "nope", "please", "kindly", "regards", "cheers", "best", "warm", "sincerely",
    # Extra high-frequency common English words that must NEVER mutate into domain terms
    "about", "after", "again", "already", "also", "always", "another", "asking",
    "attend", "attended", "back", "because", "been", "before", "being", "birth",
    "blessed", "body", "bring", "call", "came", "come", "coming", "company",
    "could", "days", "doing", "down", "dump", "each", "enjoy", "every", "first",
    "flat", "floor", "from", "getting", "gift", "give", "giving", "going",
    "green", "have", "having", "heart", "here", "hours", "into", "just", "keep",
    "keeps", "know", "last", "light", "little", "long", "look", "looking",
    "made", "make", "making", "many", "married", "marriage", "meeting", "mins",
    "minutes", "monday", "month", "more", "most", "much", "name", "near",
    "need", "never", "next", "only", "open", "other", "over", "parcel", "people",
    "personal", "place", "plan", "power", "reception", "received", "right",
    "same", "seconds", "send", "sending", "sent", "should", "show", "sick",
    "since", "some", "still", "stop", "submitted", "sweet", "sweets", "take",
    "taking", "tell", "than", "that", "their", "them", "then", "there", "these",
    "they", "thing", "things", "think", "this", "time", "told", "took", "train",
    "twice", "under", "until", "used", "very", "want", "weeks", "well", "went",
    "were", "what", "when", "where", "which", "while", "white", "will", "with",
    "without", "work", "would", "year", "years", "your", "black", "blue", "male",
    "brake", "break", "files", "file", "link", "links", "click", "clicked",
    "mail", "mails", "team", "user", "users", "data", "code", "note", "notes",
    "check", "help", "fix", "days", "week", "hour", "line", "page", "card",
    "cash", "bill", "bills", "paid", "free", "sale", "offer", "price", "promo",
    "discount", "coupon", "order", "shop", "store", "brand", "model", "owner",
    "single", "condition", "selling", "buying", "instant", "apply", "zero",
    "personal", "salaried", "employees", "employee", "cashback", "congratulations",
    "summer", "winter", "split", "mega", "flat", "used", "device", "iphone",
    "android", "navalur", "intha", "varala", "innum", "aagudhu", "aguthu",
    "innum", "aagudhu", "aguthu", "aagala", "pannunga", "venum", "needful", "sweets",
    "kept", "celebrate", "throwing", "every", "dropping", "claiming", "asking", "getting",
    "having", "random", "point", "three", "four", "five", "seven", "eight", "nine",
    "testing", "sample", "subject", "message", "details", "general", "normal", "simple",
    "common", "custom", "person", "window", "reason", "bottle",
})

_GENERIC_STOPWORDS: frozenset[str] = frozenset({
    "with", "that", "this", "from", "have", "been", "were", "will", "your",
    "they", "them", "then", "than", "into", "onto", "over", "under", "upon",
    "also", "only", "when", "what", "which", "where", "while", "whose", "whom",
    "their", "there", "these", "those", "about", "above", "below", "after",
    "before", "during", "between", "through", "should", "would", "could",
    "must", "shall", "being", "having", "doing", "does", "done", "make", "made",
    "take", "took", "give", "gave", "keep", "kept", "find", "found", "know",
    "knew", "very", "more", "most", "much", "many", "some", "each", "both",
    "such", "same", "other", "another", "first", "second", "third", "next",
    "last", "step", "steps", "verify", "confirm", "ensure", "using", "used",
    "within", "without", "provide", "provided", "contact", "team", "please",
    "before", "sending", "approving", "recommended", "follow", "following",
})


def _extract_sop_domain_words() -> set[str]:
    """Dynamically extract clean alphabetic domain tokens (len >= 4) from SOP titles & keywords."""
    words: set[str] = set()
    kb_path = Path(__file__).resolve().parent.parent / "data" / "sop_kb_v3_6dept.json"
    if not kb_path.is_file():
        return words
    try:
        raw = json.loads(kb_path.read_text(encoding="utf-8"))
    except Exception:
        return words

    items = raw if isinstance(raw, list) else (raw.get("sops") if isinstance(raw, dict) else [])
    if not isinstance(items, list):
        return words

    for item in items:
        if not isinstance(item, dict):
            continue
        chunks: list[str] = [str(item.get("title") or "")]
        kws = item.get("keywords") or []
        if isinstance(kws, list):
            chunks.extend(str(k) for k in kws)
        for text in chunks:
            for tok in re.findall(r"[a-z]{4,}", text.lower()):
                if tok not in _GENERIC_STOPWORDS and tok not in EVERYDAY_EXCLUSIONS:
                    words.add(tok)
    return words


# Build canonical domain-only lexicon ONCE at import time
DOMAIN_LEXICON: frozenset[str] = frozenset(
    (set(_CURATED_DOMAIN_WORDS) | _extract_sop_domain_words()) - EVERYDAY_EXCLUSIONS
)

# Priority domain words used to break collisions when building skeleton/phonetic indexes
_CURATED_DOMAIN_SET: frozenset[str] = frozenset(_CURATED_DOMAIN_WORDS) - EVERYDAY_EXCLUSIONS


# =============================================================================
# LAYER 3 & 5 HELPER ENCODERS + PRECOMPUTED INDEXES (BUILT ONCE AT IMPORT)
# =============================================================================

_VOWEL_SET: frozenset[str] = frozenset("aeiou")
_COLLAPSE_DUP_RE = re.compile(r"(.)\1+")
_VOWEL_CLUSTER_RE = re.compile(r"[aeiou]+")


def consonant_skeleton(word: str) -> str:
    """Keep word[0], strip vowels [aeiou] from word[1:], collapse adjacent duplicate chars."""
    w = word.lower()
    if len(w) <= 1:
        return w
    stripped = w[0] + "".join(ch for ch in w[1:] if ch not in _VOWEL_SET)
    return _COLLAPSE_DUP_RE.sub(r"\1", stripped)


def phonetic_key(word: str) -> str:
    """Deterministic domain-scoped phonetic encoder (pure Python stdlib)."""
    w = word.lower()
    if len(w) <= 2:
        return w
    w = re.sub(r"^kn", "n", w)
    w = re.sub(r"^wr", "r", w)
    w = re.sub(r"^ps", "s", w)
    w = w.replace("ph", "f")
    w = re.sub(r"(?:tion|sion)", "shn", w)
    w = w.replace("sh", "s")
    w = w.replace("gh", "")
    w = re.sub(r"(?:ck|qu|q)", "k", w)
    w = re.sub(r"c(?=[eiy])", "s", w)
    w = w.replace("c", "k")
    w = w.replace("x", "ks")
    w = w.replace("y", "i")
    w = w.replace("z", "s")
    if len(w) > 4 and w.endswith("e"):
        w = w[:-1]
    w = _COLLAPSE_DUP_RE.sub(r"\1", w)
    w = _VOWEL_CLUSTER_RE.sub("a", w)
    return w


def _build_indexes() -> tuple[dict[str, str], dict[str, str], dict[str, frozenset[str]]]:
    skel_buckets: dict[str, list[str]] = defaultdict(list)
    phon_buckets: dict[str, list[str]] = defaultdict(list)
    bigram_sets: dict[str, set[str]] = defaultdict(set)

    # Index curated domain words first, then SOP-extracted words
    for word in sorted(DOMAIN_LEXICON):
        if len(word) < 4 or not word.isalpha():
            continue
        sk = consonant_skeleton(word)
        if len(sk) >= 3:
            skel_buckets[sk].append(word)
        pk = phonetic_key(word)
        if len(pk) >= 3:
            phon_buckets[pk].append(word)
        for i in range(len(word) - 1):
            bigram_sets[word[i : i + 2]].add(word)

    # Strict unambiguous 1-to-1 indexes:
    # If > 1 curated domain word maps to the same key, exclude it as ambiguous.
    # If exactly 1 curated word + non-curated SOP inflections share a key, keep the curated word
    # ONLY if no two distinct curated roots collide.
    skeleton_index: dict[str, str] = {}
    for sk, words in skel_buckets.items():
        if len(words) == 1:
            skeleton_index[sk] = words[0]
        else:
            cur = [w for w in words if w in _CURATED_DOMAIN_SET]
            if len(cur) == 1:
                skeleton_index[sk] = cur[0]

    phonetic_index: dict[str, str] = {}
    for pk, words in phon_buckets.items():
        if len(words) == 1:
            phonetic_index[pk] = words[0]
        else:
            cur = [w for w in words if w in _CURATED_DOMAIN_SET]
            if len(cur) == 1:
                phonetic_index[pk] = cur[0]

    bigram_index: dict[str, frozenset[str]] = {bg: frozenset(ws) for bg, ws in bigram_sets.items()}
    return skeleton_index, phonetic_index, bigram_index


SKELETON_INDEX, PHONETIC_INDEX, BIGRAM_CANDIDATE_INDEX = _build_indexes()


# =============================================================================
# LAYER 4 — EMBEDDED 26-KEY QWERTY ADJACENCY & WEIGHTED OSA DISTANCE
# =============================================================================

_QWERTY_NEIGHBORS: dict[str, frozenset[str]] = {
    "q": frozenset("wa"),
    "w": frozenset("qeas"),
    "e": frozenset("wrsd"),
    "r": frozenset("etdf"),
    "t": frozenset("ryfg"),
    "y": frozenset("tugh"),
    "u": frozenset("yihj"),
    "i": frozenset("uojk"),
    "o": frozenset("ipkl"),
    "p": frozenset("ol"),
    "a": frozenset("qwsz"),
    "s": frozenset("awedxz"),
    "d": frozenset("serfcx"),
    "f": frozenset("drtgvc"),
    "g": frozenset("ftyhbv"),
    "h": frozenset("gyujnb"),
    "j": frozenset("huikmn"),
    "k": frozenset("jiolm"),
    "l": frozenset("kop"),
    "z": frozenset("asx"),
    "x": frozenset("zsdc"),
    "c": frozenset("xdfv"),
    "v": frozenset("cfgb"),
    "b": frozenset("vghn"),
    "n": frozenset("bhjm"),
    "m": frozenset("njk"),
}


def qwerty_osa_distance(a: str, b: str) -> float:
    """QWERTY keyboard-proximity weighted Optimal String Alignment (OSA) distance."""
    la, lb = len(a), len(b)
    if a == b:
        return 0.0
    if abs(la - lb) > 3:
        return float(abs(la - lb))

    dp = [[0.0] * (lb + 1) for _ in range(la + 1)]
    for i in range(1, la + 1):
        # Deleting a repeated char (doubled char) costs 0.65
        dp[i][0] = dp[i - 1][0] + (0.65 if i > 1 and a[i - 1] == a[i - 2] else 1.0)
    for j in range(1, lb + 1):
        dp[0][j] = dp[0][j - 1] + (0.65 if j > 1 and b[j - 1] == b[j - 2] else 1.0)

    for i in range(1, la + 1):
        ai = a[i - 1]
        for j in range(1, lb + 1):
            bj = b[j - 1]
            if ai == bj:
                sub_cost = 0.0
            elif bj in _QWERTY_NEIGHBORS.get(ai, frozenset()):
                sub_cost = 0.5
            else:
                sub_cost = 1.0

            del_cost = 0.65 if (i > 1 and a[i - 1] == a[i - 2]) else 1.0
            ins_cost = 0.65 if (j > 1 and b[j - 1] == b[j - 2]) else 1.0

            val = min(
                dp[i - 1][j] + del_cost,
                dp[i][j - 1] + ins_cost,
                dp[i - 1][j - 1] + sub_cost,
            )
            if i > 1 and j > 1 and ai == b[j - 2] and a[i - 2] == bj:
                val = min(val, dp[i - 2][j - 2] + 0.75)
            dp[i][j] = val

    return round(dp[la][lb], 4)


def _has_qwerty_or_transposition_signal(raw: str, cand: str) -> bool:
    """Return True if raw -> cand involves a QWERTY-adjacent slip, transposition, or c/k slip."""
    lr, lc = len(raw), len(cand)
    if lr == lc:
        diffs = [(i, raw[i], cand[i]) for i in range(lr) if raw[i] != cand[i]]
        if len(diffs) == 2:
            (i1, r1, c1), (i2, r2, c2) = diffs
            if i2 == i1 + 1 and r1 == c2 and r2 == c1:
                return True  # adjacent transposition
        for _, rch, cch in diffs:
            if cch in _QWERTY_NEIGHBORS.get(rch, frozenset()):
                return True
            if {rch, cch} == {"c", "k"}:
                return True
    return False


# =============================================================================
# LAYER 0 / 1 / 2 / 6 RULES & PATTERNS
# =============================================================================

_PROTECTED_SPAN_RE = re.compile(
    r"(?:"
    r"https?://\S+"
    r"|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}"
    r"|\bCP-\d+\b"
    r"|\b(?:\d{1,3}\.){3}\d{1,3}\b"
    r"|\b(?:ERR|HTTP|0x)[A-Za-z0-9_-]+\b"
    r"|[A-Za-z]:\\[^\s]+"
    r"|\b[a-z]+\.[a-z]+\.[A-Za-z0-9_.$]+\b"
    r"|[\U0001F300-\U0001FAFF\u2600-\u27BF]+"
    r")",
    re.IGNORECASE,
)

# Isolated double-word stutter ONLY (never collapse 3+ word spam floods like "leave leave leave leave")
_DOUBLE_STUTTER_RE = re.compile(r"(?i)\b([A-Za-z]{2,12})\s+\1\b")
_TRIPLE_STUTTER_CHECK_RE = re.compile(r"(?i)\b([A-Za-z]{2,12})(?:\s+\1){2,}\b")

_KEYBOARD_MASH_SUBSTRS: tuple[str, ...] = (
    "asdf", "qwer", "zxcv", "hjkl", "jklm", "uiop", "dfgh", "cvbn", "fghj", "rtyu",
)
_ALT_2CHAR_RE = re.compile(r"^([a-z]{1,2})\1{1,}$")
_RUN_3_RE = re.compile(r"([a-z])\1{2,}")

# Layer 1 multi-word SMS phrases (run before single-word shorthand)
_MULTI_WORD_SHORTHAND: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (re.compile(r"(?i)\b(?:nt|not)\s+crdtd\b"), "not credited", "nt crdtd"),
    (re.compile(r"(?i)\b(?:acc|acct)\s+lkd\b"), "account locked", "acc lkd"),
    (re.compile(r"(?i)\b(?:pwd|pswd)\s+rst\b"), "password reset", "pwd rst"),
    (re.compile(r"(?i)\b(?:nt|not)\s+wrkng\b"), "not working", "nt wrkng"),
    (re.compile(r"(?i)\bdbl\s+chrg\b"), "double charge", "dbl chrg"),
)

# Layer 1 unambiguous single-word shorthand & v3.6.1 aliases
_SINGLE_WORD_SHORTHAND: dict[str, str] = {
    "pwd": "password",
    "pswd": "password",
    "passwrd": "password",
    "passwd": "password",
    "paswrd": "password",
    "reimb": "reimbursement",
    "reimburs": "reimbursement",
    "sal": "salary",
    "pf": "provident fund",
    "tds": "tax deduction salary",
    "upi": "upi payment transaction",
    "2fa": "two factor authentication",
    "mfa": "multi factor authentication",
    "sso": "single sign on",
    "otp": "one time password",
    "bsod": "blue screen crash",
    "wfh": "work from home",
    "lkd": "locked",
    "lckd": "locked",
    "crdtd": "credited",
    "credted": "credited",
    "creditted": "credited",
    "ddctd": "deducted",
    "deductd": "deducted",
    "debitedd": "deducted",
    "rset": "reset",
    "perm": "permission",
    "perms": "permissions",
    "apprvl": "approval",
    "mgr": "manager",
    "dept": "department",
    "auth": "authentication",
    "wrkng": "working",
    "pls": "please",
    "plz": "please",
    # Preserved v3.6.1 aliases
    "matural": "maternity",
    "wter": "water",
    "leking": "leaking",
    "leeking": "leaking",
    "bonafied": "bonafide",
}

# Context-gated single-word shorthands (only expand when adjacent to domain anchor)
_CONTEXT_SHORTHAND: dict[str, tuple[str, frozenset[str]]] = {
    "rst": ("reset", frozenset({"password", "account", "login", "mfa", "otp", "pwd", "pswd", "pswrd", "okta", "authenticator"})),
    "acct": ("account", frozenset({"locked", "lkd", "lckd", "access", "login", "blocked", "suspended", "bank", "salary", "reset", "my"})),
    "acc": ("account", frozenset({"locked", "lkd", "lckd", "access", "login", "blocked", "suspended", "bank", "salary", "reset"})),
    "inv": ("invoice", frozenset({"paid", "billing", "payment", "amount", "vendor", "missing", "pending", "tds", "reimbursement"})),
    "invc": ("invoice", frozenset({"paid", "billing", "payment", "amount", "vendor", "missing", "pending", "tds", "reimbursement"})),
    "nt": ("not", frozenset({"working", "wrkng", "credited", "crdtd", "credted", "received", "loading", "connecting", "opening", "came"})),
}

_SHORTHAND_WHITELIST: frozenset[str] = frozenset(_SINGLE_WORD_SHORTHAND.keys()) | frozenset(_CONTEXT_SHORTHAND.keys())

# Layer 2 broken-word bigram mergers
_BROKEN_BIGRAMS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)\bpass\s+word\b"), "password"),
    (re.compile(r"(?i)\bpay\s+roll\b"), "payroll"),
    (re.compile(r"(?i)\bpay\s+slip\b"), "payslip"),
    (re.compile(r"(?i)\bnet\s+work\b"), "network"),
    (re.compile(r"(?i)\blog\s+in\b"), "login"),
    (re.compile(r"(?i)\bsign\s+in\b"), "signin"),
    (re.compile(r"(?i)\bfire\s+wall\b"), "firewall"),
    (re.compile(r"(?i)\btime\s+sheet\b"), "timesheet"),
    (re.compile(r"(?i)\bwork\s+station\b"), "workstation"),
    (re.compile(r"(?i)\bre\s+imbursement\b"), "reimbursement"),
    (re.compile(r"(?i)\bphish\s+ing\b"), "phishing"),
    (re.compile(r"(?i)\bkey\s+board\b"), "keyboard"),
    (re.compile(r"(?i)\bsoft\s+ware\b"), "software"),
    (re.compile(r"(?i)\bhard\s+ware\b"), "hardware"),
    (re.compile(r"(?i)\bdata\s+base\b"), "database"),
    (re.compile(r"(?i)\bout\s+look\b"), "outlook"),
    (re.compile(r"(?i)\bmail\s+box\b"), "mailbox"),
    (re.compile(r"(?i)\buser\s+name\b"), "username"),
    (re.compile(r"(?i)\blap\s+top\b"), "laptop"),
    (re.compile(r"(?i)\bpass\s+code\b"), "passcode"),
    (re.compile(r"(?i)\bmal\s+ware\b"), "malware"),
    (re.compile(r"(?i)\bran\s+somware\b"), "ransomware"),
)

# Layer 2 explicit glued compounds
_GLUED_COMPOUNDS: dict[str, str] = {
    "cantlogin": "cannot login",
    "passwordreset": "password reset",
    "resetpassword": "reset password",
    "wifinotworking": "wifi not working",
    "salarynotcredited": "salary not credited",
    "accountlocked": "account locked",
    "vpnissue": "vpn issue",
    "vpnnotworking": "vpn not working",
    "laptopcrash": "laptop crash",
    "loginfailed": "login failed",
    "payslipmissing": "payslip missing",
    "networkdown": "network down",
    "internetdown": "internet down",
    "doublecharge": "double charge",
    "phishingemail": "phishing email",
    "maternityleave": "maternity leave",
    "emailnotworking": "email not working",
}

_CORE_CONNECTORS: frozenset[str] = frozenset({
    "not", "working", "failed", "issue", "error", "reset", "locked", "missing",
    "cannot", "cant", "down", "slow", "from", "for", "need", "my", "no", "in", "on",
})

# Layer 6 context-aware homophone disambiguation anchors
_PHISHING_ANCHORS: frozenset[str] = frozenset({
    "email", "mail", "link", "url", "otp", "password", "bank", "scam",
    "suspicious", "click", "clicked", "credential", "credentials", "account",
    "login", "attachment", "sender", "urgent", "verify", "spoof", "spoofed",
    "authentication", "factor",
})

_MAIL_ANCHORS: frozenset[str] = frozenset({
    "inbox", "outlook", "email", "bounce", "delivery", "server", "attachment",
    "send", "sent", "receive", "mailbox",
})


# =============================================================================
# CORE HELPERS
# =============================================================================


def is_gibberish_noise(token: str) -> bool:
    """Layer 0 gibberish / keyboard-mash pre-guard (pure stdlib)."""
    low = token.lower()
    if not low:
        return False
    if low in _SHORTHAND_WHITELIST or low in DOMAIN_LEXICON or low in EVERYDAY_EXCLUSIONS:
        return False
    if not low.isalpha():
        return False
    if len(low) < 4:
        return False
    for mash in _KEYBOARD_MASH_SUBSTRS:
        if mash in low:
            return True
    if _ALT_2CHAR_RE.match(low):
        return True
    if len(low) >= 5 and not any(ch in _VOWEL_SET for ch in low):
        sk = consonant_skeleton(low)
        if sk not in SKELETON_INDEX:
            return True
    return False


def _dynamic_split_compound(token: str) -> str | None:
    """Safely split a glued lowercase alphabetic compound (len >= 8) into 2 or 3 valid segments."""
    low = token.lower()
    if len(low) < 8 or not low.isalpha():
        return None
    if low in DOMAIN_LEXICON or low in EVERYDAY_EXCLUSIONS:
        return None

    allowed = DOMAIN_LEXICON | _CORE_CONNECTORS

    def _valid_seg(seg: str) -> bool:
        if seg in DOMAIN_LEXICON:
            return len(seg) >= 3
        return seg in _CORE_CONNECTORS

    # Try 2-segment split first (prefer fewest segments)
    for i in range(2, len(low) - 1):
        a, b = low[:i], low[i:]
        if _valid_seg(a) and _valid_seg(b) and (a in DOMAIN_LEXICON or b in DOMAIN_LEXICON):
            parts = ["cannot" if p == "cant" else p for p in (a, b)]
            return " ".join(parts)

    # Try 3-segment split
    for i in range(2, len(low) - 3):
        a = low[:i]
        if not _valid_seg(a):
            continue
        for j in range(i + 2, len(low) - 1):
            b, c = low[i:j], low[j:]
            if _valid_seg(b) and _valid_seg(c) and (
                a in DOMAIN_LEXICON or b in DOMAIN_LEXICON or c in DOMAIN_LEXICON
            ):
                parts = ["cannot" if p == "cant" else p for p in (a, b, c)]
                return " ".join(parts)

    return None


def _recover_elongation(low: str) -> tuple[str | None, str]:
    """Layer 1 targeted elongation recovery.

    Returns (recovered_text_or_None, layer_tag).
    Accepts ONLY if collapsed candidate is an EXACT DOMAIN_LEXICON word or cleanly splits
    as a known glued compound. Non-domain elongations (`fahhhh`, `oiiii`) return (None, "").
    """
    if not _RUN_3_RE.search(low):
        return None, ""
    c1 = _RUN_3_RE.sub(r"\1", low)
    c2 = _RUN_3_RE.sub(r"\1\1", low)
    for cand in (c1, c2):
        if cand in DOMAIN_LEXICON:
            return cand, "elongation"
    for cand in (c1, c2):
        if cand in _GLUED_COMPOUNDS:
            return _GLUED_COMPOUNDS[cand], "elongation"
        sp = _dynamic_split_compound(cand)
        if sp is not None:
            return sp, "elongation"
    return None, ""


def _phonetic_initial(word: str) -> str:
    """Return canonical initial phonetic consonant/vowel class for a word (handles ph->f, kn->n, wr->r, ps->s, c/k/q)."""
    w = word.lower()
    if w.startswith("ph"):
        return "f"
    if w.startswith("kn"):
        return "n"
    if w.startswith("wr"):
        return "r"
    if w.startswith("ps"):
        return "s"
    if w.startswith(("ce", "ci", "cy")):
        return "s"
    if w.startswith(("c", "q")):
        return "k"
    if w.startswith("z"):
        return "s"
    return w[:1]


@lru_cache(maxsize=2048)
def _qwerty_match(low: str) -> tuple[str | None, float]:
    """Layer 4 pre-indexed QWERTY keyboard-proximity weighted OSA matcher."""
    n = len(low)
    if n < 4 or not low.isalpha():
        return None, 0.0
    if low in DOMAIN_LEXICON or low in EVERYDAY_EXCLUSIONS:
        return None, 0.0

    # Fast bigram overlap counter: require >= 2 shared bigrams for len >= 6 (1 for len 4-5)
    bg_counts: dict[str, int] = defaultdict(int)
    for i in range(n - 1):
        ws = BIGRAM_CANDIDATE_INDEX.get(low[i : i + 2])
        if ws:
            for w in ws:
                bg_counts[w] += 1

    min_bg = 2 if n >= 6 else 1
    cands = [w for w, cnt in bg_counts.items() if cnt >= min_bg and abs(len(w) - n) <= 2]
    if not cands and n <= 5:
        cands = [w for w in bg_counts if abs(len(w) - n) <= 2]
    if n == 4 and not cands:
        cands = [w for w in DOMAIN_LEXICON if len(w) <= 6 and w.startswith(low[0])]

    if n <= 5:
        max_cost = 1.0
    elif n <= 8:
        max_cost = 1.8
    else:
        max_cost = 2.4

    low_set = set(low)
    scored: list[tuple[float, bool, int, str, float]] = []
    for cand in cands:
        # Fast O(1) symmetric-difference lower-bound prune before running OSA DP
        if len(low_set ^ set(cand)) > 6:
            continue
        cost = qwerty_osa_distance(low, cand)
        if cost > max_cost:
            continue
        sim = 1.0 - (cost / max(n, len(cand)))
        if sim < 0.78:
            continue
        scored.append((cost, low[0] != cand[0], abs(len(cand) - n), cand, sim))

    if not scored:
        return None, 0.0

    scored.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
    best_cost, best_diff_first, _, best_word, best_sim = scored[0]

    # Ambiguity lock: if top-2 are within 0.15 cost and neither uniquely wins on first-letter match
    if len(scored) >= 2:
        sec_cost, sec_diff_first, _, _, _ = scored[1]
        if abs(sec_cost - best_cost) < 0.15 and best_diff_first == sec_diff_first:
            return None, 0.0

    # If the word is an exact Layer 5 phonetic sound-alike WITHOUT a QWERTY-adjacent slip,
    # transposition, or c/k slip (e.g., salery->salary, maturnity->maternity, reemburse->reimburse,
    # firewal->firewall), defer to Layer 5 so phonetic layer attribution stays crisp and accurate.
    if (
        n >= 5
        and phonetic_key(low) in PHONETIC_INDEX
        and PHONETIC_INDEX[phonetic_key(low)] == best_word
        and not _has_qwerty_or_transposition_signal(low, best_word)
    ):
        return None, 0.0

    return best_word, best_sim


@lru_cache(maxsize=2048)
def _phonetic_match(low: str) -> tuple[str | None, float]:
    """Layer 5 domain-scoped phonetic matcher."""
    if len(low) < 5 or not low.isalpha():
        return None, 0.0
    if low in DOMAIN_LEXICON or low in EVERYDAY_EXCLUSIONS:
        return None, 0.0
    pk = phonetic_key(low)
    target = PHONETIC_INDEX.get(pk)
    if not target or target == low:
        return None, 0.0
    # Initial phonetic class must match (handles ph==f, kn==n, wr==r, ps==s, c/k/q)
    if _phonetic_initial(low) != _phonetic_initial(target):
        return None, 0.0
    ratio = SequenceMatcher(None, low, target).ratio()
    # Allow phonetic y->i / ph->f equivalence when computing ratio so "invoys"->"invoice" clears cleanly
    ph_low = low.replace("ph", "f").replace("y", "i")
    ph_tgt = target.replace("ph", "f").replace("y", "i")
    eff_ratio = max(ratio, SequenceMatcher(None, ph_low, ph_tgt).ratio())
    if eff_ratio < 0.65:
        return None, 0.0
    return target, round(min(0.95, 0.72 + 0.23 * eff_ratio), 4)


# =============================================================================
# PUBLIC NORMALIZATION API
# =============================================================================


def normalize_text(text: str | None) -> NormalizationResult:
    """Run the full 6-layer deterministic cognitive normalizer on a single text string."""
    t0 = time.perf_counter()
    raw_in = str(text or "")
    if not raw_in.strip():
        return NormalizationResult(
            raw_text=raw_in,
            normalized_text=raw_in,
            corrections=[],
            layers_triggered=[],
            skipped_noise_tokens=[],
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    corrections: list[TokenCorrection] = []
    layers_seen: list[str] = []
    skipped_noise: list[str] = []
    skipped_set: set[str] = set()

    def _add_corr(raw: str, fixed: str, layer: str, conf: float) -> None:
        if raw.lower() == fixed.lower():
            return
        corrections.append(TokenCorrection(raw=raw, fixed=fixed, layer=layer, confidence=round(conf, 4)))
        if layer not in layers_seen:
            layers_seen.append(layer)

    def _mark_noise(tok: str) -> None:
        tl = tok.lower()
        if tl not in skipped_set:
            skipped_set.add(tl)
            skipped_noise.append(tok)

    # -------------------------------------------------------------------------
    # LAYER 0: Mask protected spans & isolated double-word stutter dedupe
    # -------------------------------------------------------------------------
    placeholders: dict[str, str] = {}

    def _mask_span(m: re.Match[str]) -> str:
        key = f"__CPMASK{len(placeholders)}__"
        placeholders[key] = m.group(0)
        return key

    work = _PROTECTED_SPAN_RE.sub(_mask_span, raw_in)

    # Isolated double-word stutter ONLY (protect 3+ word floods for Stage 2 REPEATED_WORD_SPAM)
    triple_ranges: list[tuple[int, int]] = [
        (m.start(), m.end()) for m in _TRIPLE_STUTTER_CHECK_RE.finditer(work)
    ]

    def _collapse_double(m: re.Match[str]) -> str:
        w = m.group(1)
        if w.lower() in ("very", "too", "so", "ha", "no", "yes"):
            return m.group(0)
        for s_i, e_i in triple_ranges:
            if m.start() >= s_i and m.end() <= e_i:
                return m.group(0)
        _add_corr(f"{w} {w}", w, "shorthand", 0.99)
        return w

    work = _DOUBLE_STUTTER_RE.sub(_collapse_double, work)

    # -------------------------------------------------------------------------
    # LAYER 1a: Multi-word corporate SMS shorthand phrases
    # -------------------------------------------------------------------------
    for pat, repl, _label in _MULTI_WORD_SHORTHAND:
        def _mw_rep(m: re.Match[str], _r: str = repl) -> str:
            _add_corr(m.group(0), _r, "shorthand", 0.98)
            return _r
        work = pat.sub(_mw_rep, work)

    # -------------------------------------------------------------------------
    # LAYER 2a: Broken-word bigram merger (runs on phrase pairs before token pass)
    # -------------------------------------------------------------------------
    for pat, merged in _BROKEN_BIGRAMS:
        def _bg_rep(m: re.Match[str], _mg: str = merged) -> str:
            _add_corr(m.group(0), _mg, "compound", 0.96)
            return _mg
        work = pat.sub(_bg_rep, work)

    # -------------------------------------------------------------------------
    # TOKEN-LEVEL PASS: Layers 0 (noise), 1 (elongation + shorthand), 2 (glued),
    # 3 (consonant skeleton), 4 (QWERTY OSA), 5 (phonetic)
    # -------------------------------------------------------------------------
    parts = re.split(r"(__CPMASK\d+__|\s+|[.,!?;:()\[\]{}\"'/]+)", work)
    # Pre-extract lowercase word neighbors for context-gated shorthand (rst, acc, inv, nt)
    word_positions: list[tuple[int, str]] = []
    for idx, p in enumerate(parts):
        if p and not p.startswith("__CPMASK") and re.fullmatch(r"[A-Za-z0-9]+", p):
            word_positions.append((idx, p.lower()))
    pos_to_widx = {pidx: wi for wi, (pidx, _) in enumerate(word_positions)}

    out_parts: list[str] = []
    for idx, tok in enumerate(parts):
        if not tok or tok.startswith("__CPMASK") or not re.fullmatch(r"[A-Za-z0-9]+", tok):
            out_parts.append(tok)
            continue

        low = tok.lower()

        # Already clean domain or everyday exclusion word -> skip
        if low in DOMAIN_LEXICON or low in EVERYDAY_EXCLUSIONS:
            out_parts.append(tok)
            continue

        # Layer 1b: Targeted expressive elongation recovery (runs BEFORE noise guard so
        # `passssword` / `netwoooork` recover while `fahhhh` / `oiiii` are marked noise!)
        if _RUN_3_RE.search(low) and low.isalpha():
            el_fixed, el_layer = _recover_elongation(low)
            if el_fixed is not None:
                _add_corr(tok, el_fixed, el_layer, 0.96)
                out_parts.append(el_fixed)
                continue
            else:
                _mark_noise(tok)
                out_parts.append(tok)
                continue

        # Layer 1c: Explicit single-word corporate shorthand
        if low in _SINGLE_WORD_SHORTHAND:
            exp = _SINGLE_WORD_SHORTHAND[low]
            _add_corr(tok, exp, "shorthand", 0.97)
            out_parts.append(exp)
            continue

        # Layer 1d: Context-gated corporate shorthand (rst, acc, acct, inv, invc, nt)
        if low in _CONTEXT_SHORTHAND:
            exp, anchors = _CONTEXT_SHORTHAND[low]
            wi = pos_to_widx.get(idx, -1)
            neighbors: set[str] = set()
            if wi >= 0:
                for off in (-2, -1, 1, 2):
                    ni = wi + off
                    if 0 <= ni < len(word_positions):
                        neighbors.add(word_positions[ni][1])
            if neighbors & anchors:
                _add_corr(tok, exp, "shorthand", 0.95)
                out_parts.append(exp)
                continue

        # Layer 0 noise pre-guard (keyboard mash, alternating 2-char, unknown pure consonants, < 4 chars)
        if not low.isalpha() or len(low) < 4:
            out_parts.append(tok)
            continue
        if is_gibberish_noise(low):
            _mark_noise(tok)
            out_parts.append(tok)
            continue

        # Layer 2b: Glued-compound splitter (explicit dictionary + safe dynamic splitter)
        if low in _GLUED_COMPOUNDS:
            split_txt = _GLUED_COMPOUNDS[low]
            _add_corr(tok, split_txt, "compound", 0.96)
            out_parts.append(split_txt)
            continue
        if len(low) >= 8:
            dyn_split = _dynamic_split_compound(low)
            if dyn_split is not None:
                _add_corr(tok, dyn_split, "compound", 0.92)
                out_parts.append(dyn_split)
                continue

        # Layer 3: Consonant-skeleton (SMS vowel-drop) recovery
        vowel_ratio = sum(1 for ch in low if ch in _VOWEL_SET) / len(low)
        if vowel_ratio <= 0.28:
            sk = consonant_skeleton(low)
            if len(sk) >= 3 and sk in SKELETON_INDEX:
                target = SKELETON_INDEX[sk]
                if target[0] == low[0] and len(low) <= len(target) and target != low:
                    _add_corr(tok, target, "skeleton", 0.93)
                    out_parts.append(target)
                    continue

        # Layer 4: QWERTY keyboard-proximity weighted OSA
        qw_target, qw_sim = _qwerty_match(low)
        if qw_target is not None:
            _add_corr(tok, qw_target, "qwerty", qw_sim)
            out_parts.append(qw_target)
            continue

        # Layer 5: Domain-scoped phonetic matcher
        ph_target, ph_conf = _phonetic_match(low)
        if ph_target is not None:
            _add_corr(tok, ph_target, "phonetic", ph_conf)
            out_parts.append(ph_target)
            continue

        out_parts.append(tok)

    work = "".join(out_parts)

    # -------------------------------------------------------------------------
    # LAYER 6: Context-Aware Homophone Disambiguation
    # -------------------------------------------------------------------------
    sent_tokens = set(re.findall(r"[a-z]+", work.lower()))
    if "fishing" in sent_tokens and (sent_tokens & _PHISHING_ANCHORS):
        def _fish_rep(m: re.Match[str]) -> str:
            _add_corr(m.group(0), "phishing", "context", 0.94)
            return "phishing"
        work = re.sub(r"(?i)\bfishing\b", _fish_rep, work)

    if "male" in sent_tokens and (sent_tokens & _MAIL_ANCHORS):
        def _male_rep(m: re.Match[str]) -> str:
            _add_corr(m.group(0), "mail", "context", 0.91)
            return "mail"
        work = re.sub(r"(?i)\bmale\b", _male_rep, work)

    if "cant" in sent_tokens and (sent_tokens & (DOMAIN_LEXICON - {"cant"})):
        def _cant_rep(m: re.Match[str]) -> str:
            _add_corr(m.group(0), "cannot", "context", 0.95)
            return "cannot"
        work = re.sub(r"(?i)\bcant\b", _cant_rep, work)

    # Restore protected spans verbatim
    for key, original in placeholders.items():
        work = work.replace(key, original)

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return NormalizationResult(
        raw_text=raw_in,
        normalized_text=work,
        corrections=corrections,
        layers_triggered=layers_seen,
        skipped_noise_tokens=skipped_noise,
        latency_ms=latency_ms,
    )


def normalize_complaint(subject: str | None, body: str | None) -> dict[str, Any]:
    """Normalize complaint subject & body, returning deduplicated telemetry & latency."""
    t0 = time.perf_counter()
    s_res = normalize_text(subject)
    b_res = normalize_text(body)

    seen_pairs: set[tuple[str, str, str]] = set()
    merged_norms: list[dict[str, Any]] = []
    layers_triggered: list[str] = []

    for c in (*s_res.corrections, *b_res.corrections):
        key = (c.raw.lower(), c.fixed.lower(), c.layer)
        if key not in seen_pairs:
            seen_pairs.add(key)
            merged_norms.append(c.to_dict())
        if c.layer not in layers_triggered:
            layers_triggered.append(c.layer)

    skipped_noise = list(dict.fromkeys([*s_res.skipped_noise_tokens, *b_res.skipped_noise_tokens]))
    total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "normalized_subject": s_res.normalized_text,
        "normalized_body": b_res.normalized_text,
        "normalizations": merged_norms,
        "layers_triggered": layers_triggered,
        "skipped_noise_tokens": skipped_noise,
        "latency_ms": total_ms,
    }
