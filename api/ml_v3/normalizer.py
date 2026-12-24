"""ML-Only Pre-Clean Normalizer: Boilerplate Stripper, Stutter Cleanup, Indian-English/Typo/Tanglish Bridge & Fuzzy Domain Matcher.

STRICTLY for ML inference / embedding view ONLY — NEVER mutates stored SQLite text or UI display.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any

from api.security import is_technical_token, normalize_input_text

# Trailing confidentiality / disclaimer / mobile footer / quoted reply patterns
_BOILERPLATE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?is)\n+\s*-{3,}\s*original\s+message\s*-{3,}.*$"),
    re.compile(r"(?is)\n+\s*(?:disclaimer|confidentiality\s+notice)\s*:.*$"),
    re.compile(r"(?is)\n+\s*this\s+e-?mail\s+and\s+any\s+attachments\s+are\s+confidential.*$"),
    re.compile(r"(?is)\s*disclaimer\s*:\s*this\s+e-?mail\s+and\s+any\s+attachments.*$"),
    re.compile(r"(?is)\s*sent\s+from\s+my\s+(?:iphone|ipad|android|mobile|blackberry|outlook\s+for\s+(?:ios|android))\.?\s*$"),
    re.compile(r"(?is)\n+\s*on\s+[A-Z][a-z]{2},\s+[A-Z][a-z]{2}\s+\d{1,2},\s+\d{4}.*wrote:\s*.*$"),
)

# High-frequency typo & shorthand map
_TYPO_MAP: dict[str, str] = {
    "matural": "maternity",
    "maturnity": "maternity",
    "materniti": "maternity",
    "maternitiy": "maternity",
    "paturnity": "paternity",
    "paterniti": "paternity",
    "leav": "leave",
    "laeve": "leave",
    "salry": "salary",
    "salery": "salary",
    "sallary": "salary",
    "paswrd": "password",
    "passwrd": "password",
    "passwrod": "password",
    "pswd": "password",
    "lokked": "locked",
    "loked": "locked",
    "leking": "leaking",
    "leeking": "leaking",
    "wter": "water",
    "watr": "water",
    "credted": "credited",
    "creditted": "credited",
    "reimbursemnt": "reimbursement",
    "reimbursment": "reimbursement",
    "deductd": "deducted",
    "debitedd": "deducted",
    "invoce": "invoice",
    "invioce": "invoice",
    "bonafied": "bonafide",
    "authnticator": "authenticator",
    "authentictor": "authenticator",
    "disconecting": "disconnecting",
    "disconneting": "disconnecting",
    "insurence": "insurance",
    "emergncy": "emergency",
    "hospitl": "hospital",
    "nt": "not",
    "plz": "please",
    "pls": "please",
    "u": "you",
    "ur": "your",
    "cant": "cannot",
    "didnt": "did not",
    "doesnt": "does not",
}

# Indian-English & Tanglish workplace phrase bridges (applied strictly to work-context phrases)
_PHRASE_BRIDGES: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (re.compile(r"(?i)\bsalary\s+not\s+came(?:\s+yet)?\b"), "salary not credited", "salary not came -> salary not credited"),
    (re.compile(r"(?i)\bsalary\s+did\s+not\s+come\b"), "salary not credited", "salary did not come -> salary not credited"),
    (re.compile(r"(?i)\bsalary\s+(?:innum\s+)?varala\b"), "salary not credited", "salary varala -> salary not credited"),
    (re.compile(r"(?i)\binnum\s+varala\b"), "not credited yet", "innum varala -> not credited yet"),
    (re.compile(r"(?i)\bfever\s+coming\s+cannot\s+come\s+office\b"), "high fever cannot come to office need sick leave", "fever coming -> sick leave"),
    (re.compile(r"(?i)\bfever\s+coming\s+cant\s+come\s+office\b"), "high fever cannot come to office need sick leave", "fever coming -> sick leave"),
    (re.compile(r"(?i)\bhanging\s+too\s+much\b|\bgetting\s+hanged\b"), "freezing and crashing", "hanging -> freezing and crashing"),
    (re.compile(r"(?i)\bwifi\s+cut\s+aagudhu\b|\bwifi\s+cut\s+aguthu\b"), "wifi disconnecting", "wifi cut aagudhu -> wifi disconnecting"),
    (re.compile(r"(?i)\bwifi\s+(?:varala|work\s+aagala)\b"), "wifi not working", "wifi varala -> wifi not working"),
    (re.compile(r"(?i)\bac\s+(?:work\s+aagala|cool\s+aagala)\b"), "ac not working", "ac work aagala -> ac not working"),
    (re.compile(r"(?i)\bcut\s+aagudhu\b|\bcut\s+aguthu\b|\bdrop\s+aagudhu\b"), "disconnecting", "cut aagudhu -> disconnecting"),
    (re.compile(r"(?i)\bwork\s+aagala\b|\bvela\s+seiyala\b|\bwork\s+agala\b|\bwork\s+aagla\b"), "not working", "work aagala -> not working"),
    (re.compile(r"(?i)\bleave\s+venum\b|\bleave\s+vendum\b"), "need leave", "leave venum -> need leave"),
    (re.compile(r"(?i)\blogin\s+aagala\b|\bopen\s+aagala\b"), "cannot login or open", "login aagala -> cannot login or open"),
    (re.compile(r"(?i)\b(?:check|fix|help|solve)\s+pannunga\b"), "please check and resolve", "pannunga -> please check and resolve"),
    (re.compile(r"(?i)\bdo\s+the\s+needful\b"), "please check and resolve", "do the needful -> please check and resolve"),
)

# Curated ~200-word enterprise support vocabulary for bounded fuzzy typo recovery (len >= 5)
_ENTERPRISE_VOCAB: tuple[str, ...] = (
    # IT_ACCESS
    "authenticator", "password", "locked", "lockout", "expired", "reset", "directory", "account",
    "domain", "login", "signin", "credential", "credentials", "permission", "permissions",
    "mailbox", "shared", "access", "provisioning", "license", "github", "confluence", "okta",
    "entra", "bitlocker", "certificate", "assertion", "redirect", "federated", "enrollment",
    "reactivate", "reactivation", "profile", "laptop", "device", "token", "recovery",
    # NETWORK
    "anyconnect", "tunnel", "gateway", "remote", "network", "broadband", "wireless", "radius",
    "ethernet", "switch", "packet", "latency", "firewall", "whitelist", "allowlist", "proxy",
    "resolver", "hostname", "disconnecting", "connection", "timeout", "router", "subnet",
    "bandwidth", "internet", "outage", "connectivity", "drops", "dropping", "circuit",
    # APPLICATION
    "application", "dashboard", "export", "exporting", "crash", "crashes", "crashing", "freeze",
    "freezing", "outlook", "excel", "attachment", "attachments", "oracle", "database", "query",
    "deadlock", "exhausted", "session", "sessions", "deployment", "exception", "error", "portal",
    "webhook", "plugin", "pagination", "browser", "service", "backend", "frontend", "server",
    "timesheet", "tracker", "reproduce", "software", "desktop", "mobile", "android", "client",
    # SECURITY
    "ransomware", "phishing", "malware", "trojan", "encrypted", "encrypt", "breach", "leak",
    "compromised", "unauthorized", "suspicious", "impersonation", "spoofed", "attacker",
    "security", "incident", "exfiltration", "exploit", "vulnerability", "quarantine", "takeover",
    "malicious", "fraudulent", "extortion", "ransom", "stolen", "forensics",
    # PAYMENT
    "salary", "payroll", "payslip", "credited", "credit", "deducted", "deduction", "refund",
    "invoice", "billing", "payment", "transaction", "checkout", "gateway", "double", "charged",
    "reimbursement", "settlement", "vendor", "payout", "discrepancy", "receipt", "expense",
    "hospital", "medical", "claim", "claims", "bank", "deposit", "transfer", "overpaid",
    "underpaid", "stipend", "bonus", "arrears", "taxation", "ledger", "accounting",
    # NON_IT
    "maternity", "paternity", "parental", "marriage", "wedding", "leave", "leaves", "vacation",
    "casual", "annual", "holiday", "attendance", "hybrid", "manager", "approval", "newborn",
    "dependent", "insurance", "nominee", "nomination", "bonafide", "experience", "letter",
    "onboarding", "badge", "chair", "armrest", "ergonomic", "workstation", "desk", "ceiling",
    "leaking", "water", "conditioning", "ventilation", "flickering", "light", "washroom",
    "housekeeping", "maintenance", "facilities", "cafeteria", "lunch", "parking", "shuttle",
    "pickup", "transport", "route", "shifted", "shift", "address", "fever", "emergency",
    "family", "policy", "benefits", "hrdesk", "stationery", "conference", "meeting", "floor",
)

_VOCAB_SET: frozenset[str] = frozenset(_ENTERPRISE_VOCAB)
_WORK_INTENT_CUES: tuple[str, ...] = (
    "need leave", "apply for", "approve", "reset", "unlock", "fix", "resolve", "check",
    "update my", "add my", "help", "not working", "not credited", "stuck", "pending",
    "refund", "reimbursement", "deducted", "charged", "crashing", "freezing", "disconnecting",
    "cannot login", "cannot open", "cannot connect", "locked out", "expired", "access",
    "throwing", "failed", "failing", "error", "outage", "broken", "leaking", "replace",
    "maternity leave", "paternity leave", "marriage leave", "sick leave", "casual leave",
    "medical insurance", "health insurance", "shuttle", "payroll", "payslip", "salary",
    "phishing", "ransomware", "suspicious link", "credential", "vpn", "wifi", "okta", "mfa",
    "erp", "502", "503", "500", "ora-", "permission", "mailbox", "nominee", "bonafide",
    "hospital bill", "medical bill", "reimburse", "dhcp", "obtain ip", "ip address",
    "flickering", "ceiling light", "parking sticker", "parking pass", "issue basement",
    "please issue", "unknown usb", "powershell",
)


def _damerau_levenshtein(a: str, b: str) -> int:
    la, lb = len(a), len(b)
    if abs(la - lb) > 2:
        return 3
    dp = [[0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        dp[i][0] = i
    for j in range(lb + 1):
        dp[0][j] = j
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            val = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                val = min(val, dp[i - 2][j - 2] + 1)
            dp[i][j] = val
    return dp[la][lb]


def strip_email_boilerplate(text: str) -> tuple[str, bool]:
    """Strip confidentiality disclaimers, mobile footers, and reply headers ONLY if content remains."""
    cleaned = text
    stripped = False
    for pat in _BOILERPLATE_PATTERNS:
        nxt = pat.sub("", cleaned).strip()
        if len(nxt) >= 12 and nxt != cleaned.strip():
            cleaned = nxt
            stripped = True
    return cleaned, stripped


def _collapse_stutters(text: str) -> tuple[str, list[dict[str, str]]]:
    corrs: list[dict[str, str]] = []

    def _rep(m: re.Match[str]) -> str:
        w = m.group(1)
        if w.lower() in ("very", "too", "so", "ha", "no", "yes"):
            return m.group(0)
        corrs.append({"from": f"{w} {w}", "to": w, "rule": "stutter"})
        return w

    out = re.sub(r"\b([A-Za-z]{2,12})\s+\1\b", _rep, text, flags=re.I)
    return out, corrs


def compute_work_intent_score(normalized_text: str) -> float:
    """Return bounded [0.0, 1.0] actionable workplace request intent signal."""
    low = normalized_text.lower()
    hits = sum(1 for cue in _WORK_INTENT_CUES if cue in low)
    if hits == 0:
        return 0.0
    return round(min(1.0, 0.35 + 0.22 * (hits - 1)), 4)


def _fuzzy_correct_token(tok: str) -> str | None:
    low = tok.lower()
    if len(low) < 5 or not low.isalpha() or low in _VOCAB_SET or low in _TYPO_MAP:
        return None
    if is_technical_token(tok):
        return None
    # Skip common valid English words that could be near enterprise terms (e.g., "power"->"lower", "money", "happy", "thank", "birth", "party", "match", "movie", "lunch", "heart")
    if low in {
        "happy", "party", "birth", "family", "money", "thank", "thanks", "please", "month",
        "today", "going", "about", "there", "where", "which", "would", "could", "should",
        "after", "since", "still", "never", "every", "first", "house", "green", "black",
        "white", "water", "heart", "lunch", "movie", "match", "music", "sweet", "sweets",
        "dinner", "hotel", "plane", "train", "night", "sorry", "hello", "great", "world",
        "think", "friend", "friends", "weeks", "hours", "years", "doing", "coming", "going",
        "asking", "giving", "taking", "making", "getting", "being", "having", "looking",
        "blessed", "received", "submitted", "attended", "celebrate", "married", "wedding",
        "received", "yesterday", "tomorrow", "weekend", "morning", "evening", "afternoon",
        "someone", "anyone", "everyone", "nothing", "anything", "something", "personal",
        "company", "office", "billing", "pending", "working", "already", "another",
        "minutes", "seconds", "device", "iphone", "parcel", "claim", "claimed", "claiming",
    }:
        return None
    best_word = None
    best_dist = 3
    best_ratio = 0.0
    for cand in _ENTERPRISE_VOCAB:
        if abs(len(cand) - len(low)) > 2 or cand[0] != low[0]:
            continue
        dist = _damerau_levenshtein(low, cand)
        if dist <= 2:
            ratio = SequenceMatcher(None, low, cand).ratio()
            if ratio >= 0.78 and (dist < best_dist or (dist == best_dist and ratio > best_ratio)):
                best_dist = dist
                best_ratio = ratio
                best_word = cand
    return best_word


def normalize_for_ml(subject: str | None, body: str | None) -> dict[str, Any]:
    """Full ML-only normalization pipeline (Stage 0 boilerplate + stutter + typo/Tanglish + bounded fuzzy)."""
    s = normalize_input_text(subject).strip()
    b_raw = normalize_input_text(body).strip()
    b_clean, bp_stripped = strip_email_boilerplate(b_raw)

    combined = f"{s}\n{b_clean}".strip() if (s and b_clean) else (s or b_clean)
    corrections: list[dict[str, str]] = []

    # 1. Adjacent stutter cleanup
    combined, st_corrs = _collapse_stutters(combined)
    corrections.extend(st_corrs)

    # 2. High-frequency typo & shorthand map (skip technical tokens!)
    def _apply_typos(text: str) -> str:
        tokens = re.split(r"(\s+|[.,!?;:()\[\]{}\"]+)", text)
        out_toks: list[str] = []
        for t in tokens:
            if not t or not t[0].isalpha() or is_technical_token(t):
                out_toks.append(t)
                continue
            low = t.lower()
            if low in _TYPO_MAP:
                rep = _TYPO_MAP[low]
                corrections.append({"from": low, "to": rep, "rule": "typo_map"})
                out_toks.append(rep)
            else:
                out_toks.append(t)
        return "".join(out_toks)

    combined = _apply_typos(combined)

    # 3. Indian-English & Tanglish workplace phrase bridges
    for pat, repl, desc in _PHRASE_BRIDGES:
        if pat.search(combined):
            combined = pat.sub(repl, combined)
            parts = desc.split(" -> ")
            corrections.append({"from": parts[0], "to": parts[1] if len(parts) > 1 else repl, "rule": "phrase_bridge"})

    # 4. Bounded fuzzy domain match (len >= 5, dist <= 2, ratio >= 0.78, tech-token-safe)
    tokens = re.split(r"(\s+|[.,!?;:()\[\]{}\"]+)", combined)
    final_toks: list[str] = []
    seen_corr = {(c["from"], c["to"]) for c in corrections}
    for t in tokens:
        if not t or not t.isalpha() or is_technical_token(t):
            final_toks.append(t)
            continue
        fuz = _fuzzy_correct_token(t)
        if fuz is not None and fuz != t.lower():
            key = (t.lower(), fuz)
            if key not in seen_corr:
                corrections.append({"from": t.lower(), "to": fuz, "rule": "fuzzy_vocab"})
                seen_corr.add(key)
            final_toks.append(fuz)
        else:
            final_toks.append(t)

    norm_text = re.sub(r"[ \t]+", " ", "".join(final_toks)).strip()
    return {
        "normalized_text": norm_text,
        "clean_body": b_clean,
        "corrections": corrections[:12],
        "boilerplate_stripped": bp_stripped,
        "work_intent_score": compute_work_intent_score(norm_text),
    }


def split_clauses(normalized_text: str, max_clauses: int = 8) -> list[str]:
    """Split normalized text on sentence delimiters and discourse pivots, keeping >= 3 alpha words."""
    if not normalized_text:
        return []
    # Split on sentence punctuation and discourse pivot connectors
    pivots = re.sub(
        r"(?i)\s+(?:so|but|actually|however|because|anyway|by the way|and please|kindly|please)\s+",
        " | ",
        normalized_text,
    )
    raw_parts = re.split(r"[.!?\n;|,]+", pivots)
    clauses: list[str] = []
    seen: set[str] = set()
    for p in raw_parts:
        c = p.strip()
        aw = re.findall(r"[A-Za-z]{2,}", c)
        if len(aw) >= 3:
            key = c.lower()
            if key not in seen:
                seen.add(key)
                clauses.append(c)
        if len(clauses) >= max_clauses:
            break
    return clauses
