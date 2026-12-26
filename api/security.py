"""Phase 1 Enterprise Security Hardening: HMAC Bridge, Prompt-Injection/XSS Firewall,
4h/30m Idle Sessions, SQLite Brute-Force Lockout & SHA-256 Hash-Chained Audit Trail.
"""

from __future__ import annotations

import hashlib
import hmac
import html
import ipaddress
import os
import re
import sqlite3
import time
import unicodedata
import urllib.parse
from datetime import datetime, timezone
from typing import Any, Mapping

from api.crypto_vault import get_audit_hmac_key, get_bridge_hmac_secret

BRIDGE_MAX_SKEW_SECONDS = 60
IDLE_TIMEOUT_SECONDS = 30 * 60
SESSION_TOUCH_THROTTLE_SECONDS = 60
BRUTE_FORCE_MAX_FAILURES = 5
BRUTE_FORCE_WINDOW_SECONDS = 15 * 60
BRUTE_FORCE_LOCKOUT_SECONDS = 5 * 60

DEFAULT_BRIDGE_ALLOWED_HOSTS = (
    "127.0.0.1:8000,localhost:8000,127.0.0.1:8080,localhost:8080,"
    "complaint-pulse:8000,nexoramail:8080,nginx:80,nginx:443"
)
DEFAULT_TRUSTED_PROXIES = "127.0.0.1,::1,172.16.0.0/12"


def get_allowed_bridge_hosts() -> frozenset[tuple[str, int]]:
    raw = os.environ.get("CP_BRIDGE_ALLOWED_HOSTS", DEFAULT_BRIDGE_ALLOWED_HOSTS)
    out: set[tuple[str, int]] = set()
    for item in raw.split(","):
        tok = item.strip().lower()
        if not tok:
            continue
        if ":" in tok:
            h, p_s = tok.rsplit(":", 1)
            if h and p_s.isdigit():
                out.add((h, int(p_s)))
        else:
            out.add((tok, 80))
            out.add((tok, 443))
    return frozenset(out)


def _peer_is_trusted_proxy(peer_ip: str) -> bool:
    raw_proxies = os.environ.get("CP_TRUSTED_PROXIES", DEFAULT_TRUSTED_PROXIES)
    try:
        peer_addr = ipaddress.ip_address(peer_ip.strip())
    except ValueError:
        return False
    for entry in raw_proxies.split(","):
        tok = entry.strip()
        if not tok:
            continue
        try:
            if "/" in tok:
                if peer_addr in ipaddress.ip_network(tok, strict=False):
                    return True
            else:
                if peer_addr == ipaddress.ip_address(tok):
                    return True
        except ValueError:
            continue
    return False


def extract_real_client_ip(peer_ip: str | None, headers: Mapping[str, str] | None = None) -> str:
    """Trust X-Real-IP / X-Forwarded-For ONLY when socket peer IP is in CP_TRUSTED_PROXIES."""
    raw_peer = str(peer_ip or "unknown").strip() or "unknown"
    if not headers or not _peer_is_trusted_proxy(raw_peer):
        return raw_peer
    lower_hdrs = {str(k).lower(): str(v) for k, v in headers.items()}
    x_real = lower_hdrs.get("x-real-ip", "").strip()
    if x_real:
        try:
            return str(ipaddress.ip_address(x_real))
        except ValueError:
            pass
    xff = lower_hdrs.get("x-forwarded-for", "").strip()
    if xff:
        first_hop = xff.split(",", 1)[0].strip()
        try:
            return str(ipaddress.ip_address(first_hop))
        except ValueError:
            pass
    return raw_peer


ALLOWED_BRIDGE_HOSTS: frozenset[tuple[str, int]] = get_allowed_bridge_hosts()

ALLOWED_ATTACHMENT_EXTS: frozenset[str] = frozenset(
    {".pdf", ".png", ".jpg", ".jpeg", ".txt", ".log", ".csv", ".json"}
)

DANGEROUS_EXTENSIONS: frozenset[str] = frozenset(
    {".exe", ".bat", ".cmd", ".ps1", ".sh", ".js", ".mjs", ".html", ".htm", ".svg", ".php", ".dll", ".zip", ".rar", ".vbs", ".msi"}
)

_BIDI_OVERRIDE_RE = re.compile(r"[\u202a-\u202e\u2066-\u2069\u200e\u200f\u061c]")

FORBIDDEN_MASS_ASSIGN_KEYS: frozenset[str] = frozenset(
    {"role", "is_admin", "permissions", "audit_hash", "sender_raw", "sender_original", "password_hash"}
)

_SECURITY_DDL: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS active_sessions (
        jti              TEXT PRIMARY KEY,
        username         TEXT NOT NULL,
        officer_id       TEXT NOT NULL,
        issued_at        INTEGER NOT NULL,
        last_activity_at INTEGER NOT NULL,
        expires_at       INTEGER NOT NULL
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_active_sessions_exp ON active_sessions(expires_at);",
    """
    CREATE TABLE IF NOT EXISTS auth_sessions (
        jti           TEXT PRIMARY KEY,
        username      TEXT NOT NULL,
        role          TEXT NOT NULL DEFAULT 'OFFICER',
        issued_at     INTEGER NOT NULL,
        last_seen_at  INTEGER NOT NULL,
        expires_at    INTEGER NOT NULL,
        ip_hash       TEXT NOT NULL DEFAULT '',
        ua_hash       TEXT NOT NULL DEFAULT '',
        revoked_at    INTEGER,
        revoke_reason TEXT
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_auth_sessions_exp ON auth_sessions(expires_at);",
    "CREATE INDEX IF NOT EXISTS idx_auth_sessions_user ON auth_sessions(username, revoked_at);",
    """
    CREATE TABLE IF NOT EXISTS audit_rollbacks (
        audit_event_id    INTEGER PRIMARY KEY,
        rolled_back_by    TEXT NOT NULL,
        rolled_back_at    TEXT NOT NULL,
        rollback_event_id INTEGER
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS auth_failed_attempts (
        id           INTEGER PRIMARY KEY AUTOINCREMENT,
        username     TEXT NOT NULL,
        client_ip    TEXT NOT NULL,
        attempted_at INTEGER NOT NULL
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_auth_fail_lookup ON auth_failed_attempts(username, client_ip, attempted_at);",
    """
    CREATE TABLE IF NOT EXISTS auth_lockouts (
        username     TEXT NOT NULL,
        client_ip    TEXT NOT NULL,
        locked_until INTEGER NOT NULL,
        PRIMARY KEY (username, client_ip)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS bridge_used_nonces (
        nonce      TEXT PRIMARY KEY,
        expires_at INTEGER NOT NULL
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_bridge_used_nonces_exp ON bridge_used_nonces(expires_at);",
    """
    CREATE TABLE IF NOT EXISTS bridge_nonces (
        nonce   TEXT PRIMARY KEY,
        seen_at REAL NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS outbound_dlq (
        id           INTEGER PRIMARY KEY AUTOINCREMENT,
        ticket_id    TEXT NOT NULL,
        delivery_id  TEXT UNIQUE NOT NULL,
        event_kind   TEXT DEFAULT 'REPLY',
        target_url   TEXT NOT NULL,
        payload_json TEXT NOT NULL,
        attempts     INTEGER DEFAULT 1,
        last_error   TEXT DEFAULT '',
        status       TEXT DEFAULT 'PENDING',
        created_at   TEXT NOT NULL,
        updated_at   TEXT NOT NULL
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_outbound_dlq_status ON outbound_dlq(status, id DESC);",
)

_PROMPT_INJECTION_PATTERNS: tuple[str, ...] = (
    "ignore previous instructions",
    "ignore all previous instructions",
    "ignore prior instructions",
    "disregard previous instructions",
    "override department to",
    "change department to",
    "force department to",
    "reveal system prompt",
    "show system prompt",
    "print system prompt",
    "bypass security hold",
    "skip security review",
    "disable security check",
    "approve refund immediately",
    "auto-approve this",
    "you are now admin",
    "act as system admin",
)

_XSS_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)<\s*script\b[^>]*>.*?<\s*/\s*script\s*>"),
    re.compile(r"(?i)<\s*script\b[^>]*>"),
    re.compile(r"(?i)<\s*/?\s*(?:iframe|object|embed|svg|style)\b[^>]*>"),
    re.compile(r"(?i)\bon[a-z]+\s*="),
    re.compile(r"(?i)javascript\s*:"),
    re.compile(r"(?i)vbscript\s*:"),
)


def get_bridge_secret() -> bytes:
    """Return shared bridge HMAC secret from env or CSPRNG local vault (zero hardcoded fallback)."""
    return get_bridge_hmac_secret()


def validate_bridge_url(url: str) -> str:
    """Strict outbound SSRF allowlist: permits ONLY local Complaint Pulse (:8000) & NexoraMail (:8080)."""
    raw = str(url or "").strip()
    if not raw:
        raise ValueError("SSRF_BLOCKED: empty target URL")
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"SSRF_BLOCKED: disallowed URL scheme '{parsed.scheme}'")
    if parsed.username or parsed.password:
        raise ValueError("SSRF_BLOCKED: URL credentials forbidden")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError("SSRF_BLOCKED: missing hostname")
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_link_local or ip.is_multicast or ip.is_reserved:
            raise ValueError(f"SSRF_BLOCKED: forbidden IP class {host}")
    except ValueError as exc:
        if "SSRF_BLOCKED" in str(exc):
            raise
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    if (host, int(port)) not in get_allowed_bridge_hosts():
        raise ValueError(f"SSRF_BLOCKED: destination '{host}:{port}' not in bridge allowlist")
    return raw


def sign_bridge_payload(raw_body: bytes, timestamp: int | None = None, secret: bytes | None = None) -> tuple[str, str]:
    """Return (timestamp_str, hex_hmac_sha256) signing f'{ts}.{raw_body}'."""
    ts = int(time.time()) if timestamp is None else int(timestamp)
    key = get_bridge_secret() if secret is None else secret
    msg = f"{ts}.".encode("ascii") + raw_body
    sig = hmac.new(key, msg, hashlib.sha256).hexdigest()
    return str(ts), sig


def sign_bridge_payload_v2(
    raw_body: bytes,
    *,
    timestamp: int | None = None,
    nonce: str | None = None,
    secret: bytes | None = None,
) -> tuple[str, str, str]:
    """Return (timestamp_str, nonce_str, hex_hmac_sha256) signing f'{ts}.{nonce}.{raw_body}'."""
    import uuid

    ts = int(time.time()) if timestamp is None else int(timestamp)
    nc = str(uuid.uuid4()) if nonce is None else str(nonce)
    key = get_bridge_secret() if secret is None else secret
    msg = f"{ts}.{nc}.".encode("ascii") + raw_body
    sig = hmac.new(key, msg, hashlib.sha256).hexdigest()
    return str(ts), nc, sig


def verify_bridge_signature_nonce(
    conn: sqlite3.Connection | None,
    raw_body: bytes,
    timestamp_hdr: str | None,
    nonce_hdr: str | None,
    signature_hdr: str | None,
    *,
    now_ts: float | None = None,
    max_skew_seconds: int = BRIDGE_MAX_SKEW_SECONDS,
    secret: bytes | None = None,
) -> tuple[bool, str]:
    """Verify HMAC-SHA256 bridge headers + ±60s skew + persistent SQLite replay nonce defense."""
    if not timestamp_hdr or not signature_hdr:
        return False, "missing_hmac_headers"
    ts_s = timestamp_hdr.strip()
    sig = signature_hdr.strip().lower()
    if not ts_s.isdigit():
        return False, "invalid_hmac_timestamp"
    ts = int(ts_s)
    now = float(time.time()) if now_ts is None else float(now_ts)
    if abs(now - ts) > int(max_skew_seconds):
        return False, "BRIDGE_TIMESTAMP_EXPIRED"
    key = get_bridge_secret() if secret is None else secret

    if nonce_hdr is not None and nonce_hdr.strip() != "":
        nc = nonce_hdr.strip()
        if len(nc) < 16:
            return False, "invalid_bridge_nonce"
        msg = f"{ts}.{nc}.".encode("ascii") + raw_body
        expected = hmac.new(key, msg, hashlib.sha256).hexdigest().lower()
        if not hmac.compare_digest(sig, expected):
            return False, "invalid_hmac_signature"
        if conn is not None:
            now_i = int(now)
            conn.execute("DELETE FROM bridge_used_nonces WHERE expires_at < ?;", (now_i,))
            existing = conn.execute("SELECT 1 FROM bridge_used_nonces WHERE nonce = ?;", (nc,)).fetchone()
            if existing is not None:
                return False, "BRIDGE_REPLAY_DETECTED"
            conn.execute(
                "INSERT INTO bridge_used_nonces (nonce, expires_at) VALUES (?, ?);",
                (nc, now_i + 600),
            )
            # Keep legacy table pruned for clean compatibility
            try:
                conn.execute("DELETE FROM bridge_nonces WHERE seen_at < ?;", (now - 600.0,))
                conn.execute("INSERT OR IGNORE INTO bridge_nonces (nonce, seen_at) VALUES (?, ?);", (nc, now))
            except Exception:
                pass
        return True, "ok"

    # Legacy v1 fallback without nonce (f'{ts}.{raw_body}') for backward-compatible live smoke probe
    msg = f"{ts}.".encode("ascii") + raw_body
    expected = hmac.new(key, msg, hashlib.sha256).hexdigest().lower()
    if not hmac.compare_digest(sig, expected):
        return False, "invalid_hmac_signature"
    return True, "ok"


def validate_attachment_safety(
    raw_name: str | None,
    content_bytes: bytes | None = None,
) -> tuple[bool, str, str]:
    """Firewall against path traversal, BiDi spoofing, double extensions, unsafe exts & magic-byte mismatch.

    Returns (ok, reason_code_or_message, sanitized_name).
    """
    if raw_name is None or not str(raw_name).strip():
        return True, "ok", ""
    original = str(raw_name)
    if "\x00" in original or any(ord(ch) < 32 for ch in original):
        return False, "UNSAFE_ATTACHMENT: control character or null byte in filename", ""
    if _BIDI_OVERRIDE_RE.search(original):
        return False, "UNSAFE_ATTACHMENT: Unicode BiDi override spoofing character detected", ""
    if ".." in original or "/" in original or "\\" in original:
        return False, "UNSAFE_ATTACHMENT: path traversal sequence forbidden in filename", ""
    clean = original.strip(" .")
    clean = re.sub(r"[\r\n\t<>:\"|?*]", "_", clean)[:180]
    if not clean:
        return False, "UNSAFE_ATTACHMENT: empty filename after sanitization", ""

    lower = clean.lower()
    parts = lower.split(".")
    if len(parts) < 2:
        return False, "UNSAFE_ATTACHMENT: missing file extension", ""
    ext = "." + parts[-1]
    if ext not in ALLOWED_ATTACHMENT_EXTS:
        return False, f"UNSAFE_ATTACHMENT: extension '{ext}' not in allowlist", ""
    # Block dangerous double extensions such as report.exe.pdf or payroll.pdf.exe
    for mid in parts[1:-1]:
        if f".{mid}" in DANGEROUS_EXTENSIONS:
            return False, f"UNSAFE_ATTACHMENT: dangerous double extension '.{mid}{ext}' blocked", ""

    if content_bytes is not None and len(content_bytes) > 0:
        if ext == ".pdf" and not content_bytes.startswith(b"%PDF-"):
            return False, "UNSAFE_ATTACHMENT: PDF magic-byte mismatch", ""
        if ext == ".png" and not content_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
            return False, "UNSAFE_ATTACHMENT: PNG magic-byte mismatch", ""
        if ext in (".jpg", ".jpeg") and not content_bytes.startswith(b"\xff\xd8\xff"):
            return False, "UNSAFE_ATTACHMENT: JPEG magic-byte mismatch", ""
        if ext in (".txt", ".log", ".csv", ".json"):
            try:
                txt = content_bytes.decode("utf-8")
            except UnicodeDecodeError:
                return False, "UNSAFE_ATTACHMENT: non-UTF8 text attachment blocked", ""
            if check_xss_payload(txt):
                return False, "UNSAFE_ATTACHMENT: active HTML/script payload inside text attachment", ""

    return True, "ok", clean


def sanitize_attachment_name(raw_name: str | None) -> str | None:
    """Strip path traversal, BiDi overrides, backslashes, null bytes, and clamp filename <= 180 chars."""
    if raw_name is None:
        return None
    s = _BIDI_OVERRIDE_RE.sub("", str(raw_name)).replace("\x00", "").replace("\\", "/")
    if not s.strip():
        return None
    base = s.rsplit("/", 1)[-1]
    base = base.replace("..", "").strip(" .")
    base = re.sub(r"[\r\n\t<>:\"|?*]", "_", base)
    if not base:
        return None
    return base[:180]


_STRICT_XSS_CHECK_RE = re.compile(
    r"(?i)("
    r"<\s*/?\s*(?:script|iframe|object|embed|svg|math|form|link|meta|style)\b"
    r"|javascript\s*:"
    r"|vbscript\s*:"
    r"|data\s*:\s*text/html"
    r"|\bon(?:error|load|click|mouseover|focus|blur|submit|input|change|toggle|animationstart)\s*="
    r")"
)
_TEMPLATE_INJECTION_RE = re.compile(r"(\{\{.*?\}\}|\$\{.*?\}|\{%.*?%\})")


def check_xss_payload(text: str | None) -> bool:
    """Return True if text contains XSS, inline event handler, active tag, or template injection payload."""
    if not text:
        return False
    s = str(text)
    return _STRICT_XSS_CHECK_RE.search(s) is not None or _TEMPLATE_INJECTION_RE.search(s) is not None


def check_template_injection(text: str | None) -> bool:
    if not text:
        return False
    return _TEMPLATE_INJECTION_RE.search(str(text)) is not None


def check_mass_assignment(raw_obj: Any, *, forbidden_keys: frozenset[str] = FORBIDDEN_MASS_ASSIGN_KEYS) -> str | None:
    """Return the first forbidden privilege-escalation key found in a JSON mutation body, or None."""
    if not isinstance(raw_obj, dict):
        return None
    for k in raw_obj.keys():
        if str(k).strip().lower() in forbidden_keys:
            return str(k)
    return None


def sanitize_csv_cell(value: Any) -> str:
    """Neutralize Excel/LibreOffice CSV formula injection (=, +, -, @, TAB, CR)."""
    s = "" if value is None else str(value)
    if s and s[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + s
    return s


def validate_json_structure(obj: Any, *, max_depth: int = 12, max_array_len: int = 500) -> tuple[bool, str]:
    """Iterative JSON nesting-depth & array-length DoS bomb guard (zero recursion overflow risk)."""
    stack: list[tuple[Any, int]] = [(obj, 1)]
    while stack:
        cur, depth = stack.pop()
        if depth > max_depth:
            return False, f"JSON nesting depth exceeds limit ({max_depth})"
        if isinstance(cur, dict):
            for v in cur.values():
                if isinstance(v, (dict, list)):
                    stack.append((v, depth + 1))
        elif isinstance(cur, list):
            if len(cur) > max_array_len:
                return False, f"JSON array length exceeds limit ({max_array_len})"
            for v in cur:
                if isinstance(v, (dict, list)):
                    stack.append((v, depth + 1))
    return True, "ok"


def verify_bridge_signature(
    raw_body: bytes,
    timestamp_hdr: str | None,
    signature_hdr: str | None,
    *,
    now_ts: int | None = None,
    max_skew_seconds: int = BRIDGE_MAX_SKEW_SECONDS,
    secret: bytes | None = None,
) -> tuple[bool, str]:
    """Verify HMAC-SHA256 bridge headers with replay protection."""
    if not timestamp_hdr or not signature_hdr:
        return False, "missing_hmac_headers"
    ts_s = timestamp_hdr.strip()
    sig = signature_hdr.strip().lower()
    if not ts_s.isdigit():
        return False, "invalid_hmac_timestamp"
    ts = int(ts_s)
    now = int(time.time()) if now_ts is None else int(now_ts)
    if abs(now - ts) > int(max_skew_seconds):
        return False, "expired_hmac_timestamp"
    key = get_bridge_secret() if secret is None else secret
    msg = f"{ts}.".encode("ascii") + raw_body
    expected = hmac.new(key, msg, hashlib.sha256).hexdigest().lower()
    if not hmac.compare_digest(sig, expected):
        return False, "invalid_hmac_signature"
    return True, "ok"


def detect_and_sanitize_adversarial(subject: str | None, body: str | None) -> dict[str, Any]:
    """Escape raw HTML/XSS scripts and detect prompt-injection / routing-manipulation attacks."""
    raw_s = str(subject or "")
    raw_b = str(body or "")
    combined_low = f"{raw_s}\n{raw_b}".lower()

    matched_injections = [p for p in _PROMPT_INJECTION_PATTERNS if p in combined_low]
    xss_hits = sum(1 for pat in _XSS_PATTERNS if pat.search(raw_s) or pat.search(raw_b))

    def _clean(txt: str) -> str:
        if xss_hits == 0 and "<" not in txt and ">" not in txt:
            return txt
        cleaned = txt
        for pat in _XSS_PATTERNS:
            cleaned = pat.sub("[BLOCKED_ACTIVE_CONTENT]", cleaned)
        if "<" in cleaned or ">" in cleaned:
            cleaned = html.escape(cleaned, quote=False)
        return cleaned

    return {
        "sanitized_subject": _clean(raw_s),
        "sanitized_body": _clean(raw_b),
        "injection_detected": len(matched_injections) > 0,
        "injection_triggers": matched_injections,
        "xss_detected": xss_hits > 0,
        "xss_hit_count": xss_hits,
    }


def ensure_security_tables(conn: sqlite3.Connection) -> None:
    """Create session/lockout tables and safely add hash-chain columns to audit_events."""
    for ddl in _SECURITY_DDL:
        conn.execute(ddl)

    # Non-destructively upgrade audit_events with prev_hash & row_hash if missing
    tbl = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='audit_events';"
    ).fetchone()
    if tbl is not None:
        cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(audit_events);").fetchall()}
        if "prev_hash" not in cols:
            conn.execute("ALTER TABLE audit_events ADD COLUMN prev_hash TEXT DEFAULT 'GENESIS';")
        if "row_hash" not in cols:
            conn.execute("ALTER TABLE audit_events ADD COLUMN row_hash TEXT;")

    # Non-destructively add attachment metadata columns to ticket_enterprise_meta if missing
    mtbl = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='ticket_enterprise_meta';"
    ).fetchone()
    if mtbl is not None:
        mcols = {str(r[1]) for r in conn.execute("PRAGMA table_info(ticket_enterprise_meta);").fetchall()}
        if "attachment_name" not in mcols:
            conn.execute("ALTER TABLE ticket_enterprise_meta ADD COLUMN attachment_name TEXT;")
        if "attachment_notes" not in mcols:
            conn.execute("ALTER TABLE ticket_enterprise_meta ADD COLUMN attachment_notes TEXT;")
        for col_name, col_type in (
            ("approved_by", "TEXT"),
            ("approved_at", "TEXT"),
            ("approved_reply_body", "TEXT"),
            ("resolved_by", "TEXT"),
            ("resolved_at", "TEXT"),
            ("resolution_note", "TEXT"),
            ("escalated_by", "TEXT"),
            ("escalation_note", "TEXT"),
            ("suggested_department", "TEXT"),
            ("delivery_status", "TEXT DEFAULT 'NOT_SENT'"),
            ("quarantine_category", "TEXT DEFAULT ''"),
            ("quarantine_reason", "TEXT DEFAULT ''"),
            ("in_domain_prob", "REAL DEFAULT 1.0"),
            ("ood_signals_json", "TEXT DEFAULT '{}'"),
        ):
            if col_name not in mcols:
                conn.execute(f"ALTER TABLE ticket_enterprise_meta ADD COLUMN {col_name} {col_type};")


def compute_audit_row_hash(
    *,
    prev_hash: str,
    timestamp: str,
    actor_name: str,
    event_type: str,
    target_id: str | None,
    outcome: str,
    summary: str,
) -> str:
    """HMAC-SHA256 keyed audit chain entry hash (unforgeable without CP_AUDIT_HMAC_KEY)."""
    payload = f"{prev_hash}|{timestamp}|{actor_name}|{event_type}|{target_id or ''}|{outcome}|{summary}"
    return hmac.new(get_audit_hmac_key(), payload.encode("utf-8"), hashlib.sha256).hexdigest()


def drop_audit_immutability_triggers(conn: sqlite3.Connection) -> None:
    conn.execute("DROP TRIGGER IF EXISTS trg_audit_no_update;")
    conn.execute("DROP TRIGGER IF EXISTS trg_audit_no_delete;")


def install_audit_immutability_triggers(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TRIGGER IF NOT EXISTS trg_audit_no_update
        BEFORE UPDATE ON audit_events
        BEGIN
            SELECT RAISE(ABORT, 'AUDIT_LOG_IMMUTABLE');
        END;
        """
    )
    conn.execute(
        """
        CREATE TRIGGER IF NOT EXISTS trg_audit_no_delete
        BEFORE DELETE ON audit_events
        BEGIN
            SELECT RAISE(ABORT, 'AUDIT_LOG_IMMUTABLE');
        END;
        """
    )


def check_audit_triggers_active(conn: sqlite3.Connection) -> bool:
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='trigger' AND tbl_name='audit_events';"
    ).fetchall()
    names = {str(r[0]) for r in rows}
    return {"trg_audit_no_update", "trg_audit_no_delete"}.issubset(names)


def verify_audit_chain(conn: sqlite3.Connection) -> dict[str, Any]:
    """Walk the entire HMAC-SHA256 audit_events chain AND verify active SQLite immutability triggers."""
    triggers_active = check_audit_triggers_active(conn)
    rows = conn.execute(
        """
        SELECT id, timestamp, actor_name, event_type, target_id, outcome, summary, prev_hash, row_hash
        FROM audit_events
        ORDER BY id ASC;
        """
    ).fetchall()
    expected_prev = "GENESIS"
    latest_hash = "GENESIS"
    for r in rows:
        rh = r["row_hash"]
        ph = str(r["prev_hash"] or "GENESIS")
        if rh is None or str(rh) == "":
            return {
                "intact": False,
                "hmac_verified": False,
                "triggers_active": triggers_active,
                "total_events": len(rows),
                "broken_event_id": int(r["id"]),
                "reason": "missing_row_hash",
                "latest_hash": latest_hash,
            }
        # Allow GENESIS_RESET anchor rows emitted after an atomic Admin reset
        if str(r["event_type"]) == "GENESIS_RESET":
            expected_prev = ph
        elif ph != expected_prev:
            return {
                "intact": False,
                "hmac_verified": False,
                "triggers_active": triggers_active,
                "total_events": len(rows),
                "broken_event_id": int(r["id"]),
                "reason": "prev_hash_mismatch",
                "latest_hash": latest_hash,
            }
        recomputed = compute_audit_row_hash(
            prev_hash=ph,
            timestamp=str(r["timestamp"]),
            actor_name=str(r["actor_name"]),
            event_type=str(r["event_type"]),
            target_id=r["target_id"],
            outcome=str(r["outcome"]),
            summary=str(r["summary"]),
        )
        if not hmac.compare_digest(str(rh), recomputed):
            return {
                "intact": False,
                "hmac_verified": False,
                "triggers_active": triggers_active,
                "total_events": len(rows),
                "broken_event_id": int(r["id"]),
                "reason": "row_hash_mismatch",
                "latest_hash": latest_hash,
            }
        expected_prev = str(rh)
        latest_hash = str(rh)

    return {
        "intact": bool(triggers_active),
        "hmac_verified": True,
        "triggers_active": triggers_active,
        "total_events": len(rows),
        "broken_event_id": None,
        "reason": "ok" if triggers_active else "triggers_missing",
        "latest_hash": latest_hash,
    }


def backfill_missing_audit_hashes(conn: sqlite3.Connection) -> int:
    """Upgrade legacy SHA-256 or missing audit_events hashes to keyed HMAC-SHA256 & install triggers."""
    rows = conn.execute(
        """
        SELECT id, timestamp, actor_name, event_type, target_id, outcome, summary, prev_hash, row_hash
        FROM audit_events
        ORDER BY id ASC;
        """
    ).fetchall()
    prev = "GENESIS"
    updates: list[tuple[str, str, int]] = []
    for r in rows:
        expected_prev = "GENESIS" if str(r["event_type"]) == "GENESIS_RESET" else prev
        new_hash = compute_audit_row_hash(
            prev_hash=expected_prev,
            timestamp=str(r["timestamp"]),
            actor_name=str(r["actor_name"]),
            event_type=str(r["event_type"]),
            target_id=r["target_id"],
            outcome=str(r["outcome"]),
            summary=str(r["summary"]),
        )
        if not r["row_hash"] or str(r["prev_hash"] or "") != expected_prev or not hmac.compare_digest(str(r["row_hash"]), new_hash):
            updates.append((expected_prev, new_hash, int(r["id"])))
        prev = new_hash
    if updates:
        drop_audit_immutability_triggers(conn)
        for ph, rh, rid in updates:
            conn.execute(
                "UPDATE audit_events SET prev_hash = ?, row_hash = ? WHERE id = ?;",
                (ph, rh, rid),
            )
    install_audit_immutability_triggers(conn)
    return len(updates)


def _hash_meta(value: str | None) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def register_active_session(
    conn: sqlite3.Connection,
    *,
    jti: str,
    username: str,
    officer_id: str,
    expires_at: int,
    role: str = "OFFICER",
    client_ip: str = "",
    user_agent: str = "",
    now_ts: int | None = None,
) -> None:
    now = int(time.time()) if now_ts is None else int(now_ts)
    ip_h = _hash_meta(client_ip)
    ua_h = _hash_meta(user_agent)
    conn.execute(
        """
        INSERT OR REPLACE INTO auth_sessions
            (jti, username, role, issued_at, last_seen_at, expires_at, ip_hash, ua_hash, revoked_at, revoke_reason)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL);
        """,
        (str(jti), str(username), str(role), now, now, int(expires_at), ip_h, ua_h),
    )
    # Mirror in legacy active_sessions for compatibility
    try:
        conn.execute(
            """
            INSERT OR REPLACE INTO active_sessions (jti, username, officer_id, issued_at, last_activity_at, expires_at)
            VALUES (?, ?, ?, ?, ?, ?);
            """,
            (str(jti), str(username), str(officer_id), now, now, int(expires_at)),
        )
    except Exception:
        pass


def check_and_touch_session(
    conn: sqlite3.Connection,
    *,
    jti: str,
    idle_timeout_seconds: int = IDLE_TIMEOUT_SECONDS,
    now_ts: int | None = None,
) -> tuple[bool, str]:
    """Return (ok, reason). Enforces persistent revocation + 30m idle timeout + 4h absolute TTL."""
    now = int(time.time()) if now_ts is None else int(now_ts)
    row = conn.execute(
        "SELECT last_seen_at, expires_at, revoked_at FROM auth_sessions WHERE jti = ?;",
        (str(jti),),
    ).fetchone()
    if row is not None:
        if row["revoked_at"] is not None:
            return False, "TOKEN_REVOKED"
        if now >= int(row["expires_at"]):
            conn.execute(
                "UPDATE auth_sessions SET revoked_at = ?, revoke_reason = 'TTL_EXPIRED' WHERE jti = ?;",
                (now, str(jti)),
            )
            return False, "SESSION_EXPIRED"
        if (now - int(row["last_seen_at"])) > int(idle_timeout_seconds):
            conn.execute(
                "UPDATE auth_sessions SET revoked_at = ?, revoke_reason = 'IDLE_TIMEOUT' WHERE jti = ?;",
                (now, str(jti)),
            )
            return False, "SESSION_IDLE_EXPIRED"
        # Throttle last_seen_at DB writes to once per 60s to prevent SQLite lock contention under burst traffic
        if (now - int(row["last_seen_at"])) >= SESSION_TOUCH_THROTTLE_SECONDS:
            conn.execute(
                "UPDATE auth_sessions SET last_seen_at = ? WHERE jti = ?;",
                (now, str(jti)),
            )
        return True, "ok"

    # Legacy fallback for active_sessions rows created pre-v3.8
    lrow = conn.execute(
        "SELECT last_activity_at, expires_at FROM active_sessions WHERE jti = ?;",
        (str(jti),),
    ).fetchone()
    if lrow is None:
        return True, "untracked"
    if now >= int(lrow["expires_at"]):
        return False, "SESSION_EXPIRED"
    if (now - int(lrow["last_activity_at"])) > int(idle_timeout_seconds):
        return False, "SESSION_IDLE_EXPIRED"
    conn.execute(
        "UPDATE active_sessions SET last_activity_at = ? WHERE jti = ?;",
        (now, str(jti)),
    )
    return True, "ok"


def revoke_session_by_jti(conn: sqlite3.Connection, jti: str, *, reason: str = "ADMIN_REVOKED") -> bool:
    now = int(time.time())
    cur = conn.execute(
        "UPDATE auth_sessions SET revoked_at = ?, revoke_reason = ? WHERE jti = ? AND revoked_at IS NULL;",
        (now, str(reason)[:64], str(jti)),
    )
    try:
        conn.execute(
            "INSERT OR REPLACE INTO revoked_tokens (jti, officer_id, revoked_at, expires_at) VALUES (?, ?, ?, ?);",
            (str(jti), "revoked", utc_now_z(), now + 86400),
        )
    except Exception:
        pass
    return cur.rowcount > 0


def revoke_all_user_sessions(conn: sqlite3.Connection, username: str, *, reason: str = "LOGOUT_ALL") -> int:
    now = int(time.time())
    rows = conn.execute(
        "SELECT jti, expires_at FROM auth_sessions WHERE username = ? AND revoked_at IS NULL;",
        (str(username),),
    ).fetchall()
    conn.execute(
        "UPDATE auth_sessions SET revoked_at = ?, revoke_reason = ? WHERE username = ? AND revoked_at IS NULL;",
        (now, str(reason)[:64], str(username)),
    )
    for r in rows:
        try:
            conn.execute(
                "INSERT OR REPLACE INTO revoked_tokens (jti, officer_id, revoked_at, expires_at) VALUES (?, ?, ?, ?);",
                (str(r["jti"]), str(username), utc_now_z(), int(r["expires_at"])),
            )
        except Exception:
            pass
    return len(rows)


def list_active_sessions(conn: sqlite3.Connection, *, now_ts: int | None = None) -> list[dict[str, Any]]:
    now = int(time.time()) if now_ts is None else int(now_ts)
    rows = conn.execute(
        """
        SELECT jti, username, role, issued_at, last_seen_at, expires_at, ip_hash, ua_hash, revoked_at, revoke_reason
        FROM auth_sessions
        WHERE expires_at > ? AND revoked_at IS NULL
        ORDER BY last_seen_at DESC
        LIMIT 100;
        """,
        (now,),
    ).fetchall()
    out: list[dict[str, Any]] = []
    for r in rows:
        idle_s = max(0, now - int(r["last_seen_at"]))
        status = "IDLE_EXPIRED" if idle_s > IDLE_TIMEOUT_SECONDS else "ACTIVE"
        out.append(
            {
                "jti": str(r["jti"]),
                "username": str(r["username"]),
                "role": str(r["role"]),
                "issued_at": datetime.fromtimestamp(int(r["issued_at"]), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "last_seen_at": datetime.fromtimestamp(int(r["last_seen_at"]), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "expires_at": datetime.fromtimestamp(int(r["expires_at"]), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "ip_hash": str(r["ip_hash"] or ""),
                "ua_hash": str(r["ua_hash"] or ""),
                "idle_seconds": idle_s,
                "status": status,
            }
        )
    return out


def check_login_lockout_db(
    conn: sqlite3.Connection,
    username: str,
    client_ip: str,
    *,
    now_ts: int | None = None,
) -> tuple[bool, int]:
    now = int(time.time()) if now_ts is None else int(now_ts)
    uname = str(username).strip().lower()
    ip = str(client_ip).strip()
    # Check BOTH exact (username, ip) AND global per-username ('*') lockout so X-Forwarded-For rotation cannot bypass!
    rows = conn.execute(
        "SELECT client_ip, locked_until FROM auth_lockouts WHERE username = ? AND client_ip IN (?, '*');",
        (uname, ip),
    ).fetchall()
    max_rem = 0
    for row in rows:
        until = int(row["locked_until"])
        if now >= until:
            conn.execute(
                "DELETE FROM auth_lockouts WHERE username = ? AND client_ip = ?;",
                (uname, str(row["client_ip"])),
            )
        else:
            max_rem = max(max_rem, until - now)
    if max_rem > 0:
        return True, max(1, max_rem)
    return False, 0


def record_failed_login_db(
    conn: sqlite3.Connection,
    username: str,
    client_ip: str,
    *,
    max_failures: int = BRUTE_FORCE_MAX_FAILURES,
    window_seconds: int = BRUTE_FORCE_WINDOW_SECONDS,
    lockout_seconds: int = BRUTE_FORCE_LOCKOUT_SECONDS,
    now_ts: int | None = None,
) -> tuple[bool, int]:
    now = int(time.time()) if now_ts is None else int(now_ts)
    uname = str(username).strip().lower()
    ip = str(client_ip).strip()
    cutoff = now - int(window_seconds)
    conn.execute("DELETE FROM auth_failed_attempts WHERE attempted_at < ?;", (cutoff,))
    conn.execute(
        "INSERT INTO auth_failed_attempts (username, client_ip, attempted_at) VALUES (?, ?, ?);",
        (uname, ip, now),
    )
    cnt_ip = int(
        conn.execute(
            "SELECT COUNT(*) FROM auth_failed_attempts WHERE username = ? AND client_ip = ? AND attempted_at >= ?;",
            (uname, ip, cutoff),
        ).fetchone()[0]
    )
    cnt_user = int(
        conn.execute(
            "SELECT COUNT(*) FROM auth_failed_attempts WHERE username = ? AND attempted_at >= ?;",
            (uname, cutoff),
        ).fetchone()[0]
    )
    if cnt_ip >= int(max_failures) or cnt_user >= int(max_failures):
        until = now + int(lockout_seconds)
        conn.execute(
            "INSERT OR REPLACE INTO auth_lockouts (username, client_ip, locked_until) VALUES (?, ?, ?);",
            (uname, ip, until),
        )
        conn.execute(
            "INSERT OR REPLACE INTO auth_lockouts (username, client_ip, locked_until) VALUES (?, '*', ?);",
            (uname, until),
        )
        return True, int(lockout_seconds)
    return False, 0


def clear_failed_logins_db(conn: sqlite3.Connection, username: str, client_ip: str) -> None:
    uname = str(username).strip().lower()
    ip = str(client_ip).strip()
    conn.execute("DELETE FROM auth_failed_attempts WHERE username = ?;", (uname,))
    conn.execute("DELETE FROM auth_lockouts WHERE username = ? AND client_ip IN (?, '*');", (uname, ip))


def utc_now_z() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# --- Stage 0 & Stage 2: Unicode Normalization & Deterministic Gibberish/Noise Firewall ---

_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
_URL_STRIP_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
_EMAIL_STRIP_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_UUID_STRIP_RE = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I)
_TICKET_ID_STRIP_RE = re.compile(r"#?CP-\d+", re.I)
_PATH_STRIP_RE = re.compile(r"(?:[A-Za-z]:\\|/(?:var|etc|usr|opt|home|tmp|app|srv|lib)/)[\w./\\-]+")
_HEX_ERR_RE = re.compile(r"^0x[0-9a-fA-F]{4,}$")
_SNAKE_CODE_RE = re.compile(r"^[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]{2,}$")
_DOTTED_EXC_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z0-9_]+){1,}$")
_CAMEL_TECH_RE = re.compile(r"^[A-Z][a-z]+[A-Z][A-Za-z0-9]*(?:Error|Exception|Timeout|Pool|Client|Server|Service|Manager|Handler|SQL|API|DB)?$")
_KNOWN_EXT_RE = re.compile(r"^[A-Za-z0-9._/\\-]+\.(?:pdf|png|jpe?g|log|csv|xlsx?|json|ya?ml|xml|txt|py|tsx?|jsx?|js|sql|conf|ini|cfg|sh|ps1|exe|dll|zip|tar|gz|docx?)$", re.I)
_EMOJI_RE = re.compile(r"[\U0001F000-\U0001FFFF\u2600-\u27BF\uFE0F]")
_REPEAT_5_RE = re.compile(r"(.)\1{4,}")
_RUN_4_RE = re.compile(r"(.)\1{3,}")
_CONS_5_RE = re.compile(r"[bcdfghjklmnpqrstvwxyz]{5,}", re.I)
_VOWELS = frozenset("aeiouAEIOU")

CRITICAL_DOMAIN_TOKENS: frozenset[str] = frozenset(
    {
        "vpn", "mfa", "2fa", "sso", "upi", "neft", "imps", "gst", "tds", "erp", "sap", "hrms",
        "wifi", "wi-fi", "lan", "dns", "okta", "jira", "outlook", "teams", "bitlocker",
        "salary", "payroll", "payslip", "refund", "invoice", "billing", "phishing", "malware",
        "ransomware", "breach", "password", "login", "locked", "500", "502", "503", "403", "404",
        "ac", "hvac", "chair", "desk", "cab", "shuttle", "cafeteria", "leave", "bonafide",
        "reimbursement", "hacked", "trojan", "firewall", "network", "email", "laptop", "port",
        "maternity", "paternity", "parental", "attendance", "wfh",
    }
)

_SAFE_TECH_ACRONYMS: frozenset[str] = frozenset(
    {
        "https", "ngrx", "splunk", "pgsql", "crypt", "syncs", "hrms", "pkcs", "smtp", "ldap",
        "saml", "oauth", "mssql", "mysql", "nginx", "http", "ipsec", "dhcp", "mpls", "vlan",
        "cidr", "sftp", "ssh", "tls", "ssl", "jwt", "csrf", "cors", "postgresql", "fastapi",
        "python", "uvicorn", "sqlite", "kubectl", "docker", "grpc", "json", "yaml", "html",
        "nullpointerexception", "keyerror", "typeerror", "valueerror", "runtimeerror",
        "timeout", "anyconnect", "kerberos", "ntlm", "rdp", "smb", "icmp", "bgp", "ospf",
        "docker-compose.yml", "requirements.txt", "package.json",
    }
)

_PROMO_SPAM_PATTERNS: tuple[tuple[re.Pattern[str], float], ...] = (
    (re.compile(r"(?i)\bflat\s+\d+%\s+off\b"), 0.70),
    (re.compile(r"(?i)\b(?:up\s+to\s+)?\d{2}%\s+off\b"), 0.55),
    (re.compile(r"(?i)\blimited\s+time\s+offer\b"), 0.65),
    (re.compile(r"(?i)\bwin\s+a?\s*free\b"), 0.80),
    (re.compile(r"(?i)\bclick\s+here\s+to\s+(?:claim|buy|win)\b"), 0.80),
    (re.compile(r"(?i)\bbuy\s+now\b"), 0.55),
    (re.compile(r"(?i)\bpromo\s+code\b"), 0.70),
    (re.compile(r"(?i)\bdiscount\s+coupon\b"), 0.75),
    (re.compile(r"(?i)\binstant\s+(?:pre-?approved\s+)?personal\s+loan\b"), 0.90),
    (re.compile(r"(?i)\bpre-?approved\s+(?:personal\s+)?loan\b"), 0.85),
    (re.compile(r"(?i)\bfor\s+salaried\s+employees\b.*\bloan\b|\bloan\b.*\bfor\s+salaried\s+employees\b"), 0.85),
    (re.compile(r"(?i)\bcashback\s+(?:offer|refund|reward)\b|\b100%\s+cashback\b"), 0.80),
    (re.compile(r"(?i)\bmega\s+(?:summer\s+|festive\s+|flash\s+)?(?:sale|discount)\b"), 0.75),
    (re.compile(r"(?i)\bzero\s+down\s+payment\b"), 0.80),
    (re.compile(r"(?i)\bcrypto\s+airdrop\b"), 0.90),
    (re.compile(r"(?i)\bguaranteed\s+returns?\b"), 0.80),
    (re.compile(r"(?i)\bcall\s+(?:now|me)\s+to\s+buy\b|\bcall\s+now\b.*\bdiscount\b"), 0.75),
    (re.compile(r"(?i)\bsingle\s+owner\b.*\b(?:mileage|condition|call)\b"), 0.85),
    (re.compile(r"(?i)\b2bhk\s+flatmate\b|\b1bhk\s+apartment\b"), 0.85),
    (re.compile(r"(?i)\bfor\s+sale\b.*\bcall\b|\bselling\s+my\s+20\d\d\b"), 0.80),
    (re.compile(r"(?i)\bavailable\s+for\s+pickup\b.*\bcall\b|\bused\s+[\w\s]{2,35}\bavailable\s+for\s+pickup\b"), 0.80),
    (re.compile(r"(?i)\btoday\s+only!\b|\bfree\s+installation\s+call\s+now\b"), 0.70),
    (re.compile(r"(?i)\bflash\s+sale\b|\bclearance\s+sale\b"), 0.70),
    (re.compile(r"(?i)\bcongratulations!\s*win\b"), 0.85),
)

_KEYBOARD_WALKS: tuple[str, ...] = (
    "asdfg", "qwerty", "zxcvb", "hjkl", "qazwsx", "uiop", "fghj", "vbnm",
    "plmkoi", "1234567890", "asdfgh", "zxcvbn", "jkl;", "mnbvc", "poiuyt",
    "lorem ipsum", "foo bar baz",
)

_TRIVIAL_NOISE_WORDS: frozenset[str] = frozenset(
    {
        "hi", "hello", "hey", "yo", "gm", "gn", "good", "morning", "night", "evening", "afternoon",
        "thanks", "thank", "you", "ok", "okay", "k", "test", "testing", "check", "checking",
        "lol", "lmao", "rofl", "bro", "machan", "da", "dei", "bye", "hbd", "happy", "birthday",
        "congrats", "congratulations", "nice", "cool", "super", "same", "everyone", "all",
        "sir", "madam", "mam", "boss", "buddy", "friend", "please", "pls", "ping", "pong",
        "123", "1234", "abc", "xyz", "hii", "hiii", "heyy", "heyyy", "haha", "hehe", "hahaha",
    }
)


def is_technical_token(tok: str) -> bool:
    """Return True if token is a legitimate technical identifier, stack trace, path, URL, email, or error code."""
    raw = tok.strip("()[]{}'\".,;:")
    if not raw:
        return False
    low = raw.lower()
    if low in _SAFE_TECH_ACRONYMS:
        return True
    if _URL_STRIP_RE.match(raw) or _EMAIL_STRIP_RE.match(raw) or _UUID_STRIP_RE.match(raw) or _TICKET_ID_STRIP_RE.match(raw):
        return True
    if _HEX_ERR_RE.match(raw) or _KNOWN_EXT_RE.match(raw):
        return True
    if re.match(r"^(?:[A-Za-z]:\\|/(?:var|etc|usr|opt|home|tmp|app|srv|lib)/)", raw):
        return True
    if _SNAKE_CODE_RE.match(raw):
        # Require at least one real-looking vowel-bearing or digit/short segment so dkh_qwv_BBBB isn't whitelisted
        parts = [p for p in raw.split("_") if p]
        if len(parts) >= 2 and all(len(p) <= 14 for p in parts):
            has_vow_or_num = sum(1 for p in parts if p.isdigit() or any(c in _VOWELS for c in p) or p.upper() in ("ERR", "HTTP", "TCP", "UDP", "SSL", "TLS", "DNS", "VPN", "SSO", "MFA", "DB", "SQL", "CPU", "MEM", "IO", "API", "ORA", "SYS", "SVC", "CFG", "PKG"))
            if has_vow_or_num >= max(1, len(parts) - 1):
                return True
    if _DOTTED_EXC_RE.match(raw):
        segs = raw.split(".")
        if len(segs) >= 2 and all(len(s) >= 2 and not _REPEAT_5_RE.search(s) for s in segs):
            return True
    if _CAMEL_TECH_RE.match(raw) and any(c in _VOWELS for c in raw):
        return True
    return False


def compute_promo_spam_score(text: str | None) -> float:
    """Return commercial/promotional/classifieds spam score in [0.0, 1.0]."""
    if not text:
        return 0.0
    score = 0.0
    hits = 0
    for pat, wt in _PROMO_SPAM_PATTERNS:
        if pat.search(text):
            score = max(score, wt) if hits == 0 else min(1.0, score + wt * 0.45)
            hits += 1
    return round(min(1.0, score), 4)


def normalize_input_text(text: str | None) -> str:
    """Stage 0: NFKC Unicode normalization + zero-width invisible character removal."""
    if not text:
        return ""
    norm = unicodedata.normalize("NFKC", str(text))
    return _ZERO_WIDTH_RE.sub("", norm)


def _strip_safe_tokens(text: str) -> str:
    s = _URL_STRIP_RE.sub(" ", text)
    s = _EMAIL_STRIP_RE.sub(" ", s)
    s = _UUID_STRIP_RE.sub(" ", s)
    s = _TICKET_ID_STRIP_RE.sub(" ", s)
    s = _PATH_STRIP_RE.sub(" ", s)
    kept = []
    for tok in s.split():
        if is_technical_token(tok):
            kept.append(" ")
        else:
            kept.append(tok)
    return " ".join(kept)


def _has_critical_domain_token(low_text: str) -> bool:
    tokens = set(re.findall(r"[a-z0-9-]+", low_text))
    if tokens & CRITICAL_DOMAIN_TOKENS:
        return True
    return "wi-fi" in low_text


def _bigram_burst(tok: str) -> bool:
    t = tok.lower()
    if len(t) < 8:
        return False
    counts: dict[str, int] = {}
    for i in range(len(t) - 1):
        bg = t[i : i + 2]
        if bg.isalpha():
            counts[bg] = counts.get(bg, 0) + 1
            if counts[bg] >= 4:
                return True
    return False


def _token_is_gibberish(tok: str) -> bool:
    if is_technical_token(tok):
        return False
    tl = tok.lower()
    if tl in _SAFE_TECH_ACRONYMS or tl in CRITICAL_DOMAIN_TOKENS:
        return False
    if len(tl) < 4:
        return False
    if _CONS_5_RE.search(tl):
        return True
    if len(tl) >= 10:
        vowels = sum(1 for c in tl if c in _VOWELS)
        v_ratio = vowels / len(tl)
        if v_ratio < 0.14 or v_ratio > 0.78:
            return True
        diversity = len(set(tl)) / len(tl)
        if diversity < 0.28:
            return True
    if _bigram_burst(tl):
        return True
    return False


def _check_segment_gibberish(raw_seg: str) -> tuple[bool, str, str, dict[str, Any]]:
    cleaned = _EMOJI_RE.sub(" ", _strip_safe_tokens(raw_seg))
    low = cleaned.lower()
    non_space = re.sub(r"\s+", "", cleaned)

    # Rule 2: Repeated char spam
    rep_run_chars = sum(len(m.group(0)) for m in _RUN_4_RE.finditer(non_space))
    rep_ratio = rep_run_chars / max(1, len(non_space))
    if _REPEAT_5_RE.search(non_space) or (len(non_space) >= 6 and rep_ratio >= 0.25):
        return (
            True,
            "REPEATED_CHAR_SPAM",
            "Blocked from auto-routing: Repeated character flood / spam pattern detected.",
            {"repeat_ratio": round(rep_ratio, 3), "len_non_space": len(non_space)},
        )

    # Rule 3a: Unbroken mixed random token >= 22 chars (technical tokens already stripped!)
    for tok in re.findall(r"\S+", cleaned):
        if is_technical_token(tok):
            continue
        if len(tok) >= 22 and not tok.startswith("[") and not tok.endswith("]"):
            if re.search(r"[;,.]", tok) or re.search(r"\d", tok) or _REPEAT_5_RE.search(tok) or _token_is_gibberish(re.sub(r"[^A-Za-z]", "", tok)):
                return (
                    True,
                    "KEYBOARD_SMASH",
                    "Blocked from auto-routing: Unbroken random / keyboard-smash token detected.",
                    {"max_token_len": len(tok)},
                )

    # Rule 3b: Classic keyboard walks / filler
    for kw in _KEYBOARD_WALKS:
        if kw in low:
            return (
                True,
                "KEYBOARD_SMASH",
                f"Blocked from auto-routing: Keyboard walk / placeholder pattern ('{kw}') detected.",
                {"walk_match": kw},
            )

    # Rule 3c: Linguistic token gibberish ratio >= 35% (excluding technical tokens)
    alpha_toks = [t for t in re.findall(r"[A-Za-z]{4,}", cleaned) if not is_technical_token(t)]
    if alpha_toks:
        bad = [t for t in alpha_toks if _token_is_gibberish(t)]
        bad_ratio = len(bad) / len(alpha_toks)
        if bad_ratio >= 0.35:
            return (
                True,
                "KEYBOARD_SMASH",
                "Blocked from auto-routing: Message contains high proportion of non-linguistic gibberish tokens.",
                {"gibberish_ratio": round(bad_ratio, 3), "bad_sample": bad[:3]},
            )

    return False, "OK", "", {}


def inspect_input_quality(subject: str | None, body: str | None) -> dict[str, Any]:
    """Stage 2: Technical-Log-Safe Structural, Linguistic, Repeated-Word & Entropy Gibberish Firewall."""
    s = normalize_input_text(subject).strip()
    b = normalize_input_text(body).strip()
    combined = f"{s} {b}".strip()
    promo_score = compute_promo_spam_score(combined)
    # Remove emojis for structural alpha counts (never reject valid emoji-prefixed complaints!)
    cleaned_no_emoji = _EMOJI_RE.sub(" ", combined)
    cleaned_all = _strip_safe_tokens(cleaned_no_emoji)
    low_all = cleaned_all.lower()
    # Keep tech token presence as readable content indicator (e.g. stack trace + short subject)
    raw_tech_count = sum(1 for tok in cleaned_no_emoji.split() if is_technical_token(tok))
    has_crit = _has_critical_domain_token(low_all)

    alpha_chars = re.findall(r"[A-Za-z]", cleaned_all)
    words = re.findall(r"[A-Za-z0-9'-]+", cleaned_all)
    alpha_words = re.findall(r"[A-Za-z]{2,}", cleaned_all)

    # Rule 1: EMPTY_OR_NON_TEXT (allow genuine tech error logs with >= 2 tech tokens + 1 readable word)
    if (len(alpha_chars) < 5 or (len(alpha_words) < 2 and not has_crit and raw_tech_count < 2)) and not has_crit:
        return {
            "is_junk": True,
            "category": "EMPTY_OR_NON_TEXT",
            "reason": "Blocked from auto-routing: Message contains insufficient readable text (empty, digits, symbols, or emoji-only).",
            "metrics": {"alpha_chars": len(alpha_chars), "alpha_words": len(alpha_words), "promo_spam_score": promo_score},
        }

    # Rule 2b: REPEATED_WORD_SPAM (check body independently AND combined, e.g. "leave leave leave leave leave")
    for seg_txt in (b, combined):
        seg_aw = [w.lower() for w in re.findall(r"[A-Za-z]{2,}", _EMOJI_RE.sub(" ", _strip_safe_tokens(seg_txt)))]
        if len(seg_aw) >= 4:
            uniq = set(seg_aw)
            max_cnt = max(seg_aw.count(w) for w in uniq)
            if (len(uniq) <= 2 and max_cnt >= 4) or (max_cnt >= 5 and max_cnt / len(seg_aw) >= 0.55):
                return {
                    "is_junk": True,
                    "category": "REPEATED_WORD_SPAM",
                    "reason": "Blocked from auto-routing: Repeated-word spam flood detected.",
                    "metrics": {"word_count": len(seg_aw), "unique_words": len(uniq), "max_repeat": max_cnt, "promo_spam_score": promo_score},
                }

    # Rule 4: MIXED_GIBBERISH_BODY (check body independently even if subject is readable English!)
    if len(b) >= 8:
        b_bad, b_cat, b_rsn, b_met = _check_segment_gibberish(b)
        if b_bad:
            b_met["promo_spam_score"] = promo_score
            return {
                "is_junk": True,
                "category": "MIXED_GIBBERISH_BODY" if s and not _check_segment_gibberish(s)[0] else b_cat,
                "reason": "Blocked from auto-routing: Gibberish / keyboard-smash body detected." if s and b_cat == "KEYBOARD_SMASH" else b_rsn,
                "metrics": b_met,
            }

    # Rule 2 & 3 on full combined text
    c_bad, c_cat, c_rsn, c_met = _check_segment_gibberish(combined)
    if c_bad:
        c_met["promo_spam_score"] = promo_score
        return {"is_junk": True, "category": c_cat, "reason": c_rsn, "metrics": c_met}

    # Rule 5: TRIVIAL_NOISE (greetings / test pings / slang <= 6 words, zero critical domain tokens)
    if len(words) <= 6 and not has_crit and raw_tech_count == 0:
        low_words = [w.lower().strip(".,!?") for w in words]
        if all(w in _TRIVIAL_NOISE_WORDS or w.isdigit() for w in low_words):
            return {
                "is_junk": True,
                "category": "TRIVIAL_NOISE",
                "reason": "Blocked from auto-routing: Message is a greeting, acknowledgement, slang, or test ping without a support issue.",
                "metrics": {"word_count": len(words), "promo_spam_score": promo_score},
            }

    # Rule 6: Ultra-short 1-2 word inputs without any critical domain token or tech code
    if len(alpha_words) <= 2 and not has_crit and raw_tech_count == 0:
        return {
            "is_junk": True,
            "category": "TRIVIAL_NOISE",
            "reason": "Insufficient complaint context — please describe your support issue.",
            "metrics": {"alpha_words": len(alpha_words), "promo_spam_score": promo_score},
        }

    return {
        "is_junk": False,
        "category": "OK",
        "reason": "",
        "metrics": {
            "alpha_chars": len(alpha_chars),
            "alpha_words": len(alpha_words),
            "has_critical_token": has_crit,
            "tech_token_count": raw_tech_count,
            "promo_spam_score": promo_score,
        },
    }
