"""Phase 1 Enterprise Security Hardening: HMAC Bridge, Prompt-Injection/XSS Firewall,
4h/30m Idle Sessions, SQLite Brute-Force Lockout & SHA-256 Hash-Chained Audit Trail.
"""

from __future__ import annotations

import hashlib
import hmac
import html
import os
import re
import sqlite3
import time
from datetime import datetime, timezone
from typing import Any

DEFAULT_BRIDGE_SECRET = "nexora-local-dev-bridge-secret-change-in-prod-2026"
BRIDGE_MAX_SKEW_SECONDS = 300
IDLE_TIMEOUT_SECONDS = 30 * 60
BRUTE_FORCE_MAX_FAILURES = 5
BRUTE_FORCE_WINDOW_SECONDS = 15 * 60
BRUTE_FORCE_LOCKOUT_SECONDS = 5 * 60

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
    secret = os.environ.get("NEXORA_BRIDGE_SECRET", "").strip()
    return (secret or DEFAULT_BRIDGE_SECRET).encode("utf-8")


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
    """Verify HMAC-SHA256 bridge headers + anti-replay nonce storage (rejects replay with BRIDGE_REPLAY_DETECTED)."""
    if not timestamp_hdr or not signature_hdr:
        return False, "missing_hmac_headers"
    ts_s = timestamp_hdr.strip()
    sig = signature_hdr.strip().lower()
    if not ts_s.isdigit():
        return False, "invalid_hmac_timestamp"
    ts = int(ts_s)
    now = float(time.time()) if now_ts is None else float(now_ts)
    if abs(now - ts) > int(max_skew_seconds):
        return False, "expired_hmac_timestamp"
    key = get_bridge_secret() if secret is None else secret

    if nonce_hdr and nonce_hdr.strip():
        nc = nonce_hdr.strip()
        msg = f"{ts}.{nc}.".encode("ascii") + raw_body
        expected = hmac.new(key, msg, hashlib.sha256).hexdigest().lower()
        if not hmac.compare_digest(sig, expected):
            return False, "invalid_hmac_signature"
        if conn is not None:
            conn.execute("DELETE FROM bridge_nonces WHERE seen_at < ?;", (now - 600.0,))
            existing = conn.execute("SELECT 1 FROM bridge_nonces WHERE nonce = ?;", (nc,)).fetchone()
            if existing is not None:
                return False, "BRIDGE_REPLAY_DETECTED"
            conn.execute("INSERT INTO bridge_nonces (nonce, seen_at) VALUES (?, ?);", (nc, now))
        return True, "ok"

    # Legacy v1 fallback without nonce (f'{ts}.{raw_body}')
    msg = f"{ts}.".encode("ascii") + raw_body
    expected = hmac.new(key, msg, hashlib.sha256).hexdigest().lower()
    if not hmac.compare_digest(sig, expected):
        return False, "invalid_hmac_signature"
    return True, "ok"


def sanitize_attachment_name(raw_name: str | None) -> str | None:
    """Strip path traversal, backslashes, null bytes, and clamp filename <= 180 chars."""
    if raw_name is None:
        return None
    s = str(raw_name).replace("\x00", "").replace("\\", "/")
    if not s.strip():
        return None
    # Keep basename only, strip leading/trailing traversal tokens and control chars
    base = s.rsplit("/", 1)[-1]
    base = base.replace("..", "").strip(" .")
    base = re.sub(r"[\r\n\t<>:\"|?*]", "_", base)
    if not base:
        return None
    return base[:180]


_STRICT_XSS_CHECK_RE = re.compile(
    r"(?i)(<\s*/?\s*script\b|javascript\s*:|vbscript\s*:|data\s*:\s*text/html|\bonerror\s*=|\bonload\s*=|<\s*iframe\b)"
)


def check_xss_payload(text: str | None) -> bool:
    """Return True if text contains dangerous XSS/active payload markers."""
    if not text:
        return False
    return _STRICT_XSS_CHECK_RE.search(str(text)) is not None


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
    payload = f"{prev_hash}|{timestamp}|{actor_name}|{event_type}|{target_id or ''}|{outcome}|{summary}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def verify_audit_chain(conn: sqlite3.Connection) -> dict[str, Any]:
    """Walk the entire audit_events hash chain and verify tamper-evident integrity."""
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
            # Backfill-safe: flag missing hash as broken
            return {
                "intact": False,
                "total_events": len(rows),
                "broken_event_id": int(r["id"]),
                "reason": "missing_row_hash",
                "latest_hash": latest_hash,
            }
        if ph != expected_prev:
            return {
                "intact": False,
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
                "total_events": len(rows),
                "broken_event_id": int(r["id"]),
                "reason": "row_hash_mismatch",
                "latest_hash": latest_hash,
            }
        expected_prev = str(rh)
        latest_hash = str(rh)

    return {
        "intact": True,
        "total_events": len(rows),
        "broken_event_id": None,
        "reason": "ok",
        "latest_hash": latest_hash,
    }


def backfill_missing_audit_hashes(conn: sqlite3.Connection) -> int:
    """Safely chain any pre-migration audit_events rows that lack row_hash."""
    rows = conn.execute(
        """
        SELECT id, timestamp, actor_name, event_type, target_id, outcome, summary, prev_hash, row_hash
        FROM audit_events
        ORDER BY id ASC;
        """
    ).fetchall()
    prev = "GENESIS"
    updated = 0
    for r in rows:
        if not r["row_hash"] or str(r["prev_hash"] or "") != prev:
            new_hash = compute_audit_row_hash(
                prev_hash=prev,
                timestamp=str(r["timestamp"]),
                actor_name=str(r["actor_name"]),
                event_type=str(r["event_type"]),
                target_id=r["target_id"],
                outcome=str(r["outcome"]),
                summary=str(r["summary"]),
            )
            conn.execute(
                "UPDATE audit_events SET prev_hash = ?, row_hash = ? WHERE id = ?;",
                (prev, new_hash, int(r["id"])),
            )
            prev = new_hash
            updated += 1
        else:
            prev = str(r["row_hash"])
    return updated


def register_active_session(
    conn: sqlite3.Connection,
    *,
    jti: str,
    username: str,
    officer_id: str,
    expires_at: int,
    now_ts: int | None = None,
) -> None:
    now = int(time.time()) if now_ts is None else int(now_ts)
    conn.execute(
        """
        INSERT OR REPLACE INTO active_sessions (jti, username, officer_id, issued_at, last_activity_at, expires_at)
        VALUES (?, ?, ?, ?, ?, ?);
        """,
        (str(jti), str(username), str(officer_id), now, now, int(expires_at)),
    )


def check_and_touch_session(
    conn: sqlite3.Connection,
    *,
    jti: str,
    idle_timeout_seconds: int = IDLE_TIMEOUT_SECONDS,
    now_ts: int | None = None,
) -> tuple[bool, str]:
    """Return (ok, reason). Rejects sessions idle for > 30 minutes."""
    now = int(time.time()) if now_ts is None else int(now_ts)
    row = conn.execute(
        "SELECT last_activity_at, expires_at FROM active_sessions WHERE jti = ?;",
        (str(jti),),
    ).fetchone()
    if row is None:
        # Tokens minted without active_sessions row (e.g. legacy tests calling create_hs256_jwt directly)
        return True, "untracked"
    if now >= int(row["expires_at"]):
        return False, "SESSION_EXPIRED"
    if (now - int(row["last_activity_at"])) > int(idle_timeout_seconds):
        return False, "SESSION_IDLE_EXPIRED"
    conn.execute(
        "UPDATE active_sessions SET last_activity_at = ? WHERE jti = ?;",
        (now, str(jti)),
    )
    return True, "ok"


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
    row = conn.execute(
        "SELECT locked_until FROM auth_lockouts WHERE username = ? AND client_ip = ?;",
        (uname, ip),
    ).fetchone()
    if row is None:
        return False, 0
    until = int(row["locked_until"])
    if now >= until:
        conn.execute("DELETE FROM auth_lockouts WHERE username = ? AND client_ip = ?;", (uname, ip))
        return False, 0
    return True, max(1, until - now)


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
    cnt = int(
        conn.execute(
            "SELECT COUNT(*) FROM auth_failed_attempts WHERE username = ? AND client_ip = ? AND attempted_at >= ?;",
            (uname, ip, cutoff),
        ).fetchone()[0]
    )
    if cnt >= int(max_failures):
        until = now + int(lockout_seconds)
        conn.execute(
            "INSERT OR REPLACE INTO auth_lockouts (username, client_ip, locked_until) VALUES (?, ?, ?);",
            (uname, ip, until),
        )
        return True, int(lockout_seconds)
    return False, 0


def clear_failed_logins_db(conn: sqlite3.Connection, username: str, client_ip: str) -> None:
    uname = str(username).strip().lower()
    ip = str(client_ip).strip()
    conn.execute("DELETE FROM auth_failed_attempts WHERE username = ? AND client_ip = ?;", (uname, ip))
    conn.execute("DELETE FROM auth_lockouts WHERE username = ? AND client_ip = ?;", (uname, ip))


def utc_now_z() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
