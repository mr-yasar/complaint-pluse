"""NexoraMail v3.7 — Signature Employee Support Portal & Bidirectional HMAC+Nonce Inbox (:8080).

Zero external CDNs. Pure-CSS motion system honoring prefers-reduced-motion.
Stores sent complaints, structured employee replies, and anti-replay nonces in SQLite WAL mode.
"""

from __future__ import annotations

import asyncio
import email.parser
import hashlib
import hmac
import html as _html
import io
import json
import os
import re
import secrets
import sqlite3
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from api.crypto_vault import get_bridge_hmac_secret
from api.security import validate_bridge_url

CP_BASE = validate_bridge_url(
    (os.environ.get("CP_API_URL") or os.environ.get("CP_BASE_URL") or "http://127.0.0.1:8000").rstrip("/")
)
HOST = os.environ.get("NEXORA_MAIL_HOST", "127.0.0.1")
PORT = int(os.environ.get("NEXORA_MAIL_PORT", "8080"))


def _sanitize_public_url(raw: str) -> str:
    """Browser-facing Complaint Pulse URL (never the internal service name); http(s) only."""
    v = (raw or "").strip().rstrip("/")
    return v if v.lower().startswith(("http://", "https://")) else ""


CP_PUBLIC_URL = _sanitize_public_url(os.environ.get("CP_PUBLIC_URL", ""))
DB_PATH = Path(__file__).resolve().parent / "data" / "nexoramail.db"


def _bridge_secret() -> bytes:
    return get_bridge_hmac_secret(read_only=True)

_DB_LOCK = threading.Lock()
_IDEM_LOCK = threading.Lock()
_IDEM_CACHE: dict[str, tuple[float, int, dict[str, Any]]] = {}
_IDEM_INFLIGHT: dict[str, threading.Event] = {}
_IDEM_TTL_SEC = 30.0
_IST = timezone(timedelta(hours=5, minutes=30))

_FAVICON_SVG_BYTES = (
    b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
    b'<rect width="32" height="32" rx="7" fill="#1E3A8A"/>'
    b'<path d="M8 10h16v12H8z" fill="none" stroke="#FFFFFF" stroke-width="2.2" stroke-linejoin="round"/>'
    b'<path d="M8 11l8 6 8-6" fill="none" stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>'
    b"</svg>"
)

DEPT_LABELS = {
    "IT_ACCESS": "IT Access & Identity",
    "NETWORK": "Network & Connectivity",
    "APPLICATION": "Application & Software",
    "SECURITY": "Security & InfoSec",
    "PAYMENT": "Payment & Billing",
    "NON_IT": "Non-IT • HR & Facilities",
    "UNASSIGNED": "Needs Review • OOD",
}

_CIT_STRIP_RE = re.compile(r"\[\s*CIT\s*:[^\]]*\]\s*", re.I)
_AGENT_JARGON_RES = (
    re.compile(r"(?i)Please\s+verify\s+the\s+recommended\s+steps\s+above\s+before\s+approving\s+and\s+sending\.?"),
    re.compile(r"(?i)Please\s+review\s+the\s+steps\s+above\s+before\s+approving\s+and\s+sending\.?"),
    re.compile(r"(?i)SECURITY\s+HOLD:\s*Human\s+SOC\s+acknowledgement\s+is\s+required\s+before\s+sending\s+this\s+response\.?"),
    re.compile(r"(?i)\[\s*SECURITY_HOLD_ESCALATION\s*\]\s*"),
    re.compile(r"(?i)Verify\s+employee\s+identity\s+via\s+HR\s+directory[^.\n]*\.?"),
)


def strip_jargon(text: str) -> str:
    s = _CIT_STRIP_RE.sub("", str(text or ""))
    for pat in _AGENT_JARGON_RES:
        s = pat.sub("", s)
    return re.sub(r"\n{3,}", "\n\n", s).strip()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def get_conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    return conn


def init_db() -> None:
    with _DB_LOCK:
        conn = get_conn()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sent_mails (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    sender_name TEXT NOT NULL,
                    sender_email TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    body TEXT NOT NULL,
                    attachment_name TEXT DEFAULT '',
                    attachment_notes TEXT DEFAULT '',
                    ticket_id TEXT DEFAULT '',
                    routed_department TEXT DEFAULT '',
                    department_label TEXT DEFAULT '',
                    priority TEXT DEFAULT '',
                    status TEXT DEFAULT 'ROUTED',
                    resolution_note TEXT DEFAULT '',
                    quarantine_reason TEXT DEFAULT '',
                    sent_at TEXT NOT NULL,
                    updated_at TEXT DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS inbox_replies (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    delivery_id TEXT UNIQUE NOT NULL,
                    ticket_id TEXT NOT NULL,
                    to_email TEXT NOT NULL,
                    from_department TEXT NOT NULL,
                    department_label TEXT NOT NULL,
                    officer_name TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    reply_body TEXT NOT NULL,
                    sop_id TEXT DEFAULT '',
                    sop_citations_json TEXT DEFAULT '[]',
                    resolution_steps_json TEXT DEFAULT '[]',
                    meta_json TEXT DEFAULT '{}',
                    status TEXT DEFAULT 'APPROVED_REPLIED',
                    received_at TEXT NOT NULL,
                    is_read INTEGER DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS bridge_used_nonces (
                    nonce TEXT PRIMARY KEY,
                    expires_at INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS bridge_nonces (
                    nonce TEXT PRIMARY KEY,
                    seen_at REAL NOT NULL
                );
                """
            )
            scols = {str(r[1]) for r in conn.execute("PRAGMA table_info(sent_mails);").fetchall()}
            if "quarantine_reason" not in scols:
                conn.execute("ALTER TABLE sent_mails ADD COLUMN quarantine_reason TEXT DEFAULT '';")
            rcols = {str(r[1]) for r in conn.execute("PRAGMA table_info(inbox_replies);").fetchall()}
            if "meta_json" not in rcols:
                conn.execute("ALTER TABLE inbox_replies ADD COLUMN meta_json TEXT DEFAULT '{}';")
            conn.commit()
        finally:
            conn.close()


def sanitize_attachment_name(raw_name: str | None) -> str:
    if not raw_name:
        return ""
    s = str(raw_name).replace("\x00", "").replace("\\", "/")
    base = s.rsplit("/", 1)[-1].replace("..", "").strip(" .")
    base = re.sub(r"[\r\n\t<>:\"|?*]", "_", base)
    return base[:180]


def sign_bridge_v2(raw_body: bytes) -> dict[str, str]:
    ts = str(int(time.time()))
    nonce = str(uuid.uuid4())
    msg = f"{ts}.{nonce}.".encode("ascii") + raw_body
    sig = hmac.new(_bridge_secret(), msg, hashlib.sha256).hexdigest()
    return {
        "X-Nexora-Timestamp": ts,
        "X-Nexora-Nonce": nonce,
        "X-Nexora-Signature": sig,
        "X-Bridge-Timestamp": ts,
        "X-Bridge-Nonce": nonce,
        "X-Bridge-Signature": sig,
    }


def verify_incoming_hmac_nonce(
    raw_body: bytes, ts_hdr: str | None, nonce_hdr: str | None, sig_hdr: str | None
) -> tuple[bool, str]:
    if not ts_hdr or not sig_hdr or not nonce_hdr:
        return False, "missing_hmac_or_nonce_headers"
    ts_s = ts_hdr.strip()
    nc = nonce_hdr.strip()
    sig = sig_hdr.strip().lower()
    if not ts_s.isdigit():
        return False, "invalid_hmac_timestamp"
    if len(nc) < 16:
        return False, "invalid_bridge_nonce"
    ts = int(ts_s)
    now = float(time.time())
    if abs(now - ts) > 60.0:
        return False, "BRIDGE_TIMESTAMP_EXPIRED"
    msg = f"{ts}.{nc}.".encode("ascii") + raw_body
    expected = hmac.new(_bridge_secret(), msg, hashlib.sha256).hexdigest().lower()
    if not hmac.compare_digest(sig, expected):
        return False, "invalid_hmac_signature"
    with _DB_LOCK:
        conn = get_conn()
        try:
            now_i = int(now)
            conn.execute("DELETE FROM bridge_used_nonces WHERE expires_at < ?;", (now_i,))
            if conn.execute("SELECT 1 FROM bridge_used_nonces WHERE nonce = ?;", (nc,)).fetchone() is not None:
                return False, "BRIDGE_REPLAY_DETECTED"
            conn.execute("INSERT INTO bridge_used_nonces (nonce, expires_at) VALUES (?, ?);", (nc, now_i + 600))
            conn.execute("DELETE FROM bridge_nonces WHERE seen_at < ?;", (now - 600.0,))
            conn.execute("INSERT OR IGNORE INTO bridge_nonces (nonce, seen_at) VALUES (?, ?);", (nc, now))
            conn.commit()
        finally:
            conn.close()
    return True, "ok"


def cp_request(method: str, path: str, payload: dict[str, Any] | None = None, signed: bool = False) -> tuple[int, Any]:
    target_url = validate_bridge_url(CP_BASE + path)
    hdrs = {"Accept": "application/json"}
    data = None
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
        if signed:
            hdrs.update(sign_bridge_v2(data))
    req = urllib.request.Request(target_url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"detail": raw}
    except Exception as e:
        return 503, {"detail": f"Cannot reach Complaint Pulse at {CP_BASE}: {e}"}


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<link rel="icon" href="/favicon.ico" type="image/svg+xml" />
<title>NexoraMail — Employee Support Portal</title>
<style>
  :root {
    --cp-bg: #F7F8FA;              /* Soft off-white canvas */
    --cp-surface: #FFFFFF;         /* Cards, tables, drawers, inputs */
    --cp-surface-subtle: #F9FAFB;  /* Table header, neutral pills, row hover */
    --cp-border: #E5E7EB;          /* Clean hairline border */
    --cp-border-hover: #D1D5DB;    /* Refined hover border */
    --cp-divider: #F3F4F6;         /* Table row hairlines */
    --cp-ink: #111827;             /* Primary text (WCAG AAA) */
    --cp-muted: #6B7280;           /* Secondary text & labels */
    --cp-subtle: #9CA3AF;          /* Timestamps & placeholders */
    --cp-navy: #1E3A8A;            /* Deep Navy accent (CTAs, active nav/tabs) */
    --cp-navy-hover: #1E40AF;      /* Primary button hover */
    --cp-navy-soft: #EFF6FF;       /* Quiet active tint */
    --cp-sidebar: #0F172A;         /* Matte executive dark-navy sidebar */
    --cp-shadow-card: 0 1px 2px rgba(16, 24, 40, 0.04), 0 1px 3px rgba(16, 24, 40, 0.03);
    --cp-shadow-drawer: -12px 0 32px rgba(15, 23, 42, 0.12);
    --cp-radius-card: 12px;
    --cp-radius-control: 8px;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; -webkit-font-smoothing: antialiased; }
  *::-webkit-scrollbar { width: 6px; height: 6px; }
  *::-webkit-scrollbar-track { background: transparent; }
  *::-webkit-scrollbar-thumb { background: #D1D5DB; border-radius: 9999px; }
  *::-webkit-scrollbar-thumb:hover { background: #9CA3AF; }
  body { background: var(--cp-bg); color: var(--cp-ink); height: 100vh; display: flex; flex-direction: column; overflow: hidden; }
  header {
    height: 64px; background: rgba(255,255,255,0.92); backdrop-filter: blur(8px);
    border-bottom: 1px solid var(--cp-border); display: flex; align-items: center; justify-content: space-between;
    padding: 0 24px; flex-shrink: 0; z-index: 20;
  }
  .brand { display: flex; align-items: center; gap: 10px; font-weight: 600; font-size: 15px; letter-spacing: -0.015em; color: var(--cp-ink); }
  .badge-n { width: 32px; height: 32px; border-radius: 8px; background: var(--cp-navy); color: #fff; display: grid; place-items: center; font-weight: 600; }
  .pill { display: inline-flex; align-items: center; gap: 7px; padding: 4px 11px; border-radius: 999px; font-size: 11px; font-weight: 600; white-space: nowrap; font-variant-numeric: tabular-nums; }
  .pill-ok { background: var(--cp-surface-subtle); color: var(--cp-ink); border: 1px solid var(--cp-border); }
  .pill-err { background: #FEE2E2; color: #B91C1C; border: 1px solid #FECACA; }
  .pill-clock { background: var(--cp-surface); color: var(--cp-muted); border: 1px solid var(--cp-border); font-variant-numeric: tabular-nums; }
  .radar-dot { position: relative; width: 6px; height: 6px; display: inline-flex; }
  .radar-dot::before { content: ''; position: absolute; inset: 0; border-radius: 50%; background: #10B981; animation: radar 2s cubic-bezier(0,0,0.2,1) infinite; }
  .radar-dot::after { content: ''; position: relative; width: 6px; height: 6px; border-radius: 50%; background: #059669; }
  .dot-err { width: 6px; height: 6px; border-radius: 50%; background: #DC2626; }
  @keyframes radar { 0% { transform: scale(1); opacity: 0.65; } 100% { transform: scale(2.0); opacity: 0; } }
  @keyframes unreadPulse { 0%,100% { opacity: 1; } 50% { opacity: 0.8; } }
  @keyframes drawerIn { from { transform: translate3d(28px,0,0); opacity: 0.5; } to { transform: translate3d(0,0,0); opacity: 1; } }
  @keyframes fadeIn { from { opacity: 0; } to { opacity: 1; } }
  .layout { flex: 1; display: flex; overflow: hidden; min-height: 0; }
  /* Non-clipping sticky flex sidebar for 1280x720 & 1366x768 */
  aside {
    width: 256px; background: var(--cp-sidebar); color: #E2E8F0; padding: 16px 12px;
    display: flex; flex-direction: column; height: 100vh; max-height: 100%; position: sticky; top: 0; flex-shrink: 0; overflow: hidden;
    border-right: 1px solid rgba(255,255,255,0.08);
  }
  .aside-nav { flex-shrink: 0; display: flex; flex-direction: column; gap: 4px; }
  .aside-presets { flex: 1; overflow-y: auto; display: flex; flex-direction: column; gap: 6px; padding-right: 2px; margin-top: 4px; min-height: 0; }
  .aside-footer { flex-shrink: 0; margin-top: 12px; padding-top: 12px; border-top: 1px solid rgba(255,255,255,0.08); font-size: 11px; color: #94A3B8; line-height: 1.5; }
  .nav-btn {
    width: 100%; border: none; background: transparent; color: #94A3B8; padding: 9px 12px;
    border-radius: var(--cp-radius-control); cursor: pointer; display: flex; justify-content: space-between; align-items: center;
    font-size: 13px; font-weight: 600; text-align: left; transition: all 0.2s ease;
  }
  .nav-btn:hover { background: rgba(255,255,255,0.06); color: #F8FAFC; }
  .nav-btn.active { background: var(--cp-navy); color: #FFFFFF; box-shadow: inset 3px 0 0 #93C5FD; }
  .cnt-badge { background: rgba(255,255,255,0.12); padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; font-variant-numeric: tabular-nums; }
  .cnt-unread { background: #DC2626; color: #FFFFFF; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; font-variant-numeric: tabular-nums; animation: unreadPulse 2.2s ease-in-out infinite; }
  .sec-lbl { font-size: 10px; text-transform: uppercase; letter-spacing: 0.06em; color: #64748B; padding: 14px 8px 6px; font-weight: 600; flex-shrink: 0; }
  .preset-btn {
    width: 100%; text-align: left; background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.08); color: #CBD5E1;
    border-radius: var(--cp-radius-control); padding: 8px 10px; font-size: 11px; cursor: pointer; font-weight: 500; flex-shrink: 0; transition: all 0.2s ease;
  }
  .preset-btn:hover { border-color: rgba(255,255,255,0.18); background: rgba(255,255,255,0.06); color: #F8FAFC; }
  main { flex: 1; padding: 24px; overflow-y: auto; min-width: 0; background: var(--cp-bg); }
  .card {
    background: var(--cp-surface); border: 1px solid var(--cp-border); border-radius: var(--cp-radius-card);
    box-shadow: var(--cp-shadow-card); overflow: hidden; max-width: 1120px; margin: 0 auto;
  }
  .card-hd {
    padding: 16px 24px; border-bottom: 1px solid var(--cp-border); background: var(--cp-surface-subtle);
    display: flex; justify-content: space-between; align-items: center; gap: 12px;
  }
  .card-hd h2 { font-size: 14px; font-weight: 600; letter-spacing: -0.015em; color: var(--cp-ink); }
  .form { padding: 24px; display: flex; flex-direction: column; gap: 16px; }
  .row2 { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  label.fld { display: flex; flex-direction: column; gap: 6px; font-size: 11px; font-weight: 600; color: var(--cp-muted); text-transform: uppercase; letter-spacing: 0.06em; }
  input, textarea, select {
    border: 1px solid var(--cp-border); border-radius: var(--cp-radius-control); padding: 9px 12px; font-size: 13px; color: var(--cp-ink); outline: none; background: var(--cp-surface); transition: all 0.2s ease;
  }
  input:focus, textarea:focus, select:focus { border-color: var(--cp-navy); box-shadow: 0 0 0 2px rgba(30, 58, 138, 0.25); }
  textarea { min-height: 145px; resize: vertical; line-height: 1.55; }
  .btn-primary {
    background: var(--cp-navy); color: #FFFFFF; border: none; border-radius: var(--cp-radius-control); padding: 9px 16px;
    font-weight: 600; font-size: 13px; cursor: pointer; transition: all 0.2s ease;
  }
  .btn-primary:hover { background: var(--cp-navy-hover); }
  .btn-primary:disabled { opacity: 0.6; cursor: not-allowed; }
  .btn-ghost { background: var(--cp-surface); border: 1px solid var(--cp-border); color: var(--cp-ink); border-radius: var(--cp-radius-control); padding: 8px 14px; font-size: 12px; font-weight: 600; cursor: pointer; transition: all 0.2s ease; }
  .btn-ghost:hover { background: var(--cp-surface-subtle); border-color: var(--cp-border-hover); }
  .btn-amber { background: #B45309; color: #FFFFFF; border: none; border-radius: var(--cp-radius-control); padding: 8px 14px; font-size: 12px; font-weight: 600; cursor: pointer; margin-top: 8px; transition: all 0.2s ease; }
  .btn-amber:hover { background: #92400E; }
  .btn-green { background: var(--cp-navy); color: #FFFFFF; border: none; border-radius: var(--cp-radius-control); padding: 8px 14px; font-size: 12px; font-weight: 600; cursor: pointer; margin-top: 8px; transition: all 0.2s ease; }
  .btn-green:hover { background: var(--cp-navy-hover); }
  .receipt { padding: 16px; border-radius: var(--cp-radius-card); background: #ECFDF5; border: 1px solid #A7F3D0; color: #065F46; font-size: 12px; }
  .receipt-warn { padding: 16px; border-radius: var(--cp-radius-card); background: #FFFBEB; border: 1px solid #FDE68A; color: #92400E; font-size: 12px; min-width: 0; overflow-wrap: anywhere; word-break: break-word; }
  .receipt-err { padding: 14px 16px; border-radius: var(--cp-radius-card); background: #FEE2E2; border: 1px solid #FECACA; color: #B91C1C; font-size: 12px; }
  .pipe-steps { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; margin-bottom: 10px; }
  .pipe-chip { display: inline-flex; align-items: center; gap: 4px; background: #FFFFFF; border: 1px solid #A7F3D0; color: #065F46; border-radius: 999px; padding: 2px 9px; font-size: 10px; font-weight: 600; white-space: nowrap; }
  .pipe-chip.warn { border-color: #FDE68A; color: #92400E; }
  .pipe-arrow { color: var(--cp-subtle); font-size: 11px; }
  table.sent-tbl { width: 100%; border-collapse: collapse; font-size: 12px; table-layout: fixed; }
  table.sent-tbl th { text-align: left; padding: 12px 14px; background: var(--cp-surface-subtle); border-bottom: 1px solid var(--cp-border); color: var(--cp-muted); font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.06em; white-space: nowrap; }
  table.sent-tbl td { padding: 14px; border-bottom: 1px solid var(--cp-divider); vertical-align: middle; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; color: var(--cp-ink); }
  table.sent-tbl th:nth-child(1), table.sent-tbl td:nth-child(1) { width: 96px; font-variant-numeric: tabular-nums; }
  table.sent-tbl th:nth-child(2), table.sent-tbl td:nth-child(2) { width: 196px; }
  table.sent-tbl th:nth-child(3), table.sent-tbl td:nth-child(3) { width: 72px; }
  table.sent-tbl th:nth-child(5), table.sent-tbl td:nth-child(5) { width: 130px; }
  table.sent-tbl th:nth-child(6), table.sent-tbl td:nth-child(6) { width: 140px; }
  table.sent-tbl th:nth-child(7), table.sent-tbl td:nth-child(7) { width: 152px; font-variant-numeric: tabular-nums; }
  tr.clickable { transition: background 0.2s ease; }
  tr.clickable:hover { background: var(--cp-surface-subtle); cursor: pointer; }
  /* Quiet Monochrome Dot-Indicator Department Pills */
  .dept-tag {
    display: inline-flex; align-items: center; gap: 6px; padding: 3px 10px; border-radius: 999px;
    font-size: 12px; font-weight: 600; line-height: 1.25; white-space: nowrap;
    border: 1px solid var(--cp-border); background: var(--cp-surface-subtle); color: var(--cp-ink);
  }
  .dept-IT_ACCESS::before, .dept-NETWORK::before, .dept-APPLICATION::before,
  .dept-SECURITY::before, .dept-PAYMENT::before, .dept-NON_IT::before, .dept-UNASSIGNED::before {
    content: ''; width: 6px; height: 6px; border-radius: 50%; flex-shrink: 0;
  }
  .dept-IT_ACCESS::before { background: #1E3A8A; }
  .dept-NETWORK::before { background: #475569; }
  .dept-APPLICATION::before { background: #4338CA; }
  .dept-SECURITY::before { background: #DC2626; }
  .dept-PAYMENT::before { background: #059669; }
  .dept-NON_IT::before { background: #6B7280; }
  .dept-UNASSIGNED { background: #FFFBEB; color: #92400E; border-color: #FDE68A; }
  .dept-UNASSIGNED::before { background: #D97706; }
  /* Priority badges (ONLY P1 red, P2 orange) */
  .prio-pill { display: inline-flex; align-items: center; padding: 2px 8px; border-radius: 6px; font-size: 11px; font-weight: 600; border: 1px solid var(--cp-border); background: #F3F4F6; color: #4B5563; white-space: nowrap; }
  .prio-P1 { background: #FEE2E2; color: #B91C1C; border-color: #FECACA; }
  .prio-P2 { background: #FFEDD5; color: #C2410C; border-color: #FED7AA; }
  .st-ROUTED { background: var(--cp-navy-soft); color: var(--cp-navy); border-color: #BFDBFE; }
  .st-RESOLVED { background: #ECFDF5; color: #065F46; border-color: #A7F3D0; }
  .st-REPLIED { background: var(--cp-navy-soft); color: var(--cp-navy); border-color: #BFDBFE; }
  .st-HELD, .st-DISMISSED { background: #FFFBEB; color: #92400E; border-color: #FDE68A; }
  .sla-pill { display: inline-flex; align-items: center; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; background: var(--cp-navy-soft); color: var(--cp-navy); border: 1px solid #BFDBFE; white-space: nowrap; font-variant-numeric: tabular-nums; }
  .inbox-item { padding: 20px 24px; border-bottom: 1px solid var(--cp-divider); cursor: pointer; min-width: 0; overflow-wrap: anywhere; word-break: break-word; transition: background 0.2s ease; }
  .inbox-item.unread { background: #F8FAFF; border-left: 3px solid var(--cp-navy); }
  .inbox-item:hover { background: var(--cp-surface-subtle); }
  .emp-card { border: 1px solid var(--cp-border); border-radius: var(--cp-radius-card); padding: 16px; background: var(--cp-surface); margin-top: 8px; box-shadow: var(--cp-shadow-card); }
  .emp-box { border-radius: var(--cp-radius-control); padding: 12px 14px; margin-top: 10px; font-size: 12px; line-height: 1.55; }
  .emp-box.doing { background: var(--cp-navy-soft); border: 1px solid #BFDBFE; color: var(--cp-navy); }
  .emp-box.next { background: var(--cp-surface-subtle); border: 1px solid var(--cp-border); color: #374151; }
  .emp-box h4 { font-size: 10px; text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 4px; font-weight: 600; }
  .emp-box ol { margin: 4px 0 0 18px; }
  .stepper { display: flex; align-items: center; gap: 8px; padding: 10px 14px; background: var(--cp-surface-subtle); border: 1px solid var(--cp-border); border-radius: var(--cp-radius-control); margin-bottom: 10px; flex-wrap: wrap; }
  .step-node { display: inline-flex; align-items: center; gap: 6px; font-size: 11px; font-weight: 600; color: var(--cp-subtle); white-space: nowrap; }
  .step-node.done { color: #059669; }
  .step-node.active { color: var(--cp-navy); }
  .step-node.held { color: #92400E; }
  .step-line { width: 20px; height: 2px; background: var(--cp-border); border-radius: 2px; }
  .step-line.done { background: #059669; }
  .drawer-bg { position: fixed; inset: 0; background: rgba(15, 23, 42, 0.24); backdrop-filter: blur(3px); display: flex; justify-content: flex-end; z-index: 40; animation: fadeIn 180ms ease-out both; }
  .drawer { width: 100%; max-width: 620px; background: var(--cp-surface); height: 100%; display: flex; flex-direction: column; border-left: 1px solid var(--cp-border); box-shadow: var(--cp-shadow-drawer); overflow-x: hidden; animation: drawerIn 220ms cubic-bezier(0.16,1,0.3,1) both; }
  .drawer-hd { background: var(--cp-sidebar); color: #FFFFFF; padding: 16px 24px; display: flex; justify-content: space-between; align-items: center; gap: 12px; min-width: 0; flex-shrink: 0; }
  .drawer-bd { flex: 1; overflow-y: auto; overflow-x: hidden; padding: 24px; display: flex; flex-direction: column; gap: 16px; min-width: 0; }
  .timeline { position: relative; padding-left: 20px; display: flex; flex-direction: column; gap: 14px; }
  .timeline::before { content: ''; position: absolute; left: 6px; top: 8px; bottom: 8px; width: 2px; background: var(--cp-border); }
  .tl-item { position: relative; min-width: 0; }
  .tl-dot { position: absolute; left: -19px; top: 14px; width: 10px; height: 10px; border-radius: 50%; background: var(--cp-navy); border: 2px solid #FFFFFF; box-shadow: 0 0 0 1px var(--cp-border); }
  .tl-dot.resolved { background: #059669; }
  .tl-dot.warn { background: #D97706; }
  .timeline-card { border: 1px solid var(--cp-border); border-radius: var(--cp-radius-card); padding: 14px 16px; font-size: 12px; background: var(--cp-surface); min-width: 0; max-width: 100%; overflow-wrap: anywhere; word-break: break-word; }
  .timeline-card.reply { border-color: #BFDBFE; background: var(--cp-surface-subtle); }
  .timeline-card.resolved { border-color: #A7F3D0; background: #ECFDF5; }
  .timeline-card.quarantined { border-color: #FDE68A; background: #FFFBEB; color: #92400E; }
  .ref-foot { margin-top: 10px; padding-top: 8px; border-top: 1px dashed var(--cp-border); font-size: 11px; color: var(--cp-muted); display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px; font-variant-numeric: tabular-nums; }
  .hidden { display: none !important; }
  @media (prefers-reduced-motion: reduce) {
    .radar-dot::before, .cnt-unread, .drawer, .drawer-bg { animation: none !important; }
  }
</style>
</head>
<body>
<header>
  <div class="brand">
    <div class="badge-n">N</div>
    <span>NexoraMail</span>
    <span style="font-size:12px;font-weight:500;color:#64748b;">Employee Support Portal</span>
  </div>
  <div style="display:flex;align-items:center;gap:10px;">
    <span id="connPill" class="pill pill-err"><span id="connDot" class="dot-err"></span><span id="connTxt">Checking :8000...</span></span>
    <span id="istClock" class="pill pill-clock">--:--:-- IST</span>
  </div>
</header>

<div class="layout">
  <aside>
    <div class="aside-nav">
      <button id="nav-compose" class="nav-btn active" data-action="show-tab" data-tab="compose"><span>Compose Mail</span></button>
      <button id="nav-sent" class="nav-btn" data-action="show-tab" data-tab="sent"><span>Sent Complaints</span><span id="sentCnt" class="cnt-badge">0</span></button>
      <button id="nav-inbox" class="nav-btn" data-action="show-tab" data-tab="inbox"><span>Support Inbox</span><span id="inboxUnread" class="cnt-badge">0</span></button>
    </div>

    <div class="sec-lbl">6-Dept Demo Presets</div>
    <div class="aside-presets">
      <button class="preset-btn" data-action="load-preset" data-preset="acc">IT Access • MFA Reset</button>
      <button class="preset-btn" data-action="load-preset" data-preset="net">Network • VPN Outage</button>
      <button class="preset-btn" data-action="load-preset" data-preset="app">Application • ERP 502</button>
      <button class="preset-btn" data-action="load-preset" data-preset="sec">Security • Ransomware</button>
      <button class="preset-btn" data-action="load-preset" data-preset="pay">Payment • Gateway Failure</button>
      <button class="preset-btn" data-action="load-preset" data-preset="nit">Non-IT • Broken Chair</button>
    </div>

    <div class="aside-footer">
      HMAC-SHA256 + Nonce Bridge<br/>
      <a id="cpLink" href="#" data-public="__CP_PUBLIC_URL__" target="_blank" rel="noopener noreferrer" style="color:#93C5FD;text-decoration:none;font-weight:600;">Open Complaint Pulse ↗</a>
    </div>
  </aside>

  <main>
    <div id="tab-compose" class="card">
      <div class="card-hd">
        <h2>Compose Support Email</h2>
        <span style="font-size:11px;color:#64748b;font-weight:600;">Signed 2-Way Delivery (:8080 ⇄ :8000)</span>
      </div>
      <div class="form">
        <div class="row2">
          <label class="fld">Employee Name
            <input id="senderName" value="Meera Krishnan" placeholder="Your full name" />
          </label>
          <label class="fld">Employee Email
            <input id="senderEmail" type="email" value="meera.krishnan@nexora.example" placeholder="you@nexora.example" />
          </label>
        </div>
        <label class="fld">Subject
          <input id="subject" placeholder="Briefly describe your issue..." />
        </label>
        <label class="fld">Message Body
          <textarea id="body" placeholder="Describe the issue in detail..."></textarea>
        </label>
        <div class="row2">
          <label class="fld">Optional Attachment Filename
            <input id="attName" placeholder="e.g. invoice_error.pdf" />
          </label>
          <label class="fld">Optional Attachment Notes
            <input id="attNotes" placeholder="Excerpt or screenshot description" />
          </label>
        </div>
        <div style="display:flex;justify-content:space-between;align-items:center;">
          <button class="btn-ghost" data-action="clear-compose">Clear Form</button>
          <button id="sendBtn" class="btn-primary" data-action="send-mail">Send to Support</button>
        </div>
        <div id="preflightPanel" class="hidden" style="margin-top:12px;border:1px solid #cbd5e1;border-radius:10px;padding:14px;background:#f8fafc;"></div>
        <div id="receiptBox" class="hidden"></div>
      </div>
    </div>

    <div id="tab-sent" class="card hidden">
      <div class="card-hd">
        <h2>Sent Complaints</h2>
        <button class="btn-ghost" data-action="load-sent">Refresh</button>
      </div>
      <div style="overflow-x:auto;">
        <table class="sent-tbl">
          <thead><tr><th>Ticket ID</th><th>Routed Department</th><th>Priority</th><th>Subject</th><th>Attachment</th><th>Status</th><th>Sent (IST)</th></tr></thead>
          <tbody id="sentRows"></tbody>
        </table>
      </div>
    </div>

    <div id="tab-inbox" class="card hidden">
      <div class="card-hd">
        <h2>Support Inbox (Auto-Refreshes Every 5s)</h2>
        <button class="btn-ghost" data-action="load-inbox">Refresh Inbox</button>
      </div>
      <div id="inboxList"></div>
    </div>
  </main>
</div>

<div id="threadModal" class="drawer-bg hidden" data-action="close-thread-bg">
  <div class="drawer">
    <div class="drawer-hd">
      <div style="min-width:0;"><strong id="threadTitle">Ticket Thread</strong><div id="threadSub" style="font-size:11px;color:#94a3b8;margin-top:2px;"></div></div>
      <button class="btn-ghost" style="padding:4px 10px;flex-shrink:0;" data-action="close-thread">Close (Esc)</button>
    </div>
    <div id="threadBody" class="drawer-bd"></div>
  </div>
</div>

<script>
(function () {
  const a = document.getElementById("cpLink");
  if (!a) return;
  const pub = a.getAttribute("data-public") || "";
  a.href = pub ? pub : (window.location.protocol + "//" + window.location.hostname + ":8000");
})();
const PRESETS = {
  acc: { name: "Daniel Joseph", email: "daniel.joseph@nexora.example", subject: "Okta MFA authenticator reset after new phone", body: "I replaced my phone over the weekend and my Okta 2FA authenticator codes did not transfer. Please reset my MFA enrollment.", attName: "okta_prompt.png", attNotes: "Screenshot showing 6-digit MFA code failure" },
  net: { name: "Arvind Rao", email: "arvind.rao@nexora.example", subject: "AnyConnect VPN gateway timeout error 800", body: "Remote staff in Hyderabad and Pune cannot connect to the corporate VPN. AnyConnect throws gateway timeout error 800.", attName: "vpn_trace.log", attNotes: "IPSec handshake timeout after 15 seconds" },
  app: { name: "Meera Krishnan", email: "meera.krishnan@nexora.example", subject: "ERP throwing HTTP 502 Bad Gateway", body: "Finance team gets HTTP 502 Bad Gateway and 503 Service Unavailable errors inside ERP since 10:15 AM.", attName: "erp_502.png", attNotes: "Bad Gateway screen on PO submission" },
  sec: { name: "Priya Raman", email: "priya.raman@nexora.example", subject: "Files encrypted with .lockd ransomware note", body: "Desktop files were renamed to .lockd with a READ_ME_TO_RECOVER crypto ransom note on the shared drive.", attName: "ransom_note.txt", attNotes: "Hash snapshot captured before unplugging cable" },
  pay: { name: "Deepa Nair", email: "deepa.nair@nexora.example", subject: "Payment gateway HTTP 500 failing card checkout", body: "Customer credit card checkout transactions are failing at the payment gateway with HTTP 500 billing errors and pending refunds.", attName: "invoice_batch.pdf", attNotes: "Three double-charged checkout receipts" },
  nit: { name: "Nisha George", email: "nisha.george@nexora.example", subject: "Broken ergonomic chair at seat 2A-09", body: "The chair next to my desk has a cracked armrest and broken height lever. Could Facilities swap it when available?", attName: "chair_photo.jpg", attNotes: "Cracked left armrest at Bay 2A-09" }
};

function esc(s) {
  return String(s || "").replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
}
const escHtml = esc;

function genIdemKey() {
  if (window.crypto && window.crypto.randomUUID) return window.crypto.randomUUID();
  return "nm-" + Date.now().toString(36) + "-" + Math.random().toString(36).slice(2, 11);
}
let composeIdemKey = genIdemKey();
function rotateIdemKey() { composeIdemKey = genIdemKey(); }

function humanizeSendError(status, d) {
  if (status === 413) {
    return "Message exceeds the 1 MB maximum payload limit. Please shorten pasted logs or attachment text.";
  }
  if (status === 429) {
    return "Too many requests in a short window. Please wait a few seconds before sending again.";
  }
  const errObj = (d && typeof d === "object") ? (d.error && typeof d.error === "object" ? d.error : d) : null;
  const msg = errObj ? (errObj.detail || errObj.message || errObj.error || "") : String(d || "");
  if (status === 400 || status === 422) {
    return "Validation blocked: " + (typeof msg === "string" && msg ? msg : "Unsafe attachment, active script tag, or malformed field.");
  }
  return "Delivery failed (" + status + "): " + (typeof msg === "string" && msg ? msg : "Service unavailable.");
}

function cleanEmpText(s) {
  return String(s || "")
    .replace(/\[\s*CIT\s*:[^\]]*\]\s*/gi, "")
    .replace(/\[\s*SECURITY_HOLD_ESCALATION\s*\]\s*/gi, "")
    .replace(/Please verify the recommended steps above before approving and sending\.?/gi, "")
    .replace(/Verify employee identity via HR directory[^.\n]*\.?/gi, "")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

function fmtIst(iso) {
  if (!iso) return "—";
  const d = new Date(iso.includes("T") ? iso : iso.replace(" ", "T") + "Z");
  if (isNaN(d.getTime())) return iso;
  return d.toLocaleString("en-IN", { timeZone: "Asia/Kolkata", hour12: true, day: "2-digit", month: "short", hour: "2-digit", minute: "2-digit" }) + " IST";
}

function updateClock() {
  document.getElementById("istClock").textContent =
    new Date().toLocaleTimeString("en-IN", { timeZone: "Asia/Kolkata", hour12: true }) + " IST";
}

function showTab(tab) {
  ["compose", "sent", "inbox"].forEach(t => {
    document.getElementById("tab-" + t).classList.toggle("hidden", t !== tab);
    document.getElementById("nav-" + t).classList.toggle("active", t === tab);
  });
  if (tab === "sent") loadSent();
  if (tab === "inbox") loadInbox();
}

function loadPreset(key) {
  const p = PRESETS[key];
  showTab("compose");
  document.getElementById("senderName").value = p.name;
  document.getElementById("senderEmail").value = p.email;
  document.getElementById("subject").value = p.subject;
  document.getElementById("body").value = p.body;
  document.getElementById("attName").value = p.attName;
  document.getElementById("attNotes").value = p.attNotes;
  document.getElementById("receiptBox").className = "hidden";
  rotateIdemKey();
}

function clearCompose() {
  document.getElementById("subject").value = "";
  document.getElementById("body").value = "";
  document.getElementById("attName").value = "";
  document.getElementById("attNotes").value = "";
  document.getElementById("receiptBox").className = "hidden";
  rotateIdemKey();
}

function renderStepper(status, isQuarantined) {
  if (isQuarantined || status === "HELD FOR REVIEW") {
    return `<div class="stepper"><span class="step-node held">1. Received</span><span class="step-line"></span><span class="step-node held">⚠ Held for Admin Review</span></div>`;
  }
  const st = String(status || "ROUTED").toUpperCase();
  const s2Done = st === "REPLIED" || st === "APPROVED_REPLIED" || st === "RESOLVED";
  const s3Done = st === "RESOLVED";
  return `<div class="stepper">
    <span class="step-node done">✓ 1. Received &amp; Routed</span>
    <span class="step-line done"></span>
    <span class="step-node ${s2Done ? 'done' : 'active'}">${s2Done ? '✓ ' : '● '}2. Support Team Review</span>
    <span class="step-line ${s3Done ? 'done' : ''}"></span>
    <span class="step-node ${s3Done ? 'done' : ''}">${s3Done ? '✓ ' : ''}3. Resolved</span>
  </div>`;
}

async function checkHealth() {
  try {
    const r = await fetch("/api/health");
    const d = await r.json();
    const pill = document.getElementById("connPill");
    const dot = document.getElementById("connDot");
    const txt = document.getElementById("connTxt");
    if (d.connected) {
      pill.className = "pill pill-ok"; dot.className = "radar-dot";
      txt.textContent = "CONNECTED • COMPLAINT PULSE :8000";
    } else {
      pill.className = "pill pill-err"; dot.className = "dot-err";
      txt.textContent = "UNREACHABLE :8000";
    }
  } catch {}
}

let sendInFlight = false;
async function sendMail() {
  if (sendInFlight) return;
  const btn = document.getElementById("sendBtn");
  const box = document.getElementById("receiptBox");
  const payload = {
    sender_name: document.getElementById("senderName").value.trim(),
    sender: document.getElementById("senderEmail").value.trim(),
    subject: document.getElementById("subject").value.trim(),
    body: document.getElementById("body").value.trim(),
    attachment_name: document.getElementById("attName").value.trim() || null,
    attachment_notes: document.getElementById("attNotes").value.trim() || null
  };
  if (!payload.sender || !payload.subject || !payload.body) {
    box.className = "receipt-err"; box.textContent = "Please fill Employee Email, Subject, and Message Body.";
    return;
  }
  sendInFlight = true;
  btn.disabled = true; btn.textContent = "Sending via HMAC Bridge...";
  const attemptKey = composeIdemKey;
  try {
    const r = await fetch("/api/mail/send", {
      method: "POST",
      headers: {"Content-Type": "application/json", "X-Idempotency-Key": attemptKey},
      body: JSON.stringify(payload)
    });
    let d = {};
    try { d = await r.json(); } catch {}
    if (!r.ok) {
      box.className = "receipt-err"; box.textContent = humanizeSendError(r.status, d);
      btn.disabled = false; btn.textContent = "Send to Support";
    } else if (d.department === "UNASSIGNED" || d.routing_mode === "OOD_QUARANTINED") {
      const ms = (d.timings_ms && d.timings_ms.total_ms) ? `${d.timings_ms.total_ms}ms` : "fast";
      clearCompose();
      box.className = "receipt-warn";
      box.innerHTML = `<div class="pipe-steps"><span class="pipe-chip warn">✓ Sent</span><span class="pipe-arrow">→</span><span class="pipe-chip warn">✓ HMAC Verified</span><span class="pipe-arrow">→</span><span class="pipe-chip warn">✓ AI Triaged (${escHtml(ms)})</span><span class="pipe-arrow">→</span><span class="pipe-chip warn">⚠ Held for Admin Review</span></div>
      <strong>${escHtml(d.ticket_id)}</strong> &bull; <span class="dept-tag dept-UNASSIGNED">Needs Review • OOD</span>
      <div style="margin-top:6px;">${escHtml(d.quarantine_reason || 'This message appeared unrelated to enterprise support and was held for review.')}</div>
      <div><button class="btn-amber" data-action="open-thread" data-ticket="${escHtml(d.ticket_id)}">Edit &amp; Resend with More Details</button></div>`;
      btn.textContent = "Held for Review";
      loadCounts();
    } else {
      const ms = (d.timings_ms && d.timings_ms.total_ms) ? `${d.timings_ms.total_ms}ms` : "fast";
      clearCompose();
      box.className = "receipt";
      box.innerHTML = `<div class="pipe-steps"><span class="pipe-chip">✓ Sent</span><span class="pipe-arrow">→</span><span class="pipe-chip">✓ HMAC Verified</span><span class="pipe-arrow">→</span><span class="pipe-chip">✓ AI Triaged (${escHtml(ms)})</span><span class="pipe-arrow">→</span><span class="pipe-chip">✓ Routed to ${escHtml(d.department_label || d.department)}</span></div>
      <strong>Ticket Created &amp; Routed!</strong> &bull; <strong>${escHtml(d.ticket_id)}</strong> &bull; <span class="dept-tag dept-${escHtml(d.department)}">${escHtml(d.department_label || d.department)}</span> &bull; Priority: <strong>${escHtml(d.priority)}</strong>`;
      btn.textContent = "Sent & Routed ✓";
      loadCounts();
    }
  } catch (e) {
    box.className = "receipt-err"; box.textContent = "Network error: Unable to reach NexoraMail service.";
    btn.disabled = false; btn.textContent = "Send to Support";
  } finally {
    sendInFlight = false;
    setTimeout(() => { btn.disabled = false; btn.textContent = "Send to Support"; }, 800);
  }
}

async function loadCounts() {
  try {
    const [s, i] = await Promise.all([fetch("/api/mail/sent").then(x=>x.json()), fetch("/api/mail/inbox").then(x=>x.json())]);
    document.getElementById("sentCnt").textContent = (s.items || []).length;
    const unread = (i.unread_count || 0);
    const el = document.getElementById("inboxUnread");
    el.textContent = unread;
    el.className = unread > 0 ? "cnt-unread" : "cnt-badge";
  } catch {}
}

async function loadSent() {
  const d = await fetch("/api/mail/sent").then(x=>x.json());
  const rows = d.items || [];
  document.getElementById("sentCnt").textContent = rows.length;
  const tb = document.getElementById("sentRows");
  if (!rows.length) { tb.innerHTML = '<tr><td colspan="7" style="text-align:center;color:#94a3b8;padding:28px;">No complaints sent yet.</td></tr>'; return; }
  tb.innerHTML = rows.map(m => {
    const stCls = m.status === "HELD FOR REVIEW" ? "st-HELD" : (m.status === "DISMISSED" ? "st-DISMISSED" : ("st-" + m.status));
    return `
    <tr class="clickable" data-action="open-thread" data-ticket="${esc(m.ticket_id)}">
      <td><strong style="color:#1E3A8A;font-family:Consolas,monospace;font-variant-numeric:tabular-nums;">${esc(m.ticket_id)}</strong></td>
      <td><span class="dept-tag dept-${esc(m.routed_department)}">${esc(m.department_label || m.routed_department)}</span></td>
      <td><span class="prio-pill prio-${esc(m.priority)}">${esc(m.priority)}</span></td>
      <td title="${esc(m.subject)}">${esc(m.subject)}</td>
      <td title="${esc(m.attachment_name || '')}">${m.attachment_name ? esc(m.attachment_name) : '<span style="color:#9CA3AF;">—</span>'}</td>
      <td><span class="dept-tag ${esc(stCls)}">${esc(m.status)}</span></td>
      <td style="color:#6B7280;font-size:11px;font-variant-numeric:tabular-nums;">${escHtml(fmtIst(m.sent_at))}</td>
    </tr>`;
  }).join("");
}

function renderReplyCard(m) {
  const meta = m.meta || {};
  const slaLabel = meta.sla_text ? `Expected SLA: ${meta.sla_text}` : (meta.sla_minutes ? `Target SLA: ${meta.sla_minutes} min` : "");
  const doing = meta.what_we_are_doing ? `<div class="emp-box doing"><h4>What we are doing now</h4><div>${esc(meta.what_we_are_doing)}</div></div>` : "";
  const steps = Array.isArray(meta.employee_next_steps) && meta.employee_next_steps.length
    ? `<div class="emp-box next"><h4>What you need to do next</h4><ol>${meta.employee_next_steps.map(x => `<li>${esc(x)}</li>`).join("")}</ol></div>`
    : "";
  const ref = meta.support_ref_code || m.sop_id || "";
  const bodyClean = cleanEmpText(m.reply_body);
  return `<div class="emp-card">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;margin-bottom:6px;">
      <div style="display:flex;align-items:center;flex-wrap:wrap;gap:6px;">
        <span class="dept-tag dept-${esc(m.from_department)}">${esc(m.department_label)}</span>
        <strong style="font-size:12px;color:#111827;">${esc(m.officer_name)}</strong>
        <span style="font-family:Consolas,monospace;font-size:11px;color:#1E3A8A;font-variant-numeric:tabular-nums;">${esc(m.ticket_id)}</span>
        ${slaLabel ? `<span class="sla-pill">${esc(slaLabel)}</span>` : ""}
      </div>
      <span style="font-size:11px;color:#64748b;white-space:nowrap;">${escHtml(fmtIst(m.received_at))}</span>
    </div>
    <div style="font-weight:700;font-size:13px;margin-bottom:6px;">${esc(m.subject)}</div>
    <div style="font-size:12px;color:#334155;white-space:pre-wrap;line-height:1.55;">${esc(bodyClean)}</div>
    ${doing}
    ${steps}
    ${ref ? `<div class="ref-foot"><span>Support Reference: ${esc(ref)}</span>${meta.sla_minutes ? `<span>Target SLA: ${esc(meta.sla_minutes)} min</span>` : ""}</div>` : ""}
  </div>`;
}

async function loadInbox() {
  const d = await fetch("/api/mail/inbox").then(x=>x.json());
  const items = d.items || [];
  const unread = d.unread_count || 0;
  const el = document.getElementById("inboxUnread");
  el.textContent = unread;
  el.className = unread > 0 ? "cnt-unread" : "cnt-badge";
  const box = document.getElementById("inboxList");
  if (!items.length) { box.innerHTML = '<div style="padding:36px;text-align:center;color:#94a3b8;font-size:13px;">No support replies received yet.</div>'; return; }
  box.innerHTML = items.map(m => `
    <div class="inbox-item ${m.is_read ? '' : 'unread'}" data-action="mark-read" data-id="${m.id}" data-ticket="${esc(m.ticket_id)}">
      ${renderStepper(m.status, false)}
      ${renderReplyCard(m)}
    </div>`).join("");
}

async function markRead(id, ticketId) {
  await fetch("/api/mail/inbox/" + id + "/read", { method: "POST" });
  loadInbox();
  if (ticketId) openThread(ticketId);
}

let lastThreadSent = null;
async function openThread(ticketId) {
  const d = await fetch("/api/mail/thread/" + encodeURIComponent(ticketId)).then(x=>x.json());
  lastThreadSent = d.sent || null;
  const isQuar = d.sent && (d.sent.routed_department === "UNASSIGNED" || d.sent.status === "HELD FOR REVIEW");
  document.getElementById("threadTitle").textContent = "Thread " + ticketId;
  document.getElementById("threadSub").textContent = d.sent ? `${d.sent.department_label} • Status: ${d.sent.status}` : "";
  const nodes = [];
  if (d.sent) {
    nodes.push(renderStepper(d.sent.status, isQuar));
    nodes.push(`<div class="timeline">`);
    if (isQuar || d.sent.status === "DISMISSED") {
      const resendBtn = d.sent.status === "HELD FOR REVIEW" ? `<div><button class="btn-amber" data-action="edit-resend">Edit &amp; Resend with More Details</button></div>` : "";
      nodes.push(`<div class="tl-item"><span class="tl-dot warn"></span><div class="timeline-card quarantined"><div style="font-weight:700;margin-bottom:4px;">${esc(d.sent.status === "DISMISSED" ? "Dismissed by System Admin" : "Held for Admin Review (Out-of-Domain)")}</div><div>${esc(d.sent.quarantine_reason || "This email did not enter an automated department queue.")}</div>${resendBtn}</div></div>`);
    }
    nodes.push(`<div class="tl-item"><span class="tl-dot"></span><div class="timeline-card"><div style="font-weight:600;margin-bottom:4px;color:#111827;">Complaint Submitted • ${escHtml(fmtIst(d.sent.sent_at))}</div><div style="font-size:11px;color:#6B7280;margin-bottom:6px;">From: ${escHtml(d.sent.sender_name)} (${escHtml(d.sent.sender_email)})</div><div style="font-weight:600;margin-bottom:4px;overflow-wrap:anywhere;word-break:break-word;color:#111827;">${escHtml(d.sent.subject)}</div><div style="white-space:pre-wrap;overflow-wrap:anywhere;word-break:break-word;color:#374151;">${escHtml(d.sent.body)}</div>${d.sent.attachment_name ? `<div style="margin-top:8px;font-size:11px;color:#1E3A8A;font-family:Consolas,monospace;">Attachment: ${escHtml(d.sent.attachment_name)} ${d.sent.attachment_notes ? '— ' + escHtml(d.sent.attachment_notes) : ''}</div>` : ''}</div></div>`);
  } else {
    nodes.push(`<div class="timeline">`);
  }
  (d.replies || []).forEach(r => {
    const isRes = r.status === "RESOLVED";
    const cls = isRes ? "timeline-card resolved" : "timeline-card reply";
    const dotCls = isRes ? "tl-dot resolved" : "tl-dot";
    const followBtn = isRes ? `<div><button class="btn-green" data-action="send-followup" data-ticket="${escHtml(ticketId)}">Need More Help? Send Follow-Up</button></div>` : "";
    const banner = isRes ? `<div style="font-weight:800;color:#065f46;margin-bottom:4px;">Resolved ✓</div>` : "";
    nodes.push(`<div class="tl-item"><span class="${dotCls}"></span><div class="${cls}">${banner}<div style="font-weight:700;margin-bottom:4px;">${escHtml(r.status)} • ${escHtml(r.officer_name)} (${escHtml(r.department_label)}) • ${escHtml(fmtIst(r.received_at))}</div><div style="white-space:pre-wrap;overflow-wrap:anywhere;word-break:break-word;">${escHtml(cleanEmpText(r.reply_body))}</div>${followBtn}</div></div>`);
  });
  nodes.push(`</div>`);
  document.getElementById("threadBody").innerHTML = nodes.join("") || '<div style="color:#94a3b8;">No thread history found.</div>';
  document.getElementById("threadModal").classList.remove("hidden");
}

function editAndResend() {
  if (!lastThreadSent) return;
  closeThread();
  showTab("compose");
  document.getElementById("senderName").value = lastThreadSent.sender_name || "";
  document.getElementById("senderEmail").value = lastThreadSent.sender_email || "";
  document.getElementById("subject").value = lastThreadSent.subject || "";
  document.getElementById("body").value = lastThreadSent.body || "";
  document.getElementById("receiptBox").className = "hidden";
  const b = document.getElementById("body");
  b.focus();
  b.setSelectionRange(b.value.length, b.value.length);
}

function sendFollowUp(ticketId) {
  if (!lastThreadSent) return;
  closeThread();
  showTab("compose");
  document.getElementById("senderName").value = lastThreadSent.sender_name || "";
  document.getElementById("senderEmail").value = lastThreadSent.sender_email || "";
  document.getElementById("subject").value = `Re: ${lastThreadSent.subject || "Support Request"} (${ticketId})`;
  document.getElementById("body").value = "";
  document.getElementById("receiptBox").className = "hidden";
  document.getElementById("body").focus();
}

function closeThread() { document.getElementById("threadModal").classList.add("hidden"); }
window.addEventListener("keydown", e => { if (e.key === "Escape") closeThread(); });
["senderName", "senderEmail", "subject", "body", "attName", "attNotes"].forEach(id => {
  const el = document.getElementById(id);
  if (el) el.addEventListener("input", rotateIdemKey);
});

let preflightTimer = null;
let preflightAbortCtrl = null;
let preflightReqSeq = 0;
let activeDeflectToken = null;
async function runPreflightCheck() {
  const subj = (document.getElementById("subject").value || "").trim();
  const body = (document.getElementById("body").value || "").trim();
  const sender = (document.getElementById("senderEmail").value || "").trim();
  const panel = document.getElementById("preflightPanel");
  if (preflightAbortCtrl) { try { preflightAbortCtrl.abort(); } catch (_e) {} preflightAbortCtrl = null; }
  const seq = ++preflightReqSeq;
  if (!panel || !sender || (subj.length + body.length) < 10) {
    if (panel) { panel.className = "hidden"; panel.innerHTML = ""; }
    activeDeflectToken = null;
    return;
  }
  const ctrl = (typeof AbortController === "function") ? new AbortController() : null;
  preflightAbortCtrl = ctrl;
  try {
    const r = await fetch("/api/mail/preflight", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({ sender, subject: subj, body }),
      signal: ctrl ? ctrl.signal : undefined,
    });
    if (seq !== preflightReqSeq) return;
    if (!r.ok) return;
    const d = await r.json();
    if (seq !== preflightReqSeq) return;
    activeDeflectToken = d.deflect_token || null;
    if (!d.mode || d.mode === "NONE") {
      panel.className = "hidden";
      panel.innerHTML = "";
      return;
    }
    panel.className = "";
    panel.innerHTML = "";
    const title = document.createElement("div");
    title.style.cssText = "font-weight:700;font-size:13px;color:#1e3a8a;margin-bottom:6px;";
    const desc = document.createElement("div");
    desc.style.cssText = "font-size:12px;color:#334155;margin-bottom:8px;";
    if (d.mode === "ACTIVE_OUTAGE") {
      title.textContent = "Ongoing Team Investigation Detected";
      desc.textContent = String(d.headline || "Our team is actively investigating a related incident.");
      panel.appendChild(title); panel.appendChild(desc);
      const row = document.createElement("div");
      row.style.cssText = "display:flex;gap:8px;flex-wrap:wrap;";
      const btnMeToo = document.createElement("button");
      btnMeToo.type = "button"; btnMeToo.className = "btn-primary"; btnMeToo.textContent = "Me Too — Notify Me When Resolved";
      btnMeToo.addEventListener("click", () => confirmPreflight("OUTAGE_ME_TOO"));
      const btnSkip = document.createElement("button");
      btnSkip.type = "button"; btnSkip.className = "btn-ghost"; btnSkip.textContent = "Send Ticket Anyway";
      btnSkip.addEventListener("click", () => confirmPreflight("DECLINED_SENT"));
      row.appendChild(btnMeToo); row.appendChild(btnSkip); panel.appendChild(row);
    } else if (d.mode === "SOP_QUICKFIX") {
      title.textContent = "Instant Quick-Fix Available: " + String(d.sop_title || "Self-Service Guide");
      panel.appendChild(title);
      const ol = document.createElement("ol");
      ol.style.cssText = "margin:4px 0 10px 18px;font-size:12px;color:#334155;";
      (d.safe_steps || []).forEach(st => {
        const li = document.createElement("li"); li.textContent = String(st); ol.appendChild(li);
      });
      panel.appendChild(ol);
      const row = document.createElement("div");
      row.style.cssText = "display:flex;gap:8px;flex-wrap:wrap;";
      const btnOk = document.createElement("button");
      btnOk.type = "button"; btnOk.className = "btn-primary"; btnOk.textContent = "This Solved My Issue";
      btnOk.addEventListener("click", () => confirmPreflight("SOP_SELF_SOLVED"));
      const btnNo = document.createElement("button");
      btnNo.type = "button"; btnNo.className = "btn-ghost"; btnNo.textContent = "Still Need Help — Send Ticket";
      btnNo.addEventListener("click", () => confirmPreflight("DECLINED_SENT"));
      row.appendChild(btnOk); row.appendChild(btnNo); panel.appendChild(row);
    } else if (d.mode === "MULTI_INTENT_PASSTHROUGH" || d.mode === "CRITICAL_ESCALATE_FAST") {
      title.textContent = d.mode === "CRITICAL_ESCALATE_FAST" ? "Priority Triage Recommended" : "Multi-Department Request Detected";
      desc.textContent = String(d.banner_note || "");
      panel.appendChild(title); panel.appendChild(desc);
    }
  } catch (_e) {}
}
async function confirmPreflight(action) {
  const panel = document.getElementById("preflightPanel");
  const sender = (document.getElementById("senderEmail").value || "").trim();
  if (!activeDeflectToken) return;
  const tok = activeDeflectToken; activeDeflectToken = null;
  try {
    const r = await fetch("/api/mail/deflect-confirm", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({ deflect_token: tok, action, sender }),
    });
    if (panel) {
      if (action === "DECLINED_SENT") { panel.className = "hidden"; panel.innerHTML = ""; sendMail(); return; }
      panel.innerHTML = r.ok
        ? `<div style="font-size:12px;color:#065f46;font-weight:600;">${action === "OUTAGE_ME_TOO" ? "Subscribed — we will notify you once resolved." : "Great! Marked as self-resolved."}</div>`
        : `<div style="font-size:12px;color:#991b1b;">Unable to confirm (${r.status}). You can still send your ticket.</div>`;
    }
  } catch (_e) {}
}
["subject", "body"].forEach(id => {
  const el = document.getElementById(id);
  if (el) el.addEventListener("input", () => {
    clearTimeout(preflightTimer);
    preflightTimer = setTimeout(runPreflightCheck, 650);
  });
});

document.addEventListener("click", (e) => {
  const modalBg = e.target && e.target.id === "threadModal" && e.target.dataset.action === "close-thread-bg";
  if (modalBg) { closeThread(); return; }
  const el = e.target && e.target.closest ? e.target.closest("[data-action]") : null;
  if (!el) return;
  const act = el.dataset.action;
  if (act === "show-tab") showTab(el.dataset.tab);
  else if (act === "load-preset") loadPreset(el.dataset.preset);
  else if (act === "clear-compose") clearCompose();
  else if (act === "send-mail") sendMail();
  else if (act === "load-sent") loadSent();
  else if (act === "load-inbox") loadInbox();
  else if (act === "close-thread") closeThread();
  else if (act === "open-thread") openThread(el.dataset.ticket || "");
  else if (act === "mark-read") markRead(Number(el.dataset.id || 0), el.dataset.ticket || "");
  else if (act === "edit-resend") editAndResend();
  else if (act === "send-followup") sendFollowUp(el.dataset.ticket || "");
});

updateClock(); setInterval(updateClock, 1000);
checkHealth(); setInterval(checkHealth, 8000);
loadCounts(); setInterval(() => { loadCounts(); if (!document.getElementById("tab-inbox").classList.contains("hidden")) loadInbox(); }, 5000);
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    server_version = "nexora-mail"
    sys_version = ""

    def _send_security_headers(self, *, csp_nonce: str | None = None, is_api: bool = False) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        if is_api:
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
            self.send_header("Pragma", "no-cache")
        if csp_nonce:
            self.send_header(
                "Content-Security-Policy",
                f"default-src 'self'; script-src 'self' 'nonce-{csp_nonce}'; script-src-attr 'none'; "
                f"style-src 'self' 'nonce-{csp_nonce}' 'unsafe-inline'; img-src 'self' data:; "
                "connect-src 'self'; object-src 'none'; base-uri 'self'; frame-ancestors 'none'",
            )
        else:
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; object-src 'none'; base-uri 'self'; frame-ancestors 'none'",
            )

    def _send_json(self, code: int, obj: Any) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self._send_security_headers(is_api=True)
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, fmt: str, *args: Any) -> None:
        pass

    def _hydrate_reply(self, r: sqlite3.Row) -> dict[str, Any]:
        d = dict(r)
        d["reply_body"] = strip_jargon(str(d.get("reply_body") or ""))
        d["sop_citations"] = []
        d["resolution_steps"] = []
        d.pop("sop_citations_json", None)
        d.pop("resolution_steps_json", None)
        try:
            d["meta"] = json.loads(str(d.pop("meta_json", "{}") or "{}"))
        except Exception:
            d["meta"] = {}
        d["is_read"] = bool(d["is_read"])
        return d

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path in ("/", "/index.html"):
            nonce = secrets.token_urlsafe(16)
            rendered = (
                HTML_PAGE.replace("<style>", f'<style nonce="{nonce}">', 1)
                .replace("<script>", f'<script nonce="{nonce}">', 1)
                .replace("__CP_PUBLIC_URL__", _html.escape(CP_PUBLIC_URL, quote=True))
            )
            raw = rendered.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self._send_security_headers(csp_nonce=nonce, is_api=False)
            self.end_headers()
            self.wfile.write(raw)
        elif path in ("/favicon.ico", "/favicon.svg"):
            self.send_response(200)
            self.send_header("Content-Type", "image/svg+xml")
            self.send_header("Content-Length", str(len(_FAVICON_SVG_BYTES)))
            self.send_header("Cache-Control", "public, max-age=86400")
            self._send_security_headers(is_api=False)
            self.end_headers()
            self.wfile.write(_FAVICON_SVG_BYTES)
        elif path == "/health":
            self._send_json(200, {"status": "ok", "service": "nexoramail", "port": PORT})
        elif path == "/api/health":
            st, data = cp_request("GET", "/health")
            self._send_json(
                200,
                {
                    "connected": st == 200,
                    "engine": (data.get("engine") or data.get("engine_version")) if isinstance(data, dict) else None,
                    "bridge": "HMAC-SHA256+Nonce",
                },
            )
        elif path in ("/api/mail/sent", "/api/sent"):
            with _DB_LOCK:
                conn = get_conn()
                try:
                    rows = [dict(r) for r in conn.execute("SELECT * FROM sent_mails ORDER BY id DESC LIMIT 200;").fetchall()]
                finally:
                    conn.close()
            if path == "/api/sent":
                self._send_json(200, rows)
            else:
                self._send_json(200, {"items": rows, "count": len(rows)})
        elif path == "/api/mail/inbox":
            with _DB_LOCK:
                conn = get_conn()
                try:
                    raw_rows = conn.execute("SELECT * FROM inbox_replies ORDER BY id DESC LIMIT 200;").fetchall()
                finally:
                    conn.close()
            items = [self._hydrate_reply(r) for r in raw_rows]
            unread = sum(1 for x in items if not x["is_read"])
            self._send_json(200, {"items": items, "count": len(items), "unread_count": unread})
        elif path.startswith("/api/mail/thread/"):
            ticket_id = urllib.parse.unquote(path[len("/api/mail/thread/"):]).strip()
            with _DB_LOCK:
                conn = get_conn()
                try:
                    s_row = conn.execute("SELECT * FROM sent_mails WHERE ticket_id = ? ORDER BY id DESC LIMIT 1;", (ticket_id,)).fetchone()
                    r_rows = conn.execute("SELECT * FROM inbox_replies WHERE ticket_id = ? ORDER BY id ASC;", (ticket_id,)).fetchall()
                finally:
                    conn.close()
            replies = [self._hydrate_reply(r) for r in r_rows]
            self._send_json(200, {"ticket_id": ticket_id, "sent": dict(s_row) if s_row else None, "replies": replies})
        else:
            self._send_json(404, {"code": "NOT_FOUND", "path": path})

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        length = int(self.headers.get("Content-Length", "0"))
        if length > 1024 * 1024:
            self._send_json(413, {"code": "PAYLOAD_TOO_LARGE", "message": "Request body exceeds 1 MB limit."})
            return
        raw_body = self.rfile.read(length) if length > 0 else b""

        # 1. Bidirectional HMAC+Nonce Reply Receiver (:8000 -> :8080)
        if path == "/api/mail/deliver-reply":
            ok, reason = verify_incoming_hmac_nonce(
                raw_body,
                self.headers.get("X-Bridge-Timestamp") or self.headers.get("X-Nexora-Timestamp"),
                self.headers.get("X-Bridge-Nonce") or self.headers.get("X-Nexora-Nonce"),
                self.headers.get("X-Bridge-Signature") or self.headers.get("X-Nexora-Signature"),
            )
            if not ok:
                self._send_json(401, {"code": reason, "message": f"Bridge auth rejected: {reason}"})
                return
            try:
                p = json.loads(raw_body.decode("utf-8"))
            except Exception:
                self._send_json(400, {"code": "INVALID_JSON"})
                return

            now_iso = utc_now_iso()
            delivery_id = str(p.get("delivery_id") or "")
            ticket_id = str(p.get("ticket_id") or "")
            event_kind = str(p.get("event_kind") or "REPLY").upper()
            if event_kind == "DISMISSED":
                new_st = "DISMISSED"
            elif event_kind == "ROUTED_OVERRIDE":
                new_st = "ROUTED"
            elif event_kind == "RESOLVED" or str(p.get("status", "")).upper() == "RESOLVED":
                new_st = "RESOLVED"
            else:
                new_st = "REPLIED"

            clean_reply = strip_jargon(str(p.get("reply_body") or ""))
            meta_obj = {
                "department_friendly_name": str(p.get("department_friendly_name") or p.get("department_label") or ""),
                "sla_text": str(p.get("sla_text") or ""),
                "sla_minutes": p.get("sla_minutes"),
                "support_ref_code": str(p.get("support_ref_code") or p.get("sop_id") or ""),
                "what_we_are_doing": strip_jargon(str(p.get("what_we_are_doing") or "")),
                "employee_next_steps": [strip_jargon(str(x)) for x in (p.get("employee_next_steps") or []) if x],
                "processing_ms": p.get("processing_ms"),
                "ticket_status": str(p.get("ticket_status") or new_st),
            }
            with _DB_LOCK:
                conn = get_conn()
                try:
                    cur = conn.execute(
                        """
                        INSERT OR IGNORE INTO inbox_replies (
                            delivery_id, ticket_id, to_email, from_department, department_label,
                            officer_name, subject, reply_body, sop_id, sop_citations_json,
                            resolution_steps_json, meta_json, status, received_at, is_read
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, '[]', '[]', ?, ?, ?, 0);
                        """,
                        (
                            delivery_id,
                            ticket_id,
                            str(p.get("to_email") or ""),
                            str(p.get("from_department") or ""),
                            str(p.get("department_label") or ""),
                            str(p.get("officer_name") or ""),
                            str(p.get("subject") or ""),
                            clean_reply,
                            str(p.get("sop_id") or ""),
                            json.dumps(meta_obj, ensure_ascii=False),
                            new_st,
                            str(p.get("sent_at") or now_iso),
                        ),
                    )
                    inserted = cur.rowcount > 0
                    if event_kind == "DISMISSED":
                        conn.execute(
                            "UPDATE sent_mails SET status = 'DISMISSED', resolution_note = ?, updated_at = ? WHERE ticket_id = ?;",
                            (clean_reply, now_iso, ticket_id),
                        )
                    elif event_kind == "ROUTED_OVERRIDE":
                        new_dept = str(p.get("from_department") or "")
                        new_lbl = DEPT_LABELS.get(new_dept, str(p.get("department_label") or new_dept))
                        conn.execute(
                            "UPDATE sent_mails SET routed_department = ?, department_label = ?, status = 'ROUTED', quarantine_reason = '', updated_at = ? WHERE ticket_id = ?;",
                            (new_dept, new_lbl, now_iso, ticket_id),
                        )
                    elif event_kind == "RESOLVED":
                        conn.execute(
                            "UPDATE sent_mails SET status = 'RESOLVED', resolution_note = ?, updated_at = ? WHERE ticket_id = ?;",
                            (clean_reply, now_iso, ticket_id),
                        )
                    else:
                        conn.execute(
                            "UPDATE sent_mails SET status = CASE WHEN status = 'RESOLVED' THEN 'RESOLVED' ELSE 'REPLIED' END, updated_at = ? WHERE ticket_id = ?;",
                            (now_iso, ticket_id),
                        )
                    conn.commit()
                finally:
                    conn.close()
            self._send_json(200, {"delivered": True, "duplicate_ignored": not inserted, "delivery_id": delivery_id, "ticket_id": ticket_id})
            return

        # 2. Mark inbox message read
        m_read = re.match(r"^/api/mail/inbox/(\d+)/read$", path)
        if m_read:
            mid = int(m_read.group(1))
            with _DB_LOCK:
                conn = get_conn()
                try:
                    conn.execute("UPDATE inbox_replies SET is_read = 1 WHERE id = ?;", (mid,))
                    conn.commit()
                finally:
                    conn.close()
            self._send_json(200, {"id": mid, "is_read": True})
            return

        # 2b. Signed Admin Reset (:8000 -> :8080)
        if path == "/api/mail/admin-reset":
            ok, reason = verify_incoming_hmac_nonce(
                raw_body,
                self.headers.get("X-Bridge-Timestamp") or self.headers.get("X-Nexora-Timestamp"),
                self.headers.get("X-Bridge-Nonce") or self.headers.get("X-Nexora-Nonce"),
                self.headers.get("X-Bridge-Signature") or self.headers.get("X-Nexora-Signature"),
            )
            if not ok:
                self._send_json(401, {"code": reason})
                return
            try:
                p = json.loads(raw_body.decode("utf-8"))
            except Exception:
                self._send_json(400, {"code": "INVALID_JSON"})
                return
            now_iso = utc_now_iso()
            tickets = p.get("tickets") or []
            with _DB_LOCK:
                conn = get_conn()
                try:
                    conn.execute("DELETE FROM sent_mails;")
                    conn.execute("DELETE FROM inbox_replies;")
                    for t in tickets:
                        conn.execute(
                            """
                            INSERT INTO sent_mails (
                                sender_name, sender_email, subject, body, attachment_name, attachment_notes,
                                ticket_id, routed_department, department_label, priority, status, sent_at, updated_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'ROUTED', ?, ?);
                            """,
                            (
                                str(t.get("sender") or "employee").split("@")[0].replace(".", " ").title(),
                                str(t.get("sender") or ""),
                                str(t.get("subject") or ""),
                                str(t.get("body") or ""),
                                sanitize_attachment_name(t.get("attachment_name")),
                                str(t.get("attachment_notes") or ""),
                                str(t.get("ticket_code") or ""),
                                str(t.get("department") or ""),
                                str(t.get("department_label") or DEPT_LABELS.get(str(t.get("department") or ""), "")),
                                str(t.get("priority") or "P3"),
                                str(t.get("received_at") or now_iso),
                                str(t.get("received_at") or now_iso),
                            ),
                        )
                    conn.commit()
                finally:
                    conn.close()
            self._send_json(200, {"reset": True, "seeded": len(tickets)})
            return

        # 2b. v5.1 Phase 2 Anti-Oracle Pre-Flight Proxy (:8080 -> :8000 HMAC-signed)
        if path in ("/api/mail/preflight", "/api/preflight"):
            try:
                req_pf = json.loads(raw_body.decode("utf-8"))
            except Exception:
                self._send_json(400, {"error": "Invalid JSON"})
                return
            st_pf, res_pf = cp_request(
                "POST",
                "/api/bridge/preflight",
                {
                    "sender": str(req_pf.get("sender") or req_pf.get("sender_email") or "").strip(),
                    "subject": str(req_pf.get("subject") or "")[:1024],
                    "body": str(req_pf.get("body") or "")[:25000],
                },
                signed=True,
            )
            self._send_json(st_pf, res_pf)
            return

        if path in ("/api/mail/deflect-confirm", "/api/deflect-confirm"):
            try:
                req_cf = json.loads(raw_body.decode("utf-8"))
            except Exception:
                self._send_json(400, {"error": "Invalid JSON"})
                return
            st_cf, res_cf = cp_request(
                "POST",
                "/api/bridge/deflect-confirm",
                {
                    "deflect_token": str(req_cf.get("deflect_token") or ""),
                    "action": str(req_cf.get("action") or ""),
                    "sender": str(req_cf.get("sender") or req_cf.get("sender_email") or "").strip(),
                },
                signed=True,
            )
            self._send_json(st_cf, res_cf)
            return

        # 3. Send outgoing complaint email (:8080 -> :8000) with optional 30s X-Idempotency-Key guard
        if path in ("/api/mail/send", "/api/send"):
            idem_key = (
                self.headers.get("X-Idempotency-Key")
                or self.headers.get("Idempotency-Key")
                or ""
            ).strip()[:128]
            wait_evt: threading.Event | None = None
            owns_inflight = False

            if idem_key:
                now_m = time.monotonic()
                with _IDEM_LOCK:
                    # Prune expired idempotency entries
                    for k_old in [k for k, (exp_t, _, _) in _IDEM_CACHE.items() if exp_t <= now_m]:
                        _IDEM_CACHE.pop(k_old, None)
                    cached = _IDEM_CACHE.get(idem_key)
                    if cached is not None:
                        _, c_status, c_payload = cached
                        self._send_json(c_status, {**c_payload, "idempotent_replay": True})
                        return
                    inflight_evt = _IDEM_INFLIGHT.get(idem_key)
                    if inflight_evt is not None:
                        wait_evt = inflight_evt
                    else:
                        new_evt = threading.Event()
                        _IDEM_INFLIGHT[idem_key] = new_evt
                        owns_inflight = True

                if wait_evt is not None:
                    wait_evt.wait(timeout=15.0)
                    with _IDEM_LOCK:
                        cached_after = _IDEM_CACHE.get(idem_key)
                    if cached_after is not None:
                        _, c_status, c_payload = cached_after
                        self._send_json(c_status, {**c_payload, "idempotent_replay": True})
                        return

            try:
                try:
                    req_data = json.loads(raw_body.decode("utf-8"))
                except Exception:
                    self._send_json(400, {"error": "Invalid JSON"})
                    return

                sender_email = str(req_data.get("sender") or req_data.get("sender_email") or "").strip()
                sender_name = str(req_data.get("sender_name") or sender_email.split("@")[0] or "Employee").strip()
                subject = str(req_data.get("subject") or "").strip()
                body = str(req_data.get("body") or "").strip()
                att_name = sanitize_attachment_name(req_data.get("attachment_name"))
                att_notes = str(req_data.get("attachment_notes") or "").strip()[:2000]

                cp_payload: dict[str, Any] = {"sender": sender_email, "subject": subject, "body": body}
                if att_name:
                    cp_payload["attachment_name"] = att_name
                if att_notes:
                    cp_payload["attachment_notes"] = att_notes

                st, res = cp_request("POST", "/api/v1/intake/email", cp_payload, signed=True)
                if st not in (200, 201):
                    self._send_json(st, {"error": res})
                    return

                tcode = str(res.get("ticket_id") or "")
                dept = str(res.get("routed_to") or res.get("department") or "APPLICATION")
                rmode = str(res.get("routing_mode") or "")
                is_q = (dept == "UNASSIGNED") or (rmode == "OOD_QUARANTINED")
                dlabel = str(res.get("department_label") or DEPT_LABELS.get(dept, dept))
                prio = str(res.get("priority") or res.get("priority_level") or "P3")
                q_reason = str(res.get("quarantine_reason") or "")
                q_cat = str(res.get("quarantine_category") or "")
                in_dom_p = float(res.get("in_domain_prob", 1.0))
                mail_status = "HELD FOR REVIEW" if is_q else "ROUTED"
                now_iso = utc_now_iso()

                with _DB_LOCK:
                    conn = get_conn()
                    try:
                        conn.execute(
                            """
                            INSERT INTO sent_mails (
                                sender_name, sender_email, subject, body, attachment_name, attachment_notes,
                                ticket_id, routed_department, department_label, priority, status, quarantine_reason, sent_at, updated_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                            """,
                            (sender_name, sender_email, subject, body, att_name, att_notes, tcode, dept, dlabel, prio, mail_status, q_reason, now_iso, now_iso),
                        )
                        conn.commit()
                    finally:
                        conn.close()

                out = {
                    "time": datetime.now(_IST).strftime("%H:%M:%S"),
                    "sender": sender_email,
                    "sender_name": sender_name,
                    "subject": subject,
                    "ticket_id": tcode,
                    "complaint_id": res.get("complaint_id"),
                    "department": dept,
                    "routed_to": dept,
                    "department_label": dlabel,
                    "priority": prio,
                    "sop_id": res.get("sop_id"),
                    "attachment_name": att_name,
                    "timings_ms": res.get("timings_ms"),
                    "routing_mode": rmode,
                    "injection_flagged": bool(res.get("injection_flagged", False)),
                    "quarantine_category": q_cat,
                    "quarantine_reason": q_reason,
                    "in_domain_prob": in_dom_p,
                    "zone": str(res.get("zone") or ""),
                    "normalizer_corrections": list(res.get("normalizer_corrections") or []),
                    "winning_clause": res.get("winning_clause"),
                    "feedback_memory_match": bool(res.get("feedback_memory_match", False)),
                    "feedback_memory_sim": res.get("feedback_memory_sim"),
                    "feedback_memory_dept": res.get("feedback_memory_dept"),
                    "status": mail_status,
                }
                if idem_key:
                    with _IDEM_LOCK:
                        if len(_IDEM_CACHE) >= 256:
                            _IDEM_CACHE.pop(next(iter(_IDEM_CACHE)), None)
                        _IDEM_CACHE[idem_key] = (time.monotonic() + _IDEM_TTL_SEC, 200, dict(out))
                self._send_json(200, out)
                return
            finally:
                if idem_key and owns_inflight:
                    with _IDEM_LOCK:
                        ev = _IDEM_INFLIGHT.pop(idem_key, None)
                    if ev is not None:
                        ev.set()

        self._send_json(404, {"code": "NOT_FOUND", "path": path})


def _dispatch_asgi_sync(
    method: str,
    raw_target: str,
    headers_list: list[tuple[bytes, bytes]],
    body: bytes,
    client_addr: tuple[str, int],
) -> tuple[int, list[tuple[bytes, bytes]], bytes]:
    """Invoke the hardened Handler synchronously against in-memory buffers for ASGI (uvicorn)."""
    hdr_lines = [f"{method} {raw_target} HTTP/1.1\r\n".encode("latin-1")]
    has_cl = False
    for k, v in headers_list:
        if k.lower() == b"content-length":
            has_cl = True
        hdr_lines.append(k + b": " + v + b"\r\n")
    if body and not has_cl:
        hdr_lines.append(f"Content-Length: {len(body)}\r\n".encode("latin-1"))
    hdr_lines.append(b"\r\n")
    raw_in = b"".join(hdr_lines) + body

    rfile = io.BytesIO(raw_in)
    wfile = io.BytesIO()

    class _ASGIHandler(Handler):
        def __init__(self) -> None:
            self.rfile = rfile
            self.wfile = wfile
            self.client_address = client_addr
            self.server = None
            self.close_connection = True
            self.requestline = ""
            self.command = ""
            self.path = ""
            self.request_version = "HTTP/1.1"
            self.headers = email.message.Message()

    h = _ASGIHandler()
    h.raw_requestline = h.rfile.readline(65537)
    if h.parse_request():
        mname = f"do_{h.command}"
        fn = getattr(h, mname, None)
        if fn is None:
            h._send_json(405, {"code": "METHOD_NOT_ALLOWED"})
        else:
            fn()

    raw_out = wfile.getvalue()
    head, _, resp_body = raw_out.partition(b"\r\n\r\n")
    lines = head.split(b"\r\n")
    status_code = 500
    if lines and lines[0].startswith(b"HTTP/"):
        parts = lines[0].split(b" ", 2)
        if len(parts) >= 2 and parts[1].isdigit():
            status_code = int(parts[1])
    resp_headers: list[tuple[bytes, bytes]] = []
    for line in lines[1:]:
        if b":" in line:
            hk, hv = line.split(b":", 1)
            k_low = hk.strip().lower()
            if k_low not in (b"server", b"date"):
                resp_headers.append((k_low, hv.strip()))
    return status_code, resp_headers, resp_body


async def app(scope: dict[str, Any], receive: Any, send: Any) -> None:
    """ASGI 3.0 application entrypoint for `uvicorn webmail_portal:app` (Docker / production)."""
    scope_type = scope.get("type")
    if scope_type == "lifespan":
        while True:
            msg = await receive()
            mtype = msg.get("type")
            if mtype == "lifespan.startup":
                try:
                    init_db()
                    await send({"type": "lifespan.startup.complete"})
                except Exception as exc:
                    await send({"type": "lifespan.startup.failed", "message": str(exc)})
                    return
            elif mtype == "lifespan.shutdown":
                await send({"type": "lifespan.shutdown.complete"})
                return
    if scope_type != "http":
        return

    chunks: list[bytes] = []
    more = True
    while more:
        msg = await receive()
        if msg.get("type") == "http.request":
            chunk = msg.get("body", b"")
            if chunk:
                chunks.append(chunk)
            more = bool(msg.get("more_body", False))
        else:
            more = False
    body = b"".join(chunks)

    method = str(scope.get("method", "GET")).upper()
    path = str(scope.get("path", "/"))
    qs = scope.get("query_string", b"")
    raw_target = path + (f"?{qs.decode('latin-1')}" if qs else "")
    headers_list = list(scope.get("headers") or [])
    client = scope.get("client") or ("127.0.0.1", 0)
    client_addr = (str(client[0]), int(client[1]))

    status_code, resp_headers, resp_body = await asyncio.to_thread(
        _dispatch_asgi_sync, method, raw_target, headers_list, body, client_addr
    )
    await send(
        {
            "type": "http.response.start",
            "status": status_code,
            "headers": resp_headers,
        }
    )
    await send(
        {
            "type": "http.response.body",
            "body": resp_body,
            "more_body": False,
        }
    )


if __name__ == "__main__":
    init_db()
    print("=" * 60)
    print(f"NexoraMail v3.8 Support Portal running at: http://{HOST}:{PORT}")
    print(f"Linked Complaint Pulse backend:            {CP_BASE}")
    print(f"Persistent SQLite Inbox DB:                {DB_PATH}")
    print("=" * 60)
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
