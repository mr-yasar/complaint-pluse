"""NexoraMail v3.7 — Signature Employee Support Portal & Bidirectional HMAC+Nonce Inbox (:8080).

Zero external CDNs. Pure-CSS motion system honoring prefers-reduced-motion.
Stores sent complaints, structured employee replies, and anti-replay nonces in SQLite WAL mode.
"""

from __future__ import annotations

import hashlib
import hmac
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

CP_BASE = validate_bridge_url(os.environ.get("CP_BASE_URL", "http://127.0.0.1:8000").rstrip("/"))
PORT = int(os.environ.get("NEXORA_MAIL_PORT", "8080"))
DB_PATH = Path(__file__).resolve().parent / "data" / "nexoramail.db"


def _bridge_secret() -> bytes:
    return get_bridge_hmac_secret()

_DB_LOCK = threading.Lock()
_IST = timezone(timedelta(hours=5, minutes=30))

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
<title>NexoraMail — Employee Support Portal</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; font-family: 'Segoe UI', system-ui, -apple-system, sans-serif; }
  body { background: #f1f5f9; color: #0f172a; height: 100vh; display: flex; flex-direction: column; overflow: hidden; }
  header {
    height: 60px; background: rgba(255,255,255,0.92); backdrop-filter: blur(8px);
    border-bottom: 1px solid #e2e8f0; display: flex; align-items: center; justify-content: space-between;
    padding: 0 22px; flex-shrink: 0; z-index: 20;
  }
  .brand { display: flex; align-items: center; gap: 10px; font-weight: 800; font-size: 16px; color: #0f172a; }
  .badge-n { width: 32px; height: 32px; border-radius: 9px; background: linear-gradient(135deg,#0284c7,#0369a1); color: #fff; display: grid; place-items: center; font-weight: 800; box-shadow: 0 2px 8px rgba(2,132,199,0.28); }
  .pill { display: inline-flex; align-items: center; gap: 7px; padding: 4px 11px; border-radius: 999px; font-size: 11px; font-weight: 700; white-space: nowrap; }
  .pill-ok { background: #ecfdf5; color: #047857; border: 1px solid #a7f3d0; }
  .pill-err { background: #fef2f2; color: #b91c1c; border: 1px solid #fecaca; }
  .pill-clock { background: #f8fafc; color: #334155; border: 1px solid #e2e8f0; font-variant-numeric: tabular-nums; }
  .radar-dot { position: relative; width: 8px; height: 8px; display: inline-flex; }
  .radar-dot::before { content: ''; position: absolute; inset: 0; border-radius: 50%; background: #10b981; animation: radar 1.8s cubic-bezier(0,0,0.2,1) infinite; }
  .radar-dot::after { content: ''; position: relative; width: 8px; height: 8px; border-radius: 50%; background: #059669; }
  .dot-err { width: 8px; height: 8px; border-radius: 50%; background: #ef4444; }
  @keyframes radar { 0% { transform: scale(1); opacity: 0.75; } 100% { transform: scale(2.2); opacity: 0; } }
  @keyframes unreadPulse { 0%,100% { transform: scale(1); } 50% { transform: scale(1.09); } }
  @keyframes drawerIn { from { transform: translate3d(34px,0,0); opacity: 0.4; } to { transform: translate3d(0,0,0); opacity: 1; } }
  @keyframes fadeIn { from { opacity: 0; } to { opacity: 1; } }
  .layout { flex: 1; display: flex; overflow: hidden; min-height: 0; }
  /* Non-clipping sticky flex sidebar for 1280x720 & 1366x768 */
  aside {
    width: 256px; background: #0f172a; color: #e2e8f0; padding: 14px;
    display: flex; flex-direction: column; height: 100%; position: sticky; top: 0; flex-shrink: 0; overflow: hidden;
  }
  .aside-nav { flex-shrink: 0; display: flex; flex-direction: column; gap: 5px; }
  .aside-presets { flex: 1; overflow-y: auto; display: flex; flex-direction: column; gap: 6px; padding-right: 2px; margin-top: 4px; min-height: 0; }
  .aside-presets::-webkit-scrollbar { width: 5px; }
  .aside-presets::-webkit-scrollbar-thumb { background: #334155; border-radius: 999px; }
  .aside-footer { flex-shrink: 0; margin-top: 10px; padding-top: 10px; border-top: 1px solid #1e293b; font-size: 11px; color: #94a3b8; line-height: 1.5; }
  .nav-btn {
    width: 100%; border: none; background: transparent; color: #cbd5e1; padding: 9px 12px;
    border-radius: 10px; cursor: pointer; display: flex; justify-content: space-between; align-items: center;
    font-size: 13px; font-weight: 600; text-align: left; transition: background 150ms, color 150ms;
  }
  .nav-btn:hover { background: #1e293b; color: #fff; }
  .nav-btn.active { background: #0284c7; color: #fff; }
  .cnt-badge { background: rgba(255,255,255,0.16); padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; }
  .cnt-unread { background: #ef4444; color: #fff; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; animation: unreadPulse 2s ease-in-out infinite; }
  .sec-lbl { font-size: 10px; text-transform: uppercase; letter-spacing: .08em; color: #64748b; padding: 12px 8px 4px; font-weight: 700; flex-shrink: 0; }
  .preset-btn {
    width: 100%; text-align: left; background: #1e293b; border: 1px solid #334155; color: #e2e8f0;
    border-radius: 8px; padding: 7px 10px; font-size: 11px; cursor: pointer; font-weight: 600; flex-shrink: 0; transition: border-color 140ms, background 140ms;
  }
  .preset-btn:hover { border-color: #38bdf8; background: #0c4a6e; }
  main { flex: 1; padding: 20px 24px; overflow-y: auto; min-width: 0; }
  .card {
    background: #fff; border: 1px solid #e2e8f0; border-radius: 14px;
    box-shadow: 0 4px 16px rgba(15,23,42,0.05); overflow: hidden; max-width: 1120px; margin: 0 auto;
  }
  .card-hd {
    padding: 14px 20px; border-bottom: 1px solid #f1f5f9; background: #f8fafc;
    display: flex; justify-content: space-between; align-items: center; gap: 10px;
  }
  .card-hd h2 { font-size: 14px; font-weight: 800; color: #0f172a; }
  .form { padding: 18px 20px; display: flex; flex-direction: column; gap: 12px; }
  .row2 { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  label.fld { display: flex; flex-direction: column; gap: 4px; font-size: 11px; font-weight: 700; color: #475569; text-transform: uppercase; }
  input, textarea, select {
    border: 1px solid #cbd5e1; border-radius: 9px; padding: 9px 12px; font-size: 13px; color: #0f172a; outline: none; background: #fff;
  }
  input:focus, textarea:focus, select:focus { border-color: #0284c7; box-shadow: 0 0 0 3px rgba(2,132,199,0.12); }
  textarea { min-height: 145px; resize: vertical; line-height: 1.5; }
  .btn-primary {
    background: #0284c7; color: #fff; border: none; border-radius: 9px; padding: 10px 20px;
    font-weight: 700; font-size: 13px; cursor: pointer; transition: background 150ms, transform 120ms;
  }
  .btn-primary:hover { background: #0369a1; }
  .btn-primary:disabled { opacity: 0.65; cursor: not-allowed; }
  .btn-ghost { background: #fff; border: 1px solid #cbd5e1; color: #334155; border-radius: 9px; padding: 7px 13px; font-size: 12px; font-weight: 600; cursor: pointer; }
  .btn-ghost:hover { background: #f8fafc; }
  .btn-amber { background: #b45309; color: #fff; border: none; border-radius: 8px; padding: 7px 14px; font-size: 12px; font-weight: 700; cursor: pointer; margin-top: 8px; }
  .btn-amber:hover { background: #92400e; }
  .btn-green { background: #047857; color: #fff; border: none; border-radius: 8px; padding: 7px 14px; font-size: 12px; font-weight: 700; cursor: pointer; margin-top: 8px; }
  .btn-green:hover { background: #065f46; }
  .receipt { padding: 14px 16px; border-radius: 11px; background: #ecfdf5; border: 1px solid #86efac; color: #065f46; font-size: 12px; }
  .receipt-warn { padding: 14px 16px; border-radius: 11px; background: #fffbeb; border: 1px solid #fcd34d; color: #92400e; font-size: 12px; min-width: 0; overflow-wrap: anywhere; word-break: break-word; }
  .receipt-err { padding: 12px 16px; border-radius: 11px; background: #fef2f2; border: 1px solid #fecaca; color: #991b1b; font-size: 12px; }
  .pipe-steps { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; margin-bottom: 8px; }
  .pipe-chip { display: inline-flex; align-items: center; gap: 4px; background: rgba(255,255,255,0.85); border: 1px solid #a7f3d0; color: #065f46; border-radius: 999px; padding: 2px 9px; font-size: 10px; font-weight: 700; white-space: nowrap; }
  .pipe-chip.warn { border-color: #fcd34d; color: #92400e; }
  .pipe-arrow { color: #64748b; font-size: 11px; }
  table.sent-tbl { width: 100%; border-collapse: collapse; font-size: 12px; table-layout: fixed; }
  table.sent-tbl th { text-align: left; padding: 10px 12px; background: #f8fafc; border-bottom: 1px solid #e2e8f0; color: #64748b; font-size: 10px; text-transform: uppercase; letter-spacing: .05em; white-space: nowrap; }
  table.sent-tbl td { padding: 11px 12px; border-bottom: 1px solid #f1f5f9; vertical-align: middle; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  table.sent-tbl th:nth-child(1), table.sent-tbl td:nth-child(1) { width: 92px; }
  table.sent-tbl th:nth-child(2), table.sent-tbl td:nth-child(2) { width: 192px; }
  table.sent-tbl th:nth-child(3), table.sent-tbl td:nth-child(3) { width: 68px; }
  table.sent-tbl th:nth-child(5), table.sent-tbl td:nth-child(5) { width: 126px; }
  table.sent-tbl th:nth-child(6), table.sent-tbl td:nth-child(6) { width: 138px; }
  table.sent-tbl th:nth-child(7), table.sent-tbl td:nth-child(7) { width: 146px; }
  tr.clickable:hover { background: #f0f9ff; cursor: pointer; }
  .dept-tag { display: inline-flex; align-items: center; gap: 6px; padding: 2px 9px; border-radius: 999px; font-size: 10px; font-weight: 700; line-height: 1.2; white-space: nowrap; border: 1px solid #cbd5e1; background: #f1f5f9; color: #0f172a; }
  .dept-IT_ACCESS { background: #eef2ff; color: #3730a3; border-color: #c7d2fe; }
  .dept-NETWORK { background: #ecfeff; color: #155e75; border-color: #a5f3fc; }
  .dept-APPLICATION { background: #f5f3ff; color: #5b21b6; border-color: #ddd6fe; }
  .dept-SECURITY { background: #fff1f2; color: #9f1239; border-color: #fecdd3; }
  .dept-PAYMENT { background: #ecfdf5; color: #065f46; border-color: #a7f3d0; }
  .dept-NON_IT { background: #fffbeb; color: #92400e; border-color: #fde68a; }
  .dept-UNASSIGNED { background: #fef3c7; color: #92400e; border-color: #f59e0b; }
  .st-RESOLVED { background: #d1fae5; color: #065f46; border-color: #6ee7b7; }
  .st-REPLIED { background: #dbeafe; color: #1e40af; border-color: #93c5fd; }
  .st-HELD, .st-DISMISSED { background: #fef3c7; color: #92400e; border-color: #f59e0b; }
  .sla-pill { display: inline-flex; align-items: center; padding: 2px 8px; border-radius: 999px; font-size: 10px; font-weight: 700; background: #f0f9ff; color: #0369a1; border: 1px solid #bae6fd; white-space: nowrap; }
  .inbox-item { padding: 18px 20px; border-bottom: 1px solid #f1f5f9; cursor: pointer; min-width: 0; overflow-wrap: anywhere; word-break: break-word; transition: background 140ms; }
  .inbox-item.unread { background: #f0f9ff; border-left: 3px solid #0284c7; }
  .inbox-item:hover { background: #f8fafc; }
  .emp-card { border: 1px solid #e2e8f0; border-radius: 12px; padding: 14px; background: #fff; margin-top: 8px; }
  .emp-box { border-radius: 9px; padding: 10px 12px; margin-top: 8px; font-size: 12px; line-height: 1.5; }
  .emp-box.doing { background: #f0f9ff; border: 1px solid #bae6fd; color: #0c4a6e; }
  .emp-box.next { background: #f8fafc; border: 1px solid #e2e8f0; color: #334155; }
  .emp-box h4 { font-size: 10px; text-transform: uppercase; letter-spacing: .06em; margin-bottom: 4px; font-weight: 800; }
  .emp-box ol { margin: 4px 0 0 18px; }
  .stepper { display: flex; align-items: center; gap: 6px; padding: 10px 12px; background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; margin-bottom: 8px; flex-wrap: wrap; }
  .step-node { display: inline-flex; align-items: center; gap: 6px; font-size: 11px; font-weight: 700; color: #94a3b8; white-space: nowrap; }
  .step-node.done { color: #047857; }
  .step-node.active { color: #0284c7; }
  .step-node.held { color: #b45309; }
  .step-line { width: 18px; height: 2px; background: #cbd5e1; border-radius: 2px; }
  .step-line.done { background: #10b981; }
  .drawer-bg { position: fixed; inset: 0; background: rgba(15,23,42,0.45); backdrop-filter: blur(2px); display: flex; justify-content: flex-end; z-index: 40; animation: fadeIn 180ms ease-out both; }
  .drawer { width: 100%; max-width: 620px; background: #fff; height: 100%; display: flex; flex-direction: column; box-shadow: -8px 0 32px rgba(15,23,42,0.22); overflow-x: hidden; animation: drawerIn 230ms cubic-bezier(0.16,1,0.3,1) both; }
  .drawer-hd { background: #0f172a; color: #fff; padding: 16px 20px; display: flex; justify-content: space-between; align-items: center; gap: 10px; min-width: 0; flex-shrink: 0; }
  .drawer-bd { flex: 1; overflow-y: auto; overflow-x: hidden; padding: 18px 20px; display: flex; flex-direction: column; gap: 12px; min-width: 0; }
  .timeline { position: relative; padding-left: 20px; display: flex; flex-direction: column; gap: 12px; }
  .timeline::before { content: ''; position: absolute; left: 6px; top: 8px; bottom: 8px; width: 2px; background: #e2e8f0; }
  .tl-item { position: relative; min-width: 0; }
  .tl-dot { position: absolute; left: -19px; top: 14px; width: 10px; height: 10px; border-radius: 50%; background: #0284c7; border: 2px solid #fff; box-shadow: 0 0 0 1px #cbd5e1; }
  .tl-dot.resolved { background: #059669; }
  .tl-dot.warn { background: #d97706; }
  .timeline-card { border: 1px solid #e2e8f0; border-radius: 10px; padding: 12px 14px; font-size: 12px; background: #fff; min-width: 0; max-width: 100%; overflow-wrap: anywhere; word-break: break-word; }
  .timeline-card.reply { border-color: #93c5fd; background: #f8fafc; }
  .timeline-card.resolved { border-color: #6ee7b7; background: #ecfdf5; }
  .timeline-card.quarantined { border-color: #f59e0b; background: #fffbeb; color: #92400e; }
  .ref-foot { margin-top: 8px; padding-top: 6px; border-top: 1px dashed #cbd5e1; font-size: 10px; color: #64748b; display: flex; justify-content: space-between; flex-wrap: wrap; gap: 6px; }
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
      <button id="nav-compose" class="nav-btn active" onclick="showTab('compose')"><span>Compose Mail</span></button>
      <button id="nav-sent" class="nav-btn" onclick="showTab('sent')"><span>Sent Complaints</span><span id="sentCnt" class="cnt-badge">0</span></button>
      <button id="nav-inbox" class="nav-btn" onclick="showTab('inbox')"><span>Support Inbox</span><span id="inboxUnread" class="cnt-badge">0</span></button>
    </div>

    <div class="sec-lbl">6-Dept Demo Presets</div>
    <div class="aside-presets">
      <button class="preset-btn" onclick="loadPreset('acc')">IT Access • MFA Reset</button>
      <button class="preset-btn" onclick="loadPreset('net')">Network • VPN Outage</button>
      <button class="preset-btn" onclick="loadPreset('app')">Application • ERP 502</button>
      <button class="preset-btn" onclick="loadPreset('sec')">Security • Ransomware</button>
      <button class="preset-btn" onclick="loadPreset('pay')">Payment • Gateway Failure</button>
      <button class="preset-btn" onclick="loadPreset('nit')">Non-IT • Broken Chair</button>
    </div>

    <div class="aside-footer">
      HMAC-SHA256 + Nonce Bridge<br/>
      <a href="http://127.0.0.1:8000" target="_blank" style="color:#38bdf8;text-decoration:none;font-weight:700;">Open Complaint Pulse ↗</a>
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
          <button class="btn-ghost" onclick="clearCompose()">Clear Form</button>
          <button id="sendBtn" class="btn-primary" onclick="sendMail()">Send to Support</button>
        </div>
        <div id="receiptBox" class="hidden"></div>
      </div>
    </div>

    <div id="tab-sent" class="card hidden">
      <div class="card-hd">
        <h2>Sent Complaints</h2>
        <button class="btn-ghost" onclick="loadSent()">Refresh</button>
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
        <button class="btn-ghost" onclick="loadInbox()">Refresh Inbox</button>
      </div>
      <div id="inboxList"></div>
    </div>
  </main>
</div>

<div id="threadModal" class="drawer-bg hidden" onclick="if(event.target===this) closeThread()">
  <div class="drawer">
    <div class="drawer-hd">
      <div style="min-width:0;"><strong id="threadTitle">Ticket Thread</strong><div id="threadSub" style="font-size:11px;color:#94a3b8;margin-top:2px;"></div></div>
      <button class="btn-ghost" style="padding:4px 10px;flex-shrink:0;" onclick="closeThread()">Close (Esc)</button>
    </div>
    <div id="threadBody" class="drawer-bd"></div>
  </div>
</div>

<script>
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
}

function clearCompose() {
  document.getElementById("subject").value = "";
  document.getElementById("body").value = "";
  document.getElementById("attName").value = "";
  document.getElementById("attNotes").value = "";
  document.getElementById("receiptBox").className = "hidden";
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

async function sendMail() {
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
  btn.disabled = true; btn.textContent = "Sending via HMAC Bridge...";
  try {
    const r = await fetch("/api/mail/send", { method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload) });
    const d = await r.json();
    if (!r.ok) {
      box.className = "receipt-err"; box.textContent = "Delivery failed: " + (d.error || JSON.stringify(d));
    } else if (d.department === "UNASSIGNED" || d.routing_mode === "OOD_QUARANTINED") {
      const ms = (d.timings_ms && d.timings_ms.total_ms) ? `${d.timings_ms.total_ms}ms` : "fast";
      clearCompose();
      box.className = "receipt-warn";
      box.innerHTML = `<div class="pipe-steps"><span class="pipe-chip warn">✓ Sent</span><span class="pipe-arrow">→</span><span class="pipe-chip warn">✓ HMAC Verified</span><span class="pipe-arrow">→</span><span class="pipe-chip warn">✓ AI Triaged (${esc(ms)})</span><span class="pipe-arrow">→</span><span class="pipe-chip warn">⚠ Held for Admin Review</span></div>
      <strong>${esc(d.ticket_id)}</strong> &bull; <span class="dept-tag dept-UNASSIGNED">Needs Review • OOD</span>
      <div style="margin-top:6px;">${esc(d.quarantine_reason || 'This message appeared unrelated to enterprise support and was held for review.')}</div>
      <div><button class="btn-amber" onclick="openThread('${esc(d.ticket_id)}')">Edit &amp; Resend with More Details</button></div>`;
      btn.textContent = "Held for Review";
      loadCounts();
    } else {
      const ms = (d.timings_ms && d.timings_ms.total_ms) ? `${d.timings_ms.total_ms}ms` : "fast";
      clearCompose();
      box.className = "receipt";
      box.innerHTML = `<div class="pipe-steps"><span class="pipe-chip">✓ Sent</span><span class="pipe-arrow">→</span><span class="pipe-chip">✓ HMAC Verified</span><span class="pipe-arrow">→</span><span class="pipe-chip">✓ AI Triaged (${esc(ms)})</span><span class="pipe-arrow">→</span><span class="pipe-chip">✓ Routed to ${esc(d.department_label || d.department)}</span></div>
      <strong>Ticket Created &amp; Routed!</strong> &bull; <strong>${esc(d.ticket_id)}</strong> &bull; <span class="dept-tag dept-${esc(d.department)}">${esc(d.department_label || d.department)}</span> &bull; Priority: <strong>${esc(d.priority)}</strong>`;
      btn.textContent = "Sent & Routed ✓";
      loadCounts();
    }
  } catch (e) {
    box.className = "receipt-err"; box.textContent = "Network error: " + e.message;
  } finally {
    setTimeout(() => { btn.disabled = false; btn.textContent = "Send to Support"; }, 1200);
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
    <tr class="clickable" onclick="openThread('${esc(m.ticket_id)}')">
      <td><strong style="color:#0369a1;font-family:Consolas,monospace;">${esc(m.ticket_id)}</strong></td>
      <td><span class="dept-tag dept-${esc(m.routed_department)}">${esc(m.department_label || m.routed_department)}</span></td>
      <td><strong>${esc(m.priority)}</strong></td>
      <td title="${esc(m.subject)}">${esc(m.subject)}</td>
      <td title="${esc(m.attachment_name || '')}">${m.attachment_name ? '📎 ' + esc(m.attachment_name) : '<span style="color:#94a3b8;">—</span>'}</td>
      <td><span class="dept-tag ${esc(stCls)}">${esc(m.status)}</span></td>
      <td style="color:#64748b;font-size:11px;">${fmtIst(m.sent_at)}</td>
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
        <strong style="font-size:12px;">${esc(m.officer_name)}</strong>
        <span style="font-family:Consolas,monospace;font-size:11px;color:#0369a1;">${esc(m.ticket_id)}</span>
        ${slaLabel ? `<span class="sla-pill">${esc(slaLabel)}</span>` : ""}
      </div>
      <span style="font-size:11px;color:#64748b;white-space:nowrap;">${fmtIst(m.received_at)}</span>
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
    <div class="inbox-item ${m.is_read ? '' : 'unread'}" onclick="markRead(${m.id}, '${esc(m.ticket_id)}')">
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
      const resendBtn = d.sent.status === "HELD FOR REVIEW" ? `<div><button class="btn-amber" onclick="editAndResend()">Edit &amp; Resend with More Details</button></div>` : "";
      nodes.push(`<div class="tl-item"><span class="tl-dot warn"></span><div class="timeline-card quarantined"><div style="font-weight:700;margin-bottom:4px;">${esc(d.sent.status === "DISMISSED" ? "Dismissed by System Admin" : "Held for Admin Review (Out-of-Domain)")}</div><div>${esc(d.sent.quarantine_reason || "This email did not enter an automated department queue.")}</div>${resendBtn}</div></div>`);
    }
    nodes.push(`<div class="tl-item"><span class="tl-dot"></span><div class="timeline-card"><div style="font-weight:700;margin-bottom:4px;">Complaint Submitted • ${fmtIst(d.sent.sent_at)}</div><div style="font-size:11px;color:#64748b;margin-bottom:6px;">From: ${esc(d.sent.sender_name)} (${esc(d.sent.sender_email)})</div><div style="font-weight:700;margin-bottom:4px;overflow-wrap:anywhere;word-break:break-word;">${esc(d.sent.subject)}</div><div style="white-space:pre-wrap;overflow-wrap:anywhere;word-break:break-word;">${esc(d.sent.body)}</div>${d.sent.attachment_name ? `<div style="margin-top:8px;font-size:11px;color:#4338ca;">📎 ${esc(d.sent.attachment_name)} ${d.sent.attachment_notes ? '— ' + esc(d.sent.attachment_notes) : ''}</div>` : ''}</div></div>`);
  } else {
    nodes.push(`<div class="timeline">`);
  }
  (d.replies || []).forEach(r => {
    const isRes = r.status === "RESOLVED";
    const cls = isRes ? "timeline-card resolved" : "timeline-card reply";
    const dotCls = isRes ? "tl-dot resolved" : "tl-dot";
    const followBtn = isRes ? `<div><button class="btn-green" onclick="sendFollowUp('${esc(ticketId)}')">Need More Help? Send Follow-Up</button></div>` : "";
    const banner = isRes ? `<div style="font-weight:800;color:#065f46;margin-bottom:4px;">Resolved ✓</div>` : "";
    nodes.push(`<div class="tl-item"><span class="${dotCls}"></span><div class="${cls}">${banner}<div style="font-weight:700;margin-bottom:4px;">${esc(r.status)} • ${esc(r.officer_name)} (${esc(r.department_label)}) • ${fmtIst(r.received_at)}</div><div style="white-space:pre-wrap;overflow-wrap:anywhere;word-break:break-word;">${esc(cleanEmpText(r.reply_body))}</div>${followBtn}</div></div>`);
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
                f"default-src 'self'; script-src 'self' 'nonce-{csp_nonce}'; script-src-attr 'unsafe-inline'; "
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
            )
            raw = rendered.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self._send_security_headers(csp_nonce=nonce, is_api=False)
            self.end_headers()
            self.wfile.write(raw)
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
                                now_iso,
                                now_iso,
                            ),
                        )
                    conn.commit()
                finally:
                    conn.close()
            self._send_json(200, {"reset": True, "seeded": len(tickets)})
            return

        # 3. Send outgoing complaint email (:8080 -> :8000)
        if path in ("/api/mail/send", "/api/send"):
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
            self._send_json(200, out)
            return

        self._send_json(404, {"code": "NOT_FOUND", "path": path})


if __name__ == "__main__":
    init_db()
    print("=" * 60)
    print(f"NexoraMail v3.7 Support Portal running at: http://127.0.0.1:{PORT}")
    print(f"Linked Complaint Pulse backend:            {CP_BASE}")
    print(f"Persistent SQLite Inbox DB:                {DB_PATH}")
    print("=" * 60)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
