"""NexoraMail — Bidirectional HMAC+Nonce Employee Support Portal & Persistent SQLite Inbox (:8080).

Zero external CDNs. Stores sent complaints, idempotent officer replies, and anti-replay nonces
in SQLite WAL mode (nexoramail.db).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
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

CP_BASE = os.environ.get("CP_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
PORT = int(os.environ.get("NEXORA_MAIL_PORT", "8080"))
DB_PATH = Path(__file__).resolve().parent / "data" / "nexoramail.db"
BRIDGE_SECRET = (
    os.environ.get("NEXORA_BRIDGE_SECRET", "").strip()
    or "nexora-local-dev-bridge-secret-change-in-prod-2026"
).encode("utf-8")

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
                    status TEXT DEFAULT 'APPROVED_REPLIED',
                    received_at TEXT NOT NULL,
                    is_read INTEGER DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS bridge_nonces (
                    nonce TEXT PRIMARY KEY,
                    seen_at REAL NOT NULL
                );
                """
            )
            cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(sent_mails);").fetchall()}
            if "quarantine_reason" not in cols:
                conn.execute("ALTER TABLE sent_mails ADD COLUMN quarantine_reason TEXT DEFAULT '';")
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
    sig = hmac.new(BRIDGE_SECRET, msg, hashlib.sha256).hexdigest()
    return {
        "X-Nexora-Timestamp": ts,
        "X-Nexora-Nonce": nonce,
        "X-Nexora-Signature": sig,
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
    ts = int(ts_s)
    now = float(time.time())
    if abs(now - ts) > 300.0:
        return False, "expired_hmac_timestamp"
    msg = f"{ts}.{nc}.".encode("ascii") + raw_body
    expected = hmac.new(BRIDGE_SECRET, msg, hashlib.sha256).hexdigest().lower()
    if not hmac.compare_digest(sig, expected):
        return False, "invalid_hmac_signature"
    with _DB_LOCK:
        conn = get_conn()
        try:
            conn.execute("DELETE FROM bridge_nonces WHERE seen_at < ?;", (now - 600.0,))
            if conn.execute("SELECT 1 FROM bridge_nonces WHERE nonce = ?;", (nc,)).fetchone() is not None:
                return False, "BRIDGE_REPLAY_DETECTED"
            conn.execute("INSERT INTO bridge_nonces (nonce, seen_at) VALUES (?, ?);", (nc, now))
            conn.commit()
        finally:
            conn.close()
    return True, "ok"


def cp_request(method: str, path: str, payload: dict[str, Any] | None = None, signed: bool = False) -> tuple[int, Any]:
    hdrs = {"Accept": "application/json"}
    data = None
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
        if signed:
            hdrs.update(sign_bridge_v2(data))
    req = urllib.request.Request(CP_BASE + path, data=data, headers=hdrs, method=method)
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
  body { background: #f8fafc; color: #0f172a; height: 100vh; display: flex; flex-direction: column; overflow: hidden; }
  header {
    height: 60px; background: #ffffff; border-bottom: 1px solid #e2e8f0;
    display: flex; align-items: center; justify-content: space-between; padding: 0 22px; flex-shrink: 0;
  }
  .brand { display: flex; align-items: center; gap: 10px; font-weight: 800; font-size: 16px; color: #0f172a; }
  .badge-n { width: 32px; height: 32px; border-radius: 9px; background: #0284c7; color: #fff; display: grid; place-items: center; font-weight: 800; }
  .pill { display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px; border-radius: 999px; font-size: 11px; font-weight: 700; }
  .pill-ok { background: #ecfdf5; color: #047857; border: 1px solid #a7f3d0; }
  .pill-err { background: #fef2f2; color: #b91c1c; border: 1px solid #fecaca; }
  .pill-clock { background: #f1f5f9; color: #334155; border: 1px solid #e2e8f0; font-variant-numeric: tabular-nums; }
  .dot { width: 7px; height: 7px; border-radius: 50%; background: #10b981; }
  .dot.err { background: #ef4444; }
  .layout { flex: 1; display: flex; overflow: hidden; }
  aside {
    width: 252px; background: #0f172a; color: #e2e8f0; padding: 14px;
    display: flex; flex-direction: column; gap: 6px; overflow-y: auto; flex-shrink: 0;
  }
  .nav-btn {
    width: 100%; border: none; background: transparent; color: #cbd5e1; padding: 10px 12px;
    border-radius: 10px; cursor: pointer; display: flex; justify-content: space-between; align-items: center;
    font-size: 13px; font-weight: 600; text-align: left;
  }
  .nav-btn:hover { background: #1e293b; color: #fff; }
  .nav-btn.active { background: #0284c7; color: #fff; }
  .cnt-badge { background: rgba(255,255,255,0.16); padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; }
  .cnt-unread { background: #ef4444; color: #fff; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; }
  .sec-lbl { font-size: 10px; text-transform: uppercase; letter-spacing: .08em; color: #64748b; padding: 10px 8px 4px; font-weight: 700; }
  .preset-btn {
    width: 100%; text-align: left; background: #1e293b; border: 1px solid #334155; color: #e2e8f0;
    border-radius: 8px; padding: 7px 10px; font-size: 11px; cursor: pointer; font-weight: 600;
  }
  .preset-btn:hover { border-color: #38bdf8; background: #0c4a6e; }
  main { flex: 1; padding: 22px; overflow-y: auto; }
  .card {
    background: #fff; border: 1px solid #e2e8f0; border-radius: 14px;
    box-shadow: 0 2px 8px rgba(15,23,42,0.04); overflow: hidden; max-width: 1080px; margin: 0 auto;
  }
  .card-hd {
    padding: 14px 20px; border-bottom: 1px solid #f1f5f9; background: #f8fafc;
    display: flex; justify-content: space-between; align-items: center;
  }
  .card-hd h2 { font-size: 14px; font-weight: 800; color: #0f172a; }
  .form { padding: 18px 20px; display: flex; flex-direction: column; gap: 12px; }
  .row2 { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  label.fld { display: flex; flex-direction: column; gap: 4px; font-size: 11px; font-weight: 700; color: #475569; text-transform: uppercase; }
  input, textarea, select {
    border: 1px solid #cbd5e1; border-radius: 9px; padding: 9px 12px; font-size: 13px; color: #0f172a; outline: none; background: #fff;
  }
  input:focus, textarea:focus, select:focus { border-color: #0284c7; }
  textarea { min-height: 150px; resize: vertical; line-height: 1.5; }
  .btn-primary {
    background: #0284c7; color: #fff; border: none; border-radius: 9px; padding: 10px 20px;
    font-weight: 700; font-size: 13px; cursor: pointer;
  }
  .btn-primary:hover { background: #0369a1; }
  .btn-primary:disabled { opacity: 0.55; cursor: not-allowed; }
  .btn-ghost { background: #fff; border: 1px solid #cbd5e1; color: #334155; border-radius: 9px; padding: 8px 14px; font-size: 12px; font-weight: 600; cursor: pointer; }
  .receipt { padding: 14px 16px; border-radius: 10px; background: #ecfdf5; border: 1px solid #86efac; color: #065f46; font-size: 12px; }
  .receipt-err { padding: 12px 16px; border-radius: 10px; background: #fef2f2; border: 1px solid #fecaca; color: #991b1b; font-size: 12px; }
  .receipt-warn { padding: 14px 16px; border-radius: 10px; background: #fffbeb; border: 1px solid #fcd34d; color: #92400e; font-size: 12px; min-width: 0; overflow-wrap: anywhere; word-break: break-word; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; table-layout: fixed; }
  th { text-align: left; padding: 10px 14px; background: #f8fafc; border-bottom: 1px solid #e2e8f0; color: #64748b; font-size: 10px; text-transform: uppercase; letter-spacing: .05em; }
  td { padding: 11px 14px; border-bottom: 1px solid #f1f5f9; min-width: 0; overflow-wrap: anywhere; word-break: break-word; vertical-align: top; }
  tr.clickable:hover { background: #f0f9ff; cursor: pointer; }
  .dept-tag { display: inline-flex; align-items: center; gap: 6px; padding: 2px 9px; border-radius: 999px; font-size: 10px; font-weight: 700; line-height: 1.2; white-space: nowrap; border: 1px solid #cbd5e1; background: #f1f5f9; color: #0f172a; }
  table.sent-tbl { width: 100%; border-collapse: collapse; font-size: 12px; table-layout: fixed; }
  table.sent-tbl th:nth-child(1), table.sent-tbl td:nth-child(1) { width: 92px; }
  table.sent-tbl th:nth-child(2), table.sent-tbl td:nth-child(2) { width: 185px; }
  table.sent-tbl th:nth-child(3), table.sent-tbl td:nth-child(3) { width: 68px; }
  table.sent-tbl th:nth-child(5), table.sent-tbl td:nth-child(5) { width: 130px; }
  table.sent-tbl th:nth-child(6), table.sent-tbl td:nth-child(6) { width: 136px; }
  table.sent-tbl th:nth-child(7), table.sent-tbl td:nth-child(7) { width: 150px; }
  table.sent-tbl td { vertical-align: middle; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .btn-amber { background: #b45309; color: #fff; border: none; border-radius: 8px; padding: 7px 14px; font-size: 12px; font-weight: 700; cursor: pointer; margin-top: 8px; }
  .btn-amber:hover { background: #92400e; }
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
  .inbox-item { padding: 16px 20px; border-bottom: 1px solid #f1f5f9; cursor: pointer; min-width: 0; overflow-wrap: anywhere; word-break: break-word; }
  .inbox-item.unread { background: #f0f9ff; border-left: 3px solid #0284c7; }
  .inbox-item:hover { background: #f8fafc; }
  .drawer-bg { position: fixed; inset: 0; background: rgba(15,23,42,0.45); display: flex; justify-content: flex-end; z-index: 40; }
  .drawer { width: 100%; max-width: 600px; background: #fff; height: 100%; display: flex; flex-direction: column; box-shadow: -8px 0 32px rgba(15,23,42,0.2); overflow-x: hidden; }
  .drawer-hd { background: #0f172a; color: #fff; padding: 16px 20px; display: flex; justify-content: space-between; align-items: center; gap: 10px; min-width: 0; }
  .drawer-bd { flex: 1; overflow-y: auto; overflow-x: hidden; padding: 18px 20px; display: flex; flex-direction: column; gap: 12px; min-width: 0; }
  .timeline-card { border: 1px solid #e2e8f0; border-radius: 10px; padding: 12px 14px; font-size: 12px; background: #fff; min-width: 0; max-width: 100%; overflow-wrap: anywhere; word-break: break-word; }
  .timeline-card.reply { border-color: #93c5fd; background: #f8fafc; }
  .timeline-card.resolved { border-color: #6ee7b7; background: #ecfdf5; }
  .timeline-card.quarantined { border-color: #f59e0b; background: #fffbeb; color: #92400e; }
  .cit { display: inline-block; font-family: Consolas, monospace; font-size: 10px; background: #ecfdf5; color: #065f46; border: 1px solid #6ee7b7; padding: 1px 6px; border-radius: 4px; margin: 2px 4px 2px 0; }
  .hidden { display: none !important; }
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
    <span id="connPill" class="pill pill-err"><span id="connDot" class="dot err"></span><span id="connTxt">Checking :8000...</span></span>
    <span id="istClock" class="pill pill-clock">--:--:-- IST</span>
  </div>
</header>

<div class="layout">
  <aside>
    <button id="nav-compose" class="nav-btn active" onclick="showTab('compose')"><span>Compose Mail</span></button>
    <button id="nav-sent" class="nav-btn" onclick="showTab('sent')"><span>Sent Complaints</span><span id="sentCnt" class="cnt-badge">0</span></button>
    <button id="nav-inbox" class="nav-btn" onclick="showTab('inbox')"><span>Support Inbox</span><span id="inboxUnread" class="cnt-badge">0</span></button>

    <div class="sec-lbl">6-Dept Demo Presets</div>
    <button class="preset-btn" onclick="loadPreset('acc')">IT Access • MFA Reset</button>
    <button class="preset-btn" onclick="loadPreset('net')">Network • VPN Outage</button>
    <button class="preset-btn" onclick="loadPreset('app')">Application • ERP 502</button>
    <button class="preset-btn" onclick="loadPreset('sec')">Security • Ransomware</button>
    <button class="preset-btn" onclick="loadPreset('pay')">Payment • Gateway Failure</button>
    <button class="preset-btn" onclick="loadPreset('nit')">Non-IT • Broken Chair</button>

    <div style="margin-top:auto;padding-top:12px;border-top:1px solid #1e293b;font-size:11px;color:#94a3b8;">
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
      <div><strong id="threadTitle">Ticket Thread</strong><div id="threadSub" style="font-size:11px;color:#94a3b8;margin-top:2px;"></div></div>
      <button class="btn-ghost" style="padding:4px 10px;" onclick="closeThread()">Close</button>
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

async function checkHealth() {
  try {
    const r = await fetch("/api/health");
    const d = await r.json();
    const pill = document.getElementById("connPill");
    const dot = document.getElementById("connDot");
    const txt = document.getElementById("connTxt");
    if (d.connected) {
      pill.className = "pill pill-ok"; dot.className = "dot";
      txt.textContent = "CONNECTED • COMPLAINT PULSE :8000";
    } else {
      pill.className = "pill pill-err"; dot.className = "dot err";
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
  btn.disabled = true; btn.textContent = "Sending...";
  try {
    const r = await fetch("/api/mail/send", { method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload) });
    const d = await r.json();
    if (!r.ok) {
      box.className = "receipt-err"; box.textContent = "Delivery failed: " + (d.error || JSON.stringify(d));
    } else if (d.department === "UNASSIGNED" || d.routing_mode === "OOD_QUARANTINED") {
      clearCompose();
      box.className = "receipt-warn";
      box.innerHTML = `<strong>Held for Admin Review (Not Auto-Routed)</strong> &bull; <strong>${esc(d.ticket_id)}</strong> &bull; <span class="dept-tag dept-UNASSIGNED">Needs Review (Out-of-Domain)</span><div style="margin-top:6px;">${esc(d.quarantine_reason || 'This message appeared unrelated to enterprise support or contained unreadable text and was quarantined for manual review.')}</div>`;
      loadCounts();
    } else {
      clearCompose();
      box.className = "receipt";
      box.innerHTML = `<strong>Ticket Created &amp; Routed!</strong> &bull; <strong>${esc(d.ticket_id)}</strong> &bull; Routed to <span class="dept-tag dept-${esc(d.department)}">${esc(d.department_label || d.department)}</span> &bull; Priority: <strong>${esc(d.priority)}</strong> &bull; SOP: <strong>${esc(d.sop_id || 'Grounded')}</strong>`;
      loadCounts();
    }
  } catch (e) {
    box.className = "receipt-err"; box.textContent = "Network error: " + e.message;
  } finally {
    btn.disabled = false; btn.textContent = "Send to Support";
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
      <td style="white-space:nowrap;overflow:hidden;text-overflow:ellipsis;" title="${esc(m.subject)}">${esc(m.subject)}</td>
      <td style="white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">${m.attachment_name ? '📎 ' + esc(m.attachment_name) : '<span style="color:#94a3b8;">—</span>'}</td>
      <td><span class="dept-tag ${esc(stCls)}">${esc(m.status)}</span></td>
      <td style="color:#64748b;font-size:11px;white-space:nowrap;">${fmtIst(m.sent_at)}</td>
    </tr>`;
  }).join("");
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
  box.innerHTML = items.map(m => {
    const cits = (m.sop_citations || []).map(c => `<span class="cit">[CIT: ${esc(c)}]</span>`).join("");
    const steps = (m.resolution_steps || []).map(s => `<li>${esc(s)}</li>`).join("");
    return `
      <div class="inbox-item ${m.is_read ? '' : 'unread'}" onclick="markRead(${m.id}, '${esc(m.ticket_id)}')">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:6px;">
          <div>
            <span class="dept-tag dept-${esc(m.from_department)}">${esc(m.department_label)}</span>
            <strong style="margin-left:8px;font-size:12px;">${esc(m.officer_name)}</strong>
            <span style="margin-left:8px;font-family:Consolas,monospace;font-size:11px;color:#0369a1;">${esc(m.ticket_id)}</span>
          </div>
          <span style="font-size:11px;color:#64748b;">${fmtIst(m.received_at)}</span>
        </div>
        <div style="font-weight:700;font-size:13px;margin-bottom:4px;">${esc(m.subject)}</div>
        <div style="font-size:12px;color:#334155;white-space:pre-wrap;line-height:1.5;">${esc(m.reply_body)}</div>
        ${(cits || steps) ? `<details style="margin-top:8px;font-size:11px;"><summary style="cursor:pointer;font-weight:700;color:#065f46;">Referenced SOP (${esc(m.sop_id || 'KB')}) &amp; Verification Checklist</summary><div style="margin-top:6px;">${cits}</div>${steps ? `<ul style="margin:6px 0 0 18px;color:#334155;">${steps}</ul>` : ''}</details>` : ''}
      </div>`;
  }).join("");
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
  document.getElementById("threadTitle").textContent = "Thread " + ticketId;
  document.getElementById("threadSub").textContent = d.sent ? `${d.sent.department_label} • Status: ${d.sent.status}` : "";
  const cards = [];
  if (d.sent) {
    if (d.sent.routed_department === "UNASSIGNED" || d.sent.status === "HELD FOR REVIEW" || d.sent.status === "DISMISSED") {
      const resendBtn = d.sent.status === "HELD FOR REVIEW" ? `<div><button class="btn-amber" onclick="editAndResend()">Edit &amp; Resend with More Details</button></div>` : "";
      cards.push(`<div class="timeline-card quarantined"><div style="font-weight:700;margin-bottom:4px;">${esc(d.sent.status === "DISMISSED" ? "Dismissed by System Admin" : "Held for Admin Review (Out-of-Domain)")}</div><div>${esc(d.sent.quarantine_reason || "This email did not enter an automated department queue.")}</div>${resendBtn}</div>`);
    }
    cards.push(`<div class="timeline-card"><div style="font-weight:700;margin-bottom:4px;">Original Complaint • ${fmtIst(d.sent.sent_at)}</div><div style="font-size:11px;color:#64748b;margin-bottom:6px;">From: ${esc(d.sent.sender_name)} (${esc(d.sent.sender_email)})</div><div style="font-weight:700;margin-bottom:4px;overflow-wrap:anywhere;word-break:break-word;">${esc(d.sent.subject)}</div><div style="white-space:pre-wrap;overflow-wrap:anywhere;word-break:break-word;">${esc(d.sent.body)}</div>${d.sent.attachment_name ? `<div style="margin-top:8px;font-size:11px;color:#4338ca;">📎 ${esc(d.sent.attachment_name)} ${d.sent.attachment_notes ? '— ' + esc(d.sent.attachment_notes) : ''}</div>` : ''}</div>`);
  }
  (d.replies || []).forEach(r => {
    const cls = r.status === "RESOLVED" ? "timeline-card resolved" : (r.status === "ROUTED" ? "timeline-card" : "timeline-card reply");
    const cits = (r.sop_citations || []).map(c => `<span class="cit">[CIT: ${esc(c)}]</span>`).join("");
    cards.push(`<div class="${cls}"><div style="font-weight:700;margin-bottom:4px;">${esc(r.status)} • ${esc(r.officer_name)} (${esc(r.department_label)}) • ${fmtIst(r.received_at)}</div><div style="white-space:pre-wrap;overflow-wrap:anywhere;word-break:break-word;">${esc(r.reply_body)}</div>${cits ? `<div style="margin-top:6px;">${cits}</div>` : ''}</div>`);
  });
  document.getElementById("threadBody").innerHTML = cards.join("") || '<div style="color:#94a3b8;">No thread history found.</div>';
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

function closeThread() { document.getElementById("threadModal").classList.add("hidden"); }

updateClock(); setInterval(updateClock, 1000);
checkHealth(); setInterval(checkHealth, 8000);
loadCounts(); setInterval(() => { loadCounts(); if (!document.getElementById("tab-inbox").classList.contains("hidden")) loadInbox(); }, 5000);
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, code: int, obj: Any) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, fmt: str, *args: Any) -> None:
        pass

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path in ("/", "/index.html"):
            raw = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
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
            items = []
            for r in raw_rows:
                d = dict(r)
                d["sop_citations"] = json.loads(str(d.pop("sop_citations_json") or "[]"))
                d["resolution_steps"] = json.loads(str(d.pop("resolution_steps_json") or "[]"))
                d["is_read"] = bool(d["is_read"])
                items.append(d)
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
            replies = []
            for r in r_rows:
                d = dict(r)
                d["sop_citations"] = json.loads(str(d.pop("sop_citations_json") or "[]"))
                d["resolution_steps"] = json.loads(str(d.pop("resolution_steps_json") or "[]"))
                d["is_read"] = bool(d["is_read"])
                replies.append(d)
            self._send_json(200, {"ticket_id": ticket_id, "sent": dict(s_row) if s_row else None, "replies": replies})
        else:
            self._send_json(404, {"code": "NOT_FOUND", "path": path})

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(length) if length > 0 else b""

        # 1. Bidirectional HMAC+Nonce Reply Receiver (:8000 -> :8080)
        if path == "/api/mail/deliver-reply":
            ok, reason = verify_incoming_hmac_nonce(
                raw_body,
                self.headers.get("X-Nexora-Timestamp"),
                self.headers.get("X-Nexora-Nonce"),
                self.headers.get("X-Nexora-Signature"),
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
            with _DB_LOCK:
                conn = get_conn()
                try:
                    cur = conn.execute(
                        """
                        INSERT OR IGNORE INTO inbox_replies (
                            delivery_id, ticket_id, to_email, from_department, department_label,
                            officer_name, subject, reply_body, sop_id, sop_citations_json,
                            resolution_steps_json, status, received_at, is_read
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0);
                        """,
                        (
                            delivery_id,
                            ticket_id,
                            str(p.get("to_email") or ""),
                            str(p.get("from_department") or ""),
                            str(p.get("department_label") or ""),
                            str(p.get("officer_name") or ""),
                            str(p.get("subject") or ""),
                            str(p.get("reply_body") or ""),
                            str(p.get("sop_id") or ""),
                            json.dumps(p.get("sop_citations") or []),
                            json.dumps(p.get("resolution_steps") or []),
                            new_st,
                            str(p.get("sent_at") or now_iso),
                        ),
                    )
                    inserted = cur.rowcount > 0
                    if event_kind == "DISMISSED":
                        conn.execute(
                            "UPDATE sent_mails SET status = 'DISMISSED', resolution_note = ?, updated_at = ? WHERE ticket_id = ?;",
                            (str(p.get("reply_body") or ""), now_iso, ticket_id),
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
                            (str(p.get("reply_body") or ""), now_iso, ticket_id),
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

        # 2b. Signed Admin Reset (:8000 -> :8080) to mirror Clean 6-Dept Starter set
        if path == "/api/mail/admin-reset":
            ok, reason = verify_incoming_hmac_nonce(
                raw_body,
                self.headers.get("X-Nexora-Timestamp"),
                self.headers.get("X-Nexora-Nonce"),
                self.headers.get("X-Nexora-Signature"),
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

            cp_payload: dict[str, Any] = {
                "sender": sender_email,
                "subject": subject,
                "body": body,
            }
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
    print(f"NexoraMail Support Portal running at: http://127.0.0.1:{PORT}")
    print(f"Linked Complaint Pulse backend:       {CP_BASE}")
    print(f"Persistent SQLite Inbox DB:           {DB_PATH}")
    print("=" * 60)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
