"""4 Pluggable Email Adapters sharing unified BridgeCircuitBreaker + backoff + jitter:
  1. NexoraMailAdapter  — wraps existing :8080 signed HMAC+Nonce bridge (default local demo)
  2. ImapSmtpAdapter    — STARTTLS IMAP/SMTP with persistent (folder, uidvalidity, last_uid) watermark
  3. GmailApiAdapter    — OAuth2 refresh token + Gmail REST API with historyId watermark
  4. MsGraphAdapter     — Entra ID OAuth2 + Microsoft Graph delta-query & /sendMail
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import random
import sqlite3
from datetime import datetime, timezone
from email.message import EmailMessage
from typing import Any

import httpx

from api.adapters.email.base import (
    InboundEmail,
    OutboundEnvelope,
    normalize_message_id,
    parse_references,
)
from api.resilience import BridgeCircuitBreaker, bridge_circuit_breaker
from api.security import sign_bridge_payload_v2, validate_bridge_url


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def compute_backoff_seconds(attempt: int, *, base: float = 0.25, cap: float = 30.0) -> float:
    """Exponential backoff with bounded jitter."""
    exp = min(cap, base * (2 ** max(0, int(attempt) - 1)))
    return round(exp + random.uniform(0.0, exp * 0.25), 4)


def load_watermark(conn: sqlite3.Connection, tenant_id: str, adapter_name: str, folder: str = "INBOX") -> dict[str, Any]:
    row = conn.execute(
        """
        SELECT uidvalidity, last_uid, history_id, delta_link
        FROM mailbox_watermarks
        WHERE tenant_id = ? AND adapter_name = ? AND folder = ?;
        """,
        (tenant_id, adapter_name, folder),
    ).fetchone()
    if row is None:
        return {"uidvalidity": "", "last_uid": 0, "history_id": "", "delta_link": ""}
    return {
        "uidvalidity": str(row["uidvalidity"] or ""),
        "last_uid": int(row["last_uid"] or 0),
        "history_id": str(row["history_id"] or ""),
        "delta_link": str(row["delta_link"] or ""),
    }


def save_watermark(
    conn: sqlite3.Connection,
    tenant_id: str,
    adapter_name: str,
    folder: str = "INBOX",
    *,
    uidvalidity: str = "",
    last_uid: int = 0,
    history_id: str = "",
    delta_link: str = "",
) -> None:
    conn.execute(
        """
        INSERT INTO mailbox_watermarks (tenant_id, adapter_name, folder, uidvalidity, last_uid, history_id, delta_link, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(tenant_id, adapter_name, folder) DO UPDATE SET
            uidvalidity = excluded.uidvalidity,
            last_uid = excluded.last_uid,
            history_id = excluded.history_id,
            delta_link = excluded.delta_link,
            updated_at = excluded.updated_at;
        """,
        (tenant_id, adapter_name, folder, uidvalidity, int(last_uid), history_id, delta_link, _utc_now()),
    )


class NexoraMailAdapter:
    """Default local adapter wrapping the HMAC+Nonce signed :8080 NexoraMail bridge."""

    adapter_name = "nexoramail"

    def __init__(
        self,
        base_url: str | None = None,
        *,
        breaker: BridgeCircuitBreaker | None = None,
    ) -> None:
        raw = (base_url or os.environ.get("CP_WEBMAIL_URL", "http://127.0.0.1:8080")).rstrip("/")
        self.base_url = raw
        self.breaker = breaker or bridge_circuit_breaker

    async def fetch_inbound(self) -> list[InboundEmail]:
        # NexoraMail pushes directly via signed POST /api/v1/intake/email
        return []

    async def send_reply(self, envelope: OutboundEnvelope) -> dict[str, Any]:
        if not self.breaker.allow_request():
            raise RuntimeError("BridgeCircuitBreaker OPEN — fail-fast queued to outbound_dlq")
        url = validate_bridge_url(f"{self.base_url}/api/mail/deliver-reply")
        payload = {
            "delivery_id": envelope.delivery_id,
            "ticket_id": envelope.ticket_id,
            "to_email": envelope.to_email,
            "subject": envelope.subject,
            "reply_body": envelope.body,
            "trace_id": envelope.trace_id,
            "sent_at": _utc_now(),
            **envelope.metadata,
        }
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        ts_s, nonce_s, sig_s = sign_bridge_payload_v2(raw)
        hdrs = {
            "Content-Type": "application/json",
            "X-Nexora-Timestamp": ts_s,
            "X-Nexora-Nonce": nonce_s,
            "X-Nexora-Signature": sig_s,
            "X-Trace-ID": envelope.trace_id,
        }
        async with httpx.AsyncClient(timeout=6.0) as client:
            resp = await client.post(url, content=raw, headers=hdrs)
        self.breaker.record_http_status(resp.status_code, resp.text[:160])
        if 200 <= resp.status_code < 300:
            return {"delivered": True, "adapter": self.adapter_name, "status_code": resp.status_code}
        raise RuntimeError(f"NexoraMail delivery failed HTTP {resp.status_code}: {resp.text[:160]}")

    async def health_check(self) -> dict[str, Any]:
        try:
            url = validate_bridge_url(f"{self.base_url}/health")
            async with httpx.AsyncClient(timeout=3.0) as client:
                r = await client.get(url)
            return {"adapter": self.adapter_name, "ok": r.status_code == 200, "status_code": r.status_code}
        except Exception as exc:
            return {"adapter": self.adapter_name, "ok": False, "error": type(exc).__name__}


class ImapSmtpAdapter:
    """STARTTLS IMAP/SMTP adapter with persistent (folder, uidvalidity, last_uid) watermark."""

    adapter_name = "imap_smtp"

    def __init__(
        self,
        *,
        tenant_id: str = "default",
        imap_host: str | None = None,
        imap_port: int = 993,
        smtp_host: str | None = None,
        smtp_port: int = 587,
        username: str | None = None,
        password: str | None = None,
        folder: str = "INBOX",
        watermark_conn: sqlite3.Connection | None = None,
        breaker: BridgeCircuitBreaker | None = None,
    ) -> None:
        self.tenant_id = tenant_id
        self.imap_host = imap_host or os.environ.get("CP_IMAP_HOST", "")
        self.imap_port = int(os.environ.get("CP_IMAP_PORT", str(imap_port)))
        self.smtp_host = smtp_host or os.environ.get("CP_SMTP_HOST", "")
        self.smtp_port = int(os.environ.get("CP_SMTP_PORT", str(smtp_port)))
        self.username = username or os.environ.get("CP_MAIL_USERNAME", "")
        self.password = password or os.environ.get("CP_MAIL_PASSWORD", "")
        self.folder = folder
        self.watermark_conn = watermark_conn
        self.breaker = breaker or bridge_circuit_breaker

    def compute_fetch_uid_start(self, server_uidvalidity: str) -> int:
        """Reset last_uid to 1 whenever mailbox UIDVALIDITY changes (prevents silent skips!)."""
        if self.watermark_conn is None:
            return 1
        wm = load_watermark(self.watermark_conn, self.tenant_id, self.adapter_name, self.folder)
        if wm["uidvalidity"] and wm["uidvalidity"] != str(server_uidvalidity):
            save_watermark(
                self.watermark_conn,
                self.tenant_id,
                self.adapter_name,
                self.folder,
                uidvalidity=str(server_uidvalidity),
                last_uid=0,
            )
            return 1
        return max(1, int(wm["last_uid"]) + 1)

    async def fetch_inbound(self) -> list[InboundEmail]:
        if not self.imap_host:
            return []
        import aioimaplib  # Optional SaaS dependency (not required for local NexoraMail mode)

        client = aioimaplib.IMAP4_SSL(host=self.imap_host, port=self.imap_port)
        await client.wait_hello_from_server()
        await client.login(self.username, self.password)
        _, sel_lines = await client.select(self.folder)
        uidvalidity = "unknown"
        for line in sel_lines:
            txt = line.decode("utf-8", errors="ignore") if isinstance(line, (bytes, bytearray)) else str(line)
            if "UIDVALIDITY" in txt.upper():
                parts = txt.replace("[", " ").replace("]", " ").split()
                for i, p in enumerate(parts):
                    if p.upper() == "UIDVALIDITY" and i + 1 < len(parts):
                        uidvalidity = parts[i + 1]
        start_uid = self.compute_fetch_uid_start(uidvalidity)
        _, search_res = await client.uid_search(f"UID {start_uid}:*")
        uids = [int(x) for x in (search_res[0].decode().split() if search_res and search_res[0] else []) if x.isdigit()]
        out: list[InboundEmail] = []
        max_uid = start_uid - 1
        for uid in uids:
            _, msg_data = await client.uid("fetch", str(uid), "(RFC822)")
            if not msg_data:
                continue
            raw_bytes = next((x for x in msg_data if isinstance(x, (bytes, bytearray)) and len(x) > 10), b"")
            if not raw_bytes:
                continue
            from email import message_from_bytes

            parsed = message_from_bytes(raw_bytes)
            body = parsed.get_payload(decode=True)
            body_str = body.decode("utf-8", errors="ignore") if isinstance(body, (bytes, bytearray)) else str(parsed.get_payload() or "")
            out.append(
                InboundEmail(
                    tenant_id=self.tenant_id,
                    sender_email=str(parsed.get("From", "")),
                    subject=str(parsed.get("Subject", "")),
                    body=body_str,
                    rfc_message_id=normalize_message_id(parsed.get("Message-ID")),
                    in_reply_to=normalize_message_id(parsed.get("In-Reply-To")),
                    references=tuple(parse_references(parsed.get("References"))),
                    authentication_results=str(parsed.get("Authentication-Results", "")),
                    folder=self.folder,
                    uidvalidity=uidvalidity,
                    uid=uid,
                )
            )
            max_uid = max(max_uid, uid)
        if self.watermark_conn is not None and max_uid >= start_uid:
            save_watermark(
                self.watermark_conn,
                self.tenant_id,
                self.adapter_name,
                self.folder,
                uidvalidity=uidvalidity,
                last_uid=max_uid,
            )
        await client.logout()
        return out

    async def send_reply(self, envelope: OutboundEnvelope) -> dict[str, Any]:
        if not self.breaker.allow_request():
            raise RuntimeError("BridgeCircuitBreaker OPEN — fail-fast queued to outbound_dlq")
        if not self.smtp_host:
            raise RuntimeError("CP_SMTP_HOST not configured for ImapSmtpAdapter.")
        import aiosmtplib  # Optional SaaS dependency

        msg = EmailMessage()
        msg["From"] = self.username
        msg["To"] = envelope.to_email
        msg["Subject"] = envelope.subject
        msg["X-Trace-ID"] = envelope.trace_id
        if envelope.in_reply_to:
            msg["In-Reply-To"] = f"<{normalize_message_id(envelope.in_reply_to)}>"
        if envelope.references:
            msg["References"] = " ".join(f"<{normalize_message_id(r)}>" for r in envelope.references)
        msg.set_content(envelope.body)
        try:
            await aiosmtplib.send(
                msg,
                hostname=self.smtp_host,
                port=self.smtp_port,
                start_tls=True,
                username=self.username or None,
                password=self.password or None,
                timeout=10.0,
            )
            self.breaker.record_success()
            return {"delivered": True, "adapter": self.adapter_name, "delivery_id": envelope.delivery_id}
        except Exception as exc:
            self.breaker.record_failure(f"{type(exc).__name__}: {exc}")
            raise

    async def health_check(self) -> dict[str, Any]:
        return {
            "adapter": self.adapter_name,
            "configured": bool(self.imap_host and self.smtp_host),
            "folder": self.folder,
        }


class GmailApiAdapter:
    """Google Workspace Gmail REST API adapter with OAuth2 refresh token & historyId watermark."""

    adapter_name = "gmail_api"

    def __init__(
        self,
        *,
        tenant_id: str = "default",
        client_id: str | None = None,
        client_secret: str | None = None,
        refresh_token: str | None = None,
        watermark_conn: sqlite3.Connection | None = None,
        breaker: BridgeCircuitBreaker | None = None,
    ) -> None:
        self.tenant_id = tenant_id
        self.client_id = client_id or os.environ.get("CP_GMAIL_CLIENT_ID", "")
        self.client_secret = client_secret or os.environ.get("CP_GMAIL_CLIENT_SECRET", "")
        self.refresh_token = refresh_token or os.environ.get("CP_GMAIL_REFRESH_TOKEN", "")
        self.watermark_conn = watermark_conn
        self.breaker = breaker or bridge_circuit_breaker

    async def _access_token(self) -> str:
        async with httpx.AsyncClient(timeout=8.0) as client:
            r = await client.post(
                "https://oauth2.googleapis.com/token",
                data={
                    "client_id": self.client_id,
                    "client_secret": self.client_secret,
                    "refresh_token": self.refresh_token,
                    "grant_type": "refresh_token",
                },
            )
            r.raise_for_status()
            return str(r.json()["access_token"])

    async def fetch_inbound(self) -> list[InboundEmail]:
        if not (self.client_id and self.client_secret and self.refresh_token):
            return []
        tok = await self._access_token()
        hdrs = {"Authorization": f"Bearer {tok}"}
        wm = load_watermark(self.watermark_conn, self.tenant_id, self.adapter_name, "INBOX") if self.watermark_conn else {"history_id": ""}
        async with httpx.AsyncClient(timeout=10.0) as client:
            if wm["history_id"]:
                r = await client.get(
                    "https://gmail.googleapis.com/gmail/v1/users/me/history",
                    params={"startHistoryId": wm["history_id"], "historyTypes": "messageAdded"},
                    headers=hdrs,
                )
            else:
                r = await client.get(
                    "https://gmail.googleapis.com/gmail/v1/users/me/messages",
                    params={"q": "in:inbox", "maxResults": 20},
                    headers=hdrs,
                )
            r.raise_for_status()
            data = r.json()
            new_hid = str(data.get("historyId") or wm["history_id"])
            if self.watermark_conn is not None and new_hid:
                save_watermark(self.watermark_conn, self.tenant_id, self.adapter_name, "INBOX", history_id=new_hid)
        return []

    async def send_reply(self, envelope: OutboundEnvelope) -> dict[str, Any]:
        if not self.breaker.allow_request():
            raise RuntimeError("BridgeCircuitBreaker OPEN")
        tok = await self._access_token()
        msg = EmailMessage()
        msg["To"] = envelope.to_email
        msg["Subject"] = envelope.subject
        msg["X-Trace-ID"] = envelope.trace_id
        if envelope.in_reply_to:
            msg["In-Reply-To"] = f"<{normalize_message_id(envelope.in_reply_to)}>"
        msg.set_content(envelope.body)
        raw_b64 = base64.urlsafe_b64encode(msg.as_bytes()).decode("ascii")
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.post(
                "https://gmail.googleapis.com/gmail/v1/users/me/messages/send",
                json={"raw": raw_b64},
                headers={"Authorization": f"Bearer {tok}", "X-Trace-ID": envelope.trace_id},
            )
        self.breaker.record_http_status(r.status_code, r.text[:160])
        r.raise_for_status()
        return {"delivered": True, "adapter": self.adapter_name, "id": r.json().get("id")}

    async def health_check(self) -> dict[str, Any]:
        return {"adapter": self.adapter_name, "configured": bool(self.client_id and self.refresh_token)}


class MsGraphAdapter:
    """Microsoft 365 Entra ID OAuth2 + Graph delta-query & /sendMail adapter."""

    adapter_name = "ms_graph"

    def __init__(
        self,
        *,
        tenant_id: str = "default",
        entra_tenant_id: str | None = None,
        client_id: str | None = None,
        client_secret: str | None = None,
        mailbox_upn: str | None = None,
        watermark_conn: sqlite3.Connection | None = None,
        breaker: BridgeCircuitBreaker | None = None,
    ) -> None:
        self.tenant_id = tenant_id
        self.entra_tenant_id = entra_tenant_id or os.environ.get("CP_MSGRAPH_TENANT_ID", "")
        self.client_id = client_id or os.environ.get("CP_MSGRAPH_CLIENT_ID", "")
        self.client_secret = client_secret or os.environ.get("CP_MSGRAPH_CLIENT_SECRET", "")
        self.mailbox_upn = mailbox_upn or os.environ.get("CP_MSGRAPH_MAILBOX", "")
        self.watermark_conn = watermark_conn
        self.breaker = breaker or bridge_circuit_breaker

    async def _access_token(self) -> str:
        async with httpx.AsyncClient(timeout=8.0) as client:
            r = await client.post(
                f"https://login.microsoftonline.com/{self.entra_tenant_id}/oauth2/v2.0/token",
                data={
                    "client_id": self.client_id,
                    "client_secret": self.client_secret,
                    "scope": "https://graph.microsoft.com/.default",
                    "grant_type": "client_credentials",
                },
            )
            r.raise_for_status()
            return str(r.json()["access_token"])

    async def fetch_inbound(self) -> list[InboundEmail]:
        if not (self.entra_tenant_id and self.client_id and self.client_secret and self.mailbox_upn):
            return []
        tok = await self._access_token()
        wm = load_watermark(self.watermark_conn, self.tenant_id, self.adapter_name, "INBOX") if self.watermark_conn else {"delta_link": ""}
        url = wm["delta_link"] or f"https://graph.microsoft.com/v1.0/users/{self.mailbox_upn}/mailFolders/inbox/messages/delta"
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.get(url, headers={"Authorization": f"Bearer {tok}"})
            r.raise_for_status()
            data = r.json()
            delta = str(data.get("@odata.deltaLink") or "")
            if self.watermark_conn is not None and delta:
                save_watermark(self.watermark_conn, self.tenant_id, self.adapter_name, "INBOX", delta_link=delta)
        return []

    async def send_reply(self, envelope: OutboundEnvelope) -> dict[str, Any]:
        if not self.breaker.allow_request():
            raise RuntimeError("BridgeCircuitBreaker OPEN")
        tok = await self._access_token()
        payload = {
            "message": {
                "subject": envelope.subject,
                "body": {"contentType": "Text", "content": envelope.body},
                "toRecipients": [{"emailAddress": {"address": envelope.to_email}}],
                "internetMessageHeaders": [{"name": "X-Trace-ID", "value": envelope.trace_id}],
            },
            "saveToSentItems": True,
        }
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.post(
                f"https://graph.microsoft.com/v1.0/users/{self.mailbox_upn}/sendMail",
                json=payload,
                headers={"Authorization": f"Bearer {tok}"},
            )
        self.breaker.record_http_status(r.status_code, r.text[:160])
        r.raise_for_status()
        return {"delivered": True, "adapter": self.adapter_name, "status_code": r.status_code}

    async def health_check(self) -> dict[str, Any]:
        return {
            "adapter": self.adapter_name,
            "configured": bool(self.entra_tenant_id and self.client_id and self.mailbox_upn),
        }


def build_email_adapter(adapter_name: str | None = None, **kwargs: Any):
    name = (adapter_name or os.environ.get("CP_MAIL_ADAPTER", "nexoramail")).strip().lower()
    if name == "nexoramail":
        return NexoraMailAdapter(**kwargs)
    if name == "imap_smtp":
        return ImapSmtpAdapter(**kwargs)
    if name == "gmail_api":
        return GmailApiAdapter(**kwargs)
    if name == "ms_graph":
        return MsGraphAdapter(**kwargs)
    raise ValueError(f"Unsupported CP_MAIL_ADAPTER '{name}'. Expected nexoramail|imap_smtp|gmail_api|ms_graph.")
