"""Strict EmailAdapter protocol, typed envelopes, RFC 5322 helpers & Authentication-Results parser."""

from __future__ import annotations

import hashlib
import hmac
import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from api.crypto_vault import get_blind_index_key

_MSG_ID_RE = re.compile(r"<([^>\s]+)>")
_AUTH_TOKEN_RE = re.compile(r"\b(spf|dkim|dmarc)\s*=\s*([a-z0-9_-]+)", re.I)


def normalize_message_id(raw: str | None) -> str:
    """Normalize an RFC 5322 Message-ID / In-Reply-To token into lowercase bare form."""
    val = str(raw or "").strip()
    if not val:
        return ""
    m = _MSG_ID_RE.search(val)
    if m:
        val = m.group(1)
    else:
        val = val.strip("<>").strip()
    return val.lower()[:255]


def parse_references(raw: str | list[str] | None) -> list[str]:
    """Parse RFC 5322 References header into an ordered list of normalized IDs (left->right)."""
    if raw is None:
        return []
    if isinstance(raw, list):
        items = [normalize_message_id(x) for x in raw]
        return [x for x in items if x]
    txt = str(raw)
    found = [m.group(1).strip().lower()[:255] for m in _MSG_ID_RE.finditer(txt)]
    if found:
        return [x for x in found if x]
    return [normalize_message_id(tok) for tok in txt.split() if normalize_message_id(tok)]


def hmac_sender_hash(sender_email: str, *, tenant_id: str = "default") -> str:
    """Keyed HMAC-SHA256 hash of normalized sender email (scoped per tenant, zero plaintext)."""
    clean = str(sender_email or "").strip().lower()
    if "<" in clean and ">" in clean:
        m = _MSG_ID_RE.search(clean)
        if m:
            clean = m.group(1).strip().lower()
    key = get_blind_index_key()
    msg = f"{tenant_id}|{clean}".encode("utf-8")
    return hmac.new(key, msg, hashlib.sha256).hexdigest()


def parse_authentication_results(header_value: str | None) -> dict[str, Any]:
    """Parse Authentication-Results header into deterministic SPF/DKIM/DMARC verdicts & security boost."""
    raw = str(header_value or "").strip()
    verdicts: dict[str, str] = {"spf": "none", "dkim": "none", "dmarc": "none"}
    if raw:
        for mech, res in _AUTH_TOKEN_RE.findall(raw):
            verdicts[mech.lower()] = res.lower()

    boost = 0.0
    flags: list[str] = []
    if verdicts["spf"] in ("fail", "permerror"):
        boost += 0.30
        flags.append(f"spf={verdicts['spf']}")
    elif verdicts["spf"] == "softfail":
        boost += 0.15
        flags.append("spf=softfail")

    if verdicts["dkim"] in ("fail", "permerror"):
        boost += 0.30
        flags.append(f"dkim={verdicts['dkim']}")

    if verdicts["dmarc"] in ("fail", "reject", "quarantine"):
        boost += 0.35
        flags.append(f"dmarc={verdicts['dmarc']}")

    boost = min(0.95, round(boost, 4))
    return {
        "spf": verdicts["spf"],
        "dkim": verdicts["dkim"],
        "dmarc": verdicts["dmarc"],
        "phishing_boost": boost,
        "elevate_stage1_security": bool(boost >= 0.45),
        "flags": flags,
    }


@dataclass(frozen=True)
class InboundEmail:
    tenant_id: str
    sender_email: str
    subject: str
    body: str
    rfc_message_id: str
    in_reply_to: str = ""
    references: tuple[str, ...] = ()
    authentication_results: str = ""
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    folder: str = "INBOX"
    uidvalidity: str | None = None
    uid: int | None = None
    received_at: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class OutboundEnvelope:
    delivery_id: str
    tenant_id: str
    ticket_id: str
    to_email: str
    subject: str
    body: str
    in_reply_to: str = ""
    references: tuple[str, ...] = ()
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class EmailAdapter(Protocol):
    adapter_name: str

    async def fetch_inbound(self) -> list[InboundEmail]:
        ...

    async def send_reply(self, envelope: OutboundEnvelope) -> dict[str, Any]:
        ...

    async def health_check(self) -> dict[str, Any]:
        ...
