"""v5.0 SaaS — Pluggable Email Adapters & RFC 5322 Anti-Hijack Threading."""

from api.adapters.email.adapters import (
    GmailApiAdapter,
    ImapSmtpAdapter,
    MsGraphAdapter,
    NexoraMailAdapter,
    build_email_adapter,
)
from api.adapters.email.base import (
    EmailAdapter,
    InboundEmail,
    OutboundEnvelope,
    hmac_sender_hash,
    normalize_message_id,
    parse_authentication_results,
)
from api.adapters.email.threading import (
    ThreadResolution,
    ensure_threading_tables,
    process_inbound_with_threading,
    resolve_rfc5322_thread,
)

__all__ = [
    "EmailAdapter",
    "GmailApiAdapter",
    "ImapSmtpAdapter",
    "InboundEmail",
    "MsGraphAdapter",
    "NexoraMailAdapter",
    "OutboundEnvelope",
    "ThreadResolution",
    "build_email_adapter",
    "ensure_threading_tables",
    "hmac_sender_hash",
    "normalize_message_id",
    "parse_authentication_results",
    "process_inbound_with_threading",
    "resolve_rfc5322_thread",
]
