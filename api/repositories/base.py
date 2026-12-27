"""Repository protocol and per-tenant AES-256-GCM envelope encryption vault."""

from __future__ import annotations

import base64
import secrets
from typing import Any, Protocol, runtime_checkable

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from api.crypto_vault import get_pii_keyring


class TenantEnvelopeVault:
    """Master KEK wraps per-tenant AES-256 DEKs; PII stays AES-256-GCM+AAD encrypted per row."""

    def __init__(self, master_kek_bytes: bytes | None = None) -> None:
        if master_kek_bytes is not None:
            if len(master_kek_bytes) != 32:
                raise ValueError("Master KEK must be exactly 32 bytes (AES-256).")
            self._kek = master_kek_bytes
            self._kek_kid = "custom"
        else:
            kr = get_pii_keyring()
            kid = str(kr["active_kid"])
            self._kek = base64.b64decode(kr["keys"][kid].encode("ascii"))
            self._kek_kid = kid

    def generate_wrapped_dek(self, tenant_id: str) -> str:
        dek = secrets.token_bytes(32)
        nonce = secrets.token_bytes(12)
        aad = f"tenant-dek|{tenant_id}".encode("utf-8")
        ct = AESGCM(self._kek).encrypt(nonce, dek, aad)
        return f"dek:v1:{self._kek_kid}:{base64.b64encode(nonce + ct).decode('ascii')}"

    def unwrap_dek(self, tenant_id: str, wrapped_dek: str) -> bytes:
        parts = str(wrapped_dek).split(":", 3)
        if len(parts) != 4 or parts[0] != "dek" or parts[1] != "v1":
            raise ValueError("Malformed wrapped tenant DEK.")
        raw = base64.b64decode(parts[3].encode("ascii"))
        nonce, ct = raw[:12], raw[12:]
        aad = f"tenant-dek|{tenant_id}".encode("utf-8")
        return AESGCM(self._kek).decrypt(nonce, ct, aad)

    def encrypt_tenant_pii(self, tenant_id: str, record_id: str, plaintext: str, wrapped_dek: str) -> str:
        dek = self.unwrap_dek(tenant_id, wrapped_dek)
        nonce = secrets.token_bytes(12)
        aad = f"pii|{tenant_id}|{record_id}".encode("utf-8")
        ct = AESGCM(dek).encrypt(nonce, plaintext.encode("utf-8"), aad)
        return f"tp:v1:{base64.b64encode(nonce + ct).decode('ascii')}"

    def decrypt_tenant_pii(self, tenant_id: str, record_id: str, token: str, wrapped_dek: str) -> str:
        parts = str(token).split(":", 2)
        if len(parts) != 3 or parts[0] != "tp" or parts[1] != "v1":
            raise ValueError("Malformed tenant PII ciphertext.")
        dek = self.unwrap_dek(tenant_id, wrapped_dek)
        raw = base64.b64decode(parts[2].encode("ascii"))
        nonce, ct = raw[:12], raw[12:]
        aad = f"pii|{tenant_id}|{record_id}".encode("utf-8")
        return AESGCM(dek).decrypt(nonce, ct, aad).decode("utf-8")


@runtime_checkable
class ComplaintRepository(Protocol):
    backend_name: str

    def ensure_schema(self) -> None:
        ...

    def enqueue_outbox(self, *, tenant_id: str, delivery_id: str, event_type: str, payload: dict[str, Any], trace_id: str) -> int:
        ...

    def list_pending_outbox(self, *, limit: int = 25) -> list[dict[str, Any]]:
        ...
