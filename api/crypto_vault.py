"""Zero-Hardcoded-Secrets Cryptographic Keyring & AES-256-GCM+AAD PII Vault (v3.8).

Provides:
- CSPRNG 256-bit local vault bootstrap (`data/.secrets.local.json`, gitignored, restrictive ACL/chmod)
  when environment variables (`CP_PII_KEYRING`, `CP_JWT_SECRET`, `CP_AUDIT_HMAC_KEY`,
  `CP_BRIDGE_HMAC_SECRET`) are unset. Shared safely between `:8000` and `:8080`.
- Versioned AES-256-GCM encryption with mandatory Additional Authenticated Data (AAD) context
  binding (`enc:v1:<kid>:<base64(nonce_12B + ciphertext + tag_16B)>`).
- Zero-downtime `rotate_pii_key()` retaining prior keys for backward decryption while
  re-encrypting every SQLite `ticket_enterprise_meta.sender_original` row atomically.
- Keyed HMAC-SHA256 `blind_index_pii(email)` for lookup without plaintext storage.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import stat
import threading
import uuid
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

ENC_PREFIX = "enc:v1:"
_ENC_RE = re.compile(r"^enc:v1:([A-Za-z0-9_-]+):([A-Za-z0-9+/=]+)$")
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
VAULT_FILE_PATH = Path(
    os.environ.get("CP_SECRETS_VAULT_PATH", str(_PROJECT_ROOT / "data" / ".secrets.local.json"))
)
_VAULT_LOCK = threading.RLock()
_CACHED_VAULT: dict[str, Any] | None = None


def _restrict_file_permissions(path: Path) -> None:
    """Apply restrictive owner-only permissions on POSIX and best-effort on Windows."""
    try:
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
    except Exception:
        pass


def _b64_key() -> str:
    return base64.b64encode(secrets.token_bytes(32)).decode("ascii")


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{secrets.token_hex(4)}")
    raw = json.dumps(data, indent=2, sort_keys=True).encode("utf-8")
    tmp.write_bytes(raw)
    _restrict_file_permissions(tmp)
    os.replace(tmp, path)
    _restrict_file_permissions(path)


def _generate_default_vault() -> dict[str, Any]:
    return {
        "version": 1,
        "pii_keyring": {
            "active_kid": "k1",
            "keys": {"k1": _b64_key()},
        },
        "jwt_secret": secrets.token_urlsafe(48),
        "audit_hmac_key": _b64_key(),
        "bridge_hmac_secret": _b64_key(),
        "blind_index_key": _b64_key(),
    }


def _load_or_init_vault(*, force_reload: bool = False, read_only: bool = False) -> dict[str, Any]:
    global _CACHED_VAULT
    with _VAULT_LOCK:
        if _CACHED_VAULT is not None and not force_reload:
            return _CACHED_VAULT
        vault: dict[str, Any] | None = None
        if read_only and not VAULT_FILE_PATH.is_file():
            # Wait briefly for :8000 primary initializer to finish atomic write (zero split-brain)
            import time as _t

            for _ in range(25):
                if VAULT_FILE_PATH.is_file():
                    break
                _t.sleep(0.2)
        if VAULT_FILE_PATH.is_file():
            try:
                loaded = json.loads(VAULT_FILE_PATH.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    vault = loaded
            except Exception:
                vault = None
        if read_only:
            if vault is None:
                raise RuntimeError(
                    f"Secrets vault {VAULT_FILE_PATH} not initialized yet; start Complaint Pulse (:8000) or set env secrets."
                )
            _CACHED_VAULT = vault
            return vault
        dirty = False
        if vault is None:
            vault = _generate_default_vault()
            dirty = True
        else:
            if not isinstance(vault.get("pii_keyring"), dict) or not vault["pii_keyring"].get("keys"):
                vault["pii_keyring"] = {"active_kid": "k1", "keys": {"k1": _b64_key()}}
                dirty = True
            for k in ("jwt_secret", "audit_hmac_key", "bridge_hmac_secret", "blind_index_key"):
                if not isinstance(vault.get(k), str) or len(vault[k]) < 32:
                    vault[k] = secrets.token_urlsafe(48) if k == "jwt_secret" else _b64_key()
                    dirty = True
        if dirty:
            _atomic_write_json(VAULT_FILE_PATH, vault)
        _CACHED_VAULT = vault
        return vault


def get_pii_keyring(*, force_reload: bool = False) -> dict[str, Any]:
    env_raw = os.environ.get("CP_PII_KEYRING", "").strip()
    if env_raw:
        parsed = json.loads(env_raw)
        if not isinstance(parsed, dict) or not parsed.get("active_kid") or not isinstance(parsed.get("keys"), dict):
            raise ValueError("CP_PII_KEYRING must be JSON with active_kid and keys dict.")
        return parsed
    return _load_or_init_vault(force_reload=force_reload)["pii_keyring"]


def get_active_pii_kid() -> str:
    return str(get_pii_keyring()["active_kid"])


def _decode_32b_key(b64_or_raw: str) -> bytes:
    raw = base64.b64decode(b64_or_raw.encode("ascii"))
    if len(raw) != 32:
        raise ValueError(f"Expected 32-byte AES-256 key, got {len(raw)} bytes.")
    return raw


def get_jwt_secret() -> str:
    env_s = os.environ.get("CP_JWT_SECRET", "").strip()
    if env_s:
        if len(env_s) < 32:
            raise ValueError("CP_JWT_SECRET must be >= 32 characters.")
        return env_s
    return str(_load_or_init_vault()["jwt_secret"])


def get_audit_hmac_key() -> bytes:
    env_k = os.environ.get("CP_AUDIT_HMAC_KEY", "").strip()
    if env_k:
        try:
            raw = base64.b64decode(env_k.encode("ascii"))
            if len(raw) >= 16:
                return raw
        except Exception:
            pass
        return hashlib.sha256(env_k.encode("utf-8")).digest()
    return base64.b64decode(str(_load_or_init_vault()["audit_hmac_key"]).encode("ascii"))


def get_bridge_hmac_secret(*, read_only: bool = False) -> bytes:
    for env_name in ("CP_BRIDGE_HMAC_SECRET", "NEXORA_BRIDGE_SECRET"):
        val = os.environ.get(env_name, "").strip()
        if val:
            return val.encode("utf-8")
    return str(_load_or_init_vault(read_only=read_only)["bridge_hmac_secret"]).encode("utf-8")


def get_blind_index_key() -> bytes:
    env_k = os.environ.get("CP_BLIND_INDEX_KEY", "").strip()
    if env_k:
        return hashlib.sha256(env_k.encode("utf-8")).digest()
    return base64.b64decode(str(_load_or_init_vault()["blind_index_key"]).encode("ascii"))


def is_encrypted_pii(value: str | None) -> bool:
    return bool(value and _ENC_RE.match(str(value)))


def encrypt_pii(plaintext: str | None, aad_context: str) -> str:
    """Encrypt PII string using AES-256-GCM bound to aad_context. Never double-encrypts."""
    if plaintext is None:
        return ""
    text = str(plaintext)
    if text == "":
        return ""
    if is_encrypted_pii(text):
        return text
    if not aad_context:
        raise ValueError("aad_context is required for AES-256-GCM PII encryption.")
    kr = get_pii_keyring()
    kid = str(kr["active_kid"])
    key_bytes = _decode_32b_key(str(kr["keys"][kid]))
    nonce = os.urandom(12)
    ct = AESGCM(key_bytes).encrypt(nonce, text.encode("utf-8"), aad_context.encode("utf-8"))
    blob = base64.b64encode(nonce + ct).decode("ascii")
    return f"{ENC_PREFIX}{kid}:{blob}"


def decrypt_pii(value: str | None, aad_context: str) -> str:
    """Decrypt enc:v1:<kid>:<blob> verified against aad_context.

    Raises InvalidTag immediately on any 1-bit tamper or cross-row AAD swap!
    """
    if value is None:
        return ""
    s = str(value)
    if s == "":
        return ""
    m = _ENC_RE.match(s)
    if not m:
        raise ValueError("Value is not a valid enc:v1 PII ciphertext.")
    if not aad_context:
        raise ValueError("aad_context is required for AES-256-GCM PII decryption.")
    kid, b64_blob = m.group(1), m.group(2)
    kr = get_pii_keyring()
    key_b64 = kr.get("keys", {}).get(kid)
    if not key_b64:
        # Reload once in case another process rotated the key
        kr = get_pii_keyring(force_reload=True)
        key_b64 = kr.get("keys", {}).get(kid)
    if not key_b64:
        raise KeyError(f"Unknown PII encryption key id: {kid!r}")
    key_bytes = _decode_32b_key(str(key_b64))
    raw = base64.b64decode(b64_blob.encode("ascii"))
    if len(raw) < 28:
        raise InvalidTag("Ciphertext blob too short for AES-GCM nonce+tag.")
    nonce, ct = raw[:12], raw[12:]
    pt = AESGCM(key_bytes).decrypt(nonce, ct, aad_context.encode("utf-8"))
    return pt.decode("utf-8")


def blind_index_pii(email: str | None) -> str:
    """Keyed HMAC-SHA256 blind index for privacy-preserving sender equality lookup."""
    norm = str(email or "").strip().lower()
    if not norm:
        return ""
    return hmac.new(get_blind_index_key(), norm.encode("utf-8"), hashlib.sha256).hexdigest()


def ensure_pii_aad_columns(conn: sqlite3.Connection) -> None:
    """Idempotently add pii_record_uid & sender_blind_index to ticket_enterprise_meta."""
    tbl = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='ticket_enterprise_meta';"
    ).fetchone()
    if tbl is None:
        return
    cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(ticket_enterprise_meta);").fetchall()}
    if "pii_record_uid" not in cols:
        conn.execute("ALTER TABLE ticket_enterprise_meta ADD COLUMN pii_record_uid TEXT;")
    if "sender_blind_index" not in cols:
        conn.execute("ALTER TABLE ticket_enterprise_meta ADD COLUMN sender_blind_index TEXT;")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_meta_sender_bidx ON ticket_enterprise_meta(sender_blind_index);"
    )


def build_sender_aad(pii_record_uid: str) -> str:
    return f"cp:sender_original:{pii_record_uid}"


def migrate_encrypt_plaintext_pii(conn: sqlite3.Connection) -> dict[str, int]:
    """Idempotently assign pii_record_uid and encrypt any legacy plaintext sender_original rows."""
    ensure_pii_aad_columns(conn)
    tbl = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='ticket_enterprise_meta';"
    ).fetchone()
    if tbl is None:
        return {"assigned_uids": 0, "encrypted_rows": 0}
    rows = conn.execute(
        "SELECT complaint_id, pii_record_uid, sender_original, sender_blind_index FROM ticket_enterprise_meta;"
    ).fetchall()
    assigned_uids = 0
    encrypted_rows = 0
    for r in rows:
        cid = int(r["complaint_id"])
        uid = str(r["pii_record_uid"] or "").strip()
        raw_val = str(r["sender_original"] or "")
        bidx = str(r["sender_blind_index"] or "")
        new_uid = uid or uuid.uuid4().hex
        if not uid:
            assigned_uids += 1
        aad = build_sender_aad(new_uid)
        needs_update = new_uid != uid
        new_val = raw_val
        new_bidx = bidx
        if raw_val and not is_encrypted_pii(raw_val):
            new_val = encrypt_pii(raw_val, aad)
            new_bidx = blind_index_pii(raw_val)
            encrypted_rows += 1
            needs_update = True
        elif raw_val and not new_bidx:
            try:
                pt = decrypt_pii(raw_val, aad)
                new_bidx = blind_index_pii(pt)
                needs_update = True
            except Exception:
                pass
        if needs_update:
            conn.execute(
                """
                UPDATE ticket_enterprise_meta
                SET pii_record_uid = ?, sender_original = ?, sender_blind_index = ?
                WHERE complaint_id = ?;
                """,
                (new_uid, new_val, new_bidx, cid),
            )
    return {"assigned_uids": assigned_uids, "encrypted_rows": encrypted_rows}


def rotate_pii_key(conn: sqlite3.Connection) -> dict[str, Any]:
    """Generate new active key k{N+1}, retain prior keys, and atomically re-encrypt all PII rows."""
    global _CACHED_VAULT
    with _VAULT_LOCK:
        vault = _load_or_init_vault(force_reload=True)
        kr = vault["pii_keyring"]
        old_kid = str(kr["active_kid"])
        keys_map: dict[str, str] = dict(kr["keys"])
        # Compute next integer key id k{N+1}
        nums = []
        for k in keys_map.keys():
            m = re.match(r"^k(\d+)$", str(k))
            if m:
                nums.append(int(m.group(1)))
        new_kid = f"k{(max(nums) if nums else 0) + 1}"
        keys_map[new_kid] = _b64_key()

        new_vault = {
            **vault,
            "pii_keyring": {
                "active_kid": new_kid,
                "keys": keys_map,
            },
        }
        # Persist new keyring first so decrypt/encrypt can read both old & new keys
        _atomic_write_json(VAULT_FILE_PATH, new_vault)
        _CACHED_VAULT = new_vault

        ensure_pii_aad_columns(conn)
        rows = conn.execute(
            "SELECT complaint_id, pii_record_uid, sender_original, sender_blind_index FROM ticket_enterprise_meta;"
        ).fetchall()
        reencrypted = 0
        for r in rows:
            cid = int(r["complaint_id"])
            uid = str(r["pii_record_uid"] or "").strip() or uuid.uuid4().hex
            val = str(r["sender_original"] or "")
            if not val:
                continue
            aad = build_sender_aad(uid)
            plaintext = decrypt_pii(val, aad) if is_encrypted_pii(val) else val
            new_ct = encrypt_pii(plaintext, aad)
            bidx = str(r["sender_blind_index"] or "") or blind_index_pii(plaintext)
            conn.execute(
                """
                UPDATE ticket_enterprise_meta
                SET pii_record_uid = ?, sender_original = ?, sender_blind_index = ?
                WHERE complaint_id = ?;
                """,
                (uid, new_ct, bidx, cid),
            )
            reencrypted += 1

        # Also rotate v5.1 split_parent_groups.sender_enc & incident_subscribers.sender_enc!
        split_groups_rotated = 0
        sg_tbl = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='split_parent_groups';"
        ).fetchone()
        if sg_tbl is not None:
            sg_rows = conn.execute(
                "SELECT group_id, pii_record_uid, sender_enc, sender_hash FROM split_parent_groups;"
            ).fetchall()
            for r in sg_rows:
                val = str(r["sender_enc"] or "")
                if not val:
                    continue
                uid = str(r["pii_record_uid"] or "").strip() or uuid.uuid4().hex
                aad = build_sender_aad(uid)
                pt = decrypt_pii(val, aad) if is_encrypted_pii(val) else val
                new_ct = encrypt_pii(pt, aad)
                bidx = str(r["sender_hash"] or "") or blind_index_pii(pt)
                conn.execute(
                    "UPDATE split_parent_groups SET pii_record_uid = ?, sender_enc = ?, sender_hash = ? WHERE group_id = ?;",
                    (uid, new_ct, bidx, str(r["group_id"])),
                )
                split_groups_rotated += 1

        subscribers_rotated = 0
        is_tbl = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='incident_subscribers';"
        ).fetchone()
        if is_tbl is not None:
            is_rows = conn.execute(
                "SELECT id, pii_record_uid, sender_enc, sender_hash FROM incident_subscribers;"
            ).fetchall()
            for r in is_rows:
                val = str(r["sender_enc"] or "")
                if not val:
                    continue
                uid = str(r["pii_record_uid"] or "").strip() or uuid.uuid4().hex
                aad = build_sender_aad(uid)
                pt = decrypt_pii(val, aad) if is_encrypted_pii(val) else val
                new_ct = encrypt_pii(pt, aad)
                bidx = str(r["sender_hash"] or "") or blind_index_pii(pt)
                conn.execute(
                    "UPDATE incident_subscribers SET pii_record_uid = ?, sender_enc = ?, sender_hash = ? WHERE id = ?;",
                    (uid, new_ct, bidx, int(r["id"])),
                )
                subscribers_rotated += 1

        return {
            "old_kid": old_kid,
            "new_kid": new_kid,
            "rows_reencrypted": reencrypted,
            "split_groups_rotated": split_groups_rotated,
            "subscribers_rotated": subscribers_rotated,
            "key_count": len(keys_map),
        }


def count_plaintext_pii_rows(conn: sqlite3.Connection) -> dict[str, Any]:
    """Live disk audit: count plaintext '@' rows and verify enc:v1 prefix across ALL encrypted PII tables."""
    total = 0
    encrypted = 0
    plaintext = 0
    for tbl_name, col_name in (
        ("ticket_enterprise_meta", "sender_original"),
        ("split_parent_groups", "sender_enc"),
        ("incident_subscribers", "sender_enc"),
    ):
        tbl = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name=?;",
            (tbl_name,),
        ).fetchone()
        if tbl is None:
            continue
        rows = conn.execute(f"SELECT {col_name} FROM {tbl_name};").fetchall()
        total += len(rows)
        for r in rows:
            v = str(r[0] or "")
            if not v:
                continue
            if is_encrypted_pii(v):
                encrypted += 1
            elif "@" in v or v != "":
                plaintext += 1
    return {
        "total_rows": total,
        "encrypted_rows": encrypted,
        "plaintext_rows": plaintext,
        "active_kid": get_active_pii_kid(),
        "algorithm": "AES-256-GCM+AAD",
    }


def safe_decrypt_sender(row: sqlite3.Row | dict[str, Any]) -> str:
    """Decrypt sender_original strictly using its row-bound pii_record_uid AAD."""
    raw = str(row["sender_original"] if row["sender_original"] is not None else "")
    if not raw:
        return ""
    if not is_encrypted_pii(raw):
        return raw
    uid = str(row["pii_record_uid"] or "").strip()
    return decrypt_pii(raw, build_sender_aad(uid))


def vault_key_source_summary() -> dict[str, bool]:
    """Report which keys come from env vs local CSPRNG vault (never returns secret material!)."""
    return {
        "pii_keyring_from_env": bool(os.environ.get("CP_PII_KEYRING", "").strip()),
        "jwt_secret_from_env": bool(os.environ.get("CP_JWT_SECRET", "").strip()),
        "audit_hmac_from_env": bool(os.environ.get("CP_AUDIT_HMAC_KEY", "").strip()),
        "bridge_hmac_from_env": bool(
            os.environ.get("CP_BRIDGE_HMAC_SECRET", "").strip()
            or os.environ.get("NEXORA_BRIDGE_SECRET", "").strip()
        ),
        "vault_file_exists": VAULT_FILE_PATH.is_file(),
    }
