"""Complaint Pulse v3.9 — Fast Zero-Model DevSecOps CI Security Suite (<5s).

Runs completely offline with zero ML model downloads and zero live TCP servers.
Verifies:
  1. AES-256-GCM + AAD vault round-trip, tamper/wrong-AAD rejection, key rotation & read-only lock
  2. BridgeCircuitBreaker (4xx ignored, 5xx trips CLOSED -> OPEN -> HALF_OPEN -> CLOSED)
  3. Zero-PII TTLCache (hit/miss, synchronous write-invalidation, TTL expiry)
  4. SSRF allowlist, BiDi/traversal/magic-byte attachment firewall, CSV formula sanitization & Real-IP extraction
  5. NexoraMail ASGI (`webmail_portal:app`) health probe
  6. Tracked source hardcoded-secret scan (0 leaked keys/tokens)
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cryptography.exceptions import InvalidTag

from api import crypto_vault
from api.resilience import BridgeCircuitBreaker, TTLCache
from api.security import (
    extract_real_client_ip,
    sanitize_attachment_name,
    sanitize_csv_cell,
    validate_attachment_safety,
    validate_bridge_url,
)
from api.text_normalizer import (
    _phonetic_match,
    _qwerty_match,
    normalize_complaint,
    normalize_text,
)

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(condition), detail))
    tag = "PASS" if condition else "FAIL"
    suffix = f" — {detail}" if detail else ""
    print(f"  [{tag}] {name}{suffix}")


def test_crypto_vault() -> None:
    orig_path = crypto_vault.VAULT_FILE_PATH
    orig_cache = crypto_vault._CACHED_VAULT
    orig_env = {
        k: os.environ.pop(k, None)
        for k in ("CP_PII_KEYRING", "CP_JWT_SECRET", "CP_AUDIT_HMAC_KEY", "CP_BRIDGE_HMAC_SECRET")
    }
    try:
        with tempfile.TemporaryDirectory(prefix="cp_ci_vault_") as td:
            tmp_vault = Path(td) / ".secrets.local.json"
            crypto_vault.VAULT_FILE_PATH = tmp_vault
            crypto_vault._CACHED_VAULT = None

            # 1. Atomic vault initialization & read_only=True read
            sec1 = crypto_vault.get_bridge_hmac_secret(read_only=False)
            crypto_vault._CACHED_VAULT = None
            sec2 = crypto_vault.get_bridge_hmac_secret(read_only=True)
            check("Vault atomic init & read_only=True parity", len(sec1) >= 32 and sec1 == sec2, f"bytes={len(sec1)}")

            # 2. AES-256-GCM + AAD encrypt / decrypt round-trip
            aad = crypto_vault.build_sender_aad("uid-ci-001")
            ct = crypto_vault.encrypt_pii("alice.verma@nexora.example", aad)
            pt = crypto_vault.decrypt_pii(ct, aad)
            check(
                "AES-256-GCM + AAD round-trip",
                ct.startswith("enc:v1:k1:") and "alice.verma" not in ct and pt == "alice.verma@nexora.example",
                f"kid={crypto_vault.get_active_pii_kid()}",
            )

            # 3. Wrong AAD raises InvalidTag
            wrong_aad_rejected = False
            try:
                crypto_vault.decrypt_pii(ct, crypto_vault.build_sender_aad("uid-ci-WRONG"))
            except InvalidTag:
                wrong_aad_rejected = True
            check("AES-256-GCM wrong AAD rejected (InvalidTag)", wrong_aad_rejected)

            # 4. Tampered ciphertext raises InvalidTag
            parts = ct.split(":", 3)
            b64_payload = parts[3]
            flipped = ("A" if b64_payload[-2] != "A" else "B")
            tampered = f"{parts[0]}:{parts[1]}:{parts[2]}:{b64_payload[:-2]}{flipped}{b64_payload[-1]}"
            tamper_rejected = False
            try:
                crypto_vault.decrypt_pii(tampered, aad)
            except (InvalidTag, ValueError):
                tamper_rejected = True
            check("AES-256-GCM tampered ciphertext rejected", tamper_rejected)

            # 5. Zero-downtime key rotation (k1 -> k2)
            conn = sqlite3.connect(":memory:")
            conn.row_factory = sqlite3.Row
            conn.execute(
                """
                CREATE TABLE ticket_enterprise_meta (
                    complaint_id INTEGER PRIMARY KEY,
                    sender_original TEXT NOT NULL,
                    pii_record_uid TEXT,
                    pii_key_version TEXT,
                    sender_blind_index TEXT
                );
                """
            )
            conn.execute(
                "INSERT INTO ticket_enterprise_meta VALUES (1, ?, 'uid-rot-1', 'k1', ?);",
                (
                    crypto_vault.encrypt_pii("bob.iyer@nexora.example", crypto_vault.build_sender_aad("uid-rot-1")),
                    crypto_vault.blind_index_pii("bob.iyer@nexora.example"),
                ),
            )
            conn.commit()
            rot = crypto_vault.rotate_pii_key(conn)
            row = conn.execute("SELECT * FROM ticket_enterprise_meta WHERE complaint_id = 1;").fetchone()
            dec_after = crypto_vault.decrypt_pii(
                row["sender_original"], crypto_vault.build_sender_aad(row["pii_record_uid"])
            )
            conn.close()
            check(
                "PII key rotation k1 -> k2 re-encrypts & decrypts cleanly",
                rot.get("new_kid") == "k2"
                and str(row["sender_original"]).startswith("enc:v1:k2:")
                and dec_after == "bob.iyer@nexora.example",
                f"old={rot.get('old_kid')} new={rot.get('new_kid')}",
            )
    finally:
        crypto_vault.VAULT_FILE_PATH = orig_path
        crypto_vault._CACHED_VAULT = orig_cache
        for k, v in orig_env.items():
            if v is not None:
                os.environ[k] = v


def test_circuit_breaker_and_ttl_cache() -> None:
    cb = BridgeCircuitBreaker(failure_threshold=3, cooldown_seconds=0.06)

    # 4xx must NOT trip breaker
    for code in (400, 401, 403, 404, 422, 429):
        cb.record_http_status(code, f"client_{code}")
    s_4xx = cb.snapshot()
    check(
        "CircuitBreaker ignores 4xx client responses",
        s_4xx["state"] == "CLOSED" and s_4xx["consecutive_failures"] == 0,
        f"state={s_4xx['state']} fails={s_4xx['consecutive_failures']}",
    )

    # 3x 5xx trips CLOSED -> OPEN
    for _ in range(3):
        cb.record_http_status(503, "upstream_unavailable")
    opened = cb.snapshot()["state"] == "OPEN"
    short_circuited = not cb.allow_request()
    time.sleep(0.08)
    half_open_allowed = cb.allow_request()
    half_open_state = cb.snapshot()["state"] == "HALF_OPEN"
    cb.record_http_status(200)
    recovered_state = cb.snapshot()["state"] == "CLOSED"
    check(
        "CircuitBreaker 5xx trips CLOSED->OPEN->HALF_OPEN->CLOSED",
        opened and short_circuited and half_open_allowed and half_open_state and recovered_state,
        f"opened={opened} half_open={half_open_state} recovered={recovered_state}",
    )

    # Zero-PII TTLCache hit + synchronous write-invalidation + TTL expiry
    cache = TTLCache(max_entries=16, default_ttl_seconds=1.0)
    miss_ok, miss_val = cache.get("spikes:ADMIN:ALL")
    cache.set("spikes:ADMIN:ALL", {"clusters": 6})
    hit_ok, hit_val = cache.get("spikes:ADMIN:ALL")
    cache.invalidate_all()
    inv_ok, inv_val = cache.get("spikes:ADMIN:ALL")
    cache.set("spikes:ADMIN:TTL", {"ok": True}, ttl_seconds=0.5)
    time.sleep(0.55)
    ttl_ok, ttl_val = cache.get("spikes:ADMIN:TTL")
    st = cache.stats()
    check(
        "Zero-PII TTLCache hit, write-invalidation & TTL expiry",
        (not miss_ok)
        and miss_val is None
        and hit_ok
        and hit_val == {"clusters": 6}
        and (not inv_ok)
        and inv_val is None
        and (not ttl_ok)
        and ttl_val is None
        and st["pii_cached"] is False
        and st["hits"] == 1
        and st["invalidations"] >= 1,
        f"hits={st['hits']} misses={st['misses']} pii_cached={st['pii_cached']}",
    )


def test_security_firewalls() -> None:
    # SSRF allowlist
    allowed_ok = True
    for good in (
        "http://127.0.0.1:8080/api/mail/deliver-reply",
        "http://nexoramail:8080/api/mail/deliver-reply",
        "http://complaint-pulse:8000/api/v1/intake/email",
    ):
        try:
            validate_bridge_url(good)
        except Exception:
            allowed_ok = False
    blocked_ok = True
    for bad in (
        "http://169.254.169.254/latest/meta-data/",
        "https://evil.example/exfil",
        "file:///etc/passwd",
        "http://user:pass@127.0.0.1:8080/",
    ):
        try:
            validate_bridge_url(bad)
            blocked_ok = False
        except ValueError:
            pass
    check("SSRF bridge URL allowlist & metadata/file block", allowed_ok and blocked_ok)

    # Attachment BiDi, traversal, double-ext & magic-byte firewall
    ok_bidi, _, _ = validate_attachment_safety("report_\u202efdp.exe")
    ok_trav, _, _ = validate_attachment_safety("../../etc/passwd.txt")
    ok_dbl, _, _ = validate_attachment_safety("invoice.exe.pdf", b"%PDF-1.7\n")
    ok_magic, _, _ = validate_attachment_safety("invoice.pdf", b"MZ\x90\x00not_a_pdf")
    ok_xss, _, _ = validate_attachment_safety("notes.txt", b"<script>alert(1)</script>")
    ok_good, _, clean_name = validate_attachment_safety("invoice_2026.pdf", b"%PDF-1.7\nbody")
    san = sanitize_attachment_name("../\u202ebad.log")
    check(
        "Attachment BiDi, traversal, double-ext & magic-byte firewall",
        (not ok_bidi)
        and (not ok_trav)
        and (not ok_dbl)
        and (not ok_magic)
        and (not ok_xss)
        and ok_good
        and clean_name == "invoice_2026.pdf"
        and san == "bad.log",
    )

    # CSV formula injection neutralization
    csv_ok = all(
        sanitize_csv_cell(p).startswith("'")
        for p in ("=CMD|' /C calc'!A0", "+1+1", "-2+3", "@SUM(A1:A2)")
    ) and sanitize_csv_cell("Normal ticket subject") == "Normal ticket subject"
    check("CSV formula injection neutralization", csv_ok)

    # Trusted proxy Real-IP extraction (anti-XFF spoof)
    ip_trusted = extract_real_client_ip("172.18.0.5", {"x-forwarded-for": "198.51.100.42, 172.18.0.5"})
    ip_untrusted = extract_real_client_ip("203.0.113.99", {"x-forwarded-for": "10.0.0.1"})
    check(
        "Trusted-proxy Real-IP extraction blocks untrusted XFF spoof",
        ip_trusted == "198.51.100.42" and ip_untrusted == "203.0.113.99",
        f"trusted={ip_trusted} untrusted={ip_untrusted}",
    )


def test_webmail_asgi_entrypoint() -> None:
    import webmail_portal

    async def _probe() -> tuple[int, bytes]:
        status_holder = [0]
        body_chunks: list[bytes] = []

        async def _recv() -> dict:
            return {"type": "http.request", "body": b"", "more_body": False}

        async def _send(msg: dict) -> None:
            if msg["type"] == "http.response.start":
                status_holder[0] = int(msg["status"])
            elif msg["type"] == "http.response.body":
                body_chunks.append(msg.get("body", b""))

        await webmail_portal.app(
            {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": "GET",
                "path": "/health",
                "query_string": b"",
                "headers": [(b"host", b"127.0.0.1:8080")],
                "client": ("127.0.0.1", 55555),
            },
            _recv,
            _send,
        )
        return status_holder[0], b"".join(body_chunks)

    st, raw = asyncio.run(_probe())
    payload = json.loads(raw.decode("utf-8")) if raw else {}
    check(
        "NexoraMail ASGI entrypoint (`webmail_portal:app`) responds 200 /health",
        st == 200 and payload.get("status") == "ok" and payload.get("service") == "nexoramail",
        f"status={st}",
    )


def test_hardcoded_secret_scan() -> None:
    scan_exts = {".py", ".ts", ".tsx", ".yml", ".yaml", ".conf"}
    binary_exts = {".joblib", ".npy", ".png", ".jpg", ".jpeg", ".pdf", ".ico", ".woff2", ".db"}
    secret_patterns = (
        ("PRIVATE_KEY_HEADER", re.compile(r"-----BEGIN\s+(?:RSA\s+|EC\s+|OPENSSH\s+)?PRIVATE\s+KEY-----")),
        ("AWS_ACCESS_KEY", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
        ("OPENAI_OR_STRIPE_KEY", re.compile(r"\bsk-(?:live|test|proj)?-?[A-Za-z0-9]{24,}\b")),
        ("GITHUB_PAT", re.compile(r"\bghp_[A-Za-z0-9]{30,}\b")),
        (
            "HARDCODED_VAULT_ENV_SECRET",
            re.compile(
                r"(?:CP_JWT_SECRET|CP_BRIDGE_HMAC_SECRET|CP_AUDIT_HMAC_KEY|CP_PII_KEYRING)\s*[:=]\s*['\"][A-Za-z0-9+/=_-]{24,}['\"]"
            ),
        ),
    )

    files: list[Path] = []
    try:
        out = subprocess.check_output(
            ["git", "ls-files"], cwd=str(PROJECT_ROOT), text=True, stderr=subprocess.DEVNULL
        )
        for rel in out.splitlines():
            p = PROJECT_ROOT / rel.strip()
            if p.is_file():
                files.append(p)
    except Exception:
        for p in PROJECT_ROOT.rglob("*"):
            if p.is_file() and not any(
                part in {".git", ".venv", "node_modules", "dist", "__pycache__", ".backups"}
                for part in p.parts
            ):
                files.append(p)

    findings: list[str] = []
    scanned = 0
    prod_roots = ("api/", "core/", "config/", "frontend/src/", "nginx/", "scripts/", ".github/")
    prod_top_files = {"webmail_portal.py", "Dockerfile", "Dockerfile.webmail", "docker-compose.yml"}
    for p in files:
        rel = p.relative_to(PROJECT_ROOT).as_posix()
        if p.name == "verify_ci_unit_security.py":
            continue
        if not (rel in prod_top_files or rel.startswith(prod_roots)):
            continue
        if p.suffix.lower() in binary_exts:
            continue
        if p.suffix.lower() not in scan_exts and not p.name.startswith("Dockerfile"):
            continue
        if p.name == ".secrets.local.json":
            continue
        scanned += 1
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for label, pat in secret_patterns:
            m = pat.search(text)
            if m:
                findings.append(f"{rel}:{label}")

    check(
        "Tracked source hardcoded-secret scan (0 leaks)",
        len(findings) == 0 and scanned >= 10,
        f"scanned={scanned} findings={findings}",
    )


def test_zero_ml_import_isolation() -> None:
    """Confirm api/crypto_vault.py imports cleanly without pulling PyTorch/SentenceTransformers."""
    code = (
        "import sys, api.crypto_vault; "
        "heavy = [m for m in ('torch','sentence_transformers','transformers','sklearn','numpy','pandas','fastapi') if m in sys.modules]; "
        "print(','.join(heavy))"
    )
    out = subprocess.check_output(
        [sys.executable, "-B", "-c", code],
        cwd=str(PROJECT_ROOT),
        text=True,
        stderr=subprocess.DEVNULL,
    ).strip()
    check(
        "Zero heavy-ML import coupling in api/crypto_vault.py",
        out == "",
        f"heavy_loaded=[{out}]",
    )


def test_cognitive_normalizer_unit() -> None:
    """Fast zero-model CI guard for v3.9.5 6-Layer Cognitive Noisy-Text Normalizer."""
    # Layers 1-6 precision
    r1 = normalize_text("passssword netwoooork pls rset pwd acc lkd 2fa otp")
    r2 = normalize_text("pass word pay roll wifinotworking cantlogin")
    r3 = normalize_text("pswrd slry ntwrk lptp rmbrsmnt mtrnty")
    r4 = normalize_text("oassword paymrnt laptip netwrok emial loign lokked")
    r5 = normalize_text("fising reemburse invoys maturnity salery firewal")
    r6_sec = normalize_text("got a fishing email asking for otp")
    r6_ood = normalize_text("went fishing with my friends on sunday")
    layers_ok = (
        "password network" in r1.normalized_text
        and "account locked" in r1.normalized_text
        and "password payroll wifi not working cannot login" == r2.normalized_text
        and "password salary network laptop reimbursement maternity" == r3.normalized_text
        and "password payment laptop network email login locked" == r4.normalized_text
        and "phishing reimburse invoice maternity salary firewall" == r5.normalized_text
        and "phishing" in r6_sec.normalized_text
        and len(r6_ood.corrections) == 0
    )
    check("Cognitive normalizer Layers 1-6 + context disambiguation", layers_ok)

    # Zero-mutation OOD / gibberish guard
    ood_ok = all(
        len(normalize_text(x).corrections) == 0
        for x in ("fahhhh", "oiiii", "oror", "god", "gm", "asdfghjkl qwer zxcv", "biryani for lunch today")
    )
    check("Cognitive normalizer OOD/gibberish zero-mutation shield", ood_ok)

    # Speed < 2ms avg across 100 noisy complaints
    _qwerty_match.cache_clear()
    _phonetic_match.cache_clear()
    t0 = time.perf_counter()
    for _ in range(100):
        normalize_complaint("oassword issue", "pls rset my pswrd, wifinotworking, slry nt crdtd, fising emial")
    avg_ms = ((time.perf_counter() - t0) * 1000.0) / 100.0
    check("Cognitive normalizer latency < 2.0ms avg", avg_ms < 2.0, f"avg={avg_ms:.3f}ms")


def test_secrets_file_not_tracked() -> None:
    """Confirm data/.secrets.local.json and .env are NEVER tracked in git."""
    tracked: list[str] = []
    try:
        out = subprocess.check_output(
            ["git", "ls-files", "data/.secrets.local.json", ".env"],
            cwd=str(PROJECT_ROOT),
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if out:
            tracked = [line.strip() for line in out.splitlines() if line.strip()]
    except Exception:
        tracked = []
    check(
        "Secret files (data/.secrets.local.json, .env) are untracked in git",
        len(tracked) == 0,
        f"tracked={tracked}",
    )


def main() -> int:
    t0 = time.perf_counter()
    print("=" * 72)
    print("COMPLAINT PULSE v3.9 — FAST ZERO-MODEL CI SECURITY SUITE")
    print("=" * 72)

    test_zero_ml_import_isolation()
    test_crypto_vault()
    test_circuit_breaker_and_ttl_cache()
    test_security_firewalls()
    test_cognitive_normalizer_unit()
    test_webmail_asgi_entrypoint()
    test_secrets_file_not_tracked()
    test_hardcoded_secret_scan()

    elapsed = time.perf_counter() - t0
    passed = sum(1 for _, ok, _ in RESULTS if ok)
    total = len(RESULTS)
    print("=" * 72)
    print(f"CI SECURITY RESULT: {passed}/{total} PASSED in {elapsed:.2f}s")
    print("=" * 72)
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
