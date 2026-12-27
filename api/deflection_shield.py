"""v5.1 Phase 2 — Staff-Grade Anti-Oracle Pre-Flight Deflection Shield & Bayesian SOP Circuit-Breaker.

Invariants:
- ZERO unauthenticated public ML endpoints: :8000/api/bridge/preflight* requires HMAC+Timestamp+Nonce.
- ZERO security/OOD/spam deflection: Stage-1 security, SECURITY, Stage-2 junk, and Stage-3 UNASSIGNED
  ALL return the exact same wire schema {"deflect": false, "mode": "NONE"} with constant-floor pacing.
- ZERO exact employee headcounts, names, emails, [CIT:] markers, or internal IPs in pre-flight responses.
- ZERO plaintext '@' PII stored in deflection_sessions or incident_subscribers (AES-256-GCM+AAD!).
- Pure Python + scipy.stats.beta + NumPy + ONNX INT8 (ZERO torch).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import sqlite3
import threading
import time
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import beta as beta_dist

from api.crypto_vault import blind_index_pii, build_sender_aad, encrypt_pii, safe_decrypt_sender
from api.enterprise import DEPT_DISPLAY_NAMES, record_audit_event, sanitize_employee_reply
from api.ml_v3.engine import DEPTS_V3, EnterpriseV3Engine
from api.ml_v3.multi_intent import _is_security_threat, analyze_multi_intent
from api.security import get_bridge_secret, inspect_input_quality
from core.pii_masker import mask_text

DEFAULT_DEFLECTION_CALIB_PATH = (
    Path(__file__).resolve().parent.parent
    / "results"
    / "models"
    / "v5_onnx"
    / "deflection_calibration.json"
)

DEFLECT_TOKEN_TTL_SECONDS = 300
DEFLECTABLE_DEPTS = frozenset({"IT_ACCESS", "NETWORK", "APPLICATION", "PAYMENT", "NON_IT"})
ACTIVE_TICKET_STATUSES = ("OPEN", "IN_PROGRESS", "NEEDS_REVIEW", "DRAFT READY", "CLUSTERED", "REOPENED")

_PHONE_RE = re.compile(r"\b(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)?\d{3}[\s.-]?\d{4}\b")
_IPV4_RE = re.compile(r"\b(?:10|127|172\.(?:1[6-9]|2\d|3[01])|192\.168)\.\d{1,3}\.\d{1,3}\.\d{1,3}\b")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_CIT_RE = re.compile(r"\[\s*CIT\s*:[^\]]*\]", re.I)

_CRITICAL_IMPACT_RE = re.compile(
    r"(?i)\b(?:"
    r"all\s+users\s+(?:down|blocked|affected|unable)|"
    r"production\s+outage|prod\s+outage|major\s+outage|sev\s*1|p1\s+outage|"
    r"entire\s+(?:team|company|office|org|floor)\s+(?:down|blocked|cannot)|"
    r"everyone\s+(?:is\s+)?(?:down|blocked|affected|unable)|"
    r"payment\s+gateway\s+(?:down|failing\s+for\s+everyone)|"
    r"company[- ]wide\s+(?:outage|blocker|failure)|"
    r"complete\s+outage|system[- ]wide\s+failure"
    r")\b"
)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _utc_now_iso() -> str:
    return _utc_now().strftime("%Y-%m-%d %H:%M:%S")


def _parse_iso(ts: str) -> datetime | None:
    try:
        return datetime.strptime(str(ts)[:19].replace("T", " "), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    except Exception:
        return None


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)).strip())
    except Exception:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, str(default)).strip())
    except Exception:
        return default


@dataclass(frozen=True)
class DeflectionParams:
    theta_crs_conf: float = 0.65
    theta_margin: float = 0.16
    theta_sop_cos: float = 0.28
    theta_outage_cos: float = 0.74
    bounce_cos_threshold: float = 0.70

    @classmethod
    def from_json(cls, path: Path | None = None, *, bypass_cache: bool = False) -> "DeflectionParams":
        from api.v51_integrity import verify_v51_artifact_sha256

        p = path or DEFAULT_DEFLECTION_CALIB_PATH
        if p.is_file():
            verify_v51_artifact_sha256(p, "deflection_calibration.json", bypass_cache=bypass_cache)
            raw = json.loads(p.read_text(encoding="utf-8"))
            cp = raw.get("calibrated_params") or raw
            return cls(
                theta_crs_conf=float(cp.get("theta_crs_conf", 0.65)),
                theta_margin=float(cp.get("theta_margin", 0.16)),
                theta_sop_cos=float(cp.get("theta_sop_cos", 0.28)),
                theta_outage_cos=max(0.74, float(cp.get("theta_outage_cos", 0.74))),
                bounce_cos_threshold=float(cp.get("bounce_cos_threshold", 0.70)),
            )
        return cls()

    def to_dict(self) -> dict[str, float]:
        return {
            "theta_crs_conf": round(float(self.theta_crs_conf), 4),
            "theta_margin": round(float(self.theta_margin), 4),
            "theta_sop_cos": round(float(self.theta_sop_cos), 4),
            "theta_outage_cos": round(float(self.theta_outage_cos), 4),
            "bounce_cos_threshold": round(float(self.bounce_cos_threshold), 4),
        }


# =============================================================================
# PRIVACY-SAFE SCHEMA (IDEMPOTENT SQLITE DDL)
# =============================================================================


def ensure_deflection_tables(conn: sqlite3.Connection) -> None:
    """Create deflection_sessions, incident_subscribers, and sop_deflection_health."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS deflection_sessions (
            session_id       TEXT PRIMARY KEY,
            token_nonce      TEXT UNIQUE NOT NULL,
            tenant_id        TEXT NOT NULL DEFAULT 'default',
            sender_hash      TEXT NOT NULL,
            mode             TEXT NOT NULL,
            department       TEXT NOT NULL,
            cluster_key      TEXT,
            sop_id           TEXT,
            draft_embedding  BLOB,
            outcome          TEXT NOT NULL DEFAULT 'SHOWN'
                CHECK (outcome IN ('SHOWN', 'SOP_SELF_SOLVED', 'OUTAGE_ME_TOO', 'DECLINED_SENT', 'BOUNCED_BACK')),
            bounce_ticket_id TEXT,
            created_at       TEXT NOT NULL,
            confirmed_at     TEXT,
            bounced_at       TEXT
        );
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_defl_sender_dept_ts ON deflection_sessions(sender_hash, department, outcome, created_at);"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_defl_sop_outcome ON deflection_sessions(sop_id, outcome);"
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS incident_subscribers (
            id             INTEGER PRIMARY KEY AUTOINCREMENT,
            tenant_id      TEXT NOT NULL DEFAULT 'default',
            cluster_key    TEXT NOT NULL,
            department     TEXT NOT NULL,
            sender_enc     TEXT NOT NULL,
            sender_hash    TEXT NOT NULL,
            pii_record_uid TEXT NOT NULL,
            created_at     TEXT NOT NULL,
            notified_at    TEXT,
            delivery_id    TEXT UNIQUE,
            UNIQUE(tenant_id, cluster_key, sender_hash)
        );
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_incident_subscribers_pending
        ON incident_subscribers(tenant_id, cluster_key)
        WHERE notified_at IS NULL;
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS sop_deflection_health (
            sop_id                TEXT PRIMARY KEY,
            tenant_id             TEXT NOT NULL DEFAULT 'default',
            paused                INTEGER NOT NULL DEFAULT 0 CHECK (paused IN (0, 1)),
            posterior_breach_prob REAL NOT NULL DEFAULT 0.0,
            paused_at             TEXT,
            resumed_by            TEXT,
            resumed_at            TEXT
        );
        """
    )


def clear_deflection_tables(conn: sqlite3.Connection) -> None:
    """Cleanly purge deflection tables inside reset-clean-starter."""
    ensure_deflection_tables(conn)
    conn.execute("DELETE FROM incident_subscribers;")
    conn.execute("DELETE FROM deflection_sessions;")
    conn.execute("DELETE FROM sop_deflection_health;")


# =============================================================================
# SLIDING-WINDOW ANTI-ORACLE RATE LIMITER (PER SENDER HASH)
# =============================================================================


class PreflightRateLimiter:
    """Thread-safe bounded LRU/TTL sliding-window rate limiter (prevents OOM under spoofed senders)."""

    def __init__(self, max_keys: int = 10_000, window_seconds: float = 60.0) -> None:
        from collections import OrderedDict

        self._lock = threading.Lock()
        self._max_keys = max(16, int(max_keys))
        self._window_seconds = float(window_seconds)
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()

    def check(self, sender_hash: str, *, max_rpm: int | None = None, now_ts: float | None = None) -> tuple[bool, int]:
        limit = max(1, int(max_rpm if max_rpm is not None else _env_int("CP_PREFLIGHT_RPM", 30)))
        now = float(time.monotonic() if now_ts is None else now_ts)
        cutoff = now - self._window_seconds
        with self._lock:
            if len(self._hits) > 4096:
                stale = [k for k, dq in self._hits.items() if (not dq or dq[-1] <= cutoff)]
                for k in stale:
                    self._hits.pop(k, None)
            q = self._hits.get(sender_hash)
            if q is None:
                while len(self._hits) >= self._max_keys:
                    self._hits.popitem(last=False)
                q = deque()
                self._hits[sender_hash] = q
            else:
                self._hits.move_to_end(sender_hash)
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= limit:
                retry_after = max(1, int(round(self._window_seconds - (now - q[0]))))
                return False, retry_after
            q.append(now)
            return True, 0

    def size(self) -> int:
        with self._lock:
            return len(self._hits)

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


preflight_rate_limiter = PreflightRateLimiter()


# =============================================================================
# HMAC-SHA256 SINGLE-USE DEFLECT TOKEN (TTL <= 300s)
# =============================================================================


def _b64u_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64u_decode(text: str) -> bytes:
    pad = "=" * ((4 - len(text) % 4) % 4)
    return base64.urlsafe_b64decode((text + pad).encode("ascii"))


def mint_deflect_token(
    *,
    session_id: str,
    mode: str,
    department: str,
    nonce: str,
    cluster_key: str | None = None,
    sop_id: str | None = None,
    ttl_seconds: int = DEFLECT_TOKEN_TTL_SECONDS,
    secret: bytes | None = None,
) -> str:
    payload = {
        "sid": str(session_id),
        "mode": str(mode),
        "dept": str(department),
        "ck": cluster_key,
        "sop": sop_id,
        "nonce": str(nonce),
        "exp": int(time.time()) + min(int(ttl_seconds), DEFLECT_TOKEN_TTL_SECONDS),
    }
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    p_b64 = _b64u_encode(raw)
    key = get_bridge_secret() if secret is None else secret
    sig = hmac.new(key, p_b64.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{p_b64}.{sig}"


def verify_deflect_token(token: str, *, now_ts: int | None = None, secret: bytes | None = None) -> tuple[bool, dict[str, Any] | str]:
    raw_tok = str(token or "").strip()
    if "." not in raw_tok:
        return False, "MALFORMED_TOKEN"
    p_b64, sig = raw_tok.rsplit(".", 1)
    key = get_bridge_secret() if secret is None else secret
    expected = hmac.new(key, p_b64.encode("ascii"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig.lower(), expected.lower()):
        return False, "INVALID_SIGNATURE"
    try:
        claims = json.loads(_b64u_decode(p_b64).decode("utf-8"))
    except Exception:
        return False, "MALFORMED_CLAIMS"
    now_i = int(time.time()) if now_ts is None else int(now_ts)
    exp = int(claims.get("exp") or 0)
    if exp <= now_i:
        return False, "TOKEN_EXPIRED"
    if not claims.get("sid") or not claims.get("nonce") or not claims.get("mode") or not claims.get("dept"):
        return False, "MISSING_CLAIMS"
    return True, claims


# =============================================================================
# STEP SANITIZATION, SOP COSINE & ACTIVE OUTAGE MATCHING
# =============================================================================


def sanitize_quickfix_steps(steps: list[str], *, department: str) -> list[str]:
    """Strip [CIT:], emails, 10-digit phones, and RFC1918 internal IPs from quick-fix steps."""
    out: list[str] = []
    for raw in steps[:4]:
        txt = sanitize_employee_reply(str(raw or ""), first_name=None, department=department)
        txt = _CIT_RE.sub("", txt)
        txt = _EMAIL_RE.sub("[redacted-email]", txt)
        txt = _IPV4_RE.sub("[internal-host]", txt)
        txt = _PHONE_RE.sub("[redacted-phone]", txt)
        txt = mask_text(txt).masked_text
        txt = re.sub(r"\s+", " ", txt).strip()
        if txt:
            out.append(txt[:280])
    return out


def compute_top_sop_for_dept(
    engine: EnterpriseV3Engine,
    *,
    department: str,
    text: str,
    embedding: np.ndarray,
) -> tuple[dict[str, Any] | None, float]:
    """Return best SOP dict and exact pure cosine similarity against its ONNX embedding."""
    emb = np.asarray(embedding, dtype=np.float32).reshape(-1)
    en = float(np.linalg.norm(emb))
    if en > 1e-8:
        emb = emb / en
    low = str(text or "").lower()
    candidates = [
        (idx, s) for idx, s in enumerate(engine.sops_all) if str(s.get("department")) == department
    ]
    if not candidates:
        return None, 0.0
    best_sop = None
    best_cos = -1.0
    best_rank = -1e9
    for idx, s in candidates:
        sem = float(np.dot(emb, engine.sop_embeddings[idx]))
        kw_hits = sum(1 for kw in s.get("keywords", []) if kw.lower() in low)
        rank = kw_hits * 0.12 + sem
        if rank > best_rank:
            best_rank = rank
            best_sop = s
            best_cos = sem
    return best_sop, float(best_cos)


def is_sop_circuit_paused(conn: sqlite3.Connection, sop_id: str) -> bool:
    ensure_deflection_tables(conn)
    row = conn.execute(
        "SELECT paused FROM sop_deflection_health WHERE sop_id = ? LIMIT 1;",
        (str(sop_id),),
    ).fetchone()
    return bool(row is not None and int(row["paused"] or 0) == 1)


def find_active_outage_match(
    conn: sqlite3.Connection,
    *,
    department: str,
    draft_embedding: np.ndarray,
    theta_outage_cos: float = 0.74,
    window_minutes: int | None = None,
) -> dict[str, Any] | None:
    """Match ONLY live active non-SECURITY tickets within recency window (anti-zombie!).

    Never returns exact employee headcounts, names, emails, or raw ticket excerpts!
    """
    if department not in DEFLECTABLE_DEPTS:
        return None
    win_min = max(5, int(window_minutes if window_minutes is not None else _env_int("CP_OUTAGE_DEFLECT_WINDOW_MIN", 120)))
    cutoff_dt = _utc_now() - timedelta(minutes=win_min)
    cutoff_str = cutoff_dt.strftime("%Y-%m-%d %H:%M:%S")
    now_dt = _utc_now()
    eff_cos = max(0.74, float(theta_outage_cos))

    rows = conn.execute(
        """
        SELECT complaint_id, cluster_key, cluster_label, cluster_keywords_json,
               ticket_status, received_at, embedding_vec
        FROM ticket_enterprise_meta
        WHERE is_deleted = 0
          AND final_dept = ?
          AND final_dept != 'SECURITY'
          AND security_hold = 0
          AND received_at >= ?
          AND embedding_vec IS NOT NULL
          AND UPPER(ticket_status) NOT IN ('RESOLVED', 'CLOSED', 'REJECTED');
        """,
        (str(department), cutoff_str),
    ).fetchall()
    if len(rows) < 2:
        return None

    e_draft = np.asarray(draft_embedding, dtype=np.float32).reshape(-1)
    dn = float(np.linalg.norm(e_draft))
    if dn < 1e-8:
        return None
    e_draft = e_draft / dn

    by_cluster: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        blob = r["embedding_vec"]
        if not blob:
            continue
        vec = np.frombuffer(blob, dtype=np.float32)
        if vec.size != e_draft.size:
            continue
        vn = float(np.linalg.norm(vec))
        if vn < 1e-8:
            continue
        vec = vec / vn
        sim = float(np.dot(e_draft, vec))
        rec_dt = _parse_iso(str(r["received_at"])) or now_dt
        dt_min = max(0.0, (now_dt - rec_dt).total_seconds() / 60.0)
        weight = float(np.exp(-dt_min / 60.0))
        ck = str(r["cluster_key"] or f"{department}_ACTIVE")
        by_cluster[ck].append({
            "sim": sim,
            "weight": weight,
            "label": str(r["cluster_label"] or ""),
            "kws": json.loads(str(r["cluster_keywords_json"] or "[]")),
        })

    best_match: dict[str, Any] | None = None
    best_score = -1.0
    for ck, peers in by_cluster.items():
        if len(peers) < 2:
            continue
        w_sum = sum(p["weight"] for p in peers) or 1.0
        w_mean_cos = sum(p["weight"] * p["sim"] for p in peers) / w_sum
        if w_mean_cos >= eff_cos and w_mean_cos > best_score:
            best_score = w_mean_cos
            kws = [str(k) for k in peers[0]["kws"][:4] if str(k).strip() and "@" not in str(k)]
            if kws:
                headline = f"Active {DEPT_DISPLAY_NAMES.get(department, department)} investigation: {', '.join(kws)}"
            else:
                lbl_clean = mask_text(peers[0]["label"]).masked_text
                headline = f"Active {DEPT_DISPLAY_NAMES.get(department, department)} investigation: {lbl_clean}"
            headline = _EMAIL_RE.sub("[redacted]", headline)
            best_match = {
                "cluster_key": ck,
                "department": department,
                "incident_band": "ONGOING_TEAM_INVESTIGATION",
                "headline": headline[:180],
                "mean_cos": round(float(w_mean_cos), 4),
            }
    return best_match


def _pace_floor(t0: float, *, floor_ms: float | None = None) -> None:
    target = float(_env_float("CP_PREFLIGHT_MIN_FLOOR_MS", 25.0) if floor_ms is None else floor_ms)
    if target <= 0:
        return
    rem_s = (target / 1000.0) - (time.perf_counter() - t0)
    if rem_s > 0:
        time.sleep(rem_s)


def _none_response(t0: float, *, apply_floor: bool = True) -> dict[str, Any]:
    if apply_floor:
        _pace_floor(t0)
    return {"deflect": False, "mode": "NONE"}


def _persist_shown_session(
    conn: sqlite3.Connection,
    *,
    session_id: str,
    nonce: str,
    tenant_id: str,
    sender_hash: str,
    mode: str,
    department: str,
    cluster_key: str | None,
    sop_id: str | None,
    embedding: np.ndarray,
) -> None:
    ensure_deflection_tables(conn)
    emb_norm = np.asarray(embedding, dtype=np.float32).reshape(-1)
    en = float(np.linalg.norm(emb_norm))
    if en > 1e-8:
        emb_norm = emb_norm / en
    conn.execute(
        """
        INSERT INTO deflection_sessions (
            session_id, token_nonce, tenant_id, sender_hash, mode, department,
            cluster_key, sop_id, draft_embedding, outcome, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'SHOWN', ?);
        """,
        (
            str(session_id),
            str(nonce),
            str(tenant_id or "default"),
            str(sender_hash),
            str(mode),
            str(department),
            cluster_key,
            sop_id,
            emb_norm.astype(np.float32).tobytes(),
            _utc_now_iso(),
        ),
    )


# =============================================================================
# 6-STAGE ANTI-ORACLE PRE-FLIGHT CASCADE
# =============================================================================


def evaluate_preflight_deflection(
    conn: sqlite3.Connection,
    *,
    sender_email: str,
    subject: str,
    body: str,
    engine: EnterpriseV3Engine,
    tenant_id: str = "default",
    params: DeflectionParams | None = None,
    apply_timing_floor: bool = True,
) -> dict[str, Any]:
    """Execute strict 6-stage anti-oracle pre-flight deflection decision."""
    t0 = time.perf_counter()
    cfg = params or DeflectionParams.from_json()
    raw_full = f"{subject or ''}\n{body or ''}".strip()
    sender_hash = blind_index_pii(str(sender_email or "anonymous@nexora.example"))

    # Stage 1: Silent Security, Spam & OOD Firewall (identical NONE schema + floor latency!)
    if not raw_full or len(raw_full.split()) < 2:
        return _none_response(t0, apply_floor=apply_timing_floor)
    if _is_security_threat(raw_full):
        return _none_response(t0, apply_floor=apply_timing_floor)
    if inspect_input_quality(subject, body).get("is_junk"):
        return _none_response(t0, apply_floor=apply_timing_floor)

    w_res = engine.predict_department_and_sop(subject, body)
    dept = str(w_res.get("department") or "UNASSIGNED")
    if (
        bool(w_res.get("security_hold"))
        or str(w_res.get("routing_mode")) in ("SECURITY_HOLD_ESCALATION", "OOD_QUARANTINED")
        or dept in ("SECURITY", "UNASSIGNED")
        or dept not in DEFLECTABLE_DEPTS
    ):
        return _none_response(t0, apply_floor=apply_timing_floor)

    # Stage 1b: Explicit enterprise-wide outage phrase ALWAYS bypasses immediately!
    if _CRITICAL_IMPACT_RE.search(raw_full):
        if apply_timing_floor:
            _pace_floor(t0)
        return {
            "deflect": False,
            "mode": "CRITICAL_ESCALATE_FAST",
            "banner_note": "High-impact incident detected — submit immediately for priority triage.",
        }

    # Stage 2: Phase 1 Multi-Intent Passthrough Guard (NEVER deflect multi-dept emails!)
    mi_res = analyze_multi_intent(subject, body, engine, whole_result=w_res)
    if bool(mi_res.get("security_hold")):
        return _none_response(t0, apply_floor=apply_timing_floor)
    if bool(mi_res.get("should_split")) and len(mi_res.get("segments") or []) >= 2:
        det_depts = sorted({str(s["department"]) for s in mi_res["segments"]})
        if apply_timing_floor:
            _pace_floor(t0)
        return {
            "deflect": False,
            "mode": "MULTI_INTENT_PASSTHROUGH",
            "detected_departments": det_depts,
            "banner_note": "Multiple department issues detected — submitting will auto-route parallel tickets to each team.",
        }

    vec = np.asarray(w_res["embedding"], dtype=np.float32).reshape(-1)

    # Stage 4: Active-Only Live Outage Match (anti-zombie, privacy-bucketed, zero exact headcounts!)
    outage = find_active_outage_match(
        conn,
        department=dept,
        draft_embedding=vec,
        theta_outage_cos=cfg.theta_outage_cos,
    )
    if outage is not None:
        sid = f"DF-{uuid.uuid4().hex[:12].upper()}"
        nonce = uuid.uuid4().hex
        _persist_shown_session(
            conn,
            session_id=sid,
            nonce=nonce,
            tenant_id=tenant_id,
            sender_hash=sender_hash,
            mode="ACTIVE_OUTAGE",
            department=dept,
            cluster_key=str(outage["cluster_key"]),
            sop_id=None,
            embedding=vec,
        )
        tok = mint_deflect_token(
            session_id=sid,
            mode="ACTIVE_OUTAGE",
            department=dept,
            nonce=nonce,
            cluster_key=str(outage["cluster_key"]),
        )
        if apply_timing_floor:
            _pace_floor(t0)
        return {
            "deflect": True,
            "mode": "ACTIVE_OUTAGE",
            "department": dept,
            "incident_band": "ONGOING_TEAM_INVESTIGATION",
            "headline": str(outage["headline"]),
            "deflect_token": tok,
        }

    # Stage 4: Single-user P1 / Critical Urgency Bypass Gate (NEVER delay critical issues with checklists!)
    prio = str(w_res.get("priority_level") or "P3").upper()
    if prio == "P1":
        if apply_timing_floor:
            _pace_floor(t0)
        return {
            "deflect": False,
            "mode": "CRITICAL_ESCALATE_FAST",
            "banner_note": "High-impact incident detected — submit immediately for priority triage.",
        }

    # Stage 5: Calibrated High-Precision SOP Quick-Fix (Bayesian Circuit-Breaker Protected)
    conf = float(w_res.get("routing_confidence") or 0.0)
    margin = float(w_res.get("routing_margin") or 0.0)
    sop_doc, sop_cos = compute_top_sop_for_dept(engine, department=dept, text=raw_full, embedding=vec)
    if (
        sop_doc is not None
        and conf >= cfg.theta_crs_conf
        and margin >= cfg.theta_margin
        and sop_cos >= cfg.theta_sop_cos
    ):
        sop_id = str(sop_doc["sop_id"])
        if not bool(sop_doc.get("security_hold", False)) and not is_sop_circuit_paused(conn, sop_id):
            eg = sop_doc.get("employee_guidance") or {}
            raw_steps = list(eg.get("employee_next_steps") or [])
            safe_steps = sanitize_quickfix_steps(raw_steps, department=dept)
            if safe_steps:
                sid = f"DF-{uuid.uuid4().hex[:12].upper()}"
                nonce = uuid.uuid4().hex
                _persist_shown_session(
                    conn,
                    session_id=sid,
                    nonce=nonce,
                    tenant_id=tenant_id,
                    sender_hash=sender_hash,
                    mode="SOP_QUICKFIX",
                    department=dept,
                    cluster_key=None,
                    sop_id=sop_id,
                    embedding=vec,
                )
                tok = mint_deflect_token(
                    session_id=sid,
                    mode="SOP_QUICKFIX",
                    department=dept,
                    nonce=nonce,
                    sop_id=sop_id,
                )
                if apply_timing_floor:
                    _pace_floor(t0)
                return {
                    "deflect": True,
                    "mode": "SOP_QUICKFIX",
                    "department": dept,
                    "sop_id": sop_id,
                    "sop_title": mask_text(str(sop_doc.get("title") or "Quick Fix Guide")).masked_text,
                    "safe_steps": safe_steps,
                    "deflect_token": tok,
                }

    # Stage 6: Default Passthrough
    return _none_response(t0, apply_floor=apply_timing_floor)


# =============================================================================
# ATOMIC CONFIRMATION (SINGLE-USE, 409 ON REPLAY/CONCURRENCY RACE)
# =============================================================================


class DeflectConfirmError(Exception):
    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = int(status_code)
        self.code = code
        self.message = message


def confirm_deflection_atomic(
    conn: sqlite3.Connection,
    *,
    deflect_token: str,
    action: str,
    sender_email: str,
    tenant_id: str = "default",
    actor_name: str = "NexoraMail Bridge",
    actor_role: str = "Bridge",
) -> dict[str, Any]:
    """Consume single-use deflect_token atomically inside caller's write transaction."""
    ok, claims_or_err = verify_deflect_token(deflect_token)
    if not ok:
        raise DeflectConfirmError(403, str(claims_or_err), f"Invalid deflection token: {claims_or_err}")
    claims = dict(claims_or_err)  # type: ignore[arg-type]
    act = str(action or "").strip().upper()
    if act not in ("SOP_SELF_SOLVED", "OUTAGE_ME_TOO", "DECLINED_SENT"):
        raise DeflectConfirmError(400, "INVALID_ACTION", f"Unsupported deflection action: {act}")

    ensure_deflection_tables(conn)
    nonce = str(claims["nonce"])
    sid = str(claims["sid"])
    dept = str(claims["dept"])
    tid = str(tenant_id or "default")
    now_iso = _utc_now_iso()

    row = conn.execute(
        "SELECT session_id, outcome, mode, department, cluster_key, sop_id, sender_hash FROM deflection_sessions WHERE token_nonce = ? LIMIT 1;",
        (nonce,),
    ).fetchone()
    if row is None:
        raise DeflectConfirmError(403, "SESSION_NOT_FOUND", "Deflection session does not exist.")
    if str(row["outcome"]) != "SHOWN":
        raise DeflectConfirmError(409, "TOKEN_ALREADY_CONSUMED", "Deflection token has already been consumed.")

    # Atomic conditional update guarantees exact 1 winner under 8-thread concurrent burst!
    cur = conn.execute(
        """
        UPDATE deflection_sessions
        SET outcome = ?, confirmed_at = ?
        WHERE token_nonce = ? AND outcome = 'SHOWN';
        """,
        (act, now_iso, nonce),
    )
    if cur.rowcount != 1:
        raise DeflectConfirmError(409, "TOKEN_ALREADY_CONSUMED", "Deflection token has already been consumed.")

    subscribed = False
    if act == "OUTAGE_ME_TOO" and row["cluster_key"]:
        ck = str(row["cluster_key"])
        pii_uid = uuid.uuid4().hex
        raw_sender = str(sender_email or "")
        s_hash = blind_index_pii(raw_sender) if raw_sender else str(row["sender_hash"])
        s_enc = encrypt_pii(raw_sender or "unknown@nexora.example", build_sender_aad(pii_uid))
        conn.execute(
            """
            INSERT OR IGNORE INTO incident_subscribers (
                tenant_id, cluster_key, department, sender_enc, sender_hash, pii_record_uid, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            (tid, ck, dept, s_enc, s_hash, pii_uid, now_iso),
        )
        subscribed = True

    record_audit_event(
        conn,
        actor_name=actor_name,
        actor_role=actor_role,
        event_type=f"DEFLECTION_{act}",
        target_id=sid,
        target_dept=dept,
        outcome="SUCCESS",
        summary=f"Pre-flight deflection {act} for session {sid} ({dept})",
        metadata={"session_id": sid, "action": act, "sop_id": row["sop_id"], "cluster_key": row["cluster_key"], "subscribed": subscribed},
        timestamp=now_iso,
    )
    return {
        "confirmed": True,
        "session_id": sid,
        "outcome": act,
        "department": dept,
        "subscribed": subscribed,
        "confirmed_at": now_iso,
    }


# =============================================================================
# 24H BOUNCE-BACK ATTRIBUTION & BAYESIAN BETA-BINOMIAL SOP CIRCUIT-BREAKER
# =============================================================================


def compute_bayesian_sop_breach_prob(n_total: int, k_bounces: int, *, threshold: float = 0.25, alpha0: float = 1.0, beta0: float = 4.0) -> float:
    """Exact P(p_bounce > threshold | n, k) under Beta(alpha0 + k, beta0 + n - k)."""
    n = max(0, int(n_total))
    k = max(0, min(n, int(k_bounces)))
    return float(1.0 - beta_dist.cdf(float(threshold), float(alpha0) + k, float(beta0) + (n - k)))


def evaluate_and_update_sop_health(
    conn: sqlite3.Connection,
    *,
    sop_id: str,
    actor_name: str = "Bayesian Circuit-Breaker",
    actor_role: str = "System",
    now_iso: str | None = None,
) -> dict[str, Any]:
    """Compute Beta-Binomial posterior breach probability; auto-pause SOP if n>=3 & P>=0.90."""
    ensure_deflection_tables(conn)
    ts = now_iso or _utc_now_iso()
    rows = conn.execute(
        """
        SELECT outcome, COUNT(*) AS cnt
        FROM deflection_sessions
        WHERE sop_id = ? AND outcome IN ('SOP_SELF_SOLVED', 'BOUNCED_BACK')
        GROUP BY outcome;
        """,
        (str(sop_id),),
    ).fetchall()
    counts = {str(r["outcome"]): int(r["cnt"]) for r in rows}
    k_bounces = counts.get("BOUNCED_BACK", 0)
    n_total = k_bounces + counts.get("SOP_SELF_SOLVED", 0)
    prob = compute_bayesian_sop_breach_prob(n_total, k_bounces)

    existing = conn.execute(
        "SELECT paused, paused_at, resumed_by, resumed_at FROM sop_deflection_health WHERE sop_id = ? LIMIT 1;",
        (str(sop_id),),
    ).fetchone()
    was_paused = bool(existing is not None and int(existing["paused"] or 0) == 1)
    should_pause = was_paused or (n_total >= 3 and prob >= 0.90)
    paused_at = (str(existing["paused_at"]) if (existing and existing["paused_at"]) else None)
    newly_paused = (not was_paused) and should_pause
    if newly_paused:
        paused_at = ts

    conn.execute(
        """
        INSERT INTO sop_deflection_health (sop_id, tenant_id, paused, posterior_breach_prob, paused_at)
        VALUES (?, 'default', ?, ?, ?)
        ON CONFLICT(sop_id) DO UPDATE SET
            paused = excluded.paused,
            posterior_breach_prob = excluded.posterior_breach_prob,
            paused_at = COALESCE(sop_deflection_health.paused_at, excluded.paused_at);
        """,
        (str(sop_id), 1 if should_pause else 0, round(prob, 4), paused_at),
    )
    if newly_paused:
        record_audit_event(
            conn,
            actor_name=actor_name,
            actor_role=actor_role,
            event_type="SOP_DEFLECTION_AUTO_PAUSED",
            target_id=str(sop_id),
            target_dept="ALL",
            outcome="SUCCESS",
            summary=f"Auto-paused SOP {sop_id} deflection (n={n_total}, bounces={k_bounces}, P(p>0.25)={prob:.4f})",
            metadata={"sop_id": str(sop_id), "n_total": n_total, "k_bounces": k_bounces, "posterior_breach_prob": round(prob, 4)},
            timestamp=ts,
        )
    return {
        "sop_id": str(sop_id),
        "n_total": n_total,
        "k_bounces": k_bounces,
        "posterior_breach_prob": round(prob, 4),
        "paused": should_pause,
        "newly_paused": newly_paused,
    }


def check_and_record_bounce_back(
    conn: sqlite3.Connection,
    *,
    sender_email: str,
    department: str,
    ticket_code: str,
    embedding: np.ndarray,
    bounce_cos_threshold: float = 0.70,
    window_hours: int | None = None,
) -> dict[str, Any] | None:
    """Attribute ticket as 24h bounce-back if cos(e_new, draft_embedding) >= 0.70."""
    ensure_deflection_tables(conn)
    if not sender_email or not department:
        return None
    win_h = max(1, int(window_hours if window_hours is not None else _env_int("CP_BOUNCE_WINDOW_HOURS", 24)))
    cutoff = (_utc_now() - timedelta(hours=win_h)).strftime("%Y-%m-%d %H:%M:%S")
    s_hash = blind_index_pii(str(sender_email))
    rows = conn.execute(
        """
        SELECT session_id, sop_id, outcome, draft_embedding
        FROM deflection_sessions
        WHERE sender_hash = ?
          AND department = ?
          AND outcome IN ('SOP_SELF_SOLVED', 'OUTAGE_ME_TOO')
          AND created_at >= ?
          AND draft_embedding IS NOT NULL
        ORDER BY created_at DESC;
        """,
        (s_hash, str(department), cutoff),
    ).fetchall()
    if not rows:
        return None

    e_new = np.asarray(embedding, dtype=np.float32).reshape(-1)
    nn = float(np.linalg.norm(e_new))
    if nn < 1e-8:
        return None
    e_new = e_new / nn

    now_iso = _utc_now_iso()
    for r in rows:
        blob = r["draft_embedding"]
        if not blob:
            continue
        vec = np.frombuffer(blob, dtype=np.float32)
        if vec.size != e_new.size:
            continue
        sim = float(np.dot(e_new, vec / max(1e-8, float(np.linalg.norm(vec)))))
        if sim >= float(bounce_cos_threshold):
            sid = str(r["session_id"])
            sop_id = r["sop_id"]
            conn.execute(
                """
                UPDATE deflection_sessions
                SET outcome = 'BOUNCED_BACK', bounce_ticket_id = ?, bounced_at = ?
                WHERE session_id = ?;
                """,
                (str(ticket_code), now_iso, sid),
            )
            record_audit_event(
                conn,
                actor_name="Bounce-Back Detector",
                actor_role="System",
                event_type="DEFLECTION_BOUNCED_BACK",
                target_id=sid,
                target_dept=str(department),
                outcome="SUCCESS",
                summary=f"Deflection {sid} bounced back via {ticket_code} (cos={sim:.3f})",
                metadata={"session_id": sid, "bounce_ticket_id": str(ticket_code), "cos": round(sim, 4), "sop_id": sop_id},
                timestamp=now_iso,
            )
            health = None
            if sop_id:
                health = evaluate_and_update_sop_health(conn, sop_id=str(sop_id), now_iso=now_iso)
            return {"session_id": sid, "bounce_ticket_id": str(ticket_code), "cos": round(sim, 4), "sop_health": health}
    return None


# =============================================================================
# OUTBOX SUBSCRIBER NOTIFICATION HOOK & ADMIN ANALYTICS
# =============================================================================


def notify_cluster_subscribers_on_resolve(
    conn: sqlite3.Connection,
    *,
    cluster_key: str | None,
    department: str,
    ticket_code: str,
    tenant_id: str = "default",
) -> int:
    """When last active ticket in a cluster resolves, enqueue outbox events for ME_TOO subscribers."""
    if not cluster_key:
        return 0
    ensure_deflection_tables(conn)
    rem = int(
        conn.execute(
            """
            SELECT COUNT(*) FROM ticket_enterprise_meta
            WHERE is_deleted = 0 AND cluster_key = ?
              AND UPPER(ticket_status) NOT IN ('RESOLVED', 'CLOSED', 'REJECTED');
            """,
            (str(cluster_key),),
        ).fetchone()[0]
    )
    if rem > 0:
        return 0

    subs = conn.execute(
        """
        SELECT id, sender_enc, pii_record_uid
        FROM incident_subscribers
        WHERE tenant_id = ? AND cluster_key = ? AND notified_at IS NULL;
        """,
        (str(tenant_id), str(cluster_key)),
    ).fetchall()
    if not subs:
        return 0

    from api.worker import enqueue_outbox_event

    now_iso = _utc_now_iso()
    enqueued = 0
    for s in subs:
        did = f"outage-res-{uuid.uuid4().hex[:12]}"
        # Decrypt strictly in memory for outbound envelope — NEVER log or persist plaintext!
        to_addr = safe_decrypt_sender({"sender_original": s["sender_enc"], "pii_record_uid": s["pii_record_uid"]})
        enqueue_outbox_event(
            conn,
            tenant_id=str(tenant_id),
            delivery_id=did,
            event_type="OUTAGE_RESOLVED_NOTIFICATION",
            payload={
                "ticket_id": str(ticket_code),
                "cluster_key": str(cluster_key),
                "to_email": to_addr,
                "from_department": str(department),
                "subject": f"Resolved: Active {DEPT_DISPLAY_NAMES.get(department, department)} Incident",
                "reply_body": f"Good news — our {DEPT_DISPLAY_NAMES.get(department, department)} team has resolved the active incident you subscribed to. Please reply if you still experience trouble.",
            },
            trace_id=did,
        )
        conn.execute(
            "UPDATE incident_subscribers SET notified_at = ?, delivery_id = ? WHERE id = ?;",
            (now_iso, did, int(s["id"])),
        )
        enqueued += 1
    return enqueued


def get_deflection_analytics(conn: sqlite3.Connection) -> dict[str, Any]:
    """Admin-only net deflection & Bayesian SOP health analytics (zero plaintext PII!)."""
    ensure_deflection_tables(conn)
    rows = conn.execute(
        "SELECT outcome, COUNT(*) AS cnt FROM deflection_sessions GROUP BY outcome;"
    ).fetchall()
    by_out = {str(r["outcome"]): int(r["cnt"]) for r in rows}
    sop_solved = by_out.get("SOP_SELF_SOLVED", 0)
    me_too = by_out.get("OUTAGE_ME_TOO", 0)
    bounced = by_out.get("BOUNCED_BACK", 0)
    declined = by_out.get("DECLINED_SENT", 0)
    shown = by_out.get("SHOWN", 0)

    true_net = sop_solved + me_too
    gross = true_net + bounced
    total_decided = gross + declined
    gross_rate = round((100.0 * gross / total_decided), 2) if total_decided > 0 else 0.0
    net_rate = round((100.0 * true_net / total_decided), 2) if total_decided > 0 else 0.0

    active_subs = int(
        conn.execute("SELECT COUNT(*) FROM incident_subscribers WHERE notified_at IS NULL;").fetchone()[0]
    )
    h_rows = conn.execute(
        "SELECT sop_id, paused, posterior_breach_prob, paused_at, resumed_by, resumed_at FROM sop_deflection_health ORDER BY posterior_breach_prob DESC;"
    ).fetchall()
    sop_health = [
        {
            "sop_id": str(r["sop_id"]),
            "paused": bool(r["paused"]),
            "posterior_breach_prob": round(float(r["posterior_breach_prob"] or 0.0), 4),
            "paused_at": r["paused_at"],
            "resumed_by": r["resumed_by"],
            "resumed_at": r["resumed_at"],
        }
        for r in h_rows
    ]
    return {
        "gross_deflections": gross,
        "bounce_backs": bounced,
        "true_net_deflections": true_net,
        "gross_rate_pct": gross_rate,
        "net_rate_pct": net_rate,
        "declined_count": declined,
        "pending_shown": shown,
        "active_me_too_subscribers": active_subs,
        "sops_health": sop_health,
    }


def resume_sop_deflection(
    conn: sqlite3.Connection,
    *,
    sop_id: str,
    actor_name: str,
    actor_role: str,
) -> dict[str, Any]:
    ensure_deflection_tables(conn)
    now_iso = _utc_now_iso()
    conn.execute(
        """
        INSERT INTO sop_deflection_health (sop_id, tenant_id, paused, posterior_breach_prob, resumed_by, resumed_at)
        VALUES (?, 'default', 0, 0.0, ?, ?)
        ON CONFLICT(sop_id) DO UPDATE SET
            paused = 0,
            resumed_by = excluded.resumed_by,
            resumed_at = excluded.resumed_at;
        """,
        (str(sop_id), str(actor_name), now_iso),
    )
    record_audit_event(
        conn,
        actor_name=actor_name,
        actor_role=actor_role,
        event_type="SOP_DEFLECTION_RESUMED",
        target_id=str(sop_id),
        target_dept="ALL",
        outcome="SUCCESS",
        summary=f"{actor_name} manually resumed pre-flight deflection for SOP {sop_id}",
        metadata={"sop_id": str(sop_id)},
        timestamp=now_iso,
    )
    return {"sop_id": str(sop_id), "paused": False, "resumed_by": str(actor_name), "resumed_at": now_iso}


def dispatch_pending_outbox_inline(
    conn: sqlite3.Connection,
    *,
    limit: int = 25,
    timeout_seconds: float = 3.0,
) -> dict[str, int]:
    """Post-commit best-effort inline outbox relay for local zero-Redis mode (NEVER called inside open write tx!)."""
    import asyncio
    import httpx
    from api.enterprise import extract_sender_first_name, get_webmail_base_url, sanitize_employee_reply
    from api.security import sign_bridge_payload_v2
    from api.worker import relay_outbox_batch_sqlite

    class _InlineNexoraAdapter:
        async def send_reply(self, env: Any) -> None:
            meta = dict(env.metadata or {})
            fname = extract_sender_first_name(str(env.to_email or ""))
            clean_body = sanitize_employee_reply(
                str(env.body or ""),
                first_name=fname,
                department=str(meta.get("from_department") or ""),
            )
            wb_payload = {
                "delivery_id": str(env.delivery_id),
                "event_kind": "OUTAGE_RESOLVED",
                "ticket_id": str(env.ticket_id),
                "to_email": str(env.to_email),
                "from_department": str(meta.get("from_department") or "APPLICATION"),
                "subject": str(env.subject),
                "reply_body": clean_body,
                "ticket_status": "RESOLVED",
                "status": "RESOLVED",
                "sent_at": _utc_now_iso(),
            }
            raw = json.dumps(wb_payload, ensure_ascii=False).encode("utf-8")
            ts_s, nc_s, sig_s = sign_bridge_payload_v2(raw)
            url = f"{get_webmail_base_url().rstrip('/')}/api/inbox/receive"
            async with httpx.AsyncClient(timeout=float(timeout_seconds)) as client:
                r = await client.post(
                    url,
                    content=raw,
                    headers={
                        "Content-Type": "application/json",
                        "X-Bridge-Timestamp": ts_s,
                        "X-Bridge-Nonce": nc_s,
                        "X-Bridge-Signature": sig_s,
                    },
                )
                if r.status_code >= 400:
                    raise RuntimeError(f"NexoraMail HTTP {r.status_code}")

    if os.environ.get("CP_QUEUE_BACKEND", "inline").strip().lower() != "inline":
        return {"dispatched": 0, "retried": 0, "dlq_isolated": 0}
    try:
        coro = relay_outbox_batch_sqlite(conn, _InlineNexoraAdapter(), limit=limit, ignore_schedule=False)
        try:
            loop = asyncio.get_running_loop()
            _ = loop
            # Caller is inside async loop — schedule in isolated worker thread cleanly
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
                return ex.submit(asyncio.run, coro).result(timeout=float(timeout_seconds) + 2.0)
        except RuntimeError:
            return asyncio.run(coro)
    except Exception:
        return {"dispatched": 0, "retried": 0, "dlq_isolated": 0}
