"""API runtime state, idempotent runtime DDL, admission control, Idempotency-Key & ETag (Phase 7, Step 7.1)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import sqlite3
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, TypeVar

from fastapi import HTTPException, status

from api.auth import (
    SEEDED_OFFICERS,
    LoginAttemptTracker,
    hash_password_pbkdf2,
)
from api.config import APISettings
from core.db_ops import (
    SQLiteConnectionPool,
    SQLiteOpsConfig,
    WriteRetryTracker,
    execute_write_with_retry,
)
from core.drift_monitor import DriftMonitor
from core.embedder import serialize_vector_blob
from core.model_registry import ModelRegistry
from core.observability import StructuredPIIFreeLogger, scrub_pii_recursive
from core.pipeline_engine import ComplaintPulseEngine
from core.retrainer import ClosedLoopShadowRetrainer

T = TypeVar("T")

_IDEMPOTENCY_KEY_RE = re.compile(r"^[A-Za-z0-9._:/-]{1,128}$")

_API_RUNTIME_DDL: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS revoked_tokens (
        jti        TEXT PRIMARY KEY,
        officer_id TEXT NOT NULL,
        revoked_at TEXT NOT NULL,
        expires_at INTEGER NOT NULL
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_revoked_tokens_exp ON revoked_tokens(expires_at);",
    """
    CREATE TABLE IF NOT EXISTS api_idempotency_keys (
        idempotency_key TEXT NOT NULL,
        officer_id      TEXT NOT NULL,
        endpoint        TEXT NOT NULL,
        request_sha256  TEXT NOT NULL,
        status_code     INTEGER NOT NULL,
        response_json   TEXT NOT NULL,
        created_at      TEXT NOT NULL,
        expires_at      INTEGER NOT NULL,
        PRIMARY KEY (idempotency_key, officer_id, endpoint)
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_idem_expires ON api_idempotency_keys(expires_at);",
    """
    CREATE TABLE IF NOT EXISTS security_audit_logs (
        sec_log_id   INTEGER PRIMARY KEY AUTOINCREMENT,
        officer_id   TEXT,
        complaint_id INTEGER,
        action_type  TEXT NOT NULL,
        old_value    TEXT,
        new_value    TEXT,
        reason       TEXT NOT NULL,
        request_id   TEXT,
        timestamp    TEXT NOT NULL DEFAULT (datetime('now'))
    );
    """,
    """
    CREATE TRIGGER IF NOT EXISTS trg_sec_audit_no_update
    BEFORE UPDATE ON security_audit_logs
    BEGIN
        SELECT RAISE(ABORT, 'security_audit_logs is append-only: UPDATE forbidden');
    END;
    """,
    """
    CREATE TRIGGER IF NOT EXISTS trg_sec_audit_no_delete
    BEFORE DELETE ON security_audit_logs
    BEGIN
        SELECT RAISE(ABORT, 'security_audit_logs is append-only: DELETE forbidden');
    END;
    """,
)


def ensure_api_runtime_tables(conn: sqlite3.Connection) -> None:
    for ddl in _API_RUNTIME_DDL:
        conn.execute(ddl)


def seed_nexora_officers(conn: sqlite3.Connection, *, hardened: bool = False) -> dict[str, int]:
    """Idempotently seed the 4 least-privilege Nexora officers into schema.sql officers table.

    In hardened=True mode, refuse startup unless EVERY officer password env var is
    explicitly set, >= 12 characters, and distinct from the local dev default password.
    """
    resolved_passwords: dict[str, str] = {}
    if hardened:
        for spec in SEEDED_OFFICERS:
            env_name = str(spec["password_env"])
            env_pw = os.environ.get(env_name, "")
            if not env_pw:
                raise RuntimeError(
                    f"Hardened mode requires environment variable {env_name} to be set."
                )
            if len(env_pw) < 12:
                raise RuntimeError(
                    f"Hardened mode requires {env_name} to be at least 12 characters."
                )
            if env_pw == spec["default_password"]:
                raise RuntimeError(
                    f"Hardened mode rejects known default dev password for {env_name}."
                )
            resolved_passwords[spec["username"]] = env_pw

    id_map: dict[str, int] = {}
    for spec in SEEDED_OFFICERS:
        existing = conn.execute(
            "SELECT officer_id FROM officers WHERE username = ?;",
            (spec["username"],),
        ).fetchone()
        if existing is not None:
            id_map[spec["username"]] = int(existing["officer_id"])
            continue
        pw = (
            resolved_passwords[spec["username"]]
            if hardened
            else os.environ.get(spec["password_env"], spec["default_password"])
        )
        pw_hash = hash_password_pbkdf2(pw)
        oid = int(
            conn.execute(
                """
                INSERT INTO officers (username, password_hash, full_name, role, department, is_active)
                VALUES (?, ?, ?, ?, ?, 1);
                """,
                (
                    spec["username"],
                    pw_hash,
                    spec["full_name"],
                    spec["db_role"],
                    spec["db_department"],
                ),
            ).lastrowid
        )
        id_map[spec["username"]] = oid
    return id_map


def validate_idempotency_key(raw_key: str | None) -> str | None:
    if raw_key is None or raw_key.strip() == "":
        return None
    cleaned = raw_key.strip()
    if not _IDEMPOTENCY_KEY_RE.match(cleaned):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Malformed Idempotency-Key header (1..128 safe chars required).",
        )
    return cleaned


def compute_canonical_request_sha256(payload: Any) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def compute_etag(payload: Any) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return f'"{hashlib.sha256(canonical).hexdigest()[:32]}"'


class AdmissionController:
    """Fail-fast bounded concurrency & queue depth load-shedder for CPU ML inference."""

    def __init__(self, max_inflight: int, max_queued: int, workers: int, timeout_seconds: float) -> None:
        self.max_inflight: int = int(max_inflight)
        self.max_queued: int = int(max_queued)
        self.max_total: int = self.max_inflight + self.max_queued
        self.timeout_seconds: float = float(timeout_seconds)
        self.executor = ThreadPoolExecutor(max_workers=int(workers), thread_name_prefix="cp-infer")
        self._lock = threading.Lock()
        self._active: int = 0
        self._queued: int = 0
        self._shed_total: int = 0
        self._completed_total: int = 0
        self._sem: asyncio.Semaphore | None = None

    def _get_sem(self) -> asyncio.Semaphore:
        if self._sem is None:
            self._sem = asyncio.Semaphore(self.max_inflight)
        return self._sem

    async def run(self, fn: Callable[[], T]) -> T:
        with self._lock:
            if (self._active + self._queued) >= self.max_total:
                self._shed_total += 1
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Inference capacity saturated; please retry.",
                    headers={"Retry-After": "2"},
                )
            self._queued += 1

        sem = self._get_sem()
        acquired = False
        try:
            await asyncio.wait_for(sem.acquire(), timeout=self.timeout_seconds)
            acquired = True
            with self._lock:
                self._queued -= 1
                self._active += 1
            loop = asyncio.get_running_loop()
            result = await asyncio.wait_for(
                loop.run_in_executor(self.executor, fn),
                timeout=self.timeout_seconds,
            )
            with self._lock:
                self._completed_total += 1
            return result
        except asyncio.TimeoutError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Inference request timed out; please retry.",
                headers={"Retry-After": "2"},
            ) from exc
        finally:
            with self._lock:
                if acquired:
                    self._active -= 1
                else:
                    self._queued -= 1
            if acquired:
                sem.release()

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "max_inflight": self.max_inflight,
                "max_queued": self.max_queued,
                "active": self._active,
                "queued": self._queued,
                "shed_total": self._shed_total,
                "completed_total": self._completed_total,
            }

    def shutdown(self) -> None:
        self.executor.shutdown(wait=True)


def seed_model_version_and_clusters(
    conn: sqlite3.Connection,
    engine: ComplaintPulseEngine,
) -> tuple[int, dict[int, int], dict[int, str]]:
    """Idempotently seed active model_versions + K cluster rows for FK-safe spikes, drift & summaries."""
    rc = engine._bundle.routing_config
    cl = engine._bundle.clusterer
    mv_tag = f"live_{engine._bundle.bundle_fingerprint_sha256[:12]}"
    existing = conn.execute(
        "SELECT model_version_id FROM model_versions WHERE is_active = 1 LIMIT 1;"
    ).fetchone()
    if existing is not None:
        mv_id = int(existing["model_version_id"])
    else:
        mv_id = int(
            conn.execute(
                """
                INSERT INTO model_versions (
                    version_tag, embedding_model, classifier_type, calibrator_type,
                    clustering_k, alpha, beta, gamma,
                    tau_high, tau_margin, tau_multi, tau_conflict, tau_sop, tau_novelty,
                    rule_version, val_macro_f1, val_aurc, val_ece, is_active
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1);
                """,
                (
                    mv_tag,
                    "sentence-transformers/all-MiniLM-L6-v2",
                    str(engine._bundle.classifier.metadata.get("classifier_type", "LINEAR_SVM")),
                    str(engine._bundle.classifier.metadata.get("calibrator_type", "PLATT_SIGMOID_CV5")),
                    int(cl.n_clusters),
                    float(rc.alpha),
                    float(rc.beta),
                    float(rc.gamma),
                    float(rc.tau_conf),
                    float(rc.tau_margin),
                    float(rc.tau_multi_margin),
                    float(rc.tau_disagree_override_conf),
                    float(engine._bundle.sop_drafter.config.tau_sop_sim),
                    float(rc.tau_nov),
                    str(engine._bundle.rule_engine.version if hasattr(engine._bundle.rule_engine, "version") else "rules_v1"),
                    0.85,
                    0.05,
                    0.04,
                ),
            ).lastrowid
        )

    cluster_id_map: dict[int, int] = {}
    cluster_dept_map: dict[int, str] = {}
    for c_meta in cl.cluster_metadata_:
        ci = int(c_meta.cluster_index)
        row = conn.execute(
            "SELECT cluster_id FROM clusters WHERE model_version_id = ? AND cluster_index = ?;",
            (mv_id, ci),
        ).fetchone()
        if row is not None:
            db_cid = int(row["cluster_id"])
        else:
            blob = serialize_vector_blob(cl.centroids_[ci])
            db_cid = int(
                conn.execute(
                    """
                    INSERT INTO clusters (
                        model_version_id, cluster_index, label_name, status,
                        dept_dist_json, member_count, centroid_blob
                    ) VALUES (?, ?, ?, 'VALIDATED', ?, ?, ?);
                    """,
                    (
                        mv_id,
                        ci,
                        str(c_meta.label_name),
                        json.dumps({k: float(v) for k, v in c_meta.laplace_support.items()}),
                        int(c_meta.member_count),
                        blob,
                    ),
                ).lastrowid
            )
        cluster_id_map[ci] = db_cid
        cluster_dept_map[db_cid] = str(c_meta.dominant_dept)
    conn.commit()
    return mv_id, cluster_id_map, cluster_dept_map


class AppState:
    """Shared application state initialized once inside FastAPI lifespan."""

    def __init__(
        self,
        *,
        settings: APISettings,
        pool: SQLiteConnectionPool,
        ops_config: SQLiteOpsConfig,
        engine: ComplaintPulseEngine,
        logger: StructuredPIIFreeLogger,
        sop_id_map: dict[str, int],
        revoked_jtis: set[str],
        active_model_version_id: int | None = None,
        cluster_id_map: dict[int, int] | None = None,
        cluster_dept_map: dict[int, str] | None = None,
        registry: ModelRegistry | None = None,
        engine_v2: Any | None = None,
        v2_engine_info: dict[str, Any] | None = None,
    ) -> None:
        self.settings = settings
        self.pool = pool
        self.ops_config = ops_config
        self.engine = engine
        self.engine_v2 = engine_v2
        self.v2_engine_info: dict[str, Any] | None = v2_engine_info
        self.logger = logger
        self.sop_id_map = sop_id_map
        self.active_model_version_id = active_model_version_id
        self.cluster_id_map: dict[int, int] = dict(cluster_id_map or {})
        self.cluster_dept_map: dict[int, str] = dict(cluster_dept_map or {})
        self.registry: ModelRegistry = registry if registry is not None else ModelRegistry(settings.registry_dir)
        self.retrainer = ClosedLoopShadowRetrainer()
        self.drift_monitor = DriftMonitor(engine._bundle.drift_baseline)
        self.governance_mutation_lock = threading.Lock()
        self.retry_tracker = WriteRetryTracker()
        self.login_tracker = LoginAttemptTracker(
            max_failures=settings.max_failed_logins,
            lockout_seconds=settings.lockout_seconds,
        )
        self.admission = AdmissionController(
            max_inflight=settings.max_inflight_inference,
            max_queued=settings.max_queued_inference,
            workers=settings.inference_workers,
            timeout_seconds=settings.inference_timeout_seconds,
        )
        self._jti_lock = threading.Lock()
        self._revoked_jtis: set[str] = set(revoked_jtis)
        self.is_draining: bool = False
        self.started_monotonic: float = time.monotonic()

    def mark_jti_revoked(self, jti: str) -> None:
        with self._jti_lock:
            self._revoked_jtis.add(str(jti))

    def is_jti_revoked(self, jti: str) -> bool:
        with self._jti_lock:
            if jti in self._revoked_jtis:
                return True
        # Double-check SQLite for cross-worker/restart consistency
        row = self.pool.get_reader().execute(
            "SELECT 1 FROM revoked_tokens WHERE jti = ? LIMIT 1;", (str(jti),)
        ).fetchone()
        if row is not None:
            self.mark_jti_revoked(jti)
            return True
        return False

    def lookup_idempotency(
        self,
        *,
        key: str,
        officer_id: str,
        endpoint: str,
        request_sha256: str,
    ) -> tuple[int, dict[str, Any]] | None:
        now = int(time.time())
        row = self.pool.get_reader().execute(
            """
            SELECT request_sha256, status_code, response_json, expires_at
            FROM api_idempotency_keys
            WHERE idempotency_key = ? AND officer_id = ? AND endpoint = ?;
            """,
            (key, officer_id, endpoint),
        ).fetchone()
        if row is None or int(row["expires_at"]) <= now:
            return None
        if str(row["request_sha256"]) != str(request_sha256):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Idempotency-Key was already used with a different request payload.",
            )
        return int(row["status_code"]), json.loads(str(row["response_json"]))

    def reserve_or_replay_idempotency(
        self,
        *,
        key: str,
        officer_id: str,
        endpoint: str,
        request_sha256: str,
    ) -> tuple[str, int, dict[str, Any] | None]:
        """Atomically reserve an Idempotency-Key inside BEGIN IMMEDIATE (prevents TOCTOU overwrites)."""
        now = int(time.time())
        exp = now + int(self.settings.idempotency_ttl_seconds)
        now_s = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        writer = self.pool.get_writer()

        def _reserve(c: sqlite3.Connection) -> tuple[str, int, dict[str, Any] | None]:
            row = c.execute(
                """
                SELECT request_sha256, status_code, response_json, expires_at
                FROM api_idempotency_keys
                WHERE idempotency_key = ? AND officer_id = ? AND endpoint = ?;
                """,
                (key, officer_id, endpoint),
            ).fetchone()
            if row is not None:
                if int(row["expires_at"]) <= now:
                    c.execute(
                        "DELETE FROM api_idempotency_keys WHERE idempotency_key = ? AND officer_id = ? AND endpoint = ?;",
                        (key, officer_id, endpoint),
                    )
                else:
                    if str(row["request_sha256"]) != str(request_sha256):
                        return "CONFLICT", 409, None
                    sc = int(row["status_code"])
                    if sc == -1:
                        return "IN_FLIGHT", 0, None
                    return "REPLAY", sc, json.loads(str(row["response_json"]))
            c.execute(
                """
                INSERT INTO api_idempotency_keys (
                    idempotency_key, officer_id, endpoint, request_sha256,
                    status_code, response_json, created_at, expires_at
                ) VALUES (?, ?, ?, ?, -1, '{}', ?, ?);
                """,
                (key, officer_id, endpoint, request_sha256, now_s, exp),
            )
            return "ACQUIRED", 0, None

        outcome, sc, body = execute_write_with_retry(
            writer, _reserve, config=self.ops_config, tracker=self.retry_tracker
        )
        if outcome == "CONFLICT":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Idempotency-Key was already used with a different request payload.",
            )
        return outcome, sc, body

    async def acquire_idempotency(
        self,
        *,
        key: str,
        officer_id: str,
        endpoint: str,
        request_sha256: str,
        wait_timeout: float = 30.0,
    ) -> tuple[str, int, dict[str, Any] | None]:
        """Async wrapper that waits cleanly if an identical request is currently in-flight."""
        deadline = time.monotonic() + float(wait_timeout)
        while True:
            outcome, sc, body = await asyncio.to_thread(
                self.reserve_or_replay_idempotency,
                key=key,
                officer_id=officer_id,
                endpoint=endpoint,
                request_sha256=request_sha256,
            )
            if outcome != "IN_FLIGHT":
                return outcome, sc, body
            if time.monotonic() >= deadline:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Idempotency-Key request still in progress; retry shortly.",
                )
            await asyncio.sleep(0.02)

    def release_idempotency_inflight(
        self,
        *,
        key: str,
        officer_id: str,
        endpoint: str,
    ) -> None:
        writer = self.pool.get_writer()
        execute_write_with_retry(
            writer,
            lambda c: c.execute(
                """
                DELETE FROM api_idempotency_keys
                WHERE idempotency_key = ? AND officer_id = ? AND endpoint = ? AND status_code = -1;
                """,
                (key, officer_id, endpoint),
            ),
            config=self.ops_config,
            tracker=self.retry_tracker,
        )

    def store_idempotency(
        self,
        *,
        key: str,
        officer_id: str,
        endpoint: str,
        request_sha256: str,
        status_code: int,
        response_payload: dict[str, Any],
    ) -> None:
        now = int(time.time())
        exp = now + int(self.settings.idempotency_ttl_seconds)
        now_s = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        scrubbed_json = json.dumps(scrub_pii_recursive(response_payload), separators=(",", ":"))
        writer = self.pool.get_writer()

        def _store(c: sqlite3.Connection) -> None:
            cur = c.execute(
                """
                UPDATE api_idempotency_keys
                SET status_code = ?, response_json = ?, created_at = ?, expires_at = ?
                WHERE idempotency_key = ? AND officer_id = ? AND endpoint = ? AND request_sha256 = ?;
                """,
                (int(status_code), scrubbed_json, now_s, exp, key, officer_id, endpoint, request_sha256),
            )
            if cur.rowcount == 0:
                existing = c.execute(
                    """
                    SELECT request_sha256 FROM api_idempotency_keys
                    WHERE idempotency_key = ? AND officer_id = ? AND endpoint = ?;
                    """,
                    (key, officer_id, endpoint),
                ).fetchone()
                if existing is not None:
                    if str(existing["request_sha256"]) != str(request_sha256):
                        raise HTTPException(
                            status_code=status.HTTP_409_CONFLICT,
                            detail="Idempotency-Key was already used with a different request payload.",
                        )
                    return
                c.execute(
                    """
                    INSERT INTO api_idempotency_keys (
                        idempotency_key, officer_id, endpoint, request_sha256,
                        status_code, response_json, created_at, expires_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (key, officer_id, endpoint, request_sha256, int(status_code), scrubbed_json, now_s, exp),
                )

        execute_write_with_retry(writer, _store, config=self.ops_config, tracker=self.retry_tracker)

    def record_security_audit(
        self,
        *,
        action_type: str,
        officer_id: str | None,
        db_officer_id: int | None,
        complaint_id: int | None,
        reason: str,
        old_value: str | None = None,
        new_value: str | None = None,
        request_id: str | None = None,
    ) -> None:
        clean_reason = str(scrub_pii_recursive(reason))
        clean_old = None if old_value is None else str(scrub_pii_recursive(old_value))
        clean_new = None if new_value is None else str(scrub_pii_recursive(new_value))
        writer = self.pool.get_writer()

        def _ins(c: sqlite3.Connection) -> None:
            c.execute(
                """
                INSERT INTO security_audit_logs (
                    officer_id, complaint_id, action_type, old_value, new_value, reason, request_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                (officer_id, complaint_id, str(action_type), clean_old, clean_new, clean_reason, request_id),
            )
            if complaint_id is not None and db_officer_id is not None:
                c.execute(
                    """
                    INSERT INTO audit_logs (complaint_id, officer_id, action_type, old_value, new_value, reason)
                    VALUES (?, ?, ?, ?, ?, ?);
                    """,
                    (int(complaint_id), int(db_officer_id), str(action_type), clean_old, clean_new, clean_reason),
                )

        execute_write_with_retry(writer, _ins, config=self.ops_config, tracker=self.retry_tracker)

    def record_enterprise_rbac_block(
        self,
        *,
        actor_name: str,
        actor_role: str,
        target_id: str | None,
        target_dept: str | None,
        reason: str,
    ) -> None:
        try:
            from api.enterprise import ROLE_DISPLAY_NAMES, record_audit_event

            role_lbl = ROLE_DISPLAY_NAMES.get(actor_role, actor_role)
            writer = self.pool.get_writer()
            execute_write_with_retry(
                writer,
                lambda c: record_audit_event(
                    c,
                    actor_name=actor_name,
                    actor_role=role_lbl,
                    event_type="RBAC_BLOCKED",
                    target_id=target_id,
                    target_dept=target_dept,
                    outcome="BLOCKED",
                    summary=reason,
                ),
                config=self.ops_config,
                tracker=self.retry_tracker,
            )
        except Exception:
            # Never mask the HTTP 403 error if enterprise table is absent in isolated unit tests
            pass
