"""Cycle-safe, zero-PII, log-forging-proof structured JSONL observability & live ring buffer (Phase 6, Step 6.4)."""

from __future__ import annotations

import contextlib
import contextvars
import json
import logging
import math
import re
import threading
import traceback
import uuid
from collections import deque
from collections.abc import Iterator, Mapping
from datetime import date, datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

import numpy as np

from core.pii_masker import mask_text

_REQUEST_ID_VAR: contextvars.ContextVar[str] = contextvars.ContextVar(
    "complaint_pulse_request_id", default=""
)

_SENSITIVE_KEY_TOKENS: tuple[str, ...] = (
    "password",
    "passwd",
    "pwd",
    "raw_body",
    "raw_subject",
    "raw_sender",
    "authorization",
    "secret",
    "token",
    "api_key",
    "apikey",
    "cookie",
    "private_key",
)
_CTRL_LOG_RE = re.compile(r"[\r\n\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_LOGGER_LOCK = threading.RLock()
_LOGGER_CACHE: dict[tuple[str, int, int, int], StructuredPIIFreeLogger] = {}


def set_request_id(request_id: str) -> contextvars.Token[str]:
    """Set correlation request_id in current async/thread context (sanitized single-line)."""
    clean = _sanitize_log_token(str(request_id), max_len=128)
    return _REQUEST_ID_VAR.set(clean)


def reset_request_id(token: contextvars.Token[str]) -> None:
    """Restore previous correlation request_id token cleanly."""
    _REQUEST_ID_VAR.reset(token)


def get_request_id() -> str:
    """Read current correlation request_id (empty string when unset)."""
    return _REQUEST_ID_VAR.get()


@contextlib.contextmanager
def correlation_context(request_id: str | None = None) -> Iterator[str]:
    """Bind a correlation ID (generating a compact hex UUID if omitted) with guaranteed reset."""
    rid = uuid.uuid4().hex[:16] if request_id is None else str(request_id)
    tok = set_request_id(rid)
    try:
        yield get_request_id()
    finally:
        reset_request_id(tok)


def _sanitize_log_token(text: str, max_len: int = 2000) -> str:
    """Strip CR/LF/NUL/control chars to defeat JSONL log-forging injections and mask PII."""
    single = _CTRL_LOG_RE.sub(" ", str(text))
    masked = mask_text(single).masked_text
    masked = _CTRL_LOG_RE.sub(" ", masked)
    return masked if len(masked) <= max_len else masked[:max_len]


def _is_sensitive_key(key: str) -> bool:
    kl = str(key).strip().lower()
    return any(tok in kl for tok in _SENSITIVE_KEY_TOKENS)


def scrub_pii_recursive(
    obj: Any,
    max_depth: int = 8,
    _seen: set[int] | None = None,
    _depth: int = 0,
) -> Any:
    """Cycle-safe recursive PII scrubber returning strictly native single-line JSON-safe values."""
    if _depth > int(max_depth):
        return "[MAX_DEPTH_TRUNCATED]"
    if obj is None or isinstance(obj, (bool, np.bool_)):
        return bool(obj) if isinstance(obj, np.bool_) else obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    if isinstance(obj, str):
        return _sanitize_log_token(obj, max_len=4000)
    if isinstance(obj, (bytes, bytearray)):
        decoded = bytes(obj).decode("utf-8", errors="replace")
        return _sanitize_log_token(decoded, max_len=4000)
    if isinstance(obj, Path):
        return _sanitize_log_token(obj.as_posix(), max_len=1024)
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, date):
        return obj.isoformat()
    if isinstance(obj, np.ndarray):
        return scrub_pii_recursive(obj.tolist(), max_depth=max_depth, _seen=_seen, _depth=_depth + 1)

    seen = set() if _seen is None else _seen
    obj_id = id(obj)

    if isinstance(obj, Mapping):
        if obj_id in seen:
            return "[CYCLIC_REF]"
        seen.add(obj_id)
        try:
            out: dict[str, Any] = {}
            for k, v in obj.items():
                k_clean = _sanitize_log_token(str(k), max_len=128)
                if _is_sensitive_key(k_clean):
                    out[k_clean] = "[REDACTED_FIELD]"
                else:
                    out[k_clean] = scrub_pii_recursive(
                        v, max_depth=max_depth, _seen=seen, _depth=_depth + 1
                    )
            return out
        finally:
            seen.discard(obj_id)

    if isinstance(obj, (list, tuple, set, frozenset)):
        if obj_id in seen:
            return "[CYCLIC_REF]"
        seen.add(obj_id)
        try:
            seq = sorted(obj, key=lambda x: str(x)) if isinstance(obj, (set, frozenset)) else obj
            return [
                scrub_pii_recursive(item, max_depth=max_depth, _seen=seen, _depth=_depth + 1)
                for item in seq
            ]
        finally:
            seen.discard(obj_id)

    return _sanitize_log_token(str(obj), max_len=2000)


class StructuredPIIFreeLogger:
    """Thread-safe rotating JSONL logger with bounded in-memory ring buffer and zero-PII guarantees."""

    def __init__(
        self,
        log_path: Path | str,
        *,
        component: str = "complaint_pulse",
        max_bytes: int = 5 * 1024 * 1024,
        backup_count: int = 5,
        ring_buffer_size: int = 200,
    ) -> None:
        if int(max_bytes) < 512:
            raise ValueError(f"max_bytes must be >= 512, got {max_bytes}")
        if int(backup_count) < 1:
            raise ValueError(f"backup_count must be >= 1, got {backup_count}")
        if int(ring_buffer_size) < 1:
            raise ValueError(f"ring_buffer_size must be >= 1, got {ring_buffer_size}")

        self.log_path: Path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.component: str = _sanitize_log_token(component, max_len=64)
        self.max_bytes: int = int(max_bytes)
        self.backup_count: int = int(backup_count)
        self._lock = threading.RLock()
        self._ring: deque[dict[str, Any]] = deque(maxlen=int(ring_buffer_size))
        self._closed: bool = False

        self._handler = RotatingFileHandler(
            filename=str(self.log_path),
            maxBytes=self.max_bytes,
            backupCount=self.backup_count,
            encoding="utf-8",
            delay=False,
        )
        self._handler.setFormatter(logging.Formatter("%(message)s"))
        self._logger_name = f"cp_jsonl_{id(self)}_{uuid.uuid4().hex[:8]}"
        self._py_logger = logging.getLogger(self._logger_name)
        self._py_logger.setLevel(logging.INFO)
        self._py_logger.propagate = False
        self._py_logger.addHandler(self._handler)

    def _emit(
        self,
        level: str,
        event: str,
        message: str = "",
        fields: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        record: dict[str, Any] = {
            "utc_ts": datetime.now(timezone.utc).isoformat(),
            "level": _sanitize_log_token(level.upper(), max_len=16),
            "component": self.component,
            "event": _sanitize_log_token(event, max_len=128),
            "request_id": get_request_id() or None,
            "message": _sanitize_log_token(message, max_len=2000),
            "fields": scrub_pii_recursive(dict(fields or {})),
        }
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
        # Hard single-line JSONL invariant
        line = line.replace("\r", " ").replace("\n", " ")
        with self._lock:
            self._ring.append(record)
            if not self._closed:
                self._py_logger.info(line)
        return record

    def info(self, event: str, message: str = "", **fields: Any) -> dict[str, Any]:
        return self._emit("INFO", event, message, fields)

    def warning(self, event: str, message: str = "", **fields: Any) -> dict[str, Any]:
        return self._emit("WARNING", event, message, fields)

    def error(self, event: str, message: str = "", **fields: Any) -> dict[str, Any]:
        return self._emit("ERROR", event, message, fields)

    def log_exception(self, event: str, exc: BaseException, **fields: Any) -> dict[str, Any]:
        tb_raw = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        payload = dict(fields)
        payload["exception_type"] = type(exc).__name__
        payload["exception_message"] = _sanitize_log_token(str(exc), max_len=1000)
        payload["traceback_scrubbed"] = _sanitize_log_token(tb_raw, max_len=2500)
        return self._emit("ERROR", event, f"{type(exc).__name__} occurred", payload)

    def recent_records(self, limit: int = 50, level: str | None = None) -> list[dict[str, Any]]:
        lim = max(1, int(limit))
        lvl = None if level is None else str(level).strip().upper()
        with self._lock:
            items = list(self._ring)
        if lvl is not None:
            items = [r for r in items if r.get("level") == lvl]
        return items[-lim:]

    def flush(self) -> None:
        with self._lock:
            if not self._closed:
                self._handler.flush()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._handler.flush()
            self._py_logger.removeHandler(self._handler)
            self._handler.close()


def get_structured_logger(
    log_path: Path | str,
    *,
    component: str = "complaint_pulse",
    max_bytes: int = 5 * 1024 * 1024,
    backup_count: int = 5,
    ring_buffer_size: int = 200,
) -> StructuredPIIFreeLogger:
    """Return a cached thread-safe StructuredPIIFreeLogger keyed by resolved path & config."""
    key = (str(Path(log_path).resolve()), int(max_bytes), int(backup_count), int(ring_buffer_size))
    with _LOGGER_LOCK:
        existing = _LOGGER_CACHE.get(key)
        if existing is not None and not existing._closed:
            return existing
        created = StructuredPIIFreeLogger(
            log_path,
            component=component,
            max_bytes=max_bytes,
            backup_count=backup_count,
            ring_buffer_size=ring_buffer_size,
        )
        _LOGGER_CACHE[key] = created
        return created
