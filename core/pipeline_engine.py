"""Unified pre-warmed CPU production runtime engine for Complaint Pulse (Phase 6, Step 6.3)."""

from __future__ import annotations

import hashlib
import json
import math
import numbers
import os
import re
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from config.settings import IT_DEPARTMENTS, PROJECT_ROOT
from core.classifier import ITDepartmentClassifier
from core.cleaner import clean_subject_and_body
from core.clustering import SphericalKMeansClusterer
from core.drift_monitor import DriftBaseline
from core.embedder import (
    EMBEDDING_DIM,
    EMBEDDING_DTYPE,
    EMBEDDING_MODEL_NAME,
    MiniLMEmbedder,
    format_email_for_embedding,
)
from core.gatekeeper import GatekeeperModel
from core.model_registry import ModelRegistry, compute_file_sha256
from core.novelty import NoveltyGate
from core.pii_masker import mask_email
from core.priority import (
    DEFAULT_PRIORITY_CONFIG_PATH,
    PriorityEngine,
    PriorityThresholds,
    SemanticPriorityScorer,
)
from core.router import CompositeRouter, RoutingConfig
from core.rules import DEFAULT_RULES_PATH, RuleEngine
from core.sop_drafter import DEFAULT_SOPS_PATH, GroundedSOPDrafter

DEFAULT_MODELS_DIR: Path = PROJECT_ROOT / "results" / "models"
DEFAULT_MANIFEST_PATH: Path = DEFAULT_MODELS_DIR / "PHASE1_TO_5_ARTIFACT_MANIFEST.json"

_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")
_CTRL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_BIDI_OVERRIDE_RE = re.compile(r"[\u202a-\u202e\u2066-\u2069\u200e\u200f]")
_BASE64_DATA_URI_RE = re.compile(
    r"data:[A-Za-z0-9/+._-]{1,64};base64,[A-Za-z0-9+/=]{256,}",
    re.IGNORECASE,
)
_HTML_TAG_LINEAR_RE = re.compile(r"</?[A-Za-z][A-Za-z0-9:_-]{0,31}(?:\s[^<>]{0,256})?>")
_SPACE_FLOOD_RE = re.compile(r"[ \t]{20,}")
_NEWLINE_FLOOD_RE = re.compile(r"\n{4,}")

_CANONICAL_DEPTS_SET: frozenset[str] = frozenset(IT_DEPARTMENTS)


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    if obj is None or isinstance(obj, str):
        return obj
    return str(obj)


def _safe_nonneg_float(val: float) -> float:
    fv = float(val)
    return fv if (math.isfinite(fv) and fv >= 0.0) else 0.0


def _compute_masked_content_sha256(masked_subject: str, masked_body: str) -> str:
    payload = f"{masked_subject.strip()}\n{masked_body.strip()}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _compute_draft_sha256(subject: str, body: str) -> str:
    return hashlib.sha256(f"{subject}\n\n{body}".encode("utf-8")).hexdigest()


def _truncate_utf8_bytes(text: str, max_bytes: int) -> tuple[str, bool]:
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text, False
    truncated = encoded[:max_bytes].decode("utf-8", errors="ignore")
    return truncated, True


def _coerce_raw_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, bytearray):
        return bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, float) and math.isnan(value):
        return ""
    if isinstance(value, (np.floating,)) and math.isnan(float(value)):
        return ""
    return str(value)


def _require_int_bound(val: Any, name: str, *, low: int, high: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, numbers.Integral):
        raise ValueError(f"EngineConfig.{name} must be an integer, got {val!r}")
    iv = int(val)
    if iv < low:
        raise ValueError(f"EngineConfig.{name} must be >= {low}, got {iv}")
    if high is not None and iv > high:
        raise ValueError(f"EngineConfig.{name} must be <= {high}, got {iv}")
    return iv


@dataclass(frozen=True)
class EngineConfig:
    """Validated runtime configuration for ComplaintPulseEngine."""

    max_subject_bytes: int = 1024
    max_body_bytes: int = 50_000
    embedding_cache_maxsize: int = 2048
    micro_batch_size: int = 32
    max_concurrent_embed_calls: int = 2
    single_flight_wait_timeout_sec: float = 30.0
    rolling_metrics_window: int = 500
    enforce_offline_env: bool = True
    verify_manifest_sha256: bool = True
    verify_cross_artifact_contracts: bool = True
    enable_graceful_stage_degradation: bool = True
    default_as_of_date: str = "2026-12-22"
    engine_version: str = "cp_engine_v2"

    def __post_init__(self) -> None:
        _require_int_bound(self.max_subject_bytes, "max_subject_bytes", low=128)
        _require_int_bound(self.max_body_bytes, "max_body_bytes", low=1024)
        _require_int_bound(self.embedding_cache_maxsize, "embedding_cache_maxsize", low=16)
        _require_int_bound(self.micro_batch_size, "micro_batch_size", low=1, high=128)
        _require_int_bound(self.max_concurrent_embed_calls, "max_concurrent_embed_calls", low=1)
        _require_int_bound(self.rolling_metrics_window, "rolling_metrics_window", low=20)
        if (
            isinstance(self.single_flight_wait_timeout_sec, bool)
            or not isinstance(self.single_flight_wait_timeout_sec, numbers.Real)
            or not math.isfinite(float(self.single_flight_wait_timeout_sec))
            or float(self.single_flight_wait_timeout_sec) <= 0.0
        ):
            raise ValueError(
                f"EngineConfig.single_flight_wait_timeout_sec must be finite > 0.0, got {self.single_flight_wait_timeout_sec!r}"
            )
        date.fromisoformat(str(self.default_as_of_date).strip()[:10])
        if not isinstance(self.engine_version, str) or not self.engine_version.strip():
            raise ValueError("EngineConfig.engine_version must be a non-empty string.")

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(
            {
                "max_subject_bytes": self.max_subject_bytes,
                "max_body_bytes": self.max_body_bytes,
                "embedding_cache_maxsize": self.embedding_cache_maxsize,
                "micro_batch_size": self.micro_batch_size,
                "max_concurrent_embed_calls": self.max_concurrent_embed_calls,
                "single_flight_wait_timeout_sec": float(self.single_flight_wait_timeout_sec),
                "rolling_metrics_window": self.rolling_metrics_window,
                "enforce_offline_env": bool(self.enforce_offline_env),
                "verify_manifest_sha256": bool(self.verify_manifest_sha256),
                "verify_cross_artifact_contracts": bool(self.verify_cross_artifact_contracts),
                "enable_graceful_stage_degradation": bool(self.enable_graceful_stage_degradation),
                "default_as_of_date": str(self.default_as_of_date),
                "engine_version": str(self.engine_version),
            }
        )


@dataclass(frozen=True)
class SanitizedInput:
    """Hostile-payload armored email fields (sender stored strictly as SHA-256)."""

    subject: str
    body: str
    sender_hash: str | None
    was_truncated: bool
    stripped_blob_count: int
    stripped_tag_count: int
    stripped_bidi_count: int
    raw_bytes_total: int
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(
            {
                "subject": self.subject,
                "body": self.body,
                "sender_hash": self.sender_hash,
                "was_truncated": self.was_truncated,
                "stripped_blob_count": self.stripped_blob_count,
                "stripped_tag_count": self.stripped_tag_count,
                "stripped_bidi_count": self.stripped_bidi_count,
                "raw_bytes_total": self.raw_bytes_total,
                "warnings": list(self.warnings),
            }
        )


def _armor_text_field(
    raw_text: str,
    *,
    max_bytes: int,
    field_name: str,
    warnings: list[str],
) -> tuple[str, bool, int, int, int]:
    """Linear O(N) sanitization for control chars, BiDi overrides, data URIs, tag floods & truncation."""
    text = raw_text
    if _SURROGATE_RE.search(text):
        text = _SURROGATE_RE.sub("\ufffd", text)
        warnings.append(f"{field_name}_surrogates_replaced")

    bidi_count = 0
    if _BIDI_OVERRIDE_RE.search(text):
        text, bidi_count = _BIDI_OVERRIDE_RE.subn("", text)
        warnings.append(f"{field_name}_bidi_stripped:{bidi_count}")

    if _CTRL_CHAR_RE.search(text):
        text = _CTRL_CHAR_RE.sub("", text)
        warnings.append(f"{field_name}_ctrl_stripped")

    text = text.replace("\r\n", "\n").replace("\r", "\n")

    blob_count = 0
    if "base64," in text.lower():
        text, blob_count = _BASE64_DATA_URI_RE.subn("[ATTACHMENT_BLOB_STRIPPED]", text)
        if blob_count > 0:
            warnings.append(f"{field_name}_base64_blobs_stripped:{blob_count}")

    # Linear pre-truncation cap before tag stripping avoids multi-megabyte HTML scan overhead
    pre_cap_bytes = max(max_bytes * 4, 200_000)
    pre_truncated = False
    if len(text) > pre_cap_bytes:
        text, pre_truncated = _truncate_utf8_bytes(text, pre_cap_bytes)

    tag_count = 0
    if "<" in text and ">" in text:
        n_tags = len(_HTML_TAG_LINEAR_RE.findall(text))
        if n_tags >= 8:
            text, tag_count = _HTML_TAG_LINEAR_RE.subn(" ", text)
            warnings.append(f"{field_name}_html_tag_flood_stripped:{tag_count}")

    if "                    " in text or "\t" * 20 in text:
        text = _SPACE_FLOOD_RE.sub(" ", text)
        warnings.append(f"{field_name}_space_flood_collapsed")
    if "\n\n\n\n" in text:
        text = _NEWLINE_FLOOD_RE.sub("\n\n", text)
        warnings.append(f"{field_name}_newline_flood_collapsed")

    text, final_truncated = _truncate_utf8_bytes(text, max_bytes)
    was_truncated = bool(pre_truncated or final_truncated)
    if was_truncated:
        warnings.append(f"{field_name}_truncated_utf8")
    return text, was_truncated, blob_count, tag_count, bidi_count


def sanitize_raw_email_payload(
    subject: Any,
    body: Any,
    sender: Any = None,
    config: EngineConfig | None = None,
) -> SanitizedInput:
    """Safely armor arbitrary/hostile raw email fields without storing raw sender addresses."""
    cfg = EngineConfig() if config is None else config
    raw_subj = _coerce_raw_value(subject)
    raw_body = _coerce_raw_value(body)
    raw_bytes_total = len(raw_subj.encode("utf-8", errors="replace")) + len(
        raw_body.encode("utf-8", errors="replace")
    )
    warnings: list[str] = []

    s_out, s_trunc, s_blob, s_tag, s_bidi = _armor_text_field(
        raw_subj, max_bytes=cfg.max_subject_bytes, field_name="subject", warnings=warnings
    )
    b_out, b_trunc, b_blob, b_tag, b_bidi = _armor_text_field(
        raw_body, max_bytes=cfg.max_body_bytes, field_name="body", warnings=warnings
    )

    sender_hash: str | None = None
    raw_sender = _coerce_raw_value(sender).strip().lower()
    if raw_sender:
        raw_sender = _SURROGATE_RE.sub("", raw_sender)
        raw_sender = _CTRL_CHAR_RE.sub("", raw_sender)
        raw_sender = _BIDI_OVERRIDE_RE.sub("", raw_sender)
        if raw_sender:
            sender_hash = hashlib.sha256(raw_sender.encode("utf-8", errors="replace")).hexdigest()

    return SanitizedInput(
        subject=s_out,
        body=b_out,
        sender_hash=sender_hash,
        was_truncated=bool(s_trunc or b_trunc),
        stripped_blob_count=int(s_blob + b_blob),
        stripped_tag_count=int(s_tag + b_tag),
        stripped_bidi_count=int(s_bidi + b_bidi),
        raw_bytes_total=int(raw_bytes_total),
        warnings=tuple(warnings),
    )


class _InFlightEntry:
    __slots__ = ("event", "vector", "error")

    def __init__(self) -> None:
        self.event = threading.Event()
        self.vector: np.ndarray | None = None
        self.error: BaseException | None = None


class EmbeddingLRUCache:
    """Thread-safe bounded SHA-256 LRU cache with single-flight stampede coalescing."""

    def __init__(self, maxsize: int = 2048) -> None:
        if isinstance(maxsize, bool) or not isinstance(maxsize, numbers.Integral) or int(maxsize) < 1:
            raise ValueError(f"maxsize must be an integer >= 1, got {maxsize!r}")
        self.maxsize: int = int(maxsize)
        self._lock = threading.RLock()
        self._store: OrderedDict[str, np.ndarray] = OrderedDict()
        self._inflight: dict[str, _InFlightEntry] = {}
        self._hits: int = 0
        self._misses: int = 0
        self._coalesced_hits: int = 0
        self._evictions: int = 0

    @staticmethod
    def key_for_masked_text(masked_formatted_text: str) -> str:
        """Compute SHA-256 key strictly over PII-masked formatted text."""
        return hashlib.sha256(str(masked_formatted_text).encode("utf-8")).hexdigest()

    @staticmethod
    def _freeze_unit_vec(vec: np.ndarray) -> np.ndarray:
        arr = np.asarray(vec, dtype=EMBEDDING_DTYPE).reshape(-1).copy()
        if arr.shape != (EMBEDDING_DIM,):
            raise ValueError(f"Cached vector must have shape ({EMBEDDING_DIM},), got {arr.shape}")
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError("Cannot cache vector containing NaN or Inf.")
        norm = float(np.linalg.norm(arr))
        if norm <= 0.0:
            raise ValueError("Cannot cache zero-norm vector.")
        if abs(norm - 1.0) > 1e-5:
            arr = (arr / norm).astype(EMBEDDING_DTYPE)
        arr.setflags(write=False)
        return arr

    def get(self, key: str) -> np.ndarray | None:
        with self._lock:
            vec = self._store.get(key)
            if vec is None:
                self._misses += 1
                return None
            self._store.move_to_end(key, last=True)
            self._hits += 1
            return vec

    def put(self, key: str, vec: np.ndarray) -> np.ndarray:
        frozen = self._freeze_unit_vec(vec)
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key, last=True)
                self._store[key] = frozen
            else:
                while len(self._store) >= self.maxsize:
                    self._store.popitem(last=False)
                    self._evictions += 1
                self._store[key] = frozen
        return frozen

    def get_many(self, keys: Sequence[str]) -> tuple[dict[str, np.ndarray], list[str]]:
        hits: dict[str, np.ndarray] = {}
        missing: list[str] = []
        with self._lock:
            for k in keys:
                vec = self._store.get(k)
                if vec is not None:
                    self._store.move_to_end(k, last=True)
                    hits[k] = vec
                    self._hits += 1
                else:
                    missing.append(k)
                    self._misses += 1
        return hits, missing

    def put_many(self, items: Sequence[tuple[str, np.ndarray]]) -> None:
        prepared = [(k, self._freeze_unit_vec(v)) for k, v in items]
        with self._lock:
            for k, frozen in prepared:
                if k in self._store:
                    self._store.move_to_end(k, last=True)
                    self._store[k] = frozen
                else:
                    while len(self._store) >= self.maxsize:
                        self._store.popitem(last=False)
                        self._evictions += 1
                    self._store[k] = frozen

    def get_or_compute_single_flight(
        self,
        key: str,
        compute_fn: Callable[[], np.ndarray],
        timeout: float = 30.0,
    ) -> tuple[np.ndarray, bool, bool]:
        """Return (vector, cache_hit, coalesced_hit); concurrent misses coalesce into one compute_fn call."""
        wait_entry: _InFlightEntry | None = None
        is_leader = False

        with self._lock:
            cached = self._store.get(key)
            if cached is not None:
                self._store.move_to_end(key, last=True)
                self._hits += 1
                return cached, True, False
            existing = self._inflight.get(key)
            if existing is not None:
                wait_entry = existing
            else:
                wait_entry = _InFlightEntry()
                self._inflight[key] = wait_entry
                self._misses += 1
                is_leader = True

        if not is_leader:
            assert wait_entry is not None
            signaled = wait_entry.event.wait(timeout=float(timeout))
            if not signaled:
                raise TimeoutError(f"Single-flight wait timed out after {timeout}s for cache key {key[:12]}.")
            if wait_entry.error is not None:
                raise wait_entry.error
            if wait_entry.vector is None:
                raise RuntimeError("Single-flight leader completed without vector or error.")
            with self._lock:
                self._coalesced_hits += 1
            return wait_entry.vector, False, True

        assert wait_entry is not None
        try:
            raw_vec = compute_fn()
            frozen = self.put(key, raw_vec)
            wait_entry.vector = frozen
            return frozen, False, False
        except BaseException as exc:
            wait_entry.error = exc
            raise
        finally:
            with self._lock:
                self._inflight.pop(key, None)
                wait_entry.event.set()

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
            self._hits = 0
            self._misses = 0
            self._coalesced_hits = 0
            self._evictions = 0

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total = self._hits + self._misses
            eff_total = self._hits + self._misses + self._coalesced_hits
            est_kb = (len(self._store) * EMBEDDING_DIM * 4) / 1024.0
            return _json_safe(
                {
                    "hits": self._hits,
                    "misses": self._misses,
                    "coalesced_hits": self._coalesced_hits,
                    "evictions": self._evictions,
                    "current_size": len(self._store),
                    "maxsize": self.maxsize,
                    "hit_rate": (self._hits / total) if total > 0 else 0.0,
                    "effective_avoidance_rate": (
                        (self._hits + self._coalesced_hits) / eff_total if eff_total > 0 else 0.0
                    ),
                    "estimated_memory_kb": round(est_kb, 2),
                }
            )


class RollingEngineMetrics:
    """Thread-safe bounded rolling latency & outcome telemetry collector."""

    def __init__(self, window: int = 500) -> None:
        self._lock = threading.Lock()
        self._total_lat: deque[float] = deque(maxlen=int(window))
        self._stage_lat: dict[str, deque[float]] = {
            name: deque(maxlen=int(window))
            for name in (
                "sanitize_and_mask",
                "embed",
                "gatekeeper",
                "classify_cluster_route",
                "priority",
                "sop_draft",
            )
        }
        self.total_processed: int = 0
        self.total_filtered_non_it: int = 0
        self.total_it_routed: int = 0
        self.total_auto_routed: int = 0
        self.total_human_review: int = 0
        self.total_emerging_novel: int = 0
        self.total_p1_critical: int = 0
        self.total_degraded_stage_fallbacks: int = 0
        self.total_hostile_truncated: int = 0
        self.total_batch_calls: int = 0
        self.total_single_flight_saves: int = 0

    def record(self, result: PipelineTicketResult) -> None:
        with self._lock:
            self._total_lat.append(float(result.latency_ms.total))
            self._stage_lat["sanitize_and_mask"].append(float(result.latency_ms.sanitize_and_mask))
            self._stage_lat["embed"].append(float(result.latency_ms.embed))
            self._stage_lat["gatekeeper"].append(float(result.latency_ms.gatekeeper))
            self._stage_lat["classify_cluster_route"].append(float(result.latency_ms.classify_cluster_route))
            self._stage_lat["priority"].append(float(result.latency_ms.priority))
            self._stage_lat["sop_draft"].append(float(result.latency_ms.sop_draft))
            self.total_processed += 1
            if result.was_truncated:
                self.total_hostile_truncated += 1
            if result.coalesced_hit:
                self.total_single_flight_saves += 1
            if result.degraded:
                self.total_degraded_stage_fallbacks += 1
            if not result.is_it:
                self.total_filtered_non_it += 1
            else:
                self.total_it_routed += 1
                if result.routing_status == "AUTO_ROUTED":
                    self.total_auto_routed += 1
                elif result.routing_status == "EMERGING_CANDIDATE":
                    self.total_emerging_novel += 1
                else:
                    self.total_human_review += 1
                if result.priority_level == "P1":
                    self.total_p1_critical += 1

    def record_batch_call(self) -> None:
        with self._lock:
            self.total_batch_calls += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            arr = np.asarray(self._total_lat, dtype=np.float64) if self._total_lat else np.zeros((0,), dtype=np.float64)
            stage_p50 = {
                k: round(float(np.percentile(np.asarray(dq, dtype=np.float64), 50)), 4) if dq else 0.0
                for k, dq in self._stage_lat.items()
            }
            n = self.total_processed
            n_it = self.total_it_routed
            return _json_safe(
                {
                    "total_processed": n,
                    "total_filtered_non_it": self.total_filtered_non_it,
                    "total_it_routed": n_it,
                    "total_auto_routed": self.total_auto_routed,
                    "total_human_review": self.total_human_review,
                    "total_emerging_novel": self.total_emerging_novel,
                    "total_p1_critical": self.total_p1_critical,
                    "total_degraded_stage_fallbacks": self.total_degraded_stage_fallbacks,
                    "total_hostile_truncated": self.total_hostile_truncated,
                    "total_batch_calls": self.total_batch_calls,
                    "total_single_flight_saves": self.total_single_flight_saves,
                    "latency_p50_ms": round(float(np.percentile(arr, 50)), 4) if arr.size else 0.0,
                    "latency_p95_ms": round(float(np.percentile(arr, 95)), 4) if arr.size else 0.0,
                    "latency_p99_ms": round(float(np.percentile(arr, 99)), 4) if arr.size else 0.0,
                    "stage_p50_ms": stage_p50,
                    "non_it_filter_rate": (self.total_filtered_non_it / n) if n > 0 else 0.0,
                    "novelty_rate": (self.total_emerging_novel / n_it) if n_it > 0 else 0.0,
                    "p1_rate": (self.total_p1_critical / n_it) if n_it > 0 else 0.0,
                    "degraded_rate": (self.total_degraded_stage_fallbacks / n) if n > 0 else 0.0,
                }
            )


@dataclass(frozen=True)
class StageLatencyMs:
    sanitize_and_mask: float
    embed: float
    gatekeeper: float
    classify_cluster_route: float
    priority: float
    sop_draft: float
    total: float

    def to_dict(self) -> dict[str, float]:
        return _json_safe(
            {
                "sanitize_and_mask": round(_safe_nonneg_float(self.sanitize_and_mask), 4),
                "embed": round(_safe_nonneg_float(self.embed), 4),
                "gatekeeper": round(_safe_nonneg_float(self.gatekeeper), 4),
                "classify_cluster_route": round(_safe_nonneg_float(self.classify_cluster_route), 4),
                "priority": round(_safe_nonneg_float(self.priority), 4),
                "sop_draft": round(_safe_nonneg_float(self.sop_draft), 4),
                "total": round(_safe_nonneg_float(self.total), 4),
            }
        )


@dataclass(frozen=True)
class PipelineTicketResult:
    ticket_ref: str
    content_sha256: str
    success: bool
    degraded: bool
    degraded_stages: tuple[str, ...]
    error_code: str | None
    masked_subject: str
    masked_body: str
    pii_counts: dict[str, int]
    was_truncated: bool
    stripped_blob_count: int
    stripped_tag_count: int
    stripped_bidi_count: int
    cache_hit: bool
    coalesced_hit: bool
    is_it: bool
    gatekeeper_prob_it: float
    gatekeeper_threshold: float
    gatekeeper_backend: str
    department: str | None
    routing_status: str
    crs_scores: dict[str, float] | None
    crs_margin: float | None
    crs_entropy: float | None
    cluster_id: int | None
    max_centroid_sim: float | None
    is_novel: bool | None
    rule_fired: bool | None
    routing_explanation: str | None
    priority_level: str | None
    priority_score: float | None
    sla_target_minutes: int | None
    hard_floor_applied: str | None
    deescalation_active: bool | None
    priority_explanation: str | None
    draft_outcome: str | None
    db_approval_status: str | None
    grounded_sop_id: str | None
    grounded_sop_title: str | None
    is_grounded: bool | None
    abstained: bool | None
    security_hold_applied: bool | None
    outage_override_applied: bool | None
    draft_subject: str | None
    draft_body: str | None
    draft_sha256: str | None
    latency_ms: StageLatencyMs
    bundle_fingerprint_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(
            {
                "ticket_ref": self.ticket_ref,
                "content_sha256": self.content_sha256,
                "success": self.success,
                "degraded": self.degraded,
                "degraded_stages": list(self.degraded_stages),
                "error_code": self.error_code,
                "masked_subject": self.masked_subject,
                "masked_body": self.masked_body,
                "pii_counts": dict(self.pii_counts),
                "was_truncated": self.was_truncated,
                "stripped_blob_count": self.stripped_blob_count,
                "stripped_tag_count": self.stripped_tag_count,
                "stripped_bidi_count": self.stripped_bidi_count,
                "cache_hit": self.cache_hit,
                "coalesced_hit": self.coalesced_hit,
                "is_it": self.is_it,
                "gatekeeper_prob_it": self.gatekeeper_prob_it,
                "gatekeeper_threshold": self.gatekeeper_threshold,
                "gatekeeper_backend": self.gatekeeper_backend,
                "department": self.department,
                "routing_status": self.routing_status,
                "crs_scores": self.crs_scores,
                "crs_margin": self.crs_margin,
                "crs_entropy": self.crs_entropy,
                "cluster_id": self.cluster_id,
                "max_centroid_sim": self.max_centroid_sim,
                "is_novel": self.is_novel,
                "rule_fired": self.rule_fired,
                "routing_explanation": self.routing_explanation,
                "priority_level": self.priority_level,
                "priority_score": self.priority_score,
                "sla_target_minutes": self.sla_target_minutes,
                "hard_floor_applied": self.hard_floor_applied,
                "deescalation_active": self.deescalation_active,
                "priority_explanation": self.priority_explanation,
                "draft_outcome": self.draft_outcome,
                "db_approval_status": self.db_approval_status,
                "grounded_sop_id": self.grounded_sop_id,
                "grounded_sop_title": self.grounded_sop_title,
                "is_grounded": self.is_grounded,
                "abstained": self.abstained,
                "security_hold_applied": self.security_hold_applied,
                "outage_override_applied": self.outage_override_applied,
                "draft_subject": self.draft_subject,
                "draft_body": self.draft_body,
                "draft_sha256": self.draft_sha256,
                "latency_ms": self.latency_ms.to_dict(),
                "bundle_fingerprint_sha256": self.bundle_fingerprint_sha256,
            }
        )


@dataclass(frozen=True)
class _LoadedModelBundle:
    gatekeeper: GatekeeperModel
    classifier: ITDepartmentClassifier
    clusterer: SphericalKMeansClusterer
    novelty_gate: NoveltyGate
    routing_config: RoutingConfig
    rule_engine: RuleEngine
    router: CompositeRouter
    priority_scorer: SemanticPriorityScorer
    priority_thresholds: PriorityThresholds
    priority_engine: PriorityEngine
    sop_drafter: GroundedSOPDrafter
    drift_baseline: DriftBaseline
    artifact_sha256s: dict[str, str]
    bundle_fingerprint_sha256: str


def _compute_bundle_fingerprint(artifact_sha256s: Mapping[str, str]) -> str:
    joined = "|".join(f"{k}:{artifact_sha256s[k]}" for k in sorted(artifact_sha256s.keys()))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def validate_bundle_contracts(bundle: _LoadedModelBundle) -> dict[str, Any]:
    """Validate cross-artifact schema, dimension, cluster-count, taxonomy & threshold invariants."""
    errors: list[str] = []

    clf_dim = int(bundle.classifier.metadata.get("embedding_dim", -1))
    if clf_dim != EMBEDDING_DIM:
        errors.append(f"Classifier embedding_dim={clf_dim} != {EMBEDDING_DIM}.")

    if bundle.clusterer.centroids_ is None or bundle.clusterer.centroids_.ndim != 2:
        errors.append("Clusterer centroids_ missing or invalid shape.")
    elif int(bundle.clusterer.centroids_.shape[1]) != EMBEDDING_DIM:
        errors.append(
            f"Clusterer centroid dim={int(bundle.clusterer.centroids_.shape[1])} != {EMBEDDING_DIM}."
        )

    if int(bundle.clusterer.n_clusters) != int(bundle.drift_baseline.n_clusters):
        errors.append(
            f"Cluster count mismatch: clusterer={bundle.clusterer.n_clusters} "
            f"vs drift_baseline={bundle.drift_baseline.n_clusters}."
        )
    if int(bundle.clusterer.n_clusters) != int(bundle.novelty_gate.centroids_.shape[0]):
        errors.append(
            f"Cluster count mismatch: clusterer={bundle.clusterer.n_clusters} "
            f"vs novelty_gate={bundle.novelty_gate.centroids_.shape[0]}."
        )

    clf_depts = set(bundle.classifier.metadata.get("class_names", []))
    if clf_depts != _CANONICAL_DEPTS_SET:
        errors.append(f"Classifier class_names {sorted(clf_depts)} != {sorted(_CANONICAL_DEPTS_SET)}.")

    drift_depts = set(bundle.drift_baseline.dept_priors.keys())
    if drift_depts != _CANONICAL_DEPTS_SET:
        errors.append(f"DriftBaseline dept_priors keys {sorted(drift_depts)} != {sorted(_CANONICAL_DEPTS_SET)}.")

    rule_depts = set(bundle.rule_engine.counts_by_department.keys()) if hasattr(bundle.rule_engine, "counts_by_department") else _CANONICAL_DEPTS_SET
    if not _CANONICAL_DEPTS_SET.issubset(rule_depts):
        errors.append(f"RuleEngine missing departments: {sorted(_CANONICAL_DEPTS_SET - rule_depts)}.")

    as_of = date.fromisoformat(str(bundle.sop_drafter.default_as_of_date)[:10])
    sop_counts: dict[str, int] = {d: 0 for d in IT_DEPARTMENTS}
    for sop in bundle.sop_drafter.sops:
        valid, _ = sop.is_governed_valid(as_of)
        if valid and sop.department in sop_counts:
            sop_counts[sop.department] += 1
    empty_depts = [d for d, cnt in sop_counts.items() if cnt < 1]
    if empty_depts:
        errors.append(f"SOP knowledge base has zero active governed SOPs for departments: {empty_depts}.")

    th = bundle.priority_thresholds
    if not (th.p1_min > th.p2_min > th.p3_min >= 0.0):
        errors.append(
            f"Priority thresholds violate strict ordering p1_min > p2_min > p3_min >= 0: "
            f"({th.p1_min}, {th.p2_min}, {th.p3_min})."
        )

    if errors:
        raise ValueError("Cross-artifact contract validation failed: " + " | ".join(errors))

    return _json_safe(
        {
            "passed": True,
            "embedding_dim": EMBEDDING_DIM,
            "n_clusters": int(bundle.clusterer.n_clusters),
            "active_sops_by_dept": sop_counts,
            "bundle_fingerprint_sha256": bundle.bundle_fingerprint_sha256,
        }
    )


class ComplaintPulseEngine:
    """Thread-safe, pre-warmed, offline CPU inference engine spanning Phases 2–5."""

    def __init__(
        self,
        *,
        models_dir: Path | str = DEFAULT_MODELS_DIR,
        manifest_path: Path | str = DEFAULT_MANIFEST_PATH,
        rules_path: Path | str = DEFAULT_RULES_PATH,
        priority_config_path: Path | str = DEFAULT_PRIORITY_CONFIG_PATH,
        sops_path: Path | str = DEFAULT_SOPS_PATH,
        config: EngineConfig | None = None,
        embedder: MiniLMEmbedder | None = None,
        prewarm: bool = True,
    ) -> None:
        self.config: EngineConfig = EngineConfig() if config is None else config
        self.models_dir: Path = Path(models_dir)
        self.manifest_path: Path = Path(manifest_path)
        self.rules_path: Path = Path(rules_path)
        self.priority_config_path: Path = Path(priority_config_path)
        self.sops_path: Path = Path(sops_path)

        self._boot_monotonic: float = time.monotonic()
        self._state_lock = threading.RLock()
        self._embed_semaphore = threading.BoundedSemaphore(self.config.max_concurrent_embed_calls)

        self.offline_mode_enforced: bool = False
        if self.config.enforce_offline_env:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            self.offline_mode_enforced = True

        self.embedder: MiniLMEmbedder = (
            embedder
            if embedder is not None
            else MiniLMEmbedder(
                model_name=EMBEDDING_MODEL_NAME,
                device="cpu",
                local_files_only=bool(self.config.enforce_offline_env),
            )
        )
        self.cache = EmbeddingLRUCache(maxsize=self.config.embedding_cache_maxsize)
        self.metrics = RollingEngineMetrics(window=self.config.rolling_metrics_window)

        self._reload_count: int = 0
        self._is_warmed_up: bool = False
        self._warmup_ms: float = 0.0
        self._contract_report: dict[str, Any] = {}
        self._bundle: _LoadedModelBundle = self._load_and_validate_bundle(override_paths=None)

        if prewarm:
            self._prewarm()

    def _resolve_artifact_paths(
        self,
        override_paths: Mapping[str, Path | str] | None = None,
    ) -> dict[str, Path]:
        base = {
            "gatekeeper": self.models_dir / "e1_gatekeeper.joblib",
            "classifier": self.models_dir / "e2_winner_classifier.joblib",
            "clusterer": self.models_dir / "e5_clusterer.joblib",
            "novelty_gate": self.models_dir / "e5_novelty_gate.json",
            "routing_config": self.models_dir / "e4_routing_config.json",
            "rules_config": self.rules_path,
            "priority_config_rules": self.priority_config_path,
            "sops_ledger": self.sops_path,
            "priority_scorer": self.models_dir / "e6_priority_scorer.joblib",
            "priority_thresholds": self.models_dir / "e6_priority_config.json",
            "drift_baseline": self.models_dir / "e6_drift_baseline.json",
        }
        if override_paths:
            for k, v in override_paths.items():
                if k in base:
                    base[k] = Path(v)
        return base

    def _verify_manifest(self, paths: Mapping[str, Path]) -> dict[str, str]:
        computed: dict[str, str] = {}
        for key, p in paths.items():
            if not p.exists():
                raise FileNotFoundError(f"Required artifact '{key}' not found: {p}")
            computed[key] = compute_file_sha256(p)

        if not self.config.verify_manifest_sha256:
            return computed
        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Artifact manifest not found: {self.manifest_path}")

        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        entries = manifest.get("artifacts", [])
        expected_by_resolved: dict[Path, str] = {}
        for ent in entries:
            rel_p = Path(str(ent["path"]))
            abs_p = (PROJECT_ROOT / rel_p).resolve() if not rel_p.is_absolute() else rel_p.resolve()
            expected_by_resolved[abs_p] = str(ent["sha256"]).lower()

        mismatches: list[str] = []
        for key, p in paths.items():
            rp = p.resolve()
            exp_sha = expected_by_resolved.get(rp)
            if exp_sha is not None and computed[key].lower() != exp_sha:
                mismatches.append(f"{key}:{p.name} (expected={exp_sha[:12]}, got={computed[key][:12]})")
        if mismatches:
            raise ValueError("Artifact manifest SHA-256 verification failed: " + "; ".join(mismatches))
        return computed

    def _load_and_validate_bundle(
        self,
        override_paths: Mapping[str, Path | str] | None,
        *,
        skip_manifest: bool = False,
    ) -> _LoadedModelBundle:
        paths = self._resolve_artifact_paths(override_paths)
        if skip_manifest:
            artifact_shas = {k: compute_file_sha256(p) for k, p in paths.items()}
        else:
            artifact_shas = self._verify_manifest(paths)

        gatekeeper = GatekeeperModel.load(paths["gatekeeper"], embedder=self.embedder)
        classifier = ITDepartmentClassifier.load(paths["classifier"], embedder=self.embedder)
        clusterer = SphericalKMeansClusterer.load(paths["clusterer"])
        novelty_gate = NoveltyGate.load_json(paths["novelty_gate"], centroids=clusterer.centroids_)
        routing_config = RoutingConfig.load_json(paths["routing_config"])
        rule_engine = RuleEngine(paths["rules_config"])
        router = CompositeRouter(
            classifier=classifier,
            clusterer=clusterer,
            rule_engine=rule_engine,
            config=routing_config,
        )
        priority_scorer = SemanticPriorityScorer.load(paths["priority_scorer"])
        priority_thresholds = PriorityThresholds.load_json(paths["priority_thresholds"])
        priority_engine = PriorityEngine(
            config_path=paths["priority_config_rules"],
            semantic_scorer=priority_scorer,
            thresholds_override=priority_thresholds,
        )
        sop_drafter = GroundedSOPDrafter(
            sops_path=paths["sops_ledger"],
            embedder=self.embedder,
        )
        # Pre-embed all SOPs once on CPU inside bounded semaphore
        with self._embed_semaphore:
            sop_drafter.get_sop_embeddings(self.embedder)

        drift_baseline = DriftBaseline.load_json(paths["drift_baseline"])

        fp = _compute_bundle_fingerprint(artifact_shas)
        bundle = _LoadedModelBundle(
            gatekeeper=gatekeeper,
            classifier=classifier,
            clusterer=clusterer,
            novelty_gate=novelty_gate,
            routing_config=routing_config,
            rule_engine=rule_engine,
            router=router,
            priority_scorer=priority_scorer,
            priority_thresholds=priority_thresholds,
            priority_engine=priority_engine,
            sop_drafter=sop_drafter,
            drift_baseline=drift_baseline,
            artifact_sha256s=artifact_shas,
            bundle_fingerprint_sha256=fp,
        )

        if self.config.verify_cross_artifact_contracts:
            self._contract_report = validate_bundle_contracts(bundle)
        else:
            self._contract_report = {"passed": True, "skipped": True, "bundle_fingerprint_sha256": fp}
        return bundle

    def _prewarm(self) -> None:
        t0 = time.perf_counter()
        self.process_one(
            subject="VPN tunnel disconnecting",
            body="Cisco AnyConnect VPN drops with DNS resolution timeout.",
            ticket_ref="WARMUP-PROBE",
            record_metrics=False,
        )
        self.cache.clear()
        self._warmup_ms = float((time.perf_counter() - t0) * 1000.0)
        self._is_warmed_up = True

    def _encode_under_semaphore(self, texts: Sequence[str], batch_size: int) -> np.ndarray:
        with self._embed_semaphore:
            return self.embedder.encode(list(texts), batch_size=int(batch_size))

    def _run_downstream_with_bundle(
        self,
        *,
        bundle: _LoadedModelBundle,
        ticket_ref: str,
        san: SanitizedInput,
        masked_subject: str,
        masked_body: str,
        pii_counts: dict[str, int],
        content_sha256: str,
        vec: np.ndarray,
        p_it: float,
        cache_hit: bool,
        coalesced_hit: bool,
        active_spike_level: str,
        as_of_date: str | date | None,
        t_san_ms: float,
        t_emb_ms: float,
        t_gk_ms: float,
        t_total_start: float,
        simulate_stage_fault: str | None = None,
    ) -> PipelineTicketResult:
        is_it = bool(p_it >= bundle.gatekeeper.threshold)
        if not is_it:
            tot_ms = (time.perf_counter() - t_total_start) * 1000.0
            return PipelineTicketResult(
                ticket_ref=ticket_ref,
                content_sha256=content_sha256,
                success=True,
                degraded=False,
                degraded_stages=(),
                error_code=None,
                masked_subject=masked_subject,
                masked_body=masked_body,
                pii_counts=pii_counts,
                was_truncated=san.was_truncated,
                stripped_blob_count=san.stripped_blob_count,
                stripped_tag_count=san.stripped_tag_count,
                stripped_bidi_count=san.stripped_bidi_count,
                cache_hit=cache_hit,
                coalesced_hit=coalesced_hit,
                is_it=False,
                gatekeeper_prob_it=float(p_it),
                gatekeeper_threshold=float(bundle.gatekeeper.threshold),
                gatekeeper_backend=str(bundle.gatekeeper.backend),
                department=None,
                routing_status="FILTERED_NON_IT",
                crs_scores=None,
                crs_margin=None,
                crs_entropy=None,
                cluster_id=None,
                max_centroid_sim=None,
                is_novel=None,
                rule_fired=None,
                routing_explanation=None,
                priority_level=None,
                priority_score=None,
                sla_target_minutes=None,
                hard_floor_applied=None,
                deescalation_active=None,
                priority_explanation=None,
                draft_outcome=None,
                db_approval_status=None,
                grounded_sop_id=None,
                grounded_sop_title=None,
                is_grounded=None,
                abstained=None,
                security_hold_applied=None,
                outage_override_applied=None,
                draft_subject=None,
                draft_body=None,
                draft_sha256=None,
                latency_ms=StageLatencyMs(
                    sanitize_and_mask=t_san_ms,
                    embed=t_emb_ms,
                    gatekeeper=t_gk_ms,
                    classify_cluster_route=0.0,
                    priority=0.0,
                    sop_draft=0.0,
                    total=tot_ms,
                ),
                bundle_fingerprint_sha256=bundle.bundle_fingerprint_sha256,
            )

        degraded_stages: list[str] = []

        # Stage 3+4: Classify + Cluster + Novelty + Composite Route
        t_rt0 = time.perf_counter()
        route_dec = bundle.router.route_vector(vec, masked_subject, masked_body)
        t_rt_ms = (time.perf_counter() - t_rt0) * 1000.0

        # Stage 5A: Priority & SLA Escalation (with circuit breaker)
        t_pr0 = time.perf_counter()
        try:
            if simulate_stage_fault == "priority":
                raise RuntimeError("Simulated priority stage fault")
            prio = bundle.priority_engine.score_email(
                masked_subject,
                masked_body,
                embedding=vec,
                routing_decision=route_dec,
                active_spike_level=active_spike_level,
                mode="HYBRID",
                apply_hard_floors=True,
            )
            prio_level = str(prio.priority_level)
            prio_score = float(prio.priority_score)
            sla_min = int(prio.sla_target_minutes)
            hard_floor = prio.hard_floor_applied
            deesc_active = bool(prio.deescalation_active)
            prio_expl = str(prio.explanation_text)
        except Exception:
            if not self.config.enable_graceful_stage_degradation:
                raise
            degraded_stages.append("priority")
            prio_level = "P3"
            prio_score = 33.33
            sla_min = int(bundle.priority_engine.sla_minutes.get("P3", 240))
            hard_floor = None
            deesc_active = False
            prio_expl = "DEGRADED_FALLBACK: Priority stage fault; defaulted to safe P3."
        t_pr_ms = (time.perf_counter() - t_pr0) * 1000.0

        # Stage 5B: Governed SOP Retrieval & Reply Drafting (with circuit breaker)
        t_sop0 = time.perf_counter()
        eff_date = self.config.default_as_of_date if as_of_date is None else as_of_date
        try:
            if simulate_stage_fault == "sop_draft":
                raise RuntimeError("Simulated SOP drafting stage fault")
            draft = bundle.sop_drafter.draft_reply(
                ticket_ref=ticket_ref,
                masked_subject=masked_subject,
                masked_body=masked_body,
                department=route_dec.routed_dept,
                routing_status=route_dec.routing_status,
                priority_level=prio_level,
                sla_target_minutes=sla_min,
                active_spike_level=active_spike_level,
                embedder=self.embedder,
                query_embedding=vec,
                as_of_date=eff_date,
            )
            draft_outcome = str(draft.draft_outcome)
            db_status = str(draft.db_approval_status)
            sop_id = draft.grounded_sop_id
            sop_title = draft.grounded_sop_title
            is_grounded = bool(draft.is_grounded)
            abstained = bool(draft.abstained)
            sec_hold = bool(draft.security_hold_applied)
            outage_ov = bool(draft.outage_override_applied)
            d_subj = str(draft.draft_subject)
            d_body = str(draft.draft_body)
            d_sha = str(draft.draft_sha256)
        except Exception:
            if not self.config.enable_graceful_stage_degradation:
                raise
            degraded_stages.append("sop_draft")
            draft_outcome = "ABSTAIN_NO_ACTIVE_SOP"
            db_status = "PENDING_APPROVAL"
            sop_id = None
            sop_title = None
            is_grounded = False
            abstained = True
            sec_hold = False
            outage_ov = False
            d_subj = f"Update on {ticket_ref}: Specialist Assigned"
            d_body = (
                f"Hello,\n\nWe have logged ticket {ticket_ref} ({route_dec.routed_dept} | Priority {prio_level} | "
                f"SLA {sla_min} min). Automated drafting was temporarily unavailable, so an IT specialist "
                f"will respond directly.\n\nRegards,\nNexora IT Service Desk"
            )
            d_sha = _compute_draft_sha256(d_subj, d_body)
        t_sop_ms = (time.perf_counter() - t_sop0) * 1000.0
        tot_ms = (time.perf_counter() - t_total_start) * 1000.0

        return PipelineTicketResult(
            ticket_ref=ticket_ref,
            content_sha256=content_sha256,
            success=True,
            degraded=bool(degraded_stages),
            degraded_stages=tuple(degraded_stages),
            error_code="STAGE_DEGRADED" if degraded_stages else None,
            masked_subject=masked_subject,
            masked_body=masked_body,
            pii_counts=pii_counts,
            was_truncated=san.was_truncated,
            stripped_blob_count=san.stripped_blob_count,
            stripped_tag_count=san.stripped_tag_count,
            stripped_bidi_count=san.stripped_bidi_count,
            cache_hit=cache_hit,
            coalesced_hit=coalesced_hit,
            is_it=True,
            gatekeeper_prob_it=float(p_it),
            gatekeeper_threshold=float(bundle.gatekeeper.threshold),
            gatekeeper_backend=str(bundle.gatekeeper.backend),
            department=str(route_dec.routed_dept),
            routing_status=str(route_dec.routing_status),
            crs_scores={k: float(v) for k, v in route_dec.crs_scores.items()},
            crs_margin=float(route_dec.margin),
            crs_entropy=float(route_dec.crs_entropy),
            cluster_id=route_dec.assigned_cluster_index,
            max_centroid_sim=float(route_dec.max_centroid_sim),
            is_novel=bool(route_dec.is_novel),
            rule_fired=bool(len(route_dec.matched_rule_ids) > 0),
            routing_explanation=str(route_dec.explanation_text),
            priority_level=prio_level,
            priority_score=prio_score,
            sla_target_minutes=sla_min,
            hard_floor_applied=hard_floor,
            deescalation_active=deesc_active,
            priority_explanation=prio_expl,
            draft_outcome=draft_outcome,
            db_approval_status=db_status,
            grounded_sop_id=sop_id,
            grounded_sop_title=sop_title,
            is_grounded=is_grounded,
            abstained=abstained,
            security_hold_applied=sec_hold,
            outage_override_applied=outage_ov,
            draft_subject=d_subj,
            draft_body=d_body,
            draft_sha256=d_sha,
            latency_ms=StageLatencyMs(
                sanitize_and_mask=t_san_ms,
                embed=t_emb_ms,
                gatekeeper=t_gk_ms,
                classify_cluster_route=t_rt_ms,
                priority=t_pr_ms,
                sop_draft=t_sop_ms,
                total=tot_ms,
            ),
            bundle_fingerprint_sha256=bundle.bundle_fingerprint_sha256,
        )

    def _prepare_one(
        self,
        subject: Any,
        body: Any,
        sender: Any,
    ) -> tuple[SanitizedInput, str, str, dict[str, int], str, str, str]:
        san = sanitize_raw_email_payload(subject, body, sender=sender, config=self.config)
        clean_s, clean_b = clean_subject_and_body(san.subject, san.body)
        masked_s, masked_b, _, pii_counts = mask_email(clean_s, clean_b)
        formatted = format_email_for_embedding(masked_s, masked_b)
        content_sha = _compute_masked_content_sha256(masked_s, masked_b)
        cache_key = self.cache.key_for_masked_text(formatted)
        return san, masked_s, masked_b, dict(pii_counts), content_sha, formatted, cache_key

    def process_one(
        self,
        subject: Any,
        body: Any,
        *,
        sender: Any = None,
        ticket_ref: str = "TKT-AUTO",
        active_spike_level: str = "NONE",
        as_of_date: str | date | None = None,
        record_metrics: bool = True,
        simulate_stage_fault: str | None = None,
    ) -> PipelineTicketResult:
        """Process a single email through hardened sanitize->mask->embed->gatekeeper->route->priority->SOP."""
        t_start = time.perf_counter()
        with self._state_lock:
            bundle = self._bundle

        t_s0 = time.perf_counter()
        san, masked_s, masked_b, pii_counts, content_sha, formatted, cache_key = self._prepare_one(
            subject, body, sender
        )
        t_san_ms = (time.perf_counter() - t_s0) * 1000.0

        t_e0 = time.perf_counter()
        vec, cache_hit, coalesced_hit = self.cache.get_or_compute_single_flight(
            cache_key,
            lambda: self._encode_under_semaphore([formatted], batch_size=1)[0],
            timeout=self.config.single_flight_wait_timeout_sec,
        )
        t_emb_ms = (time.perf_counter() - t_e0) * 1000.0

        t_g0 = time.perf_counter()
        _, p_it = bundle.gatekeeper.predict_one(masked_s, masked_b, embedding=vec)
        t_gk_ms = (time.perf_counter() - t_g0) * 1000.0

        result = self._run_downstream_with_bundle(
            bundle=bundle,
            ticket_ref=str(ticket_ref),
            san=san,
            masked_subject=masked_s,
            masked_body=masked_b,
            pii_counts=pii_counts,
            content_sha256=content_sha,
            vec=vec,
            p_it=float(p_it),
            cache_hit=cache_hit,
            coalesced_hit=coalesced_hit,
            active_spike_level=active_spike_level,
            as_of_date=as_of_date,
            t_san_ms=t_san_ms,
            t_emb_ms=t_emb_ms,
            t_gk_ms=t_gk_ms,
            t_total_start=t_start,
            simulate_stage_fault=simulate_stage_fault,
        )
        if record_metrics:
            self.metrics.record(result)
        return result

    def process_batch(
        self,
        items: Sequence[Mapping[str, Any]],
        *,
        active_spike_level: str = "NONE",
        as_of_date: str | date | None = None,
        record_metrics: bool = True,
    ) -> list[PipelineTicketResult]:
        """Micro-batched inference deduplicating unique cache misses while preserving exact order."""
        if not items:
            return []
        t_batch_start = time.perf_counter()
        with self._state_lock:
            bundle = self._bundle
        if record_metrics:
            self.metrics.record_batch_call()

        n = len(items)
        t_s0 = time.perf_counter()
        prepped = [
            self._prepare_one(it.get("subject"), it.get("body"), it.get("sender"))
            for it in items
        ]
        per_san_ms = ((time.perf_counter() - t_s0) * 1000.0) / float(n)

        keys = [p[6] for p in prepped]
        hits_map, miss_keys = self.cache.get_many(keys)
        cache_hit_flags = [k in hits_map for k in keys]

        # Deduplicate unique missing keys inside this batch (burst dedup!)
        unique_miss_texts: dict[str, str] = {}
        for p in prepped:
            ck = p[6]
            if ck not in hits_map and ck not in unique_miss_texts:
                unique_miss_texts[ck] = p[5]

        t_e0 = time.perf_counter()
        computed_map: dict[str, np.ndarray] = {}
        if unique_miss_texts:
            ordered_miss_keys = list(unique_miss_texts.keys())
            ordered_miss_texts = [unique_miss_texts[k] for k in ordered_miss_keys]
            embs = self._encode_under_semaphore(ordered_miss_texts, batch_size=self.config.micro_batch_size)
            pairs: list[tuple[str, np.ndarray]] = []
            for idx, ck in enumerate(ordered_miss_keys):
                frozen = self.cache._freeze_unit_vec(embs[idx])
                pairs.append((ck, frozen))
                computed_map[ck] = frozen
            self.cache.put_many(pairs)
        per_emb_ms = ((time.perf_counter() - t_e0) * 1000.0) / float(n)

        vecs = np.stack(
            [hits_map[k] if k in hits_map else computed_map[k] for k in keys],
            axis=0,
        ).astype(EMBEDDING_DTYPE)
        formatted_all = [p[5] for p in prepped]

        t_g0 = time.perf_counter()
        if bundle.gatekeeper.backend == "minilm":
            probs_it = bundle.gatekeeper.predict_proba_it(texts=None, X_emb=vecs)
        else:
            probs_it = bundle.gatekeeper.predict_proba_it(texts=formatted_all, X_emb=vecs)
        per_gk_ms = ((time.perf_counter() - t_g0) * 1000.0) / float(n)

        results: list[PipelineTicketResult] = []
        for idx, it in enumerate(items):
            san, masked_s, masked_b, pii_counts, content_sha, _, _ = prepped[idx]
            ref = str(it.get("ticket_ref", f"TKT-B{idx:04d}"))
            item_spike = str(it.get("active_spike_level", active_spike_level))
            item_date = it.get("as_of_date", as_of_date)
            res = self._run_downstream_with_bundle(
                bundle=bundle,
                ticket_ref=ref,
                san=san,
                masked_subject=masked_s,
                masked_body=masked_b,
                pii_counts=pii_counts,
                content_sha256=content_sha,
                vec=vecs[idx],
                p_it=float(probs_it[idx]),
                cache_hit=cache_hit_flags[idx],
                coalesced_hit=False,
                active_spike_level=item_spike,
                as_of_date=item_date,
                t_san_ms=per_san_ms,
                t_emb_ms=per_emb_ms,
                t_gk_ms=per_gk_ms,
                t_total_start=time.perf_counter(),
            )
            amort_tot = res.latency_ms.sanitize_and_mask + res.latency_ms.embed + res.latency_ms.gatekeeper + res.latency_ms.classify_cluster_route + res.latency_ms.priority + res.latency_ms.sop_draft
            res = PipelineTicketResult(
                **{
                    **res.__dict__,
                    "latency_ms": StageLatencyMs(
                        sanitize_and_mask=res.latency_ms.sanitize_and_mask,
                        embed=res.latency_ms.embed,
                        gatekeeper=res.latency_ms.gatekeeper,
                        classify_cluster_route=res.latency_ms.classify_cluster_route,
                        priority=res.latency_ms.priority,
                        sop_draft=res.latency_ms.sop_draft,
                        total=amort_tot,
                    ),
                }
            )
            results.append(res)
            if record_metrics:
                self.metrics.record(res)
        return results

    def reload_artifacts(
        self,
        updated_paths: Mapping[str, Path | str] | None = None,
        *,
        skip_manifest: bool = False,
    ) -> dict[str, Any]:
        """Off-lock load + contract validation + smoke check + atomic swap of live model bundle."""
        new_bundle = self._load_and_validate_bundle(
            override_paths=updated_paths,
            skip_manifest=skip_manifest,
        )
        # Smoke check new bundle before taking state lock
        smoke_vec = self._encode_under_semaphore(["VPN disconnects with DNS timeout"], batch_size=1)[0]
        _ = new_bundle.gatekeeper.predict_one("VPN disconnects", "DNS timeout", embedding=smoke_vec)
        _ = new_bundle.router.route_vector(smoke_vec, "VPN disconnects", "DNS timeout")

        with self._state_lock:
            self._bundle = new_bundle
            self._reload_count += 1
            count = self._reload_count

        return _json_safe(
            {
                "reloaded": True,
                "reload_count": count,
                "bundle_fingerprint_sha256": new_bundle.bundle_fingerprint_sha256,
                "artifact_sha256s": dict(new_bundle.artifact_sha256s),
            }
        )

    def reload_from_registry(
        self,
        registry: ModelRegistry,
        *,
        bundle_map: Mapping[str, Sequence[str]] | None = None,
    ) -> dict[str, Any]:
        """Resolve active artifact paths from tamper-evident ModelRegistry and hot-reload atomically."""
        integ = registry.verify_registry_integrity()
        if not integ.get("integrity_ok"):
            raise ValueError(f"Registry integrity check failed: {integ.get('errors')}")

        mapping = (
            {
                "gatekeeper_bundle": ("gatekeeper",),
                "priority_bundle": ("scorer", "config"),
            }
            if bundle_map is None
            else bundle_map
        )
        key_remap = {
            "gatekeeper": "gatekeeper",
            "scorer": "priority_scorer",
            "config": "priority_thresholds",
            "classifier": "classifier",
            "clusterer": "clusterer",
            "novelty_gate": "novelty_gate",
        }
        updated: dict[str, Path] = {}
        for b_name, expected_keys in mapping.items():
            active = registry.get_active_bundle(b_name)
            if active is None:
                continue
            for art in active.artifacts:
                if art.artifact_key in expected_keys and art.artifact_key in key_remap:
                    lp = Path(art.live_rel_path)
                    abs_lp = lp if lp.is_absolute() else (registry.project_root / lp)
                    updated[key_remap[art.artifact_key]] = abs_lp
        return self.reload_artifacts(updated_paths=updated or None, skip_manifest=True)

    def get_metrics_snapshot(self) -> dict[str, Any]:
        return self.metrics.snapshot()

    def get_health_report(self) -> dict[str, Any]:
        with self._state_lock:
            bundle = self._bundle
            rc = self._reload_count
            contract = dict(self._contract_report)
        return _json_safe(
            {
                "status": "READY" if self._is_warmed_up else "LOADED_COLD",
                "engine_version": self.config.engine_version,
                "embedding_model": EMBEDDING_MODEL_NAME,
                "is_warmed_up": self._is_warmed_up,
                "warmup_ms": round(self._warmup_ms, 3),
                "offline_mode_enforced": self.offline_mode_enforced,
                "reload_count": rc,
                "bundle_fingerprint_sha256": bundle.bundle_fingerprint_sha256,
                "artifact_count": len(bundle.artifact_sha256s),
                "artifact_sha256s": dict(bundle.artifact_sha256s),
                "contracts": contract,
                "cache_stats": self.cache.stats(),
                "metrics": self.metrics.snapshot(),
                "uptime_seconds": round(time.monotonic() - self._boot_monotonic, 3),
            }
        )
