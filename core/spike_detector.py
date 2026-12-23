"""Causal 3-signal AIOps spike and outage detection engine with multi-guard hysteresis."""

from __future__ import annotations

import json
import logging
import math
import numbers
import os
import sqlite3
import tempfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm, poisson

logger = logging.getLogger(__name__)

SPIKE_LEVEL_NONE: str = "NONE"
SPIKE_LEVEL_WATCH: str = "WATCH"
SPIKE_LEVEL_SPIKE: str = "SPIKE"
SPIKE_LEVEL_CRITICAL: str = "CRITICAL_OUTAGE"

SPIKE_SEVERITY_ORDER: dict[str, int] = {
    SPIKE_LEVEL_NONE: 0,
    SPIKE_LEVEL_WATCH: 1,
    SPIKE_LEVEL_SPIKE: 2,
    SPIKE_LEVEL_CRITICAL: 3,
}
VALID_SPIKE_SEVERITIES: frozenset[str] = frozenset(SPIKE_SEVERITY_ORDER.keys())

VALID_SUPPRESSION_REASONS: frozenset[str] = frozenset(
    {
        "INSUFFICIENT_HISTORY",
        "NON_POSITIVE_SURGE",
        "BELOW_VOLUME_FLOOR",
        "SINGLE_SENDER_FLOOD_SUPPRESSED",
        "DUPLICATE_CRON_STORM_SUPPRESSED",
        "COOLDOWN_SUPPRESSED",
    }
)
VALID_INCIDENT_STATES: frozenset[str] = frozenset(
    {"IDLE", "OPEN", "ESCALATED", "ACTIVE_COOLDOWN", "RESOLVED"}
)

_SIGNAL_TIEBREAK_PRIORITY: dict[str, int] = {"Z_MAD": 3, "Z_POISSON": 2, "Z_STD": 1, "NONE": 0}
_MAD_CONSISTENCY_CONSTANT: float = 1.4826
_P_VALUE_FLOOR: float = 1e-15
_Z_POISSON_CLIP: tuple[float, float] = (-10.0, 12.0)


def _json_safe(value: Any) -> Any:
    """Recursively convert numpy scalars and NaN/inf floats into pure JSON-safe values."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    if value is None or isinstance(value, str):
        return value
    return str(value)


def _require_real_float(
    value: Any,
    name: str,
    *,
    min_inclusive: float | None = None,
    min_exclusive: float | None = None,
    max_inclusive: float | None = None,
    max_exclusive: float | None = None,
) -> float:
    """Validate finite non-boolean real scalar parameter."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"Parameter '{name}' must be a real number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"Parameter '{name}' must be finite, got {value!r}")
    if min_inclusive is not None and not (fval >= min_inclusive):
        raise ValueError(f"Parameter '{name}' must be >= {min_inclusive}, got {fval!r}")
    if min_exclusive is not None and not (fval > min_exclusive):
        raise ValueError(f"Parameter '{name}' must be > {min_exclusive}, got {fval!r}")
    if max_inclusive is not None and not (fval <= max_inclusive):
        raise ValueError(f"Parameter '{name}' must be <= {max_inclusive}, got {fval!r}")
    if max_exclusive is not None and not (fval < max_exclusive):
        raise ValueError(f"Parameter '{name}' must be < {max_exclusive}, got {fval!r}")
    return fval


def _require_int(
    value: Any,
    name: str,
    *,
    min_inclusive: int | None = None,
    max_inclusive: int | None = None,
) -> int:
    """Validate non-boolean integer scalar parameter."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"Parameter '{name}' must be an integer, got {value!r}")
    ival = int(value)
    if min_inclusive is not None and ival < min_inclusive:
        raise ValueError(f"Parameter '{name}' must be >= {min_inclusive}, got {ival!r}")
    if max_inclusive is not None and ival > max_inclusive:
        raise ValueError(f"Parameter '{name}' must be <= {max_inclusive}, got {ival!r}")
    return ival


def _parse_utc_datetime(ts: str | datetime) -> datetime:
    """Parse ISO-8601, SQLite UTC string, hour bucket string, or datetime into UTC datetime."""
    if isinstance(ts, datetime):
        dt = ts
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    if not isinstance(ts, str):
        raise ValueError(f"Timestamp must be str or datetime, got {type(ts).__name__}")
    raw = ts.strip()
    if not raw:
        raise ValueError("Timestamp string cannot be empty.")

    if raw.endswith("Z") or raw.endswith("z"):
        iso_candidate = raw[:-1] + "+00:00"
    else:
        iso_candidate = raw

    # Support compact hourly bucket format "YYYY-MM-DDTHH" from intake_worker.py
    if len(raw) == 13 and raw[10] == "T":
        try:
            dt = datetime.strptime(raw, "%Y-%m-%dT%H")
            return dt.replace(tzinfo=timezone.utc)
        except ValueError as exc:
            raise ValueError(f"Unparseable hourly bucket timestamp: {ts!r}") from exc

    try:
        dt = datetime.fromisoformat(iso_candidate)
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        pass

    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M:%S.%f"):
        try:
            return datetime.strptime(raw, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue

    raise ValueError(f"Unparseable timestamp: {ts!r}")


def normalize_utc_hour_bucket(ts: str | datetime) -> str:
    """Convert timestamp into canonical UTC ISO-8601 hour string YYYY-MM-DDTHH:00:00Z."""
    dt = _parse_utc_datetime(ts)
    return dt.replace(minute=0, second=0, microsecond=0).strftime("%Y-%m-%dT%H:00:00Z")


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    """Atomically persist pure JSON UTF-8 dictionary via temp file + os.replace."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_json_safe(dict(payload)), indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".spike_", suffix=".tmp", dir=str(out_path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, out_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return out_path


@dataclass(frozen=True)
class SpikeConfig:
    """Validated configuration for the causal 3-signal AIOps spike detector."""

    window_hours: int = 24
    min_history_buckets: int = 6
    std_floor: float = 0.50
    mad_floor: float = 0.50
    ewma_alpha: float = 0.25
    poisson_lambda_floor: float = 0.50
    z_watch: float = 2.0
    z_spike: float = 3.0
    z_critical: float = 4.5
    z_resolve: float = 1.2
    resolve_consecutive_buckets: int = 2
    min_ticket_count: int = 3
    min_unique_senders: int = 3
    critical_min_unique_senders: int = 5
    enable_cron_storm_guard: bool = True
    cron_storm_min_count: int = 4
    cron_storm_max_unique_ratio: float = 0.25
    cooldown_hours: int = 2
    enable_poisson_signal: bool = True
    config_version: str = "spike_v1"

    def __post_init__(self) -> None:
        wh = _require_int(self.window_hours, "window_hours", min_inclusive=6)
        mh = _require_int(self.min_history_buckets, "min_history_buckets", min_inclusive=3, max_inclusive=wh)
        sf = _require_real_float(self.std_floor, "std_floor", min_exclusive=0.0)
        mf = _require_real_float(self.mad_floor, "mad_floor", min_exclusive=0.0)
        ea = _require_real_float(self.ewma_alpha, "ewma_alpha", min_exclusive=0.0, max_exclusive=1.0)
        pf = _require_real_float(self.poisson_lambda_floor, "poisson_lambda_floor", min_exclusive=0.0)
        zr = _require_real_float(self.z_resolve, "z_resolve", min_inclusive=0.0)
        zw = _require_real_float(self.z_watch, "z_watch", min_exclusive=0.0)
        zs = _require_real_float(self.z_spike, "z_spike", min_exclusive=0.0)
        zc = _require_real_float(self.z_critical, "z_critical", min_exclusive=0.0)
        if not (0.0 <= zr < zw < zs < zc):
            raise ValueError(
                f"Thresholds must satisfy 0 <= z_resolve < z_watch < z_spike < z_critical, "
                f"got ({zr}, {zw}, {zs}, {zc})."
            )
        rcb = _require_int(self.resolve_consecutive_buckets, "resolve_consecutive_buckets", min_inclusive=1)
        mtc = _require_int(self.min_ticket_count, "min_ticket_count", min_inclusive=2)
        mus = _require_int(self.min_unique_senders, "min_unique_senders", min_inclusive=1)
        cmus = _require_int(self.critical_min_unique_senders, "critical_min_unique_senders", min_inclusive=mus)
        csmc = _require_int(self.cron_storm_min_count, "cron_storm_min_count", min_inclusive=2)
        csmr = _require_real_float(
            self.cron_storm_max_unique_ratio, "cron_storm_max_unique_ratio", min_exclusive=0.0, max_inclusive=1.0
        )
        cdh = _require_int(self.cooldown_hours, "cooldown_hours", min_inclusive=0)
        if not isinstance(self.enable_cron_storm_guard, bool):
            raise ValueError("enable_cron_storm_guard must be a bool.")
        if not isinstance(self.enable_poisson_signal, bool):
            raise ValueError("enable_poisson_signal must be a bool.")
        if not isinstance(self.config_version, str) or self.config_version.strip() == "":
            raise ValueError("config_version must be a non-empty string.")

        object.__setattr__(self, "window_hours", wh)
        object.__setattr__(self, "min_history_buckets", mh)
        object.__setattr__(self, "std_floor", sf)
        object.__setattr__(self, "mad_floor", mf)
        object.__setattr__(self, "ewma_alpha", ea)
        object.__setattr__(self, "poisson_lambda_floor", pf)
        object.__setattr__(self, "z_resolve", zr)
        object.__setattr__(self, "z_watch", zw)
        object.__setattr__(self, "z_spike", zs)
        object.__setattr__(self, "z_critical", zc)
        object.__setattr__(self, "resolve_consecutive_buckets", rcb)
        object.__setattr__(self, "min_ticket_count", mtc)
        object.__setattr__(self, "min_unique_senders", mus)
        object.__setattr__(self, "critical_min_unique_senders", cmus)
        object.__setattr__(self, "cron_storm_min_count", csmc)
        object.__setattr__(self, "cron_storm_max_unique_ratio", csmr)
        object.__setattr__(self, "cooldown_hours", cdh)
        object.__setattr__(self, "config_version", self.config_version.strip())

    def to_dict(self) -> dict[str, Any]:
        """Serialize SpikeConfig to pure JSON-safe native Python dict."""
        return {
            "window_hours": int(self.window_hours),
            "min_history_buckets": int(self.min_history_buckets),
            "std_floor": float(self.std_floor),
            "mad_floor": float(self.mad_floor),
            "ewma_alpha": float(self.ewma_alpha),
            "poisson_lambda_floor": float(self.poisson_lambda_floor),
            "z_watch": float(self.z_watch),
            "z_spike": float(self.z_spike),
            "z_critical": float(self.z_critical),
            "z_resolve": float(self.z_resolve),
            "resolve_consecutive_buckets": int(self.resolve_consecutive_buckets),
            "min_ticket_count": int(self.min_ticket_count),
            "min_unique_senders": int(self.min_unique_senders),
            "critical_min_unique_senders": int(self.critical_min_unique_senders),
            "enable_cron_storm_guard": bool(self.enable_cron_storm_guard),
            "cron_storm_min_count": int(self.cron_storm_min_count),
            "cron_storm_max_unique_ratio": float(self.cron_storm_max_unique_ratio),
            "cooldown_hours": int(self.cooldown_hours),
            "enable_poisson_signal": bool(self.enable_poisson_signal),
            "config_version": str(self.config_version),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SpikeConfig:
        """Construct and validate SpikeConfig from mapping."""
        if not isinstance(data, Mapping):
            raise ValueError("SpikeConfig payload must be a mapping.")
        return cls(**dict(data))

    def save_json(self, path: Path | str) -> Path:
        """Atomically persist SpikeConfig to JSON."""
        return _atomic_write_json(Path(path), self.to_dict())

    @classmethod
    def load_json(cls, path: Path | str) -> SpikeConfig:
        """Load and validate SpikeConfig from JSON."""
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class BucketObservation:
    """Single UTC hourly ticket observation for a cluster or GLOBAL roll-up."""

    bucket_utc: str
    ticket_count: int
    unique_senders: int
    unique_content_hashes: int | None = None
    cluster_id: int | None = None
    sample_ticket_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        norm_bucket = normalize_utc_hour_bucket(self.bucket_utc)
        tc = _require_int(self.ticket_count, "ticket_count", min_inclusive=0)
        us = _require_int(self.unique_senders, "unique_senders", min_inclusive=0)
        if tc > 0 and us > tc:
            raise ValueError(f"unique_senders ({us}) cannot exceed ticket_count ({tc}).")
        uch: int | None = None
        if self.unique_content_hashes is not None:
            uch = _require_int(self.unique_content_hashes, "unique_content_hashes", min_inclusive=0)
        cid: int | None = None
        if self.cluster_id is not None:
            cid = _require_int(self.cluster_id, "cluster_id", min_inclusive=1)
        object.__setattr__(self, "bucket_utc", norm_bucket)
        object.__setattr__(self, "ticket_count", tc)
        object.__setattr__(self, "unique_senders", us)
        object.__setattr__(self, "unique_content_hashes", uch)
        object.__setattr__(self, "cluster_id", cid)
        object.__setattr__(self, "sample_ticket_ids", tuple(str(x) for x in self.sample_ticket_ids))


@dataclass(frozen=True)
class SpikeAlert:
    """Immutable causal 3-signal spike evaluation output mapped to SQLite spike_alerts."""

    cluster_id: int | None
    scope: str
    bucket_utc: str
    current_count: int
    unique_senders: int
    unique_content_hashes: int | None
    history_len: int
    baseline_mean: float
    baseline_std: float
    baseline_median: float
    baseline_mad: float
    baseline_ewma_lambda: float
    z_std: float
    z_mad: float
    poisson_p_value: float
    z_poisson: float
    effective_z: float
    dominant_signal: str
    raw_severity: str
    severity: str
    is_alert: bool
    incident_state: str
    suppression_reason: str | None
    explanation_text: str
    config_version: str
    window_hours: int = 24

    def to_dict(self) -> dict[str, Any]:
        """Serialize SpikeAlert into strictly native JSON-safe Python values."""
        return _json_safe(
            {
                "cluster_id": int(self.cluster_id) if self.cluster_id is not None else None,
                "scope": str(self.scope),
                "bucket_utc": str(self.bucket_utc),
                "current_count": int(self.current_count),
                "unique_senders": int(self.unique_senders),
                "unique_content_hashes": int(self.unique_content_hashes) if self.unique_content_hashes is not None else None,
                "history_len": int(self.history_len),
                "baseline_mean": float(self.baseline_mean),
                "baseline_std": float(self.baseline_std),
                "baseline_median": float(self.baseline_median),
                "baseline_mad": float(self.baseline_mad),
                "baseline_ewma_lambda": float(self.baseline_ewma_lambda),
                "z_std": float(self.z_std),
                "z_mad": float(self.z_mad),
                "poisson_p_value": float(self.poisson_p_value),
                "z_poisson": float(self.z_poisson),
                "effective_z": float(self.effective_z),
                "dominant_signal": str(self.dominant_signal),
                "raw_severity": str(self.raw_severity),
                "severity": str(self.severity),
                "is_alert": bool(self.is_alert),
                "incident_state": str(self.incident_state),
                "suppression_reason": str(self.suppression_reason) if self.suppression_reason is not None else None,
                "explanation_text": str(self.explanation_text),
                "config_version": str(self.config_version),
                "window_hours": int(self.window_hours),
            }
        )

    def to_explanation_json(self) -> str:
        """Return deterministic canonical JSON explanation."""
        return json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False)

    def to_db_fields(self) -> dict[str, Any]:
        """Map directly onto schema.sql spike_alerts table columns."""
        end_dt = _parse_utc_datetime(self.bucket_utc)
        start_dt = end_dt - timedelta(hours=max(1, int(self.window_hours)))
        db_status = "RESOLVED" if self.incident_state == "RESOLVED" else "OPEN"
        return {
            "cluster_id": int(self.cluster_id) if self.cluster_id is not None else None,
            "window_start": start_dt.strftime("%Y-%m-%dT%H:00:00Z"),
            "window_end": self.bucket_utc,
            "unique_sender_count": int(self.unique_senders),
            "raw_email_count": int(self.current_count),
            "baseline_mean": round(float(self.baseline_mean), 6),
            "baseline_std": round(float(self.baseline_std), 6),
            "z_score": round(float(self.effective_z), 6),
            "status": db_status,
        }


def compute_causal_ewma_rate(
    history_counts: Sequence[float],
    alpha: float = 0.25,
    lambda_floor: float = 0.50,
) -> float:
    """Compute robustly initialized causal EWMA expected hourly arrival rate."""
    ea = _require_real_float(alpha, "alpha", min_exclusive=0.0, max_exclusive=1.0)
    lf = _require_real_float(lambda_floor, "lambda_floor", min_exclusive=0.0)
    arr = np.asarray(history_counts, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("history_counts cannot be empty for EWMA rate computation.")
    if not bool(np.all(np.isfinite(arr))) or bool(np.any(arr < 0.0)):
        raise ValueError("history_counts must contain finite non-negative numbers.")
    rate = float(np.median(arr))
    for x in arr.tolist():
        rate = (ea * x) + ((1.0 - ea) * rate)
    return float(max(rate, lf))


def compute_poisson_upper_tail_z(current_count: int, lambda_hat: float) -> tuple[float, float]:
    """Compute exact Poisson upper-tail p-value P(X >= k | lambda) and Gaussian-equivalent Z."""
    lam = _require_real_float(lambda_hat, "lambda_hat", min_exclusive=0.0)
    k = _require_int(current_count, "current_count")
    if k <= 0:
        return 1.0, _Z_POISSON_CLIP[0]
    p_raw = float(poisson.sf(k - 1, lam))
    p_val = float(np.clip(p_raw, _P_VALUE_FLOOR, 1.0))
    z_raw = float(norm.isf(p_val))
    z_pois = float(np.clip(z_raw, _Z_POISSON_CLIP[0], _Z_POISSON_CLIP[1]))
    return p_val, z_pois


def compute_three_signal_scores(
    history_counts: Sequence[float],
    current_count: int,
    config: SpikeConfig,
) -> dict[str, Any]:
    """Compute classical Z-score, robust MAD Z-score, and exact Poisson EWMA surprisal."""
    k = _require_int(current_count, "current_count", min_inclusive=0)
    full_h = np.asarray(history_counts, dtype=np.float64)
    if full_h.size > 0 and (not bool(np.all(np.isfinite(full_h))) or bool(np.any(full_h < 0.0))):
        raise ValueError("history_counts must contain finite non-negative values.")
    h = full_h[-config.window_hours:] if full_h.size > config.window_hours else full_h
    if h.size == 0:
        return {
            "history_len": 0,
            "baseline_mean": 0.0,
            "baseline_std": 0.0,
            "baseline_median": 0.0,
            "baseline_mad": 0.0,
            "baseline_ewma_lambda": float(config.poisson_lambda_floor),
            "z_std": 0.0,
            "z_mad": 0.0,
            "poisson_p_value": 1.0,
            "z_poisson": _Z_POISSON_CLIP[0] if k == 0 else 0.0,
            "effective_z": 0.0,
            "dominant_signal": "NONE",
        }

    mean_h = float(np.mean(h))
    std_h = float(np.std(h, ddof=0))
    z_std = float((k - mean_h) / max(std_h, config.std_floor))

    med_h = float(np.median(h))
    mad_h = float(np.median(np.abs(h - med_h)))
    robust_scale = max(_MAD_CONSISTENCY_CONSTANT * mad_h, config.mad_floor)
    z_mad = float((k - med_h) / robust_scale)

    ewma_lam = compute_causal_ewma_rate(
        h.tolist(), alpha=config.ewma_alpha, lambda_floor=config.poisson_lambda_floor
    )
    p_pois, z_pois = compute_poisson_upper_tail_z(k, ewma_lam)

    candidates: list[tuple[str, float]] = []
    if k > mean_h:
        candidates.append(("Z_STD", z_std))
    if k > med_h:
        candidates.append(("Z_MAD", z_mad))
    if config.enable_poisson_signal and k > ewma_lam:
        candidates.append(("Z_POISSON", z_pois))

    if not candidates:
        effective_z = 0.0
        dominant_signal = "NONE"
    else:
        win_sig, win_z = max(
            candidates,
            key=lambda kv: (round(float(kv[1]), 12), _SIGNAL_TIEBREAK_PRIORITY[kv[0]]),
        )
        effective_z = float(max(0.0, win_z))
        dominant_signal = win_sig if effective_z > 0.0 else "NONE"

    return {
        "history_len": int(h.size),
        "baseline_mean": mean_h,
        "baseline_std": std_h,
        "baseline_median": med_h,
        "baseline_mad": mad_h,
        "baseline_ewma_lambda": ewma_lam,
        "z_std": z_std,
        "z_mad": z_mad,
        "poisson_p_value": p_pois,
        "z_poisson": z_pois,
        "effective_z": effective_z,
        "dominant_signal": dominant_signal,
    }


class SpikeDetector:
    """Causal 3-signal AIOps spike detector with spam, cron-storm, cooldown, and hysteresis guards."""

    def __init__(self, config: SpikeConfig | None = None) -> None:
        self.config: SpikeConfig = SpikeConfig() if config is None else config

    def _raw_severity(self, effective_z: float, current_count: int, unique_senders: int) -> str:
        cfg = self.config
        if effective_z >= cfg.z_critical:
            return SPIKE_LEVEL_CRITICAL
        if (
            current_count >= 2 * cfg.min_ticket_count
            and effective_z >= cfg.z_spike
            and unique_senders >= cfg.critical_min_unique_senders
        ):
            return SPIKE_LEVEL_CRITICAL
        if effective_z >= cfg.z_spike:
            return SPIKE_LEVEL_SPIKE
        if effective_z >= cfg.z_watch:
            return SPIKE_LEVEL_WATCH
        return SPIKE_LEVEL_NONE

    def evaluate_bucket(
        self,
        cluster_id: int | None,
        bucket_utc: str | datetime,
        history_counts: Sequence[int | float],
        current_count: int,
        unique_senders: int,
        unique_content_hashes: int | None = None,
        last_alert_bucket_utc: str | datetime | None = None,
        last_alert_severity: str | None = None,
        sample_ticket_ids: Sequence[str] = (),
    ) -> SpikeAlert:
        """Evaluate one UTC hour bucket strictly against prior causal history."""
        cfg = self.config
        norm_bucket = normalize_utc_hour_bucket(bucket_utc)
        k = _require_int(current_count, "current_count", min_inclusive=0)
        us = _require_int(unique_senders, "unique_senders", min_inclusive=0)
        uch = None if unique_content_hashes is None else _require_int(unique_content_hashes, "unique_content_hashes", min_inclusive=0)
        cid = None if cluster_id is None else _require_int(cluster_id, "cluster_id", min_inclusive=1)
        scope = "CLUSTER" if cid is not None else "GLOBAL"
        scope_label = f"cluster {cid}" if cid is not None else "global IT queue"

        scores = compute_three_signal_scores(history_counts, k, cfg)
        raw_sev = self._raw_severity(scores["effective_z"], k, us)

        severity = SPIKE_LEVEL_NONE
        is_alert = False
        incident_state = "IDLE"
        suppression_reason: str | None = None

        if len(history_counts) < cfg.min_history_buckets:
            suppression_reason = "INSUFFICIENT_HISTORY"
        elif scores["dominant_signal"] == "NONE" or raw_sev == SPIKE_LEVEL_NONE:
            if scores["dominant_signal"] == "NONE":
                suppression_reason = "NON_POSITIVE_SURGE"
        elif k < cfg.min_ticket_count:
            suppression_reason = "BELOW_VOLUME_FLOOR"
        elif us < cfg.min_unique_senders:
            suppression_reason = "SINGLE_SENDER_FLOOD_SUPPRESSED"
        elif (
            cfg.enable_cron_storm_guard
            and uch is not None
            and k >= cfg.cron_storm_min_count
            and uch <= 2
            and (uch / float(k)) <= cfg.cron_storm_max_unique_ratio
        ):
            suppression_reason = "DUPLICATE_CRON_STORM_SUPPRESSED"
        else:
            in_cooldown = False
            escalated = False
            if last_alert_bucket_utc is not None and last_alert_severity is not None:
                if last_alert_severity not in VALID_SPIKE_SEVERITIES:
                    raise ValueError(f"Invalid last_alert_severity: {last_alert_severity!r}")
                cur_dt = _parse_utc_datetime(norm_bucket)
                last_dt = _parse_utc_datetime(last_alert_bucket_utc)
                hours_since = (cur_dt - last_dt).total_seconds() / 3600.0
                if 0.0 <= hours_since <= float(cfg.cooldown_hours):
                    if SPIKE_SEVERITY_ORDER[raw_sev] <= SPIKE_SEVERITY_ORDER[last_alert_severity]:
                        in_cooldown = True
                    else:
                        escalated = True

            if in_cooldown:
                incident_state = "ACTIVE_COOLDOWN"
                suppression_reason = "COOLDOWN_SUPPRESSED"
            else:
                severity = raw_sev
                is_alert = True
                incident_state = "ESCALATED" if escalated else "OPEN"

        if is_alert:
            explanation_text = (
                f"[{severity}] {scope_label} at {norm_bucket}: {k} tickets from {us} distinct senders "
                f"(baseline mean={scores['baseline_mean']:.2f}, med={scores['baseline_median']:.2f}, "
                f"ewma={scores['baseline_ewma_lambda']:.2f}). "
                f"Dominant signal {scores['dominant_signal']} (effective Z={scores['effective_z']:.2f}, state={incident_state})."
            )
        elif suppression_reason is not None:
            explanation_text = (
                f"[NONE/{suppression_reason}] {scope_label} at {norm_bucket}: {k} tickets from {us} senders "
                f"(raw={raw_sev}, dominant={scores['dominant_signal']}, Z={scores['effective_z']:.2f})."
            )
        else:
            explanation_text = (
                f"[NONE] {scope_label} at {norm_bucket}: normal volume ({k} tickets, {us} senders, "
                f"Z={scores['effective_z']:.2f})."
            )

        return SpikeAlert(
            cluster_id=cid,
            scope=scope,
            bucket_utc=norm_bucket,
            current_count=k,
            unique_senders=us,
            unique_content_hashes=uch,
            history_len=int(scores["history_len"]),
            baseline_mean=float(scores["baseline_mean"]),
            baseline_std=float(scores["baseline_std"]),
            baseline_median=float(scores["baseline_median"]),
            baseline_mad=float(scores["baseline_mad"]),
            baseline_ewma_lambda=float(scores["baseline_ewma_lambda"]),
            z_std=float(scores["z_std"]),
            z_mad=float(scores["z_mad"]),
            poisson_p_value=float(scores["poisson_p_value"]),
            z_poisson=float(scores["z_poisson"]),
            effective_z=float(scores["effective_z"]),
            dominant_signal=str(scores["dominant_signal"]),
            raw_severity=raw_sev,
            severity=severity,
            is_alert=is_alert,
            incident_state=incident_state,
            suppression_reason=suppression_reason,
            explanation_text=explanation_text,
            config_version=cfg.config_version,
            window_hours=cfg.window_hours,
        )

    def scan_series(
        self,
        observations: Sequence[BucketObservation],
        fill_missing_hours: bool = True,
    ) -> list[SpikeAlert]:
        """Scan a single cluster or global hourly observation series strictly causally."""
        if not observations:
            return []
        cluster_ids = {obs.cluster_id for obs in observations}
        if len(cluster_ids) > 1:
            raise ValueError(f"scan_series expects a single cluster_id, got {sorted(str(c) for c in cluster_ids)}.")
        cid = next(iter(cluster_ids))

        by_bucket: dict[str, BucketObservation] = {}
        for obs in observations:
            nb = normalize_utc_hour_bucket(obs.bucket_utc)
            if nb in by_bucket:
                raise ValueError(f"Duplicate bucket_utc detected for cluster {cid}: {nb}")
            by_bucket[nb] = obs

        sorted_keys = sorted(by_bucket.keys())
        if fill_missing_hours and len(sorted_keys) >= 2:
            cur_dt = _parse_utc_datetime(sorted_keys[0])
            end_dt = _parse_utc_datetime(sorted_keys[-1])
            ordered_obs: list[BucketObservation] = []
            while cur_dt <= end_dt:
                key = cur_dt.strftime("%Y-%m-%dT%H:00:00Z")
                if key in by_bucket:
                    ordered_obs.append(by_bucket[key])
                else:
                    ordered_obs.append(
                        BucketObservation(
                            bucket_utc=key,
                            ticket_count=0,
                            unique_senders=0,
                            unique_content_hashes=0,
                            cluster_id=cid,
                        )
                    )
                cur_dt += timedelta(hours=1)
        else:
            ordered_obs = [by_bucket[k] for k in sorted_keys]

        alerts: list[SpikeAlert] = []
        history: list[int] = []
        active_incident_sev: str | None = None
        last_alert_bucket: str | None = None
        last_alert_sev: str | None = None
        quiet_streak = 0

        for obs in ordered_obs:
            # Strict causality: ONLY prior observations strictly < t are passed!
            alert = self.evaluate_bucket(
                cluster_id=cid,
                bucket_utc=obs.bucket_utc,
                history_counts=history,
                current_count=obs.ticket_count,
                unique_senders=obs.unique_senders,
                unique_content_hashes=obs.unique_content_hashes,
                last_alert_bucket_utc=last_alert_bucket,
                last_alert_severity=last_alert_sev,
                sample_ticket_ids=obs.sample_ticket_ids,
            )

            if alert.is_alert:
                active_incident_sev = alert.severity
                last_alert_bucket = alert.bucket_utc
                last_alert_sev = alert.severity
                quiet_streak = 0
            elif active_incident_sev is not None:
                if alert.effective_z < self.config.z_resolve:
                    quiet_streak += 1
                    if quiet_streak >= self.config.resolve_consecutive_buckets:
                        scope_label = f"cluster {cid}" if cid is not None else "global IT queue"
                        alert = SpikeAlert(
                            **{
                                **alert.__dict__,
                                "incident_state": "RESOLVED",
                                "explanation_text": (
                                    f"[RESOLVED] {scope_label} at {alert.bucket_utc}: incident auto-closed after "
                                    f"{quiet_streak} consecutive quiet hours (Z={alert.effective_z:.2f} < {self.config.z_resolve:.2f})."
                                ),
                            }
                        )
                        active_incident_sev = None
                        last_alert_bucket = None
                        last_alert_sev = None
                        quiet_streak = 0
                else:
                    quiet_streak = 0

            alerts.append(alert)
            history.append(obs.ticket_count)

        return alerts

    def scan_multi_cluster_series(
        self,
        observations_by_cluster: Mapping[int, Sequence[BucketObservation]],
        include_global_rollup: bool = True,
        fill_missing_hours: bool = True,
    ) -> dict[int | None, list[SpikeAlert]]:
        """Scan every cluster independently plus optional cross-cluster GLOBAL roll-up."""
        results: dict[int | None, list[SpikeAlert]] = {}
        global_agg: dict[str, dict[str, Any]] = {}

        for cid in sorted(observations_by_cluster.keys()):
            obs_list = list(observations_by_cluster[cid])
            results[int(cid)] = self.scan_series(obs_list, fill_missing_hours=fill_missing_hours)
            if include_global_rollup:
                for obs in obs_list:
                    nb = normalize_utc_hour_bucket(obs.bucket_utc)
                    entry = global_agg.setdefault(
                        nb, {"count": 0, "senders": 0, "hashes": 0, "all_have_hashes": True}
                    )
                    entry["count"] += obs.ticket_count
                    entry["senders"] += obs.unique_senders
                    if obs.unique_content_hashes is None:
                        entry["all_have_hashes"] = False
                    else:
                        entry["hashes"] += obs.unique_content_hashes

        if include_global_rollup and global_agg:
            global_obs = [
                BucketObservation(
                    bucket_utc=nb,
                    ticket_count=int(vals["count"]),
                    unique_senders=int(vals["senders"]),
                    unique_content_hashes=int(vals["hashes"]) if vals["all_have_hashes"] else None,
                    cluster_id=None,
                )
                for nb, vals in sorted(global_agg.items())
            ]
            results[None] = self.scan_series(global_obs, fill_missing_hours=fill_missing_hours)

        return results


def build_hourly_observations_from_sqlite(
    conn: sqlite3.Connection,
    reference_utc: str | datetime | None = None,
    lookback_hours: int = 48,
) -> dict[int, list[BucketObservation]]:
    """Aggregate complaints JOIN emails_ingested into UTC hourly BucketObservations (zero raw PII)."""
    ref_dt = datetime.now(timezone.utc) if reference_utc is None else _parse_utc_datetime(reference_utc)
    lb = _require_int(lookback_hours, "lookback_hours", min_inclusive=1)
    cutoff_dt = ref_dt - timedelta(hours=lb)

    rows = conn.execute(
        """
        SELECT
            c.cluster_id,
            c.complaint_id,
            e.sender_hash,
            e.content_sha256,
            e.received_at,
            e.time_bucket
        FROM complaints c
        JOIN emails_ingested e ON c.email_id = e.email_id
        WHERE c.cluster_id IS NOT NULL
        """
    ).fetchall()

    grouped: dict[tuple[int, str], dict[str, Any]] = defaultdict(
        lambda: {"count": 0, "senders": set(), "hashes": set(), "ids": []}
    )
    for row in rows:
        raw_ts = row["received_at"] if row["received_at"] else row["time_bucket"]
        ts_dt = _parse_utc_datetime(str(raw_ts))
        if ts_dt < cutoff_dt or ts_dt > ref_dt + timedelta(seconds=59):
            continue
        bucket = ts_dt.replace(minute=0, second=0, microsecond=0).strftime("%Y-%m-%dT%H:00:00Z")
        cid = int(row["cluster_id"])
        rec = grouped[(cid, bucket)]
        rec["count"] += 1
        rec["senders"].add(str(row["sender_hash"]))
        rec["hashes"].add(str(row["content_sha256"]))
        rec["ids"].append(str(row["complaint_id"]))

    by_cluster: dict[int, list[BucketObservation]] = defaultdict(list)
    for (cid, bucket), rec in sorted(grouped.items()):
        by_cluster[cid].append(
            BucketObservation(
                bucket_utc=bucket,
                ticket_count=int(rec["count"]),
                unique_senders=len(rec["senders"]),
                unique_content_hashes=len(rec["hashes"]),
                cluster_id=cid,
                sample_ticket_ids=tuple(sorted(rec["ids"])[:10]),
            )
        )
    return dict(by_cluster)


def scan_sqlite_complaints(
    conn: sqlite3.Connection,
    detector: SpikeDetector | None = None,
    reference_utc: str | datetime | None = None,
    lookback_hours: int = 48,
    include_global_rollup: bool = True,
) -> list[SpikeAlert]:
    """Scan live SQLite complaints table and return triggered alerts (plus RESOLVED events)."""
    active_detector = SpikeDetector() if detector is None else detector
    obs_by_cluster = build_hourly_observations_from_sqlite(
        conn, reference_utc=reference_utc, lookback_hours=lookback_hours
    )
    if not obs_by_cluster:
        return []
    series_map = active_detector.scan_multi_cluster_series(
        obs_by_cluster, include_global_rollup=include_global_rollup, fill_missing_hours=True
    )
    out: list[SpikeAlert] = []
    for _, alerts in sorted(series_map.items(), key=lambda kv: (-1 if kv[0] is None else kv[0])):
        for alert in alerts:
            if alert.is_alert or alert.incident_state == "RESOLVED":
                out.append(alert)
    return out


def persist_spike_alerts(
    conn: sqlite3.Connection,
    alerts: Sequence[SpikeAlert],
    only_alerts: bool = True,
) -> int:
    """Persist cluster-scoped SpikeAlert rows into schema.sql spike_alerts table.

    Note: schema.sql enforces `cluster_id INTEGER NOT NULL REFERENCES clusters(cluster_id)`,
    so GLOBAL (cluster_id=None) roll-up rows are logged and skipped during DB persistence.
    """
    inserted = 0
    for alert in alerts:
        if only_alerts and not (alert.is_alert or alert.incident_state == "RESOLVED"):
            continue
        if alert.cluster_id is None:
            logger.info("Skipping GLOBAL spike alert at %s for spike_alerts FK (cluster_id NOT NULL).", alert.bucket_utc)
            continue
        fields = alert.to_db_fields()
        conn.execute(
            """
            INSERT INTO spike_alerts (
                cluster_id, window_start, window_end, unique_sender_count,
                raw_email_count, baseline_mean, baseline_std, z_score, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                fields["cluster_id"],
                fields["window_start"],
                fields["window_end"],
                fields["unique_sender_count"],
                fields["raw_email_count"],
                fields["baseline_mean"],
                fields["baseline_std"],
                fields["z_score"],
                fields["status"],
            ),
        )
        inserted += 1
    conn.commit()
    return inserted


def get_active_spike_levels_from_sqlite(
    conn: sqlite3.Connection,
    reference_utc: str | datetime | None = None,
    active_window_hours: int = 3,
    config: SpikeConfig | None = None,
) -> dict[int, str]:
    """Return {cluster_id: highest_active_severity} ready for PriorityEngine.score_email."""
    cfg = SpikeConfig() if config is None else config
    ref_dt = datetime.now(timezone.utc) if reference_utc is None else _parse_utc_datetime(reference_utc)
    aw = _require_int(active_window_hours, "active_window_hours", min_inclusive=1)
    cutoff_dt = ref_dt - timedelta(hours=aw)

    rows = conn.execute(
        """
        SELECT cluster_id, window_end, z_score, status
        FROM spike_alerts
        WHERE status IN ('OPEN', 'ACKNOWLEDGED')
        """
    ).fetchall()

    levels: dict[int, str] = {}
    for row in rows:
        end_dt = _parse_utc_datetime(str(row["window_end"]))
        if end_dt < cutoff_dt or end_dt > ref_dt + timedelta(seconds=59):
            continue
        z_val = float(row["z_score"])
        if z_val >= cfg.z_critical:
            sev = SPIKE_LEVEL_CRITICAL
        elif z_val >= cfg.z_spike:
            sev = SPIKE_LEVEL_SPIKE
        elif z_val >= cfg.z_watch:
            sev = SPIKE_LEVEL_WATCH
        else:
            sev = SPIKE_LEVEL_NONE
        if sev == SPIKE_LEVEL_NONE:
            continue
        cid = int(row["cluster_id"])
        prev = levels.get(cid, SPIKE_LEVEL_NONE)
        if SPIKE_SEVERITY_ORDER[sev] > SPIKE_SEVERITY_ORDER[prev]:
            levels[cid] = sev
    return levels


@dataclass(frozen=True)
class SpikeScenarioSpec:
    """Deterministic benchmark scenario specification for Step 5.2 tests & Step 5.6 E6."""

    scenario_id: str
    description: str
    observations: tuple[BucketObservation, ...]
    true_outage_buckets: frozenset[str]
    is_spam_flood_scenario: bool = False
    is_cron_storm_scenario: bool = False


def build_standard_spike_scenarios(seed: int = 42) -> list[SpikeScenarioSpec]:
    """Construct 5 realistic deterministic 48-hour AIOps benchmark scenarios."""
    rng = np.random.default_rng(int(seed))
    start = datetime(2026, 12, 10, 0, 0, tzinfo=timezone.utc)

    def _hour(idx: int) -> str:
        return (start + timedelta(hours=idx)).strftime("%Y-%m-%dT%H:00:00Z")

    def _quiet_series(cid: int, n_hours: int = 48) -> list[BucketObservation]:
        counts = np.minimum(rng.poisson(0.8, size=n_hours), 2).tolist()
        return [
            BucketObservation(
                bucket_utc=_hour(i),
                ticket_count=int(c),
                unique_senders=int(c),
                unique_content_hashes=int(c),
                cluster_id=cid,
            )
            for i, c in enumerate(counts)
        ]

    # S1: Steady low-volume Poisson noise
    s1_obs = _quiet_series(1)

    # S2: Single-sender spam flood (18 tickets from 1 sender at hour 36)
    s2_obs = _quiet_series(2)
    s2_obs[36] = BucketObservation(
        bucket_utc=_hour(36), ticket_count=18, unique_senders=1, unique_content_hashes=2, cluster_id=2
    )

    # S3: Duplicate cron storm (12 identical emails across 6 bot aliases at hour 36)
    s3_obs = _quiet_series(3)
    s3_obs[36] = BucketObservation(
        bucket_utc=_hour(36), ticket_count=12, unique_senders=6, unique_content_hashes=1, cluster_id=3
    )

    # S4: Clean multi-sender outage (14 tickets, 11 senders at hour 36, then quiet recovery)
    s4_obs = _quiet_series(4)
    s4_obs[36] = BucketObservation(
        bucket_utc=_hour(36), ticket_count=14, unique_senders=11, unique_content_hashes=12, cluster_id=4
    )
    for h_q in range(37, 42):
        s4_obs[h_q] = BucketObservation(
            bucket_utc=_hour(h_q), ticket_count=0, unique_senders=0, unique_content_hashes=0, cluster_id=4
        )

    # S5: Contaminated baseline (earlier 16-ticket spike at hour 20, fresh 10-ticket outage at hour 31)
    s5_base = [0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1] + [16] + [1, 0, 1, 0, 1, 1, 0, 1, 0, 1] + [10] + [0] * 16
    s5_obs: list[BucketObservation] = []
    for i, c in enumerate(s5_base):
        if i == 20:
            us, uch = 12, 14
        elif i == 31:
            us, uch = 8, 9
        else:
            us, uch = c, c
        s5_obs.append(
            BucketObservation(
                bucket_utc=_hour(i), ticket_count=c, unique_senders=us, unique_content_hashes=uch, cluster_id=5
            )
        )

    return [
        SpikeScenarioSpec(
            scenario_id="S1_STEADY_LOW_VOLUME_NOISE",
            description="Quiet Poisson lambda=0.8 IT queue (0 false alerts expected).",
            observations=tuple(s1_obs),
            true_outage_buckets=frozenset(),
        ),
        SpikeScenarioSpec(
            scenario_id="S2_SINGLE_SENDER_SPAM_FLOOD",
            description="Single user blasts 18 tickets in 1 hour (breadth guard must suppress).",
            observations=tuple(s2_obs),
            true_outage_buckets=frozenset(),
            is_spam_flood_scenario=True,
        ),
        SpikeScenarioSpec(
            scenario_id="S3_DUPLICATE_CRON_STORM",
            description="6 bot aliases send 12 identical automated cron messages (cron guard must suppress).",
            observations=tuple(s3_obs),
            true_outage_buckets=frozenset(),
            is_cron_storm_scenario=True,
        ),
        SpikeScenarioSpec(
            scenario_id="S4_CLEAN_MULTI_SENDER_OUTAGE",
            description="Genuine 14-ticket, 11-sender outage followed by 5 quiet recovery hours.",
            observations=tuple(s4_obs),
            true_outage_buckets=frozenset({_hour(36)}),
        ),
        SpikeScenarioSpec(
            scenario_id="S5_CONTAMINATED_BASELINE_SECOND_OUTAGE",
            description="Earlier 16-ticket spike inflates classical std; MAD/Poisson must catch fresh 10-ticket burst.",
            observations=tuple(s5_obs),
            true_outage_buckets=frozenset({_hour(20), _hour(31)}),
        ),
    ]


def evaluate_spike_scenarios(
    detector: SpikeDetector,
    scenarios: Sequence[SpikeScenarioSpec],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Evaluate detector across benchmark scenarios and return per-scenario DataFrame + aggregate dict."""
    rows: list[dict[str, Any]] = []
    total_tp = 0
    total_fp = 0
    total_fn = 0
    lead_times: list[int] = []
    spam_total = 0
    spam_suppressed = 0
    cron_total = 0
    cron_suppressed = 0
    non_outage_buckets = 0
    non_outage_fp = 0

    for sc in scenarios:
        alerts = detector.scan_series(sc.observations, fill_missing_hours=True)
        by_b = {a.bucket_utc: a for a in alerts}
        alerted = {a.bucket_utc for a in alerts if a.is_alert}
        truth = set(sc.true_outage_buckets)

        tp = len(alerted & truth)
        fp = len(alerted - truth)
        fn = len(truth - alerted)
        total_tp += tp
        total_fp += fp
        total_fn += fn

        non_outage_buckets += max(0, len(alerts) - len(truth))
        non_outage_fp += fp

        if sc.is_spam_flood_scenario:
            spam_total += 1
            if any(a.suppression_reason == "SINGLE_SENDER_FLOOD_SUPPRESSED" for a in alerts) and not alerted:
                spam_suppressed += 1
        if sc.is_cron_storm_scenario:
            cron_total += 1
            if any(a.suppression_reason == "DUPLICATE_CRON_STORM_SUPPRESSED" for a in alerts) and not alerted:
                cron_suppressed += 1

        lead_time: int | None = None
        if truth:
            sorted_truth = sorted(truth)
            first_true_idx = next(i for i, a in enumerate(alerts) if a.bucket_utc == sorted_truth[0])
            for i in range(first_true_idx, len(alerts)):
                if alerts[i].is_alert and alerts[i].bucket_utc in truth:
                    lead_time = i - first_true_idx
                    lead_times.append(lead_time)
                    break

        best_alert = max(alerts, key=lambda a: (a.effective_z, a.current_count)) if alerts else None
        suppressions = sorted({a.suppression_reason for a in alerts if a.suppression_reason is not None})
        resolved_cleanly = any(a.incident_state == "RESOLVED" for a in alerts) if truth else True

        # Check secondary spike specifically if present
        target_alerts = [by_b[b] for b in sorted(truth) if b in by_b]
        rep_alert = target_alerts[-1] if target_alerts else best_alert

        rows.append(
            {
                "scenario_id": sc.scenario_id,
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
                "max_z_std": round(float(rep_alert.z_std), 4) if rep_alert else 0.0,
                "max_z_mad": round(float(rep_alert.z_mad), 4) if rep_alert else 0.0,
                "max_z_poisson": round(float(rep_alert.z_poisson), 4) if rep_alert else 0.0,
                "max_effective_z": round(float(rep_alert.effective_z), 4) if rep_alert else 0.0,
                "dominant_signal": rep_alert.dominant_signal if rep_alert else "NONE",
                "final_severity": rep_alert.severity if rep_alert else SPIKE_LEVEL_NONE,
                "lead_time_buckets": lead_time,
                "resolved_cleanly": bool(resolved_cleanly),
                "suppression_reasons": ",".join(suppressions),
            }
        )

    precision = float(total_tp / (total_tp + total_fp)) if (total_tp + total_fp) > 0 else 1.0
    recall = float(total_tp / (total_tp + total_fn)) if (total_tp + total_fn) > 0 else 1.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = float(non_outage_fp / non_outage_buckets) if non_outage_buckets > 0 else 0.0
    spam_rate = float(spam_suppressed / spam_total) if spam_total > 0 else 1.0
    cron_rate = float(cron_suppressed / cron_total) if cron_total > 0 else 1.0
    mean_lead = float(np.mean(lead_times)) if lead_times else None

    summary = _json_safe(
        {
            "n_scenarios": int(len(scenarios)),
            "tp": int(total_tp),
            "fp": int(total_fp),
            "fn": int(total_fn),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "false_positive_rate": fpr,
            "spam_suppression_rate": spam_rate,
            "cron_storm_suppression_rate": cron_rate,
            "mean_lead_time_buckets": mean_lead,
        }
    )
    return pd.DataFrame(rows), summary
