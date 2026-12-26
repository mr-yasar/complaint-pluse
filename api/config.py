"""Validated environment-backed configuration for Complaint Pulse FastAPI backend (Phase 7, Step 7.1)."""

from __future__ import annotations

import math
import numbers
import os
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from config.settings import PROJECT_ROOT


def _require_int(val: Any, name: str, *, low: int, high: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, numbers.Integral):
        raise ValueError(f"APISettings.{name} must be an integer, got {val!r}")
    iv = int(val)
    if iv < low:
        raise ValueError(f"APISettings.{name} must be >= {low}, got {iv}")
    if high is not None and iv > high:
        raise ValueError(f"APISettings.{name} must be <= {high}, got {iv}")
    return iv


def _require_float(val: Any, name: str, *, low_excl: float = 0.0) -> float:
    if isinstance(val, bool) or not isinstance(val, numbers.Real):
        raise ValueError(f"APISettings.{name} must be a real number, got {val!r}")
    fv = float(val)
    if not math.isfinite(fv) or fv <= low_excl:
        raise ValueError(f"APISettings.{name} must be finite > {low_excl}, got {val!r}")
    return fv


@dataclass(frozen=True)
class APISettings:
    """Immutable validated configuration for FastAPI AppSec, JWT, CORS, limits & concurrency."""

    db_path: Path = PROJECT_ROOT / "data" / "complaint_pulse_live.db"
    log_path: Path = PROJECT_ROOT / "logs" / "app.jsonl"
    registry_dir: Path = PROJECT_ROOT / "results" / "models" / "registry"
    jwt_secret_key: str = ""
    jwt_issuer: str = "complaint-pulse"
    jwt_audience: str = "complaint-pulse-api"
    jwt_ttl_minutes: int = 240
    idle_timeout_minutes: int = 30
    jwt_clock_skew_seconds: int = 5
    max_failed_logins: int = 5
    lockout_seconds: int = 300
    cors_allow_origins: tuple[str, ...] = (
        "http://127.0.0.1:8000",
        "http://localhost:8000",
        "http://127.0.0.1:8080",
        "http://localhost:8080",
    )
    max_request_body_bytes: int = 1024 * 1024
    max_batch_items: int = 64
    rate_limit_requests: int = 240
    rate_limit_window_seconds: int = 60
    enable_rate_limit: bool = True
    inference_workers: int = 4
    max_inflight_inference: int = 8
    max_queued_inference: int = 16
    inference_timeout_seconds: float = 30.0
    idempotency_ttl_seconds: int = 86_400
    enable_docs: bool = True
    enable_demo_replay: bool = True
    allow_live_retrain_promote: bool = False
    enforce_offline_env: bool = True
    hardened: bool = False
    frontend_dist_dir: Path | None = PROJECT_ROOT / "frontend" / "dist"
    serve_frontend: bool = True
    allowed_hosts: tuple[str, ...] = (
        "127.0.0.1",
        "localhost",
        "testserver",
        "complaint-pulse",
        "nexoramail",
        "nginx",
    )
    api_version: str = "1.0.0"
    engine_version: str = "v1"
    v2_models_dir: Path | None = None
    v2_manifest_path: Path | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "db_path", Path(self.db_path).resolve())
        object.__setattr__(self, "log_path", Path(self.log_path).resolve())
        object.__setattr__(self, "registry_dir", Path(self.registry_dir).resolve())
        if self.v2_models_dir is not None:
            object.__setattr__(self, "v2_models_dir", Path(self.v2_models_dir))
        if self.v2_manifest_path is not None:
            object.__setattr__(self, "v2_manifest_path", Path(self.v2_manifest_path))
        ev = str(self.engine_version).strip().lower()
        if ev not in ("v1", "v2"):
            raise ValueError(f"APISettings.engine_version must be 'v1' or 'v2', got {self.engine_version!r}")
        object.__setattr__(self, "engine_version", ev)
        if self.frontend_dist_dir is not None:
            object.__setattr__(self, "frontend_dist_dir", Path(self.frontend_dist_dir))
        if not self.allowed_hosts or any(not str(h).strip() for h in self.allowed_hosts):
            raise ValueError("APISettings.allowed_hosts must be a non-empty tuple of hostnames.")
        object.__setattr__(self, "allowed_hosts", tuple(str(h).strip().lower() for h in self.allowed_hosts))
        if self.jwt_secret_key == "":
            from api.crypto_vault import get_jwt_secret

            object.__setattr__(self, "jwt_secret_key", get_jwt_secret())
        elif not isinstance(self.jwt_secret_key, str) or len(self.jwt_secret_key) < 32:
            raise ValueError("APISettings.jwt_secret_key must be a string with length >= 32 chars.")
        if not self.jwt_issuer.strip() or not self.jwt_audience.strip():
            raise ValueError("APISettings.jwt_issuer and jwt_audience must be non-empty.")
        _require_int(self.jwt_ttl_minutes, "jwt_ttl_minutes", low=5)
        _require_int(self.jwt_clock_skew_seconds, "jwt_clock_skew_seconds", low=0, high=120)
        _require_int(self.max_failed_logins, "max_failed_logins", low=2)
        _require_int(self.lockout_seconds, "lockout_seconds", low=1)
        if not self.cors_allow_origins or any(o.strip() == "*" for o in self.cors_allow_origins):
            raise ValueError("APISettings.cors_allow_origins must be a strict non-wildcard allowlist.")
        _require_int(self.max_request_body_bytes, "max_request_body_bytes", low=1024)
        _require_int(self.max_batch_items, "max_batch_items", low=1, high=64)
        _require_int(self.rate_limit_requests, "rate_limit_requests", low=1)
        _require_int(self.rate_limit_window_seconds, "rate_limit_window_seconds", low=1)
        _require_int(self.inference_workers, "inference_workers", low=1, high=32)
        _require_int(self.max_inflight_inference, "max_inflight_inference", low=1, high=64)
        _require_int(self.max_queued_inference, "max_queued_inference", low=0, high=256)
        _require_float(self.inference_timeout_seconds, "inference_timeout_seconds", low_excl=0.0)
        _require_int(self.idempotency_ttl_seconds, "idempotency_ttl_seconds", low=60)
        if not self.api_version.strip():
            raise ValueError("APISettings.api_version must be non-empty.")

    @classmethod
    def from_env(cls) -> APISettings:
        env_secret = os.environ.get("CP_JWT_SECRET", "")
        raw_origins = os.environ.get(
            "CP_CORS_ORIGINS",
            "http://127.0.0.1:8000,http://localhost:8000,http://127.0.0.1:8080,http://localhost:8080",
        )
        origins = tuple(o.strip() for o in raw_origins.split(",") if o.strip())
        raw_hosts = os.environ.get(
            "CP_ALLOWED_HOSTS",
            "127.0.0.1,localhost,testserver,complaint-pulse,nexoramail,nginx",
        )
        hosts = tuple(h.strip().lower() for h in raw_hosts.split(",") if h.strip())
        return cls(
            db_path=Path(os.environ.get("CP_API_DB_PATH", str(PROJECT_ROOT / "data" / "complaint_pulse_live.db"))),
            log_path=Path(os.environ.get("CP_API_LOG_PATH", str(PROJECT_ROOT / "logs" / "app.jsonl"))),
            registry_dir=Path(os.environ.get("CP_REGISTRY_DIR", str(PROJECT_ROOT / "results" / "models" / "registry"))),
            jwt_secret_key=env_secret,
            cors_allow_origins=origins,
            allowed_hosts=hosts,
            serve_frontend=os.environ.get("CP_SERVE_FRONTEND", "1").strip() not in ("0", "false", "False"),
            enable_docs=os.environ.get("CP_ENABLE_DOCS", "1").strip() not in ("0", "false", "False"),
            enable_demo_replay=os.environ.get("CP_ENABLE_DEMO_REPLAY", "1").strip() not in ("0", "false", "False"),
            allow_live_retrain_promote=os.environ.get("CP_ALLOW_LIVE_RETRAIN_PROMOTE", "0").strip() in ("1", "true", "True"),
            enable_rate_limit=os.environ.get("CP_ENABLE_RATE_LIMIT", "1").strip() not in ("0", "false", "False"),
            hardened=os.environ.get("CP_HARDENED", "0").strip() in ("1", "true", "True"),
            engine_version=os.environ.get("CP_ENGINE_VERSION", "v1").strip().lower(),
        )
