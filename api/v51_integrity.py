"""v5.1 Shared Cached Constant-Time SHA-256 Verifier for Frozen Calibration JSON Artifacts."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CALIB_MANIFEST = ROOT / "results" / "models" / "v5_onnx" / "calibration_manifest.json"


class ModelIntegrityError(RuntimeError):
    """Raised when a frozen v5.1 artifact fails SHA-256 manifest verification."""


_CACHE_LOCK = threading.Lock()
_VERIFIED_PATHS: set[str] = set()
_MANIFEST_CACHE: dict[str, dict[str, str]] = {}
_MANIFEST_READ_COUNT = 0


def reset_integrity_cache() -> None:
    global _MANIFEST_READ_COUNT
    with _CACHE_LOCK:
        _VERIFIED_PATHS.clear()
        _MANIFEST_CACHE.clear()
        _MANIFEST_READ_COUNT = 0


def get_manifest_read_count() -> int:
    with _CACHE_LOCK:
        return _MANIFEST_READ_COUNT


def verify_v51_artifact_sha256(
    artifact_path: Path,
    manifest_key: str,
    *,
    manifest_path: Path | None = None,
    bypass_cache: bool = False,
) -> bool:
    """Verify artifact SHA-256 against calibration_manifest.json once at load time (constant-time)."""
    global _MANIFEST_READ_COUNT
    verify_env = os.environ.get("CP_VERIFY_MODEL_HASH", "true").strip().lower()
    if verify_env in ("0", "false", "no", "off"):
        return True

    mp = manifest_path or DEFAULT_CALIB_MANIFEST
    cache_key = f"{artifact_path.resolve()}|{manifest_key}|{mp.resolve()}"
    with _CACHE_LOCK:
        if not bypass_cache and cache_key in _VERIFIED_PATHS:
            return True
        mp_key = str(mp.resolve())
        if mp_key not in _MANIFEST_CACHE or bypass_cache:
            if not mp.is_file():
                raise ModelIntegrityError(f"Calibration manifest missing: {mp}")
            raw_m = json.loads(mp.read_text(encoding="utf-8"))
            _MANIFEST_CACHE[mp_key] = dict(raw_m.get("artifacts") or {})
            _MANIFEST_READ_COUNT += 1
        expected = str(_MANIFEST_CACHE[mp_key].get(manifest_key) or "")

    if not expected:
        raise ModelIntegrityError(f"Missing manifest digest entry for '{manifest_key}' in {mp}")
    if not artifact_path.is_file():
        raise ModelIntegrityError(f"Calibration artifact missing: {artifact_path}")
    actual = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
    if not hmac.compare_digest(actual.lower(), expected.lower()):
        raise ModelIntegrityError(
            f"SHA-256 integrity check failed for {artifact_path.name}: expected {expected[:12]}..., got {actual[:12]}..."
        )
    with _CACHE_LOCK:
        _VERIFIED_PATHS.add(cache_key)
    return True
