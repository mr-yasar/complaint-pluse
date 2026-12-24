"""One-command pre-flight verified launcher for Complaint Pulse (Phase 7, Step 7.4).

Supports:
  --check-only     Run offline, manifest SHA-256, and frontend/dist CDN checks and exit 0.
  --smoke-test     Boot live Uvicorn on an ephemeral port with isolated temp DB, probe
                   /health, /ready, / (SPA HTML), and /api/v1/auth/me (401), then shut down cleanly.
  --hardened       Disable docs (/docs, /redoc, /openapi.json), demo replay, and live retrain promotion;
                   require strong CP_JWT_SECRET (>=32 chars) or generate an ephemeral 64-hex secret.
  --build-frontend Run `npm run build` inside frontend/ before pre-flight verification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import httpx
import uvicorn

from api.app import create_app
from api.config import APISettings

DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "results" / "models" / "PHASE1_TO_5_ARTIFACT_MANIFEST.json"
DEFAULT_V2_MANIFEST_PATH = PROJECT_ROOT / "results" / "models" / "v2" / "V2_ARTIFACT_MANIFEST.json"
DEFAULT_FRONTEND_DIR = PROJECT_ROOT / "frontend"
DEFAULT_FRONTEND_DIST = DEFAULT_FRONTEND_DIR / "dist"

BANNED_CDN_PATTERNS: tuple[str, ...] = (
    "fonts.googleapis.com",
    "fonts.gstatic.com",
    "cdnjs.cloudflare.com",
    "unpkg.com",
    "jsdelivr.net",
    "ajax.googleapis.com",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def enforce_offline_environment() -> dict[str, str]:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    return {
        "HF_HUB_OFFLINE": os.environ["HF_HUB_OFFLINE"],
        "TRANSFORMERS_OFFLINE": os.environ["TRANSFORMERS_OFFLINE"],
    }


def verify_artifact_manifest(manifest_path: Path = DEFAULT_MANIFEST_PATH) -> dict[str, Any]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Artifact manifest missing: {manifest_path}")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    artifacts = data.get("artifacts", [])
    if not artifacts:
        raise ValueError("Artifact manifest contains zero artifacts.")
    mismatches: list[str] = []
    for entry in artifacts:
        rel = str(entry["path"])
        expected_sha = str(entry["sha256"]).lower()
        target = PROJECT_ROOT / rel
        if not target.is_file():
            mismatches.append(f"MISSING:{rel}")
            continue
        actual_sha = _sha256_file(target).lower()
        if actual_sha != expected_sha:
            mismatches.append(f"SHA_MISMATCH:{rel}")
    if mismatches:
        raise RuntimeError(f"Artifact manifest verification failed: {mismatches}")
    return {
        "manifest_path": str(manifest_path),
        "verified_count": len(artifacts),
        "mismatches": [],
    }


def verify_frontend_dist(dist_dir: Path = DEFAULT_FRONTEND_DIST) -> dict[str, Any]:
    index_path = dist_dir / "index.html"
    if not index_path.is_file():
        raise FileNotFoundError(
            f"Built SPA missing at {index_path}. Run with --build-frontend or `npm run build` in frontend/."
        )
    html_text = index_path.read_text(encoding="utf-8")
    cdn_hits = [pat for pat in BANNED_CDN_PATTERNS if pat in html_text]
    if cdn_hits:
        raise RuntimeError(f"Forbidden external CDN URLs found in {index_path}: {cdn_hits}")
    assets = sorted(p for p in (dist_dir / "assets").glob("*") if p.is_file()) if (dist_dir / "assets").is_dir() else []
    for asset in assets:
        if asset.suffix.lower() in {".js", ".css", ".html"}:
            txt = asset.read_text(encoding="utf-8", errors="ignore")
            hits = [pat for pat in BANNED_CDN_PATTERNS if pat in txt]
            if hits:
                raise RuntimeError(f"Forbidden external CDN URLs found in {asset.name}: {hits}")
    return {
        "dist_dir": str(dist_dir),
        "index_exists": True,
        "asset_count": len(assets),
        "cdn_hits": [],
    }


def build_frontend_bundle(frontend_dir: Path = DEFAULT_FRONTEND_DIR) -> None:
    npm_bin = shutil.which("npm.cmd") or shutil.which("npm")
    if npm_bin is None:
        raise RuntimeError("npm executable not found on PATH; cannot build frontend bundle.")
    proc = subprocess.run(
        [npm_bin, "run", "build"],
        cwd=str(frontend_dir),
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Frontend build failed with exit code {proc.returncode}.")


def run_preflight(
    *,
    build_frontend: bool = False,
    dist_dir: Path = DEFAULT_FRONTEND_DIST,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    engine_version: str = "v1",
) -> dict[str, Any]:
    offline_env = enforce_offline_environment()
    if build_frontend:
        build_frontend_bundle(dist_dir.parent)
    manifest_info = verify_artifact_manifest(manifest_path)
    v2_manifest_info: dict[str, Any] | None = None
    if engine_version == "v2":
        v2_manifest_info = verify_artifact_manifest(DEFAULT_V2_MANIFEST_PATH)
    frontend_info = verify_frontend_dist(dist_dir)
    out: dict[str, Any] = {
        "status": "PREFLIGHT_OK",
        "engine_version": engine_version,
        "offline_env": offline_env,
        "manifest": manifest_info,
        "frontend": frontend_info,
    }
    if v2_manifest_info is not None:
        out["v2_manifest"] = v2_manifest_info
    return out


def _find_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _resolve_jwt_secret(*, hardened: bool) -> tuple[str, bool]:
    env_secret = os.environ.get("CP_JWT_SECRET", "").strip()
    if len(env_secret) >= 32:
        return env_secret, False
    if hardened:
        return secrets.token_hex(32), True
    return env_secret or secrets.token_hex(32), True


def build_settings(
    *,
    db_path: Path,
    log_path: Path,
    registry_dir: Path | None = None,
    dist_dir: Path = DEFAULT_FRONTEND_DIST,
    hardened: bool = False,
    engine_version: str = "v1",
) -> APISettings:
    jwt_secret, _ephemeral = _resolve_jwt_secret(hardened=hardened)
    return APISettings(
        db_path=db_path,
        log_path=log_path,
        registry_dir=registry_dir if registry_dir is not None else (PROJECT_ROOT / "results" / "models" / "registry"),
        jwt_secret_key=jwt_secret,
        frontend_dist_dir=dist_dir,
        serve_frontend=True,
        enable_docs=not hardened,
        enable_demo_replay=not hardened,
        allow_live_retrain_promote=False,
        enforce_offline_env=True,
        hardened=hardened,
        engine_version=engine_version,
    )


def _ensure_ephemeral_hardened_smoke_passwords() -> dict[str, str | None]:
    """Inject strong ephemeral in-memory officer passwords ONLY for --smoke-test --hardened."""
    env_names = (
        "CP_ACC_OFFICER_PASSWORD",
        "CP_NET_OFFICER_PASSWORD",
        "CP_APP_OFFICER_PASSWORD",
        "CP_TRIAGE_ADMIN_PASSWORD",
    )
    previous: dict[str, str | None] = {}
    for name in env_names:
        previous[name] = os.environ.get(name)
        if not previous[name] or len(str(previous[name])) < 12:
            os.environ[name] = secrets.token_urlsafe(18)
    return previous


def _restore_env(previous: dict[str, str | None]) -> None:
    for name, val in previous.items():
        if val is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = val


def run_ephemeral_smoke_test(
    *,
    hardened: bool = False,
    dist_dir: Path = DEFAULT_FRONTEND_DIST,
    engine_version: str = "v1",
) -> dict[str, Any]:
    """Boot real Uvicorn against an isolated temp DB, probe core endpoints, and shut down cleanly."""
    prev_pw_env = _ensure_ephemeral_hardened_smoke_passwords() if hardened else {}
    with tempfile.TemporaryDirectory(prefix="cp_smoke_") as tmp:
        tmp_path = Path(tmp)
        port = _find_free_port("127.0.0.1")
        try:
            cfg = build_settings(
                db_path=tmp_path / "smoke.db",
                log_path=tmp_path / "smoke.jsonl",
                registry_dir=tmp_path / "registry",
                dist_dir=dist_dir,
                hardened=hardened,
                engine_version=engine_version,
            )
            app = create_app(cfg)
            uv_cfg = uvicorn.Config(
                app,
                host="127.0.0.1",
                port=port,
                log_level="warning",
                server_header=False,
                date_header=False,
            )
            server = uvicorn.Server(uv_cfg)
            thread = threading.Thread(target=server.run, daemon=True)
            thread.start()

            base = f"http://127.0.0.1:{port}"
            try:
                deadline = time.monotonic() + 45.0
                ready_up = False
                while time.monotonic() < deadline:
                    if server.started:
                        ready_up = True
                        break
                    if not thread.is_alive():
                        raise RuntimeError("Uvicorn server thread exited unexpectedly during startup.")
                    time.sleep(0.1)
                if not ready_up:
                    raise RuntimeError("Timed out waiting for ephemeral Uvicorn server startup.")

                with httpx.Client(base_url=base, timeout=15.0) as client:
                    r_health = client.get("/health")
                    r_ready = client.get("/ready")
                    r_spa = client.get("/")
                    r_me = client.get("/api/v1/auth/me")
                    r_bad_api = client.get("/api/v1/nonexistent-smoke-path")

                assert r_health.status_code == 200, f"/health returned {r_health.status_code}"
                assert r_ready.status_code == 200, f"/ready returned {r_ready.status_code}"
                assert r_ready.json().get("db_integrity_ok") is True, "DB integrity check failed"
                assert r_ready.json().get("db_journal_mode") == "wal", "WAL mode not active"
                assert r_spa.status_code == 200 and "text/html" in r_spa.headers.get("content-type", "")
                assert r_me.status_code == 401, f"/api/v1/auth/me returned {r_me.status_code}"
                assert r_bad_api.status_code == 404, f"Unknown API route returned {r_bad_api.status_code}"
                assert "server" not in {k.lower() for k in r_health.headers.keys()}, "Server header leaked"

                return {
                    "status": "SMOKE_TEST_PASSED",
                    "hardened": hardened,
                    "engine_version": engine_version,
                    "port": port,
                    "probes": {
                        "/health": r_health.status_code,
                        "/ready": r_ready.status_code,
                        "/": r_spa.status_code,
                        "/api/v1/auth/me": r_me.status_code,
                        "/api/v1/nonexistent-smoke-path": r_bad_api.status_code,
                    },
                    "db_journal_mode": r_ready.json().get("db_journal_mode"),
                    "db_integrity_ok": r_ready.json().get("db_integrity_ok"),
                    "offline_mode_enforced": r_ready.json().get("offline_mode_enforced"),
                    "ready_engine_version": r_ready.json().get("engine_version"),
                }
            finally:
                server.should_exit = True
                thread.join(timeout=10.0)
        finally:
            if prev_pw_env:
                _restore_env(prev_pw_env)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Complaint Pulse hardened local launcher.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000).")
    parser.add_argument(
        "--db-path",
        type=Path,
        default=PROJECT_ROOT / "data" / "complaint_pulse_live.db",
        help="SQLite WAL database path.",
    )
    parser.add_argument(
        "--log-path",
        type=Path,
        default=PROJECT_ROOT / "logs" / "app.jsonl",
        help="Zero-PII rotating JSONL log path.",
    )
    parser.add_argument(
        "--hardened",
        action="store_true",
        help="Disable docs, demo replay, and live retrain promotion; enforce strong secret.",
    )
    parser.add_argument(
        "--build-frontend",
        action="store_true",
        help="Run `npm run build` in frontend/ before pre-flight verification.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Run offline/manifest/frontend pre-flight checks and exit 0.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Boot ephemeral live Uvicorn server against temp DB, probe core routes, and exit 0.",
    )
    parser.add_argument(
        "--engine",
        choices=("v1", "v2"),
        default="v1",
        help="Select ML/NLP engine version (default: v1; v2 enables ComplaintPulseEngineV2).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not re.match(r"^[A-Za-z0-9._:-]+$", args.host):
        print("ERROR: Invalid --host value.", file=sys.stderr)
        return 2
    if not (1 <= args.port <= 65535):
        print("ERROR: --port must be in 1..65535.", file=sys.stderr)
        return 2

    os.environ["CP_ENGINE_VERSION"] = args.engine
    preflight = run_preflight(build_frontend=args.build_frontend, engine_version=args.engine)
    if args.check_only:
        print(json.dumps(preflight, indent=2))
        return 0

    if args.smoke_test:
        smoke = run_ephemeral_smoke_test(hardened=args.hardened, engine_version=args.engine)
        print(json.dumps({"preflight": preflight, "smoke_test": smoke}, indent=2))
        return 0

    cfg = build_settings(
        db_path=args.db_path,
        log_path=args.log_path,
        hardened=args.hardened,
        engine_version=args.engine,
    )
    app = create_app(cfg)
    mode_lbl = "HARDENED" if args.hardened else "DEMO"
    print(
        f"Complaint Pulse [{mode_lbl}/{args.engine}] starting on http://{args.host}:{args.port} "
        f"(offline=1, docs={cfg.enable_docs}, demo_replay={cfg.enable_demo_replay}, "
        f"manifest={preflight['manifest']['verified_count']}/11)"
    )
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        server_header=False,
        date_header=False,
        log_level="info",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
