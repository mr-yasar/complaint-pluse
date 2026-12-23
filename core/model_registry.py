"""ACID atomic multi-artifact bundle model registry, hash-chained ledger & WAL-safe SQLite .backup()."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import sqlite3
import tempfile
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from config.settings import PROJECT_ROOT

GENESIS_HASH: str = "0" * 64
LEDGER_FILENAME: str = "registry_ledger.json"
LOCK_FILENAME: str = ".registry.lock"
SNAPSHOTS_DIRNAME: str = "snapshots"
DB_BACKUPS_DIRNAME: str = "db_backups"
DEFAULT_MAX_ARTIFACT_BYTES: int = 200 * 1024
VALID_BUNDLE_STATUSES: frozenset[str] = frozenset({"ACTIVE", "ARCHIVED", "ROLLED_BACK"})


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


def compute_file_sha256(path: Path | str) -> str:
    """Compute lowercase SHA-256 hex digest of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _canonical_entry_sha256(payload: Mapping[str, Any]) -> str:
    body = {k: v for k, v in payload.items() if k != "entry_sha256"}
    canon = json.dumps(_json_safe(body), sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canon).hexdigest()


def _atomic_write_json(path: Path, payload: Any) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_json_safe(payload), indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".reg_", suffix=".tmp", dir=str(out.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, out)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return out


def atomic_copy_file(src: Path | str, dst: Path | str) -> str:
    """Atomically copy src -> dst via same-dir temp file + fsync + os.replace; verify SHA-256."""
    src_p = Path(src)
    dst_p = Path(dst)
    if not src_p.exists():
        raise FileNotFoundError(f"Source file does not exist: {src_p}")
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    expected_sha = compute_file_sha256(src_p)
    tmp_p = dst_p.parent / f".{dst_p.name}.tmp.{os.getpid()}"
    try:
        with src_p.open("rb") as rfh, tmp_p.open("wb") as wfh:
            shutil.copyfileobj(rfh, wfh)
            wfh.flush()
            os.fsync(wfh.fileno())
        actual_tmp_sha = compute_file_sha256(tmp_p)
        if actual_tmp_sha != expected_sha:
            raise RuntimeError(f"Atomic copy checksum mismatch: expected={expected_sha}, got={actual_tmp_sha}")
        os.replace(tmp_p, dst_p)
    except Exception:
        if tmp_p.exists():
            tmp_p.unlink()
        raise
    return expected_sha


class RegistryFileLock:
    """Cross-platform exclusive lockfile guard preventing concurrent promotions/rollbacks."""

    def __init__(self, lock_path: Path | str, timeout_seconds: float = 10.0, stale_seconds: float = 60.0) -> None:
        self.lock_path: Path = Path(lock_path)
        self.timeout_seconds: float = float(timeout_seconds)
        self.stale_seconds: float = float(stale_seconds)
        self._acquired: bool = False

    def __enter__(self) -> RegistryFileLock:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + self.timeout_seconds
        while True:
            try:
                fd = os.open(str(self.lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, f"{os.getpid()}|{datetime.now(timezone.utc).isoformat()}".encode("utf-8"))
                os.close(fd)
                self._acquired = True
                return self
            except FileExistsError:
                # Reclaim stale lock strictly past stale_seconds
                try:
                    age = time.time() - self.lock_path.stat().st_mtime
                    if age > self.stale_seconds:
                        self.lock_path.unlink(missing_ok=True)
                        continue
                except OSError:
                    pass
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Could not acquire registry lock within {self.timeout_seconds}s: {self.lock_path}")
                time.sleep(0.02)

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._acquired:
            try:
                self.lock_path.unlink(missing_ok=True)
            finally:
                self._acquired = False


def sqlite_hot_backup(
    src_db_path: Path | str,
    backup_dir: Path | str,
    label: str = "pre_promote",
) -> dict[str, Any]:
    """Create a WAL-safe hot SQLite backup using sqlite3.Connection.backup() and verify integrity."""
    src_p = Path(src_db_path)
    if not src_p.exists():
        raise FileNotFoundError(f"Source SQLite database not found: {src_p}")
    b_dir = Path(backup_dir)
    b_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe_label = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in str(label))
    dst_p = b_dir / f"{src_p.stem}_{safe_label}_{ts}_{os.getpid()}.db"

    src_conn = sqlite3.connect(str(src_p))
    dst_conn = sqlite3.connect(str(dst_p))
    try:
        src_conn.backup(dst_conn)
        dst_conn.commit()
    finally:
        dst_conn.close()
        src_conn.close()

    chk_conn = sqlite3.connect(str(dst_p))
    try:
        row = chk_conn.execute("PRAGMA integrity_check;").fetchone()
        integrity_ok = bool(row is not None and str(row[0]).lower() == "ok")
    finally:
        chk_conn.close()
    if not integrity_ok:
        raise RuntimeError(f"SQLite hot backup failed PRAGMA integrity_check: {dst_p}")

    return _json_safe(
        {
            "backup_path": str(dst_p),
            "sha256": compute_file_sha256(dst_p),
            "size_bytes": int(dst_p.stat().st_size),
            "integrity_ok": integrity_ok,
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
    )


@dataclass(frozen=True)
class BundleArtifactSpec:
    artifact_key: str
    live_rel_path: str
    snapshot_rel_path: str
    sha256: str
    size_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifact_key": str(self.artifact_key),
            "live_rel_path": str(self.live_rel_path),
            "snapshot_rel_path": str(self.snapshot_rel_path),
            "sha256": str(self.sha256),
            "size_bytes": int(self.size_bytes),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BundleArtifactSpec:
        return cls(
            artifact_key=str(data["artifact_key"]),
            live_rel_path=str(data["live_rel_path"]),
            snapshot_rel_path=str(data["snapshot_rel_path"]),
            sha256=str(data["sha256"]),
            size_bytes=int(data["size_bytes"]),
        )


@dataclass(frozen=True)
class RegisteredBundleVersion:
    bundle_id: str
    bundle_name: str
    artifacts: tuple[BundleArtifactSpec, ...]
    parent_bundle_id: str | None
    status: str
    promoted_by: str
    reason: str
    metrics: dict[str, Any]
    db_backup_path: str | None
    created_utc: str
    prev_entry_sha256: str
    entry_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(
            {
                "bundle_id": self.bundle_id,
                "bundle_name": self.bundle_name,
                "artifacts": [a.to_dict() for a in self.artifacts],
                "parent_bundle_id": self.parent_bundle_id,
                "status": self.status,
                "promoted_by": self.promoted_by,
                "reason": self.reason,
                "metrics": dict(self.metrics),
                "db_backup_path": self.db_backup_path,
                "created_utc": self.created_utc,
                "prev_entry_sha256": self.prev_entry_sha256,
                "entry_sha256": self.entry_sha256,
            }
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RegisteredBundleVersion:
        return cls(
            bundle_id=str(data["bundle_id"]),
            bundle_name=str(data["bundle_name"]),
            artifacts=tuple(BundleArtifactSpec.from_dict(x) for x in data["artifacts"]),
            parent_bundle_id=None if data.get("parent_bundle_id") is None else str(data["parent_bundle_id"]),
            status=str(data["status"]),
            promoted_by=str(data["promoted_by"]),
            reason=str(data["reason"]),
            metrics=dict(data.get("metrics", {})),
            db_backup_path=None if data.get("db_backup_path") is None else str(data["db_backup_path"]),
            created_utc=str(data["created_utc"]),
            prev_entry_sha256=str(data["prev_entry_sha256"]),
            entry_sha256=str(data["entry_sha256"]),
        )


@dataclass(frozen=True)
class PromotionReceipt:
    bundle_id: str
    bundle_name: str
    parent_bundle_id: str | None
    promoted_artifacts: tuple[dict[str, Any], ...]
    db_backup: dict[str, Any] | None
    entry_sha256: str
    created_utc: str

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(
            {
                "bundle_id": self.bundle_id,
                "bundle_name": self.bundle_name,
                "parent_bundle_id": self.parent_bundle_id,
                "promoted_artifacts": list(self.promoted_artifacts),
                "db_backup": self.db_backup,
                "entry_sha256": self.entry_sha256,
                "created_utc": self.created_utc,
            }
        )


@dataclass(frozen=True)
class RollbackReceipt:
    bundle_name: str
    rolled_back_from_id: str
    restored_to_id: str
    restored_artifacts: tuple[dict[str, Any], ...]
    db_backup: dict[str, Any] | None
    entry_sha256: str
    created_utc: str

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(
            {
                "bundle_name": self.bundle_name,
                "rolled_back_from_id": self.rolled_back_from_id,
                "restored_to_id": self.restored_to_id,
                "restored_artifacts": list(self.restored_artifacts),
                "db_backup": self.db_backup,
                "entry_sha256": self.entry_sha256,
                "created_utc": self.created_utc,
            }
        )


class ModelRegistry:
    """ACID multi-artifact bundle registry with tamper-evident SHA-256 hash-chained ledger."""

    def __init__(self, registry_dir: Path | str, project_root: Path | str = PROJECT_ROOT) -> None:
        self.registry_dir: Path = Path(registry_dir)
        self.project_root: Path = Path(project_root)
        self.snapshots_dir: Path = self.registry_dir / SNAPSHOTS_DIRNAME
        self.db_backups_dir: Path = self.registry_dir / DB_BACKUPS_DIRNAME
        self.ledger_path: Path = self.registry_dir / LEDGER_FILENAME
        self.lock_path: Path = self.registry_dir / LOCK_FILENAME
        self.registry_dir.mkdir(parents=True, exist_ok=True)
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        self.db_backups_dir.mkdir(parents=True, exist_ok=True)

    def _to_rel_str(self, p: Path) -> str:
        resolved = p.resolve()
        root_r = self.project_root.resolve()
        if resolved.is_relative_to(root_r):
            return resolved.relative_to(root_r).as_posix()
        return str(resolved)

    def _from_rel_str(self, rel: str) -> Path:
        p = Path(rel)
        return p if p.is_absolute() else (self.project_root / p)

    def _read_ledger_raw(self) -> list[dict[str, Any]]:
        if not self.ledger_path.exists():
            return []
        data = json.loads(self.ledger_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or "entries" not in data or not isinstance(data["entries"], list):
            raise ValueError("Corrupted registry ledger schema.")
        return list(data["entries"])

    def _verify_chain(self, entries: list[dict[str, Any]]) -> None:
        prev = GENESIS_HASH
        for idx, ent in enumerate(entries):
            if ent.get("prev_entry_sha256") != prev:
                raise ValueError(f"Broken hash chain at entry index {idx}: expected prev={prev}, got={ent.get('prev_entry_sha256')}")
            expected_sha = _canonical_entry_sha256(ent)
            if ent.get("entry_sha256") != expected_sha:
                raise ValueError(f"Tampered ledger entry at index {idx}: stored={ent.get('entry_sha256')}, computed={expected_sha}")
            prev = expected_sha

    def _write_ledger(self, entries: list[dict[str, Any]]) -> None:
        _atomic_write_json(self.ledger_path, {"ledger_version": "registry_v1", "entry_count": len(entries), "entries": entries})

    def _append_entry(self, entries: list[dict[str, Any]], body: dict[str, Any]) -> RegisteredBundleVersion:
        prev_sha = entries[-1]["entry_sha256"] if entries else GENESIS_HASH
        full = dict(body)
        full["prev_entry_sha256"] = prev_sha
        full["entry_sha256"] = _canonical_entry_sha256(full)
        entries.append(full)
        self._write_ledger(entries)
        return RegisteredBundleVersion.from_dict(full)

    def _latest_bundle_states(self, entries: list[dict[str, Any]], bundle_name: str) -> dict[str, RegisteredBundleVersion]:
        """Return latest state of every bundle_id (append-only status overrides by re-appending)."""
        out: dict[str, RegisteredBundleVersion] = {}
        for ent in entries:
            if ent.get("bundle_name") == bundle_name:
                rb = RegisteredBundleVersion.from_dict(ent)
                out[rb.bundle_id] = rb
        return out

    def get_active_bundle(self, bundle_name: str) -> RegisteredBundleVersion | None:
        entries = self._read_ledger_raw()
        if not entries:
            return None
        self._verify_chain(entries)
        states = self._latest_bundle_states(entries, bundle_name)
        active = [b for b in states.values() if b.status == "ACTIVE"]
        return active[-1] if active else None

    def get_bundle_history(self, bundle_name: str) -> list[RegisteredBundleVersion]:
        entries = self._read_ledger_raw()
        if not entries:
            return []
        self._verify_chain(entries)
        return [RegisteredBundleVersion.from_dict(e) for e in entries if e.get("bundle_name") == bundle_name]

    def _make_bundle_id(self, bundle_name: str, seq: int, specs: tuple[BundleArtifactSpec, ...]) -> str:
        joined = "|".join(f"{s.artifact_key}:{s.sha256}" for s in sorted(specs, key=lambda a: a.artifact_key))
        h8 = hashlib.sha256(joined.encode("utf-8")).hexdigest()[:8]
        return f"{bundle_name}_v{seq:04d}_{h8}"

    def _record_sqlite_audit(
        self,
        conn: sqlite3.Connection | None,
        *,
        officer_id: int | None,
        complaint_id: int | None,
        action_type: str,
        old_val: str,
        new_val: str,
        reason: str,
    ) -> None:
        if conn is None or officer_id is None or complaint_id is None:
            return
        conn.execute(
            """
            INSERT INTO audit_logs (complaint_id, officer_id, action_type, old_value, new_value, reason)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (int(complaint_id), int(officer_id), str(action_type), str(old_val), str(new_val), str(reason)),
        )
        conn.commit()

    def register_initial_bundle(
        self,
        bundle_name: str,
        live_paths_by_key: Mapping[str, Path | str],
        metrics: Mapping[str, Any] | None = None,
        reason: str = "baseline_lock",
    ) -> RegisteredBundleVersion:
        """Idempotently snapshot existing live champion files into the hash-chained ledger."""
        with RegistryFileLock(self.lock_path):
            entries = self._read_ledger_raw()
            if entries:
                self._verify_chain(entries)
                existing_states = self._latest_bundle_states(entries, bundle_name)
                active = [b for b in existing_states.values() if b.status == "ACTIVE"]
                if active:
                    return active[-1]

            seq = sum(1 for e in entries if e.get("bundle_name") == bundle_name) + 1
            tmp_specs: list[BundleArtifactSpec] = []
            for key in sorted(live_paths_by_key.keys()):
                lp = Path(live_paths_by_key[key])
                if not lp.exists():
                    raise FileNotFoundError(f"Live artifact missing for baseline '{key}': {lp}")
                sha = compute_file_sha256(lp)
                sz = int(lp.stat().st_size)
                tmp_specs.append(BundleArtifactSpec(key, self._to_rel_str(lp), "", sha, sz))
            b_id = self._make_bundle_id(bundle_name, seq, tuple(tmp_specs))
            snap_dir = self.snapshots_dir / b_id
            snap_dir.mkdir(parents=True, exist_ok=True)
            final_specs: list[BundleArtifactSpec] = []
            for sp in tmp_specs:
                lp = self._from_rel_str(sp.live_rel_path)
                dst_s = snap_dir / f"{sp.artifact_key}__{lp.name}"
                atomic_copy_file(lp, dst_s)
                final_specs.append(
                    BundleArtifactSpec(sp.artifact_key, sp.live_rel_path, self._to_rel_str(dst_s), sp.sha256, sp.size_bytes)
                )
            body = {
                "bundle_id": b_id,
                "bundle_name": bundle_name,
                "artifacts": [s.to_dict() for s in final_specs],
                "parent_bundle_id": None,
                "status": "ACTIVE",
                "promoted_by": "baseline_init",
                "reason": reason,
                "metrics": dict(metrics or {}),
                "db_backup_path": None,
                "created_utc": datetime.now(timezone.utc).isoformat(),
            }
            return self._append_entry(entries, body)

    def promote_bundle(
        self,
        bundle_name: str,
        candidate_paths_by_key: Mapping[str, Path | str],
        live_paths_by_key: Mapping[str, Path | str],
        metrics: Mapping[str, Any] | None = None,
        promoted_by: str = "shadow_retrainer",
        reason: str = "shadow_gate_passed",
        sqlite_db_path: Path | str | None = None,
        conn: sqlite3.Connection | None = None,
        officer_id: int | None = None,
        complaint_id: int | None = None,
        max_size_bytes: int = DEFAULT_MAX_ARTIFACT_BYTES,
        simulate_mid_write_failure_idx: int | None = None,
    ) -> PromotionReceipt:
        """ACID all-or-nothing promotion of paired artifacts with rollback on mid-write crash."""
        if set(candidate_paths_by_key.keys()) != set(live_paths_by_key.keys()) or not live_paths_by_key:
            raise ValueError("candidate_paths_by_key and live_paths_by_key must have identical non-empty keys.")
        sorted_keys = sorted(live_paths_by_key.keys())

        with RegistryFileLock(self.lock_path):
            entries = self._read_ledger_raw()
            if entries:
                self._verify_chain(entries)

            # Validate EVERY candidate size and existence before touching live paths
            cand_meta: list[tuple[str, Path, Path, str, int]] = []
            for key in sorted_keys:
                cp = Path(candidate_paths_by_key[key])
                lp = Path(live_paths_by_key[key])
                if not cp.exists():
                    raise FileNotFoundError(f"Candidate artifact missing for '{key}': {cp}")
                sz = int(cp.stat().st_size)
                if sz >= int(max_size_bytes):
                    raise ValueError(f"Candidate artifact '{key}' exceeds {max_size_bytes} bytes: {sz}")
                cand_meta.append((key, cp, lp, compute_file_sha256(cp), sz))

            # Auto-snapshot current live baseline if not yet registered and live files exist
            active_prev: RegisteredBundleVersion | None = None
            states = self._latest_bundle_states(entries, bundle_name)
            active_list = [b for b in states.values() if b.status == "ACTIVE"]
            if active_list:
                active_prev = active_list[-1]
            elif all(Path(live_paths_by_key[k]).exists() for k in sorted_keys):
                seq0 = sum(1 for e in entries if e.get("bundle_name") == bundle_name) + 1
                tmp_sp = tuple(
                    BundleArtifactSpec(k, self._to_rel_str(Path(live_paths_by_key[k])), "", compute_file_sha256(live_paths_by_key[k]), int(Path(live_paths_by_key[k]).stat().st_size))
                    for k in sorted_keys
                )
                base_id = self._make_bundle_id(bundle_name, seq0, tmp_sp)
                base_dir = self.snapshots_dir / base_id
                base_dir.mkdir(parents=True, exist_ok=True)
                fin_sp: list[BundleArtifactSpec] = []
                for sp in tmp_sp:
                    lp = self._from_rel_str(sp.live_rel_path)
                    ds = base_dir / f"{sp.artifact_key}__{lp.name}"
                    atomic_copy_file(lp, ds)
                    fin_sp.append(BundleArtifactSpec(sp.artifact_key, sp.live_rel_path, self._to_rel_str(ds), sp.sha256, sp.size_bytes))
                active_prev = self._append_entry(
                    entries,
                    {
                        "bundle_id": base_id,
                        "bundle_name": bundle_name,
                        "artifacts": [s.to_dict() for s in fin_sp],
                        "parent_bundle_id": None,
                        "status": "ACTIVE",
                        "promoted_by": "auto_pre_promote_baseline",
                        "reason": "implicit_baseline_snapshot",
                        "metrics": {},
                        "db_backup_path": None,
                        "created_utc": datetime.now(timezone.utc).isoformat(),
                    },
                )

            db_backup_info: dict[str, Any] | None = None
            if sqlite_db_path is not None:
                db_backup_info = sqlite_hot_backup(sqlite_db_path, self.db_backups_dir, label=f"pre_{bundle_name}")

            # Stage candidate snapshots first
            seq = sum(1 for e in entries if e.get("bundle_name") == bundle_name) + 1
            cand_specs_tmp = tuple(BundleArtifactSpec(k, self._to_rel_str(lp), "", sha, sz) for k, _, lp, sha, sz in cand_meta)
            new_id = self._make_bundle_id(bundle_name, seq, cand_specs_tmp)
            snap_dir = self.snapshots_dir / new_id
            snap_dir.mkdir(parents=True, exist_ok=True)
            staged_specs: list[BundleArtifactSpec] = []
            for key, cp, lp, sha, sz in cand_meta:
                snap_p = snap_dir / f"{key}__{cp.name}"
                atomic_copy_file(cp, snap_p)
                staged_specs.append(BundleArtifactSpec(key, self._to_rel_str(lp), self._to_rel_str(snap_p), sha, sz))

            # Save emergency in-temp pre-promote copies for exact ACID rollback on mid-write failure
            with tempfile.TemporaryDirectory(prefix="cp_reg_pre_") as td_pre:
                pre_copies: dict[str, Path | None] = {}
                for key, _, lp, _, _ in cand_meta:
                    if lp.exists():
                        pk_copy = Path(td_pre) / f"{key}__{lp.name}"
                        atomic_copy_file(lp, pk_copy)
                        pre_copies[key] = pk_copy
                    else:
                        pre_copies[key] = None

                written_keys: list[str] = []
                try:
                    for idx, sp in enumerate(staged_specs):
                        if simulate_mid_write_failure_idx is not None and idx == int(simulate_mid_write_failure_idx):
                            raise IOError(f"Simulated mid-write crash at artifact index {idx} ({sp.artifact_key})")
                        atomic_copy_file(self._from_rel_str(sp.snapshot_rel_path), self._from_rel_str(sp.live_rel_path))
                        written_keys.append(sp.artifact_key)
                except Exception:
                    # Immediate ACID restore of every already-overwritten live file
                    for wk in written_keys:
                        prev_c = pre_copies[wk]
                        lp_target = Path(live_paths_by_key[wk])
                        if prev_c is not None and prev_c.exists():
                            atomic_copy_file(prev_c, lp_target)
                        elif lp_target.exists():
                            lp_target.unlink()
                    shutil.rmtree(snap_dir, ignore_errors=True)
                    raise

            now_utc = datetime.now(timezone.utc).isoformat()
            if active_prev is not None:
                arch_body = active_prev.to_dict()
                arch_body["status"] = "ARCHIVED"
                arch_body["reason"] = f"superseded_by:{new_id}"
                self._append_entry(entries, arch_body)

            new_entry = self._append_entry(
                entries,
                {
                    "bundle_id": new_id,
                    "bundle_name": bundle_name,
                    "artifacts": [s.to_dict() for s in staged_specs],
                    "parent_bundle_id": active_prev.bundle_id if active_prev is not None else None,
                    "status": "ACTIVE",
                    "promoted_by": promoted_by,
                    "reason": reason,
                    "metrics": dict(metrics or {}),
                    "db_backup_path": db_backup_info["backup_path"] if db_backup_info else None,
                    "created_utc": now_utc,
                },
            )
            self._record_sqlite_audit(
                conn,
                officer_id=officer_id,
                complaint_id=complaint_id,
                action_type="MODEL_BUNDLE_PROMOTED",
                old_val=active_prev.bundle_id if active_prev else "NONE",
                new_val=new_id,
                reason=reason,
            )
            return PromotionReceipt(
                bundle_id=new_id,
                bundle_name=bundle_name,
                parent_bundle_id=active_prev.bundle_id if active_prev else None,
                promoted_artifacts=tuple(s.to_dict() for s in staged_specs),
                db_backup=db_backup_info,
                entry_sha256=new_entry.entry_sha256,
                created_utc=now_utc,
            )

    def rollback_bundle(
        self,
        bundle_name: str,
        target_bundle_id: str | None = None,
        rolled_back_by: str = "admin_officer",
        reason: str = "manual_rollback",
        sqlite_db_path: Path | str | None = None,
        conn: sqlite3.Connection | None = None,
        officer_id: int | None = None,
        complaint_id: int | None = None,
    ) -> RollbackReceipt:
        """1-click atomic bundle rollback verifying every snapshot SHA-256 before restore."""
        with RegistryFileLock(self.lock_path):
            entries = self._read_ledger_raw()
            if not entries:
                raise ValueError(f"Registry ledger is empty; cannot rollback '{bundle_name}'.")
            self._verify_chain(entries)
            states = self._latest_bundle_states(entries, bundle_name)
            active_list = [b for b in states.values() if b.status == "ACTIVE"]
            if not active_list:
                raise ValueError(f"No ACTIVE bundle found for '{bundle_name}'.")
            current = active_list[-1]
            dest_id = current.parent_bundle_id if target_bundle_id is None else str(target_bundle_id)
            if not dest_id or dest_id not in states:
                raise ValueError(f"Target rollback bundle not found: {dest_id!r}")
            target = states[dest_id]

            # Verify EVERY snapshot SHA-256 before touching live paths
            for sp in target.artifacts:
                snap_p = self._from_rel_str(sp.snapshot_rel_path)
                if not snap_p.exists():
                    raise ValueError(f"Snapshot missing for rollback target '{dest_id}': {snap_p}")
                if compute_file_sha256(snap_p) != sp.sha256:
                    raise ValueError(f"Corrupted snapshot SHA-256 detected for '{dest_id}/{sp.artifact_key}'")

            db_backup_info: dict[str, Any] | None = None
            if sqlite_db_path is not None:
                db_backup_info = sqlite_hot_backup(sqlite_db_path, self.db_backups_dir, label=f"pre_rollback_{bundle_name}")

            for sp in target.artifacts:
                atomic_copy_file(self._from_rel_str(sp.snapshot_rel_path), self._from_rel_str(sp.live_rel_path))

            now_utc = datetime.now(timezone.utc).isoformat()
            rb_cur = current.to_dict()
            rb_cur["status"] = "ROLLED_BACK"
            rb_cur["reason"] = f"rolled_back_to:{dest_id}:{reason}"
            self._append_entry(entries, rb_cur)

            act_tgt = target.to_dict()
            act_tgt["status"] = "ACTIVE"
            act_tgt["promoted_by"] = rolled_back_by
            act_tgt["reason"] = reason
            act_tgt["created_utc"] = now_utc
            restored_ent = self._append_entry(entries, act_tgt)

            self._record_sqlite_audit(
                conn,
                officer_id=officer_id,
                complaint_id=complaint_id,
                action_type="MODEL_BUNDLE_ROLLED_BACK",
                old_val=current.bundle_id,
                new_val=target.bundle_id,
                reason=reason,
            )
            return RollbackReceipt(
                bundle_name=bundle_name,
                rolled_back_from_id=current.bundle_id,
                restored_to_id=target.bundle_id,
                restored_artifacts=tuple(s.to_dict() for s in target.artifacts),
                db_backup=db_backup_info,
                entry_sha256=restored_ent.entry_sha256,
                created_utc=now_utc,
            )

    def register_initial_baseline(
        self,
        bundle_name: str,
        live_path: Path | str,
        artifact_key: str = "model",
        metrics: Mapping[str, Any] | None = None,
    ) -> RegisteredBundleVersion:
        return self.register_initial_bundle(bundle_name, {artifact_key: Path(live_path)}, metrics=metrics)

    def promote_artifact(
        self,
        bundle_name: str,
        candidate_path: Path | str,
        live_path: Path | str,
        artifact_key: str = "model",
        **kwargs: Any,
    ) -> PromotionReceipt:
        return self.promote_bundle(bundle_name, {artifact_key: Path(candidate_path)}, {artifact_key: Path(live_path)}, **kwargs)

    def rollback_artifact(self, bundle_name: str, **kwargs: Any) -> RollbackReceipt:
        return self.rollback_bundle(bundle_name, **kwargs)

    def verify_registry_integrity(self) -> dict[str, Any]:
        """Verify entire ledger hash chain AND every snapshot file SHA-256 on disk."""
        errors: list[str] = []
        entries: list[dict[str, Any]] = []
        if self.ledger_path.exists():
            try:
                entries = self._read_ledger_raw()
                self._verify_chain(entries)
            except Exception as exc:
                errors.append(str(exc))

        checked_snaps = 0
        seen_snaps: set[str] = set()
        for ent in entries:
            for sp_raw in ent.get("artifacts", []):
                sp = BundleArtifactSpec.from_dict(sp_raw)
                if sp.snapshot_rel_path in seen_snaps:
                    continue
                seen_snaps.add(sp.snapshot_rel_path)
                checked_snaps += 1
                fp = self._from_rel_str(sp.snapshot_rel_path)
                if not fp.exists():
                    errors.append(f"Missing snapshot file: {fp}")
                elif compute_file_sha256(fp) != sp.sha256:
                    errors.append(f"SHA-256 mismatch on snapshot: {fp}")

        return _json_safe(
            {
                "integrity_ok": len(errors) == 0,
                "entry_count": len(entries),
                "snapshots_checked": checked_snaps,
                "errors": errors,
            }
        )
