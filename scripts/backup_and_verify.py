"""Complaint Pulse v3.9 — Online SQLite Backup, Cryptographic Verifier & Retention Manager.

Uses Python's sqlite3 Online Backup API (`conn.backup()`) so WAL-active live databases
can be snapshotted safely without downtime, then runs 5 fail-closed verification checks:
  1. PRAGMA integrity_check == "ok"
  2. PRAGMA foreign_key_check == 0 violations
  3. 0 plaintext '@' emails in ticket_enterprise_meta.sender_original (and any sender_raw)
  4. Active SQLite audit immutability triggers (trg_audit_no_update, trg_audit_no_delete, ...)
  5. Valid HMAC-SHA256 audit hash chain (intact == True, hmac_verified == True)

Automatically enforces rolling snapshot retention (default keep=7) inside data/.backups/.
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api.security import verify_audit_chain

DEFAULT_DB_PATH = Path(
    os.environ.get("CP_API_DB_PATH", str(PROJECT_ROOT / "data" / "complaint_pulse_live.db"))
)
DEFAULT_BACKUP_DIR = PROJECT_ROOT / "data" / ".backups"
DEFAULT_KEEP = 7

REQUIRED_TRIGGERS = (
    "trg_audit_no_update",
    "trg_audit_no_delete",
    "trg_sec_audit_no_update",
    "trg_sec_audit_no_delete",
)


def create_online_backup(src_db: Path, backup_dir: Path) -> Path:
    if not src_db.is_file():
        raise FileNotFoundError(f"Source SQLite database not found: {src_db}")
    backup_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    dst_db = backup_dir / f"cp_backup_{ts}.db"

    src_conn = sqlite3.connect(str(src_db), timeout=15.0)
    dst_conn = sqlite3.connect(str(dst_db), timeout=15.0)
    try:
        with dst_conn:
            src_conn.backup(dst_conn, pages=256, sleep=0.01)
    finally:
        dst_conn.close()
        src_conn.close()
    return dst_db


def prune_old_backups(backup_dir: Path, keep: int = DEFAULT_KEEP) -> tuple[int, list[str]]:
    """Keep only the newest `keep` timestamped `cp_backup_*.db` snapshots."""
    keep_n = max(1, int(keep))
    snaps = sorted(
        backup_dir.glob("cp_backup_*.db"),
        key=lambda p: (p.stat().st_mtime, p.name),
        reverse=True,
    )
    pruned: list[str] = []
    for old in snaps[keep_n:]:
        try:
            old.unlink()
            pruned.append(old.name)
        except OSError:
            pass
    retained = min(len(snaps), keep_n)
    return retained, pruned


def verify_backup(backup_db: Path) -> tuple[bool, list[tuple[str, bool, str]]]:
    checks: list[tuple[str, bool, str]] = []
    conn = sqlite3.connect(f"file:{backup_db.as_posix()}?mode=ro", uri=True, timeout=10.0)
    conn.row_factory = sqlite3.Row
    try:
        # 1. PRAGMA integrity_check
        ic_rows = [str(r[0]) for r in conn.execute("PRAGMA integrity_check;").fetchall()]
        ic_ok = ic_rows == ["ok"]
        checks.append(("PRAGMA integrity_check == ok", ic_ok, f"result={ic_rows}"))

        # 2. PRAGMA foreign_key_check
        fk_rows = conn.execute("PRAGMA foreign_key_check;").fetchall()
        fk_ok = len(fk_rows) == 0
        checks.append(("PRAGMA foreign_key_check == 0", fk_ok, f"violations={len(fk_rows)}"))

        # 3. Zero plaintext '@' emails in sender_original / sender_raw
        tables = {
            str(r[0])
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table';"
            ).fetchall()
        }
        plain_count = 0
        enc_count = 0
        scanned_cols: list[str] = []
        for tbl in sorted(tables):
            cols = [str(r[1]) for r in conn.execute(f"PRAGMA table_info({tbl});").fetchall()]
            for col in ("sender_original", "sender_raw"):
                if col in cols:
                    scanned_cols.append(f"{tbl}.{col}")
                    plain_count += int(
                        conn.execute(
                            f"SELECT COUNT(*) FROM {tbl} WHERE {col} LIKE '%@%' AND {col} NOT LIKE 'enc:v1:%';"
                        ).fetchone()[0]
                    )
                    enc_count += int(
                        conn.execute(
                            f"SELECT COUNT(*) FROM {tbl} WHERE {col} LIKE 'enc:v1:%';"
                        ).fetchone()[0]
                    )
        pii_ok = bool(scanned_cols) and plain_count == 0
        checks.append(
            (
                "Zero plaintext '@' emails in encrypted sender columns",
                pii_ok,
                f"cols={scanned_cols} encrypted={enc_count} plaintext={plain_count}",
            )
        )

        # 4. Active immutability triggers
        present_triggers = {
            str(r[0])
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='trigger';"
            ).fetchall()
        }
        missing_triggers = [t for t in REQUIRED_TRIGGERS if t not in present_triggers]
        trig_ok = len(missing_triggers) == 0
        checks.append(
            (
                "Active audit immutability triggers",
                trig_ok,
                f"present={sorted(t for t in REQUIRED_TRIGGERS if t in present_triggers)} missing={missing_triggers}",
            )
        )

        # 5. Valid HMAC-SHA256 audit chain
        audit_res = verify_audit_chain(conn)
        hmac_ok = bool(audit_res.get("intact")) and bool(audit_res.get("hmac_verified"))
        checks.append(
            (
                "HMAC-SHA256 audit hash chain intact",
                hmac_ok,
                f"events={audit_res.get('total_events')} intact={audit_res.get('intact')} hmac={audit_res.get('hmac_verified')}",
            )
        )
    finally:
        conn.close()

    all_ok = all(ok for _, ok, _ in checks)
    return all_ok, checks


def main() -> int:
    parser = argparse.ArgumentParser(description="Online SQLite backup, cryptographic verifier & retention.")
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--backup-dir", type=Path, default=DEFAULT_BACKUP_DIR)
    parser.add_argument("--keep", type=int, default=DEFAULT_KEEP, help="Max cp_backup_*.db snapshots to retain")
    args = parser.parse_args()

    print("=" * 72)
    print("COMPLAINT PULSE v3.9 — ONLINE SQLITE BACKUP & INTEGRITY VERIFIER")
    print("=" * 72)

    backup_dir = args.backup_dir.resolve()
    backup_path = create_online_backup(args.db_path.resolve(), backup_dir)
    size_kb = backup_path.stat().st_size / 1024.0
    print(f"Snapshot created: {backup_path} ({size_kb:.1f} KB)")

    all_ok, checks = verify_backup(backup_path)
    passed = 0
    for name, ok, detail in checks:
        tag = "PASS" if ok else "FAIL"
        if ok:
            passed += 1
        print(f"  [{tag}] {name} — {detail}")

    retained, pruned = prune_old_backups(backup_dir, keep=args.keep)
    print(f"  [INFO] Retention policy (keep={args.keep}): retained={retained} pruned={len(pruned)}")

    print("=" * 72)
    print(f"BACKUP VERIFICATION: {passed}/{len(checks)} PASSED | STATUS={'OK' if all_ok else 'FAILED'}")
    print("=" * 72)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
