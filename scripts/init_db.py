"""CLI tool to initialize or reset the Complaint Pulse SQLite database."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.db import get_schema_counts, init_database


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for SQLite database initialization."""
    parser = argparse.ArgumentParser(
        description="Initialize Complaint Pulse SQLite database with WAL, FK ON, and audit triggers."
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=None,
        help="Optional target SQLite database path (defaults to settings.DB_PATH).",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete existing database and WAL/SHM files before recreating schema.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Initialize SQLite schema and report table, trigger, and index counts."""
    args = parse_args(argv)
    db_file = init_database(db_path=args.db_path, reset=args.reset)
    counts = get_schema_counts(db_file)
    print(
        f"Database ready at {db_file}: "
        f"{counts['tables']} tables, {counts['triggers']} triggers, {counts['indexes']} indexes"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
