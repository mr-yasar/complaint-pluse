"""CLI tool to deduplicate a curated complaint corpus and write an audit log."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import RESULTS_TABLES_DIR
from core.dedup import remove_near_duplicates
from core.guards import assert_read_allowed, safe_read_csv


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for corpus deduplication."""
    parser = argparse.ArgumentParser(
        description="Remove exact and TF-IDF near-duplicate emails prior to splitting."
    )
    parser.add_argument("--input", type=Path, required=True, help="Input dataset CSV path.")
    parser.add_argument("--output", type=Path, required=True, help="Deduplicated output CSV path.")
    parser.add_argument(
        "--dropped-log",
        type=Path,
        default=RESULTS_TABLES_DIR / "dropped_duplicates.csv",
        help="Audit CSV path for dropped duplicates (default: results/tables/dropped_duplicates.csv).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.92,
        help="Cosine similarity threshold for near-duplicate removal (default: 0.92).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run deduplication pipeline and persist clean corpus + dropped duplicate log."""
    args = parse_args(argv)
    assert_read_allowed(args.input, allow_locked_test=False)
    assert_read_allowed(args.output, allow_locked_test=False)
    assert_read_allowed(args.dropped_log, allow_locked_test=False)

    if not args.input.exists():
        print(f"Error: input file not found: {args.input}", file=sys.stderr)
        return 1

    df = safe_read_csv(
        args.input,
        allow_locked_test=False,
        dtype={"email_id": str, "template_id": str, "sub_issue_id": str},
        keep_default_na=True,
    )
    clean_df, dropped_df = remove_near_duplicates(df, threshold=args.threshold)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.dropped_log.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(args.output, index=False, encoding="utf-8", lineterminator="\n")
    dropped_df.to_csv(args.dropped_log, index=False, encoding="utf-8", lineterminator="\n")

    exact_count = int((dropped_df["reason"] == "EXACT").sum()) if len(dropped_df) else 0
    near_count = int((dropped_df["reason"] == "NEAR_DUP").sum()) if len(dropped_df) else 0
    print(
        f"Deduplication complete: input={len(df)}, kept={len(clean_df)}, "
        f"dropped={len(dropped_df)} (EXACT={exact_count}, NEAR_DUP={near_count})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
