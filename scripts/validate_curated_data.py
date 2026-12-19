"""CLI tool to validate curated Core, Skewed, and PII dataset suites."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.data_validator import (
    ValidationReport,
    validate_core_suite,
    validate_pii_suite,
    validate_skewed_suite,
)
from core.guards import assert_read_allowed, safe_read_csv


def _load_curated_file(path: Path) -> pd.DataFrame:
    """Load CSV or JSONL curated dataset preserving string identifiers."""
    assert_read_allowed(path, allow_locked_test=False)
    if not path.exists():
        raise FileNotFoundError(f"Curated dataset file not found: {path}")

    str_cols = {
        "email_id": str,
        "template_id": str,
        "sub_issue_id": str,
        "pii_entities_json": str,
    }
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return safe_read_csv(path, allow_locked_test=False, dtype=str_cols, keep_default_na=True)
    if suffix == ".jsonl":
        return pd.read_json(path, lines=True, dtype=str_cols)
    raise ValueError(f"Unsupported curated dataset format '{suffix}' for {path}")


def _print_report(label: str, path: Path, report: ValidationReport) -> None:
    """Print human-readable validation report summary, warnings, and errors."""
    status = "PASSED" if report.passed else "FAILED"
    print(f"[{label}] {path} -> {status}")
    print(f"  Summary: {report.summary}")
    for warning in report.warnings:
        print(f"  WARNING: {warning}")
    for err in report.errors:
        print(f"  ERROR: {err}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for curated dataset validation."""
    parser = argparse.ArgumentParser(
        description="Validate curated Core, Skewed, and PII suites against canonical rules."
    )
    parser.add_argument("--core", type=Path, default=None, help="Path to Core suite CSV/JSONL.")
    parser.add_argument("--skewed", type=Path, default=None, help="Path to Skewed suite CSV/JSONL.")
    parser.add_argument("--pii", type=Path, default=None, help="Path to PII suite CSV/JSONL.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Validate requested suites and return 0 if all pass, 1 otherwise."""
    args = parse_args(argv)
    targets: list[tuple[str, Path, Callable[[pd.DataFrame], ValidationReport]]] = []
    if args.core is not None:
        targets.append(("CORE", args.core, validate_core_suite))
    if args.skewed is not None:
        targets.append(("SKEWED", args.skewed, validate_skewed_suite))
    if args.pii is not None:
        targets.append(("PII", args.pii, validate_pii_suite))

    if not targets:
        print("Error: provide at least one of --core, --skewed, or --pii.", file=sys.stderr)
        return 1

    all_passed = True
    for label, path, validator in targets:
        try:
            df = _load_curated_file(path)
            report = validator(df)
        except Exception as exc:
            print(f"[{label}] {path} -> FAILED ({type(exc).__name__}: {exc})")
            all_passed = False
            continue

        _print_report(label, path, report)
        if not report.passed:
            all_passed = False

    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
