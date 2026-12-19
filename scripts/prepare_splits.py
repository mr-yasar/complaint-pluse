"""Prepare leakage-free splits, PII dev/final splits, and read-only locked test manifest."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import (
    ALL_CLASSES,
    LOCKED_TEST_DIR,
    PII_EVAL_DIR,
    RESULTS_TABLES_DIR,
    SPLITS_DIR,
)
from core.data_validator import (
    ValidationReport,
    validate_canonical_df,
    validate_core_suite,
    validate_pii_entities_column,
    validate_pii_suite,
    validate_skewed_suite,
)
from core.guards import safe_read_csv
from core.seeds import DEFAULT_SEED
from core.splitter import split_pii_dev_final, stratified_group_split_70_15_15, write_manifest


def _load_csv(path: Path) -> pd.DataFrame:
    """Load CSV via firewall preserving string identifiers and PII JSON strings."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset CSV not found: {path}")
    return safe_read_csv(
        path,
        allow_locked_test=False,
        dtype={
            "email_id": str,
            "template_id": str,
            "sub_issue_id": str,
            "pii_entities_json": str,
        },
        keep_default_na=True,
    )


def _validate_pii_canonical(pii_df: pd.DataFrame) -> ValidationReport:
    """Validate canonical schema plus PII entity JSON schema and substring grounding."""
    report = validate_canonical_df(pii_df, "pii_suite")
    errors = list(report.errors)
    pii_errors, total_entities = validate_pii_entities_column(pii_df, "pii_suite")
    errors.extend(pii_errors)
    summary = dict(report.summary)
    summary["total_pii_entities"] = total_entities
    return ValidationReport(
        passed=len(errors) == 0,
        errors=errors,
        warnings=list(report.warnings),
        summary=summary,
    )


def _build_split_summary(split_frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Build per-split, per-department count summary table."""
    rows: list[dict[str, object]] = []
    for split_name, frame in split_frames.items():
        dept_counts = frame["department"].value_counts().to_dict() if len(frame) > 0 else {}
        row: dict[str, object] = {"split_name": split_name, "total": int(len(frame))}
        for dept in ALL_CLASSES:
            row[dept] = int(dept_counts.get(dept, 0))
        rows.append(row)
    return pd.DataFrame(rows)


def prepare_splits(
    *,
    core_path: Path,
    skewed_path: Path,
    pii_path: Path,
    splits_dir: Path = SPLITS_DIR,
    pii_eval_dir: Path = PII_EVAL_DIR,
    locked_dir: Path = LOCKED_TEST_DIR,
    results_dir: Path = RESULTS_TABLES_DIR,
    seed: int = DEFAULT_SEED,
    skip_suite_counts: bool = False,
    lock_readonly: bool = True,
) -> int:
    """Validate curated inputs, generate splits, seal locked_test, and export summary."""
    core_df = _load_csv(core_path)
    skewed_df = _load_csv(skewed_path)
    pii_df = _load_csv(pii_path)

    if skip_suite_counts:
        reports = [
            validate_canonical_df(core_df, "core_suite"),
            validate_canonical_df(skewed_df, "skewed_suite"),
            _validate_pii_canonical(pii_df),
        ]
    else:
        reports = [
            validate_core_suite(core_df),
            validate_skewed_suite(skewed_df),
            validate_pii_suite(pii_df),
        ]

    failed_reports = [r for r in reports if not r.passed]
    if failed_reports:
        for rep in failed_reports:
            for err in rep.errors:
                print(f"VALIDATION ERROR: {err}", file=sys.stderr)
        return 1

    train_df, val_df, test_balanced_df = stratified_group_split_70_15_15(core_df, seed=seed)
    pii_dev_df, pii_final_df = split_pii_dev_final(pii_df, seed=seed)
    test_skewed_df = skewed_df.sort_values("email_id", ascending=True, kind="mergesort").reset_index(
        drop=True
    )

    splits_dir.mkdir(parents=True, exist_ok=True)
    pii_eval_dir.mkdir(parents=True, exist_ok=True)
    locked_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(splits_dir / "train.csv", index=False, lineterminator="\n")
    val_df.to_csv(splits_dir / "val.csv", index=False, lineterminator="\n")
    pii_dev_df.to_csv(pii_eval_dir / "pii_dev_100.csv", index=False, lineterminator="\n")

    locked_filenames = ["test_balanced.csv", "test_skewed.csv", "pii_final_100.csv"]
    test_balanced_df.to_csv(locked_dir / "test_balanced.csv", index=False, lineterminator="\n")
    test_skewed_df.to_csv(locked_dir / "test_skewed.csv", index=False, lineterminator="\n")
    pii_final_df.to_csv(locked_dir / "pii_final_100.csv", index=False, lineterminator="\n")

    manifest_path = write_manifest(locked_dir, locked_filenames)

    if lock_readonly:
        for fname in locked_filenames:
            os.chmod(locked_dir / fname, 0o444)
        os.chmod(manifest_path, 0o444)

    summary_df = _build_split_summary(
        {
            "train": train_df,
            "val": val_df,
            "test_balanced": test_balanced_df,
            "test_skewed": test_skewed_df,
            "pii_dev_100": pii_dev_df,
            "pii_final_100": pii_final_df,
        }
    )
    summary_df.to_csv(results_dir / "split_summary.csv", index=False, lineterminator="\n")
    print(f"Splits prepared and sealed in {locked_dir}; summary written to {results_dir / 'split_summary.csv'}")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for split preparation and sealing."""
    parser = argparse.ArgumentParser(
        description="Split curated datasets 70/15/15 by template groups and seal locked_test."
    )
    parser.add_argument("--core", type=Path, required=True, help="Curated core suite CSV.")
    parser.add_argument("--skewed", type=Path, required=True, help="Curated skewed suite CSV.")
    parser.add_argument("--pii", type=Path, required=True, help="Curated PII suite CSV.")
    parser.add_argument("--splits-dir", type=Path, default=SPLITS_DIR)
    parser.add_argument("--pii-eval-dir", type=Path, default=PII_EVAL_DIR)
    parser.add_argument("--locked-dir", type=Path, default=LOCKED_TEST_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_TABLES_DIR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--skip-suite-counts",
        action="store_true",
        help="Run canonical schema validation without requiring exact 2000/500/200 row totals.",
    )
    parser.add_argument(
        "--lock-readonly",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Set read-only permissions (0o444) on locked CSVs and MANIFEST.sha256 (default: True).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    return prepare_splits(
        core_path=args.core,
        skewed_path=args.skewed,
        pii_path=args.pii,
        splits_dir=args.splits_dir,
        pii_eval_dir=args.pii_eval_dir,
        locked_dir=args.locked_dir,
        results_dir=args.results_dir,
        seed=args.seed,
        skip_suite_counts=args.skip_suite_counts,
        lock_readonly=args.lock_readonly,
    )


if __name__ == "__main__":
    raise SystemExit(main())
