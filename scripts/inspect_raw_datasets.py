"""Inspect raw dataset files in data/raw/ and report sizes, SHA-256 hashes, shapes, and nulls."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import RAW_DIR
from core.guards import assert_read_allowed, safe_read_csv

SUPPORTED_EXTENSIONS: tuple[str, ...] = (".csv", ".json", ".jsonl", ".parquet")
CHUNK_SIZE_BYTES: int = 1024 * 1024


def compute_sha256(file_path: Path) -> str:
    """Compute hex SHA-256 digest of a file using streaming reads."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(CHUNK_SIZE_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def load_tabular_file(file_path: Path) -> pd.DataFrame:
    """Load a supported raw dataset file into a pandas DataFrame."""
    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        return safe_read_csv(file_path, allow_locked_test=False)
    if suffix == ".jsonl":
        return pd.read_json(file_path, lines=True)
    if suffix == ".json":
        with file_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if isinstance(payload, list):
            return pd.DataFrame(payload)
        if isinstance(payload, dict):
            return pd.json_normalize(payload)
        raise ValueError(f"Unsupported JSON root type {type(payload).__name__} in {file_path.name}")
    if suffix == ".parquet":
        return pd.read_parquet(file_path)
    raise ValueError(f"Unsupported extension: {suffix}")


def inspect_directory(raw_dir: Path) -> int:
    """Scan raw_dir for supported dataset files and print inspection summaries."""
    assert_read_allowed(raw_dir, allow_locked_test=False)
    resolved_raw = raw_dir.resolve()

    if not resolved_raw.exists():
        print(f"Raw directory does not exist: {resolved_raw}")
        return 0

    candidates = sorted(
        p for p in resolved_raw.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not candidates:
        print(f"No dataset files ({', '.join(SUPPORTED_EXTENSIONS)}) found in {resolved_raw}.")
        return 0

    print(f"Found {len(candidates)} dataset file(s) in {resolved_raw}:\n")
    for file_path in candidates:
        rel_name = file_path.relative_to(resolved_raw).as_posix()
        size_mb = file_path.stat().st_size / (1024 * 1024)
        sha256 = compute_sha256(file_path)

        print(f"File: {rel_name}")
        print(f"  Size (MB): {size_mb:.4f}")
        print(f"  SHA-256:   {sha256}")

        try:
            df = load_tabular_file(file_path)
        except Exception as exc:
            print(f"  Read error: {type(exc).__name__}: {exc}\n")
            continue

        null_counts = {str(col): int(df[col].isna().sum()) for col in df.columns}
        print(f"  Rows:      {len(df)}")
        print(f"  Columns:   {list(df.columns)}")
        print(f"  Nulls:     {null_counts}\n")

    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for raw dataset inspection."""
    parser = argparse.ArgumentParser(
        description="Inspect raw dataset files in data/raw/ and report hashes, schemas, and nulls."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=RAW_DIR,
        help="Directory containing raw datasets (default: data/raw/).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    return inspect_directory(args.raw_dir)


if __name__ == "__main__":
    raise SystemExit(main())
