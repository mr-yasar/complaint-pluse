"""Export blind dual-annotation CSVs and private scoring key from a curated corpus."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import PROCESSED_DIR
from core.guards import assert_read_allowed, safe_read_csv
from core.seeds import DEFAULT_SEED, set_global_seed

PILOT_COLUMNS: list[str] = [
    "email_id",
    "subject",
    "body",
    "annotator2_department",
    "annotator2_priority",
    "annotator2_notes",
]
BLIND_DEPT_COLUMNS: list[str] = [
    "email_id",
    "subject",
    "body",
    "annotator2_department",
    "annotator2_is_multi_issue",
    "annotator2_notes",
]
BLIND_PRIORITY_COLUMNS: list[str] = [
    "email_id",
    "subject",
    "body",
    "annotator2_priority",
    "annotator2_notes",
]
KEY_COLUMNS: list[str] = [
    "email_id",
    "department",
    "priority_level",
    "is_multi_issue",
]


def _stratified_sample(
    df: pd.DataFrame,
    stratify_col: str,
    n_samples: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Draw an exact-size stratified sample deterministically without replacement."""
    if n_samples < 0:
        raise ValueError(f"Sample size must be non-negative, got {n_samples}.")
    if n_samples == 0:
        return df.iloc[0:0].copy().reset_index(drop=True)
    if n_samples > len(df):
        raise ValueError(
            f"Requested {n_samples} stratified rows, but only {len(df)} available."
        )

    ordered = df.sort_values("email_id", ascending=True, kind="mergesort").reset_index(drop=True)
    if ordered[stratify_col].isna().any():
        raise ValueError(f"Column '{stratify_col}' contains null values and cannot be stratified.")
    groups: dict[str, list[int]] = {}
    for idx, key in enumerate(ordered[stratify_col].astype(str).str.strip().tolist()):
        groups.setdefault(key, []).append(idx)

    total = len(ordered)
    sorted_keys = sorted(groups.keys())
    ideals = {k: (n_samples * len(groups[k]) / total) for k in sorted_keys}
    quotas = {k: min(len(groups[k]), int(np.floor(ideals[k]))) for k in sorted_keys}

    remaining = n_samples - sum(quotas.values())
    if remaining > 0:
        by_remainder = sorted(
            sorted_keys,
            key=lambda k: (-(ideals[k] - quotas[k]), k),
        )
        while remaining > 0:
            progressed = False
            for k in by_remainder:
                if quotas[k] < len(groups[k]):
                    quotas[k] += 1
                    remaining -= 1
                    progressed = True
                    if remaining == 0:
                        break
            if not progressed:
                break

    chosen_indices: list[int] = []
    for k in sorted_keys:
        quota = quotas[k]
        if quota > 0:
            pool = np.array(groups[k], dtype=int)
            picked = rng.choice(pool, size=quota, replace=False)
            chosen_indices.extend(int(i) for i in picked)

    rng.shuffle(chosen_indices)
    return ordered.iloc[chosen_indices].reset_index(drop=True)


def _format_blind_frame(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Project only blind text columns plus empty annotator2 response columns."""
    out = pd.DataFrame({"email_id": df["email_id"], "subject": df["subject"], "body": df["body"]})
    for col in columns:
        if col not in out.columns:
            out[col] = ""
    return out[columns]


def export_dual_annotation(
    input_path: Path,
    out_dir: Path = PROCESSED_DIR,
    pilot_size: int = 50,
    dept_size: int = 400,
    priority_size: int = 80,
    seed: int = DEFAULT_SEED,
) -> dict[str, Path]:
    """Generate pilot, blind department, blind priority CSVs and private scoring key."""
    assert_read_allowed(input_path, allow_locked_test=False)
    assert_read_allowed(out_dir, allow_locked_test=False)

    if not input_path.exists():
        raise FileNotFoundError(f"Input curated CSV not found: {input_path}")

    set_global_seed(seed)
    rng = np.random.default_rng(seed)

    df = safe_read_csv(
        input_path,
        allow_locked_test=False,
        dtype={
            "email_id": str,
            "template_id": str,
            "sub_issue_id": str,
            "department": str,
            "priority_level": str,
            "subject": str,
            "body": str,
        },
        keep_default_na=True,
    )
    required_cols = {"email_id", "subject", "body", "department", "priority_level", "is_multi_issue"}
    missing_cols = sorted(required_cols - set(df.columns))
    if missing_cols:
        raise ValueError(f"Input dataset missing required columns: {missing_cols}")

    if df["email_id"].isna().any() or any(str(v).strip() == "" for v in df["email_id"].tolist()):
        raise ValueError("Input dataset contains null or blank email_id values.")
    if df["email_id"].duplicated().any():
        raise ValueError("Input dataset contains duplicate email_id values.")
    if df["department"].isna().any():
        raise ValueError("Input dataset contains null department values.")

    pilot_df = _stratified_sample(df, "department", pilot_size, rng)
    pilot_ids = set(pilot_df["email_id"].tolist())

    remaining_df = df.loc[~df["email_id"].isin(pilot_ids)].reset_index(drop=True)
    blind_dept_source = _stratified_sample(remaining_df, "department", dept_size, rng)

    it_blind_pool = blind_dept_source.loc[blind_dept_source["department"] != "NON_IT"].reset_index(
        drop=True
    )
    blind_priority_source = _stratified_sample(it_blind_pool, "department", priority_size, rng)

    out_dir.mkdir(parents=True, exist_ok=True)
    pilot_path = out_dir / "pilot_50.csv"
    dept_path = out_dir / "blind_400_dept.csv"
    priority_path = out_dir / "blind_80_priority.csv"
    key_path = out_dir / "_dual_annotation_key.csv"

    _format_blind_frame(pilot_df, PILOT_COLUMNS).to_csv(
        pilot_path, index=False, encoding="utf-8", lineterminator="\n"
    )
    _format_blind_frame(blind_dept_source, BLIND_DEPT_COLUMNS).to_csv(
        dept_path, index=False, encoding="utf-8", lineterminator="\n"
    )
    _format_blind_frame(blind_priority_source, BLIND_PRIORITY_COLUMNS).to_csv(
        priority_path, index=False, encoding="utf-8", lineterminator="\n"
    )

    key_df = (
        pd.concat([pilot_df[KEY_COLUMNS], blind_dept_source[KEY_COLUMNS]], ignore_index=True)
        .drop_duplicates(subset=["email_id"])
        .sort_values("email_id", ascending=True, kind="mergesort")
        .reset_index(drop=True)
    )
    key_df.to_csv(key_path, index=False, encoding="utf-8", lineterminator="\n")

    return {
        "pilot": pilot_path,
        "blind_dept": dept_path,
        "blind_priority": priority_path,
        "key": key_path,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for blind dual-annotation export."""
    parser = argparse.ArgumentParser(
        description="Export stratified pilot and blind dual-annotation CSVs plus scoring key."
    )
    parser.add_argument("--input", type=Path, required=True, help="Curated core dataset CSV.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROCESSED_DIR,
        help="Output directory for exported CSVs (default: data/processed).",
    )
    parser.add_argument("--pilot-size", type=int, default=50, help="Pilot sample size (default: 50).")
    parser.add_argument(
        "--dept-size", type=int, default=400, help="Blind department sample size (default: 400)."
    )
    parser.add_argument(
        "--priority-size",
        type=int,
        default=80,
        help="Blind IT-only priority sample size (default: 80).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="RNG seed (default: 42).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    outputs = export_dual_annotation(
        input_path=args.input,
        out_dir=args.out_dir,
        pilot_size=args.pilot_size,
        dept_size=args.dept_size,
        priority_size=args.priority_size,
        seed=args.seed,
    )
    print("Exported dual-annotation artifacts:")
    for name, path in outputs.items():
        print(f"  {name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
