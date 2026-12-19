"""Leakage-free template-grouped splitting, PII splitting, and SHA-256 manifest sealing."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config.settings import IT_DEPARTMENTS
from core.seeds import DEFAULT_SEED, set_global_seed

SPLIT_RATIOS: dict[str, float] = {"train": 0.70, "val": 0.15, "test": 0.15}
SPLIT_NAMES: tuple[str, ...] = ("train", "val", "test")
CHUNK_SIZE_BYTES: int = 65536


def _is_nonempty(value: Any) -> bool:
    """Return True if value is non-null and non-blank when stripped."""
    if value is None or pd.isna(value):
        return False
    return str(value).strip() != ""


def _nonempty_set(series: pd.Series) -> set[str]:
    """Extract set of non-empty stripped strings from a Series."""
    return {str(v).strip() for v in series.tolist() if _is_nonempty(v)}


def assign_group_keys(df: pd.DataFrame) -> pd.Series:
    """Assign grouping keys: 'TPL::<template_id>' if non-empty, else 'ID::<email_id>'."""
    keys: list[str] = []
    for tpl, eid in zip(df["template_id"].tolist(), df["email_id"].tolist()):
        if _is_nonempty(tpl):
            keys.append(f"TPL::{str(tpl).strip()}")
        elif _is_nonempty(eid):
            keys.append(f"ID::{str(eid).strip()}")
        else:
            raise ValueError("email_id cannot be null or blank when template_id is empty.")
    return pd.Series(keys, index=df.index, dtype="object")


def stratified_group_split_70_15_15(
    df: pd.DataFrame,
    seed: int = DEFAULT_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split canonical corpus 70/15/15 by template groups with strict unseen novelty isolation."""
    required = {"email_id", "department", "template_id", "sub_issue_id", "novelty_split_tag"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"DataFrame missing required columns for splitting: {missing}")

    if len(df) == 0:
        empty = df.copy().reset_index(drop=True)
        return empty, empty.copy(), empty.copy()

    set_global_seed(seed)
    rng = np.random.default_rng(seed)

    if df["email_id"].isna().any() or any(not _is_nonempty(v) for v in df["email_id"].tolist()):
        raise ValueError("DataFrame contains null or blank email_id value(s).")
    if df["department"].isna().any() or any(not _is_nonempty(v) for v in df["department"].tolist()):
        raise ValueError("DataFrame contains null or blank department value(s).")
    if df["novelty_split_tag"].isna().any():
        raise ValueError("DataFrame contains null novelty_split_tag value(s).")

    allowed_tags = {"KNOWN", "VAL_UNSEEN", "TEST_UNSEEN"}
    actual_tags = {str(v).strip() for v in df["novelty_split_tag"].tolist()}
    unknown_tags = sorted(actual_tags - allowed_tags)
    if unknown_tags:
        raise ValueError(f"Unknown novelty_split_tag value(s): {unknown_tags}")

    val_unseen_df = df.loc[df["novelty_split_tag"] == "VAL_UNSEEN"].copy()
    test_unseen_df = df.loc[df["novelty_split_tag"] == "TEST_UNSEEN"].copy()
    known_df = df.loc[df["novelty_split_tag"] == "KNOWN"].copy()

    non_it_unseen = df.loc[
        df["novelty_split_tag"].isin(("VAL_UNSEEN", "TEST_UNSEEN"))
        & (~df["department"].isin(IT_DEPARTMENTS))
    ]
    if len(non_it_unseen) > 0:
        raise ValueError(
            "Unseen novelty tags ('VAL_UNSEEN', 'TEST_UNSEEN') are forbidden on NON_IT rows."
        )

    val_unseen_subs = _nonempty_set(val_unseen_df["sub_issue_id"])
    test_unseen_subs = _nonempty_set(test_unseen_df["sub_issue_id"])
    sub_overlap = sorted(val_unseen_subs & test_unseen_subs)
    if sub_overlap:
        raise ValueError(
            f"sub_issue_id overlap between VAL_UNSEEN and TEST_UNSEEN: {sub_overlap[:5]}"
        )

    val_unseen_tpls = _nonempty_set(val_unseen_df["template_id"])
    test_unseen_tpls = _nonempty_set(test_unseen_df["template_id"])
    tpl_unseen_overlap = sorted(val_unseen_tpls & test_unseen_tpls)
    if tpl_unseen_overlap:
        raise ValueError(
            f"template_id overlap between VAL_UNSEEN and TEST_UNSEEN: {tpl_unseen_overlap[:5]}"
        )

    known_tpls = _nonempty_set(known_df["template_id"])
    tpl_known_overlap = sorted((val_unseen_tpls | test_unseen_tpls) & known_tpls)
    if tpl_known_overlap:
        raise ValueError(
            f"Unseen template_id(s) also appear in KNOWN rows: {tpl_known_overlap[:5]}"
        )

    all_depts = sorted(df["department"].astype(str).unique().tolist())
    total_n = len(df)
    total_per_dept = {
        dept: int((df["department"].astype(str) == dept).sum()) for dept in all_depts
    }

    target_per_split_dept: dict[str, dict[str, float]] = {
        split: {dept: SPLIT_RATIOS[split] * total_per_dept[dept] for dept in all_depts}
        for split in SPLIT_NAMES
    }
    total_target: dict[str, float] = {split: SPLIT_RATIOS[split] * total_n for split in SPLIT_NAMES}

    counts_per_split_dept: dict[str, dict[str, int]] = {
        "train": {dept: 0 for dept in all_depts},
        "val": {
            dept: int((val_unseen_df["department"].astype(str) == dept).sum()) for dept in all_depts
        },
        "test": {
            dept: int((test_unseen_df["department"].astype(str) == dept).sum())
            for dept in all_depts
        },
    }
    total_counts: dict[str, int] = {
        "train": 0,
        "val": len(val_unseen_df),
        "test": len(test_unseen_df),
    }

    unseen_sub_union = val_unseen_subs | test_unseen_subs
    assigned_known_indices: dict[str, list[Any]] = {"train": [], "val": [], "test": []}

    if len(known_df) > 0:
        known_ordered = known_df.sort_values("email_id", ascending=True, kind="mergesort")
        group_series = assign_group_keys(known_ordered)

        groups: list[tuple[str, list[Any], dict[str, int], bool]] = []
        grouped_map: dict[str, list[Any]] = {}
        for idx, gkey in zip(known_ordered.index.tolist(), group_series.tolist()):
            grouped_map.setdefault(gkey, []).append(idx)

        for gkey in sorted(grouped_map.keys()):
            idx_list = grouped_map[gkey]
            sub_df = known_ordered.loc[idx_list]
            dept_hist: dict[str, int] = {}
            for dept_val in sub_df["department"].astype(str).tolist():
                dept_hist[dept_val] = dept_hist.get(dept_val, 0) + 1
            group_subs = _nonempty_set(sub_df["sub_issue_id"])
            touches_unseen_sub = bool(group_subs & unseen_sub_union)
            groups.append((gkey, idx_list, dept_hist, touches_unseen_sub))

        # Deterministic seeded shuffle within size tiers; place larger template groups first
        perm = rng.permutation(len(groups))
        shuffled_groups = [groups[int(i)] for i in perm]
        shuffled_groups.sort(key=lambda item: -len(item[1]))

        for _, idx_list, dept_hist, touches_unseen_sub in shuffled_groups:
            g_size = len(idx_list)
            candidate_splits = ("val", "test") if touches_unseen_sub else SPLIT_NAMES

            best_split = candidate_splits[0]
            best_score = float("inf")

            for split in candidate_splits:
                score = 0.0
                for dept, d_cnt in dept_hist.items():
                    tgt = max(target_per_split_dept[split][dept], 1.0)
                    cur = counts_per_split_dept[split][dept]
                    score += (((cur + d_cnt - target_per_split_dept[split][dept]) ** 2) - ((cur - target_per_split_dept[split][dept]) ** 2)) / tgt

                tot_tgt = max(total_target[split], 1.0)
                cur_tot = total_counts[split]
                score += 0.25 * (
                    ((cur_tot + g_size - total_target[split]) ** 2)
                    - ((cur_tot - total_target[split]) ** 2)
                ) / tot_tgt

                if score < best_score:
                    best_score = score
                    best_split = split

            assigned_known_indices[best_split].extend(idx_list)
            total_counts[best_split] += g_size
            for dept, d_cnt in dept_hist.items():
                counts_per_split_dept[best_split][dept] += d_cnt

    train_df = (
        known_df.loc[assigned_known_indices["train"]].copy()
        if assigned_known_indices["train"]
        else df.iloc[0:0].copy()
    )
    val_known_df = (
        known_df.loc[assigned_known_indices["val"]].copy()
        if assigned_known_indices["val"]
        else df.iloc[0:0].copy()
    )
    test_known_df = (
        known_df.loc[assigned_known_indices["test"]].copy()
        if assigned_known_indices["test"]
        else df.iloc[0:0].copy()
    )

    val_df = pd.concat([val_unseen_df, val_known_df], ignore_index=True)
    test_df = pd.concat([test_unseen_df, test_known_df], ignore_index=True)

    train_df = train_df.sort_values("email_id", ascending=True, kind="mergesort").reset_index(drop=True)
    val_df = val_df.sort_values("email_id", ascending=True, kind="mergesort").reset_index(drop=True)
    test_df = test_df.sort_values("email_id", ascending=True, kind="mergesort").reset_index(drop=True)

    return train_df, val_df, test_df


def split_pii_dev_final(
    pii_df: pd.DataFrame,
    seed: int = DEFAULT_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministically split PII dataset 50/50 into PII-Dev and PII-Final."""
    if len(pii_df) < 2:
        raise ValueError(f"PII dataset needs at least 2 rows to split, got {len(pii_df)}.")

    set_global_seed(seed)
    ordered = pii_df.sort_values("email_id", ascending=True, kind="mergesort").reset_index(drop=True)

    can_stratify = False
    if "source_type" in ordered.columns:
        counts = ordered["source_type"].value_counts(dropna=False)
        if len(counts) > 0 and int(counts.min()) >= 2:
            can_stratify = True

    if can_stratify:
        dev_df, final_df = train_test_split(
            ordered,
            test_size=0.5,
            stratify=ordered["source_type"],
            random_state=seed,
        )
    else:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(ordered))
        mid = len(ordered) // 2
        dev_df = ordered.iloc[perm[:mid]].copy()
        final_df = ordered.iloc[perm[mid:]].copy()

    dev_df = dev_df.sort_values("email_id", ascending=True, kind="mergesort").reset_index(drop=True)
    final_df = final_df.sort_values("email_id", ascending=True, kind="mergesort").reset_index(drop=True)

    overlap = set(dev_df["email_id"]) & set(final_df["email_id"])
    if overlap:
        raise RuntimeError(f"Unexpected email_id overlap in PII split: {sorted(overlap)[:5]}")

    return dev_df, final_df


def compute_file_sha256(path: Path) -> str:
    """Stream file in 64 KB chunks and return lowercase hex SHA-256 digest."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(CHUNK_SIZE_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest().lower()


def write_manifest(locked_dir: Path, filenames: list[str]) -> Path:
    """Write MANIFEST.sha256 with '<sha256>  <filename>' lines sorted alphabetically."""
    locked_dir.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for fname in sorted(filenames):
        target = locked_dir / fname
        if not target.exists():
            raise FileNotFoundError(f"Cannot hash missing locked file: {target}")
        sha = compute_file_sha256(target)
        lines.append(f"{sha}  {fname}\n")

    manifest_path = locked_dir / "MANIFEST.sha256"
    with manifest_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.writelines(lines)
    return manifest_path
