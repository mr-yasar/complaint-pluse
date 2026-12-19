"""Hard-fail anti-leakage audit across train, val, locked test, and PII splits."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from itertools import combinations
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import (
    IT_DEPARTMENTS,
    LOCKED_TEST_DIR,
    PII_EVAL_DIR,
    RESULTS_TABLES_DIR,
    SPLITS_DIR,
)
from core.dedup import normalize_for_dedup
from core.guards import safe_read_csv
from core.splitter import compute_file_sha256

_BLOCK_SIZE: int = 500
_REQUIRED_LOCKED_FILES: tuple[str, ...] = (
    "test_balanced.csv",
    "test_skewed.csv",
    "pii_final_100.csv",
)
_ALLOWED_UNHASHED_LOCKED_FILES: set[str] = {"MANIFEST.sha256", ".gitkeep"}


def _read_split_csv(
    path: Path,
    *,
    allow_locked_test: bool,
    locked_dir: Path,
) -> pd.DataFrame:
    """Load split CSV via central firewall preserving string identifiers and text."""
    return safe_read_csv(
        path,
        allow_locked_test=allow_locked_test,
        locked_dir=locked_dir,
        dtype={
            "email_id": str,
            "department": str,
            "template_id": str,
            "sub_issue_id": str,
            "novelty_split_tag": str,
            "source_type": str,
            "subject": str,
            "body": str,
        },
        keep_default_na=True,
    )


def _nonempty_values(series: pd.Series) -> set[str]:
    """Return stripped non-empty string values from a Series."""
    return {
        str(val).strip()
        for val in series.tolist()
        if val is not None and not pd.isna(val) and str(val).strip() != ""
    }


def _pairwise_set_overlaps(sets_by_name: dict[str, set[str]]) -> dict[str, list[str]]:
    """Compute sorted non-empty intersections across every unordered pair of named sets."""
    overlaps: dict[str, list[str]] = {}
    for name_a, name_b in combinations(sets_by_name.keys(), 2):
        shared = sorted(sets_by_name[name_a] & sets_by_name[name_b])
        if shared:
            overlaps[f"{name_a}__{name_b}"] = shared
    return overlaps


def _check_manifest_integrity(locked_dir: Path) -> dict[str, Any]:
    """Verify MANIFEST.sha256 exists, hashes match byte-for-byte, and no unlisted files exist."""
    manifest_path = locked_dir / "MANIFEST.sha256"
    if not manifest_path.exists():
        return {"passed": False, "error": f"Missing manifest: {manifest_path}", "mismatches": []}

    raw_lines = [
        line.rstrip("\r\n")
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not raw_lines:
        return {"passed": False, "error": "MANIFEST.sha256 is empty.", "mismatches": []}

    mismatches: list[dict[str, str]] = []
    listed_files: set[str] = set()
    for line in raw_lines:
        parts = line.split(None, 1)
        if len(parts) != 2:
            mismatches.append({"file": line, "reason": "malformed_manifest_line"})
            continue
        expected_sha, filename = parts[0].strip().lower(), parts[1].strip()
        listed_files.add(filename)
        target = locked_dir / filename
        if not target.exists():
            mismatches.append({"file": filename, "reason": "missing_file"})
            continue
        actual_sha = compute_file_sha256(target)
        if actual_sha != expected_sha:
            mismatches.append(
                {
                    "file": filename,
                    "reason": "sha256_mismatch",
                    "expected": expected_sha,
                    "actual": actual_sha,
                }
            )

    missing_required = sorted(set(_REQUIRED_LOCKED_FILES) - listed_files)
    for req in missing_required:
        mismatches.append({"file": req, "reason": "missing_from_manifest"})

    actual_locked_files = {
        p.name for p in locked_dir.iterdir() if p.is_file()
    } - _ALLOWED_UNHASHED_LOCKED_FILES
    unlisted = sorted(actual_locked_files - listed_files)
    for extra in unlisted:
        mismatches.append({"file": extra, "reason": "unlisted_file_in_locked_dir"})

    return {
        "passed": len(mismatches) == 0,
        "verified_files": sorted(listed_files),
        "mismatches": mismatches,
    }


def run_leakage_audit(
    splits_dir: Path,
    pii_eval_dir: Path,
    locked_dir: Path,
    out_report: Path,
    sim_threshold: float = 0.85,
) -> dict[str, Any]:
    """Run all 6 anti-leakage checks and write leakage_audit_report.json."""
    file_specs: dict[str, tuple[Path, bool]] = {
        "train": (splits_dir / "train.csv", False),
        "val": (splits_dir / "val.csv", False),
        "pii_dev_100": (pii_eval_dir / "pii_dev_100.csv", False),
        "test_balanced": (locked_dir / "test_balanced.csv", True),
        "test_skewed": (locked_dir / "test_skewed.csv", True),
        "pii_final_100": (locked_dir / "pii_final_100.csv", True),
    }

    missing_files = [name for name, (p, _) in file_specs.items() if not p.exists()]
    if missing_files:
        report = {
            "status": "FAIL",
            "error": f"Missing required split file(s): {missing_files}",
            "checks": {
                "locked_manifest_integrity": _check_manifest_integrity(locked_dir),
            },
        }
        out_report.parent.mkdir(parents=True, exist_ok=True)
        out_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    frames = {
        name: _read_split_csv(path, allow_locked_test=allow_locked, locked_dir=locked_dir)
        for name, (path, allow_locked) in file_specs.items()
    }
    core_split_names = ("train", "val", "test_balanced", "test_skewed")

    # Check 1: id_disjointness across all 6 files
    id_sets = {name: _nonempty_values(df["email_id"]) for name, df in frames.items()}
    id_overlaps = _pairwise_set_overlaps(id_sets)
    check1 = {
        "passed": len(id_overlaps) == 0,
        "overlaps": id_overlaps,
    }

    # Check 2: template_disjointness across train, val, test_balanced, test_skewed
    tpl_sets = {name: _nonempty_values(frames[name]["template_id"]) for name in core_split_names}
    tpl_overlaps = _pairwise_set_overlaps(tpl_sets)
    check2 = {
        "passed": len(tpl_overlaps) == 0,
        "overlaps": tpl_overlaps,
    }

    # Check 3: text_hash_disjointness across train, val, test_balanced, test_skewed
    hash_sets: dict[str, set[str]] = {}
    for name in core_split_names:
        df = frames[name]
        hashes: set[str] = set()
        for subj, body in zip(df["subject"].tolist(), df["body"].tolist()):
            norm = normalize_for_dedup(subj, body)
            hashes.add(hashlib.sha256(norm.encode("utf-8")).hexdigest())
        hash_sets[name] = hashes
    hash_overlaps = _pairwise_set_overlaps(hash_sets)
    check3 = {
        "passed": len(hash_overlaps) == 0,
        "overlaps": hash_overlaps,
    }

    # Check 4: disjoint_unseen_sub_issues + IT-only unseen enforcement
    val_unseen_subs: set[str] = set()
    test_unseen_subs: set[str] = set()
    train_unseen_tagged_rows: list[str] = []
    non_it_unseen_rows: list[str] = []

    for name in core_split_names:
        df = frames[name]
        val_mask = df["novelty_split_tag"] == "VAL_UNSEEN"
        test_mask = df["novelty_split_tag"] == "TEST_UNSEEN"
        val_unseen_subs |= _nonempty_values(df.loc[val_mask, "sub_issue_id"])
        test_unseen_subs |= _nonempty_values(df.loc[test_mask, "sub_issue_id"])
        if name == "train":
            train_unseen_tagged_rows.extend(
                df.loc[val_mask | test_mask, "email_id"].astype(str).tolist()
            )
        bad_non_it = df.loc[(val_mask | test_mask) & (~df["department"].isin(IT_DEPARTMENTS))]
        if len(bad_non_it) > 0:
            non_it_unseen_rows.extend(bad_non_it["email_id"].astype(str).tolist())

    train_subs = _nonempty_values(frames["train"]["sub_issue_id"])
    val_test_sub_overlap = sorted(val_unseen_subs & test_unseen_subs)
    train_val_unseen_overlap = sorted(train_subs & val_unseen_subs)
    train_test_unseen_overlap = sorted(train_subs & test_unseen_subs)

    check4 = {
        "passed": (
            len(val_test_sub_overlap) == 0
            and len(train_val_unseen_overlap) == 0
            and len(train_test_unseen_overlap) == 0
            and len(train_unseen_tagged_rows) == 0
            and len(non_it_unseen_rows) == 0
        ),
        "val_test_unseen_overlap": val_test_sub_overlap,
        "train_val_unseen_overlap": train_val_unseen_overlap,
        "train_test_unseen_overlap": train_test_unseen_overlap,
        "train_unseen_tagged_email_ids": train_unseen_tagged_rows,
        "non_it_unseen_email_ids": non_it_unseen_rows,
    }

    # Check 5: synthetic_train_similarity_ceiling
    train_df = frames["train"]
    train_texts = [
        normalize_for_dedup(subj, body)
        for subj, body in zip(train_df["subject"].tolist(), train_df["body"].tolist())
    ]
    violations: list[dict[str, Any]] = []
    max_observed_sim = 0.0

    if train_texts:
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, norm="l2")
        try:
            train_mat = vectorizer.fit_transform(train_texts)
            has_vocab = True
        except ValueError:
            has_vocab = False

        if has_vocab:
            for split_name in ("val", "test_balanced", "test_skewed"):
                eval_df = frames[split_name]
                synth_df = eval_df.loc[eval_df["source_type"] == "SYNTHETIC_CONTROLLED"]
                if len(synth_df) == 0:
                    continue
                synth_texts = [
                    normalize_for_dedup(subj, body)
                    for subj, body in zip(synth_df["subject"].tolist(), synth_df["body"].tolist())
                ]
                synth_mat = vectorizer.transform(synth_texts)
                synth_ids = synth_df["email_id"].astype(str).tolist()

                for start in range(0, len(synth_df), _BLOCK_SIZE):
                    end = min(start + _BLOCK_SIZE, len(synth_df))
                    sims = (synth_mat[start:end] @ train_mat.T).toarray()
                    row_maxes = sims.max(axis=1)
                    for offset, max_val in enumerate(row_maxes):
                        score = float(max_val)
                        if score > max_observed_sim:
                            max_observed_sim = score
                        if score >= sim_threshold:
                            violations.append(
                                {
                                    "split": split_name,
                                    "email_id": synth_ids[start + offset],
                                    "max_cos": round(score, 6),
                                }
                            )

    check5 = {
        "passed": len(violations) == 0,
        "sim_threshold": sim_threshold,
        "max_observed_cos": round(max_observed_sim, 6),
        "violations": violations,
    }

    # Check 6: locked_manifest_integrity
    check6 = _check_manifest_integrity(locked_dir)

    checks = {
        "id_disjointness": check1,
        "template_disjointness": check2,
        "text_hash_disjointness": check3,
        "disjoint_unseen_sub_issues": check4,
        "synthetic_train_similarity_ceiling": check5,
        "locked_manifest_integrity": check6,
    }
    all_passed = all(bool(item["passed"]) for item in checks.values())
    report = {
        "status": "PASS" if all_passed else "FAIL",
        "checks": checks,
    }

    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for anti-leakage audit."""
    parser = argparse.ArgumentParser(
        description="Run all 6 hard-fail anti-leakage checks across splits and locked test."
    )
    parser.add_argument("--splits-dir", type=Path, default=SPLITS_DIR)
    parser.add_argument("--pii-eval-dir", type=Path, default=PII_EVAL_DIR)
    parser.add_argument("--locked-dir", type=Path, default=LOCKED_TEST_DIR)
    parser.add_argument(
        "--out-report",
        type=Path,
        default=RESULTS_TABLES_DIR / "leakage_audit_report.json",
    )
    parser.add_argument("--sim-threshold", type=float, default=0.85)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: exit 0 iff all 6 checks pass, else 1."""
    args = parse_args(argv)
    report = run_leakage_audit(
        splits_dir=args.splits_dir,
        pii_eval_dir=args.pii_eval_dir,
        locked_dir=args.locked_dir,
        out_report=args.out_report,
        sim_threshold=args.sim_threshold,
    )
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
