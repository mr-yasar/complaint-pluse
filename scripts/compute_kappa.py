"""Compute inter-annotator Cohen's Kappa (Dept + Priority QWK) and export disagreements."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import ALL_CLASSES, PRIORITIES, RESULTS_TABLES_DIR
from core.guards import assert_read_allowed, safe_read_csv

DEPT_KAPPA_TARGET: float = 0.80
PRIORITY_KAPPA_TARGET: float = 0.70


def _validate_labels(
    df: pd.DataFrame,
    col_a: str,
    col_b: str,
    allowed: tuple[str, ...],
    context: str,
) -> None:
    """Raise ValueError if joined labels contain nulls, blanks, or invalid enums."""
    for col in (col_a, col_b):
        vals = df[col].tolist()
        if any(v is None or pd.isna(v) or str(v).strip() == "" for v in vals):
            raise ValueError(f"[{context}] Missing/empty label values detected in '{col}'.")
        invalid = sorted({str(v).strip() for v in vals if str(v).strip() not in allowed})
        if invalid:
            raise ValueError(
                f"[{context}] Invalid label(s) in '{col}': {invalid}; allowed={allowed}."
            )


def _safe_cohen_kappa(
    y_true: list[str],
    y_pred: list[str],
    labels: list[str],
    weights: str | None = None,
) -> float:
    """Compute Cohen's Kappa cleanly, handling degenerate single-class full agreement."""
    score = float(cohen_kappa_score(y_true, y_pred, labels=labels, weights=weights))
    if np.isnan(score) and y_true == y_pred:
        return 1.0
    return score


def compute_kappa_report(
    primary_key_path: Path,
    annotator2_dept_path: Path,
    annotator2_priority_path: Path | None = None,
    out_dir: Path = RESULTS_TABLES_DIR,
) -> dict[str, Any]:
    """Score dual-annotation agreement and write kappa_summary.json and dept_disagreements.csv."""
    assert_read_allowed(primary_key_path, allow_locked_test=False)
    assert_read_allowed(annotator2_dept_path, allow_locked_test=False)
    assert_read_allowed(out_dir, allow_locked_test=False)
    if annotator2_priority_path is not None:
        assert_read_allowed(annotator2_priority_path, allow_locked_test=False)

    key_df = safe_read_csv(
        primary_key_path, allow_locked_test=False, dtype={"email_id": str}, keep_default_na=True
    )
    dept_df = safe_read_csv(
        annotator2_dept_path, allow_locked_test=False, dtype={"email_id": str}, keep_default_na=True
    )

    for req_col in ("email_id", "department"):
        if req_col not in key_df.columns:
            raise ValueError(f"Primary key CSV missing required column '{req_col}'.")
    for req_col in ("email_id", "annotator2_department"):
        if req_col not in dept_df.columns:
            raise ValueError(f"Annotator 2 department CSV missing required column '{req_col}'.")

    if dept_df["email_id"].isna().any() or key_df["email_id"].isna().any():
        raise ValueError("Null email_id values are not allowed in kappa inputs.")

    missing_from_key = sorted(set(dept_df["email_id"]) - set(key_df["email_id"]))
    if missing_from_key:
        raise ValueError(
            f"Annotator 2 department CSV contains email_id(s) missing from primary key: {missing_from_key[:5]}"
        )

    merged_dept = pd.merge(
        key_df[["email_id", "department"]],
        dept_df,
        on="email_id",
        how="inner",
    )
    if len(merged_dept) == 0 or len(merged_dept) != len(dept_df):
        raise ValueError(
            f"Department inner join row mismatch: joined={len(merged_dept)}, annotator2={len(dept_df)}."
        )

    _validate_labels(
        merged_dept,
        "department",
        "annotator2_department",
        ALL_CLASSES,
        "department",
    )

    y_dept_true = [str(v).strip() for v in merged_dept["department"].tolist()]
    y_dept_pred = [str(v).strip() for v in merged_dept["annotator2_department"].tolist()]

    dept_kappa = _safe_cohen_kappa(y_dept_true, y_dept_pred, labels=list(ALL_CLASSES))
    dept_raw_acc = float(
        sum(a == b for a, b in zip(y_dept_true, y_dept_pred)) / len(y_dept_true)
    )
    dept_cm = confusion_matrix(y_dept_true, y_dept_pred, labels=list(ALL_CLASSES)).tolist()
    dept_status = "PASS" if dept_kappa >= DEPT_KAPPA_TARGET else "FAIL"

    disagreement_mask = merged_dept["department"].str.strip() != merged_dept[
        "annotator2_department"
    ].str.strip()
    dis_rows = merged_dept.loc[disagreement_mask].copy()
    disagreements_df = pd.DataFrame(
        {
            "email_id": dis_rows["email_id"].tolist(),
            "primary_dept": dis_rows["department"].str.strip().tolist(),
            "annotator2_dept": dis_rows["annotator2_department"].str.strip().tolist(),
            "subject": dis_rows["subject"].fillna("").tolist() if "subject" in dis_rows.columns else [""] * len(dis_rows),
            "body": dis_rows["body"].fillna("").tolist() if "body" in dis_rows.columns else [""] * len(dis_rows),
            "adjudicated_dept": [""] * len(dis_rows),
            "adjudication_reason": [""] * len(dis_rows),
        }
    )

    priority_summary: dict[str, Any] | None = None
    overall_pass = dept_kappa >= DEPT_KAPPA_TARGET

    if annotator2_priority_path is not None:
        if "priority_level" not in key_df.columns:
            raise ValueError("Primary key CSV missing required column 'priority_level'.")

        prio_df = safe_read_csv(
            annotator2_priority_path,
            allow_locked_test=False,
            dtype={"email_id": str},
            keep_default_na=True,
        )
        for req_col in ("email_id", "annotator2_priority"):
            if req_col not in prio_df.columns:
                raise ValueError(
                    f"Annotator 2 priority CSV missing required column '{req_col}'."
                )
        if prio_df["email_id"].isna().any():
            raise ValueError("Null email_id values are not allowed in priority CSV.")

        missing_prio_ids = sorted(set(prio_df["email_id"]) - set(key_df["email_id"]))
        if missing_prio_ids:
            raise ValueError(
                f"Annotator 2 priority CSV contains email_id(s) missing from primary key: {missing_prio_ids[:5]}"
            )

        merged_prio = pd.merge(
            key_df[["email_id", "priority_level"]],
            prio_df,
            on="email_id",
            how="inner",
        )
        if len(merged_prio) == 0 or len(merged_prio) != len(prio_df):
            raise ValueError(
                f"Priority inner join row mismatch: joined={len(merged_prio)}, annotator2={len(prio_df)}."
            )

        _validate_labels(
            merged_prio,
            "priority_level",
            "annotator2_priority",
            PRIORITIES,
            "priority",
        )

        y_prio_true = [str(v).strip() for v in merged_prio["priority_level"].tolist()]
        y_prio_pred = [str(v).strip() for v in merged_prio["annotator2_priority"].tolist()]

        prio_kappa = _safe_cohen_kappa(y_prio_true, y_prio_pred, labels=list(PRIORITIES))
        prio_qwk = _safe_cohen_kappa(
            y_prio_true,
            y_prio_pred,
            labels=list(PRIORITIES),
            weights="quadratic",
        )
        prio_raw_acc = float(
            sum(a == b for a, b in zip(y_prio_true, y_prio_pred)) / len(y_prio_true)
        )
        prio_cm = confusion_matrix(y_prio_true, y_prio_pred, labels=list(PRIORITIES)).tolist()
        prio_status = "PASS" if prio_kappa >= PRIORITY_KAPPA_TARGET else "FAIL"
        overall_pass = overall_pass and (prio_kappa >= PRIORITY_KAPPA_TARGET)

        priority_summary = {
            "n": int(len(merged_prio)),
            "unweighted_kappa": round(prio_kappa, 6),
            "quadratic_weighted_kappa": round(prio_qwk, 6),
            "target": PRIORITY_KAPPA_TARGET,
            "status": prio_status,
            "raw_agreement": round(prio_raw_acc, 6),
            "raw_agreement_pct": round(prio_raw_acc * 100.0, 4),
            "labels": list(PRIORITIES),
            "confusion_matrix": prio_cm,
        }

    summary: dict[str, Any] = {
        "department": {
            "n": int(len(merged_dept)),
            "kappa": round(dept_kappa, 6),
            "target": DEPT_KAPPA_TARGET,
            "status": dept_status,
            "raw_agreement": round(dept_raw_acc, 6),
            "raw_agreement_pct": round(dept_raw_acc * 100.0, 4),
            "labels": list(ALL_CLASSES),
            "confusion_matrix": dept_cm,
            "disagreement_count": int(len(disagreements_df)),
        },
        "priority": priority_summary,
        "overall_status": "PASS" if overall_pass else "FAIL",
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "kappa_summary.json"
    disagreements_path = out_dir / "dept_disagreements.csv"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    disagreements_df.to_csv(
        disagreements_path, index=False, encoding="utf-8", lineterminator="\n"
    )

    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for Cohen's Kappa computation."""
    parser = argparse.ArgumentParser(
        description="Compute Department Cohen's Kappa and optional Priority QWK."
    )
    parser.add_argument("--primary-key", type=Path, required=True, help="Private key CSV path.")
    parser.add_argument(
        "--annotator2-dept", type=Path, required=True, help="Completed annotator 2 department CSV."
    )
    parser.add_argument(
        "--annotator2-priority",
        type=Path,
        default=None,
        help="Optional completed annotator 2 priority CSV.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=RESULTS_TABLES_DIR,
        help="Output directory for kappa_summary.json and dept_disagreements.csv.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    summary = compute_kappa_report(
        primary_key_path=args.primary_key,
        annotator2_dept_path=args.annotator2_dept,
        annotator2_priority_path=args.annotator2_priority,
        out_dir=args.out_dir,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
