"""Canonical dataset schema, PII, SOP gold-pair, and suite-level validation."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from config.settings import (
    ALL_CLASSES,
    CANONICAL_COLUMNS,
    GENERATION_METHODS,
    IT_DEPARTMENTS,
    NOVELTY_TAGS,
    PRIORITIES,
    SOURCE_TYPES,
)
from core.dedup import normalize_for_dedup

CORE_EXPECTED_ROWS: int = 2000
CORE_EXPECTED_PER_CLASS: int = 500
CORE_MIN_HARD_NEGATIVES: int = 100
CORE_EXPECTED_SYNTHETIC: int = 300

SKEWED_EXPECTED_COUNTS: dict[str, int] = {
    "NON_IT": 275,
    "IT_ACCESS": 100,
    "APPLICATION": 75,
    "NETWORK": 50,
}
SKEWED_EXPECTED_ROWS: int = 500
SKEWED_EXPECTED_SYNTHETIC: int = 100

PII_EXPECTED_ROWS: int = 200
PII_ENTITY_TYPES: tuple[str, ...] = (
    "AUTH_TOKEN",
    "PASSWORD",
    "EMAIL",
    "IP_ADDR",
    "EMP_ID",
    "PHONE",
)

SOP_GOLD_COLUMNS: tuple[str, ...] = (
    "query_id",
    "subject",
    "body",
    "expected_department",
    "expected_sop_id",
    "expected_mode",
    "split",
)
SOP_MODES: tuple[str, ...] = ("TEMPLATE_GROUNDED", "ABSTAINED_SAFE")
SOP_SPLITS: tuple[str, ...] = ("val", "test")


@dataclass
class ValidationReport:
    """Structured result returned by canonical and suite-level dataset validators."""

    passed: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)


def _is_nonempty_value(value: Any) -> bool:
    """Return True when value is non-null and has non-whitespace content."""
    if value is None or pd.isna(value):
        return False
    return str(value).strip() != ""


def _count_invalid_binary_flags(series: pd.Series) -> int:
    """Count values in series that are not strictly 0 or 1."""
    invalid = 0
    for val in series.tolist():
        if val is None or pd.isna(val) or isinstance(val, bool):
            invalid += 1
            continue
        if isinstance(val, int):
            if val not in (0, 1):
                invalid += 1
            continue
        if isinstance(val, float):
            if val not in (0.0, 1.0):
                invalid += 1
            continue
        text = str(val).strip()
        if text not in ("0", "1"):
            invalid += 1
    return invalid


def _as_binary_int_series(series: pd.Series) -> pd.Series:
    """Convert a validated or partially valid flag column into integer 0/1 flags (-1 if invalid)."""
    converted: list[int] = []
    for val in series.tolist():
        if val is None or pd.isna(val) or isinstance(val, bool):
            converted.append(-1)
        elif isinstance(val, (int, float)) and val in (0, 1, 0.0, 1.0):
            converted.append(int(val))
        elif str(val).strip() in ("0", "1"):
            converted.append(int(str(val).strip()))
        else:
            converted.append(-1)
    return pd.Series(converted, index=series.index)


def validate_canonical_df(df: pd.DataFrame, suite_name: str) -> ValidationReport:
    """Validate canonical schema, enum constraints, and label integrity on a DataFrame."""
    errors: list[str] = []
    warnings: list[str] = []
    summary: dict[str, Any] = {
        "suite_name": suite_name,
        "row_count": int(len(df)),
    }

    missing_columns = [col for col in CANONICAL_COLUMNS if col not in df.columns]
    if missing_columns:
        errors.append(f"[{suite_name}] Missing canonical columns: {missing_columns}")
        return ValidationReport(passed=False, errors=errors, warnings=warnings, summary=summary)

    if len(df) == 0:
        errors.append(f"[{suite_name}] Dataset is empty (0 rows).")
        return ValidationReport(passed=False, errors=errors, warnings=warnings, summary=summary)

    email_nulls = int(df["email_id"].isna().sum())
    email_blank = int(
        sum(1 for v in df["email_id"].tolist() if not pd.isna(v) and str(v).strip() == "")
    )
    email_dups = int(df["email_id"].dropna().duplicated().sum())
    if email_nulls > 0 or email_blank > 0:
        errors.append(
            f"[{suite_name}] email_id contains {email_nulls} null(s) and {email_blank} blank value(s)."
        )
    if email_dups > 0:
        errors.append(f"[{suite_name}] email_id contains {email_dups} duplicate value(s).")

    for text_col in ("subject", "body"):
        short_count = sum(
            1
            for v in df[text_col].tolist()
            if v is None or pd.isna(v) or len(str(v).strip()) < 3
        )
        if short_count > 0:
            errors.append(
                f"[{suite_name}] Column '{text_col}' has {short_count} row(s) with stripped length < 3."
            )

    enum_specs: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("department", ALL_CLASSES),
        ("source_type", SOURCE_TYPES),
        ("generation_method", GENERATION_METHODS),
        ("novelty_split_tag", NOVELTY_TAGS),
    )
    for col, allowed in enum_specs:
        invalid_mask = ~df[col].isin(allowed)
        invalid_count = int(invalid_mask.sum())
        if invalid_count > 0:
            bad_examples = sorted({str(v) for v in df.loc[invalid_mask, col].tolist()})[:5]
            errors.append(
                f"[{suite_name}] Column '{col}' has {invalid_count} invalid value(s); examples={bad_examples}"
            )

    for flag_col in ("is_multi_issue", "is_hard_negative"):
        bad_flags = _count_invalid_binary_flags(df[flag_col])
        if bad_flags > 0:
            errors.append(
                f"[{suite_name}] Column '{flag_col}' has {bad_flags} value(s) not in {{0, 1}}."
            )

    it_mask = df["department"].isin(IT_DEPARTMENTS)
    if bool(it_mask.any()):
        invalid_prio_mask = it_mask & (~df["priority_level"].isin(PRIORITIES))
        invalid_prio_count = int(invalid_prio_mask.sum())
        if invalid_prio_count > 0:
            errors.append(
                f"[{suite_name}] {invalid_prio_count} IT row(s) (department != 'NON_IT') "
                f"have missing or invalid priority_level (expected one of {PRIORITIES})."
            )

    # Unseen novelty tags apply strictly to IT classes
    unseen_non_it_mask = df["novelty_split_tag"].isin(("VAL_UNSEEN", "TEST_UNSEEN")) & (
        ~df["department"].isin(IT_DEPARTMENTS)
    )
    unseen_non_it_count = int(unseen_non_it_mask.sum())
    if unseen_non_it_count > 0:
        errors.append(
            f"[{suite_name}] {unseen_non_it_count} NON_IT/non-IT row(s) have novelty_split_tag "
            "in ('VAL_UNSEEN', 'TEST_UNSEEN'); unseen novelty applies strictly to IT departments."
        )

    # Multi-issue flag applies strictly to IT classes
    multi_issue_flags = _as_binary_int_series(df["is_multi_issue"])
    bad_multi_mask = (multi_issue_flags == 1) & (~df["department"].isin(IT_DEPARTMENTS))
    bad_multi_count = int(bad_multi_mask.sum())
    if bad_multi_count > 0:
        errors.append(
            f"[{suite_name}] {bad_multi_count} row(s) have is_multi_issue=1 "
            "with department not in IT_DEPARTMENTS."
        )

    synth_mask = df["source_type"] == "SYNTHETIC_CONTROLLED"
    if bool(synth_mask.any()):
        synth_df = df.loc[synth_mask]
        missing_tpl = sum(1 for v in synth_df["template_id"].tolist() if not _is_nonempty_value(v))
        missing_sub = sum(1 for v in synth_df["sub_issue_id"].tolist() if not _is_nonempty_value(v))
        if missing_tpl > 0:
            errors.append(
                f"[{suite_name}] {missing_tpl} SYNTHETIC_CONTROLLED row(s) are missing non-empty template_id."
            )
        if missing_sub > 0:
            errors.append(
                f"[{suite_name}] {missing_sub} SYNTHETIC_CONTROLLED row(s) are missing non-empty sub_issue_id."
            )

    hard_neg_flags = _as_binary_int_series(df["is_hard_negative"])
    bad_hard_neg_mask = (hard_neg_flags == 1) & (df["department"] != "NON_IT")
    bad_hard_neg_count = int(bad_hard_neg_mask.sum())
    if bad_hard_neg_count > 0:
        errors.append(
            f"[{suite_name}] {bad_hard_neg_count} row(s) have is_hard_negative=1 "
            "with department != 'NON_IT'."
        )

    dept_counts = {str(k): int(v) for k, v in df["department"].value_counts(dropna=False).items()}
    source_counts = {str(k): int(v) for k, v in df["source_type"].value_counts(dropna=False).items()}
    summary.update(
        {
            "department_counts": dept_counts,
            "source_type_counts": source_counts,
            "hard_negative_count": int((hard_neg_flags == 1).sum()),
            "multi_issue_count": int((multi_issue_flags == 1).sum()),
            "synthetic_controlled_count": int(synth_mask.sum()),
        }
    )

    return ValidationReport(
        passed=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        summary=summary,
    )


def validate_pii_entities_column(df: pd.DataFrame, suite_name: str = "pii_suite") -> tuple[list[str], int]:
    """Validate pii_entities_json schema, allowed entity types, and substring presence in text."""
    errors: list[str] = []
    if "pii_entities_json" not in df.columns:
        errors.append(f"[{suite_name}] Missing required column 'pii_entities_json'.")
        return errors, 0

    invalid_json_rows = 0
    invalid_schema_items = 0
    phantom_entities = 0
    total_entities = 0

    subjects = df["subject"].tolist() if "subject" in df.columns else [""] * len(df)
    bodies = df["body"].tolist() if "body" in df.columns else [""] * len(df)

    for raw_val, subj, body in zip(df["pii_entities_json"].tolist(), subjects, bodies):
        if raw_val is None or pd.isna(raw_val) or not isinstance(raw_val, str):
            invalid_json_rows += 1
            continue
        try:
            parsed = json.loads(raw_val)
        except json.JSONDecodeError:
            invalid_json_rows += 1
            continue
        if not isinstance(parsed, list):
            invalid_json_rows += 1
            continue

        subj_str = "" if subj is None or pd.isna(subj) else str(subj)
        body_str = "" if body is None or pd.isna(body) else str(body)

        for item in parsed:
            if not isinstance(item, dict):
                invalid_schema_items += 1
                continue
            ent_type = item.get("type")
            ent_val = item.get("value")
            if ent_type not in PII_ENTITY_TYPES or not isinstance(ent_val, str) or ent_val.strip() == "":
                invalid_schema_items += 1
                continue
            if ent_val not in subj_str and ent_val not in body_str:
                phantom_entities += 1
                continue
            total_entities += 1

    if invalid_json_rows > 0:
        errors.append(
            f"[{suite_name}] {invalid_json_rows} row(s) have invalid or non-list JSON in 'pii_entities_json'."
        )
    if invalid_schema_items > 0:
        errors.append(
            f"[{suite_name}] {invalid_schema_items} PII entity object(s) have invalid type "
            f"(allowed={PII_ENTITY_TYPES}) or empty/missing 'value'."
        )
    if phantom_entities > 0:
        errors.append(
            f"[{suite_name}] {phantom_entities} PII entity value(s) do not appear in subject or body."
        )

    return errors, total_entities


def validate_core_suite(df: pd.DataFrame) -> ValidationReport:
    """Validate the 2,000-row balanced core evaluation suite."""
    report = validate_canonical_df(df, "core_suite")
    errors = list(report.errors)
    warnings = list(report.warnings)
    summary = dict(report.summary)

    if len(df) != CORE_EXPECTED_ROWS:
        errors.append(f"[core_suite] Expected {CORE_EXPECTED_ROWS} rows, got {len(df)}.")

    if "department" in df.columns:
        dept_counts = df["department"].value_counts(dropna=False).to_dict()
        for cls_name in ALL_CLASSES:
            actual = int(dept_counts.get(cls_name, 0))
            if actual != CORE_EXPECTED_PER_CLASS:
                errors.append(
                    f"[core_suite] Class '{cls_name}' expected {CORE_EXPECTED_PER_CLASS} rows, got {actual}."
                )

    if {"department", "is_hard_negative"}.issubset(df.columns):
        hard_neg_flags = _as_binary_int_series(df["is_hard_negative"])
        non_it_hard_neg = int(((df["department"] == "NON_IT") & (hard_neg_flags == 1)).sum())
        summary["non_it_hard_negative_count"] = non_it_hard_neg
        if non_it_hard_neg < CORE_MIN_HARD_NEGATIVES:
            errors.append(
                f"[core_suite] Expected >= {CORE_MIN_HARD_NEGATIVES} NON_IT hard negatives, got {non_it_hard_neg}."
            )

    if "source_type" in df.columns:
        synth_count = int((df["source_type"] == "SYNTHETIC_CONTROLLED").sum())
        if synth_count != CORE_EXPECTED_SYNTHETIC:
            errors.append(
                f"[core_suite] Expected {CORE_EXPECTED_SYNTHETIC} SYNTHETIC_CONTROLLED rows, got {synth_count}."
            )

    return ValidationReport(
        passed=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        summary=summary,
    )


def validate_skewed_suite(df: pd.DataFrame) -> ValidationReport:
    """Validate the 500-row realistic skewed distribution suite."""
    report = validate_canonical_df(df, "skewed_suite")
    errors = list(report.errors)
    warnings = list(report.warnings)
    summary = dict(report.summary)

    if len(df) != SKEWED_EXPECTED_ROWS:
        errors.append(f"[skewed_suite] Expected {SKEWED_EXPECTED_ROWS} rows, got {len(df)}.")

    if "department" in df.columns:
        dept_counts = df["department"].value_counts(dropna=False).to_dict()
        for cls_name, expected in SKEWED_EXPECTED_COUNTS.items():
            actual = int(dept_counts.get(cls_name, 0))
            if actual != expected:
                errors.append(
                    f"[skewed_suite] Class '{cls_name}' expected {expected} rows, got {actual}."
                )

    if "source_type" in df.columns:
        synth_count = int((df["source_type"] == "SYNTHETIC_CONTROLLED").sum())
        if synth_count != SKEWED_EXPECTED_SYNTHETIC:
            errors.append(
                f"[skewed_suite] Expected {SKEWED_EXPECTED_SYNTHETIC} SYNTHETIC_CONTROLLED rows, got {synth_count}."
            )

    return ValidationReport(
        passed=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        summary=summary,
    )


def validate_pii_suite(df: pd.DataFrame) -> ValidationReport:
    """Validate the 200-row PII evaluation suite including pii_entities_json schema and grounding."""
    report = validate_canonical_df(df, "pii_suite")
    errors = list(report.errors)
    warnings = list(report.warnings)
    summary = dict(report.summary)

    if len(df) != PII_EXPECTED_ROWS:
        errors.append(f"[pii_suite] Expected {PII_EXPECTED_ROWS} rows, got {len(df)}.")

    pii_errors, total_entities = validate_pii_entities_column(df, "pii_suite")
    errors.extend(pii_errors)
    summary["total_pii_entities"] = total_entities

    return ValidationReport(
        passed=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        summary=summary,
    )


def validate_sop_gold_pairs(df: pd.DataFrame) -> ValidationReport:
    """Validate Phase 6 E7 SOP retrieval/abstention gold pairs schema and val/test isolation."""
    errors: list[str] = []
    warnings: list[str] = []
    summary: dict[str, Any] = {"suite_name": "sop_gold_pairs", "row_count": int(len(df))}

    missing = [col for col in SOP_GOLD_COLUMNS if col not in df.columns]
    if missing:
        errors.append(f"[sop_gold_pairs] Missing columns: {missing}")
        return ValidationReport(passed=False, errors=errors, warnings=warnings, summary=summary)

    if len(df) == 0:
        errors.append("[sop_gold_pairs] Dataset is empty (0 rows).")
        return ValidationReport(passed=False, errors=errors, warnings=warnings, summary=summary)

    qid_nulls = int(df["query_id"].isna().sum())
    qid_blanks = sum(1 for v in df["query_id"].tolist() if not pd.isna(v) and str(v).strip() == "")
    qid_dups = int(df["query_id"].dropna().duplicated().sum())
    if qid_nulls > 0 or qid_blanks > 0:
        errors.append(f"[sop_gold_pairs] query_id contains {qid_nulls} null(s) and {qid_blanks} blank(s).")
    if qid_dups > 0:
        errors.append(f"[sop_gold_pairs] query_id contains {qid_dups} duplicate(s).")

    for col in ("subject", "body"):
        short = sum(1 for v in df[col].tolist() if v is None or pd.isna(v) or len(str(v).strip()) < 3)
        if short > 0:
            errors.append(f"[sop_gold_pairs] '{col}' has {short} row(s) with stripped length < 3.")

    for col, allowed in (
        ("expected_department", IT_DEPARTMENTS),
        ("expected_mode", SOP_MODES),
        ("split", SOP_SPLITS),
    ):
        bad = int((~df[col].isin(allowed)).sum())
        if bad > 0:
            errors.append(f"[sop_gold_pairs] '{col}' has {bad} invalid value(s); allowed={allowed}.")

    abstain_mask = df["expected_mode"] == "ABSTAINED_SAFE"
    bad_abstain = sum(1 for v in df.loc[abstain_mask, "expected_sop_id"].tolist() if _is_nonempty_value(v))
    if bad_abstain > 0:
        errors.append(
            f"[sop_gold_pairs] {bad_abstain} ABSTAINED_SAFE row(s) have non-empty expected_sop_id."
        )

    grounded_mask = df["expected_mode"] == "TEMPLATE_GROUNDED"
    bad_grounded = sum(
        1 for v in df.loc[grounded_mask, "expected_sop_id"].tolist() if not _is_nonempty_value(v)
    )
    if bad_grounded > 0:
        errors.append(
            f"[sop_gold_pairs] {bad_grounded} TEMPLATE_GROUNDED row(s) are missing expected_sop_id."
        )

    val_df = df.loc[df["split"] == "val"]
    test_df = df.loc[df["split"] == "test"]
    val_qids = {str(v).strip() for v in val_df["query_id"].dropna().tolist()}
    test_qids = {str(v).strip() for v in test_df["query_id"].dropna().tolist()}
    if val_qids & test_qids:
        errors.append("[sop_gold_pairs] query_id overlap detected between val and test.")

    val_texts = {normalize_for_dedup(s, b) for s, b in zip(val_df["subject"].tolist(), val_df["body"].tolist())}
    test_texts = {normalize_for_dedup(s, b) for s, b in zip(test_df["subject"].tolist(), test_df["body"].tolist())}
    if val_texts & test_texts:
        errors.append("[sop_gold_pairs] Normalized text overlap detected between val and test.")

    summary["split_counts"] = {str(k): int(v) for k, v in df["split"].value_counts(dropna=False).items()}
    summary["mode_counts"] = {str(k): int(v) for k, v in df["expected_mode"].value_counts(dropna=False).items()}

    return ValidationReport(
        passed=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        summary=summary,
    )
