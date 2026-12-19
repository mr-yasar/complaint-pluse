"""Experiment E2: 3-Department Calibration, 5-Seed Stability & Winner Selection."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import (
    IT_DEPARTMENTS,
    LOCKED_TEST_DIR,
    PROCESSED_DIR,
    RESULTS_FIGURES_DIR,
    RESULTS_TABLES_DIR,
    SPLITS_DIR,
)
from core.calibration import (
    encode_it_labels,
    evaluate_calibration_suite,
    plot_reliability_diagram,
)
from core.classifier import (
    CALIBRATED_PRODUCTION_ELIGIBLE,
    MODEL_DB_METADATA,
    SUPPORTED_CLASSIFIERS,
    ITDepartmentClassifier,
)
from core.cleaner import clean_subject_and_body
from core.embedder import MiniLMEmbedder, format_email_for_embedding
from core.guards import assert_read_allowed, safe_read_csv
from core.pii_masker import mask_email
from core.seeds import SEEDS

PER_SEED_COLUMNS: list[str] = [
    "eval_slice",
    "model_type",
    "display_name",
    "is_production_eligible",
    "seed",
    "n_samples",
    "macro_f1",
    "accuracy",
    "brier_score",
    "log_loss_nll",
    "ece_10bin",
    "mce_10bin",
    "mean_top1_conf",
    "overconfidence_gap",
    "f1_IT_ACCESS",
    "f1_NETWORK",
    "f1_APPLICATION",
]

SUMMARY_COLUMNS: list[str] = [
    "eval_slice",
    "model_type",
    "display_name",
    "is_production_eligible",
    "is_winner",
    "n_seeds",
    "n_samples",
    "macro_f1_mean",
    "macro_f1_std",
    "accuracy_mean",
    "accuracy_std",
    "brier_score_mean",
    "brier_score_std",
    "log_loss_nll_mean",
    "log_loss_nll_std",
    "ece_10bin_mean",
    "ece_10bin_std",
    "mce_10bin_mean",
    "mean_top1_conf_mean",
    "overconfidence_gap_mean",
]

RELIABILITY_BIN_COLUMNS: list[str] = [
    "eval_slice",
    "model_type",
    "display_name",
    "bin_index",
    "bin_lower",
    "bin_upper",
    "count",
    "proportion",
    "mean_confidence",
    "empirical_accuracy",
    "signed_gap",
    "abs_gap",
]

TIE_BREAK_TOLERANCE: float = 0.005


def preprocess_df_for_features(df: pd.DataFrame) -> list[str]:
    """Clean, mask PII, and format subject+body identically to production intake."""
    texts: list[str] = []
    subjects = df["subject"].tolist() if "subject" in df.columns else [None] * len(df)
    bodies = df["body"].tolist() if "body" in df.columns else [None] * len(df)

    for raw_subj, raw_body in zip(subjects, bodies):
        subj = None if raw_subj is None or pd.isna(raw_subj) else str(raw_subj)
        body = None if raw_body is None or pd.isna(raw_body) else str(raw_body)
        clean_subj, clean_body = clean_subject_and_body(subj, body)
        masked_subj, masked_body, _, _ = mask_email(clean_subj, clean_body)
        texts.append(format_email_for_embedding(masked_subj, masked_body))
    return texts


def _compute_paired_platt_vs_lr(
    per_seed_df: pd.DataFrame,
    selection_slice: str,
) -> dict[str, int | float | None]:
    """Compute paired per-seed stability differences (linear_svm_platt - l2_lr)."""
    slice_df = per_seed_df[per_seed_df["eval_slice"] == selection_slice]
    lr_rows = {
        int(row["seed"]): row
        for _, row in slice_df[slice_df["model_type"] == "l2_lr"].iterrows()
    }
    platt_rows = {
        int(row["seed"]): row
        for _, row in slice_df[slice_df["model_type"] == "linear_svm_platt"].iterrows()
    }
    common_seeds = sorted(set(lr_rows.keys()) & set(platt_rows.keys()))
    if not common_seeds:
        return {
            "n_common_seeds": 0,
            "n_seeds_platt_lower_ece": 0,
            "n_seeds_platt_lower_brier": 0,
            "mean_delta_ece_platt_minus_lr": None,
            "mean_delta_brier_platt_minus_lr": None,
        }

    delta_ece = [
        float(platt_rows[s]["ece_10bin"]) - float(lr_rows[s]["ece_10bin"])
        for s in common_seeds
    ]
    delta_brier = [
        float(platt_rows[s]["brier_score"]) - float(lr_rows[s]["brier_score"])
        for s in common_seeds
    ]
    return {
        "n_common_seeds": int(len(common_seeds)),
        "n_seeds_platt_lower_ece": int(sum(1 for d in delta_ece if d < 0.0)),
        "n_seeds_platt_lower_brier": int(sum(1 for d in delta_brier if d < 0.0)),
        "mean_delta_ece_platt_minus_lr": float(np.mean(delta_ece)),
        "mean_delta_brier_platt_minus_lr": float(np.mean(delta_brier)),
    }


def select_winning_calibrated_model(
    summary_df: pd.DataFrame,
    per_seed_df: pd.DataFrame,
    selection_slice: str = "known_it_only_if_present_else_all_it",
) -> dict[str, Any]:
    """Deterministically select the production-eligible calibrated classifier."""
    if summary_df.empty:
        raise ValueError("summary_df cannot be empty")
    available_slices = set(summary_df["eval_slice"].astype(str).tolist())
    if selection_slice == "known_it_only_if_present_else_all_it":
        resolved_slice = "known_it_only" if "known_it_only" in available_slices else "all_it"
    else:
        resolved_slice = selection_slice

    if resolved_slice not in available_slices:
        raise ValueError(
            f"Selection slice '{resolved_slice}' not present in summary_df slices {sorted(available_slices)}"
        )

    slice_summary = summary_df[summary_df["eval_slice"] == resolved_slice]
    eligible_df = slice_summary[
        slice_summary["model_type"].isin(CALIBRATED_PRODUCTION_ELIGIBLE)
    ].copy()
    if eligible_df.empty:
        raise ValueError(
            f"No production-eligible models found in slice '{resolved_slice}'"
        )

    candidates = [row.to_dict() for _, row in eligible_df.iterrows()]
    tol = TIE_BREAK_TOLERANCE

    min_ece = min(float(c["ece_10bin_mean"]) for c in candidates)
    ece_survivors = [
        c for c in candidates if (float(c["ece_10bin_mean"]) - min_ece) <= tol + 1e-12
    ]

    if len(ece_survivors) == 1:
        winner_row = ece_survivors[0]
        deciding_criterion = "ece_10bin_mean"
    else:
        min_brier = min(float(c["brier_score_mean"]) for c in ece_survivors)
        brier_survivors = [
            c
            for c in ece_survivors
            if (float(c["brier_score_mean"]) - min_brier) <= tol + 1e-12
        ]
        if len(brier_survivors) == 1:
            winner_row = brier_survivors[0]
            deciding_criterion = "brier_score_mean"
        else:
            max_f1 = max(float(c["macro_f1_mean"]) for c in brier_survivors)
            f1_survivors = [
                c
                for c in brier_survivors
                if (max_f1 - float(c["macro_f1_mean"])) <= tol + 1e-12
            ]
            if len(f1_survivors) == 1:
                winner_row = f1_survivors[0]
                deciding_criterion = "macro_f1_mean"
            else:
                ordered = sorted(
                    f1_survivors,
                    key=lambda c: (float(c["log_loss_nll_mean"]), str(c["model_type"])),
                )
                winner_row = ordered[0]
                nll_values = [float(c["log_loss_nll_mean"]) for c in ordered]
                if len(nll_values) >= 2 and abs(nll_values[0] - nll_values[1]) <= 1e-12:
                    deciding_criterion = "alphabetical_tiebreak"
                else:
                    deciding_criterion = "log_loss_nll_mean"

    winner_model_type = str(winner_row["model_type"])
    db_meta = MODEL_DB_METADATA[winner_model_type]
    paired_stats = _compute_paired_platt_vs_lr(per_seed_df, resolved_slice)

    rationale = (
        f"Selected '{winner_model_type}' on slice '{resolved_slice}' via "
        f"{deciding_criterion} (tolerance={tol:.3f}; linear_svm_uncal excluded as non-eligible). "
        f"ECE={float(winner_row['ece_10bin_mean']):.4f}, "
        f"Brier={float(winner_row['brier_score_mean']):.4f}, "
        f"Macro-F1={float(winner_row['macro_f1_mean']):.4f}, "
        f"NLL={float(winner_row['log_loss_nll_mean']):.4f}."
    )

    return {
        "winner_model_type": winner_model_type,
        "display_name": str(db_meta["display_name"]),
        "db_classifier_type": str(db_meta["classifier_type"]),
        "db_calibrator_type": str(db_meta["calibrator_type"]),
        "selection_slice": resolved_slice,
        "deciding_criterion": deciding_criterion,
        "rationale": rationale,
        "val_macro_f1_mean": float(winner_row["macro_f1_mean"]),
        "val_ece_mean": float(winner_row["ece_10bin_mean"]),
        "val_brier_mean": float(winner_row["brier_score_mean"]),
        "val_log_loss_mean": float(winner_row["log_loss_nll_mean"]),
        "n_seeds_platt_lower_ece": paired_stats["n_seeds_platt_lower_ece"],
        "n_seeds_platt_lower_brier": paired_stats["n_seeds_platt_lower_brier"],
        "mean_delta_ece_platt_minus_lr": paired_stats["mean_delta_ece_platt_minus_lr"],
        "mean_delta_brier_platt_minus_lr": paired_stats["mean_delta_brier_platt_minus_lr"],
        "paired_platt_vs_lr": paired_stats,
    }


def _build_summary_df(
    per_seed_df: pd.DataFrame,
    slices_order: Sequence[str],
) -> pd.DataFrame:
    """Aggregate per-seed metrics into mean/std rows across models and slices."""
    rows: list[dict[str, Any]] = []
    for slice_name in slices_order:
        for model_type in SUPPORTED_CLASSIFIERS:
            sub = per_seed_df[
                (per_seed_df["eval_slice"] == slice_name)
                & (per_seed_df["model_type"] == model_type)
            ]
            if sub.empty:
                continue
            db_meta = MODEL_DB_METADATA[model_type]
            n_seeds = int(len(sub))
            ddof = 1 if n_seeds > 1 else 0
            rows.append(
                {
                    "eval_slice": slice_name,
                    "model_type": model_type,
                    "display_name": str(db_meta["display_name"]),
                    "is_production_eligible": bool(db_meta["is_production_eligible"]),
                    "is_winner": False,
                    "n_seeds": n_seeds,
                    "n_samples": int(sub["n_samples"].iloc[0]),
                    "macro_f1_mean": float(np.mean(sub["macro_f1"])),
                    "macro_f1_std": float(np.std(sub["macro_f1"], ddof=ddof)),
                    "accuracy_mean": float(np.mean(sub["accuracy"])),
                    "accuracy_std": float(np.std(sub["accuracy"], ddof=ddof)),
                    "brier_score_mean": float(np.mean(sub["brier_score"])),
                    "brier_score_std": float(np.std(sub["brier_score"], ddof=ddof)),
                    "log_loss_nll_mean": float(np.mean(sub["log_loss_nll"])),
                    "log_loss_nll_std": float(np.std(sub["log_loss_nll"], ddof=ddof)),
                    "ece_10bin_mean": float(np.mean(sub["ece_10bin"])),
                    "ece_10bin_std": float(np.std(sub["ece_10bin"], ddof=ddof)),
                    "mce_10bin_mean": float(np.mean(sub["mce_10bin"])),
                    "mean_top1_conf_mean": float(np.mean(sub["mean_top1_conf"])),
                    "overconfidence_gap_mean": float(np.mean(sub["overconfidence_gap"])),
                }
            )
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def _format_markdown_report(
    metadata: dict[str, Any],
    summary_df: pd.DataFrame,
    confusion_df: pd.DataFrame,
) -> str:
    """Render thesis-ready Markdown summary containing zero raw PII or email text."""
    winner = metadata["winner"]
    paired = metadata["paired_platt_vs_lr"]
    lines: list[str] = [
        f"# Experiment E2: 3-Department Calibration & Winner Lock ({metadata['split']})",
        "",
        "## Dataset Hygiene & Slice Counts",
        f"- Train IT rows: `{metadata['n_train_it']}` (excluded NON_IT: `{metadata['n_train_non_it_excluded']}`)",
        f"- Eval IT rows (`all_it`): `{metadata['n_eval_it_all']}` (excluded NON_IT: `{metadata['n_eval_non_it_excluded']}`)",
        f"- Eval Known IT rows (`known_it_only`): `{metadata['n_eval_it_known']}`",
        f"- Eval Unseen IT rows: `{metadata['n_eval_it_unseen']}`",
        f"- Winner selection slice: `{metadata['selection_slice']}`",
        f"- Seeds: `{metadata['seeds']}` | `C={metadata['C']}` | `cv_folds={metadata['cv_folds']}` | `n_bins={metadata['n_bins']}`",
        "",
        "## Mean ± Std Calibration Comparison",
        "| Slice | Model | Eligible | Winner | Macro-F1 | ECE (10-bin) | Brier | NLL | Overconf Gap |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for _, row in summary_df.iterrows():
        lines.append(
            f"| `{row['eval_slice']}` | {row['display_name']} (`{row['model_type']}`) "
            f"| `{bool(row['is_production_eligible'])}` | `{bool(row['is_winner'])}` "
            f"| {row['macro_f1_mean']:.4f} ± {row['macro_f1_std']:.4f} "
            f"| {row['ece_10bin_mean']:.4f} ± {row['ece_10bin_std']:.4f} "
            f"| {row['brier_score_mean']:.4f} ± {row['brier_score_std']:.4f} "
            f"| {row['log_loss_nll_mean']:.4f} ± {row['log_loss_nll_std']:.4f} "
            f"| {row['overconfidence_gap_mean']:+.4f} |"
        )

    mean_d_ece = paired["mean_delta_ece_platt_minus_lr"]
    mean_d_brier = paired["mean_delta_brier_platt_minus_lr"]
    d_ece_str = "N/A" if mean_d_ece is None else f"{mean_d_ece:+.6f}"
    d_brier_str = "N/A" if mean_d_brier is None else f"{mean_d_brier:+.6f}"

    lines.extend(
        [
            "",
            "## 5-Seed Paired Stability (Platt Linear SVM vs L2 Logistic Regression)",
            f"- Common seeds compared: `{paired['n_common_seeds']}`",
            f"- Seeds where Platt SVM has lower ECE: `{paired['n_seeds_platt_lower_ece']}`",
            f"- Seeds where Platt SVM has lower Brier: `{paired['n_seeds_platt_lower_brier']}`",
            f"- Mean ΔECE (Platt − LR): `{d_ece_str}`",
            f"- Mean ΔBrier (Platt − LR): `{d_brier_str}`",
            "",
            "## Production Winner Lock (`model_versions` Mapping)",
            f"- Winning Model: **{winner['display_name']}** (`{winner['model_type']}`)",
            f"- `classifier_type`: `{winner['db_classifier_type']}`",
            f"- `calibrator_type`: `{winner['db_calibrator_type']}`",
            f"- Deciding Criterion: `{winner['deciding_criterion']}`",
            f"- Rationale: {winner['rationale']}",
            f"- Saved Artifact Path: `{metadata['artifact_path']}`",
            "",
            f"## Winner 3×3 Confusion Matrix (`seed={metadata['seeds'][0]}`, slice=`{metadata['selection_slice']}`)",
            "| True \\ Pred | pred_IT_ACCESS | pred_NETWORK | pred_APPLICATION |",
            "| :--- | ---: | ---: | ---: |",
        ]
    )
    for row_label, row_vals in confusion_df.iterrows():
        lines.append(
            f"| `{row_label}` | {int(row_vals['pred_IT_ACCESS'])} "
            f"| {int(row_vals['pred_NETWORK'])} | {int(row_vals['pred_APPLICATION'])} |"
        )
    lines.append("")
    return "\n".join(lines)


def _guarded_read_csv(
    path: Path,
    allow_locked_test: bool,
    locked_dir: Path,
) -> pd.DataFrame:
    """Enforce both default and explicit locked_test firewall checks before reading CSV."""
    assert_read_allowed(path, allow_locked_test=allow_locked_test)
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


def run_e2(
    *,
    split: str = "val",
    allow_locked_test: bool = False,
    splits_dir: Path | str = SPLITS_DIR,
    locked_dir: Path | str = LOCKED_TEST_DIR,
    out_tables_dir: Path | str = RESULTS_TABLES_DIR,
    out_figures_dir: Path | str = RESULTS_FIGURES_DIR,
    cache_dir: Path | str = PROCESSED_DIR / "embedding_cache",
    seeds: Sequence[int] = SEEDS,
    C: float = 1.0,
    cv_folds: int = 5,
    n_bins: int = 10,
    save_winner_artifact: Path | str | None = None,
) -> dict[str, Any]:
    """Execute Experiment E2 calibration benchmark and export all 7 thesis artifacts."""
    if split not in ("val", "test"):
        raise ValueError(f"Unsupported split '{split}'; expected 'val' or 'test'")
    if split == "test" and not allow_locked_test:
        raise PermissionError(
            "Refusing to run E2 on locked test split without --allow-locked-test"
        )

    seed_list = [int(s) for s in seeds]
    if not seed_list:
        raise ValueError("seeds cannot be empty")
    if int(n_bins) < 2:
        raise ValueError(f"n_bins must be >= 2, got {n_bins}")

    splits_path = Path(splits_dir)
    locked_path = Path(locked_dir)
    tables_dir = Path(out_tables_dir)
    figures_dir = Path(out_figures_dir)
    cache_path = Path(cache_dir)

    train_csv_path = splits_path / "train.csv"
    eval_csv_path = (
        splits_path / "val.csv"
        if split == "val"
        else locked_path / "test_balanced.csv"
    )

    train_df = _guarded_read_csv(train_csv_path, allow_locked_test=allow_locked_test, locked_dir=locked_path)
    eval_df = _guarded_read_csv(eval_csv_path, allow_locked_test=allow_locked_test, locked_dir=locked_path)

    for df_name, frame in (("train.csv", train_df), (eval_csv_path.name, eval_df)):
        missing = [col for col in ("department", "subject", "body") if col not in frame.columns]
        if missing:
            raise ValueError(f"{df_name} missing required columns: {missing}")

    if "novelty_split_tag" in train_df.columns:
        train_tags = train_df["novelty_split_tag"].fillna("").astype(str).str.strip()
        leaked_mask = train_tags.isin(("VAL_UNSEEN", "TEST_UNSEEN"))
        if bool(leaked_mask.any()):
            leaked_counts = train_tags[leaked_mask].value_counts().to_dict()
            raise ValueError(
                f"train.csv contains forbidden unseen novelty rows: {leaked_counts}"
            )

    train_is_it = train_df["department"].isin(IT_DEPARTMENTS)
    eval_is_it = eval_df["department"].isin(IT_DEPARTMENTS)
    n_train_non_it_excluded = int((~train_is_it).sum())
    n_eval_non_it_excluded = int((~eval_is_it).sum())

    train_it_df = train_df.loc[train_is_it].reset_index(drop=True)
    eval_it_df = eval_df.loc[eval_is_it].reset_index(drop=True)
    if train_it_df.empty or eval_it_df.empty:
        raise ValueError(
            f"IT-filtered splits cannot be empty (train_it={len(train_it_df)}, eval_it={len(eval_it_df)})"
        )

    if "novelty_split_tag" in eval_it_df.columns:
        eval_tags = eval_it_df["novelty_split_tag"].fillna("KNOWN").astype(str).str.strip()
        unseen_mask = eval_tags.isin(("VAL_UNSEEN", "TEST_UNSEEN")).to_numpy()
        known_mask = ~unseen_mask
    else:
        unseen_mask = np.zeros(len(eval_it_df), dtype=bool)
        known_mask = np.ones(len(eval_it_df), dtype=bool)

    n_eval_it_all = int(len(eval_it_df))
    n_eval_it_unseen = int(np.sum(unseen_mask))
    n_eval_it_known = int(np.sum(known_mask))

    if n_eval_it_unseen > 0:
        if n_eval_it_known == 0:
            raise ValueError("eval_df contains unseen IT rows but 0 KNOWN IT rows")
        eval_slices: dict[str, np.ndarray] = {
            "all_it": np.ones(n_eval_it_all, dtype=bool),
            "known_it_only": known_mask,
        }
    else:
        eval_slices = {
            "all_it": np.ones(n_eval_it_all, dtype=bool),
        }

    train_texts = preprocess_df_for_features(train_it_df)
    eval_texts = preprocess_df_for_features(eval_it_df)
    y_train_labels = train_it_df["department"].astype(str).tolist()
    y_eval_labels_all = eval_it_df["department"].astype(str).tolist()

    embedder = MiniLMEmbedder(cache_dir=cache_path)
    X_train_emb = embedder.encode(train_texts, cache_tag="e2_v1_masked_it_train")
    X_eval_emb = embedder.encode(eval_texts, cache_tag=f"e2_v1_masked_it_{split}")

    per_seed_rows: list[dict[str, Any]] = []
    first_seed = seed_list[0]
    first_seed_models: dict[str, ITDepartmentClassifier] = {}
    first_seed_eval_cache: dict[
        tuple[str, str],
        tuple[list[str], np.ndarray, list[Any], pd.DataFrame],
    ] = {}

    for model_type in SUPPORTED_CLASSIFIERS:
        db_meta = MODEL_DB_METADATA[model_type]
        for seed in seed_list:
            clf = ITDepartmentClassifier(
                model_type=model_type,  # type: ignore[arg-type]
                C=C,
                cv_folds=cv_folds,
                seed=seed,
                embedder=embedder,
            ).fit(X_train_emb, y_train_labels)
            proba_all = clf.predict_proba(X_eval_emb)

            if seed == first_seed:
                first_seed_models[model_type] = clf

            for slice_name, slice_mask in eval_slices.items():
                y_slice = [lbl for lbl, keep in zip(y_eval_labels_all, slice_mask) if keep]
                proba_slice = proba_all[slice_mask]
                summary, bins, cm_df = evaluate_calibration_suite(
                    y_slice,
                    proba_slice,
                    n_bins=n_bins,
                )
                row_dict: dict[str, Any] = {
                    "eval_slice": slice_name,
                    "model_type": model_type,
                    "display_name": str(db_meta["display_name"]),
                    "is_production_eligible": bool(db_meta["is_production_eligible"]),
                    "seed": int(seed),
                    **summary.to_dict(),
                }
                per_seed_rows.append(row_dict)

                if seed == first_seed:
                    first_seed_eval_cache[(slice_name, model_type)] = (
                        y_slice,
                        proba_slice,
                        bins,
                        cm_df,
                    )

    per_seed_df = pd.DataFrame(per_seed_rows, columns=PER_SEED_COLUMNS)
    summary_df = _build_summary_df(per_seed_df, list(eval_slices.keys()))

    selection_info = select_winning_calibrated_model(
        summary_df,
        per_seed_df,
        selection_slice="known_it_only_if_present_else_all_it",
    )
    resolved_slice = str(selection_info["selection_slice"])
    winner_model_type = str(selection_info["winner_model_type"])

    summary_df["is_winner"] = (
        (summary_df["eval_slice"] == resolved_slice)
        & (summary_df["model_type"] == winner_model_type)
    )

    # Export 7 thesis-ready artifacts
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    per_seed_path = tables_dir / f"e2_calibration_per_seed_{split}.csv"
    summary_path = tables_dir / f"e2_calibration_summary_{split}.csv"
    bins_path = tables_dir / f"e2_reliability_bins_{split}.csv"
    confusion_path = tables_dir / f"e2_winner_confusion_{split}.csv"
    metadata_path = tables_dir / f"e2_winner_metadata_{split}.json"
    markdown_path = tables_dir / f"e2_summary_{split}.md"
    figure_path = figures_dir / f"e2_reliability_diagram_{split}.png"

    per_seed_df.to_csv(per_seed_path, index=False, encoding="utf-8", lineterminator="\n")
    summary_df.to_csv(summary_path, index=False, encoding="utf-8", lineterminator="\n")

    bin_rows: list[dict[str, Any]] = []
    models_plot_input: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for model_type in SUPPORTED_CLASSIFIERS:
        db_meta = MODEL_DB_METADATA[model_type]
        display_name = str(db_meta["display_name"])
        y_slice, proba_slice, bins, _ = first_seed_eval_cache[(resolved_slice, model_type)]
        models_plot_input[display_name] = (encode_it_labels(y_slice), proba_slice)
        for b in bins:
            bin_rows.append(
                {
                    "eval_slice": resolved_slice,
                    "model_type": model_type,
                    "display_name": display_name,
                    **b.to_dict(),
                }
            )
    pd.DataFrame(bin_rows, columns=RELIABILITY_BIN_COLUMNS).to_csv(
        bins_path, index=False, encoding="utf-8", lineterminator="\n"
    )

    _, _, _, winner_cm_df = first_seed_eval_cache[(resolved_slice, winner_model_type)]
    winner_cm_df.to_csv(confusion_path, index=True, encoding="utf-8", lineterminator="\n")

    saved_artifact_str: str | None = None
    if save_winner_artifact is not None:
        saved_path = first_seed_models[winner_model_type].save(save_winner_artifact)
        saved_artifact_str = str(saved_path)

    n_slice_samples = len(first_seed_eval_cache[(resolved_slice, winner_model_type)][0])
    plot_reliability_diagram(
        models_eval=models_plot_input,
        out_path=figure_path,
        n_bins=n_bins,
        title="Reliability Diagram — 3-Department IT Classification",
        subtitle=(
            f"split={split} | slice={resolved_slice} | N={n_slice_samples} | "
            f"seed={first_seed} | {n_bins} bins"
        ),
    )

    metadata: dict[str, Any] = {
        "split": split,
        "seeds": seed_list,
        "C": float(C),
        "cv_folds": int(cv_folds),
        "n_bins": int(n_bins),
        "n_train_it": int(len(train_it_df)),
        "n_train_non_it_excluded": n_train_non_it_excluded,
        "n_eval_it_all": n_eval_it_all,
        "n_eval_it_known": n_eval_it_known,
        "n_eval_it_unseen": n_eval_it_unseen,
        "n_eval_non_it_excluded": n_eval_non_it_excluded,
        "selection_slice": resolved_slice,
        "winner": {
            "model_type": winner_model_type,
            "display_name": selection_info["display_name"],
            "db_classifier_type": selection_info["db_classifier_type"],
            "db_calibrator_type": selection_info["db_calibrator_type"],
            "deciding_criterion": selection_info["deciding_criterion"],
            "rationale": selection_info["rationale"],
            "val_macro_f1_mean": selection_info["val_macro_f1_mean"],
            "val_ece_mean": selection_info["val_ece_mean"],
            "val_brier_mean": selection_info["val_brier_mean"],
            "val_log_loss_mean": selection_info["val_log_loss_mean"],
        },
        "paired_platt_vs_lr": selection_info["paired_platt_vs_lr"],
        "artifact_path": saved_artifact_str,
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    markdown_path.write_text(
        _format_markdown_report(metadata, summary_df, winner_cm_df),
        encoding="utf-8",
    )

    return metadata


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for Experiment E2."""
    parser = argparse.ArgumentParser(
        description="Experiment E2: 3-Department Calibration & Production Winner Lock"
    )
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--allow-locked-test", action="store_true", default=False)
    parser.add_argument("--splits-dir", type=Path, default=SPLITS_DIR)
    parser.add_argument("--locked-dir", type=Path, default=LOCKED_TEST_DIR)
    parser.add_argument("--out-tables-dir", type=Path, default=RESULTS_TABLES_DIR)
    parser.add_argument("--out-figures-dir", type=Path, default=RESULTS_FIGURES_DIR)
    parser.add_argument("--cache-dir", type=Path, default=PROCESSED_DIR / "embedding_cache")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--C", type=float, default=1.0)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--n-bins", type=int, default=10)
    parser.add_argument("--save-winner-artifact", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for Experiment E2."""
    args = build_arg_parser().parse_args(argv)
    try:
        metadata = run_e2(
            split=args.split,
            allow_locked_test=args.allow_locked_test,
            splits_dir=args.splits_dir,
            locked_dir=args.locked_dir,
            out_tables_dir=args.out_tables_dir,
            out_figures_dir=args.out_figures_dir,
            cache_dir=args.cache_dir,
            seeds=args.seeds,
            C=args.C,
            cv_folds=args.cv_folds,
            n_bins=args.n_bins,
            save_winner_artifact=args.save_winner_artifact,
        )
    except PermissionError as exc:
        print(f"FIREWALL BLOCK: {exc}", file=sys.stderr)
        return 1

    winner = metadata["winner"]
    print(
        f"E2 COMPLETE ({metadata['split']}, slice={metadata['selection_slice']}): "
        f"winner={winner['model_type']} "
        f"[{winner['db_classifier_type']} / {winner['db_calibrator_type']}] | "
        f"ECE={winner['val_ece_mean']:.4f} | Brier={winner['val_brier_mean']:.4f} | "
        f"Macro-F1={winner['val_macro_f1_mean']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
