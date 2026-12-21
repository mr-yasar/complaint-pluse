"""Experiment E1: Gatekeeper, 3-Dept Representation, and PII Redaction Audit."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import (
    IT_DEPARTMENTS,
    LOCKED_TEST_DIR,
    PII_EVAL_DIR,
    PROCESSED_DIR,
    RESULTS_TABLES_DIR,
    SPLITS_DIR,
)
from core.cleaner import clean_subject_and_body
from core.embedder import MiniLMEmbedder, format_email_for_embedding
from core.gatekeeper import GatekeeperModel
from core.guards import safe_read_csv
from core.pii_masker import (
    PII_ENTITY_TYPES,
    abstract_pattern_shape,
    is_secret_leaked,
    mask_email,
)
from core.seeds import SEEDS, set_global_seed

PII_RECALL_TARGET: float = 0.95
DEFAULT_GATEKEEPER_ARTIFACT: Path = PROJECT_ROOT / "results" / "models" / "e1_gatekeeper.joblib"
THRESHOLD_SWEEP_GRID: np.ndarray = np.round(np.arange(0.10, 0.91, 0.01), 2)
MAX_HARD_NEG_FPR_CONSTRAINT: float = 0.10
MAX_OVERALL_FPR_CONSTRAINT: float = 0.20
FN_CATALOG_COLUMNS: list[str] = [
    "email_id",
    "missed_type",
    "value_length",
    "pattern_shape",
    "location",
]
GATEKEEPER_METRICS: tuple[str, ...] = (
    "gk_macro_f1",
    "gk_pr_auc",
    "gk_overall_fpr",
    "gk_hard_negative_fpr",
    "gk_it_recall",
    "tau_gk_tuned",
    "gk_macro_f1_tuned",
    "gk_overall_fpr_tuned",
    "gk_hard_negative_fpr_tuned",
    "gk_it_recall_tuned",
    "dept3_macro_f1",
    "dept3_accuracy",
)


def _sha256_file(path: Path) -> str:
    """Compute lowercase SHA-256 hex digest for a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_safe(obj: Any) -> Any:
    """Recursively convert numpy scalars and NaN/inf floats to pure JSON-safe Python values."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fval = float(obj)
        return fval if math.isfinite(fval) else None
    if obj is None or isinstance(obj, str):
        return obj
    return str(obj)


def _compute_gk_threshold_metrics(
    y_eval_it: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    non_it_mask: np.ndarray,
    hard_neg_mask: np.ndarray,
    it_eval_bin_mask: np.ndarray,
) -> dict[str, float]:
    """Compute binary gatekeeper classification metrics at a specific probability threshold."""
    y_pred = (y_prob >= float(threshold)).astype(np.int64)
    gk_macro_f1 = float(f1_score(y_eval_it, y_pred, average="macro", zero_division=0))
    gk_overall_fpr = (
        float(np.sum((y_pred == 1) & non_it_mask) / np.sum(non_it_mask))
        if np.any(non_it_mask)
        else float("nan")
    )
    gk_hard_neg_fpr = (
        float(np.sum((y_pred == 1) & hard_neg_mask) / np.sum(hard_neg_mask))
        if np.any(hard_neg_mask)
        else float("nan")
    )
    gk_it_recall = (
        float(np.sum((y_pred == 1) & it_eval_bin_mask) / np.sum(it_eval_bin_mask))
        if np.any(it_eval_bin_mask)
        else float("nan")
    )
    return {
        "threshold": float(threshold),
        "gk_macro_f1": gk_macro_f1,
        "gk_overall_fpr": gk_overall_fpr,
        "gk_hard_negative_fpr": gk_hard_neg_fpr,
        "gk_it_recall": gk_it_recall,
    }


def calibrate_gatekeeper_threshold(
    y_eval_it: np.ndarray,
    y_prob: np.ndarray,
    non_it_mask: np.ndarray,
    hard_neg_mask: np.ndarray,
    it_eval_bin_mask: np.ndarray,
    *,
    max_hard_neg_fpr: float = MAX_HARD_NEG_FPR_CONSTRAINT,
    max_overall_fpr: float = MAX_OVERALL_FPR_CONSTRAINT,
) -> tuple[float, str, dict[str, float], pd.DataFrame]:
    """Select tau_gk* strictly on val probabilities maximizing IT Recall under FPR caps."""
    sweep_rows: list[dict[str, Any]] = []
    has_hn = bool(np.any(hard_neg_mask))
    has_non_it = bool(np.any(non_it_mask))

    for tau in THRESHOLD_SWEEP_GRID:
        tval = float(tau)
        m = _compute_gk_threshold_metrics(
            y_eval_it, y_prob, tval, non_it_mask, hard_neg_mask, it_eval_bin_mask
        )
        hn_ok = (not has_hn) or (m["gk_hard_negative_fpr"] <= max_hard_neg_fpr + 1e-12)
        ov_ok = (not has_non_it) or (m["gk_overall_fpr"] <= max_overall_fpr + 1e-12)
        feasible = bool(hn_ok and ov_ok)
        sweep_rows.append(
            {
                "threshold": round(tval, 2),
                "gk_macro_f1": round(m["gk_macro_f1"], 6),
                "gk_overall_fpr": round(m["gk_overall_fpr"], 6) if math.isfinite(m["gk_overall_fpr"]) else float("nan"),
                "gk_hard_negative_fpr": round(m["gk_hard_negative_fpr"], 6) if math.isfinite(m["gk_hard_negative_fpr"]) else float("nan"),
                "gk_it_recall": round(m["gk_it_recall"], 6) if math.isfinite(m["gk_it_recall"]) else float("nan"),
                "feasible_tier1": feasible,
            }
        )

    sweep_df = pd.DataFrame(sweep_rows)
    feasible_rows = [r for r in sweep_rows if r["feasible_tier1"]]

    def _hn_sort_val(r: dict[str, Any]) -> float:
        v = r["gk_hard_negative_fpr"]
        return float(v) if math.isfinite(float(v)) else 0.0

    def _rec_sort_val(r: dict[str, Any]) -> float:
        v = r["gk_it_recall"]
        return float(v) if math.isfinite(float(v)) else 0.0

    if feasible_rows:
        tier = "TIER1_FPR_CONSTRAINED"
        best = max(
            feasible_rows,
            key=lambda r: (
                round(_rec_sort_val(r), 6),
                round(float(r["gk_macro_f1"]), 6),
                -round(_hn_sort_val(r), 6),
                -round(abs(float(r["threshold"]) - 0.50), 6),
            ),
        )
    else:
        tier = "TIER2_MACRO_F1_FALLBACK"
        best = max(
            sweep_rows,
            key=lambda r: (
                round(float(r["gk_macro_f1"]), 6),
                round(_rec_sort_val(r), 6),
                -round(_hn_sort_val(r), 6),
                -round(abs(float(r["threshold"]) - 0.50), 6),
            ),
        )

    best_tau = float(best["threshold"])
    best_metrics = _compute_gk_threshold_metrics(
        y_eval_it, y_prob, best_tau, non_it_mask, hard_neg_mask, it_eval_bin_mask
    )
    return best_tau, tier, best_metrics, sweep_df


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


def evaluate_pii_dataset(
    pii_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Audit mask_email() against ground-truth pii_entities_json with privacy-safe FN shapes."""
    tp_counts: dict[str, int] = {t: 0 for t in PII_ENTITY_TYPES}
    fn_counts: dict[str, int] = {t: 0 for t in PII_ENTITY_TYPES}
    fp_counts: dict[str, int] = {t: 0 for t in PII_ENTITY_TYPES}
    fn_records: list[dict[str, Any]] = []

    for _, row in pii_df.iterrows():
        email_id = str(row["email_id"])
        raw_subj = "" if row["subject"] is None or pd.isna(row["subject"]) else str(row["subject"])
        raw_body = "" if row["body"] is None or pd.isna(row["body"]) else str(row["body"])
        masked_subj, masked_body, _, detected_types = mask_email(raw_subj, raw_body)
        masked_combined = f"{masked_subj}\n{masked_body}"

        raw_json = row["pii_entities_json"]
        entities = json.loads(str(raw_json)) if raw_json is not None and not pd.isna(raw_json) else []

        for ent_type in PII_ENTITY_TYPES:
            expected_items = [
                ent for ent in entities if isinstance(ent, dict) and ent.get("type") == ent_type
            ]
            detected_n = int(detected_types.get(ent_type, 0))

            for ent in expected_items:
                raw_val = str(ent.get("value", ""))
                if raw_val and not is_secret_leaked(masked_combined, raw_val) and detected_n > 0:
                    tp_counts[ent_type] += 1
                else:
                    fn_counts[ent_type] += 1
                    in_subj = bool(raw_val and raw_val in raw_subj)
                    in_body = bool(raw_val and raw_val in raw_body)
                    if in_subj and in_body:
                        loc = "both"
                    elif in_subj:
                        loc = "subject"
                    else:
                        loc = "body"
                    fn_records.append(
                        {
                            "email_id": email_id,
                            "missed_type": ent_type,
                            "value_length": int(len(raw_val)),
                            "pattern_shape": abstract_pattern_shape(raw_val),
                            "location": loc,
                        }
                    )

            fp_counts[ent_type] += max(0, detected_n - len(expected_items))

    metric_rows: list[dict[str, Any]] = []
    for ent_type in PII_ENTITY_TYPES:
        tp = tp_counts[ent_type]
        fn = fn_counts[ent_type]
        fp = fp_counts[ent_type]
        expected = tp + fn
        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else (1.0 if expected == 0 else 0.0)
        recall = float(tp / expected) if expected > 0 else 1.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        leak_rate = float(fn / expected) if expected > 0 else 0.0
        status = "PASS" if recall >= PII_RECALL_TARGET else "WARNING"
        metric_rows.append(
            {
                "entity_type": ent_type,
                "expected_count": int(expected),
                "tp": int(tp),
                "fn": int(fn),
                "fp": int(fp),
                "precision": round(precision, 6),
                "recall": round(recall, 6),
                "f1": round(f1, 6),
                "leak_rate": round(leak_rate, 6),
                "status": status,
            }
        )

    tot_tp = sum(tp_counts.values())
    tot_fn = sum(fn_counts.values())
    tot_fp = sum(fp_counts.values())
    tot_expected = tot_tp + tot_fn
    tot_prec = float(tot_tp / (tot_tp + tot_fp)) if (tot_tp + tot_fp) > 0 else (1.0 if tot_expected == 0 else 0.0)
    tot_rec = float(tot_tp / tot_expected) if tot_expected > 0 else 1.0
    tot_f1 = (2.0 * tot_prec * tot_rec / (tot_prec + tot_rec)) if (tot_prec + tot_rec) > 0 else 0.0
    tot_leak = float(tot_fn / tot_expected) if tot_expected > 0 else 0.0
    overall_status = "PASS" if tot_rec >= PII_RECALL_TARGET else "WARNING"

    metric_rows.append(
        {
            "entity_type": "OVERALL_MICRO",
            "expected_count": int(tot_expected),
            "tp": int(tot_tp),
            "fn": int(tot_fn),
            "fp": int(tot_fp),
            "precision": round(tot_prec, 6),
            "recall": round(tot_rec, 6),
            "f1": round(tot_f1, 6),
            "leak_rate": round(tot_leak, 6),
            "status": overall_status,
        }
    )

    metrics_df = pd.DataFrame(metric_rows)
    fn_catalog_df = pd.DataFrame(fn_records, columns=FN_CATALOG_COLUMNS)
    summary = {
        "n_pii_rows": int(len(pii_df)),
        "overall_pii_recall": round(tot_rec, 6),
        "overall_pii_precision": round(tot_prec, 6),
        "overall_pii_f1": round(tot_f1, 6),
        "pii_status": overall_status,
        "fn_count": int(tot_fn),
    }
    return metrics_df, fn_catalog_df, summary


def _summarize_by_backend(per_seed_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-seed metrics into mean and std by backend."""
    rows: list[dict[str, Any]] = []
    for backend, grp in per_seed_df.groupby("backend", sort=False):
        row: dict[str, Any] = {"backend": str(backend), "n_seeds": int(len(grp))}
        for metric in GATEKEEPER_METRICS:
            vals = pd.to_numeric(grp[metric], errors="coerce").dropna()
            if len(vals) == 0:
                row[f"{metric}_mean"] = float("nan")
                row[f"{metric}_std"] = float("nan")
            elif len(vals) == 1:
                row[f"{metric}_mean"] = round(float(vals.iloc[0]), 6)
                row[f"{metric}_std"] = 0.0
            else:
                row[f"{metric}_mean"] = round(float(vals.mean()), 6)
                row[f"{metric}_std"] = round(float(vals.std(ddof=1)), 6)
        rows.append(row)
    return pd.DataFrame(rows)


def _format_summary_markdown(
    *,
    split: str,
    summary_df: pd.DataFrame,
    pii_metrics_df: pd.DataFrame,
    metadata: dict[str, Any],
) -> str:
    """Render clean Markdown summary tables for Experiment E1."""
    lines: list[str] = [
        f"# Experiment E1 Summary (`split={split}`)",
        "",
        f"- **Train Rows:** {metadata['n_train']} | **Eval Rows:** {metadata['n_eval']} | "
        f"**Hard Negatives:** {metadata['n_hard_negatives']} | **Seeds:** {metadata['seeds']}",
        f"- **MiniLM Skipped:** `{metadata['skip_minilm']}` | "
        f"**Overall PII Recall:** `{metadata['overall_pii_recall']:.4f}` (`{metadata['pii_status']}`)",
        "",
        "## Part A1 — Gatekeeper at Default Threshold (0.50, Mean ± Std)",
        "",
        "| Backend | GK Macro-F1 | GK PR-AUC | Overall FPR | Hard-Neg FPR | IT Recall | 3-Dept Macro-F1 | 3-Dept Acc |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]

    def _fmt(row: pd.Series, col: str) -> str:
        mean_v = row[f"{col}_mean"]
        std_v = row[f"{col}_std"]
        if pd.isna(mean_v):
            return "NaN"
        return f"{mean_v:.4f} ± {0.0 if pd.isna(std_v) else std_v:.4f}"

    for _, row in summary_df.iterrows():
        lines.append(
            f"| `{row['backend']}` | {_fmt(row, 'gk_macro_f1')} | {_fmt(row, 'gk_pr_auc')} | "
            f"{_fmt(row, 'gk_overall_fpr')} | {_fmt(row, 'gk_hard_negative_fpr')} | "
            f"{_fmt(row, 'gk_it_recall')} | {_fmt(row, 'dept3_macro_f1')} | {_fmt(row, 'dept3_accuracy')} |"
        )

    lines.extend(
        [
            "",
            "## Part A2 — Gatekeeper at Calibrated Threshold (`tau_gk*`, Mean ± Std)",
            "",
            "| Backend | `tau_gk*` | GK Macro-F1 | Overall FPR | Hard-Neg FPR | IT Recall |",
            "| :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    for _, row in summary_df.iterrows():
        lines.append(
            f"| `{row['backend']}` | {_fmt(row, 'tau_gk_tuned')} | {_fmt(row, 'gk_macro_f1_tuned')} | "
            f"{_fmt(row, 'gk_overall_fpr_tuned')} | {_fmt(row, 'gk_hard_negative_fpr_tuned')} | "
            f"{_fmt(row, 'gk_it_recall_tuned')} |"
        )

    if metadata.get("winner_gatekeeper"):
        wg = metadata["winner_gatekeeper"]
        lines.extend(
            [
                "",
                f"- **Selected Winner Artifact:** `{wg.get('artifact_path') or 'NOT_SAVED'}` | "
                f"backend=`{wg['backend']}` | `tau_gk*={wg['threshold']:.2f}` | tier=`{wg['selection_tier']}`",
            ]
        )

    lines.extend(
        [
            "",
            "## Part B — PII Redaction Audit",
            "",
            "| Entity Type | Expected | TP | FN | FP | Precision | Recall | F1 | Status |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
        ]
    )
    for _, prow in pii_metrics_df.iterrows():
        lines.append(
            f"| `{prow['entity_type']}` | {int(prow['expected_count'])} | {int(prow['tp'])} | "
            f"{int(prow['fn'])} | {int(prow['fp'])} | {prow['precision']:.4f} | "
            f"{prow['recall']:.4f} | {prow['f1']:.4f} | `{prow['status']}` |"
        )
    lines.append("")
    return "\n".join(lines)


def run_e1(
    split: str = "val",
    allow_locked_test: bool = False,
    splits_dir: Path = SPLITS_DIR,
    pii_eval_dir: Path = PII_EVAL_DIR,
    locked_dir: Path = LOCKED_TEST_DIR,
    out_dir: Path = RESULTS_TABLES_DIR,
    cache_dir: Path = PROCESSED_DIR / "embedding_cache",
    seeds: Sequence[int] = SEEDS,
    skip_minilm: bool = False,
    save_gatekeeper_artifact: Path | None = None,
    locked_gatekeeper_artifact: Path | None = None,
) -> dict[str, Any]:
    """Execute Experiment E1 on val or sealed test split and persist all outputs."""
    if split not in ("val", "test"):
        raise ValueError(f"split must be 'val' or 'test', got {split!r}")
    if split == "test" and not allow_locked_test:
        raise PermissionError(
            "Refusing to evaluate locked test split without --allow-locked-test"
        )
    if split == "test" and locked_gatekeeper_artifact is None:
        raise ValueError(
            "Refusing to retune gatekeeper threshold on locked test split without --locked-gatekeeper-artifact"
        )

    locked_gk: GatekeeperModel | None = None
    frozen_tau_gk: float | None = None
    if split == "test":
        assert locked_gatekeeper_artifact is not None
        locked_gk = GatekeeperModel.load(Path(locked_gatekeeper_artifact))
        frozen_tau_gk = float(locked_gk.threshold)

    train_path = Path(splits_dir) / "train.csv"
    eval_path = (
        Path(splits_dir) / "val.csv"
        if split == "val"
        else Path(locked_dir) / "test_balanced.csv"
    )
    pii_path = (
        Path(pii_eval_dir) / "pii_dev_100.csv"
        if split == "val"
        else Path(locked_dir) / "pii_final_100.csv"
    )

    read_kwargs = {
        "dtype": {
            "email_id": str,
            "department": str,
            "template_id": str,
            "sub_issue_id": str,
            "novelty_split_tag": str,
            "source_type": str,
            "subject": str,
            "body": str,
            "pii_entities_json": str,
        },
        "keep_default_na": True,
        "locked_dir": Path(locked_dir),
    }
    train_df = safe_read_csv(train_path, allow_locked_test=False, **read_kwargs)
    eval_df = safe_read_csv(eval_path, allow_locked_test=allow_locked_test, **read_kwargs)
    pii_df = safe_read_csv(pii_path, allow_locked_test=allow_locked_test, **read_kwargs)

    train_texts = preprocess_df_for_features(train_df)
    eval_texts = preprocess_df_for_features(eval_df)

    embedder: MiniLMEmbedder | None = None
    X_train_emb: np.ndarray | None = None
    X_eval_emb: np.ndarray | None = None
    minilm_latency: dict[str, Any] | None = None

    if not skip_minilm:
        embedder = MiniLMEmbedder(cache_dir=Path(cache_dir))
        X_train_emb = embedder.encode(train_texts, cache_tag="e1_train")
        X_eval_emb = embedder.encode(eval_texts, cache_tag=f"e1_{split}")
        if eval_texts:
            minilm_latency = embedder.benchmark_single_latency(eval_texts[:20], warmup=2)

    y_train_it = (train_df["department"].astype(str) != "NON_IT").astype(np.int64).to_numpy()
    y_eval_it = (eval_df["department"].astype(str) != "NON_IT").astype(np.int64).to_numpy()

    hard_neg_col = (
        pd.to_numeric(eval_df["is_hard_negative"], errors="coerce").fillna(0).astype(int)
        if "is_hard_negative" in eval_df.columns
        else pd.Series([0] * len(eval_df))
    )
    non_it_mask = y_eval_it == 0
    hard_neg_mask = non_it_mask & (hard_neg_col.to_numpy() == 1)
    it_eval_bin_mask = y_eval_it == 1

    it_train_mask = train_df["department"].isin(IT_DEPARTMENTS).to_numpy()
    it_eval_mask = eval_df["department"].isin(IT_DEPARTMENTS).to_numpy()
    y_train_dept3 = train_df.loc[it_train_mask, "department"].astype(str).tolist()
    y_eval_dept3 = eval_df.loc[it_eval_mask, "department"].astype(str).tolist()
    train_it_texts = [t for t, keep in zip(train_texts, it_train_mask) if keep]
    eval_it_texts = [t for t, keep in zip(eval_texts, it_eval_mask) if keep]

    backends = ["tfidf"] if skip_minilm else ["tfidf", "minilm"]
    per_seed_rows: list[dict[str, Any]] = []
    sweep_frames: list[pd.DataFrame] = []
    first_seed_models: dict[str, tuple[GatekeeperModel, dict[str, Any]]] = {}
    seed_list = [int(s) for s in seeds]
    first_seed = seed_list[0]

    for backend in backends:
        for seed in seed_list:
            set_global_seed(seed)

            # Task A1: Binary Non-IT Gatekeeper
            gk = GatekeeperModel(backend=backend, threshold=0.50, seed=seed, embedder=embedder)
            gk.fit(
                texts=train_texts if backend == "tfidf" else None,
                y_is_it=y_train_it,
                X_emb=X_train_emb if backend == "minilm" else None,
            )
            y_prob = gk.predict_proba_it(
                texts=eval_texts if backend == "tfidf" else None,
                X_emb=X_eval_emb if backend == "minilm" else None,
            )
            m_def = _compute_gk_threshold_metrics(
                y_eval_it, y_prob, 0.50, non_it_mask, hard_neg_mask, it_eval_bin_mask
            )
            gk_pr_auc = (
                float(average_precision_score(y_eval_it, y_prob))
                if len(np.unique(y_eval_it)) > 1
                else float("nan")
            )

            if split == "val":
                tau_tuned, sel_tier, m_tuned, sweep_df = calibrate_gatekeeper_threshold(
                    y_eval_it, y_prob, non_it_mask, hard_neg_mask, it_eval_bin_mask
                )
                if seed == first_seed:
                    sf = sweep_df.copy()
                    sf.insert(0, "backend", backend)
                    sf.insert(1, "seed", seed)
                    sweep_frames.append(sf)
            else:
                assert frozen_tau_gk is not None
                tau_tuned = float(frozen_tau_gk)
                sel_tier = "FROZEN_FROM_LOCKED_ARTIFACT"
                m_tuned = _compute_gk_threshold_metrics(
                    y_eval_it, y_prob, tau_tuned, non_it_mask, hard_neg_mask, it_eval_bin_mask
                )

            # Task A2: 3-Department IT-Only Representation
            if backend == "tfidf":
                vec3 = TfidfVectorizer(ngram_range=(1, 2), max_features=10000, sublinear_tf=True)
                X_it_tr = vec3.fit_transform(train_it_texts)
                X_it_ev = vec3.transform(eval_it_texts)
            else:
                assert X_train_emb is not None and X_eval_emb is not None
                X_it_tr = X_train_emb[it_train_mask]
                X_it_ev = X_eval_emb[it_eval_mask]

            clf3 = LogisticRegression(max_iter=1000, solver="lbfgs", random_state=seed)
            clf3.fit(X_it_tr, y_train_dept3)
            pred_dept3 = clf3.predict(X_it_ev)
            dept3_macro_f1 = float(
                f1_score(
                    y_eval_dept3,
                    pred_dept3,
                    labels=list(IT_DEPARTMENTS),
                    average="macro",
                    zero_division=0,
                )
            )
            dept3_accuracy = float(accuracy_score(y_eval_dept3, pred_dept3))

            if seed == first_seed:
                gk.threshold = float(tau_tuned)
                gk.metadata["threshold"] = float(tau_tuned)
                first_seed_models[backend] = (
                    gk,
                    {
                        "backend": backend,
                        "threshold": float(tau_tuned),
                        "selection_tier": sel_tier,
                        "gk_pr_auc": float(gk_pr_auc) if math.isfinite(gk_pr_auc) else None,
                        "val_metrics_default_050": _json_safe(m_def),
                        "val_metrics_tuned": _json_safe(m_tuned),
                    },
                )

            per_seed_rows.append(
                {
                    "split": split,
                    "backend": backend,
                    "seed": seed,
                    "gk_macro_f1": round(m_def["gk_macro_f1"], 6),
                    "gk_pr_auc": round(gk_pr_auc, 6) if math.isfinite(gk_pr_auc) else float("nan"),
                    "gk_overall_fpr": round(m_def["gk_overall_fpr"], 6) if math.isfinite(m_def["gk_overall_fpr"]) else float("nan"),
                    "gk_hard_negative_fpr": round(m_def["gk_hard_negative_fpr"], 6) if math.isfinite(m_def["gk_hard_negative_fpr"]) else float("nan"),
                    "gk_it_recall": round(m_def["gk_it_recall"], 6) if math.isfinite(m_def["gk_it_recall"]) else float("nan"),
                    "tau_gk_tuned": round(tau_tuned, 2),
                    "gk_selection_tier": sel_tier,
                    "gk_macro_f1_tuned": round(m_tuned["gk_macro_f1"], 6),
                    "gk_overall_fpr_tuned": round(m_tuned["gk_overall_fpr"], 6) if math.isfinite(m_tuned["gk_overall_fpr"]) else float("nan"),
                    "gk_hard_negative_fpr_tuned": round(m_tuned["gk_hard_negative_fpr"], 6) if math.isfinite(m_tuned["gk_hard_negative_fpr"]) else float("nan"),
                    "gk_it_recall_tuned": round(m_tuned["gk_it_recall"], 6) if math.isfinite(m_tuned["gk_it_recall"]) else float("nan"),
                    "dept3_macro_f1": round(dept3_macro_f1, 6),
                    "dept3_accuracy": round(dept3_accuracy, 6),
                }
            )

    per_seed_df = pd.DataFrame(per_seed_rows)
    summary_df = _summarize_by_backend(per_seed_df)
    pii_metrics_df, fn_catalog_df, pii_summary = evaluate_pii_dataset(pii_df)

    winner_info: dict[str, Any] | None = None
    if split == "val" and first_seed_models:
        def _rank_key(item: tuple[str, tuple[GatekeeperModel, dict[str, Any]]]) -> tuple:
            _, (_, info) = item
            mt = info["val_metrics_tuned"]
            tier_score = 1 if info["selection_tier"] == "TIER1_FPR_CONSTRAINED" else 0
            hn_v = mt.get("gk_hard_negative_fpr")
            hn_num = float(hn_v) if hn_v is not None else 0.0
            rec_v = mt.get("gk_it_recall")
            rec_num = float(rec_v) if rec_v is not None else 0.0
            pr_v = info.get("gk_pr_auc")
            pr_num = float(pr_v) if pr_v is not None else 0.0
            return (
                tier_score,
                round(float(mt["gk_macro_f1"]), 6),
                round(rec_num, 6),
                -round(hn_num, 6),
                round(pr_num, 6),
            )

        winner_backend, (winner_gk, w_meta) = max(first_seed_models.items(), key=_rank_key)
        winner_info = dict(w_meta)
        winner_info["artifact_path"] = None
        if save_gatekeeper_artifact is not None:
            art_path = Path(save_gatekeeper_artifact)
            winner_gk.metadata.update(
                {
                    "threshold": float(winner_info["threshold"]),
                    "threshold_source": "TUNED_ON_VAL",
                    "selection_tier": winner_info["selection_tier"],
                    "val_metrics_default_050": winner_info["val_metrics_default_050"],
                    "val_metrics_tuned": winner_info["val_metrics_tuned"],
                    "train_csv_sha256": _sha256_file(train_path),
                    "val_csv_sha256": _sha256_file(eval_path),
                }
            )
            winner_gk.save(art_path)
            winner_info["artifact_path"] = str(art_path)
    elif split == "test" and locked_gk is not None:
        winner_info = {
            "backend": locked_gk.backend,
            "threshold": float(locked_gk.threshold),
            "selection_tier": "FROZEN_FROM_LOCKED_ARTIFACT",
            "artifact_path": str(locked_gatekeeper_artifact),
        }

    metadata: dict[str, Any] = _json_safe(
        {
            "split": split,
            "seeds": seed_list,
            "skip_minilm": bool(skip_minilm),
            "n_train": int(len(train_df)),
            "n_eval": int(len(eval_df)),
            "n_hard_negatives": int(np.sum(hard_neg_mask)),
            "n_pii_rows": pii_summary["n_pii_rows"],
            "overall_pii_recall": pii_summary["overall_pii_recall"],
            "pii_status": pii_summary["pii_status"],
            "train_csv_sha256": _sha256_file(train_path),
            "eval_csv_sha256": _sha256_file(eval_path),
            "threshold_source": "TUNED_ON_VAL" if split == "val" else "FROZEN_FROM_LOCKED_ARTIFACT",
            "winner_gatekeeper": winner_info,
            "minilm_latency_ms": minilm_latency,
            "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        }
    )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    per_seed_path = out_path / f"e1_gatekeeper_per_seed_{split}.csv"
    summary_path = out_path / f"e1_gatekeeper_summary_{split}.csv"
    pii_metrics_path = out_path / f"e1_pii_metrics_{split}.csv"
    fn_catalog_path = out_path / f"e1_pii_fn_catalog_{split}.csv"
    summary_md_path = out_path / f"e1_summary_{split}.md"
    metadata_path = out_path / f"e1_run_metadata_{split}.json"

    per_seed_df.to_csv(per_seed_path, index=False, encoding="utf-8", lineterminator="\n")
    summary_df.to_csv(summary_path, index=False, encoding="utf-8", lineterminator="\n")
    pii_metrics_df.to_csv(pii_metrics_path, index=False, encoding="utf-8", lineterminator="\n")
    fn_catalog_df.to_csv(fn_catalog_path, index=False, encoding="utf-8", lineterminator="\n")
    outputs_map: dict[str, Path] = {
        "per_seed": per_seed_path,
        "summary": summary_path,
        "pii_metrics": pii_metrics_path,
        "fn_catalog": fn_catalog_path,
        "summary_md": summary_md_path,
        "metadata": metadata_path,
    }
    if sweep_frames:
        sweep_path = out_path / f"e1_threshold_sweep_{split}.csv"
        pd.concat(sweep_frames, ignore_index=True).to_csv(
            sweep_path, index=False, encoding="utf-8", lineterminator="\n"
        )
        outputs_map["threshold_sweep"] = sweep_path
    summary_md_path.write_text(
        _format_summary_markdown(
            split=split,
            summary_df=summary_df,
            pii_metrics_df=pii_metrics_df,
            metadata=metadata,
        ),
        encoding="utf-8",
    )
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {
        "metadata": metadata,
        "per_seed": per_seed_df,
        "summary": summary_df,
        "pii_metrics": pii_metrics_df,
        "fn_catalog": fn_catalog_df,
        "outputs": outputs_map,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for Experiment E1."""
    parser = argparse.ArgumentParser(
        description="Run Experiment E1: Gatekeeper, 3-Dept representation, and PII audit."
    )
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--allow-locked-test", action="store_true", default=False)
    parser.add_argument("--splits-dir", type=Path, default=SPLITS_DIR)
    parser.add_argument("--pii-eval-dir", type=Path, default=PII_EVAL_DIR)
    parser.add_argument("--locked-dir", type=Path, default=LOCKED_TEST_DIR)
    parser.add_argument("--out-dir", type=Path, default=RESULTS_TABLES_DIR)
    parser.add_argument("--cache-dir", type=Path, default=PROCESSED_DIR / "embedding_cache")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--skip-minilm", action="store_true", default=False)
    parser.add_argument("--save-gatekeeper-artifact", type=Path, default=None)
    parser.add_argument("--locked-gatekeeper-artifact", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    save_artifact = args.save_gatekeeper_artifact
    if (
        args.split == "val"
        and save_artifact is None
        and args.out_dir.resolve() == RESULTS_TABLES_DIR.resolve()
    ):
        save_artifact = DEFAULT_GATEKEEPER_ARTIFACT
    try:
        result = run_e1(
            split=args.split,
            allow_locked_test=args.allow_locked_test,
            splits_dir=args.splits_dir,
            pii_eval_dir=args.pii_eval_dir,
            locked_dir=args.locked_dir,
            out_dir=args.out_dir,
            cache_dir=args.cache_dir,
            seeds=args.seeds,
            skip_minilm=args.skip_minilm,
            save_gatekeeper_artifact=save_artifact,
            locked_gatekeeper_artifact=args.locked_gatekeeper_artifact,
        )
    except (PermissionError, ValueError) as exc:
        print(f"FIREWALL BLOCKED: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(result["metadata"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
