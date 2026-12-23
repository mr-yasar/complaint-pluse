"""Phase 9, Step 9.1 — One-Shot Sealed Locked-Test Evaluation (Zero Tuning, Full Statistical Rigor).

Outputs under results/tables/:
  - e9_locked_test_final_report.json
  - e9_locked_test_summary.md
  - e9_val_vs_locked_test_comparison.csv
  - e9_error_taxonomy_masked.csv
  - e9_thesis_chapter4_tables.tex

Outputs under results/figures/:
  - e9_locked_test_confusion_and_ablation.png
  - e9_val_vs_locked_test_generalization.png
  - e9_locked_test_calibration_and_risk_coverage.png
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
import struct
import subprocess
import sys
import time
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

from config.settings import IT_DEPARTMENTS, LOCKED_TEST_DIR, PROJECT_ROOT as ROOT_DIR, RESULTS_FIGURES_DIR, RESULTS_TABLES_DIR
from core.calibration import CLASS_TO_IDX, compute_multiclass_brier, compute_top1_ece
from core.guards import safe_read_csv
from core.pii_masker import PII_ENTITY_TYPES, is_secret_leaked, mask_text
from core.pipeline_engine import ComplaintPulseEngine
from core.priority import DEFAULT_ASYMMETRIC_COST_MATRIX, PRIORITY_LEVELS, PRIORITY_TO_IDX
from core.routing_eval import (
    compute_crs_calibration_suite,
    compute_risk_coverage,
    holm_bonferroni_adjust,
    mcnemar_exact_test,
)
from core.summarizer import LexRankSummarizer, SummarizerConfig

SEED: int = 42
N_BOOTSTRAP: int = 2000

LOCKED_MANIFEST_PATH: Path = LOCKED_TEST_DIR / "MANIFEST.sha256"
MODEL_MANIFEST_PATH: Path = ROOT_DIR / "results" / "models" / "PHASE1_TO_5_ARTIFACT_MANIFEST.json"

REPORT_JSON_PATH: Path = RESULTS_TABLES_DIR / "e9_locked_test_final_report.json"
SUMMARY_MD_PATH: Path = RESULTS_TABLES_DIR / "e9_locked_test_summary.md"
VAL_VS_LOCKED_CSV_PATH: Path = RESULTS_TABLES_DIR / "e9_val_vs_locked_test_comparison.csv"
ERROR_TAXONOMY_CSV_PATH: Path = RESULTS_TABLES_DIR / "e9_error_taxonomy_masked.csv"
LATEX_TABLES_PATH: Path = RESULTS_TABLES_DIR / "e9_thesis_chapter4_tables.tex"

FIG1_PATH: Path = RESULTS_FIGURES_DIR / "e9_locked_test_confusion_and_ablation.png"
FIG2_PATH: Path = RESULTS_FIGURES_DIR / "e9_val_vs_locked_test_generalization.png"
FIG3_PATH: Path = RESULTS_FIGURES_DIR / "e9_locked_test_calibration_and_risk_coverage.png"

_DIAG_TOKEN_RE = re.compile(r"\b(?:ORA-\d+|ERR-[A-Z0-9-]+|HTTP\s*[45]\d{2}|v\d+\.\d+\.\d+|KB-?\d+|REQ-?\d+|INC-?\d+)\b", re.IGNORECASE)
_OKABE_BLUE = "#0072B2"
_OKABE_ORANGE = "#D55E00"
_OKABE_GREEN = "#009E73"
_OKABE_PURPLE = "#CC79A7"
_OKABE_YELLOW = "#E69F00"
_OKABE_SKY = "#56B4E9"
_SLATE = "#374151"


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        return fv if math.isfinite(fv) else 0.0
    if obj is None or isinstance(obj, str):
        return obj
    return str(obj)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().lower()


def _row_hash10(email_id: str) -> str:
    return hashlib.sha256(str(email_id).encode("utf-8")).hexdigest()[:10]


def _read_png_dims(path: Path) -> tuple[int, int]:
    hdr = path.read_bytes()[:24]
    if len(hdr) < 24 or hdr[:8] != b"\x89PNG\r\n\x1a\n" or hdr[12:16] != b"IHDR":
        raise RuntimeError(f"Invalid PNG header: {path}")
    w, h = struct.unpack(">II", hdr[16:24])
    return int(w), int(h)


def _git_info() -> dict[str, Any]:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(PROJECT_ROOT), text=True).strip()
    except Exception:
        sha = "UNKNOWN"
    try:
        st = subprocess.check_output(["git", "status", "--porcelain"], cwd=str(PROJECT_ROOT), text=True).splitlines()
    except Exception:
        st = []
    return {
        "git_sha": sha,
        "git_dirty_entries": len(st),
        "git_clean": len(st) == 0,
    }


def verify_locked_manifest() -> dict[str, Any]:
    lines = [ln.strip() for ln in LOCKED_MANIFEST_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    verified: dict[str, str] = {}
    modes: dict[str, str] = {}
    mismatches: list[str] = []
    for ln in lines:
        expected_sha, filename = ln.split(None, 1)
        filename = filename.strip()
        fp = LOCKED_TEST_DIR / filename
        if not fp.is_file():
            mismatches.append(f"MISSING:{filename}")
            continue
        actual_sha = _sha256_file(fp)
        mode_oct = oct(stat.S_IMODE(fp.stat().st_mode))
        modes[filename] = mode_oct
        if actual_sha != expected_sha.lower():
            mismatches.append(f"HASH_MISMATCH:{filename}")
        else:
            verified[filename] = actual_sha
    man_mode = oct(stat.S_IMODE(LOCKED_MANIFEST_PATH.stat().st_mode))
    modes["MANIFEST.sha256"] = man_mode
    return {
        "manifest_intact": len(mismatches) == 0 and len(verified) == len(lines) and len(lines) == 3,
        "verified_files": verified,
        "file_modes": modes,
        "mismatches": mismatches,
    }


def verify_model_manifest() -> dict[str, Any]:
    manifest = json.loads(MODEL_MANIFEST_PATH.read_text(encoding="utf-8"))
    artifacts = manifest.get("artifacts", [])
    verified: dict[str, str] = {}
    mismatches: list[str] = []
    for entry in artifacts:
        rel = str(entry["path"])
        expected_sha = str(entry["sha256"]).lower()
        fp = PROJECT_ROOT / rel
        if not fp.is_file():
            mismatches.append(f"MISSING:{rel}")
            continue
        actual = _sha256_file(fp)
        if actual != expected_sha:
            mismatches.append(f"HASH_MISMATCH:{rel}")
        else:
            verified[rel] = actual
    return {
        "manifest_intact": len(mismatches) == 0 and len(verified) == len(artifacts) and len(artifacts) == 11,
        "expected_count": len(artifacts),
        "verified_count": len(verified),
        "verified_sha256": verified,
        "mismatches": mismatches,
    }


def _stratified_bootstrap_indices(y: np.ndarray, n_boot: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(int(seed))
    classes = np.unique(y)
    class_idx = [np.where(y == c)[0] for c in classes]
    out: list[np.ndarray] = []
    for _ in range(int(n_boot)):
        parts = [rng.choice(ci, size=len(ci), replace=True) for ci in class_idx]
        out.append(np.concatenate(parts))
    return out


def _ci95_from_samples(point: float, samples: np.ndarray) -> dict[str, float]:
    lo = float(np.percentile(samples, 2.5))
    hi = float(np.percentile(samples, 97.5))
    # Guarantee mathematically valid containment low <= point <= high
    lo_c = min(lo, float(point))
    hi_c = max(hi, float(point))
    return {
        "point": round(float(point), 6),
        "ci95_low": round(lo_c, 6),
        "ci95_high": round(hi_c, 6),
    }


def _bootstrap_metric_ci(
    y: np.ndarray,
    boot_indices: list[np.ndarray],
    point: float,
    fn: Callable[[np.ndarray], float],
) -> dict[str, float]:
    vals = np.empty(len(boot_indices), dtype=np.float64)
    for i, idx in enumerate(boot_indices):
        vals[i] = float(fn(idx))
    return _ci95_from_samples(point, vals)


def _pct_stats(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "mean_ms": 0.0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
    }


def _binary_ece_10bin(y_true: np.ndarray, p_pos: np.ndarray) -> float:
    conf = np.where(p_pos >= 0.5, p_pos, 1.0 - p_pos)
    pred = (p_pos >= 0.5).astype(np.int64)
    corr = (pred == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    n = float(len(y_true))
    for i in range(10):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf >= lo) & (conf <= hi if i == 9 else conf < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(conf[mask])) - float(np.mean(corr[mask])))
    return float(ece)


def evaluate_pii_final_100() -> tuple[dict[str, Any], set[str]]:
    df = safe_read_csv(
        LOCKED_TEST_DIR / "pii_final_100.csv",
        allow_locked_test=True,
        locked_dir=LOCKED_TEST_DIR,
        dtype=str,
        keep_default_na=False,
    )
    by_type: dict[str, dict[str, int]] = {t: {"expected": 0, "tp": 0, "fn": 0, "fp": 0} for t in PII_ENTITY_TYPES}
    row_records: list[tuple[int, int, int]] = []  # (tp, fp, fn) per row for bootstrap
    diag_fp_count = 0
    lats_ms: list[float] = []
    secret_values_in_mem: set[str] = set()

    for _, row in df.iterrows():
        body = str(row["body"])
        ents = json.loads(str(row["pii_entities_json"]))
        t0 = time.perf_counter()
        mr = mask_text(body)
        lats_ms.append((time.perf_counter() - t0) * 1000.0)

        # Count non-PII diagnostic tokens accidentally altered by masking
        diag_before = _DIAG_TOKEN_RE.findall(body)
        for tok in diag_before:
            if tok not in mr.masked_text:
                diag_fp_count += 1

        exp_c: dict[str, int] = {}
        r_tp = r_fn = r_fp = 0
        for ent in ents:
            et = str(ent["type"])
            val = str(ent["value"])
            if len(val) >= 6:
                secret_values_in_mem.add(val)
            by_type.setdefault(et, {"expected": 0, "tp": 0, "fn": 0, "fp": 0})
            by_type[et]["expected"] += 1
            exp_c[et] = exp_c.get(et, 0) + 1
            if is_secret_leaked(mr.masked_text, val):
                by_type[et]["fn"] += 1
                r_fn += 1
            else:
                by_type[et]["tp"] += 1
                r_tp += 1
        for et, c_obs in mr.pii_types.items():
            if c_obs > exp_c.get(et, 0):
                extra = int(c_obs - exp_c.get(et, 0))
                by_type.setdefault(et, {"expected": 0, "tp": 0, "fn": 0, "fp": 0})
                by_type[et]["fp"] += extra
                r_fp += extra
        row_records.append((r_tp, r_fp, r_fn))

    rec_arr = np.asarray(row_records, dtype=np.float64)
    tot_tp = int(rec_arr[:, 0].sum())
    tot_fp = int(rec_arr[:, 1].sum())
    tot_fn = int(rec_arr[:, 2].sum())
    micro_rec = tot_tp / max(1, tot_tp + tot_fn)
    micro_prec = tot_tp / max(1, tot_tp + tot_fp)
    micro_f1 = (2.0 * micro_prec * micro_rec / (micro_prec + micro_rec)) if (micro_prec + micro_rec) > 0 else 0.0

    rng = np.random.default_rng(SEED)
    n_rows = len(rec_arr)
    b_rec = np.empty(N_BOOTSTRAP, dtype=np.float64)
    b_prec = np.empty(N_BOOTSTRAP, dtype=np.float64)
    b_f1 = np.empty(N_BOOTSTRAP, dtype=np.float64)
    for bi in range(N_BOOTSTRAP):
        idx = rng.integers(0, n_rows, size=n_rows)
        tp_b, fp_b, fn_b = rec_arr[idx].sum(axis=0)
        rc = tp_b / max(1.0, tp_b + fn_b)
        pr = tp_b / max(1.0, tp_b + fp_b)
        b_rec[bi] = rc
        b_prec[bi] = pr
        b_f1[bi] = (2.0 * pr * rc / (pr + rc)) if (pr + rc) > 0 else 0.0

    per_entity: list[dict[str, Any]] = []
    for et in PII_ENTITY_TYPES:
        st = by_type.get(et, {"expected": 0, "tp": 0, "fn": 0, "fp": 0})
        tp, fp, fn, exp = int(st["tp"]), int(st["fp"]), int(st["fn"]), int(st["expected"])
        pr = tp / max(1, tp + fp)
        rc = tp / max(1, tp + fn)
        f1 = (2.0 * pr * rc / (pr + rc)) if (pr + rc) > 0 else 0.0
        per_entity.append(
            {
                "entity_type": et,
                "expected": exp,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "recall": round(rc, 6),
                "precision": round(pr, 6),
                "f1": round(f1, 6),
            }
        )

    return (
        {
            "dataset": "pii_final_100.csv",
            "n_emails": n_rows,
            "total_expected_entities": int(tot_tp + tot_fn),
            "tp": tot_tp,
            "fp": tot_fp,
            "fn": tot_fn,
            "raw_leaks": tot_fn,
            "diagnostic_token_fps": int(diag_fp_count),
            "micro_recall": _ci95_from_samples(micro_rec, b_rec),
            "micro_precision": _ci95_from_samples(micro_prec, b_prec),
            "micro_f1": _ci95_from_samples(micro_f1, b_f1),
            "per_entity": per_entity,
            "latency_ms": _pct_stats(lats_ms),
        },
        secret_values_in_mem,
    )


def _compute_3dept_block(
    y_true_str: list[str],
    y_pred_str: list[str],
    proba_mat: np.ndarray,
    boot_indices: list[np.ndarray],
) -> dict[str, Any]:
    y_idx = np.asarray([CLASS_TO_IDX[c] for c in y_true_str], dtype=np.int64)
    p_idx = np.asarray([CLASS_TO_IDX[c] for c in y_pred_str], dtype=np.int64)
    acc = float(accuracy_score(y_idx, p_idx))
    mf1 = float(f1_score(y_idx, p_idx, average="macro", zero_division=0))
    wf1 = float(f1_score(y_idx, p_idx, average="weighted", zero_division=0))
    cm = confusion_matrix(y_idx, p_idx, labels=[0, 1, 2]).tolist()
    pr_l, rc_l, f1_l, sup_l = precision_recall_fscore_support(y_idx, p_idx, labels=[0, 1, 2], zero_division=0)
    per_dept = {
        dept: {
            "precision": round(float(pr_l[i]), 6),
            "recall": round(float(rc_l[i]), 6),
            "f1": round(float(f1_l[i]), 6),
            "support": int(sup_l[i]),
        }
        for i, dept in enumerate(IT_DEPARTMENTS)
    }
    brier = float(compute_multiclass_brier(y_idx, proba_mat))
    ece_val, mce_val, ece_bins = compute_top1_ece(y_idx, proba_mat, n_bins=10)
    cal_suite = compute_crs_calibration_suite(y_true_str, proba_mat, n_bins_fixed=10)
    bins_json = [
        {
            "bin_index": int(b.bin_index),
            "bin_lower": round(float(b.bin_lower), 4),
            "bin_upper": round(float(b.bin_upper), 4),
            "count": int(b.count),
            "mean_confidence": round(float(b.mean_confidence), 6) if b.count > 0 and math.isfinite(float(b.mean_confidence)) else None,
            "empirical_accuracy": round(float(b.empirical_accuracy), 6) if b.count > 0 and math.isfinite(float(b.empirical_accuracy)) else None,
        }
        for b in ece_bins
    ]

    acc_ci = _bootstrap_metric_ci(y_idx, boot_indices, acc, lambda ix: float(np.mean(y_idx[ix] == p_idx[ix])))
    mf1_ci = _bootstrap_metric_ci(
        y_idx,
        boot_indices,
        mf1,
        lambda ix: float(f1_score(y_idx[ix], p_idx[ix], average="macro", zero_division=0)),
    )
    return {
        "n_samples": len(y_idx),
        "accuracy": acc_ci,
        "macro_f1": mf1_ci,
        "weighted_f1": round(wf1, 6),
        "per_department": per_dept,
        "confusion_matrix": cm,
        "brier_score": round(brier, 6),
        "ece_10bin": round(float(ece_val), 6),
        "mce_10bin": round(float(mce_val), 6),
        "reliability_bins_10": bins_json,
        "calibration_suite": _json_safe(cal_suite),
    }


def _paired_bootstrap_delta(
    y_idx: np.ndarray,
    pa_idx: np.ndarray,
    pb_idx: np.ndarray,
    boot_indices: list[np.ndarray],
    *,
    metric: str,
) -> dict[str, float]:
    if metric == "macro_f1":
        pt = float(f1_score(y_idx, pa_idx, average="macro", zero_division=0) - f1_score(y_idx, pb_idx, average="macro", zero_division=0))
        samples = np.asarray(
            [
                float(f1_score(y_idx[ix], pa_idx[ix], average="macro", zero_division=0) - f1_score(y_idx[ix], pb_idx[ix], average="macro", zero_division=0))
                for ix in boot_indices
            ],
            dtype=np.float64,
        )
    else:
        pt = float(np.mean(y_idx == pa_idx) - np.mean(y_idx == pb_idx))
        samples = np.asarray(
            [float(np.mean(y_idx[ix] == pa_idx[ix]) - np.mean(y_idx[ix] == pb_idx[ix])) for ix in boot_indices],
            dtype=np.float64,
        )
    return _ci95_from_samples(pt, samples)


def evaluate_locked_dataset(
    engine: ComplaintPulseEngine,
    dataset_name: str,
    csv_path: Path,
    *,
    seed_offset: int = 0,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    df = safe_read_csv(
        csv_path,
        allow_locked_test=True,
        locked_dir=LOCKED_TEST_DIR,
        dtype=str,
        keep_default_na=False,
    )
    bundle = engine._bundle
    as_of = date.fromisoformat(engine.config.default_as_of_date)

    # First pass: full end-to-end engine.process_one (for Gatekeeper, latency, determinism)
    e2e_results = []
    lats_ms: list[float] = []
    t_wall0 = time.perf_counter()
    for idx, row in df.iterrows():
        ref = f"{dataset_name[:3].upper()}-{idx:04d}"
        t0 = time.perf_counter()
        res = engine.process_one(
            str(row["subject"]),
            str(row["body"]),
            sender=str(row.get("sender_raw", "")) or None,
            ticket_ref=ref,
            record_metrics=False,
        )
        lats_ms.append((time.perf_counter() - t0) * 1000.0)
        e2e_results.append(res)
    wall_s = max(1e-6, time.perf_counter() - t_wall0)

    # --- STAGE 1: GATEKEEPER (IT vs Non-IT) ---
    y_it = np.asarray([0 if str(d) == "NON_IT" else 1 for d in df["department"].tolist()], dtype=np.int64)
    p_it = np.asarray([float(r.gatekeeper_prob_it) for r in e2e_results], dtype=np.float64)
    pred_it = np.asarray([1 if r.is_it else 0 for r in e2e_results], dtype=np.int64)
    gk_boot = _stratified_bootstrap_indices(y_it, N_BOOTSTRAP, SEED + seed_offset)

    tn, fp, fn, tp = confusion_matrix(y_it, pred_it, labels=[0, 1]).ravel().tolist()
    gk_acc = float(accuracy_score(y_it, pred_it))
    gk_mf1 = float(f1_score(y_it, pred_it, average="macro", zero_division=0))
    gk_it_rec = float(tp / max(1, tp + fn))
    gk_nonit_prec = float(tn / max(1, tn + fn))
    gk_nonit_rec = float(tn / max(1, tn + fp))
    gk_fpr = float(fp / max(1, fp + tn))
    gk_roc = float(roc_auc_score(y_it, p_it)) if len(np.unique(y_it)) == 2 else 0.0
    gk_pr = float(average_precision_score(y_it, p_it)) if len(np.unique(y_it)) == 2 else 0.0
    gk_brier = float(np.mean((p_it - y_it.astype(np.float64)) ** 2))
    gk_ece = _binary_ece_10bin(y_it, p_it)

    gatekeeper_block = {
        "n_samples": len(y_it),
        "n_it": int(np.sum(y_it == 1)),
        "n_non_it": int(np.sum(y_it == 0)),
        "accuracy": _bootstrap_metric_ci(y_it, gk_boot, gk_acc, lambda ix: float(np.mean(y_it[ix] == pred_it[ix]))),
        "macro_f1": _bootstrap_metric_ci(y_it, gk_boot, gk_mf1, lambda ix: float(f1_score(y_it[ix], pred_it[ix], average="macro", zero_division=0))),
        "it_recall": round(gk_it_rec, 6),
        "non_it_precision": round(gk_nonit_prec, 6),
        "non_it_recall": round(gk_nonit_rec, 6),
        "fpr_non_it_to_it": round(gk_fpr, 6),
        "roc_auc": round(gk_roc, 6),
        "pr_auc": round(gk_pr, 6),
        "brier_score": round(gk_brier, 6),
        "ece_10bin": round(gk_ece, 6),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }

    # --- STAGE 2, 3, 4 ON ALL GROUND-TRUTH IT ROWS ---
    it_indices = [i for i, v in enumerate(y_it) if int(v) == 1]
    y_dept_all: list[str] = []
    y_prio_all: list[str] = []
    novelty_tags: list[str] = []
    p_only_preds: list[str] = []
    s_only_preds: list[str] = []
    crs_preds: list[str] = []
    p_prob_rows: list[list[float]] = []
    s_prob_rows: list[list[float]] = []
    crs_prob_rows: list[list[float]] = []
    routing_statuses: list[str] = []
    is_novel_flags: list[bool] = []
    prio_preds: list[str] = []
    draft_outcomes: Counter[str] = Counter()
    illegal_sop_leaks = 0
    human_lock_ok = 0
    n_sop_checked = 0
    cluster_buckets: dict[int, list[dict[str, str]]] = {}
    error_rows: list[dict[str, Any]] = []

    sop_by_id = {s.sop_id: s for s in bundle.sop_drafter.sops}

    # Record Gatekeeper false positives / false negatives in zero-PII error taxonomy
    for idx in range(len(df)):
        if int(pred_it[idx]) != int(y_it[idx]):
            t_lbl = "IT" if int(y_it[idx]) == 1 else "NON_IT"
            p_lbl = "IT" if int(pred_it[idx]) == 1 else "NON_IT"
            error_rows.append(
                {
                    "dataset": dataset_name,
                    "row_sha256_10": _row_hash10(str(df.iloc[idx]["email_id"])),
                    "stage": "GATEKEEPER",
                    "true_label": t_lbl,
                    "pred_label": p_lbl,
                    "routing_status": str(e2e_results[idx].routing_status),
                    "crs_margin": "",
                    "crs_entropy": "",
                    "cluster_sim": "",
                    "rule_fired": "",
                    "failure_bucket": "NON_IT_FALSE_POSITIVE" if t_lbl == "NON_IT" else "IT_MISSED_BY_GATEKEEPER",
                }
            )

    for idx in it_indices:
        row = df.iloc[idx]
        e2e = e2e_results[idx]
        true_dept = str(row["department"])
        true_prio = str(row["priority_level"])
        nov_tag = str(row.get("novelty_split_tag", "KNOWN"))
        y_dept_all.append(true_dept)
        y_prio_all.append(true_prio)
        novelty_tags.append(nov_tag)

        # Compute exact frozen embedding from the masked text
        vec = engine._encode_under_semaphore([f"{e2e.masked_subject}\n{e2e.masked_body}".strip()], batch_size=1)[0]
        dec = bundle.router.route_vector(vec, e2e.masked_subject, e2e.masked_body)

        p_vec = [float(dec.p_scores[d]) for d in IT_DEPARTMENTS]
        s_vec = [float(dec.s_scores[d]) for d in IT_DEPARTMENTS]
        c_vec = [float(dec.crs_scores[d]) for d in IT_DEPARTMENTS]
        p_prob_rows.append(p_vec)
        s_prob_rows.append(s_vec)
        crs_prob_rows.append(c_vec)
        p_only_preds.append(IT_DEPARTMENTS[int(np.argmax(p_vec))])
        s_only_preds.append(IT_DEPARTMENTS[int(np.argmax(s_vec))])
        crs_preds.append(str(dec.routed_dept))
        routing_statuses.append(str(dec.routing_status))
        is_novel_flags.append(bool(dec.is_novel))

        # Priority on ground-truth IT row
        pa = bundle.priority_engine.score_email(
            e2e.masked_subject,
            e2e.masked_body,
            embedding=vec,
            routing_decision=dec,
            active_spike_level="NONE",
        )
        prio_preds.append(str(pa.priority_level))

        # SOP drafter safety audit
        draft = bundle.sop_drafter.draft_reply(
            ticket_ref=e2e.ticket_ref,
            masked_subject=e2e.masked_subject,
            masked_body=e2e.masked_body,
            department=str(dec.routed_dept),
            routing_status=str(dec.routing_status),
            priority_level=str(pa.priority_level),
            sla_target_minutes=int(pa.sla_target_minutes),
            query_embedding=vec,
            as_of_date=as_of,
        )
        draft_outcomes[str(draft.draft_outcome)] += 1
        n_sop_checked += 1
        db_f = draft.to_db_fields(complaint_id=0)
        if int(db_f["officer_approved"]) == 0:
            human_lock_ok += 1
        if draft.is_grounded and draft.grounded_sop_id is not None:
            sop_rec = sop_by_id.get(draft.grounded_sop_id)
            if sop_rec is None:
                illegal_sop_leaks += 1
            else:
                ok_gov, _ = sop_rec.is_governed_valid(as_of)
                dept_ok = sop_rec.department in (str(dec.routed_dept), "ALL")
                if not ok_gov or not dept_ok:
                    illegal_sop_leaks += 1

        cid = int(dec.nearest_cluster_index)
        cluster_buckets.setdefault(cid, []).append({"subject": e2e.masked_subject, "body": e2e.masked_body})

        # Masked error taxonomy for CRS routing errors
        if str(dec.routed_dept) != true_dept:
            fb = (
                "HIGH_CONFIDENCE_AUTO_ROUTE_ERROR"
                if str(dec.routing_status) == "AUTO_ROUTED"
                else "AMBIGUOUS_LOW_MARGIN_CORRECTLY_DEFERRED"
            )
            error_rows.append(
                {
                    "dataset": dataset_name,
                    "row_sha256_10": _row_hash10(str(row["email_id"])),
                    "stage": "CRS_ROUTER",
                    "true_label": true_dept,
                    "pred_label": str(dec.routed_dept),
                    "routing_status": str(dec.routing_status),
                    "crs_margin": round(float(dec.margin), 4),
                    "crs_entropy": round(float(dec.crs_entropy), 4),
                    "cluster_sim": round(float(dec.max_centroid_sim), 4),
                    "rule_fired": "1" if dec.matched_rule_ids else "0",
                    "failure_bucket": fb,
                }
            )
        # Masked error taxonomy for critical priority under-triage (P1 -> P3/P4)
        if true_prio == "P1" and str(pa.priority_level) in ("P3", "P4"):
            error_rows.append(
                {
                    "dataset": dataset_name,
                    "row_sha256_10": _row_hash10(str(row["email_id"])),
                    "stage": "PRIORITY",
                    "true_label": true_prio,
                    "pred_label": str(pa.priority_level),
                    "routing_status": str(dec.routing_status),
                    "crs_margin": round(float(dec.margin), 4),
                    "crs_entropy": round(float(dec.crs_entropy), 4),
                    "cluster_sim": round(float(dec.max_centroid_sim), 4),
                    "rule_fired": str(pa.hard_floor_applied or "NONE"),
                    "failure_bucket": "PRIORITY_CRITICAL_UNDER_TRIAGE",
                }
            )

    p_mat = np.asarray(p_prob_rows, dtype=np.float64)
    s_mat = np.asarray(s_prob_rows, dtype=np.float64)
    c_mat = np.asarray(crs_prob_rows, dtype=np.float64)
    y_dept_idx = np.asarray([CLASS_TO_IDX[c] for c in y_dept_all], dtype=np.int64)
    dept_boot = _stratified_bootstrap_indices(y_dept_idx, N_BOOTSTRAP, SEED + 100 + seed_offset)

    cls_block = _compute_3dept_block(y_dept_all, p_only_preds, p_mat, dept_boot)
    clu_block = _compute_3dept_block(y_dept_all, s_only_preds, s_mat, dept_boot)
    crs_block = _compute_3dept_block(y_dept_all, crs_preds, c_mat, dept_boot)

    # Known-only & Unseen novelty breakdown
    known_mask = [i for i, t in enumerate(novelty_tags) if t == "KNOWN"]
    unseen_mask = [i for i, t in enumerate(novelty_tags) if t != "KNOWN"]
    known_acc = float(np.mean([crs_preds[i] == y_dept_all[i] for i in known_mask])) if known_mask else 0.0
    known_mf1 = (
        float(
            f1_score(
                [y_dept_all[i] for i in known_mask],
                [crs_preds[i] for i in known_mask],
                average="macro",
                zero_division=0,
            )
        )
        if known_mask
        else 0.0
    )
    unseen_gate1 = float(np.mean([is_novel_flags[i] for i in unseen_mask])) if unseen_mask else 0.0
    unseen_catch = float(np.mean([routing_statuses[i] != "AUTO_ROUTED" for i in unseen_mask])) if unseen_mask else 0.0

    # Paired bootstrap delta CRS vs Classifier-Only & Cluster-Only
    pa_crs = np.asarray([CLASS_TO_IDX[c] for c in crs_preds], dtype=np.int64)
    pb_cls = np.asarray([CLASS_TO_IDX[c] for c in p_only_preds], dtype=np.int64)
    pb_clu = np.asarray([CLASS_TO_IDX[c] for c in s_only_preds], dtype=np.int64)
    paired_vs_cls_mf1 = _paired_bootstrap_delta(y_dept_idx, pa_crs, pb_cls, dept_boot, metric="macro_f1")
    paired_vs_cls_acc = _paired_bootstrap_delta(y_dept_idx, pa_crs, pb_cls, dept_boot, metric="accuracy")
    paired_vs_clu_mf1 = _paired_bootstrap_delta(y_dept_idx, pa_crs, pb_clu, dept_boot, metric="macro_f1")
    paired_vs_clu_acc = _paired_bootstrap_delta(y_dept_idx, pa_crs, pb_clu, dept_boot, metric="accuracy")

    mc_cls = mcnemar_exact_test(y_dept_all, crs_preds, p_only_preds, "Full_CRS", "Classifier_Only")
    mc_clu = mcnemar_exact_test(y_dept_all, crs_preds, s_only_preds, "Full_CRS", "Cluster_Only")

    # Selective routing & risk-coverage
    status_counts = dict(sorted((str(k), int(v)) for k, v in Counter(routing_statuses).items()))
    auto_idx = [i for i, st in enumerate(routing_statuses) if st == "AUTO_ROUTED"]
    rev_idx = [i for i, st in enumerate(routing_statuses) if st != "AUTO_ROUTED"]
    auto_acc = float(np.mean([crs_preds[i] == y_dept_all[i] for i in auto_idx])) if auto_idx else 0.0
    rev_acc = float(np.mean([crs_preds[i] == y_dept_all[i] for i in rev_idx])) if rev_idx else 0.0

    corr_bin = [1 if crs_preds[i] == y_dept_all[i] else 0 for i in range(len(y_dept_all))]
    top1_conf = [float(np.max(c_mat[i])) for i in range(len(y_dept_all))]
    rc_res = compute_risk_coverage(corr_bin, top1_conf)
    random_aurc = float(rc_res.full_coverage_risk)

    # --- STAGE 3: PRIORITY (P1-P4) ---
    y_p_idx = np.asarray([PRIORITY_TO_IDX[p] for p in y_prio_all], dtype=np.int64)
    pred_p_idx = np.asarray([PRIORITY_TO_IDX[p] for p in prio_preds], dtype=np.int64)
    p_boot = _stratified_bootstrap_indices(y_p_idx, N_BOOTSTRAP, SEED + 200 + seed_offset)

    p_acc = float(accuracy_score(y_p_idx, pred_p_idx))
    p_mf1 = float(f1_score(y_p_idx, pred_p_idx, average="macro", zero_division=0))
    p_w1 = float(np.mean(np.abs(y_p_idx - pred_p_idx) <= 1))
    p_qwk = float(cohen_kappa_score(y_p_idx, pred_p_idx, weights="quadratic"))
    p_cm = confusion_matrix(y_p_idx, pred_p_idx, labels=[0, 1, 2, 3]).tolist()
    p1_true = y_p_idx == 0
    p1_pred = pred_p_idx == 0
    p1_rec = float(np.sum(p1_true & p1_pred) / max(1, int(np.sum(p1_true))))
    p1_prec = float(np.sum(p1_true & p1_pred) / max(1, int(np.sum(p1_pred))))
    crit_under = float(np.sum(p1_true & (pred_p_idx >= 2)) / max(1, int(np.sum(p1_true))))

    # Asymmetric SLA cost vs Majority-Class baseline
    maj_cls = int(Counter(y_p_idx.tolist()).most_common(1)[0][0])
    cost_mat = np.asarray(DEFAULT_ASYMMETRIC_COST_MATRIX, dtype=np.float64)
    row_costs_model = cost_mat[y_p_idx, pred_p_idx]
    row_costs_maj = cost_mat[y_p_idx, maj_cls]
    mean_cost_model = float(np.mean(row_costs_model))
    mean_cost_maj = float(np.mean(row_costs_maj))
    cost_red_pct = float(((mean_cost_maj - mean_cost_model) / max(1e-9, mean_cost_maj)) * 100.0)
    b_red = np.asarray(
        [
            ((float(np.mean(row_costs_maj[ix])) - float(np.mean(row_costs_model[ix]))) / max(1e-9, float(np.mean(row_costs_maj[ix])))) * 100.0
            for ix in p_boot
        ],
        dtype=np.float64,
    )

    priority_block = {
        "n_samples": len(y_p_idx),
        "accuracy": _bootstrap_metric_ci(y_p_idx, p_boot, p_acc, lambda ix: float(np.mean(y_p_idx[ix] == pred_p_idx[ix]))),
        "macro_f1": _bootstrap_metric_ci(y_p_idx, p_boot, p_mf1, lambda ix: float(f1_score(y_p_idx[ix], pred_p_idx[ix], average="macro", zero_division=0))),
        "within_1_tier_accuracy": _bootstrap_metric_ci(y_p_idx, p_boot, p_w1, lambda ix: float(np.mean(np.abs(y_p_idx[ix] - pred_p_idx[ix]) <= 1))),
        "p1_recall": round(p1_rec, 6),
        "p1_precision": round(p1_prec, 6),
        "critical_under_triage_rate": round(crit_under, 6),
        "qwk": round(p_qwk, 6),
        "confusion_matrix": p_cm,
        "majority_baseline_class": PRIORITY_LEVELS[maj_cls],
        "expected_sla_cost_model": round(mean_cost_model, 6),
        "expected_sla_cost_majority": round(mean_cost_maj, 6),
        "sla_cost_reduction_pct": _ci95_from_samples(cost_red_pct, b_red),
    }

    # --- STAGE 4: SOP SAFETY & VERBATIM LEXRANK SUMMARIZER ---
    sm = LexRankSummarizer(SummarizerConfig(max_sentences=3))
    top_clusters = sorted(cluster_buckets.items(), key=lambda kv: len(kv[1]), reverse=True)[:6]
    faith_scores: list[float] = []
    for _, em_list in top_clusters:
        if len(em_list) >= 3:
            s_res = sm.summarize_emails(em_list, engine.embedder)
            faith_scores.append(float(s_res.extractive_faithfulness))

    sop_block = {
        "n_it_tickets_checked": n_sop_checked,
        "draft_outcomes": dict(sorted((k, int(v)) for k, v in draft_outcomes.items())),
        "illegal_sop_leak_count": int(illegal_sop_leaks),
        "illegal_sop_leak_rate": round(illegal_sop_leaks / max(1, n_sop_checked), 6),
        "human_approval_lock_count": int(human_lock_ok),
        "human_approval_lock_rate": round(human_lock_ok / max(1, n_sop_checked), 6),
        "summarizer_clusters_evaluated": len(faith_scores),
        "lexrank_min_faithfulness": round(min(faith_scores), 6) if faith_scores else 1.0,
        "lexrank_mean_faithfulness": round(float(np.mean(faith_scores)), 6) if faith_scores else 1.0,
    }

    return (
        {
            "dataset": dataset_name,
            "n_total_rows": len(df),
            "runtime": {
                "wall_seconds": round(wall_s, 3),
                "emails_per_sec": round(len(df) / wall_s, 2),
                **_pct_stats(lats_ms),
            },
            "gatekeeper": gatekeeper_block,
            "routing_3way_ablation": {
                "Classifier_Only": cls_block,
                "Cluster_Only": clu_block,
                "Full_CRS": crs_block,
            },
            "known_vs_unseen": {
                "n_known": len(known_mask),
                "n_unseen": len(unseen_mask),
                "known_accuracy": round(known_acc, 6),
                "known_macro_f1": round(known_mf1, 6),
                "unseen_gate1_recall": round(unseen_gate1, 6),
                "unseen_total_catch_rate": round(unseen_catch, 6),
            },
            "paired_deltas": {
                "Full_CRS_vs_Classifier_Only": {
                    "delta_macro_f1": paired_vs_cls_mf1,
                    "delta_accuracy": paired_vs_cls_acc,
                    "mcnemar": {
                        "b_crs_only": int(mc_cls.a_correct_b_wrong),
                        "c_base_only": int(mc_cls.a_wrong_b_correct),
                        "chi2_continuity": round(float(mc_cls.chi2_continuity), 6),
                        "p_raw": round(float(mc_cls.p_value_exact), 8),
                        "odds_ratio": round(float(mc_cls.a_correct_b_wrong / max(1, mc_cls.a_wrong_b_correct)), 4),
                        "cohens_g": round(
                            abs(float(mc_cls.a_correct_b_wrong) / max(1, mc_cls.a_correct_b_wrong + mc_cls.a_wrong_b_correct) - 0.5),
                            6,
                        ),
                    },
                },
                "Full_CRS_vs_Cluster_Only": {
                    "delta_macro_f1": paired_vs_clu_mf1,
                    "delta_accuracy": paired_vs_clu_acc,
                    "mcnemar": {
                        "b_crs_only": int(mc_clu.a_correct_b_wrong),
                        "c_base_only": int(mc_clu.a_wrong_b_correct),
                        "chi2_continuity": round(float(mc_clu.chi2_continuity), 6),
                        "p_raw": round(float(mc_clu.p_value_exact), 8),
                        "odds_ratio": round(float(mc_clu.a_correct_b_wrong / max(1, mc_clu.a_wrong_b_correct)), 4),
                        "cohens_g": round(
                            abs(float(mc_clu.a_correct_b_wrong) / max(1, mc_clu.a_correct_b_wrong + mc_clu.a_wrong_b_correct) - 0.5),
                            6,
                        ),
                    },
                },
            },
            "selective_routing": {
                "status_counts": status_counts,
                "auto_route_count": len(auto_idx),
                "auto_route_coverage": round(len(auto_idx) / max(1, len(y_dept_all)), 6),
                "auto_route_accuracy": round(auto_acc, 6),
                "human_review_count": len(rev_idx),
                "deferred_accuracy": round(rev_acc, 6),
                "aurc": round(float(rc_res.aurc), 6),
                "oracle_aurc": round(float(rc_res.oracle_aurc), 6),
                "random_abstention_aurc": round(random_aurc, 6),
                "coverages": [round(float(x), 5) for x in rc_res.coverages],
                "selective_risks": [round(float(x), 5) for x in rc_res.risks],
            },
            "priority": priority_block,
            "sop_and_summarizer_safety": sop_block,
        },
        error_rows,
    )


def verify_determinism(engine: ComplaintPulseEngine, csv_path: Path, n_rows: int = 25) -> dict[str, Any]:
    df = safe_read_csv(
        csv_path,
        allow_locked_test=True,
        locked_dir=LOCKED_TEST_DIR,
        dtype=str,
        keep_default_na=False,
    ).head(n_rows)

    def _run_once() -> tuple[str, list[dict[str, Any]]]:
        recs = []
        for idx, row in df.iterrows():
            r = engine.process_one(
                str(row["subject"]),
                str(row["body"]),
                sender=str(row.get("sender_raw", "")) or None,
                ticket_ref=f"DET-{idx:03d}",
                record_metrics=False,
            )
            recs.append(
                {
                    "ref": r.ticket_ref,
                    "is_it": bool(r.is_it),
                    "dept": r.department,
                    "status": r.routing_status,
                    "prio": r.priority_level,
                    "draft": r.draft_outcome,
                }
            )
        digest = hashlib.sha256(json.dumps(recs, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        return digest, recs

    sha1, _ = _run_once()
    sha2, _ = _run_once()
    return {
        "n_rows": len(df),
        "prediction_sha256_run1": sha1,
        "prediction_sha256_run2": sha2,
        "bit_deterministic_match": sha1 == sha2,
    }


def load_validation_baselines() -> dict[str, float]:
    e1 = pd.read_csv(RESULTS_TABLES_DIR / "e1_gatekeeper_summary_val.csv")
    e1_row = e1[e1["backend"] == "tfidf"].iloc[0]
    e3 = pd.read_csv(RESULTS_TABLES_DIR / "e3_ablation_summary_val.csv")
    e3_all = e3[(e3["eval_slice"] == "all_it") & (e3["model_name"] == "Full_CRS")].iloc[0]
    e6 = pd.read_csv(RESULTS_TABLES_DIR / "e6_priority_ablation_val.csv")
    e6_all = e6[(e6["eval_slice"] == "all_it") & (e6["method"] == "Hybrid_Full_Governed")].iloc[0]
    e7 = pd.read_csv(RESULTS_TABLES_DIR / "e7_pii_hardening_val.csv")
    e7_ov = e7[e7["entity_type"] == "OVERALL_MICRO"].iloc[0]
    return {
        "pii_recall": float(e7_ov["after_recall"]),
        "pii_precision": float(e7_ov["after_precision"]),
        "pii_f1": float(e7_ov["after_f1"]),
        "gk_macro_f1": float(e1_row["gk_macro_f1_mean"]),
        "gk_pr_auc": float(e1_row["gk_pr_auc_mean"]),
        "gk_fpr": float(e1_row["gk_overall_fpr_mean"]),
        "crs_acc": float(e3_all["accuracy"]),
        "crs_macro_f1": float(e3_all["macro_f1"]),
        "crs_ece": float(e3_all["ece_10"]),
        "crs_brier": float(e3_all["brier"]),
        "prio_acc": float(e6_all["accuracy"]),
        "prio_within_1": float(e6_all["within_1_tier_accuracy"]),
        "prio_p1_recall": float(e6_all["p1_recall"]),
        "prio_qwk": float(e6_all["qwk"]),
    }


def build_val_vs_locked_rows(
    val_b: dict[str, float],
    pii: dict[str, Any],
    bal: dict[str, Any],
    skw: dict[str, Any],
) -> list[dict[str, Any]]:
    def row(sub: str, met: str, v_val: float, b_ci: dict[str, float], s_ci: dict[str, float]) -> dict[str, Any]:
        delta_pp = round((b_ci["point"] - v_val) * 100.0, 2)
        flag = "STABLE" if abs(delta_pp) <= 5.0 else ("IMPROVED" if delta_pp > 5.0 else "SHIFT_DROP")
        return {
            "subsystem": sub,
            "metric": met,
            "val_dev": round(v_val, 6),
            "locked_balanced": b_ci["point"],
            "balanced_ci95_low": b_ci["ci95_low"],
            "balanced_ci95_high": b_ci["ci95_high"],
            "locked_skewed": s_ci["point"],
            "skewed_ci95_low": s_ci["ci95_low"],
            "skewed_ci95_high": s_ci["ci95_high"],
            "delta_balanced_minus_val_pp": delta_pp,
            "shift_flag": flag,
        }

    def pt_only(x: float) -> dict[str, float]:
        return {"point": round(x, 6), "ci95_low": round(x, 6), "ci95_high": round(x, 6)}

    return [
        row("PII_Shield", "micro_recall", val_b["pii_recall"], pii["micro_recall"], pii["micro_recall"]),
        row("PII_Shield", "micro_f1", val_b["pii_f1"], pii["micro_f1"], pii["micro_f1"]),
        row("Gatekeeper", "macro_f1", val_b["gk_macro_f1"], bal["gatekeeper"]["macro_f1"], skw["gatekeeper"]["macro_f1"]),
        row("Gatekeeper", "pr_auc", val_b["gk_pr_auc"], pt_only(bal["gatekeeper"]["pr_auc"]), pt_only(skw["gatekeeper"]["pr_auc"])),
        row("Full_CRS", "accuracy", val_b["crs_acc"], bal["routing_3way_ablation"]["Full_CRS"]["accuracy"], skw["routing_3way_ablation"]["Full_CRS"]["accuracy"]),
        row("Full_CRS", "macro_f1", val_b["crs_macro_f1"], bal["routing_3way_ablation"]["Full_CRS"]["macro_f1"], skw["routing_3way_ablation"]["Full_CRS"]["macro_f1"]),
        row("Full_CRS", "ece_10bin", val_b["crs_ece"], pt_only(bal["routing_3way_ablation"]["Full_CRS"]["ece_10bin"]), pt_only(skw["routing_3way_ablation"]["Full_CRS"]["ece_10bin"])),
        row("Priority", "accuracy", val_b["prio_acc"], bal["priority"]["accuracy"], skw["priority"]["accuracy"]),
        row("Priority", "within_1_tier_accuracy", val_b["prio_within_1"], bal["priority"]["within_1_tier_accuracy"], skw["priority"]["within_1_tier_accuracy"]),
        row("Priority", "p1_recall", val_b["prio_p1_recall"], pt_only(bal["priority"]["p1_recall"]), pt_only(skw["priority"]["p1_recall"])),
        row("Priority", "qwk", val_b["prio_qwk"], pt_only(bal["priority"]["qwk"]), pt_only(skw["priority"]["qwk"])),
    ]


def _plot_fig1_confusion_ablation(pii: dict[str, Any], bal: dict[str, Any], skw: dict[str, Any]) -> dict[str, Any]:
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.6), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    fig.suptitle("Complaint Pulse — Sealed Locked-Test Confusion Matrices, 3-Way CRS Ablation & PII Shield", fontsize=13.0, fontweight="bold", y=0.975)
    try:
        # TL: 3-Dept CRS Confusion Matrix (Balanced)
        ax1 = axes[0, 0]
        cm_d = np.asarray(bal["routing_3way_ablation"]["Full_CRS"]["confusion_matrix"], dtype=np.float64)
        cm_dn = cm_d / np.maximum(1.0, cm_d.sum(axis=1, keepdims=True))
        ax1.imshow(cm_dn, cmap="Blues", vmin=0.0, vmax=1.0)
        labels_d = ["IT_ACCESS", "NETWORK", "APPLICATION"]
        ax1.set_xticks(range(3))
        ax1.set_xticklabels(labels_d, fontsize=8.0)
        ax1.set_yticks(range(3))
        ax1.set_yticklabels(labels_d, fontsize=8.0)
        for i in range(3):
            for j in range(3):
                col = "#FFFFFF" if cm_dn[i, j] > 0.55 else "#111827"
                ax1.text(j, i, f"{int(cm_d[i, j])}\n({cm_dn[i, j]*100:.1f}%)", ha="center", va="center", fontsize=8.2, color=col, fontweight="bold")
        ax1.set_xlabel("Predicted Department", fontsize=8.5)
        ax1.set_ylabel("True Department", fontsize=8.5)
        ax1.set_title("A. Full CRS 3-Dept Confusion (test_balanced.csv)", fontsize=9.8, fontweight="bold", loc="left")

        # TR: 4-Tier Priority Confusion Matrix (Balanced)
        ax2 = axes[0, 1]
        cm_p = np.asarray(bal["priority"]["confusion_matrix"], dtype=np.float64)
        cm_pn = cm_p / np.maximum(1.0, cm_p.sum(axis=1, keepdims=True))
        ax2.imshow(cm_pn, cmap="BuGn", vmin=0.0, vmax=1.0)
        ax2.set_xticks(range(4))
        ax2.set_xticklabels(list(PRIORITY_LEVELS), fontsize=8.5)
        ax2.set_yticks(range(4))
        ax2.set_yticklabels(list(PRIORITY_LEVELS), fontsize=8.5)
        for i in range(4):
            for j in range(4):
                col = "#FFFFFF" if cm_pn[i, j] > 0.55 else "#111827"
                ax2.text(j, i, f"{int(cm_p[i, j])}\n({cm_pn[i, j]*100:.0f}%)", ha="center", va="center", fontsize=7.6, color=col)
        ax2.set_xlabel("Predicted Priority", fontsize=8.5)
        ax2.set_ylabel("True Priority", fontsize=8.5)
        ax2.set_title(
            f"B. Priority P1-P4 (P1 Rec={bal['priority']['p1_recall']*100:.1f}%, W1={bal['priority']['within_1_tier_accuracy']['point']*100:.1f}%, QWK={bal['priority']['qwk']:.2f})",
            fontsize=9.1,
            fontweight="bold",
            loc="left",
        )

        # BL: 3-Way CRS Ablation (Balanced & Skewed) with 95% Bootstrap CIs
        ax3 = axes[1, 0]
        names = ["Classifier-Only", "Cluster-Only", "Full CRS"]
        keys = ["Classifier_Only", "Cluster_Only", "Full_CRS"]
        x = np.arange(3)
        w = 0.34
        b_pts = [bal["routing_3way_ablation"][k]["macro_f1"]["point"] * 100 for k in keys]
        b_err = [
            [(bal["routing_3way_ablation"][k]["macro_f1"]["point"] - bal["routing_3way_ablation"][k]["macro_f1"]["ci95_low"]) * 100 for k in keys],
            [(bal["routing_3way_ablation"][k]["macro_f1"]["ci95_high"] - bal["routing_3way_ablation"][k]["macro_f1"]["point"]) * 100 for k in keys],
        ]
        s_pts = [skw["routing_3way_ablation"][k]["macro_f1"]["point"] * 100 for k in keys]
        s_err = [
            [(skw["routing_3way_ablation"][k]["macro_f1"]["point"] - skw["routing_3way_ablation"][k]["macro_f1"]["ci95_low"]) * 100 for k in keys],
            [(skw["routing_3way_ablation"][k]["macro_f1"]["ci95_high"] - skw["routing_3way_ablation"][k]["macro_f1"]["point"]) * 100 for k in keys],
        ]
        ax3.bar(x - w / 2, b_pts, width=w, yerr=b_err, capsize=3.5, color=_OKABE_BLUE, label="Locked Balanced")
        ax3.bar(x + w / 2, s_pts, width=w, yerr=s_err, capsize=3.5, color=_OKABE_ORANGE, label="Locked Skewed")
        p_h = bal["paired_deltas"]["Full_CRS_vs_Classifier_Only"]["mcnemar"]["p_holm"]
        ax3.set_xticks(x)
        ax3.set_xticklabels(names, fontsize=8.5)
        ax3.set_ylim(0, 112)
        ax3.set_ylabel("Macro-F1 (%) ± 95% Bootstrap CI", fontsize=8.5)
        ax3.set_title(f"C. 3-Way CRS Ablation (Bal McNemar p_holm={p_h:.4f})", fontsize=9.5, fontweight="bold", loc="left")
        ax3.legend(loc="upper left", fontsize=7.8, frameon=True)
        ax3.grid(axis="y", linestyle="--", alpha=0.35)
        ax3.spines["top"].set_visible(False)
        ax3.spines["right"].set_visible(False)

        # BR: PII Entity Recall/Precision + Safety Badge
        ax4 = axes[1, 1]
        ents = pii["per_entity"]
        xe = np.arange(len(ents))
        recs = [e["recall"] * 100 for e in ents]
        precs = [e["precision"] * 100 for e in ents]
        ax4.bar(xe - 0.18, recs, width=0.34, color=_OKABE_GREEN, label="Entity Recall (%)")
        ax4.bar(xe + 0.18, precs, width=0.34, color=_OKABE_SKY, label="Entity Precision (%)")
        ax4.set_xticks(xe)
        ax4.set_xticklabels([e["entity_type"] for e in ents], rotation=22, ha="right", fontsize=7.5)
        ax4.set_ylim(0, 116)
        ax4.set_ylabel("Score (%)", fontsize=8.5)
        ax4.set_title(
            f"D. PII Shield pii_final_100 (Leaks={pii['raw_leaks']}, SOP Leak={bal['sop_and_summarizer_safety']['illegal_sop_leak_rate']*100:.1f}%)",
            fontsize=9.1,
            fontweight="bold",
            loc="left",
        )
        ax4.legend(loc="lower right", fontsize=7.6, frameon=True)
        ax4.grid(axis="y", linestyle="--", alpha=0.35)
        ax4.spines["top"].set_visible(False)
        ax4.spines["right"].set_visible(False)

        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.945))
        fig.savefig(FIG1_PATH, dpi=300, facecolor="#FFFFFF")
    finally:
        plt.close(fig)
    w, h = _read_png_dims(FIG1_PATH)
    return {"path": str(FIG1_PATH.relative_to(PROJECT_ROOT)).replace("\\", "/"), "width_px": w, "height_px": h, "size_kb": round(FIG1_PATH.stat().st_size / 1024.0, 2), "open_figures_after_close": len(plt.get_fignums())}


def _plot_fig2_generalization(
    val_vs_rows: list[dict[str, Any]],
    git_meta: dict[str, Any],
    post_locked: dict[str, Any],
    post_model: dict[str, Any],
) -> dict[str, Any]:
    keep = [
        ("PII_Shield", "micro_f1", "PII F1"),
        ("Gatekeeper", "macro_f1", "GK Macro-F1"),
        ("Full_CRS", "accuracy", "CRS Acc"),
        ("Full_CRS", "macro_f1", "CRS Macro-F1"),
        ("Priority", "within_1_tier_accuracy", "Prio W1-Tier"),
        ("Priority", "p1_recall", "P1 Recall"),
    ]
    rmap = {(r["subsystem"], r["metric"]): r for r in val_vs_rows}
    sel = [rmap[k[:2]] for k in keep]
    lbls = [k[2] for k in keep]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.8), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    fig.suptitle("Complaint Pulse — Honest Validation vs One-Shot Sealed Locked-Test Generalization", fontsize=12.8, fontweight="bold", y=0.97)
    try:
        x = np.arange(len(sel))
        w = 0.25
        v_pts = [r["val_dev"] * 100 for r in sel]
        b_pts = [r["locked_balanced"] * 100 for r in sel]
        s_pts = [r["locked_skewed"] * 100 for r in sel]
        b_err = [[(r["locked_balanced"] - r["balanced_ci95_low"]) * 100 for r in sel], [(r["balanced_ci95_high"] - r["locked_balanced"]) * 100 for r in sel]]
        s_err = [[(r["locked_skewed"] - r["skewed_ci95_low"]) * 100 for r in sel], [(r["skewed_ci95_high"] - r["locked_skewed"]) * 100 for r in sel]]
        ax1.bar(x - w, v_pts, width=w, color=_SLATE, alpha=0.82, label="Validation (val.csv)")
        ax1.bar(x, b_pts, width=w, yerr=b_err, capsize=3, color=_OKABE_BLUE, label="Locked Balanced")
        ax1.bar(x + w, s_pts, width=w, yerr=s_err, capsize=3, color=_OKABE_ORANGE, label="Locked Skewed")
        ax1.set_xticks(x)
        ax1.set_xticklabels(lbls, rotation=18, ha="right", fontsize=8.3)
        ax1.set_ylim(0, 118)
        ax1.set_ylabel("Score (%) ± 95% Bootstrap CI", fontsize=8.8)
        ax1.set_title("A. Core KPIs Across Val & Sealed Splits", fontsize=9.8, fontweight="bold", loc="left")
        ax1.legend(loc="upper right", fontsize=7.6, frameon=True)
        ax1.grid(axis="y", linestyle="--", alpha=0.35)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)

        # Forest plot of delta (Balanced - Val) in pp
        deltas = [r["delta_balanced_minus_val_pp"] for r in sel]
        y_pos = np.arange(len(sel))
        ax2.axvspan(-5.0, 5.0, color="#E0F2FE", alpha=0.7, label="±5 pp Stability Band")
        ax2.axvline(0.0, color="#111827", linewidth=1.2, linestyle="--")
        cols = [_OKABE_GREEN if d >= -5.0 else _OKABE_ORANGE for d in deltas]
        ax2.scatter(deltas, y_pos, s=90, color=cols, zorder=4)
        for d, yp in zip(deltas, y_pos):
            ax2.hlines(yp, 0.0, d, color="#6B7280", linewidth=1.8, zorder=3)
            ax2.text(d + (0.6 if d >= 0 else -0.6), yp, f"{d:+.1f} pp", va="center", ha="left" if d >= 0 else "right", fontsize=7.8, fontweight="bold")
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels(lbls, fontsize=8.3)
        ax2.invert_yaxis()
        lim = max(12.0, max(abs(x) for x in deltas) + 6.0)
        ax2.set_xlim(-lim, lim)
        ax2.set_xlabel("Delta: Locked Balanced - Validation (percentage points)", fontsize=8.8)
        ax2.set_title("B. Generalization Shift Forest Plot", fontsize=9.8, fontweight="bold", loc="left")
        ax2.legend(loc="lower right", fontsize=7.6, frameon=True)
        ax2.grid(axis="x", linestyle="--", alpha=0.35)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)

        fig.text(
            0.5,
            0.015,
            f"Cryptographic Seal | git={git_meta['git_sha'][:10]} | Artifacts={post_model['verified_count']}/{post_model['expected_count']} intact | locked_test MANIFEST intact={post_locked['manifest_intact']} | HF_HUB_OFFLINE=1",
            ha="center",
            fontsize=7.3,
            family="monospace",
            color="#374151",
        )
        fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.935))
        fig.savefig(FIG2_PATH, dpi=300, facecolor="#FFFFFF")
    finally:
        plt.close(fig)
    w, h = _read_png_dims(FIG2_PATH)
    return {"path": str(FIG2_PATH.relative_to(PROJECT_ROOT)).replace("\\", "/"), "width_px": w, "height_px": h, "size_kb": round(FIG2_PATH.stat().st_size / 1024.0, 2), "open_figures_after_close": len(plt.get_fignums())}


def _plot_fig3_calibration_rc(bal: dict[str, Any], skw: dict[str, Any]) -> dict[str, Any]:
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.4), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    fig.suptitle("Complaint Pulse — Sealed Calibration, Risk-Coverage, Per-Dept Scores & Asymmetric SLA Cost", fontsize=12.8, fontweight="bold", y=0.975)
    try:
        # TL: Reliability Diagram (Full CRS on Balanced)
        ax1 = axes[0, 0]
        bins = bal["routing_3way_ablation"]["Full_CRS"]["reliability_bins_10"]
        bx = [b["mean_confidence"] for b in bins if b.get("count", 0) > 0 and b.get("mean_confidence") is not None]
        by = [b["empirical_accuracy"] for b in bins if b.get("count", 0) > 0 and b.get("empirical_accuracy") is not None]
        ax1.plot([0, 1], [0, 1], linestyle="--", color="#6B7280", label="Perfect Calibration")
        if bx:
            ax1.plot(bx, by, marker="o", color=_OKABE_BLUE, linewidth=2.0, label="Full CRS (10-bin)")
        ax1.set_xlim(0.2, 1.02)
        ax1.set_ylim(0.0, 1.05)
        ax1.set_xlabel("Mean Top-1 CRS Confidence", fontsize=8.5)
        ax1.set_ylabel("Empirical Accuracy", fontsize=8.5)
        crs_b = bal["routing_3way_ablation"]["Full_CRS"]
        ax1.set_title(f"A. CRS Reliability Diagram (ECE={crs_b['ece_10bin']:.3f}, Brier={crs_b['brier_score']:.3f})", fontsize=9.2, fontweight="bold", loc="left")
        ax1.legend(loc="upper left", fontsize=7.8, frameon=True)
        ax1.grid(linestyle="--", alpha=0.35)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)

        # TR: Risk-Coverage Curve (Balanced)
        ax2 = axes[0, 1]
        sr = bal["selective_routing"]
        cov = np.asarray(sr["coverages"], dtype=np.float64) * 100.0
        rsk = np.asarray(sr["selective_risks"], dtype=np.float64) * 100.0
        ax2.plot(cov, rsk, color=_OKABE_BLUE, linewidth=2.2, label=f"Full CRS (AURC={sr['aurc']:.3f})")
        ax2.axhline(sr["random_abstention_aurc"] * 100.0, color=_OKABE_ORANGE, linestyle="--", linewidth=1.6, label=f"Random Baseline ({sr['random_abstention_aurc']:.3f})")
        op_cov = sr["auto_route_coverage"] * 100.0
        op_risk = (1.0 - sr["auto_route_accuracy"]) * 100.0
        ax2.scatter([op_cov], [op_risk], marker="*", s=160, color=_OKABE_GREEN, zorder=5, label=f"AUTO_ROUTED ({op_cov:.1f}% cov, {op_risk:.1f}% err)")
        ax2.set_xlabel("Coverage (%)", fontsize=8.5)
        ax2.set_ylabel("Selective Error Rate (%)", fontsize=8.5)
        ax2.set_title("B. Selective Routing Risk-Coverage (test_balanced.csv)", fontsize=9.2, fontweight="bold", loc="left")
        ax2.legend(loc="upper left", fontsize=7.3, frameon=True)
        ax2.grid(linestyle="--", alpha=0.35)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)

        # BL: Per-Department F1 (Balanced & Skewed)
        ax3 = axes[1, 0]
        depts = list(IT_DEPARTMENTS)
        xd = np.arange(3)
        w = 0.25
        bal_pd = bal["routing_3way_ablation"]["Full_CRS"]["per_department"]
        skw_pd = skw["routing_3way_ablation"]["Full_CRS"]["per_department"]
        ax3.bar(xd - w, [bal_pd[d]["precision"] * 100 for d in depts], width=w, color=_OKABE_SKY, label="Bal Precision")
        ax3.bar(xd, [bal_pd[d]["recall"] * 100 for d in depts], width=w, color=_OKABE_BLUE, label="Bal Recall")
        ax3.bar(xd + w, [skw_pd[d]["f1"] * 100 for d in depts], width=w, color=_OKABE_ORANGE, label="Skewed F1")
        ax3.set_xticks(xd)
        ax3.set_xticklabels(depts, fontsize=8.5)
        ax3.set_ylim(0, 114)
        ax3.set_ylabel("Score (%)", fontsize=8.5)
        ax3.set_title("C. Per-Department Performance (Full CRS)", fontsize=9.5, fontweight="bold", loc="left")
        ax3.legend(loc="lower right", fontsize=7.6, frameon=True)
        ax3.grid(axis="y", linestyle="--", alpha=0.35)
        ax3.spines["top"].set_visible(False)
        ax3.spines["right"].set_visible(False)

        # BR: Asymmetric SLA Cost Comparison
        ax4 = axes[1, 1]
        xc = np.arange(2)
        wc = 0.34
        maj_c = [bal["priority"]["expected_sla_cost_majority"], skw["priority"]["expected_sla_cost_majority"]]
        mod_c = [bal["priority"]["expected_sla_cost_model"], skw["priority"]["expected_sla_cost_model"]]
        ax4.bar(xc - wc / 2, maj_c, width=wc, color=_SLATE, alpha=0.8, label="Majority-Class Baseline")
        ax4.bar(xc + wc / 2, mod_c, width=wc, color=_OKABE_GREEN, label="ComplaintPulse Priority")
        b_red = bal["priority"]["sla_cost_reduction_pct"]
        s_red = skw["priority"]["sla_cost_reduction_pct"]
        for i, red in enumerate((b_red, s_red)):
            ax4.text(i, max(maj_c[i], mod_c[i]) * 1.05, f"-{red['point']:.1f}%\n[{red['ci95_low']:.1f}, {red['ci95_high']:.1f}]", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#065F46")
        ax4.set_xticks(xc)
        ax4.set_xticklabels(["Locked Balanced", "Locked Skewed"], fontsize=9.0)
        ax4.set_ylim(0, max(maj_c) * 1.32)
        ax4.set_ylabel("Expected Asymmetric SLA Cost / Ticket", fontsize=8.5)
        ax4.set_title("D. Priority Asymmetric SLA Cost Reduction (95% CI)", fontsize=9.4, fontweight="bold", loc="left")
        ax4.legend(loc="upper right", fontsize=7.6, frameon=True)
        ax4.grid(axis="y", linestyle="--", alpha=0.35)
        ax4.spines["top"].set_visible(False)
        ax4.spines["right"].set_visible(False)

        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.945))
        fig.savefig(FIG3_PATH, dpi=300, facecolor="#FFFFFF")
    finally:
        plt.close(fig)
    w, h = _read_png_dims(FIG3_PATH)
    return {"path": str(FIG3_PATH.relative_to(PROJECT_ROOT)).replace("\\", "/"), "width_px": w, "height_px": h, "size_kb": round(FIG3_PATH.stat().st_size / 1024.0, 2), "open_figures_after_close": len(plt.get_fignums())}


def write_latex_tables(pii: dict[str, Any], bal: dict[str, Any], skw: dict[str, Any], val_rows: list[dict[str, Any]]) -> None:
    def fpct(ci: dict[str, float]) -> str:
        return f"{ci['point']*100:.2f} [{ci['ci95_low']*100:.2f}, {ci['ci95_high']*100:.2f}]"

    lines = [
        "% Auto-generated by experiments/exp_e9_step91_locked_test_eval.py (Zero Raw PII)",
        "% Requires \\usepackage{booktabs}",
        "",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{One-Shot Sealed Locked-Test End-to-End Scorecard (95\\% Stratified Bootstrap CI)}",
        "\\label{tab:e9-sealed-scorecard}",
        "\\begin{tabular}{llcc}",
        "\\toprule",
        "Subsystem & Metric & Locked Balanced & Locked Skewed \\\\",
        "\\midrule",
        f"PII Shield & Micro-F1 (\\%) & {fpct(pii['micro_f1'])} & --- \\\\",
        f"PII Shield & Raw Leaks & {pii['raw_leaks']} / {pii['total_expected_entities']} & --- \\\\",
        f"Gatekeeper & Macro-F1 (\\%) & {fpct(bal['gatekeeper']['macro_f1'])} & {fpct(skw['gatekeeper']['macro_f1'])} \\\\",
        f"Gatekeeper & FPR (\\%) & {bal['gatekeeper']['fpr_non_it_to_it']*100:.2f} & {skw['gatekeeper']['fpr_non_it_to_it']*100:.2f} \\\\",
        f"Full CRS & Accuracy (\\%) & {fpct(bal['routing_3way_ablation']['Full_CRS']['accuracy'])} & {fpct(skw['routing_3way_ablation']['Full_CRS']['accuracy'])} \\\\",
        f"Full CRS & Macro-F1 (\\%) & {fpct(bal['routing_3way_ablation']['Full_CRS']['macro_f1'])} & {fpct(skw['routing_3way_ablation']['Full_CRS']['macro_f1'])} \\\\",
        f"Full CRS & ECE (10-bin) / Brier & {bal['routing_3way_ablation']['Full_CRS']['ece_10bin']:.4f} / {bal['routing_3way_ablation']['Full_CRS']['brier_score']:.4f} & {skw['routing_3way_ablation']['Full_CRS']['ece_10bin']:.4f} / {skw['routing_3way_ablation']['Full_CRS']['brier_score']:.4f} \\\\",
        f"Selective & AUTO\\_ROUTED Acc / Cov (\\%) & {bal['selective_routing']['auto_route_accuracy']*100:.2f} / {bal['selective_routing']['auto_route_coverage']*100:.1f} & {skw['selective_routing']['auto_route_accuracy']*100:.2f} / {skw['selective_routing']['auto_route_coverage']*100:.1f} \\\\",
        f"Priority & Within-1-Tier (\\%) & {fpct(bal['priority']['within_1_tier_accuracy'])} & {fpct(skw['priority']['within_1_tier_accuracy'])} \\\\",
        f"Priority & P1 Recall (\\%) / QWK & {bal['priority']['p1_recall']*100:.2f} / {bal['priority']['qwk']:.3f} & {skw['priority']['p1_recall']*100:.2f} / {skw['priority']['qwk']:.3f} \\\\",
        f"Priority & SLA Cost Red. (\\%) & {bal['priority']['sla_cost_reduction_pct']['point']:.1f} & {skw['priority']['sla_cost_reduction_pct']['point']:.1f} \\\\",
        f"SOP Safety & Illegal Leak Rate (\\%) & {bal['sop_and_summarizer_safety']['illegal_sop_leak_rate']*100:.2f} & {skw['sop_and_summarizer_safety']['illegal_sop_leak_rate']*100:.2f} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{3-Way CRS Ablation with Holm--Bonferroni Exact McNemar Tests}",
        "\\label{tab:e9-crs-ablation}",
        "\\begin{tabular}{llccc}",
        "\\toprule",
        "Split & Comparison & $\\Delta$ Macro-F1 (pp) [95\\% CI] & $(b, c)$ & $p_{\\text{holm}}$ \\\\",
        "\\midrule",
    ]
    for split_lbl, obj in (("Balanced", bal), ("Skewed", skw)):
        for c_key, c_lbl in (("Full_CRS_vs_Classifier_Only", "CRS vs Classifier"), ("Full_CRS_vs_Cluster_Only", "CRS vs Cluster")):
            d = obj["paired_deltas"][c_key]["delta_macro_f1"]
            mc = obj["paired_deltas"][c_key]["mcnemar"]
            lines.append(
                f"{split_lbl} & {c_lbl} & {d['point']*100:+.2f} [{d['ci95_low']*100:+.2f}, {d['ci95_high']*100:+.2f}] & ({mc['b_crs_only']}, {mc['c_base_only']}) & {mc['p_holm']:.5f} \\\\"
            )
    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
            "",
            "\\begin{table}[htbp]",
            "\\centering",
            "\\caption{Validation vs. Sealed Locked-Test Generalization Audit}",
            "\\label{tab:e9-val-vs-locked}",
            "\\begin{tabular}{llcccl}",
            "\\toprule",
            "Subsystem & Metric & Val & Balanced & Skewed & $\\Delta$ (pp) \\\\",
            "\\midrule",
        ]
    )
    for r in val_rows:
        lines.append(
            f"{r['subsystem'].replace('_', ' ')} & {r['metric'].replace('_', ' ')} & {r['val_dev']:.4f} & {r['locked_balanced']:.4f} & {r['locked_skewed']:.4f} & {r['delta_balanced_minus_val_pp']:+.2f} ({r['shift_flag'].replace('_', ' ')}) \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    LATEX_TABLES_PATH.write_text("\n".join(lines), encoding="utf-8")


def write_summary_md(rep: dict[str, Any]) -> None:
    pii = rep["benchmarks"]["pii_final_100"]
    bal = rep["benchmarks"]["test_balanced"]
    skw = rep["benchmarks"]["test_skewed"]
    lines = [
        "# Phase 9, Step 9.1 — One-Shot Sealed Locked-Test Evaluation Summary",
        "",
        f"- **Generated UTC:** `{rep['generated_at_utc']}`",
        f"- **Git SHA:** `{rep['provenance']['git_sha']}` (`clean={rep['provenance']['git_clean']}`)",
        f"- **Offline Mode:** `HF_HUB_OFFLINE={rep['provenance']['hf_hub_offline']}`, `TRANSFORMERS_OFFLINE={rep['provenance']['transformers_offline']}`",
        f"- **Locked Manifest Intact (Pre / Post):** `{rep['seals']['pre_locked_manifest']['manifest_intact']}` / `{rep['seals']['post_locked_manifest']['manifest_intact']}`",
        f"- **Frozen Model Manifest (Pre / Post):** `{rep['seals']['pre_model_manifest']['verified_count']}/11` / `{rep['seals']['post_model_manifest']['verified_count']}/11`",
        f"- **Bit-Determinism (25 rows):** `{rep['determinism']['bit_deterministic_match']}` (`{rep['determinism']['prediction_sha256_run1']}`)",
        "",
        "## Sealed Summary Scorecard (Zero Tuning)",
        "",
        "| Benchmark | Key Metric | Score [95% CI] |",
        "|---|---|---|",
        f"| `pii_final_100.csv` | Micro-Recall / Precision / F1 | `{pii['micro_recall']['point']*100:.2f}%` / `{pii['micro_precision']['point']*100:.2f}%` / `{pii['micro_f1']['point']*100:.2f}% [{pii['micro_f1']['ci95_low']*100:.2f}, {pii['micro_f1']['ci95_high']*100:.2f}]` |",
        f"| `pii_final_100.csv` | Raw Leaks / Diag Token FPs | `{pii['raw_leaks']}` / `{pii['diagnostic_token_fps']}` |",
        f"| `test_balanced.csv` | Gatekeeper Macro-F1 / FPR / ROC-AUC | `{bal['gatekeeper']['macro_f1']['point']*100:.2f}%` / `{bal['gatekeeper']['fpr_non_it_to_it']*100:.2f}%` / `{bal['gatekeeper']['roc_auc']:.4f}` |",
        f"| `test_balanced.csv` | Full CRS Acc / Macro-F1 | `{bal['routing_3way_ablation']['Full_CRS']['accuracy']['point']*100:.2f}%` / `{bal['routing_3way_ablation']['Full_CRS']['macro_f1']['point']*100:.2f}%` |",
        f"| `test_balanced.csv` | Selective `AUTO_ROUTED` Acc @ Cov | `{bal['selective_routing']['auto_route_accuracy']*100:.2f}%` @ `{bal['selective_routing']['auto_route_coverage']*100:.1f}%` (AURC `{bal['selective_routing']['aurc']:.4f}` vs rand `{bal['selective_routing']['random_abstention_aurc']:.4f}`) |",
        f"| `test_balanced.csv` | Priority W1-Tier / P1 Rec / QWK / Cost Red | `{bal['priority']['within_1_tier_accuracy']['point']*100:.2f}%` / `{bal['priority']['p1_recall']*100:.2f}%` / `{bal['priority']['qwk']:.4f}` / `{bal['priority']['sla_cost_reduction_pct']['point']:.1f}%` |",
        f"| `test_skewed.csv` | Gatekeeper Macro-F1 / FPR / ROC-AUC | `{skw['gatekeeper']['macro_f1']['point']*100:.2f}%` / `{skw['gatekeeper']['fpr_non_it_to_it']*100:.2f}%` / `{skw['gatekeeper']['roc_auc']:.4f}` |",
        f"| `test_skewed.csv` | Full CRS Acc / Macro-F1 | `{skw['routing_3way_ablation']['Full_CRS']['accuracy']['point']*100:.2f}%` / `{skw['routing_3way_ablation']['Full_CRS']['macro_f1']['point']*100:.2f}%` |",
        f"| `test_skewed.csv` | Selective `AUTO_ROUTED` Acc @ Cov | `{skw['selective_routing']['auto_route_accuracy']*100:.2f}%` @ `{skw['selective_routing']['auto_route_coverage']*100:.1f}%` (AURC `{skw['selective_routing']['aurc']:.4f}` vs rand `{skw['selective_routing']['random_abstention_aurc']:.4f}`) |",
        f"| `test_skewed.csv` | Priority W1-Tier / P1 Rec / QWK / Cost Red | `{skw['priority']['within_1_tier_accuracy']['point']*100:.2f}%` / `{skw['priority']['p1_recall']*100:.2f}%` / `{skw['priority']['qwk']:.4f}` / `{skw['priority']['sla_cost_reduction_pct']['point']:.1f}%` |",
        "",
        "## Error Taxonomy Counts (Strictly Zero-PII)",
        "",
        "| Failure Bucket | Count |",
        "|---|---:|",
    ]
    for k, v in sorted(rep["error_taxonomy_summary"].items()):
        lines.append(f"| `{k}` | {v} |")
    SUMMARY_MD_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    RESULTS_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    pre_locked = verify_locked_manifest()
    pre_model = verify_model_manifest()
    if not pre_locked["manifest_intact"]:
        raise RuntimeError(f"Pre-eval locked manifest FAILED: {pre_locked['mismatches']}")
    if not pre_model["manifest_intact"]:
        raise RuntimeError(f"Pre-eval model manifest FAILED: {pre_model['mismatches']}")

    git_meta = _git_info()
    engine = ComplaintPulseEngine(prewarm=True)

    pii_res, pii_secrets_in_mem = evaluate_pii_final_100()
    bal_res, bal_errs = evaluate_locked_dataset(engine, "test_balanced", LOCKED_TEST_DIR / "test_balanced.csv", seed_offset=0)
    skw_res, skw_errs = evaluate_locked_dataset(engine, "test_skewed", LOCKED_TEST_DIR / "test_skewed.csv", seed_offset=500)

    # Apply Holm-Bonferroni adjustment jointly across all 4 ablation contrasts (2 splits x 2 baselines)
    raw_ps = [
        bal_res["paired_deltas"]["Full_CRS_vs_Classifier_Only"]["mcnemar"]["p_raw"],
        bal_res["paired_deltas"]["Full_CRS_vs_Cluster_Only"]["mcnemar"]["p_raw"],
        skw_res["paired_deltas"]["Full_CRS_vs_Classifier_Only"]["mcnemar"]["p_raw"],
        skw_res["paired_deltas"]["Full_CRS_vs_Cluster_Only"]["mcnemar"]["p_raw"],
    ]
    holm_ps = holm_bonferroni_adjust(raw_ps)
    bal_res["paired_deltas"]["Full_CRS_vs_Classifier_Only"]["mcnemar"]["p_holm"] = round(float(holm_ps[0]), 8)
    bal_res["paired_deltas"]["Full_CRS_vs_Cluster_Only"]["mcnemar"]["p_holm"] = round(float(holm_ps[1]), 8)
    skw_res["paired_deltas"]["Full_CRS_vs_Classifier_Only"]["mcnemar"]["p_holm"] = round(float(holm_ps[2]), 8)
    skw_res["paired_deltas"]["Full_CRS_vs_Cluster_Only"]["mcnemar"]["p_holm"] = round(float(holm_ps[3]), 8)

    det_proof = verify_determinism(engine, LOCKED_TEST_DIR / "test_balanced.csv", n_rows=25)

    # Error taxonomy CSV (zero PII, zero raw text)
    all_err_rows = bal_errs + skw_errs
    err_cols = [
        "dataset",
        "row_sha256_10",
        "stage",
        "true_label",
        "pred_label",
        "routing_status",
        "crs_margin",
        "crs_entropy",
        "cluster_sim",
        "rule_fired",
        "failure_bucket",
    ]
    pd.DataFrame(all_err_rows, columns=err_cols).to_csv(ERROR_TAXONOMY_CSV_PATH, index=False)
    err_summary = dict(sorted(Counter(r["failure_bucket"] for r in all_err_rows).items()))

    # Val vs Locked-Test generalization CSV
    val_b = load_validation_baselines()
    val_vs_rows = build_val_vs_locked_rows(val_b, pii_res, bal_res, skw_res)
    pd.DataFrame(val_vs_rows).to_csv(VAL_VS_LOCKED_CSV_PATH, index=False)

    post_locked = verify_locked_manifest()
    post_model = verify_model_manifest()

    # Figures (strictly zero raw PII)
    fig1 = _plot_fig1_confusion_ablation(pii_res, bal_res, skw_res)
    fig2 = _plot_fig2_generalization(val_vs_rows, git_meta, post_locked, post_model)
    fig3 = _plot_fig3_calibration_rc(bal_res, skw_res)

    write_latex_tables(pii_res, bal_res, skw_res, val_vs_rows)

    report = _json_safe(
        {
            "phase": "9.1",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "seed": SEED,
            "n_bootstrap": N_BOOTSTRAP,
            "provenance": {
                **git_meta,
                "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE", ""),
                "transformers_offline": os.environ.get("TRANSFORMERS_OFFLINE", ""),
                "bundle_fingerprint_sha256": engine.get_health_report()["bundle_fingerprint_sha256"],
            },
            "seals": {
                "pre_locked_manifest": pre_locked,
                "post_locked_manifest": post_locked,
                "pre_model_manifest": pre_model,
                "post_model_manifest": post_model,
                "locked_hashes_identical": pre_locked["verified_files"] == post_locked["verified_files"],
                "model_hashes_identical": pre_model["verified_sha256"] == post_model["verified_sha256"],
            },
            "determinism": det_proof,
            "benchmarks": {
                "pii_final_100": pii_res,
                "test_balanced": bal_res,
                "test_skewed": skw_res,
            },
            "val_vs_locked_test": val_vs_rows,
            "error_taxonomy_summary": err_summary,
            "error_taxonomy_total_rows": len(all_err_rows),
            "figures": {
                "confusion_and_ablation": fig1,
                "val_vs_locked_generalization": fig2,
                "calibration_and_risk_coverage": fig3,
            },
            "output_zero_pii_verified": False,
        }
    )

    REPORT_JSON_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_summary_md(report)

    # In-memory zero-PII self-audit across EVERY generated text artifact (never prints secret values!)
    leak_hits = 0
    for out_fp in (REPORT_JSON_PATH, SUMMARY_MD_PATH, VAL_VS_LOCKED_CSV_PATH, ERROR_TAXONOMY_CSV_PATH, LATEX_TABLES_PATH):
        txt = out_fp.read_text(encoding="utf-8")
        for sec in pii_secrets_in_mem:
            if sec in txt:
                leak_hits += 1
    if leak_hits > 0:
        raise RuntimeError(f"ZERO-PII AUDIT FAILED: {leak_hits} raw PII matches found in outputs!")

    report["output_zero_pii_verified"] = True
    REPORT_JSON_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Print strictly aggregate non-PII summary
    print(
        json.dumps(
            {
                "phase": "9.1",
                "locked_manifest_intact": post_locked["manifest_intact"],
                "model_manifest_intact": post_model["manifest_intact"],
                "bit_deterministic_match": det_proof["bit_deterministic_match"],
                "output_zero_pii_verified": True,
                "pii_micro_f1": pii_res["micro_f1"],
                "pii_raw_leaks": pii_res["raw_leaks"],
                "bal_gk_mf1": bal_res["gatekeeper"]["macro_f1"]["point"],
                "bal_crs_acc": bal_res["routing_3way_ablation"]["Full_CRS"]["accuracy"]["point"],
                "bal_crs_mf1": bal_res["routing_3way_ablation"]["Full_CRS"]["macro_f1"]["point"],
                "bal_prio_w1": bal_res["priority"]["within_1_tier_accuracy"]["point"],
                "skw_gk_mf1": skw_res["gatekeeper"]["macro_f1"]["point"],
                "skw_crs_acc": skw_res["routing_3way_ablation"]["Full_CRS"]["accuracy"]["point"],
                "skw_crs_mf1": skw_res["routing_3way_ablation"]["Full_CRS"]["macro_f1"]["point"],
                "skw_prio_w1": skw_res["priority"]["within_1_tier_accuracy"]["point"],
                "figures": report["figures"],
            },
            indent=2,
        )
    )
    return 0 if (post_locked["manifest_intact"] and post_model["manifest_intact"] and det_proof["bit_deterministic_match"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
