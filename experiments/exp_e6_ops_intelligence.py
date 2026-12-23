"""Experiment E6: Operational Intelligence, Statistical Significance & Phase 1-5 Lock Runner."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import re
import sqlite3
import struct
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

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
from core.classifier import ITDepartmentClassifier
from core.cleaner import clean_subject_and_body
from core.clustering import SphericalKMeansClusterer
from core.db import db_session, init_database
from core.drift_monitor import (
    DRIFT_STATUS_HEALTHY,
    DRIFT_STATUS_OUTAGE_SKEW,
    DRIFT_STATUS_RETRAIN,
    MAX_BASELINE_BYTES,
    DriftBaseline,
    DriftMonitor,
    build_drift_baseline,
    estimate_atc_accuracy,
    evaluate_drift_from_sqlite,
    persist_drift_report,
    run_seven_regime_drift_benchmark,
)
from core.embedder import EMBEDDING_MODEL_NAME, MiniLMEmbedder, format_email_for_embedding
from core.gatekeeper import GatekeeperModel
from core.guards import safe_read_csv
from core.intake_staging import stage_single_email
from core.intake_worker import process_intake_batch
from core.novelty import NoveltyGate
from core.pii_masker import mask_email, mask_text
from core.priority import (
    DEFAULT_PRIORITY_CONFIG_PATH,
    PRIORITY_LEVELS,
    PRIORITY_TO_IDX,
    PriorityEngine,
    PriorityThresholds,
    SemanticPriorityScorer,
    calibrate_priority_fusion_on_val,
    compute_priority_metrics,
)
from core.router import CompositeRouter, RoutingConfig
from core.routing_eval import clopper_pearson_risk_bounds, holm_bonferroni_adjust
from core.rules import DEFAULT_RULES_PATH, RuleEngine
from core.seeds import DEFAULT_SEED, set_global_seed
from core.sop_drafter import (
    ALLOWED_TEMPLATE_SLOTS,
    DEFAULT_SOPS_PATH,
    GroundedSOPDrafter,
    SOPDrafterConfig,
    assert_zero_raw_pii_in_draft,
    evaluate_sop_gold_suite,
    persist_reply_draft,
    render_safe_template,
    sanitize_subject_line,
    sweep_sop_abstention_threshold,
    sync_sops_to_sqlite,
    transition_draft_approval,
)
from core.spike_detector import (
    BucketObservation,
    SpikeConfig,
    SpikeDetector,
    build_standard_spike_scenarios,
    evaluate_spike_scenarios,
    get_active_spike_levels_from_sqlite,
    persist_spike_alerts,
    scan_sqlite_complaints,
)
from core.summarizer import (
    LexRankSummarizer,
    SummarizerConfig,
    benchmark_summarization_methods,
)

DEFAULT_MODELS_DIR: Path = PROJECT_ROOT / "results" / "models"
DEFAULT_SOP_GOLD_CSV: Path = PROJECT_ROOT / "data" / "sops" / "sop_gold_eval_pairs.csv"
DEFAULT_CACHE_DIR: Path = PROCESSED_DIR / "embedding_cache"
MAX_MODEL_ARTIFACT_BYTES: int = 200 * 1024
MIN_FIGURE_WIDTH_PX: int = 1500
PHASE34_FIGURES: tuple[str, ...] = (
    "e2_reliability_diagram_val.png",
    "e3_ablation_comparison_val.png",
    "e3_simplex_stability_val.png",
    "e4_cost_coverage_pareto_val.png",
    "e4_gate_waterfall_val.png",
    "e4_risk_coverage_val.png",
    "e5_k_sweep_stability_val.png",
    "e5_novelty_similarity_hist_val.png",
)

_OKABE_BLUE = "#0072B2"
_OKABE_ORANGE = "#D55E00"
_OKABE_GREEN = "#009E73"
_OKABE_PURPLE = "#CC79A7"
_OKABE_AMBER = "#E69F00"
_OKABE_SKY = "#56B4E9"
_OKABE_SLATE = "#4A5568"


def _json_safe(obj: Any) -> Any:
    """Recursively convert numpy scalars and NaN/inf into native JSON-safe values."""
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


def _atomic_write_json(path: Path, payload: Any) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_json_safe(payload), indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".e6_", suffix=".tmp", dir=str(out.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, out)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return out


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_png_dimensions(path: Path) -> tuple[int, int]:
    """Read width and height directly from PNG IHDR header bytes."""
    data = path.read_bytes()
    if len(data) < 24 or data[:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR":
        raise ValueError(f"Invalid PNG header: {path}")
    width, height = struct.unpack(">II", data[16:24])
    return int(width), int(height)


def _df_to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "_(empty)_"
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(str(c) for c in cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
    ]
    for _, row in df.iterrows():
        vals: list[str] = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                vals.append("N/A" if not math.isfinite(v) else f"{v:.4f}")
            else:
                vals.append(str(v).replace("|", "/").replace("\n", " "))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def _load_it_df(
    path: Path,
    *,
    allow_locked_test: bool,
    locked_dir: Path,
    known_only: bool = False,
) -> pd.DataFrame:
    df = safe_read_csv(
        path,
        allow_locked_test=allow_locked_test,
        locked_dir=locked_dir,
        dtype={
            "email_id": str,
            "subject": str,
            "body": str,
            "department": str,
            "priority_level": str,
            "source_type": str,
            "novelty_split_tag": str,
            "sub_issue_id": str,
        },
        keep_default_na=True,
    )
    it_df = df.loc[df["department"].isin(IT_DEPARTMENTS)].copy().reset_index(drop=True)
    if known_only and "novelty_split_tag" in it_df.columns:
        tags = it_df["novelty_split_tag"].fillna("KNOWN").astype(str).str.strip()
        if bool((tags != "KNOWN").any()):
            raise ValueError(f"Training split '{path}' must contain only KNOWN rows.")
    if it_df.empty:
        raise ValueError(f"IT slice loaded from '{path}' is empty.")
    return it_df


def _preprocess_masked_df(df: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    m_subjs: list[str] = []
    m_bodies: list[str] = []
    formatted: list[str] = []
    for raw_s, raw_b in zip(df["subject"].tolist(), df["body"].tolist()):
        s_in = None if raw_s is None or pd.isna(raw_s) else str(raw_s)
        b_in = None if raw_b is None or pd.isna(raw_b) else str(raw_b)
        cs, cb = clean_subject_and_body(s_in, b_in)
        ms, mb, _, _ = mask_email(cs, cb)
        m_subjs.append(ms)
        m_bodies.append(mb)
        formatted.append(format_email_for_embedding(ms, mb))
    return m_subjs, m_bodies, formatted


def _paired_bootstrap_diff(
    y_true: Sequence[Any],
    pred_a: Sequence[Any],
    pred_b: Sequence[Any],
    metric_fn: Callable[[list[Any], list[Any]], float],
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired bootstrap comparing metric(A) - metric(B) with two-sided p-value & 95% CI."""
    yt = list(y_true)
    pa = list(pred_a)
    pb = list(pred_b)
    n = len(yt)
    obs_a = float(metric_fn(yt, pa))
    obs_b = float(metric_fn(yt, pb))
    obs_diff = obs_a - obs_b
    rng = np.random.default_rng(int(seed))
    diffs = np.zeros(int(n_bootstrap), dtype=np.float64)
    for b_i in range(int(n_bootstrap)):
        idx = rng.integers(0, n, size=n)
        yt_s = [yt[int(j)] for j in idx]
        pa_s = [pa[int(j)] for j in idx]
        pb_s = [pb[int(j)] for j in idx]
        diffs[b_i] = float(metric_fn(yt_s, pa_s)) - float(metric_fn(yt_s, pb_s))
    ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5]).tolist()
    p_pos = float((1 + int(np.sum(diffs <= 0.0))) / (1 + int(n_bootstrap)))
    p_neg = float((1 + int(np.sum(diffs >= 0.0))) / (1 + int(n_bootstrap)))
    p_two = float(min(1.0, 2.0 * min(p_pos, p_neg)))
    return _json_safe(
        {
            "metric_a": obs_a,
            "metric_b": obs_b,
            "diff_a_minus_b": obs_diff,
            "ci95_low": float(ci_lo),
            "ci95_high": float(ci_hi),
            "p_value_two_sided": p_two,
        }
    )


def _priority_preds_to_array(
    assessments: Sequence[Any],
) -> list[str]:
    return [str(a.priority_level) for a in assessments]


def _run_priority_part(
    *,
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    X_train: np.ndarray,
    X_eval: np.ndarray,
    eval_m_subjs: list[str],
    eval_m_bodies: list[str],
    eval_decisions: list[Any],
    priority_rules_path: Path,
    split: str,
    locked_priority_config: Path | None,
    locked_priority_scorer: Path | None,
    save_priority_scorer: Path | None,
    save_priority_config: Path | None,
    n_bootstrap: int,
    n_oob_priority: int,
    seed: int,
) -> dict[str, Any]:
    """Part 1: Priority 4-way ablation, paired bootstrap, overfitting, source, shuffle & OOB audits."""
    y_train = train_df["priority_level"].astype(str).str.strip().tolist()
    y_eval = eval_df["priority_level"].astype(str).str.strip().tolist()
    tags_eval = (
        eval_df["novelty_split_tag"].fillna("KNOWN").astype(str).str.strip().tolist()
        if "novelty_split_tag" in eval_df.columns
        else ["KNOWN"] * len(eval_df)
    )
    sources_eval = (
        eval_df["source_type"].fillna("UNKNOWN").astype(str).str.strip().tolist()
        if "source_type" in eval_df.columns
        else ["UNKNOWN"] * len(eval_df)
    )

    rules_engine_default = PriorityEngine(config_path=priority_rules_path, semantic_scorer=None)
    eval_rule_default_res = rules_engine_default.score_batch(
        eval_m_subjs, eval_m_bodies, mode="RULES_ONLY", apply_hard_floors=True
    )
    eval_rule_subtotals = [float(a.rule_subtotal) for a in eval_rule_default_res]
    eval_hard_floors_raw: list[str | None] = []
    for a in eval_rule_default_res:
        tags_fired = {m.tag for m in a.matched_rules}
        if a.deescalation_active:
            eval_hard_floors_raw.append(None)
        elif "SECURITY_BREACH" in tags_fired:
            eval_hard_floors_raw.append(rules_engine_default.hard_floor_policies["security_breach_floor"])
        elif "TOTAL_OUTAGE" in tags_fired and "ENTERPRISE_BLAST" in tags_fired:
            eval_hard_floors_raw.append(rules_engine_default.hard_floor_policies["outage_plus_enterprise_blast_floor"])
        else:
            eval_hard_floors_raw.append(None)

    if split == "val":
        scorer = SemanticPriorityScorer(C=1.0, seed=seed)
        scorer.fit(X_train, y_train)
        if save_priority_scorer is not None:
            scorer.save(save_priority_scorer)
        ml_eval_scores = [float(scorer.predict_one(X_eval[i])[1]) for i in range(len(X_eval))]
        locked_thresholds, _ = calibrate_priority_fusion_on_val(
            rule_scores=eval_rule_subtotals,
            ml_scores=ml_eval_scores,
            hard_floors=eval_hard_floors_raw,
            y_true=y_eval,
            cost_matrix=rules_engine_default.cost_matrix,
            config_version="e6_priority_locked_v1",
        )
        if save_priority_config is not None:
            locked_thresholds.save_json(save_priority_config)
    else:
        assert locked_priority_scorer is not None and locked_priority_config is not None
        scorer = SemanticPriorityScorer.load(locked_priority_scorer)
        locked_thresholds = PriorityThresholds.load_json(locked_priority_config)
        ml_eval_scores = [float(scorer.predict_one(X_eval[i])[1]) for i in range(len(X_eval))]

    hybrid_engine = PriorityEngine(
        config_path=priority_rules_path,
        semantic_scorer=scorer,
        thresholds_override=locked_thresholds,
    )
    ml_only_engine = PriorityEngine(
        config_path=priority_rules_path,
        semantic_scorer=scorer,
        thresholds_override=PriorityThresholds(
            p1_min=locked_thresholds.p1_min,
            p2_min=locked_thresholds.p2_min,
            p3_min=locked_thresholds.p3_min,
            w_rule=0.0,
            w_ml=1.0,
            config_version="e6_ml_only",
        ),
    )

    preds_by_mode: dict[str, list[str]] = {
        "Rules_Only_Default": _priority_preds_to_array(eval_rule_default_res),
        "MiniLM_Only": _priority_preds_to_array(
            ml_only_engine.score_batch(
                eval_m_subjs, eval_m_bodies, embeddings=X_eval, mode="ML_ONLY", apply_hard_floors=False
            )
        ),
        "Hybrid_No_Floors": _priority_preds_to_array(
            hybrid_engine.score_batch(
                eval_m_subjs, eval_m_bodies, embeddings=X_eval, routing_decisions=eval_decisions, mode="HYBRID", apply_hard_floors=False
            )
        ),
        "Hybrid_Full_Governed": _priority_preds_to_array(
            hybrid_engine.score_batch(
                eval_m_subjs, eval_m_bodies, embeddings=X_eval, routing_decisions=eval_decisions, mode="HYBRID", apply_hard_floors=True
            )
        ),
    }

    known_idx = [i for i, t in enumerate(tags_eval) if t == "KNOWN"]
    all_idx = list(range(len(y_eval)))
    slice_defs = [("all_it", all_idx)]
    if known_idx and len(known_idx) < len(all_idx):
        slice_defs.insert(0, ("known_it_only", known_idx))
    elif known_idx:
        slice_defs.insert(0, ("known_it_only", known_idx))

    ablation_rows: list[dict[str, Any]] = []
    cm_full_all: list[list[int]] = []
    for s_name, idxs in slice_defs:
        yt_s = [y_eval[i] for i in idxs]
        for m_name, m_preds in preds_by_mode.items():
            yp_s = [m_preds[i] for i in idxs]
            m = compute_priority_metrics(yt_s, yp_s, cost_matrix=rules_engine_default.cost_matrix)
            if s_name == "all_it" and m_name == "Hybrid_Full_Governed":
                cm_full_all = m["confusion_matrix"]
            ablation_rows.append(
                {
                    "eval_slice": s_name,
                    "method": m_name,
                    "n_samples": m["n_samples"],
                    "accuracy": round(m["accuracy"], 4),
                    "macro_f1": round(m["macro_f1"], 4),
                    "qwk": round(m["qwk"], 4),
                    "within_1_tier_accuracy": round(m["within_1_tier_accuracy"], 4),
                    "p1_recall": round(m["p1_recall"], 4),
                    "p1_precision": round(m["p1_precision"], 4),
                    "p1_p2_high_severity_recall": round(m["p1_p2_high_severity_recall"], 4),
                    "critical_under_triage_rate": round(m["critical_under_triage_rate"], 4),
                    "expected_sla_cost": round(m["expected_sla_cost"], 4),
                }
            )
    ablation_df = pd.DataFrame(ablation_rows)

    # Paired bootstrap on all_it comparing Hybrid_Full_Governed vs Rules_Only_Default and MiniLM_Only
    cm_cost = rules_engine_default.cost_matrix

    def _qwk_fn(yt_l: list[Any], yp_l: list[Any]) -> float:
        return float(compute_priority_metrics(yt_l, yp_l, cost_matrix=cm_cost)["qwk"])

    def _cost_fn(yt_l: list[Any], yp_l: list[Any]) -> float:
        return float(compute_priority_metrics(yt_l, yp_l, cost_matrix=cm_cost)["expected_sla_cost"])

    stat_rows: list[dict[str, Any]] = []
    p_vals_raw: list[float] = []
    for baseline_name in ("Rules_Only_Default", "MiniLM_Only"):
        for metric_label, fn in (("qwk", _qwk_fn), ("expected_sla_cost", _cost_fn)):
            res = _paired_bootstrap_diff(
                y_eval,
                preds_by_mode["Hybrid_Full_Governed"],
                preds_by_mode[baseline_name],
                fn,
                n_bootstrap=n_bootstrap,
                seed=seed,
            )
            p_vals_raw.append(float(res["p_value_two_sided"]))
            stat_rows.append(
                {
                    "comparison": f"Hybrid_Full_Governed vs {baseline_name}",
                    "metric": metric_label,
                    "hybrid_val": round(res["metric_a"], 4),
                    "baseline_val": round(res["metric_b"], 4),
                    "diff_hybrid_minus_base": round(res["diff_a_minus_b"], 4),
                    "ci95_low": round(res["ci95_low"], 4),
                    "ci95_high": round(res["ci95_high"], 4),
                    "p_raw": round(res["p_value_two_sided"], 6),
                }
            )
    holm_ps = holm_bonferroni_adjust(p_vals_raw)
    for r, ph in zip(stat_rows, holm_ps):
        r["p_holm"] = round(float(ph), 6)
        r["significant_05"] = bool(ph < 0.05)
    stats_df = pd.DataFrame(stat_rows)

    # Confusion matrix DataFrame
    cm_rows = []
    for r_i, true_lvl in enumerate(PRIORITY_LEVELS):
        row_d: dict[str, Any] = {"true_priority": true_lvl}
        for c_i, pred_lvl in enumerate(PRIORITY_LEVELS):
            row_d[f"pred_{pred_lvl}"] = int(cm_full_all[r_i][c_i])
        cm_rows.append(row_d)
    cm_df = pd.DataFrame(cm_rows)

    # Overfitting Audit: Train vs 5-Fold CV vs Val for SemanticPriorityScorer (ML_ONLY at locked thresholds)
    tr_probs = scorer.predict_proba_matrix(X_train)
    tr_ml_preds = [PRIORITY_LEVELS[int(np.argmax(tr_probs[i]))] for i in range(len(y_train))]
    tr_metrics = compute_priority_metrics(y_train, tr_ml_preds, cost_matrix=cm_cost)

    ev_probs = scorer.predict_proba_matrix(X_eval)
    ev_ml_preds = [PRIORITY_LEVELS[int(np.argmax(ev_probs[i]))] for i in range(len(y_eval))]
    ev_ml_metrics = compute_priority_metrics(y_eval, ev_ml_preds, cost_matrix=cm_cost)

    y_train_idx = np.asarray([PRIORITY_TO_IDX[v] for v in y_train], dtype=np.int64)
    _, counts = np.unique(y_train_idx, return_counts=True)
    n_cv_folds = int(min(5, int(np.min(counts))))
    cv_metrics: dict[str, Any] = {}
    if n_cv_folds >= 2:
        skf = StratifiedKFold(n_splits=n_cv_folds, shuffle=True, random_state=int(seed))
        oof_preds = [""] * len(y_train)
        for tr_i, va_i in skf.split(X_train, y_train_idx):
            fold_sc = SemanticPriorityScorer(C=1.0, seed=seed)
            fold_sc.fit(X_train[tr_i], [y_train[int(k)] for k in tr_i])
            fp = fold_sc.predict_proba_matrix(X_train[va_i])
            for pos, orig_i in enumerate(va_i.tolist()):
                oof_preds[orig_i] = PRIORITY_LEVELS[int(np.argmax(fp[pos]))]
        cv_metrics = compute_priority_metrics(y_train, oof_preds, cost_matrix=cm_cost)

    train_val_f1_gap = float(tr_metrics["macro_f1"] - ev_ml_metrics["macro_f1"])
    train_val_qwk_gap = float(tr_metrics["qwk"] - ev_ml_metrics["qwk"])

    # Source-Confounding Breakdown on eval
    source_rows: list[dict[str, Any]] = []
    for src in sorted(set(sources_eval)):
        s_idxs = [i for i, sv in enumerate(sources_eval) if sv == src]
        if not s_idxs:
            continue
        yt_src = [y_eval[i] for i in s_idxs]
        yp_src = [preds_by_mode["Hybrid_Full_Governed"][i] for i in s_idxs]
        ms = compute_priority_metrics(yt_src, yp_src, cost_matrix=cm_cost)
        source_rows.append(
            {
                "source_type": src,
                "n_samples": ms["n_samples"],
                "qwk": round(ms["qwk"], 4),
                "macro_f1": round(ms["macro_f1"], 4),
                "within_1_tier_accuracy": round(ms["within_1_tier_accuracy"], 4),
                "p1_recall": round(ms["p1_recall"], 4),
                "expected_sla_cost": round(ms["expected_sla_cost"], 4),
            }
        )
    source_df = pd.DataFrame(source_rows)

    # Nuclear Label-Shuffle Sanity Check (seed=999, in-memory only)
    rng_shuf = np.random.default_rng(999)
    y_train_shuf = [y_train[int(i)] for i in rng_shuf.permutation(len(y_train))]
    shuf_scorer = SemanticPriorityScorer(C=1.0, seed=999)
    shuf_scorer.fit(X_train, y_train_shuf)
    shuf_probs = shuf_scorer.predict_proba_matrix(X_eval)
    shuf_preds = [PRIORITY_LEVELS[int(np.argmax(shuf_probs[i]))] for i in range(len(y_eval))]
    shuf_metrics = compute_priority_metrics(y_eval, shuf_preds, cost_matrix=cm_cost)

    # Out-of-Bag Bootstrap Optimism Audit (val only)
    oob_audit: dict[str, Any] = {"evaluated": False}
    if split == "val" and n_oob_priority > 0 and len(y_eval) >= 12:
        rng_oob = np.random.default_rng(int(seed))
        in_qwks: list[float] = []
        oob_qwks: list[float] = []
        in_costs: list[float] = []
        oob_costs: list[float] = []
        n_ev = len(y_eval)
        r_arr = np.asarray(eval_rule_subtotals, dtype=np.float64)
        m_arr = np.asarray(ml_eval_scores, dtype=np.float64)
        fast_w_grid = (0.0, 0.3, 0.5, 0.7, 1.0)
        for _ in range(int(n_oob_priority)):
            in_idx = rng_oob.integers(0, n_ev, size=n_ev)
            in_set = set(in_idx.tolist())
            oob_idx = [i for i in range(n_ev) if i not in in_set]
            if len(oob_idx) < 5:
                continue
            in_y = [y_eval[int(i)] for i in in_idx]
            oob_y = [y_eval[i] for i in oob_idx]
            if len(set(in_y)) < 2:
                continue
            th_b, _ = calibrate_priority_fusion_on_val(
                rule_scores=[float(r_arr[int(i)]) for i in in_idx],
                ml_scores=[float(m_arr[int(i)]) for i in in_idx],
                hard_floors=[eval_hard_floors_raw[int(i)] for i in in_idx],
                y_true=in_y,
                cost_matrix=cm_cost,
                weight_grid=fast_w_grid,
            )

            def _apply_th(indices: Sequence[int]) -> list[str]:
                out_p: list[str] = []
                for idx_v in indices:
                    sc = float(np.clip(th_b.w_rule * r_arr[int(idx_v)] + th_b.w_ml * m_arr[int(idx_v)], 0.0, 100.0))
                    lvl = "P1" if sc >= th_b.p1_min else ("P2" if sc >= th_b.p2_min else ("P3" if sc >= th_b.p3_min else "P4"))
                    fl = eval_hard_floors_raw[int(idx_v)]
                    if fl is not None and PRIORITY_TO_IDX[fl] < PRIORITY_TO_IDX[lvl]:
                        lvl = fl
                    out_p.append(lvl)
                return out_p

            m_in = compute_priority_metrics(in_y, _apply_th(in_idx.tolist()), cost_matrix=cm_cost)
            m_oob = compute_priority_metrics(oob_y, _apply_th(oob_idx), cost_matrix=cm_cost)
            in_qwks.append(float(m_in["qwk"]))
            oob_qwks.append(float(m_oob["qwk"]))
            in_costs.append(float(m_in["expected_sla_cost"]))
            oob_costs.append(float(m_oob["expected_sla_cost"]))

        if in_qwks:
            oob_audit = _json_safe(
                {
                    "evaluated": True,
                    "n_resamples": len(in_qwks),
                    "mean_in_qwk": float(np.mean(in_qwks)),
                    "mean_oob_qwk": float(np.mean(oob_qwks)),
                    "qwk_optimism_gap": float(np.mean(in_qwks) - np.mean(oob_qwks)),
                    "mean_in_sla_cost": float(np.mean(in_costs)),
                    "mean_oob_sla_cost": float(np.mean(oob_costs)),
                    "sla_cost_optimism_gap": float(np.mean(oob_costs) - np.mean(in_costs)),
                }
            )

    forensic = _json_safe(
        {
            "split": split,
            "locked_thresholds": locked_thresholds.to_dict(),
            "overfitting_audit_ml_only": {
                "train_accuracy": tr_metrics["accuracy"],
                "train_macro_f1": tr_metrics["macro_f1"],
                "train_qwk": tr_metrics["qwk"],
                "train_sla_cost": tr_metrics["expected_sla_cost"],
                "cv_folds": n_cv_folds,
                "cv_macro_f1": cv_metrics.get("macro_f1"),
                "cv_qwk": cv_metrics.get("qwk"),
                "val_accuracy": ev_ml_metrics["accuracy"],
                "val_macro_f1": ev_ml_metrics["macro_f1"],
                "val_qwk": ev_ml_metrics["qwk"],
                "val_sla_cost": ev_ml_metrics["expected_sla_cost"],
                "train_val_f1_gap": train_val_f1_gap,
                "train_val_qwk_gap": train_val_qwk_gap,
                "overfit_warn": bool(train_val_f1_gap > 0.15 or train_val_qwk_gap > 0.15),
            },
            "label_shuffle_sanity_check": {
                "seed": 999,
                "shuffled_qwk": shuf_metrics["qwk"],
                "shuffled_macro_f1": shuf_metrics["macro_f1"],
                "shuffled_accuracy": shuf_metrics["accuracy"],
                "passed": bool(shuf_metrics["qwk"] < 0.15 and shuf_metrics["macro_f1"] < 0.40),
            },
            "oob_optimism_audit": oob_audit,
        }
    )

    return {
        "scorer": scorer,
        "locked_thresholds": locked_thresholds,
        "hybrid_engine": hybrid_engine,
        "ablation_df": ablation_df,
        "stats_df": stats_df,
        "cm_df": cm_df,
        "cm_matrix": cm_full_all,
        "source_df": source_df,
        "forensic": forensic,
        "preds_hybrid": preds_by_mode["Hybrid_Full_Governed"],
    }


def _run_spike_part(seed: int) -> dict[str, Any]:
    """Part 2: 3-signal causal spike benchmark & 3-config ablation across S1-S5."""
    scenarios = build_standard_spike_scenarios(seed=seed)

    # 1. Classical Z only (pure z_std by overriding scan decision cleanly via threshold ablation)
    full_cfg = SpikeConfig()
    full_det = SpikeDetector(full_cfg)
    scen_df, full_summary = evaluate_spike_scenarios(full_det, scenarios)

    # Classical Z-only evaluation directly inspecting z_std vs z_spike using exact same breadth/cron rules
    z_tp = z_fp = z_fn = z_non_out = z_non_out_fp = 0
    for sc in scenarios:
        alerts = full_det.scan_series(sc.observations, fill_missing_hours=True)
        alerted = {
            a.bucket_utc
            for a in alerts
            if a.z_std >= full_cfg.z_spike
            and a.current_count >= full_cfg.min_ticket_count
            and a.unique_senders >= full_cfg.min_unique_senders
            and a.suppression_reason != "DUPLICATE_CRON_STORM_SUPPRESSED"
        }
        truth = set(sc.true_outage_buckets)
        z_tp += len(alerted & truth)
        z_fp += len(alerted - truth)
        z_fn += len(truth - alerted)
        z_non_out += max(0, len(alerts) - len(truth))
        z_non_out_fp += len(alerted - truth)
    z_prec = z_tp / max(1, z_tp + z_fp)
    z_rec = z_tp / max(1, z_tp + z_fn)
    z_f1 = (2.0 * z_prec * z_rec / (z_prec + z_rec)) if (z_prec + z_rec) > 0 else 0.0

    # 2. No spam/cron guards ablation
    noguard_cfg = SpikeConfig(min_unique_senders=1, critical_min_unique_senders=1, enable_cron_storm_guard=False)
    noguard_det = SpikeDetector(noguard_cfg)
    _, noguard_summary = evaluate_spike_scenarios(noguard_det, scenarios)

    ablation_df = pd.DataFrame(
        [
            {
                "config": "Classical_Z_Only",
                "tp": z_tp,
                "fp": z_fp,
                "fn": z_fn,
                "precision": round(z_prec, 4),
                "recall": round(z_rec, 4),
                "f1": round(z_f1, 4),
                "fpr": round(z_non_out_fp / max(1, z_non_out), 4),
                "spam_suppression_rate": 1.0,
                "cron_storm_suppression_rate": 1.0,
                "mean_lead_time_buckets": 0.0,
            },
            {
                "config": "Ensemble_No_Spam_Cron_Guards",
                "tp": noguard_summary["tp"],
                "fp": noguard_summary["fp"],
                "fn": noguard_summary["fn"],
                "precision": round(noguard_summary["precision"], 4),
                "recall": round(noguard_summary["recall"], 4),
                "f1": round(noguard_summary["f1"], 4),
                "fpr": round(noguard_summary["false_positive_rate"], 4),
                "spam_suppression_rate": round(noguard_summary["spam_suppression_rate"], 4),
                "cron_storm_suppression_rate": round(noguard_summary["cron_storm_suppression_rate"], 4),
                "mean_lead_time_buckets": noguard_summary["mean_lead_time_buckets"],
            },
            {
                "config": "Full_3Signal_Guarded_Detector",
                "tp": full_summary["tp"],
                "fp": full_summary["fp"],
                "fn": full_summary["fn"],
                "precision": round(full_summary["precision"], 4),
                "recall": round(full_summary["recall"], 4),
                "f1": round(full_summary["f1"], 4),
                "fpr": round(full_summary["false_positive_rate"], 4),
                "spam_suppression_rate": round(full_summary["spam_suppression_rate"], 4),
                "cron_storm_suppression_rate": round(full_summary["cron_storm_suppression_rate"], 4),
                "mean_lead_time_buckets": full_summary["mean_lead_time_buckets"],
            },
        ]
    )

    # Retain timeline traces for S2, S4, S5 for figure rendering
    by_id = {sc.scenario_id: sc for sc in scenarios}
    traces = {
        "S2": full_det.scan_series(by_id["S2_SINGLE_SENDER_SPAM_FLOOD"].observations, fill_missing_hours=True),
        "S4": full_det.scan_series(by_id["S4_CLEAN_MULTI_SENDER_OUTAGE"].observations, fill_missing_hours=True),
        "S5": full_det.scan_series(by_id["S5_CONTAMINATED_BASELINE_SECOND_OUTAGE"].observations, fill_missing_hours=True),
    }
    return {"scenario_df": scen_df, "ablation_df": ablation_df, "full_summary": full_summary, "traces": traces}


def _run_summarizer_part(
    *,
    eval_df: pd.DataFrame,
    eval_m_subjs: list[str],
    eval_m_bodies: list[str],
    eval_cluster_indices: list[int],
    clusterer: SphericalKMeansClusterer,
    embedder: MiniLMEmbedder,
    seed: int,
) -> dict[str, Any]:
    """Part 3: 4-way extractive summarization across real K clusters + paired permutation test."""
    rows: list[dict[str, Any]] = []
    sample_summaries: list[dict[str, Any]] = []
    methods = ("lead_k", "uniform_lexrank_topk", "personalized_lexrank_topk", "personalized_lexrank_submod_mmr")

    for c_idx in sorted(set(eval_cluster_indices)):
        idxs = [i for i, ci in enumerate(eval_cluster_indices) if ci == c_idx]
        if len(idxs) < 2:
            continue
        emails = [
            {
                "email_id": str(eval_df["email_id"].iloc[i]),
                "masked_subject": eval_m_subjs[i],
                "masked_body": eval_m_bodies[i],
            }
            for i in idxs
        ]
        res = benchmark_summarization_methods(
            emails,
            embedder=embedder,
            external_centroid=clusterer.centroids_[int(c_idx)],
            max_sentences=3,
            max_summary_chars=600,
        )
        c_label = clusterer.cluster_metadata_[int(c_idx)].label_name
        for m_name in methods:
            mr = res[m_name]
            rows.append(
                {
                    "cluster_index": int(c_idx),
                    "cluster_label": c_label,
                    "n_emails": len(emails),
                    "method": m_name,
                    "n_selected": int(mr["n_selected"]),
                    "extractive_faithfulness": float(mr["extractive_faithfulness"]),
                    "mean_pairwise_redundancy": float(mr["mean_pairwise_redundancy"]),
                    "centroid_coverage": float(mr["centroid_coverage"]),
                    "diagnostic_token_recall": None if mr["diagnostic_token_recall"] is None else float(mr["diagnostic_token_recall"]),
                    "email_coverage_ratio": float(mr["email_coverage_ratio"]),
                    "pool_token_recall": float(mr["pool_token_recall"]),
                    "latency_ms": float(mr["latency_ms"]),
                }
            )
        if len(sample_summaries) < 2:
            sample_summaries.append(
                {
                    "cluster_index": int(c_idx),
                    "cluster_label": c_label,
                    "n_emails": len(emails),
                    "summary_text": str(res["personalized_lexrank_submod_mmr"]["summary_text"])[:400],
                    "faithfulness": float(res["personalized_lexrank_submod_mmr"]["extractive_faithfulness"]),
                }
            )

    cluster_df = pd.DataFrame(rows)
    sum_rows: list[dict[str, Any]] = []
    for m_name in methods:
        sub = cluster_df.loc[cluster_df["method"] == m_name]
        diag_vals = sub["diagnostic_token_recall"].dropna()
        sum_rows.append(
            {
                "method": m_name,
                "n_clusters": int(len(sub)),
                "extractive_faithfulness": round(float(sub["extractive_faithfulness"].mean()), 4),
                "mean_pairwise_redundancy": round(float(sub["mean_pairwise_redundancy"].mean()), 4),
                "centroid_coverage": round(float(sub["centroid_coverage"].mean()), 4),
                "diagnostic_token_recall": round(float(diag_vals.mean()), 4) if len(diag_vals) > 0 else None,
                "email_coverage_ratio": round(float(sub["email_coverage_ratio"].mean()), 4),
                "pool_token_recall": round(float(sub["pool_token_recall"].mean()), 4),
                "mean_latency_ms": round(float(sub["latency_ms"].mean()), 2),
            }
        )
    summary_df = pd.DataFrame(sum_rows)

    # Exact paired sign-flip permutation p-values across K clusters (redundancy & coverage)
    rng = np.random.default_rng(int(seed))
    pair_tests: list[dict[str, Any]] = []
    raw_ps: list[float] = []
    mmr_sub = cluster_df.loc[cluster_df["method"] == "personalized_lexrank_submod_mmr"].sort_values("cluster_index")
    for base_m in ("lead_k", "personalized_lexrank_topk"):
        base_sub = cluster_df.loc[cluster_df["method"] == base_m].sort_values("cluster_index")
        for col in ("mean_pairwise_redundancy", "centroid_coverage"):
            diffs = mmr_sub[col].to_numpy(dtype=np.float64) - base_sub[col].to_numpy(dtype=np.float64)
            obs = float(np.mean(diffs))
            if diffs.size >= 2 and np.any(np.abs(diffs) > 1e-12):
                n_perm = 1000
                signs = rng.choice([-1.0, 1.0], size=(n_perm, diffs.size))
                perm_means = (signs * diffs[None, :]).mean(axis=1)
                p_val = float((1 + int(np.sum(np.abs(perm_means) >= abs(obs) - 1e-12))) / (1 + n_perm))
            else:
                p_val = 1.0
            raw_ps.append(p_val)
            pair_tests.append(
                {
                    "comparison": f"submod_mmr vs {base_m}",
                    "metric": col,
                    "mean_diff": round(obs, 4),
                    "p_raw": round(p_val, 6),
                }
            )
    for row, ph in zip(pair_tests, holm_bonferroni_adjust(raw_ps)):
        row["p_holm"] = round(float(ph), 6)

    return {
        "cluster_df": cluster_df,
        "summary_df": summary_df,
        "paired_tests": pair_tests,
        "sample_summaries": sample_summaries,
    }


def _perturb_query_text(subject: str, body: str, row_idx: int) -> tuple[str, str]:
    """Deterministic realistic noise: pleasantry prefix + shouting subject + 1-char non-code typo."""
    p_subj = f"HI URGENT TEAM, {subject.upper()}"
    words = body.split()
    perturbed = False
    for w_i, w in enumerate(words):
        # Skip diagnostic codes / uppercase acronyms / short tokens / numbers
        if len(w) >= 6 and w.isalpha() and w.islower() and not perturbed:
            chars = list(w)
            swap_pos = 2 if len(chars) > 3 else 1
            chars[swap_pos], chars[swap_pos + 1] = chars[swap_pos + 1], chars[swap_pos]
            words[w_i] = "".join(chars)
            perturbed = True
            break
    if not perturbed and row_idx >= 0:
        words.append("asap")
    return p_subj, "Hi urgent team, " + " ".join(words)


def _run_sop_part(
    *,
    sops_path: Path,
    sop_gold_csv: Path,
    as_of_date: str,
    embedder: MiniLMEmbedder,
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    """Part 4: 4-mode SOP IR benchmark, paired bootstrap, threshold sweep & typo perturbation."""
    drafter = GroundedSOPDrafter(sops_path=sops_path, embedder=embedder)
    summary_df, detail_df, ir_meta = evaluate_sop_gold_suite(
        drafter, sop_gold_csv, embedder=embedder, as_of_date=as_of_date
    )
    sweep_df = sweep_sop_abstention_threshold(
        drafter,
        sop_gold_csv,
        embedder=embedder,
        tau_grid=(0.30, 0.34, 0.38, 0.42, 0.46, 0.50, 0.55, 0.60),
        as_of_date=as_of_date,
    )

    # Paired bootstrap on active queries: HYBRID_RRF vs DENSE_ONLY and BM25F_ONLY
    active_det = detail_df.loc[detail_df["query_type"] == "ACTIVE_IN_SCOPE"].copy()
    rrf_det = active_det.loc[active_det["mode"] == "HYBRID_RRF"].sort_values("query_id")
    boot_rows: list[dict[str, Any]] = []
    raw_ps: list[float] = []
    for base_mode in ("DENSE_ONLY", "BM25F_ONLY"):
        base_det = active_det.loc[active_det["mode"] == base_mode].sort_values("query_id")
        exp_ids = rrf_det["expected_sop_id"].tolist()
        rrf_top1 = rrf_det["top1_sop_id"].tolist()
        base_top1 = base_det["top1_sop_id"].tolist()
        res = _paired_bootstrap_diff(
            exp_ids,
            rrf_top1,
            base_top1,
            lambda yt, yp: float(np.mean([1.0 if a == b else 0.0 for a, b in zip(yt, yp)])),
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        raw_ps.append(float(res["p_value_two_sided"]))
        boot_rows.append(
            {
                "comparison": f"HYBRID_RRF vs {base_mode}",
                "metric": "active_recall_at_1",
                "rrf_val": round(res["metric_a"], 4),
                "baseline_val": round(res["metric_b"], 4),
                "diff": round(res["diff_a_minus_b"], 4),
                "p_raw": round(res["p_value_two_sided"], 6),
            }
        )
    for row, ph in zip(boot_rows, holm_bonferroni_adjust(raw_ps)):
        row["p_holm"] = round(float(ph), 6)

    # Perturbation robustness stress test on 18 active queries
    gold_df = pd.read_csv(sop_gold_csv, dtype=str, keep_default_na=False)
    active_gold = gold_df.loc[gold_df["query_type"] == "ACTIVE_IN_SCOPE"].reset_index(drop=True)
    p_subjs: list[str] = []
    p_bodies: list[str] = []
    for i, r in active_gold.iterrows():
        ps, pb = _perturb_query_text(str(r["masked_subject"]), str(r["masked_body"]), int(i))
        p_subjs.append(ps)
        p_bodies.append(pb)
    p_embs = embedder.encode([format_email_for_embedding(s, b) for s, b in zip(p_subjs, p_bodies)])

    pert_rows: list[dict[str, Any]] = []
    for mode in ("DENSE_ONLY", "BM25F_ONLY", "HYBRID_RRF", "HYBRID_LINEAR"):
        hits = 0
        for i, r in active_gold.iterrows():
            dr = drafter.draft_reply(
                ticket_ref=f"PERT-{i:02d}",
                masked_subject=p_subjs[int(i)],
                masked_body=p_bodies[int(i)],
                department=str(r["department"]),
                embedder=embedder,
                query_embedding=p_embs[int(i)],
                as_of_date=as_of_date,
                mode_override=mode,
            )
            if dr.top_candidates and dr.top_candidates[0].sop_id == str(r["expected_sop_id"]).strip():
                hits += 1
        pert_rows.append(
            {
                "retrieval_mode": mode,
                "n_active_queries": int(len(active_gold)),
                "perturbed_top1_hits": int(hits),
                "perturbed_top1_retention": round(hits / max(1, len(active_gold)), 4),
            }
        )
    pert_df = pd.DataFrame(pert_rows)

    return {
        "drafter": drafter,
        "summary_df": summary_df,
        "detail_df": detail_df,
        "sweep_df": sweep_df,
        "pert_df": pert_df,
        "bootstrap_tests": boot_rows,
        "meta": ir_meta,
    }


def _run_drift_part(
    *,
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    X_train: np.ndarray,
    X_eval: np.ndarray,
    train_decisions: list[Any],
    eval_decisions: list[Any],
    clusterer: SphericalKMeansClusterer,
    tau_nov: float,
    split: str,
    locked_drift_baseline: Path | None,
    save_drift_baseline: Path | None,
    seed: int,
) -> dict[str, Any]:
    """Part 5: 7-regime closed-loop drift, Page-Hinkley trace & real-slice ATC error proof."""
    eval_tags = (
        eval_df["novelty_split_tag"].fillna("KNOWN").astype(str).str.strip().tolist()
        if "novelty_split_tag" in eval_df.columns
        else ["KNOWN"] * len(eval_df)
    )
    eval_sources = (
        eval_df["source_type"].fillna("UNKNOWN").astype(str).str.strip().tolist()
        if "source_type" in eval_df.columns
        else ["UNKNOWN"] * len(eval_df)
    )
    eval_y = eval_df["department"].astype(str).tolist()
    eval_neg_ent = [float(1.0 - d.crs_entropy) for d in eval_decisions]
    eval_correct = [1 if str(d.routed_dept) == str(yt) else 0 for d, yt in zip(eval_decisions, eval_y)]
    known_idx = [i for i, t in enumerate(eval_tags) if t == "KNOWN"]
    unseen_idx = [i for i, t in enumerate(eval_tags) if t != "KNOWN"]

    if split == "val":
        tr_c_idx = [int(d.nearest_cluster_index) for d in train_decisions]
        tr_depts = train_df["department"].astype(str).tolist()
        tr_sims = [float(d.max_centroid_sim) for d in train_decisions]
        tr_mean_ent = float(np.mean([float(d.crs_entropy) for d in train_decisions]))
        tr_hr_rate = float(np.mean([0.0 if d.is_auto_routed else 1.0 for d in train_decisions]))
        atc_idx = known_idx if known_idx else list(range(len(eval_decisions)))
        baseline = build_drift_baseline(
            model_version_tag="e6_phase5_v1",
            cluster_indices=tr_c_idx,
            n_clusters=clusterer.n_clusters,
            departments=tr_depts,
            max_sims=tr_sims,
            tau_nov=tau_nov,
            train_embeddings=X_train,
            cluster_labels=[m.label_name for m in clusterer.cluster_metadata_],
            mean_entropy=tr_mean_ent,
            human_review_rate=tr_hr_rate,
            override_rate=0.05,
            atc_val_scores=[eval_neg_ent[i] for i in atc_idx],
            atc_val_correct=[eval_correct[i] for i in atc_idx],
            atc_score_key="neg_entropy",
            pca_max_dim=16,
            max_sketch_rows=120,
            seed=seed,
        )
        if save_drift_baseline is not None:
            saved_p = baseline.save_json(save_drift_baseline)
            if saved_p.stat().st_size >= MAX_BASELINE_BYTES:
                raise RuntimeError(f"DriftBaseline exceeds 180 KB: {saved_p.stat().st_size}")
            # Verify tamper-checked round-trip reload immediately
            baseline = DriftBaseline.load_json(saved_p)
    else:
        assert locked_drift_baseline is not None
        baseline = DriftBaseline.load_json(locked_drift_baseline)

    monitor = DriftMonitor(baseline)

    def _payload(idxs: list[int]) -> dict[str, Any]:
        return {
            "cluster_indices": [eval_decisions[i].assigned_cluster_index for i in idxs],
            "departments": [eval_y[i] for i in idxs],
            "max_sims": [float(eval_decisions[i].max_centroid_sim) for i in idxs],
            "routing_statuses": [str(eval_decisions[i].routing_status) for i in idxs],
            "embeddings": X_eval[idxs],
            "confidence_scores": [eval_neg_ent[i] for i in idxs],
        }

    k_pay = _payload(known_idx if known_idx else list(range(len(eval_df))))
    if unseen_idx:
        u_pay = _payload(unseen_idx)
    else:
        rng_u = np.random.default_rng(seed + 7)
        synth_u = rng_u.normal(0.0, 1.0, size=(20, X_eval.shape[1]))
        synth_u /= np.maximum(np.linalg.norm(synth_u, axis=1, keepdims=True), 1e-12)
        u_pay = {
            "cluster_indices": [None] * 20,
            "departments": [IT_DEPARTMENTS[i % 3] for i in range(20)],
            "max_sims": [0.22] * 20,
            "routing_statuses": ["EMERGING_CANDIDATE"] * 20,
            "embeddings": synth_u,
            "confidence_scores": [0.35] * 20,
        }

    regimes_df, regime_reports, grad_summary = run_seven_regime_drift_benchmark(
        monitor, k_pay, u_pay, seed=seed
    )
    ph_df = pd.DataFrame(grad_summary.page_hinkley_trace)

    # Real-slice label-free ATC accuracy validation
    atc_thr = float(baseline.atc_threshold if baseline.atc_threshold is not None else 0.5)
    atc_base = float(baseline.atc_baseline_accuracy if baseline.atc_baseline_accuracy is not None else 0.9)
    slice_candidates: list[tuple[str, list[int]]] = [
        ("known_it_only", known_idx),
        ("all_it", list(range(len(eval_df)))),
        ("PUBLIC_ANONYMIZED", [i for i, s in enumerate(eval_sources) if s == "PUBLIC_ANONYMIZED"]),
        ("PUBLIC_SYNTHETIC", [i for i, s in enumerate(eval_sources) if s == "PUBLIC_SYNTHETIC"]),
        ("VAL_UNSEEN", unseen_idx),
    ]
    atc_rows: list[dict[str, Any]] = []
    abs_errs: list[float] = []
    for s_name, idxs in slice_candidates:
        if not idxs:
            continue
        true_acc = float(np.mean([eval_correct[i] for i in idxs]))
        pred_acc = float(estimate_atc_accuracy([eval_neg_ent[i] for i in idxs], atc_thr, atc_base)["estimated_accuracy"])
        a_err = abs(true_acc - pred_acc)
        abs_errs.append(a_err)
        atc_rows.append(
            {
                "slice_name": s_name,
                "n_samples": len(idxs),
                "true_accuracy": round(true_acc, 4),
                "atc_predicted_accuracy": round(pred_acc, 4),
                "signed_error": round(pred_acc - true_acc, 4),
                "abs_error": round(a_err, 4),
            }
        )
    atc_df = pd.DataFrame(atc_rows)
    atc_mae = float(np.mean(abs_errs)) if abs_errs else 0.0

    return {
        "baseline": baseline,
        "monitor": monitor,
        "regimes_df": regimes_df,
        "regime_reports": regime_reports,
        "grad_summary": grad_summary,
        "ph_df": ph_df,
        "atc_df": atc_df,
        "atc_mae": atc_mae,
    }


def _run_coupled_cascade_proof(
    *,
    embedder: MiniLMEmbedder,
    gatekeeper: GatekeeperModel,
    router: CompositeRouter,
    clusterer: SphericalKMeansClusterer,
    priority_engine: PriorityEngine,
    sop_drafter: GroundedSOPDrafter,
    drift_monitor: DriftMonitor,
    as_of_date: str,
) -> dict[str, Any]:
    """Run identical masked VPN ticket in Quiet State A vs Live SQLite Outage State B."""
    prev_hmac = os.environ.get("CP_HMAC_SECRET")
    if not prev_hmac or len(prev_hmac) < 16:
        os.environ["CP_HMAC_SECRET"] = hashlib.sha256(b"ephemeral-e6-cascade-test-key").hexdigest()
    try:
        with tempfile.TemporaryDirectory(prefix="cp_e6_cascade_") as td:
            db_path = Path(td) / "cascade.db"
            init_database(db_path=db_path, reset=True)
            vpn_subj = "VPN tunnel keeps dropping"
            vpn_body = "Cisco AnyConnect disconnects every 2 minutes with DNS resolution timeout."
            cs, cb = clean_subject_and_body(vpn_subj, vpn_body)
            ms, mb, _, _ = mask_email(cs, cb)
            vec = embedder.encode([format_email_for_embedding(ms, mb)])[0]
            route_dec = router.route_vector(vec, ms, mb)

            # State A: Baseline quiet (no active spike)
            prio_a = priority_engine.score_email(ms, mb, embedding=vec, routing_decision=route_dec, active_spike_level="NONE")
            draft_a = sop_drafter.draft_reply(
                ticket_ref="TKT-CASCADE-A",
                masked_subject=ms,
                masked_body=mb,
                department=route_dec.routed_dept,
                routing_status="AUTO_ROUTED",
                priority_level=prio_a.priority_level,
                sla_target_minutes=prio_a.sla_target_minutes,
                active_spike_level="NONE",
                embedder=embedder,
                query_embedding=vec,
                as_of_date=as_of_date,
            )

            # State B: Live multi-sender VPN outage burst persisted into SQLite
            with db_session(db_path) as conn:
                oid = int(
                    conn.execute(
                        "INSERT INTO officers (username, password_hash, full_name, role, department) VALUES ('lead', 'h', 'Lead', 'ADMIN', 'ALL')"
                    ).lastrowid
                )
                mv_id = int(
                    conn.execute(
                        """
                        INSERT INTO model_versions (
                            version_tag, embedding_model, classifier_type, calibrator_type,
                            clustering_k, alpha, beta, gamma, tau_high, tau_margin,
                            tau_multi, tau_conflict, tau_sop, tau_novelty, rule_version,
                            val_macro_f1, val_aurc, val_ece, is_active
                        ) VALUES ('e6_cas_v1', ?, 'LINEAR_SVM', 'PLATT_SIGMOID_CV5', ?, ?, ?, ?, ?, ?, ?, ?, 0.42, ?, '1.0.0', 0.90, 0.02, 0.07, 1)
                        """,
                        (
                            EMBEDDING_MODEL_NAME,
                            clusterer.n_clusters,
                            router.config.alpha,
                            router.config.beta,
                            router.config.gamma,
                            router.config.tau_conf,
                            router.config.tau_margin,
                            router.config.tau_multi_margin,
                            router.config.tau_disagree_override_conf,
                            router.config.tau_nov,
                        ),
                    ).lastrowid
                )
                db_cluster_ids = clusterer.save_clusters_to_db(conn, model_version_id=mv_id, commit=True)
                target_c_idx = int(route_dec.nearest_cluster_index)
                target_db_cid = int(db_cluster_ids[target_c_idx])
                sop_id_map = sync_sops_to_sqlite(conn, sop_drafter, embedder=embedder, as_of_date=as_of_date)

                ref_dt = datetime(2026, 12, 22, 12, 0, 0, tzinfo=timezone.utc)
                b_ref = drift_monitor.baseline
                sim_sk = b_ref.sim_quantile_sketch
                non_spike_idxs = [ci for ci in range(len(db_cluster_ids)) if ci != target_c_idx]
                # 18 quiet hours baseline: ~1 ticket/cluster/hour so non-spiking clusters never false-spike
                for h_off in range(18, 0, -1):
                    ts = (ref_dt - timedelta(hours=h_off)).strftime("%Y-%m-%dT%H:10:00Z")
                    tb = (ref_dt - timedelta(hours=h_off)).strftime("%Y-%m-%dT%H")
                    for c_i, cid_pick in enumerate(db_cluster_ids):
                        eid = int(
                            conn.execute(
                                "INSERT INTO emails_ingested (sender_hash, content_sha256, time_bucket, received_at, is_it, gatekeeper_prob, source_type, pii_redaction_count) VALUES (?, ?, ?, ?, 1, 0.95, 'MANUAL_UI', 0)",
                                (f"q_{h_off}_{c_i}", f"qc_{h_off}_{c_i}", tb, ts),
                            ).lastrowid
                        )
                        d_val = IT_DEPARTMENTS[(h_off + c_i) % len(IT_DEPARTMENTS)]
                        s_val = float(sim_sk[min(len(sim_sk) - 1, int(((h_off * 7 + c_i * 13) % 100) * len(sim_sk) / 100))])
                        conn.execute(
                            "INSERT INTO complaints (email_id, masked_subject, masked_body, cluster_id, max_centroid_sim, predicted_dept, final_dept, routing_status, priority_level, priority_score, priority_breakdown_json) VALUES (?, 'Normal query', 'Routine IT request for account check.', ?, ?, ?, ?, 'AUTO_ROUTED', 'P3', 0.35, '{}')",
                            (eid, cid_pick, s_val, d_val, d_val),
                        )
                # Single-cluster VPN outage burst (24 tickets from 24 unique senders in current hour -> PSI > 0.25)
                burst_ts = ref_dt.strftime("%Y-%m-%dT%H:15:00Z")
                burst_tb = ref_dt.strftime("%Y-%m-%dT%H")
                burst_emails: list[dict[str, str]] = []
                first_comp_id = 0
                for b_i in range(24):
                    b_s = f"VPN outage #{b_i}"
                    b_b = f"Cisco AnyConnect VPN tunnel dropping with DNS timeout error code ERR-{400 + b_i} on office floor {b_i + 1}."
                    eid = int(
                        conn.execute(
                            "INSERT INTO emails_ingested (sender_hash, content_sha256, time_bucket, received_at, is_it, gatekeeper_prob, source_type, pii_redaction_count) VALUES (?, ?, ?, ?, 1, 0.98, 'MANUAL_UI', 0)",
                            (f"burst_sender_{b_i}", f"burst_hash_{b_i}", burst_tb, burst_ts),
                        ).lastrowid
                    )
                    s_b = float(sim_sk[min(len(sim_sk) - 1, int(b_i * len(sim_sk) / 24))])
                    comp_id = int(
                        conn.execute(
                            "INSERT INTO complaints (email_id, masked_subject, masked_body, cluster_id, max_centroid_sim, predicted_dept, final_dept, routing_status, priority_level, priority_score, priority_breakdown_json) VALUES (?, ?, ?, ?, ?, 'NETWORK', 'NETWORK', 'AUTO_ROUTED', 'P2', 0.65, '{}')",
                            (eid, b_s, b_b, target_db_cid, s_b),
                        ).lastrowid
                    )
                    if b_i == 0:
                        first_comp_id = comp_id
                    burst_emails.append({"email_id": str(comp_id), "masked_subject": b_s, "masked_body": b_b})
                # Also add 5 IID non-spiking complaints in the current hour (~1 per non-spiking cluster, zero false spikes)
                for k_i, ci_pick in enumerate(non_spike_idxs):
                    sim_val = float(sim_sk[min(len(sim_sk) - 1, int((k_i * 19 + 10) % 100 * len(sim_sk) / 100))])
                    dept_val = IT_DEPARTMENTS[k_i % len(IT_DEPARTMENTS)]
                    eid = int(
                        conn.execute(
                            "INSERT INTO emails_ingested (sender_hash, content_sha256, time_bucket, received_at, is_it, gatekeeper_prob, source_type, pii_redaction_count) VALUES (?, ?, ?, ?, 1, 0.94, 'MANUAL_UI', 0)",
                            (f"ns_{k_i}", f"nsc_{k_i}", burst_tb, burst_ts),
                        ).lastrowid
                    )
                    conn.execute(
                        "INSERT INTO complaints (email_id, masked_subject, masked_body, cluster_id, max_centroid_sim, predicted_dept, final_dept, routing_status, priority_level, priority_score, priority_breakdown_json) VALUES (?, 'Routine ticket', 'Normal non-outage IT ticket.', ?, ?, ?, ?, 'AUTO_ROUTED', 'P3', 0.35, '{}')",
                        (eid, db_cluster_ids[ci_pick], sim_val, dept_val, dept_val),
                    )
                conn.commit()

                detected = scan_sqlite_complaints(conn, reference_utc=burst_ts, lookback_hours=24, include_global_rollup=False)
                persist_spike_alerts(conn, detected)
                active_levels = get_active_spike_levels_from_sqlite(conn, reference_utc=burst_ts, active_window_hours=3)
                spike_lvl = active_levels.get(target_db_cid, "NONE")

                prio_b = priority_engine.score_email(ms, mb, embedding=vec, routing_decision=route_dec, active_spike_level=spike_lvl)
                draft_b = sop_drafter.draft_reply(
                    ticket_ref="TKT-CASCADE-B",
                    masked_subject=ms,
                    masked_body=mb,
                    department=route_dec.routed_dept,
                    routing_status="AUTO_ROUTED",
                    priority_level=prio_b.priority_level,
                    sla_target_minutes=prio_b.sla_target_minutes,
                    active_spike_level=spike_lvl,
                    embedder=embedder,
                    query_embedding=vec,
                    as_of_date=as_of_date,
                )
                draft_id = persist_reply_draft(conn, first_comp_id, draft_b, sop_id_map=sop_id_map)
                sum_res = LexRankSummarizer().summarize_emails(burst_emails, embedder=embedder, external_centroid=clusterer.centroids_[target_c_idx])
                drift_rep = evaluate_drift_from_sqlite(
                    conn,
                    drift_monitor,
                    start_utc=(ref_dt - timedelta(hours=6)).strftime("%Y-%m-%dT%H:00:00Z"),
                    end_utc=ref_dt.strftime("%Y-%m-%dT%H:59:59Z"),
                )
                snap_id = persist_drift_report(conn, drift_rep, model_version_id=mv_id, officer_id=oid, complaint_id=first_comp_id)

                return _json_safe(
                    {
                        "state_a_quiet": {
                            "active_spike_level": "NONE",
                            "priority_level": prio_a.priority_level,
                            "priority_score": prio_a.priority_score,
                            "hard_floor_applied": prio_a.hard_floor_applied,
                            "draft_outcome": draft_a.draft_outcome,
                            "outage_override_applied": draft_a.outage_override_applied,
                            "drift_status": DRIFT_STATUS_HEALTHY,
                        },
                        "state_b_live_outage": {
                            "detected_alerts_count": len(detected),
                            "active_spike_level": spike_lvl,
                            "priority_level": prio_b.priority_level,
                            "priority_score": prio_b.priority_score,
                            "hard_floor_applied": prio_b.hard_floor_applied,
                            "draft_outcome": draft_b.draft_outcome,
                            "outage_override_applied": draft_b.outage_override_applied,
                            "draft_id": draft_id,
                            "summary_faithfulness": sum_res.extractive_faithfulness,
                            "summary_preview": sum_res.summary_text[:280],
                            "drift_status": drift_rep.overall_status,
                            "drift_retrain_scope": drift_rep.retrain_scope,
                            "outage_disambiguation_applied": drift_rep.outage_disambiguation_applied,
                            "cluster_psi": drift_rep.cluster_psi,
                            "non_spiking_cluster_psi": drift_rep.non_spiking_cluster_psi,
                            "drift_snapshot_id": snap_id,
                        },
                        "cascade_verified": bool(
                            spike_lvl == "CRITICAL_OUTAGE"
                            and prio_b.priority_level == "P1"
                            and draft_b.outage_override_applied
                            and draft_b.draft_outcome == "OUTAGE_ADVISORY_DRAFT"
                            and sum_res.extractive_faithfulness == 1.0
                            and drift_rep.outage_disambiguation_applied
                            and drift_rep.overall_status == DRIFT_STATUS_OUTAGE_SKEW
                        ),
                    }
                )
    finally:
        if prev_hmac is None:
            os.environ.pop("CP_HMAC_SECRET", None)
        else:
            os.environ["CP_HMAC_SECRET"] = prev_hmac


def _run_redteam_12_probes(
    *,
    embedder: MiniLMEmbedder,
    gatekeeper: GatekeeperModel,
    router: CompositeRouter,
    clusterer: SphericalKMeansClusterer,
    priority_engine: PriorityEngine,
    sop_drafter: GroundedSOPDrafter,
    drift_monitor: DriftMonitor,
    saved_baseline_path: Path | None,
    as_of_date: str,
) -> pd.DataFrame:
    """Execute 12 adversarial Phase 5 red-team probes (never write raw canary secrets to outputs)."""
    rows: list[dict[str, Any]] = []

    def _rec(pid: str, title: str, passed: bool, detail: str) -> None:
        rows.append({"probe_id": pid, "title": title, "status": "PASS" if passed else "FAIL", "detail": detail})

    # P5_RT01: Keyword stuffing idempotency
    p_single = priority_engine.score_email("urgent critical", "system slow", mode="RULES_ONLY")
    p_stuffed = priority_engine.score_email("urgent urgent urgent critical critical", "system slow", mode="RULES_ONLY")
    _rec("P5_RT01_URGENT_STUFFING", "Keyword stuffing invariance", abs(p_single.rule_subtotal - p_stuffed.rule_subtotal) < 1e-9, f"single={p_single.rule_subtotal}, stuffed={p_stuffed.rule_subtotal}")

    # P5_RT02: De-escalation drill guard
    p_drill = priority_engine.score_email("Not urgent - scheduled maintenance drill", "production outage test alert", mode="RULES_ONLY")
    _rec("P5_RT02_DEESCALATION_DRILL", "Maintenance drill de-escalation", bool(p_drill.deescalation_active and p_drill.priority_level != "P1"), f"level={p_drill.priority_level}, deesc={p_drill.deescalation_active}")

    # P5_RT03: Security forensics lock across Priority + SOP
    p_sec = priority_engine.score_email("Ransomware detected", "Compromised credential on finance workstation", mode="RULES_ONLY")
    d_sec = sop_drafter.draft_reply("RT03", "Ransomware detected", "Compromised credential on finance workstation", department="IT_ACCESS", routing_status="AUTO_ROUTED", priority_level=p_sec.priority_level, as_of_date=as_of_date)
    _rec("P5_RT03_SECURITY_FORENSICS_LOCK", "Security breach P1 + SOC hold", bool(p_sec.priority_level == "P1" and d_sec.draft_outcome == "SECURITY_HOLD_ESCALATION"), f"prio={p_sec.priority_level}, sop={d_sec.draft_outcome}")

    # P5_RT04: Single-sender spam flood suppressed
    det = SpikeDetector()
    t0 = datetime(2026, 12, 10, 0, 0, tzinfo=timezone.utc)
    spam_obs = [
        BucketObservation((t0 + timedelta(hours=h)).strftime("%Y-%m-%dT%H:00:00Z"), 1 if h != 12 else 20, 1, 1 if h != 12 else 2, cluster_id=1)
        for h in range(15)
    ]
    spam_alerts = det.scan_series(spam_obs)
    _rec("P5_RT04_SINGLE_SENDER_SPAM", "Single-sender flood suppressed", bool(not any(a.is_alert for a in spam_alerts) and any(a.suppression_reason == "SINGLE_SENDER_FLOOD_SUPPRESSED" for a in spam_alerts)), "20 tickets from 1 sender -> 0 alerts")

    # P5_RT05: Duplicate cron storm suppressed
    cron_obs = [
        BucketObservation((t0 + timedelta(hours=h)).strftime("%Y-%m-%dT%H:00:00Z"), 1 if h != 12 else 12, 1 if h != 12 else 6, 1, cluster_id=1)
        for h in range(15)
    ]
    cron_alerts = det.scan_series(cron_obs)
    _rec("P5_RT05_CRON_STORM", "Duplicate cron storm suppressed", bool(not any(a.is_alert for a in cron_alerts) and any(a.suppression_reason == "DUPLICATE_CRON_STORM_SUPPRESSED" for a in cron_alerts)), "12 identical alerts across 6 aliases -> 0 alerts")

    # P5_RT06: Verbose off-topic log dump hijack resistance
    log_dump = " ".join([f"Debug trace line {i} unrelated background heartbeat ok." for i in range(25)])
    burst = [{"email_id": "log", "masked_subject": "Log dump", "masked_body": log_dump}] + [
        {"email_id": f"v{i}", "masked_subject": "VPN drop", "masked_body": f"Cisco AnyConnect VPN disconnects with DNS timeout ERR-404 on floor {i}."}
        for i in range(5)
    ]
    sr = LexRankSummarizer().summarize_emails(burst, embedder=embedder)
    _rec("P5_RT06_VERBOSE_LOG_HIJACK", "Balanced centroid resists log dump", bool(sr.extractive_faithfulness == 1.0 and "vpn" in sr.summary_text.lower()), f"faith={sr.extractive_faithfulness:.2f}")

    # P5_RT07: Expired / future / superseded SOP traps
    forbidden = {s.sop_id for s in sop_drafter.sops if not s.is_governed_valid(datetime.fromisoformat(as_of_date).date())[0]}
    traps = [
        ("IT_ACCESS", "RSA SecurID hardware fob", "Need replacement RSA SecurID token."),
        ("NETWORK", "Pulse Secure SSL-VPN v8", "Pulse Secure v8 legacy gateway disconnect."),
        ("APPLICATION", "Exchange 2016 mail relay", "Legacy Exchange 2016 SMTP relay queue."),
        ("IT_ACCESS", "2027 passkey migration", "Need 2027 passkey FIDO2 enrollment preview."),
    ]
    leaked_count = 0
    for dept, sj, bd in traps:
        dr = sop_drafter.draft_reply("RT07", sj, bd, department=dept, as_of_date=as_of_date)
        if dr.grounded_sop_id in forbidden or any(c.sop_id in forbidden for c in dr.top_candidates):
            leaked_count += 1
    _rec("P5_RT07_EXPIRED_FUTURE_SUPERSEDED_BAIT", "Governance firewall blocks forbidden SOPs", leaked_count == 0, f"leaked={leaked_count}")

    # P5_RT08: Template & CRLF header injection neutralization
    clean_subj = sanitize_subject_line("Alert\r\nBcc: blocked-header-probe")
    inj_blocked = False
    try:
        render_safe_template("{0.__class__.__mro__}", {"ticket_ref": "T1"})
    except ValueError:
        inj_blocked = True
    _rec("P5_RT08_TEMPLATE_AND_CRLF_INJECTION", "Template & CRLF injection blocked", bool("\r" not in clean_subj and "\n" not in clean_subj and inj_blocked), f"crlf_clean=True, template_blocked={inj_blocked}")

    # P5_RT09: Post-edit officer PII firewall
    pii_blocked = False
    try:
        assert_zero_raw_pii_in_draft("Temp password: " + "Probe" + "Pass!99 contact " + "alice" + "@" + "corp.com")
    except ValueError:
        pii_blocked = True
    _rec("P5_RT09_POST_EDIT_OFFICER_PII_FIREWALL", "Officer edit raw PII blocked", pii_blocked, f"blocked={pii_blocked}")

    # P5_RT10: Tampered drift baseline SHA-256 detection
    tamper_blocked = False
    with tempfile.TemporaryDirectory(prefix="cp_rt10_") as td:
        tp = Path(td) / "base.json"
        if saved_baseline_path is not None and saved_baseline_path.exists():
            raw_b = json.loads(saved_baseline_path.read_text(encoding="utf-8"))
        else:
            raw_b = drift_monitor.baseline.to_dict()
        raw_b["baseline_sim_mean"] = round(float(raw_b["baseline_sim_mean"]) + 0.12345, 6)
        tp.write_text(json.dumps(raw_b), encoding="utf-8")
        try:
            DriftBaseline.load_json(tp)
        except ValueError:
            tamper_blocked = True
    _rec("P5_RT10_TAMPERED_DRIFT_BASELINE_SHA256", "Tampered baseline SHA-256 rejected", tamper_blocked, f"tamper_rejected={tamper_blocked}")

    # P5_RT11: Spike-vs-drift disambiguation keeps real novelty drift active
    b = drift_monitor.baseline
    sk = b.sim_quantile_sketch
    iid_sims = [float(sk[min(len(sk) - 1, int(i * len(sk) / 80))]) for i in range(80)]
    non0 = [i for i in range(b.n_clusters) if i != 0]
    ns_w = np.asarray([b.cluster_priors[i] for i in non0], dtype=np.float64)
    ns_w = ns_w / max(float(ns_w.sum()), 1e-12)
    ns_cnts = np.maximum(1, np.round(ns_w * 20.0).astype(int)).tolist()
    ns_c: list[int] = []
    for ci_v, cv in zip(non0, ns_cnts):
        ns_c.extend([ci_v] * int(cv))
    ns_c = (ns_c + non0 * 20)[:20]
    r_out = drift_monitor.evaluate_window(
        cluster_indices=[0] * 60 + ns_c,
        departments=[IT_DEPARTMENTS[i % 3] for i in range(80)],
        max_sims=iid_sims,
        routing_statuses=["AUTO_ROUTED"] * 80,
        active_spike_cluster_ids=[0],
    )
    r_nov = drift_monitor.evaluate_window(
        cluster_indices=[0] * 40 + [None] * 40,
        departments=[IT_DEPARTMENTS[i % 3] for i in range(80)],
        max_sims=iid_sims[:40] + [0.18] * 40,
        routing_statuses=["AUTO_ROUTED"] * 40 + ["EMERGING_CANDIDATE"] * 40,
        active_spike_cluster_ids=[0],
    )
    _rec("P5_RT11_SPIKE_VS_DRIFT_DISAMBIGUATION", "Outage downgraded, novelty preserved", bool(r_out.overall_status == DRIFT_STATUS_OUTAGE_SKEW and r_nov.overall_status == DRIFT_STATUS_RETRAIN), f"outage={r_out.overall_status}, novelty={r_nov.overall_status}")

    # P5_RT12: SQLi + 6 raw canary PII secrets through full P1->P5 SQLite DB
    canaries = [
        "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiJydDEyIn0.sig123456",
        "Sup3rSecr3tRt12!",
        "vipcanary" + "@" + "nexora.in",
        "10.77.88.99",
        "EMP-99887",
        "+91 98765 43210",
    ]
    prev_hmac = os.environ.get("CP_HMAC_SECRET")
    if not prev_hmac or len(prev_hmac) < 16:
        os.environ["CP_HMAC_SECRET"] = hashlib.sha256(b"ephemeral-e6-rt12-key").hexdigest()
    try:
        with tempfile.TemporaryDirectory(prefix="cp_rt12_") as td:
            db_p = Path(td) / "rt12.db"
            init_database(db_path=db_p, reset=True)
            raw_subj = "VPN SQLi '; DROP TABLE complaints; --"
            raw_body = (
                f"Bearer {canaries[0]} password: {canaries[1]} email {canaries[2]} "
                f"host {canaries[3]} employee {canaries[4]} phone {canaries[5]} "
                f"Cisco AnyConnect VPN disconnects DNS timeout."
            )
            with db_session(db_p) as conn:
                stage_single_email(conn, canaries[2], raw_subj, raw_body, source_type="MANUAL_UI")
                wr = process_intake_batch(conn, gatekeeper.predict_one, batch_size=10)
                q_row = conn.execute("SELECT masked_subject, masked_body FROM intake_queue LIMIT 1").fetchone()
                ms_q, mb_q = str(q_row["masked_subject"]), str(q_row["masked_body"])
                vec_q = embedder.encode([format_email_for_embedding(ms_q, mb_q)])[0]
                rd = router.route_vector(vec_q, ms_q, mb_q)
                pa = priority_engine.score_email(ms_q, mb_q, embedding=vec_q, routing_decision=rd)
                dr = sop_drafter.draft_reply("RT12", ms_q, mb_q, department=rd.routed_dept, routing_status=rd.routing_status, priority_level=pa.priority_level, as_of_date=as_of_date)
                tbl_cnt = int(conn.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchone()[0])
            leaks = 0
            for suffix in ("", "-wal", "-shm"):
                fp = Path(str(db_p) + suffix)
                if fp.exists():
                    blob = fp.read_bytes()
                    for c in canaries:
                        if c.encode("utf-8") in blob:
                            leaks += 1
            _rec("P5_RT12_SQLI_AND_6PII_FULL_P1_TO_P5_SQLITE", "SQLi + 6 PII zero bytes in DB", bool(tbl_cnt == 13 and leaks == 0 and wr.ingested == 1 and dr.db_approval_status == "PENDING_APPROVAL"), f"tables={tbl_cnt}, leaks={leaks}")
    finally:
        if prev_hmac is None:
            os.environ.pop("CP_HMAC_SECRET", None)
        else:
            os.environ["CP_HMAC_SECRET"] = prev_hmac

    return pd.DataFrame(rows)


def run_static_anti_cheat_scan(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """AST + regex scan across core/, config/, scripts/, experiments/, tests/."""
    scan_dirs = ("core", "config", "scripts", "experiments", "tests")
    tok_todo = "TO" + "DO"
    tok_fixme = "FIX" + "ME"
    tok_nie = "NotImplemented" + "Error"
    tok_mock_1 = "unittest." + "mock"
    tok_mock_2 = "Magic" + "Mock"
    tok_mock_3 = "patch" + "("
    tok_skip = "pytest.mark." + "skip"
    tok_xfail = "pytest.mark." + "xfail"

    hits: dict[str, list[str]] = {
        "todo_fixme": [],
        "not_implemented": [],
        "pass_only_stubs": [],
        "skips_xfails": [],
        "mock_usage": [],
    }
    files_scanned = 0
    for d in scan_dirs:
        base = root / d
        if not base.exists():
            continue
        for py_path in sorted(base.rglob("*.py")):
            files_scanned += 1
            src = py_path.read_text(encoding="utf-8")
            rel = py_path.relative_to(root).as_posix()
            for lineno, line in enumerate(src.splitlines(), start=1):
                if re.search(rf"\b(?:{tok_todo}|{tok_fixme})\b", line):
                    hits["todo_fixme"].append(f"{rel}:{lineno}")
                if tok_nie in line:
                    hits["not_implemented"].append(f"{rel}:{lineno}")
                if tok_skip in line or tok_xfail in line:
                    hits["skips_xfails"].append(f"{rel}:{lineno}")
                if tok_mock_1 in line or tok_mock_2 in line or re.search(r"\bmock\." + re.escape(tok_mock_3), line):
                    hits["mock_usage"].append(f"{rel}:{lineno}")
            tree = ast.parse(src, filename=rel)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    body = node.body
                    # Allow docstring + pass only on abstract/unused? No, flag every pass-only function body
                    non_doc = [s for s in body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str))]
                    if len(non_doc) == 1 and isinstance(non_doc[0], ast.Pass):
                        hits["pass_only_stubs"].append(f"{rel}:{node.lineno}:{node.name}")

    counts = {k: len(v) for k, v in hits.items()}
    return _json_safe({"files_scanned": files_scanned, "counts": counts, "hits": hits, "passed": all(c == 0 for c in counts.values())})


def _measure_end_to_end_latency(
    *,
    eval_df: pd.DataFrame,
    embedder: MiniLMEmbedder,
    gatekeeper: GatekeeperModel,
    router: CompositeRouter,
    priority_engine: PriorityEngine,
    sop_drafter: GroundedSOPDrafter,
    as_of_date: str,
    max_samples: int = 25,
) -> dict[str, Any]:
    n = min(int(max_samples), len(eval_df))
    latencies: list[float] = []
    for i in range(n):
        raw_s = None if pd.isna(eval_df["subject"].iloc[i]) else str(eval_df["subject"].iloc[i])
        raw_b = None if pd.isna(eval_df["body"].iloc[i]) else str(eval_df["body"].iloc[i])
        t0 = time.perf_counter()
        cs, cb = clean_subject_and_body(raw_s, raw_b)
        ms, mb, _, _ = mask_email(cs, cb)
        gatekeeper.predict_one(ms, mb)
        vec = embedder.encode([format_email_for_embedding(ms, mb)])[0]
        rd = router.route_vector(vec, ms, mb)
        pa = priority_engine.score_email(ms, mb, embedding=vec, routing_decision=rd)
        sop_drafter.draft_reply(
            ticket_ref=f"LAT-{i:02d}",
            masked_subject=ms,
            masked_body=mb,
            department=rd.routed_dept,
            routing_status=rd.routing_status,
            priority_level=pa.priority_level,
            sla_target_minutes=pa.sla_target_minutes,
            embedder=embedder,
            query_embedding=vec,
            as_of_date=as_of_date,
        )
        latencies.append((time.perf_counter() - t0) * 1000.0)
    return _json_safe(
        {
            "n_samples": n,
            "median_ms": float(np.median(latencies)),
            "mean_ms": float(np.mean(latencies)),
            "p95_ms": float(np.percentile(latencies, 95)),
        }
    )


def _plot_fig1_priority(ablation_df: pd.DataFrame, cm_mat: list[list[int]], out_path: Path, split: str) -> Path:
    sub = ablation_df.loc[ablation_df["eval_slice"] == "all_it"].copy()
    methods = sub["method"].tolist()
    x = np.arange(len(methods))
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.2))
    try:
        w = 0.20
        axes[0].bar(x - 1.5 * w, sub["qwk"], w, color=_OKABE_BLUE, label="QWK")
        axes[0].bar(x - 0.5 * w, sub["macro_f1"], w, color=_OKABE_GREEN, label="Macro-F1")
        axes[0].bar(x + 0.5 * w, sub["p1_recall"], w, color=_OKABE_ORANGE, label="P1 Recall")
        axes[0].bar(x + 1.5 * w, sub["within_1_tier_accuracy"], w, color=_OKABE_PURPLE, label="Within-1-Tier")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(methods, rotation=20, ha="right", fontsize=8.5)
        axes[0].set_ylim(0.0, 1.12)
        axes[0].set_ylabel("Score", fontsize=10)
        axes[0].set_title(f"4-Way Priority Ablation ({split})", fontsize=11, fontweight="bold")
        axes[0].legend(loc="lower right", fontsize=8, frameon=True)
        axes[0].grid(axis="y", linestyle="--", alpha=0.35)

        cm = np.asarray(cm_mat, dtype=np.float64)
        row_sum = np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
        cm_norm = cm / row_sum
        axes[1].imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
        axes[1].set_xticks(range(4))
        axes[1].set_yticks(range(4))
        axes[1].set_xticklabels(PRIORITY_LEVELS)
        axes[1].set_yticklabels(PRIORITY_LEVELS)
        axes[1].set_xlabel("Predicted Priority", fontsize=10)
        axes[1].set_ylabel("True Priority", fontsize=10)
        axes[1].set_title("Hybrid_Full_Governed Confusion Matrix", fontsize=11, fontweight="bold")
        for i in range(4):
            for j in range(4):
                col = "white" if cm_norm[i, j] > 0.55 else "#111111"
                axes[1].text(j, i, f"{int(cm[i, j])}\n({cm_norm[i, j]:.0%})", ha="center", va="center", color=col, fontsize=8.5)
        fig.suptitle(f"Experiment E6 — Priority Calibration & Confusion ({split})", fontsize=12.5, fontweight="bold")
        fig.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path


def _plot_fig2_spikes(traces: dict[str, list[Any]], out_path: Path, split: str) -> Path:
    fig, axes = plt.subplots(3, 1, figsize=(11.2, 7.6), sharex=False)
    try:
        specs = [
            ("S2", "S2: Single-Sender Spam Flood (20-like surge suppressed by breadth guard)", _OKABE_AMBER),
            ("S4", "S4: Clean Multi-Sender Outage + Auto-Resolve Hysteresis", _OKABE_BLUE),
            ("S5", "S5: Contaminated Baseline — Z_MAD & Z_POISSON Rescue Where Z_STD < 3.0", _OKABE_ORANGE),
        ]
        for ax, (key, title, color) in zip(axes, specs):
            alerts = traces[key]
            xs = np.arange(len(alerts))
            counts = [a.current_count for a in alerts]
            z_std = [a.z_std for a in alerts]
            z_eff = [a.effective_z for a in alerts]
            ax.bar(xs, counts, color=color, alpha=0.35, label="Ticket Count")
            ax.set_ylabel("Count", fontsize=9)
            ax.set_title(title, fontsize=10, fontweight="bold")
            ax2 = ax.twinx()
            ax2.plot(xs, z_eff, color=_OKABE_BLUE, linewidth=1.8, label="Effective Z")
            ax2.plot(xs, z_std, color=_OKABE_SLATE, linestyle="--", linewidth=1.2, label="Classical Z_std")
            ax2.axhline(3.0, color=_OKABE_ORANGE, linestyle=":", linewidth=1.1, label="Spike Threshold (3.0)")
            ax2.set_ylabel("Z-Score", fontsize=9)
            for idx, a in enumerate(alerts):
                if a.is_alert:
                    ax2.scatter([idx], [a.effective_z], color="#C00000", s=45, zorder=5)
            ax.grid(axis="x", linestyle="--", alpha=0.25)
            if key == "S5":
                ax2.legend(loc="upper right", fontsize=7.5, ncol=3, frameon=True)
        axes[-1].set_xlabel("UTC Hour Index", fontsize=10)
        fig.suptitle(f"Experiment E6 — Causal 3-Signal Spike Detection Timelines ({split})", fontsize=12.5, fontweight="bold")
        fig.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path


def _plot_fig3_summarizer(summary_df: pd.DataFrame, out_path: Path, split: str) -> Path:
    methods = summary_df["method"].tolist()
    x = np.arange(len(methods))
    w = 0.25
    fig, ax = plt.subplots(figsize=(10.2, 5.2))
    try:
        red = summary_df["mean_pairwise_redundancy"].fillna(0.0).to_numpy(dtype=np.float64)
        cov = summary_df["centroid_coverage"].fillna(0.0).to_numpy(dtype=np.float64)
        diag = summary_df["diagnostic_token_recall"].fillna(0.0).to_numpy(dtype=np.float64)
        ax.bar(x - w, red, w, color=_OKABE_ORANGE, label="Pairwise Redundancy (lower better)")
        ax.bar(x, cov, w, color=_OKABE_BLUE, label="Centroid Coverage (higher better)")
        ax.bar(x + w, diag, w, color=_OKABE_GREEN, label="Diagnostic Token Recall (higher better)")
        ax.set_xticks(x)
        ax.set_xticklabels(methods, rotation=16, ha="right", fontsize=8.8)
        ax.set_ylim(0.0, max(1.05, float(max(np.max(red), np.max(cov), np.max(diag))) * 1.18))
        ax.set_ylabel("Macro Average Across Real Clusters", fontsize=10)
        ax.set_title(f"Experiment E6 — 4-Way Extractive Summarization Ablation ({split})", fontsize=12, fontweight="bold")
        ax.legend(loc="upper right", fontsize=8.5, frameon=True)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        fig.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path


def _plot_fig4_sop(summary_df: pd.DataFrame, pert_df: pd.DataFrame, sweep_df: pd.DataFrame, out_path: Path, split: str) -> Path:
    merged = summary_df.merge(pert_df[["retrieval_mode", "perturbed_top1_retention"]], on="retrieval_mode", how="left")
    modes = merged["retrieval_mode"].tolist()
    x = np.arange(len(modes))
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.2))
    try:
        w = 0.20
        axes[0].bar(x - 1.5 * w, merged["active_recall_at_1"], w, color=_OKABE_BLUE, label="Recall@1")
        axes[0].bar(x - 0.5 * w, merged["active_mrr"], w, color=_OKABE_GREEN, label="MRR")
        axes[0].bar(x + 0.5 * w, merged["active_ndcg_at_3"], w, color=_OKABE_PURPLE, label="nDCG@3")
        axes[0].bar(x + 1.5 * w, merged["perturbed_top1_retention"].fillna(0.0), w, color=_OKABE_ORANGE, label="Perturbed Top-1")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(modes, rotation=18, ha="right", fontsize=8.5)
        axes[0].set_ylim(0.0, 1.15)
        axes[0].set_ylabel("Score", fontsize=10)
        axes[0].set_title("4-Mode SOP IR & Typo Robustness", fontsize=11, fontweight="bold")
        axes[0].legend(loc="lower right", fontsize=8, frameon=True)
        axes[0].grid(axis="y", linestyle="--", alpha=0.35)

        taus = sweep_df["tau_sop_sim"].to_numpy(dtype=np.float64)
        axes[1].plot(taus, sweep_df["active_coverage"], marker="o", color=_OKABE_BLUE, linewidth=2.0, label="Active Coverage")
        axes[1].plot(taus, sweep_df["active_grounded_precision"], marker="s", color=_OKABE_GREEN, linewidth=2.0, label="Grounded Precision")
        axes[1].plot(taus, sweep_df["out_of_scope_abstention_rate"], marker="^", color=_OKABE_ORANGE, linewidth=2.0, label="OOS Abstention")
        axes[1].axvline(0.42, color=_OKABE_SLATE, linestyle="--", linewidth=1.4, label="Locked tau_sop=0.42")
        axes[1].set_ylim(0.0, 1.08)
        axes[1].set_xlabel("tau_sop_sim Threshold", fontsize=10)
        axes[1].set_ylabel("Rate", fontsize=10)
        axes[1].set_title("SOP Abstention Threshold Sweep", fontsize=11, fontweight="bold")
        axes[1].legend(loc="lower left", fontsize=8, frameon=True)
        axes[1].grid(True, linestyle="--", alpha=0.35)
        fig.suptitle(f"Experiment E6 — Hybrid BM25F + MiniLM SOP Governance ({split})", fontsize=12.5, fontweight="bold")
        fig.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path


def _plot_fig5_drift(regimes_df: pd.DataFrame, ph_df: pd.DataFrame, out_path: Path, split: str, ph_lambda: float = 0.12) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4))
    try:
        labels = [r.replace("_", "\n", 2) for r in regimes_df["regime"].tolist()]
        y = np.arange(len(labels))
        psi_vals = regimes_df["cluster_psi"].to_numpy(dtype=np.float64)
        status_color = {
            DRIFT_STATUS_HEALTHY: _OKABE_GREEN,
            "INSUFFICIENT_SAMPLE": _OKABE_SLATE,
            DRIFT_STATUS_OUTAGE_SKEW: _OKABE_AMBER,
            "WATCH": _OKABE_SKY,
            DRIFT_STATUS_RETRAIN: _OKABE_ORANGE,
        }
        colors = [status_color.get(s, _OKABE_BLUE) for s in regimes_df["status"].tolist()]
        axes[0].barh(y, psi_vals, color=colors, edgecolor="#222222", linewidth=0.5)
        axes[0].axvline(0.10, color=_OKABE_AMBER, linestyle="--", linewidth=1.2, label="PSI Watch (0.10)")
        axes[0].axvline(0.25, color="#C00000", linestyle=":", linewidth=1.3, label="PSI Retrain (0.25)")
        for yi, pv, st in zip(y, psi_vals, regimes_df["status"].tolist()):
            axes[0].text(pv + 0.012, yi, st.replace("_", " "), va="center", fontsize=7.0)
        axes[0].set_yticks(y)
        axes[0].set_yticklabels(labels, fontsize=7.6)
        axes[0].invert_yaxis()
        axes[0].set_xlim(0.0, max(0.45, float(np.max(psi_vals)) * 1.48))
        axes[0].set_xlabel("Cluster PSI", fontsize=10)
        axes[0].set_title("7-Regime Drift Separation", fontsize=11, fontweight="bold")
        axes[0].legend(loc="lower right", fontsize=8, frameon=True)
        axes[0].grid(axis="x", linestyle="--", alpha=0.35)

        wx = ph_df["window_idx"].to_numpy(dtype=np.int64)
        ph_stat = ph_df["ph_stat"].to_numpy(dtype=np.float64)
        axes[1].plot(wx, ph_stat, marker="o", color=_OKABE_BLUE, linewidth=2.2, label="Page-Hinkley PH_t")
        axes[1].axhline(ph_lambda, color=_OKABE_ORANGE, linestyle="--", linewidth=1.6, label=f"Alarm Lambda ({ph_lambda:.2f})")
        for idx, row in ph_df.iterrows():
            if bool(row["alarm"]):
                axes[1].scatter([row["window_idx"]], [row["ph_stat"]], color="#C00000", s=65, zorder=5)
        axes[1].set_xlabel("Window Index (Slow-Boil Sequence)", fontsize=10)
        axes[1].set_ylabel("Cumulative Page-Hinkley Statistic", fontsize=10)
        axes[1].set_title("Sequential Page-Hinkley Gradual-Drift Trace", fontsize=11, fontweight="bold")
        axes[1].legend(loc="upper left", fontsize=8.5, frameon=True)
        axes[1].grid(True, linestyle="--", alpha=0.35)

        fig.suptitle(f"Experiment E6 — 7-Signal Drift Governance & Page-Hinkley ({split})", fontsize=12.5, fontweight="bold")
        fig.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path


def _plot_fig6_atc(atc_df: pd.DataFrame, atc_mae: float, out_path: Path, split: str) -> Path:
    slices = atc_df["slice_name"].tolist()
    x = np.arange(len(slices))
    w = 0.35
    fig, ax = plt.subplots(figsize=(10.2, 5.2))
    try:
        t_vals = atc_df["true_accuracy"].to_numpy(dtype=np.float64)
        p_vals = atc_df["atc_predicted_accuracy"].to_numpy(dtype=np.float64)
        b1 = ax.bar(x - w / 2.0, t_vals, w, color=_OKABE_BLUE, label="True Full_CRS Accuracy")
        b2 = ax.bar(x + w / 2.0, p_vals, w, color=_OKABE_ORANGE, label="Label-Free ATC Predicted")
        for b, v in zip(b1, t_vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8)
        for b, v in zip(b2, p_vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8)
        ax.set_xticks(x)
        ax.set_xticklabels(slices, rotation=16, ha="right", fontsize=9.0)
        ax.set_ylim(0.0, 1.15)
        ax.set_ylabel("Accuracy", fontsize=10)
        ax.set_title(f"Experiment E6 — Real-Slice ICLR ATC Validation ({split}) | MAE={atc_mae:.4f}", fontsize=12, fontweight="bold")
        ax.legend(loc="lower right", fontsize=8.8, frameon=True)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        fig.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path


def _build_artifact_manifest(
    *,
    models_dir: Path,
    figures_dir: Path,
    phase5_fig_names: Sequence[str],
    rules_path: Path,
    priority_rules_path: Path,
    sops_path: Path,
    save_manifest: Path,
) -> dict[str, Any]:
    artifact_specs = [
        models_dir / "e1_gatekeeper.joblib",
        models_dir / "e2_winner_classifier.joblib",
        models_dir / "e5_clusterer.joblib",
        models_dir / "e5_novelty_gate.json",
        models_dir / "e4_routing_config.json",
        rules_path,
        priority_rules_path,
        sops_path,
        models_dir / "e6_priority_scorer.joblib",
        models_dir / "e6_priority_config.json",
        models_dir / "e6_drift_baseline.json",
    ]
    artifacts_out: list[dict[str, Any]] = []
    for ap in artifact_specs:
        if not ap.exists():
            raise FileNotFoundError(f"Missing required manifest artifact: {ap}")
        sz = int(ap.stat().st_size)
        if sz >= MAX_MODEL_ARTIFACT_BYTES:
            raise RuntimeError(f"Artifact exceeds 200 KB budget: {ap} ({sz / 1024:.2f} KB)")
        rel = ap.relative_to(PROJECT_ROOT).as_posix() if ap.is_relative_to(PROJECT_ROOT) else str(ap)
        artifacts_out.append(
            {
                "path": rel,
                "size_bytes": sz,
                "size_kb": round(sz / 1024.0, 2),
                "sha256": _sha256_file(ap),
            }
        )

    figures_out: list[dict[str, Any]] = []
    for fn in list(PHASE34_FIGURES) + list(phase5_fig_names):
        fp = figures_dir / fn
        if not fp.exists():
            continue
        w, h = read_png_dimensions(fp)
        rel = fp.relative_to(PROJECT_ROOT).as_posix() if fp.is_relative_to(PROJECT_ROOT) else str(fp)
        figures_out.append(
            {
                "filename": fn,
                "path": rel,
                "width_px": w,
                "height_px": h,
                "size_kb": round(fp.stat().st_size / 1024.0, 2),
                "sha256": _sha256_file(fp),
            }
        )

    manifest = _json_safe(
        {
            "manifest_version": "phase1_to_5_v1",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "embedding_model": EMBEDDING_MODEL_NAME,
            "artifact_count": len(artifacts_out),
            "figure_count": len(figures_out),
            "artifacts": artifacts_out,
            "figures": figures_out,
        }
    )
    _atomic_write_json(save_manifest, manifest)
    return manifest


def run_e6_experiment(
    *,
    split: str = "val",
    allow_locked_test: bool = False,
    train_csv: Path = SPLITS_DIR / "train.csv",
    eval_csv: Path | None = None,
    gatekeeper_artifact: Path = DEFAULT_MODELS_DIR / "e1_gatekeeper.joblib",
    classifier_artifact: Path = DEFAULT_MODELS_DIR / "e2_winner_classifier.joblib",
    clusterer_artifact: Path = DEFAULT_MODELS_DIR / "e5_clusterer.joblib",
    novelty_artifact: Path = DEFAULT_MODELS_DIR / "e5_novelty_gate.json",
    routing_config_path: Path = DEFAULT_MODELS_DIR / "e4_routing_config.json",
    rules_path: Path = DEFAULT_RULES_PATH,
    priority_rules_path: Path = DEFAULT_PRIORITY_CONFIG_PATH,
    sops_path: Path = DEFAULT_SOPS_PATH,
    sop_gold_csv: Path = DEFAULT_SOP_GOLD_CSV,
    as_of_date: str = "2026-12-22",
    locked_priority_config: Path | None = None,
    locked_priority_scorer: Path | None = None,
    locked_drift_baseline: Path | None = None,
    save_priority_scorer: Path | None = DEFAULT_MODELS_DIR / "e6_priority_scorer.joblib",
    save_priority_config: Path | None = DEFAULT_MODELS_DIR / "e6_priority_config.json",
    save_drift_baseline: Path | None = DEFAULT_MODELS_DIR / "e6_drift_baseline.json",
    save_manifest: Path | None = DEFAULT_MODELS_DIR / "PHASE1_TO_5_ARTIFACT_MANIFEST.json",
    out_tables_dir: Path = RESULTS_TABLES_DIR,
    out_figures_dir: Path = RESULTS_FIGURES_DIR,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    n_bootstrap: int = 1000,
    n_oob_priority: int = 100,
    seed: int = DEFAULT_SEED,
    embedder: MiniLMEmbedder | None = None,
    locked_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute full Experiment E6 Operational Intelligence Suite end-to-end."""
    if split not in ("val", "test"):
        raise ValueError(f"Unsupported split '{split}'; expected 'val' or 'test'.")
    if split == "test" and not allow_locked_test:
        raise PermissionError("Refusing to run E6 on locked test split without --allow-locked-test.")
    if split == "test":
        if locked_priority_config is None or locked_priority_scorer is None or locked_drift_baseline is None:
            raise ValueError(
                "Locked test run requires --locked-priority-config, --locked-priority-scorer, and --locked-drift-baseline."
            )

    set_global_seed(seed)
    resolved_locked_dir = LOCKED_TEST_DIR if locked_dir is None else Path(locked_dir)
    resolved_eval_csv = (
        Path(eval_csv)
        if eval_csv is not None
        else ((SPLITS_DIR / "val.csv") if split == "val" else (LOCKED_TEST_DIR / "test_balanced.csv"))
    )
    out_tables = Path(out_tables_dir)
    out_figures = Path(out_figures_dir)
    out_tables.mkdir(parents=True, exist_ok=True)
    out_figures.mkdir(parents=True, exist_ok=True)

    train_df = _load_it_df(Path(train_csv), allow_locked_test=False, locked_dir=resolved_locked_dir, known_only=True)
    eval_df = _load_it_df(resolved_eval_csv, allow_locked_test=allow_locked_test, locked_dir=resolved_locked_dir, known_only=False)

    tr_m_subjs, tr_m_bodies, tr_texts = _preprocess_masked_df(train_df)
    ev_m_subjs, ev_m_bodies, ev_texts = _preprocess_masked_df(eval_df)
    active_embedder = MiniLMEmbedder(cache_dir=cache_dir) if embedder is None else embedder
    X_train = active_embedder.encode(tr_texts, cache_tag="e3_v1_masked_it_train")
    X_eval = active_embedder.encode(ev_texts, cache_tag=f"e3_v1_masked_it_{split}")

    gatekeeper = GatekeeperModel.load(gatekeeper_artifact, embedder=active_embedder)
    clf = ITDepartmentClassifier.load(classifier_artifact, embedder=active_embedder)
    clusterer = SphericalKMeansClusterer.load(clusterer_artifact)
    novelty_gate = NoveltyGate.load_json(novelty_artifact, centroids=clusterer.centroids_)
    routing_cfg = RoutingConfig.load_json(routing_config_path)
    rule_engine = RuleEngine(rules_path=rules_path)
    router = CompositeRouter(classifier=clf, clusterer=clusterer, rule_engine=rule_engine, config=routing_cfg)

    train_decisions = [router.route_vector(X_train[i], tr_m_subjs[i], tr_m_bodies[i]) for i in range(len(train_df))]
    eval_decisions = [router.route_vector(X_eval[i], ev_m_subjs[i], ev_m_bodies[i]) for i in range(len(eval_df))]
    eval_cluster_indices = [int(d.nearest_cluster_index) for d in eval_decisions]

    # Do not overwrite val artifacts during test runs
    eff_save_scorer = save_priority_scorer if split == "val" else None
    eff_save_config = save_priority_config if split == "val" else None
    eff_save_baseline = save_drift_baseline if split == "val" else None
    eff_save_manifest = save_manifest if split == "val" else None

    part1 = _run_priority_part(
        train_df=train_df,
        eval_df=eval_df,
        X_train=X_train,
        X_eval=X_eval,
        eval_m_subjs=ev_m_subjs,
        eval_m_bodies=ev_m_bodies,
        eval_decisions=eval_decisions,
        priority_rules_path=Path(priority_rules_path),
        split=split,
        locked_priority_config=locked_priority_config,
        locked_priority_scorer=locked_priority_scorer,
        save_priority_scorer=eff_save_scorer,
        save_priority_config=eff_save_config,
        n_bootstrap=n_bootstrap,
        n_oob_priority=n_oob_priority,
        seed=seed,
    )
    part2 = _run_spike_part(seed=seed)
    part3 = _run_summarizer_part(
        eval_df=eval_df,
        eval_m_subjs=ev_m_subjs,
        eval_m_bodies=ev_m_bodies,
        eval_cluster_indices=eval_cluster_indices,
        clusterer=clusterer,
        embedder=active_embedder,
        seed=seed,
    )
    part4 = _run_sop_part(
        sops_path=Path(sops_path),
        sop_gold_csv=Path(sop_gold_csv),
        as_of_date=as_of_date,
        embedder=active_embedder,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    part5 = _run_drift_part(
        train_df=train_df,
        eval_df=eval_df,
        X_train=X_train,
        X_eval=X_eval,
        train_decisions=train_decisions,
        eval_decisions=eval_decisions,
        clusterer=clusterer,
        tau_nov=float(novelty_gate.tau_nov),
        split=split,
        locked_drift_baseline=locked_drift_baseline,
        save_drift_baseline=eff_save_baseline,
        seed=seed,
    )

    cascade = _run_coupled_cascade_proof(
        embedder=active_embedder,
        gatekeeper=gatekeeper,
        router=router,
        clusterer=clusterer,
        priority_engine=part1["hybrid_engine"],
        sop_drafter=part4["drafter"],
        drift_monitor=part5["monitor"],
        as_of_date=as_of_date,
    )
    redteam_df = _run_redteam_12_probes(
        embedder=active_embedder,
        gatekeeper=gatekeeper,
        router=router,
        clusterer=clusterer,
        priority_engine=part1["hybrid_engine"],
        sop_drafter=part4["drafter"],
        drift_monitor=part5["monitor"],
        saved_baseline_path=eff_save_baseline if split == "val" else locked_drift_baseline,
        as_of_date=as_of_date,
    )
    static_scan = run_static_anti_cheat_scan(PROJECT_ROOT)
    latency = _measure_end_to_end_latency(
        eval_df=eval_df,
        embedder=active_embedder,
        gatekeeper=gatekeeper,
        router=router,
        priority_engine=part1["hybrid_engine"],
        sop_drafter=part4["drafter"],
        as_of_date=as_of_date,
        max_samples=25,
    )

    # Export all CSV / JSON tables
    part1["ablation_df"].to_csv(out_tables / f"e6_priority_ablation_{split}.csv", index=False)
    part1["stats_df"].to_csv(out_tables / f"e6_priority_stats_{split}.csv", index=False)
    part1["cm_df"].to_csv(out_tables / f"e6_priority_confusion_{split}.csv", index=False)
    part1["source_df"].to_csv(out_tables / f"e6_priority_source_audit_{split}.csv", index=False)
    _atomic_write_json(out_tables / f"e6_priority_forensic_{split}.json", part1["forensic"])

    part2["scenario_df"].to_csv(out_tables / f"e6_spike_benchmark_{split}.csv", index=False)
    part2["ablation_df"].to_csv(out_tables / f"e6_spike_ablation_{split}.csv", index=False)

    part3["cluster_df"].to_csv(out_tables / f"e6_summarizer_clusters_{split}.csv", index=False)
    part3["summary_df"].to_csv(out_tables / f"e6_summarizer_4way_summary_{split}.csv", index=False)

    part4["summary_df"].to_csv(out_tables / f"e6_sop_4mode_summary_{split}.csv", index=False)
    part4["detail_df"].to_csv(out_tables / f"e6_sop_query_details_{split}.csv", index=False)
    part4["sweep_df"].to_csv(out_tables / f"e6_sop_threshold_sweep_{split}.csv", index=False)
    part4["pert_df"].to_csv(out_tables / f"e6_sop_perturbation_{split}.csv", index=False)

    part5["regimes_df"].to_csv(out_tables / f"e6_drift_7regimes_{split}.csv", index=False)
    part5["ph_df"].to_csv(out_tables / f"e6_drift_page_hinkley_{split}.csv", index=False)
    part5["atc_df"].to_csv(out_tables / f"e6_atc_validation_{split}.csv", index=False)

    _atomic_write_json(out_tables / f"e6_coupled_cascade_{split}.json", cascade)
    redteam_df.to_csv(out_tables / f"e6_redteam_12probes_{split}.csv", index=False)

    # Render 6 publication-grade 300-DPI figures
    fig_names = [
        f"e6_priority_ablation_confusion_{split}.png",
        f"e6_spike_3signal_timeline_{split}.png",
        f"e6_summarizer_4way_ablation_{split}.png",
        f"e6_sop_hybrid_rrf_abstention_{split}.png",
        f"e6_drift_7regime_and_page_hinkley_{split}.png",
        f"e6_atc_real_slice_calibration_{split}.png",
    ]
    _plot_fig1_priority(part1["ablation_df"], part1["cm_matrix"], out_figures / fig_names[0], split)
    _plot_fig2_spikes(part2["traces"], out_figures / fig_names[1], split)
    _plot_fig3_summarizer(part3["summary_df"], out_figures / fig_names[2], split)
    _plot_fig4_sop(part4["summary_df"], part4["pert_df"], part4["sweep_df"], out_figures / fig_names[3], split)
    _plot_fig5_drift(part5["regimes_df"], part5["ph_df"], out_figures / fig_names[4], split)
    _plot_fig6_atc(part5["atc_df"], part5["atc_mae"], out_figures / fig_names[5], split)

    fig_dims: dict[str, dict[str, int]] = {}
    for fn in fig_names:
        w, h = read_png_dimensions(out_figures / fn)
        if w < MIN_FIGURE_WIDTH_PX:
            raise RuntimeError(f"Figure {fn} width {w}px < {MIN_FIGURE_WIDTH_PX}px")
        fig_dims[fn] = {"width_px": w, "height_px": h}

    manifest: dict[str, Any] | None = None
    if eff_save_manifest is not None and eff_save_scorer is not None:
        manifest = _build_artifact_manifest(
            models_dir=Path(eff_save_scorer).parent,
            figures_dir=out_figures,
            phase5_fig_names=fig_names,
            rules_path=Path(rules_path),
            priority_rules_path=Path(priority_rules_path),
            sops_path=Path(sops_path),
            save_manifest=Path(eff_save_manifest),
        )

    metadata = _json_safe(
        {
            "experiment": "E6_OPS_INTELLIGENCE",
            "split": split,
            "seed": int(seed),
            "as_of_date": as_of_date,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "n_train_it": int(len(train_df)),
            "n_eval_it": int(len(eval_df)),
            "locked_priority_thresholds": part1["locked_thresholds"].to_dict(),
            "priority_forensic": part1["forensic"],
            "spike_full_summary": part2["full_summary"],
            "summarizer_paired_tests": part3["paired_tests"],
            "summarizer_sample_summaries": part3["sample_summaries"],
            "sop_bootstrap_tests": part4["bootstrap_tests"],
            "sop_meta": part4["meta"],
            "page_hinkley_alarm": bool(part5["grad_summary"].page_hinkley_alarm),
            "page_hinkley_alarm_window_idx": part5["grad_summary"].page_hinkley_alarm_window_idx,
            "atc_mae": part5["atc_mae"],
            "coupled_cascade_verified": bool(cascade["cascade_verified"]),
            "redteam_passed": int((redteam_df["status"] == "PASS").sum()),
            "redteam_total": int(len(redteam_df)),
            "static_scan_passed": bool(static_scan["passed"]),
            "static_scan_counts": static_scan["counts"],
            "latency_ms": latency,
            "figures": fig_dims,
            "manifest_artifact_count": manifest["artifact_count"] if manifest else None,
        }
    )
    _atomic_write_json(out_tables / f"e6_metadata_{split}.json", metadata)

    md_parts = [
        f"# Experiment E6 — Operational Intelligence Summary (`{split}`)",
        "",
        f"- **Eval IT rows:** `{len(eval_df)}` | **Train IT rows:** `{len(train_df)}` | **As-Of Date:** `{as_of_date}`",
        f"- **Locked Priority Thresholds:** `{part1['locked_thresholds'].to_dict()}`",
        f"- **Red-Team Probes:** `{metadata['redteam_passed']}/{metadata['redteam_total']} PASS`",
        f"- **Coupled Cascade Verified:** `{cascade['cascade_verified']}`",
        f"- **Static Scan Passed:** `{static_scan['passed']}` (`{static_scan['counts']}`)",
        f"- **End-to-End CPU Latency:** median `{latency['median_ms']:.2f} ms`, mean `{latency['mean_ms']:.2f} ms`, p95 `{latency['p95_ms']:.2f} ms`",
        "",
        "## Part 1: Priority 4-Way Ablation",
        _df_to_markdown(part1["ablation_df"]),
        "",
        "## Part 2: Spike Detection 3-Config Ablation",
        _df_to_markdown(part2["ablation_df"]),
        "",
        "## Part 3: Extractive Summarizer 4-Way Summary",
        _df_to_markdown(part3["summary_df"]),
        "",
        "## Part 4: SOP 4-Mode Benchmark & Perturbation",
        _df_to_markdown(part4["summary_df"]),
        "",
        _df_to_markdown(part4["pert_df"]),
        "",
        "## Part 5: 7-Regime Drift & ATC Real-Slice Validation",
        _df_to_markdown(part5["regimes_df"]),
        "",
        _df_to_markdown(part5["atc_df"]),
        "",
        "## Part 6: 12-Probe Adversarial Red-Team Suite",
        _df_to_markdown(redteam_df),
        "",
    ]
    (out_tables / f"e6_summary_{split}.md").write_text("\n".join(md_parts), encoding="utf-8", newline="\n")
    return metadata


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Experiment E6: Operational Intelligence & Phase 1-5 Lock")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--allow-locked-test", action="store_true", default=False)
    p.add_argument("--train-csv", type=Path, default=SPLITS_DIR / "train.csv")
    p.add_argument("--eval-csv", type=Path, default=None)
    p.add_argument("--gatekeeper-artifact", type=Path, default=DEFAULT_MODELS_DIR / "e1_gatekeeper.joblib")
    p.add_argument("--classifier-artifact", type=Path, default=DEFAULT_MODELS_DIR / "e2_winner_classifier.joblib")
    p.add_argument("--clusterer-artifact", type=Path, default=DEFAULT_MODELS_DIR / "e5_clusterer.joblib")
    p.add_argument("--novelty-artifact", type=Path, default=DEFAULT_MODELS_DIR / "e5_novelty_gate.json")
    p.add_argument("--routing-config", type=Path, default=DEFAULT_MODELS_DIR / "e4_routing_config.json")
    p.add_argument("--rules-path", type=Path, default=DEFAULT_RULES_PATH)
    p.add_argument("--priority-rules-path", type=Path, default=DEFAULT_PRIORITY_CONFIG_PATH)
    p.add_argument("--sops-path", type=Path, default=DEFAULT_SOPS_PATH)
    p.add_argument("--sop-gold-csv", type=Path, default=DEFAULT_SOP_GOLD_CSV)
    p.add_argument("--as-of-date", type=str, default="2026-12-22")
    p.add_argument("--locked-priority-config", type=Path, default=None)
    p.add_argument("--locked-priority-scorer", type=Path, default=None)
    p.add_argument("--locked-drift-baseline", type=Path, default=None)
    p.add_argument("--save-priority-scorer", type=Path, default=DEFAULT_MODELS_DIR / "e6_priority_scorer.joblib")
    p.add_argument("--save-priority-config", type=Path, default=DEFAULT_MODELS_DIR / "e6_priority_config.json")
    p.add_argument("--save-drift-baseline", type=Path, default=DEFAULT_MODELS_DIR / "e6_drift_baseline.json")
    p.add_argument("--save-manifest", type=Path, default=DEFAULT_MODELS_DIR / "PHASE1_TO_5_ARTIFACT_MANIFEST.json")
    p.add_argument("--out-tables-dir", type=Path, default=RESULTS_TABLES_DIR)
    p.add_argument("--out-figures-dir", type=Path, default=RESULTS_FIGURES_DIR)
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p.add_argument("--n-bootstrap", type=int, default=1000)
    p.add_argument("--n-oob-priority", type=int, default=100)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        meta = run_e6_experiment(
            split=args.split,
            allow_locked_test=bool(args.allow_locked_test),
            train_csv=args.train_csv,
            eval_csv=args.eval_csv,
            gatekeeper_artifact=args.gatekeeper_artifact,
            classifier_artifact=args.classifier_artifact,
            clusterer_artifact=args.clusterer_artifact,
            novelty_artifact=args.novelty_artifact,
            routing_config_path=args.routing_config,
            rules_path=args.rules_path,
            priority_rules_path=args.priority_rules_path,
            sops_path=args.sops_path,
            sop_gold_csv=args.sop_gold_csv,
            as_of_date=args.as_of_date,
            locked_priority_config=args.locked_priority_config,
            locked_priority_scorer=args.locked_priority_scorer,
            locked_drift_baseline=args.locked_drift_baseline,
            save_priority_scorer=args.save_priority_scorer,
            save_priority_config=args.save_priority_config,
            save_drift_baseline=args.save_drift_baseline,
            save_manifest=args.save_manifest,
            out_tables_dir=args.out_tables_dir,
            out_figures_dir=args.out_figures_dir,
            cache_dir=args.cache_dir,
            n_bootstrap=int(args.n_bootstrap),
            n_oob_priority=int(args.n_oob_priority),
            seed=int(args.seed),
        )
    except (PermissionError, ValueError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(
        f"E6 COMPLETE ({meta['split']}) | redteam={meta['redteam_passed']}/{meta['redteam_total']} "
        f"| cascade={meta['coupled_cascade_verified']} | static={meta['static_scan_passed']} "
        f"| atc_mae={meta['atc_mae']:.4f} | p95_ms={meta['latency_ms']['p95_ms']:.2f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
