"""Experiment E3: 7-Model CRS Ablation, Weight Stability, Gate Ablation & Significance Suite."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
from core.classifier import ITDepartmentClassifier
from core.cleaner import clean_subject_and_body
from core.clustering import UNIFORM_DEPT_SUPPORT, SphericalKMeansClusterer
from core.embedder import MiniLMEmbedder, format_email_for_embedding
from core.guards import assert_read_allowed, safe_read_csv
from core.novelty import NoveltyGate
from core.pii_masker import mask_email
from core.router import CompositeRouter, RoutingConfig
from core.routing_eval import (
    OperationalCostSpec,
    VALID_CONFIDENCE_KEYS,
    audit_weight_stability,
    compute_crs_calibration_suite,
    compute_risk_coverage,
    evaluate_routing_decisions,
    extract_confidence_scores,
    holm_bonferroni_adjust,
    mcnemar_exact_test,
    paired_bootstrap_metric_diff,
    plot_simplex_stability_landscape,
    tune_crs_weights,
)
from core.rules import DEFAULT_RULES_PATH, RuleEngine, RuleScoreResult
from core.seeds import DEFAULT_SEED, set_global_seed

DEFAULT_MODELS_DIR: Path = PROJECT_ROOT / "results" / "models"


def _json_clean(obj: Any) -> Any:
    """Recursively convert numpy scalars and NaN/Inf floats into strict JSON-safe primitives."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    if isinstance(obj, dict):
        return {str(k): _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_clean(v) for v in obj]
    return obj


def _preprocess_masked_pairs(df: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    """Run canonical Phase 2 clean + PII-mask pipeline returning (subjects, bodies, formatted)."""
    subjects = df["subject"].tolist() if "subject" in df.columns else [None] * len(df)
    bodies = df["body"].tolist() if "body" in df.columns else [None] * len(df)
    m_subjs: list[str] = []
    m_bodies: list[str] = []
    formatted: list[str] = []
    for raw_s, raw_b in zip(subjects, bodies):
        s_in = None if raw_s is None or pd.isna(raw_s) else str(raw_s)
        b_in = None if raw_b is None or pd.isna(raw_b) else str(raw_b)
        cs, cb = clean_subject_and_body(s_in, b_in)
        ms, mb, _, _ = mask_email(cs, cb)
        m_subjs.append(ms)
        m_bodies.append(mb)
        formatted.append(format_email_for_embedding(ms, mb))
    return m_subjs, m_bodies, formatted


def _df_to_md(df: pd.DataFrame) -> str:
    """Format DataFrame as GitHub-Flavored Markdown table without optional tabulate."""
    headers = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in df.itertuples(index=False, name=None):
        vals = [f"{v:.4f}" if isinstance(v, float) and math.isfinite(v) else str(v) for v in row]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def _load_it_split(
    path: Path,
    *,
    allow_locked_test: bool,
    locked_dir: Path | None = None,
    known_only: bool = False,
) -> tuple[pd.DataFrame, int]:
    """Load CSV via firewall, keep IT departments only, and optionally restrict to KNOWN."""
    assert_read_allowed(path, allow_locked_test=allow_locked_test)
    df = safe_read_csv(
        path,
        allow_locked_test=allow_locked_test,
        locked_dir=locked_dir,
        dtype={
            "email_id": str,
            "department": str,
            "novelty_split_tag": str,
            "sub_issue_id": str,
            "subject": str,
            "body": str,
        },
        keep_default_na=True,
    )
    it_mask = df["department"].isin(IT_DEPARTMENTS)
    excluded_non_it = int((~it_mask).sum())
    it_df = df.loc[it_mask].copy().reset_index(drop=True)
    if known_only and "novelty_split_tag" in it_df.columns:
        tags = it_df["novelty_split_tag"].fillna("KNOWN").astype(str).str.strip()
        if bool((tags != "KNOWN").any()):
            raise ValueError(
                f"Training split '{path}' must contain zero UNSEEN rows; found {int((tags != 'KNOWN').sum())}."
            )
    if len(it_df) == 0:
        raise ValueError(f"IT slice loaded from '{path}' is empty.")
    return it_df, excluded_non_it


def _compute_signal_bundle(
    *,
    eval_df: pd.DataFrame,
    X_eval: np.ndarray,
    clf_cal: ITDepartmentClassifier,
    clf_uncal: ITDepartmentClassifier,
    clusterer: SphericalKMeansClusterer,
    tau_nov: float,
    rule_engine: RuleEngine,
) -> dict[str, Any]:
    """Compute aligned P_cal, P_uncal, S_eff (Gate 1 guarded), R, sims, clusters, and rules."""
    m_subjs, m_bodies, _ = _preprocess_masked_pairs(eval_df)
    P_cal = clf_cal.predict_proba(X_eval)
    P_uncal = clf_uncal.predict_proba(X_eval)
    cluster_indices, max_sims = clusterer.predict_cluster_and_max_sim(X_eval)

    uniform_row = np.asarray([UNIFORM_DEPT_SUPPORT[d] for d in IT_DEPARTMENTS], dtype=np.float64)
    S_rows: list[np.ndarray] = []
    cluster_labels: list[str] = []
    for c_idx, sim in zip(cluster_indices.tolist(), max_sims.tolist()):
        meta = clusterer.cluster_metadata_[int(c_idx)]
        cluster_labels.append(meta.label_name)
        if float(sim) < float(tau_nov):
            S_rows.append(uniform_row.copy())
        else:
            S_rows.append(
                np.asarray([meta.laplace_support[d] for d in IT_DEPARTMENTS], dtype=np.float64)
            )
    S_eff = np.vstack(S_rows).astype(np.float64)

    rule_results = rule_engine.score_batch(m_subjs, m_bodies)
    R_mat = np.asarray(
        [[float(rr.r_scores[d]) for d in IT_DEPARTMENTS] for rr in rule_results],
        dtype=np.float64,
    )

    y_true = eval_df["department"].astype(str).tolist()
    novelty_tags = (
        eval_df["novelty_split_tag"].fillna("KNOWN").astype(str).str.strip().tolist()
        if "novelty_split_tag" in eval_df.columns
        else ["KNOWN"] * len(eval_df)
    )
    multi_flags = (
        eval_df["is_multi_issue"].fillna(0).astype(int).tolist()
        if "is_multi_issue" in eval_df.columns
        else [0] * len(eval_df)
    )

    return {
        "m_subjs": m_subjs,
        "m_bodies": m_bodies,
        "P_cal": P_cal,
        "P_uncal": P_uncal,
        "S_eff": S_eff,
        "R_mat": R_mat,
        "max_sims": max_sims,
        "cluster_indices": cluster_indices.tolist(),
        "cluster_labels": cluster_labels,
        "rule_results": rule_results,
        "y_true": y_true,
        "novelty_tags": novelty_tags,
        "multi_flags": multi_flags,
    }


def _plot_ablation_comparison(
    ablation_df: pd.DataFrame,
    out_path: Path,
    split_name: str,
    dpi: int = 300,
) -> Path:
    """Render 3-panel 300-DPI publication figure comparing all 7 models on known_it_only."""
    slice_name = "known_it_only" if "known_it_only" in set(ablation_df["eval_slice"]) else "all_it"
    sub = ablation_df.loc[ablation_df["eval_slice"] == slice_name].copy()
    models = sub["model_name"].tolist()
    x = np.arange(len(models))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.8))
    try:
        # Panel 1: Macro-F1
        f1_vals = sub["macro_f1"].to_numpy(dtype=np.float64)
        bars1 = axes[0].bar(x, f1_vals, color="#0072B2", edgecolor="#222222", linewidth=0.6)
        axes[0].set_title(f"Macro-F1 ↑ ({slice_name})", fontsize=11, fontweight="bold")
        axes[0].set_ylim(0.0, 1.05)
        for b, v in zip(bars1, f1_vals):
            axes[0].text(b.get_x() + b.get_width() / 2.0, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)

        # Panel 2: AURC
        aurc_vals = sub["aurc"].to_numpy(dtype=np.float64)
        bars2 = axes[1].bar(x, aurc_vals, color="#D55E00", edgecolor="#222222", linewidth=0.6)
        axes[1].set_title(f"AURC ↓ ({slice_name})", fontsize=11, fontweight="bold")
        axes[1].set_ylim(0.0, max(0.08, float(np.max(aurc_vals)) * 1.25))
        for b, v in zip(bars2, aurc_vals):
            axes[1].text(b.get_x() + b.get_width() / 2.0, v + float(np.max(aurc_vals)) * 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)

        # Panel 3: Brier & Adaptive ECE-15
        brier_vals = sub["brier"].to_numpy(dtype=np.float64)
        ece_vals = sub["ece_adaptive_15"].to_numpy(dtype=np.float64)
        w = 0.38
        axes[2].bar(x - w / 2.0, brier_vals, width=w, color="#009E73", edgecolor="#222222", linewidth=0.5, label="Brier ↓")
        axes[2].bar(x + w / 2.0, ece_vals, width=w, color="#CC79A7", edgecolor="#222222", linewidth=0.5, label="Adapt. ECE-15 ↓")
        axes[2].set_title(f"Calibration ↓ ({slice_name})", fontsize=11, fontweight="bold")
        axes[2].set_ylim(0.0, max(0.15, float(max(np.max(brier_vals), np.max(ece_vals))) * 1.28))
        axes[2].legend(loc="upper right", fontsize=8.0, frameon=True)

        for ax in axes:
            ax.set_xticks(x)
            ax.set_xticklabels(models, rotation=30, ha="right", fontsize=8.2)
            ax.grid(axis="y", linestyle="--", alpha=0.35)

        fig.suptitle(
            f"Experiment E3: 7-Model Composite Routing Ablation ({split_name})",
            fontsize=12.8,
            fontweight="bold",
            y=1.02,
        )
        fig.tight_layout()
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path


def run_e3_experiment(
    *,
    split: str = "val",
    allow_locked_test: bool = False,
    train_csv: Path = SPLITS_DIR / "train.csv",
    eval_csv: Path | None = None,
    classifier_artifact: Path = DEFAULT_MODELS_DIR / "e2_winner_classifier.joblib",
    clusterer_artifact: Path = DEFAULT_MODELS_DIR / "e5_clusterer.joblib",
    novelty_artifact: Path = DEFAULT_MODELS_DIR / "e5_novelty_gate.json",
    rules_path: Path = DEFAULT_RULES_PATH,
    locked_val_metadata: Path | None = None,
    out_tables_dir: Path = RESULTS_TABLES_DIR,
    out_figures_dir: Path = RESULTS_FIGURES_DIR,
    cache_dir: Path = PROCESSED_DIR / "embedding_cache",
    step: float = 0.05,
    f1_tolerance: float = 0.005,
    n_bootstrap_stats: int = 1000,
    n_bootstrap_stability: int = 200,
    seed: int = DEFAULT_SEED,
    embedder: MiniLMEmbedder | None = None,
    locked_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute Experiment E3 end-to-end with strict val/test anti-peeking firewall."""
    if split not in ("val", "test"):
        raise ValueError(f"Unsupported split '{split}'; expected 'val' or 'test'")
    if split == "test" and not allow_locked_test:
        raise PermissionError("Refusing to run E3 on locked test split without --allow-locked-test")
    if split == "test" and locked_val_metadata is None:
        raise ValueError(
            "Locked test run requires --locked-val-metadata; retuning CRS weights on test is forbidden."
        )

    set_global_seed(seed)
    resolved_eval_csv = (
        eval_csv
        if eval_csv is not None
        else ((SPLITS_DIR / "val.csv") if split == "val" else (LOCKED_TEST_DIR / "test_balanced.csv"))
    )
    resolved_locked_dir = LOCKED_TEST_DIR if locked_dir is None else locked_dir

    train_df, train_excl = _load_it_split(
        Path(train_csv), allow_locked_test=False, locked_dir=resolved_locked_dir, known_only=True
    )
    eval_df, eval_excl = _load_it_split(
        Path(resolved_eval_csv),
        allow_locked_test=allow_locked_test,
        locked_dir=resolved_locked_dir,
        known_only=False,
    )

    _, _, train_texts = _preprocess_masked_pairs(train_df)
    _, _, eval_texts = _preprocess_masked_pairs(eval_df)

    active_embedder = MiniLMEmbedder(cache_dir=cache_dir) if embedder is None else embedder
    X_train = active_embedder.encode(train_texts, cache_tag="e3_v1_masked_it_train")
    X_eval = active_embedder.encode(eval_texts, cache_tag=f"e3_v1_masked_it_{split}")

    clf_cal = ITDepartmentClassifier.load(classifier_artifact, embedder=active_embedder)
    clusterer = SphericalKMeansClusterer.load(clusterer_artifact)
    novelty_gate = NoveltyGate.load_json(novelty_artifact, centroids=clusterer.centroids_)
    rule_engine = RuleEngine(rules_path=rules_path)
    tau_nov = float(novelty_gate.tau_nov)

    # Fit uncalibrated LinearSVC baseline strictly on Train IT embeddings for honest P_uncal row
    clf_uncal = ITDepartmentClassifier(model_type="linear_svm_uncal", C=clf_cal.C, seed=seed)
    clf_uncal.fit(X_train, train_df["department"].astype(str).tolist())

    bundle = _compute_signal_bundle(
        eval_df=eval_df,
        X_eval=X_eval,
        clf_cal=clf_cal,
        clf_uncal=clf_uncal,
        clusterer=clusterer,
        tau_nov=tau_nov,
        rule_engine=rule_engine,
    )

    y_true = bundle["y_true"]
    P_cal = bundle["P_cal"]
    P_uncal = bundle["P_uncal"]
    S_eff = bundle["S_eff"]
    R_mat = bundle["R_mat"]
    max_sims = bundle["max_sims"]
    cluster_indices = bundle["cluster_indices"]
    cluster_labels = bundle["cluster_labels"]
    rule_results: list[RuleScoreResult] = bundle["rule_results"]
    novelty_tags: list[str] = bundle["novelty_tags"]
    multi_flags: list[int] = bundle["multi_flags"]

    known_mask = np.asarray([t == "KNOWN" for t in novelty_tags], dtype=bool)
    n_known = int(np.sum(known_mask))
    n_unseen = int(np.sum(~known_mask))

    # Weight tuning (val ONLY) vs frozen load (test)
    if split == "val":
        wt_ps = tune_crs_weights(
            y_true, P_cal, S_eff, R_mat, max_sims, cluster_indices, rule_results,
            tau_nov=tau_nov, novelty_tags=novelty_tags, step=step, f1_tolerance=f1_tolerance, fixed_gamma=0.0,
        )
        wt_pr = tune_crs_weights(
            y_true, P_cal, S_eff, R_mat, max_sims, cluster_indices, rule_results,
            tau_nov=tau_nov, novelty_tags=novelty_tags, step=step, f1_tolerance=f1_tolerance, fixed_beta=0.0,
        )
        wt_full = tune_crs_weights(
            y_true, P_cal, S_eff, R_mat, max_sims, cluster_indices, rule_results,
            tau_nov=tau_nov, novelty_tags=novelty_tags, step=step, f1_tolerance=f1_tolerance,
        )
        w_ps = wt_ps.best_weights
        w_pr = wt_pr.best_weights
        w_full = wt_full.best_weights
        weights_source = "TUNED_ON_VAL"
        grid_df = wt_full.grid_results_df
        selection_slice = wt_full.selection_slice

        stab_step = max(step, 0.10)
        stability = audit_weight_stability(
            y_true, P_cal, S_eff, R_mat, max_sims, cluster_indices, rule_results,
            tau_nov=tau_nov, novelty_tags=novelty_tags, step=stab_step,
            f1_tolerance=f1_tolerance, n_bootstrap=n_bootstrap_stability, seed=seed,
        )
        stab_df = stability.bootstrap_weights_df
        stab_summary = stability.to_summary_dict()
    else:
        assert locked_val_metadata is not None
        meta_val = json.loads(Path(locked_val_metadata).read_text(encoding="utf-8"))
        w_ps = tuple(float(x) for x in meta_val["weights"]["P_plus_S"])  # type: ignore[assignment]
        w_pr = tuple(float(x) for x in meta_val["weights"]["P_plus_R"])  # type: ignore[assignment]
        w_full = tuple(float(x) for x in meta_val["weights"]["Full_CRS"])  # type: ignore[assignment]
        weights_source = "FROZEN_FROM_VAL_METADATA"
        grid_df = pd.DataFrame(columns=["alpha", "beta", "gamma", "macro_f1", "aurc", "is_pareto", "is_selected"])
        selection_slice = str(meta_val.get("selection_slice", "known_it_only"))
        stability = None
        stab_df = pd.DataFrame(columns=["resample_id", "alpha", "beta", "gamma", "in_aurc", "oob_aurc", "in_f1", "oob_f1"])
        stab_summary = {"status": "frozen_from_val"}

    model_specs: list[tuple[str, tuple[float, float, float], np.ndarray]] = [
        ("R_only", (0.0, 0.0, 1.0), P_cal),
        ("S_only", (0.0, 1.0, 0.0), P_cal),
        ("P_uncal", (1.0, 0.0, 0.0), P_uncal),
        ("P_only", (1.0, 0.0, 0.0), P_cal),
        ("P_plus_S", w_ps, P_cal),
        ("P_plus_R", w_pr, P_cal),
        ("Full_CRS", w_full, P_cal),
    ]

    # Route every model through the single CompositeRouter engine
    ablation_rows: list[dict[str, Any]] = []
    full_decisions_by_model: dict[str, list[Any]] = {}
    crs_mat_by_model: dict[str, np.ndarray] = {}
    for m_name, (a, b, g), p_mat in model_specs:
        cfg = RoutingConfig(
            alpha=float(a), beta=float(b), gamma=float(g),
            tau_nov=tau_nov, tau_conf=0.60, tau_margin=0.15,
            enable_gate4_conflict=(m_name in ("P_plus_S", "P_plus_R", "Full_CRS")),
            config_version=f"e3_{m_name}",
        )
        router = CompositeRouter(None, None, rule_engine, config=cfg)
        decs = router.route_batch_from_matrices(
            p_mat, S_eff, R_mat, max_sims, cluster_indices, rule_results, cluster_labels=cluster_labels
        )
        full_decisions_by_model[m_name] = decs
        crs_mat = np.asarray(
            [[float(d.crs_scores[dept]) for dept in IT_DEPARTMENTS] for d in decs],
            dtype=np.float64,
        )
        crs_mat_by_model[m_name] = crs_mat

        slices: list[tuple[str, np.ndarray]] = [("all_it", np.ones(len(y_true), dtype=bool))]
        if n_known > 0 and n_unseen > 0:
            slices.append(("known_it_only", known_mask))
        elif n_known > 0:
            slices.append(("known_it_only", known_mask))

        for sl_name, sl_mask in slices:
            idx_list = np.where(sl_mask)[0].tolist()
            y_sl = [y_true[i] for i in idx_list]
            d_sl = [decs[i] for i in idx_list]
            c_sl = crs_mat[sl_mask]
            preds_sl = [d.routed_dept for d in d_sl]
            correct_sl = [1 if p == yt else 0 for p, yt in zip(preds_sl, y_sl)]
            conf_sl = extract_confidence_scores(d_sl, confidence_key="top1_crs")
            rc_sl = compute_risk_coverage(correct_sl, conf_sl, coverage_targets=(1.0,))
            cal_sl = compute_crs_calibration_suite(y_sl, c_sl)
            aurc_skill = (
                float(1.0 - (rc_sl.e_aurc / (rc_sl.full_coverage_risk - rc_sl.oracle_aurc)))
                if (rc_sl.full_coverage_risk - rc_sl.oracle_aurc) > 1e-12
                else 0.0
            )
            ev_sl = evaluate_routing_decisions(y_sl, d_sl)
            ablation_rows.append(
                {
                    "eval_slice": sl_name,
                    "model_name": m_name,
                    "alpha": float(a),
                    "beta": float(b),
                    "gamma": float(g),
                    "n_samples": int(len(y_sl)),
                    "macro_f1": float(ev_sl["overall_macro_f1"]),
                    "accuracy": float(ev_sl["overall_accuracy"]),
                    "aurc": float(rc_sl.aurc),
                    "oracle_aurc": float(rc_sl.oracle_aurc),
                    "e_aurc": float(rc_sl.e_aurc),
                    "aurc_skill": aurc_skill,
                    "brier": float(cal_sl["brier_score"]),
                    "bss": cal_sl["brier_skill_score"],
                    "log_loss": float(cal_sl["log_loss"]),
                    "ece_10": float(cal_sl["ece_fixed_10"]),
                    "ece_adaptive_15": float(cal_sl["ece_adaptive_15"]),
                    "overconfidence_gap": float(cal_sl["overconfidence_gap"]),
                }
            )
    ablation_df = pd.DataFrame(ablation_rows)

    # Leave-One-Gate-Out Waterfall Ablation (Full_CRS weights fixed)
    cost_spec = OperationalCostSpec()
    gate_ablation_specs = [
        ("No_Gate1_Novelty", {"enable_gate1_novelty": False, "tau_conf": 0.60, "tau_margin": 0.15, "enable_gate4_conflict": True}),
        ("No_Gate2_Conf", {"enable_gate1_novelty": True, "tau_conf": 0.0, "tau_margin": 0.15, "enable_gate4_conflict": True}),
        ("No_Gate3_Margin", {"enable_gate1_novelty": True, "tau_conf": 0.60, "tau_margin": 0.0, "enable_gate4_conflict": True}),
        ("No_Gate4_Conflict", {"enable_gate1_novelty": True, "tau_conf": 0.60, "tau_margin": 0.15, "enable_gate4_conflict": False}),
        ("Full_5Stage", {"enable_gate1_novelty": True, "tau_conf": 0.60, "tau_margin": 0.15, "enable_gate4_conflict": True}),
    ]
    gate_ablation_rows: list[dict[str, Any]] = []
    for variant, ov in gate_ablation_specs:
        g_cfg = RoutingConfig(alpha=float(w_full[0]), beta=float(w_full[1]), gamma=float(w_full[2]), tau_nov=tau_nov, **ov)
        g_decs = CompositeRouter(None, None, rule_engine, config=g_cfg).route_batch_from_matrices(
            P_cal, S_eff, R_mat, max_sims, cluster_indices, rule_results, cluster_labels=cluster_labels
        )
        ev = evaluate_routing_decisions(
            y_true, g_decs, novelty_tags=novelty_tags, is_multi_issue_flags=multi_flags, cost_spec=cost_spec
        )
        nb = ev.get("novelty_breakdown", {})
        mb = ev.get("multi_issue_breakdown", {})
        gate_ablation_rows.append(
            {
                "variant": variant,
                "n_total": int(ev["n_total"]),
                "known_coverage": nb.get("known_auto_coverage"),
                "known_sel_acc": nb.get("known_selective_accuracy"),
                "overall_coverage": float(ev["auto_route_coverage"]),
                "overall_sel_acc": ev["selective_accuracy"],
                "selective_risk_ucb_95": ev["selective_risk_ucb_95"],
                "unseen_catch_rate": nb.get("unseen_catch_rate"),
                "unseen_gate1_recall": nb.get("unseen_gate1_recall"),
                "unseen_gate2_to_4_rescue_count": nb.get("unseen_gate2_to_4_rescue_count"),
                "multi_issue_caught_rate": mb.get("multi_issue_caught_rate"),
                "eoc_per_1000": float(ev["operational_cost"]["eoc_per_1000"]),
            }
        )
    gate_ablation_df = pd.DataFrame(gate_ablation_rows)

    # Multi-Uncertainty Ranking Benchmark on P_only and Full_CRS (known_it_only if present)
    sl_idx = np.where(known_mask)[0].tolist() if n_known > 0 else list(range(len(y_true)))
    unc_rows: list[dict[str, Any]] = []
    for m_name in ("P_only", "Full_CRS"):
        decs_sl = [full_decisions_by_model[m_name][i] for i in sl_idx]
        corr_sl = [1 if d.routed_dept == y_true[i] else 0 for i, d in zip(sl_idx, decs_sl)]
        for ckey in sorted(VALID_CONFIDENCE_KEYS):
            cvec = extract_confidence_scores(decs_sl, confidence_key=ckey)
            rc = compute_risk_coverage(corr_sl, cvec, coverage_targets=(1.0,))
            denom = rc.full_coverage_risk - rc.oracle_aurc
            skill = float(1.0 - (rc.e_aurc / denom)) if denom > 1e-12 else 0.0
            unc_rows.append(
                {
                    "model_name": m_name,
                    "confidence_key": ckey,
                    "n_samples": int(len(sl_idx)),
                    "aurc": float(rc.aurc),
                    "oracle_aurc": float(rc.oracle_aurc),
                    "e_aurc": float(rc.e_aurc),
                    "aurc_skill": skill,
                }
            )
    unc_df = pd.DataFrame(unc_rows)

    # Deterministic Rule-Signal Diagnostic Audit
    n_eval = len(rule_results)
    n_fired = sum(1 for rr in rule_results if rr.has_any_match)
    n_strong = sum(1 for rr in rule_results if rr.has_strong_signal)
    n_conflict = sum(1 for rr in rule_results if rr.is_multi_dept_rule_conflict)
    fired_correct = sum(
        1 for rr, yt in zip(rule_results, y_true) if rr.has_any_match and rr.dominant_dept == yt
    )
    per_dept_hits = {
        d: int(sum(1 for rr in rule_results if any(m.department == d for m in rr.matched_rules)))
        for d in IT_DEPARTMENTS
    }
    rule_diag = _json_clean(
        {
            "rules_version": rule_engine.version,
            "rules_sha256": rule_engine.rules_sha256,
            "n_eval": n_eval,
            "pct_any_rule_fired": float(100.0 * n_fired / n_eval),
            "pct_strong_signal": float(100.0 * n_strong / n_eval),
            "pct_multi_dept_conflict": float(100.0 * n_conflict / n_eval),
            "mean_fired_rules_per_ticket": float(sum(len(rr.matched_rules) for rr in rule_results) / n_eval),
            "rule_only_accuracy_on_fired": (float(fired_correct / n_fired) if n_fired > 0 else None),
            "zero_match_fallback_rate": float((n_eval - n_fired) / n_eval),
            "tickets_with_rule_hit_by_dept": per_dept_hits,
        }
    )

    # Pairwise Statistical Significance Matrix (Full_CRS vs every other model on sl_idx)
    y_stat = [y_true[i] for i in sl_idx]
    decs_full_s = [full_decisions_by_model["Full_CRS"][i] for i in sl_idx]
    preds_full_s = [d.routed_dept for d in decs_full_s]
    conf_full_s = [float(d.top1_crs) for d in decs_full_s]
    proba_full_s = crs_mat_by_model["Full_CRS"][sl_idx]

    baselines = ["R_only", "S_only", "P_uncal", "P_only", "P_plus_S", "P_plus_R"]
    stat_rows: list[dict[str, Any]] = []
    for base_name in baselines:
        decs_b = [full_decisions_by_model[base_name][i] for i in sl_idx]
        preds_b = [d.routed_dept for d in decs_b]
        conf_b = [float(d.top1_crs) for d in decs_b]
        proba_b = crs_mat_by_model[base_name][sl_idx]
        mc = mcnemar_exact_test(y_stat, preds_full_s, preds_b, model_a_name="Full_CRS", model_b_name=base_name)
        row_dict: dict[str, Any] = {
            "baseline_model": base_name,
            "n_samples": int(len(y_stat)),
            "mcnemar_b": int(mc.a_correct_b_wrong),
            "mcnemar_c": int(mc.a_wrong_b_correct),
            "mcnemar_p_exact": float(mc.p_value_exact),
        }
        for metric in ("macro_f1", "aurc", "e_aurc", "brier", "log_loss"):
            bs = paired_bootstrap_metric_diff(
                y_stat, preds_full_s, conf_full_s, preds_b, conf_b,
                metric=metric,
                proba_a=proba_full_s if metric in ("brier", "log_loss") else None,
                proba_b=proba_b if metric in ("brier", "log_loss") else None,
                model_a_name="Full_CRS",
                model_b_name=base_name,
                n_bootstrap=n_bootstrap_stats,
                seed=seed,
            )
            row_dict[f"delta_{metric}"] = float(bs.delta_a_minus_b)
            row_dict[f"ci95_low_{metric}"] = float(bs.ci_low)
            row_dict[f"ci95_high_{metric}"] = float(bs.ci_high)
            row_dict[f"p_{metric}"] = float(bs.p_value_two_sided)
        stat_rows.append(row_dict)

    # Apply Holm-Bonferroni adjustment across the 6 comparisons per test family
    for p_col in ("mcnemar_p_exact", "p_macro_f1", "p_aurc", "p_e_aurc", "p_brier", "p_log_loss"):
        adj = holm_bonferroni_adjust([float(r[p_col]) for r in stat_rows])
        adj_col = p_col.replace("p_", "p_holm_") if p_col.startswith("p_") else "mcnemar_p_holm"
        for r, ap in zip(stat_rows, adj):
            r[adj_col] = float(ap)
    stats_df = pd.DataFrame(stat_rows)

    # Persist all tables, JSONs, Markdown, and 300-DPI figures
    out_tables_dir.mkdir(parents=True, exist_ok=True)
    out_figures_dir.mkdir(parents=True, exist_ok=True)

    ablation_df.to_csv(out_tables_dir / f"e3_ablation_summary_{split}.csv", index=False, lineterminator="\n")
    grid_df.to_csv(out_tables_dir / f"e3_simplex_grid_{split}.csv", index=False, lineterminator="\n")
    stab_df.to_csv(out_tables_dir / f"e3_weight_stability_{split}.csv", index=False, lineterminator="\n")
    gate_ablation_df.to_csv(out_tables_dir / f"e3_gate_ablation_{split}.csv", index=False, lineterminator="\n")
    unc_df.to_csv(out_tables_dir / f"e3_uncertainty_ranking_{split}.csv", index=False, lineterminator="\n")
    stats_df.to_csv(out_tables_dir / f"e3_pairwise_stats_{split}.csv", index=False, lineterminator="\n")
    (out_tables_dir / f"e3_rule_diagnostics_{split}.json").write_text(
        json.dumps(rule_diag, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    simplex_fig_path = out_figures_dir / f"e3_simplex_stability_{split}.png"
    if not grid_df.empty:
        plot_simplex_stability_landscape(
            grid_df,
            simplex_fig_path,
            metric_col="aurc",
            title=f"CRS Weight Simplex & Bootstrap Stability ({split})",
            highlight_points={
                "P-only": (1.0, 0.0, 0.0),
                "R-only": (0.0, 0.0, 1.0),
                "P+S": w_ps,
                "P+R": w_pr,
            },
            stability_result=stability,
        )
    ablation_fig_path = _plot_ablation_comparison(
        ablation_df, out_figures_dir / f"e3_ablation_comparison_{split}.png", split_name=split
    )

    metadata = _json_clean(
        {
            "split": split,
            "weights_source": weights_source,
            "selection_slice": selection_slice,
            "seed": int(seed),
            "step": float(step),
            "f1_tolerance": float(f1_tolerance),
            "n_train_it": int(len(train_df)),
            "n_train_excluded_non_it": int(train_excl),
            "n_eval_it": int(len(eval_df)),
            "n_eval_excluded_non_it": int(eval_excl),
            "n_eval_known": int(n_known),
            "n_eval_unseen": int(n_unseen),
            "tau_nov": float(tau_nov),
            "rules_version": rule_engine.version,
            "rules_sha256": rule_engine.rules_sha256,
            "weights": {
                "P_plus_S": list(w_ps),
                "P_plus_R": list(w_pr),
                "Full_CRS": list(w_full),
            },
            "weight_stability": stab_summary,
            "rule_diagnostics": rule_diag,
            "artifacts": {
                "classifier_artifact": str(classifier_artifact),
                "clusterer_artifact": str(clusterer_artifact),
                "novelty_artifact": str(novelty_artifact),
                "simplex_figure": str(simplex_fig_path),
                "ablation_figure": str(ablation_fig_path),
            },
            "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        }
    )
    (out_tables_dir / f"e3_metadata_{split}.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    summary_lines = [
        f"# Experiment E3 Summary (`split={split}`)",
        "",
        f"- **Weights Source:** `{weights_source}` | **Selection Slice:** `{selection_slice}` | **Seed:** `{seed}`",
        f"- **Train IT:** `{len(train_df)}` | **Eval IT:** `{len(eval_df)}` (`KNOWN={n_known}`, `UNSEEN={n_unseen}`)",
        f"- **Frozen `tau_nov`:** `{tau_nov:.4f}` | **Rules SHA-256:** `{rule_engine.rules_sha256[:16]}...`",
        f"- **Selected Weights:** `P+S={w_ps}`, `P+R={w_pr}`, `Full_CRS={w_full}`",
        "",
        "## 7-Model Ablation Comparison",
        "",
        _df_to_md(ablation_df[["eval_slice", "model_name", "alpha", "beta", "gamma", "macro_f1", "accuracy", "aurc", "e_aurc", "brier", "log_loss", "ece_10", "ece_adaptive_15"]]),
        "",
        "## Leave-One-Gate-Out Waterfall Ablation",
        "",
        _df_to_md(gate_ablation_df),
        "",
        "## Multi-Uncertainty Ranking Benchmark",
        "",
        _df_to_md(unc_df),
        "",
        "## Pairwise Statistical Significance (`Full_CRS` vs Baselines)",
        "",
        _df_to_md(stats_df[["baseline_model", "delta_macro_f1", "p_holm_macro_f1", "delta_aurc", "p_holm_aurc", "delta_brier", "p_holm_brier", "mcnemar_b", "mcnemar_c", "mcnemar_p_holm"]]),
        "",
    ]
    (out_tables_dir / f"e3_summary_{split}.md").write_text("\n".join(summary_lines), encoding="utf-8")
    return metadata


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Experiment E3: CRS Ablation, Stability & Significance.")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--allow-locked-test", action="store_true", default=False)
    parser.add_argument("--train-csv", type=Path, default=SPLITS_DIR / "train.csv")
    parser.add_argument("--eval-csv", type=Path, default=None)
    parser.add_argument("--classifier-artifact", type=Path, default=DEFAULT_MODELS_DIR / "e2_winner_classifier.joblib")
    parser.add_argument("--clusterer-artifact", type=Path, default=DEFAULT_MODELS_DIR / "e5_clusterer.joblib")
    parser.add_argument("--novelty-artifact", type=Path, default=DEFAULT_MODELS_DIR / "e5_novelty_gate.json")
    parser.add_argument("--rules-path", type=Path, default=DEFAULT_RULES_PATH)
    parser.add_argument("--locked-val-metadata", type=Path, default=None)
    parser.add_argument("--out-tables-dir", type=Path, default=RESULTS_TABLES_DIR)
    parser.add_argument("--out-figures-dir", type=Path, default=RESULTS_FIGURES_DIR)
    parser.add_argument("--cache-dir", type=Path, default=PROCESSED_DIR / "embedding_cache")
    parser.add_argument("--step", type=float, default=0.05)
    parser.add_argument("--f1-tolerance", type=float, default=0.005)
    parser.add_argument("--n-bootstrap-stats", type=int, default=1000)
    parser.add_argument("--n-bootstrap-stability", type=int, default=200)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        meta = run_e3_experiment(
            split=args.split,
            allow_locked_test=args.allow_locked_test,
            train_csv=args.train_csv,
            eval_csv=args.eval_csv,
            classifier_artifact=args.classifier_artifact,
            clusterer_artifact=args.clusterer_artifact,
            novelty_artifact=args.novelty_artifact,
            rules_path=args.rules_path,
            locked_val_metadata=args.locked_val_metadata,
            out_tables_dir=args.out_tables_dir,
            out_figures_dir=args.out_figures_dir,
            cache_dir=args.cache_dir,
            step=args.step,
            f1_tolerance=args.f1_tolerance,
            n_bootstrap_stats=args.n_bootstrap_stats,
            n_bootstrap_stability=args.n_bootstrap_stability,
            seed=args.seed,
        )
    except (PermissionError, ValueError, FileNotFoundError) as exc:
        print(f"E3 ERROR ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 1
    print(
        f"E3 COMPLETE ({meta['split']}, source={meta['weights_source']}): "
        f"Full_CRS={meta['weights']['Full_CRS']} | P+S={meta['weights']['P_plus_S']} | P+R={meta['weights']['P_plus_R']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
