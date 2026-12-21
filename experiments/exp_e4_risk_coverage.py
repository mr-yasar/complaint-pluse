"""Experiment E4: Risk-Coverage, Cost-Sensitive SLA Gates, Unseen Rescue & Production Config Lock."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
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
from core.clustering import SphericalKMeansClusterer
from core.embedder import MiniLMEmbedder
from core.novelty import NoveltyGate
from core.router import (
    GATE_1_NOVELTY,
    GATE_2_LOW_CONFIDENCE,
    GATE_3_LOW_MARGIN,
    GATE_4_CONFLICT,
    GATE_5_AUTO_ROUTE,
    CompositeRouter,
    RoutingConfig,
)
from core.routing_eval import (
    ALL_GATE_STAGES,
    OperationalCostSpec,
    clopper_pearson_risk_bounds,
    compute_operational_cost,
    compute_risk_coverage,
    evaluate_routing_decisions,
    extract_confidence_scores,
    paired_bootstrap_metric_diff,
    plot_cost_coverage_pareto,
    plot_risk_coverage_curves,
    tune_gate_thresholds,
)
from core.rules import DEFAULT_RULES_PATH, RuleEngine
from core.seeds import DEFAULT_SEED, set_global_seed
from experiments.exp_e3_ablations import (
    DEFAULT_MODELS_DIR,
    _compute_signal_bundle,
    _df_to_md,
    _json_clean,
    _load_it_split,
    _preprocess_masked_pairs,
)

E4_COVERAGE_TARGETS: tuple[float, ...] = (0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00)
E4_ACCURACY_TARGETS: tuple[float, ...] = (0.90, 0.92, 0.95, 0.97, 0.98)

COST_REGIMES: tuple[tuple[str, OperationalCostSpec], ...] = (
    ("Mild", OperationalCostSpec(cost_correct_auto=0.0, cost_human_review=1.0, cost_wrong_auto_known=5.0, cost_unseen_auto_leak=7.5)),
    ("Default", OperationalCostSpec(cost_correct_auto=0.0, cost_human_review=1.0, cost_wrong_auto_known=10.0, cost_unseen_auto_leak=15.0)),
    ("Strict", OperationalCostSpec(cost_correct_auto=0.0, cost_human_review=1.0, cost_wrong_auto_known=20.0, cost_unseen_auto_leak=30.0)),
    ("Critical_SLA", OperationalCostSpec(cost_correct_auto=0.0, cost_human_review=1.0, cost_wrong_auto_known=50.0, cost_unseen_auto_leak=75.0)),
)

_RAW_PII_SANITY_RE = re.compile(
    r"(?:\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    r"|\beyJ[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]{6,}\b"
    r"|\b(?:ghp_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16})\b"
    r"|\+91[\s.-]?[6-9]\d{4}[\s.-]?\d{5})"
)


def _plot_known_vs_unseen_waterfall(
    y_true: list[str],
    decisions: list[Any],
    novelty_tags: list[str],
    eval_report: dict[str, Any],
    out_path: Path,
    split_name: str,
    dpi: int = 300,
) -> Path:
    """Render 300-DPI grouped bar chart comparing KNOWN vs UNSEEN across all 5 gates."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    known_counts = {g: 0 for g in ALL_GATE_STAGES}
    unseen_counts = {g: 0 for g in ALL_GATE_STAGES}
    for d, tag in zip(decisions, novelty_tags):
        if str(tag).strip() == "KNOWN":
            known_counts[d.gate_stage] += 1
        else:
            unseen_counts[d.gate_stage] += 1

    labels = [
        "Gate 1: Novelty\n(EMERGING)",
        "Gate 2: Low Conf\n(REVIEW)",
        "Gate 3: Low Margin\n(REVIEW)",
        "Gate 4: Conflict\n(REVIEW)",
        "Gate 5: Consensus\n(AUTO_ROUTED)",
    ]
    k_vals = [known_counts[g] for g in ALL_GATE_STAGES]
    u_vals = [unseen_counts[g] for g in ALL_GATE_STAGES]
    y_pos = np.arange(len(labels))
    bar_h = 0.36

    fig, ax = plt.subplots(figsize=(9.0, 5.4))
    try:
        b_k = ax.barh(y_pos - bar_h / 2.0, k_vals, height=bar_h, color="#0072B2", edgecolor="#222222", linewidth=0.6, label=f"KNOWN (n={sum(k_vals)})")
        b_u = ax.barh(y_pos + bar_h / 2.0, u_vals, height=bar_h, color="#D55E00", edgecolor="#222222", linewidth=0.6, label=f"UNSEEN (n={sum(u_vals)})")
        x_max = max(max(k_vals, default=1), max(u_vals, default=1), 1)
        for bar, val in zip(b_k, k_vals):
            ax.text(bar.get_width() + x_max * 0.015, bar.get_y() + bar.get_height() / 2.0, str(val), va="center", fontsize=8.5, color="#004C78", fontweight="bold")
        for bar, val in zip(b_u, u_vals):
            ax.text(bar.get_width() + x_max * 0.015, bar.get_y() + bar.get_height() / 2.0, str(val), va="center", fontsize=8.5, color="#8C3B00", fontweight="bold")

        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=9.0)
        ax.invert_yaxis()
        ax.set_xlabel("Ticket Count", fontsize=10.2)
        ax.set_xlim(0, x_max * 1.22)
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        ax.legend(loc="lower right", fontsize=9.0, frameon=True)

        nb = eval_report.get("novelty_breakdown", {})
        sel_acc = nb.get("known_selective_accuracy")
        k_cov = nb.get("known_auto_coverage")
        u_catch = nb.get("unseen_catch_rate")
        kpi = (
            f"KNOWN Auto-Cov={f'{k_cov:.1%}' if k_cov is not None else 'N/A'} | "
            f"KNOWN Sel-Acc={f'{sel_acc:.1%}' if sel_acc is not None else 'N/A'} | "
            f"UNSEEN Total Catch={f'{u_catch:.1%}' if u_catch is not None else 'N/A'} | "
            f"EOC/1k={eval_report['operational_cost']['eoc_per_1000']:.0f}"
        )
        ax.set_title(f"5-Stage Routing Gate Waterfall — KNOWN vs UNSEEN ({split_name})\n{kpi}", fontsize=11.0, fontweight="bold", pad=12)
        fig.tight_layout()
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path


def run_e4_experiment(
    *,
    split: str = "val",
    allow_locked_test: bool = False,
    e3_metadata_path: Path = RESULTS_TABLES_DIR / "e3_metadata_val.json",
    train_csv: Path = SPLITS_DIR / "train.csv",
    eval_csv: Path | None = None,
    classifier_artifact: Path = DEFAULT_MODELS_DIR / "e2_winner_classifier.joblib",
    clusterer_artifact: Path = DEFAULT_MODELS_DIR / "e5_clusterer.joblib",
    novelty_artifact: Path = DEFAULT_MODELS_DIR / "e5_novelty_gate.json",
    rules_path: Path = DEFAULT_RULES_PATH,
    locked_routing_config: Path | None = None,
    save_routing_config: Path | None = DEFAULT_MODELS_DIR / "e4_routing_config.json",
    target_selective_accuracy: float = 0.95,
    target_ucb_accuracy: float = 0.88,
    min_coverage: float = 0.50,
    min_dept_coverage: float = 0.25,
    max_unseen_leakage: float = 0.50,
    out_tables_dir: Path = RESULTS_TABLES_DIR,
    out_figures_dir: Path = RESULTS_FIGURES_DIR,
    cache_dir: Path = PROCESSED_DIR / "embedding_cache",
    seed: int = DEFAULT_SEED,
    embedder: MiniLMEmbedder | None = None,
    locked_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute Experiment E4 end-to-end with strict anti-peeking config locking."""
    if split not in ("val", "test"):
        raise ValueError(f"Unsupported split '{split}'; expected 'val' or 'test'")
    if split == "test" and not allow_locked_test:
        raise PermissionError("Refusing to run E4 on locked test split without --allow-locked-test")
    if split == "test" and locked_routing_config is None:
        raise ValueError(
            "Locked test run requires --locked-routing-config; retuning gates on test is forbidden."
        )

    set_global_seed(seed)
    resolved_eval_csv = (
        eval_csv
        if eval_csv is not None
        else ((SPLITS_DIR / "val.csv") if split == "val" else (LOCKED_TEST_DIR / "test_balanced.csv"))
    )
    resolved_locked_dir = LOCKED_TEST_DIR if locked_dir is None else locked_dir

    e3_meta = json.loads(Path(e3_metadata_path).read_text(encoding="utf-8"))
    w_full = tuple(float(x) for x in e3_meta["weights"]["Full_CRS"])
    w_ps = tuple(float(x) for x in e3_meta["weights"]["P_plus_S"])
    w_pr = tuple(float(x) for x in e3_meta["weights"]["P_plus_R"])
    tau_nov = float(e3_meta["tau_nov"])

    train_df, _ = _load_it_split(
        Path(train_csv), allow_locked_test=False, locked_dir=resolved_locked_dir, known_only=True
    )
    eval_df, _ = _load_it_split(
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
    if not math.isclose(float(novelty_gate.tau_nov), tau_nov, abs_tol=1e-9):
        raise ValueError(
            f"tau_nov mismatch: e3_metadata={tau_nov} vs novelty_gate={novelty_gate.tau_nov}"
        )
    rule_engine = RuleEngine(rules_path=rules_path)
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
    S_eff = bundle["S_eff"]
    R_mat = bundle["R_mat"]
    max_sims = bundle["max_sims"]
    cluster_indices = bundle["cluster_indices"]
    cluster_labels = bundle["cluster_labels"]
    rule_results = bundle["rule_results"]
    novelty_tags: list[str] = bundle["novelty_tags"]
    multi_flags: list[int] = bundle["multi_flags"]
    m_bodies: list[str] = bundle["m_bodies"]

    default_cost = OperationalCostSpec()
    known_mask = np.asarray([t == "KNOWN" for t in novelty_tags], dtype=bool)
    unseen_mask = ~known_mask

    # Gate tuning (val ONLY) vs frozen load (test)
    if split == "val":
        base_cfg = RoutingConfig(
            alpha=float(w_full[0]), beta=float(w_full[1]), gamma=float(w_full[2]), tau_nov=tau_nov
        )
        gt = tune_gate_thresholds(
            y_true, P_cal, S_eff, R_mat, max_sims, cluster_indices, rule_results,
            base_config=base_cfg,
            target_selective_accuracy=target_selective_accuracy,
            min_coverage=min_coverage,
            max_unseen_leakage=max_unseen_leakage,
            novelty_tags=novelty_tags,
            is_multi_issue_flags=multi_flags,
            rule_engine=rule_engine,
        )
        locked_cfg = RoutingConfig(
            alpha=float(w_full[0]),
            beta=float(w_full[1]),
            gamma=float(w_full[2]),
            tau_nov=gt.frozen_tau_nov,
            tau_conf=gt.best_tau_conf,
            tau_margin=gt.best_tau_margin,
            tau_multi_margin=gt.best_tau_multi_margin,
            config_version="e4_production_v1",
        )
        selection_tier = gt.selection_tier
        used_fallback = gt.used_fallback
        config_source = "TUNED_ON_VAL"

        # Enrich sweep_df with exact EOC/1,000 for cost-coverage Pareto plot
        sweep_df = gt.sweep_df.copy()
        eoc_col: list[float] = []
        for row in sweep_df.itertuples(index=False):
            c_tmp = RoutingConfig(
                alpha=float(w_full[0]), beta=float(w_full[1]), gamma=float(w_full[2]),
                tau_nov=tau_nov, tau_conf=float(row.tau_conf), tau_margin=float(row.tau_margin),
                tau_multi_margin=gt.best_tau_multi_margin,
            )
            d_tmp = CompositeRouter(None, None, rule_engine, config=c_tmp).route_batch_from_matrices(
                P_cal, S_eff, R_mat, max_sims, cluster_indices, rule_results, cluster_labels=cluster_labels
            )
            eoc_col.append(float(compute_operational_cost(y_true, d_tmp, novelty_tags=novelty_tags, cost_spec=default_cost)["eoc_per_1000"]))
        sweep_df["eoc_per_1000"] = eoc_col
    else:
        assert locked_routing_config is not None
        locked_cfg = RoutingConfig.load_json(locked_routing_config)
        selection_tier = "FROZEN_FROM_VAL_CONFIG"
        used_fallback = False
        config_source = "FROZEN_FROM_VAL_CONFIG"
        sweep_df = pd.DataFrame(columns=["tau_conf", "tau_margin", "known_coverage", "known_selective_accuracy", "eoc_per_1000", "is_selected"])

    # Evaluate Full_CRS (locked 5-stage gates) + comparison baselines
    rc_curves_all: dict[str, Any] = {}
    rc_curves_known: dict[str, Any] = {}
    decisions_by_model: dict[str, list[Any]] = {}
    curve_specs = [
        ("R_only", RoutingConfig(alpha=0.0, beta=0.0, gamma=1.0, tau_nov=tau_nov, tau_conf=locked_cfg.tau_conf, tau_margin=locked_cfg.tau_margin, enable_gate4_conflict=False)),
        ("P_only", RoutingConfig(alpha=1.0, beta=0.0, gamma=0.0, tau_nov=tau_nov, tau_conf=locked_cfg.tau_conf, tau_margin=locked_cfg.tau_margin, enable_gate4_conflict=False)),
        ("P_plus_S", RoutingConfig(alpha=float(w_ps[0]), beta=float(w_ps[1]), gamma=float(w_ps[2]), tau_nov=tau_nov, tau_conf=locked_cfg.tau_conf, tau_margin=locked_cfg.tau_margin)),
        ("P_plus_R", RoutingConfig(alpha=float(w_pr[0]), beta=float(w_pr[1]), gamma=float(w_pr[2]), tau_nov=tau_nov, tau_conf=locked_cfg.tau_conf, tau_margin=locked_cfg.tau_margin)),
        ("Full_CRS", locked_cfg),
    ]
    for m_name, cfg in curve_specs:
        decs = CompositeRouter(None, None, rule_engine, config=cfg).route_batch_from_matrices(
            P_cal, S_eff, R_mat, max_sims, cluster_indices, rule_results, cluster_labels=cluster_labels
        )
        decisions_by_model[m_name] = decs
        corr_all = [1 if d.routed_dept == yt else 0 for d, yt in zip(decs, y_true)]
        conf_all = extract_confidence_scores(decs, "top1_crs")
        rc_curves_all[m_name] = compute_risk_coverage(
            corr_all, conf_all, coverage_targets=E4_COVERAGE_TARGETS, accuracy_targets=E4_ACCURACY_TARGETS
        )
        if bool(np.any(known_mask)):
            k_idx = np.where(known_mask)[0].tolist()
            rc_curves_known[m_name] = compute_risk_coverage(
                [corr_all[i] for i in k_idx],
                conf_all[known_mask],
                coverage_targets=E4_COVERAGE_TARGETS,
                accuracy_targets=E4_ACCURACY_TARGETS,
            )

    full_decs = decisions_by_model["Full_CRS"]
    p_decs = decisions_by_model["P_only"]
    eval_report = evaluate_routing_decisions(
        y_true, full_decs, novelty_tags=novelty_tags, is_multi_issue_flags=multi_flags,
        confidence_key="top1_crs", coverage_targets=E4_COVERAGE_TARGETS, cost_spec=default_cost,
    )

    # Paired bootstrap EOC comparison (Full_CRS vs P_only)
    eoc_bs = paired_bootstrap_metric_diff(
        y_true,
        [d.routed_dept for d in full_decs],
        [float(d.top1_crs) for d in full_decs],
        [d.routed_dept for d in p_decs],
        [float(d.top1_crs) for d in p_decs],
        metric="eoc_per_1000",
        auto_routed_a=[d.is_auto_routed for d in full_decs],
        auto_routed_b=[d.is_auto_routed for d in p_decs],
        novelty_tags=novelty_tags,
        cost_spec=default_cost,
        model_a_name="Full_CRS",
        model_b_name="P_only",
        n_bootstrap=1000,
        seed=seed,
    )

    # Dual SLA tables on known_it_only (when present) else all_it
    rc_sla = rc_curves_known["Full_CRS"] if "Full_CRS" in rc_curves_known else rc_curves_all["Full_CRS"]
    cov_sla_rows: list[dict[str, Any]] = []
    for row in rc_sla.coverage_operating_table:
        n_sel = int(row["n_selected"])
        n_err = int(round(float(row["selective_risk"]) * n_sel))
        lcb, ucb = clopper_pearson_risk_bounds(n_err, n_sel, alpha=0.05)
        cov_sla_rows.append({**row, "risk_lcb_95": lcb, "risk_ucb_95": ucb, "sel_acc_lcb_95": 1.0 - ucb})
    cov_sla_df = pd.DataFrame(cov_sla_rows)
    acc_sla_df = pd.DataFrame(list(rc_sla.accuracy_sla_table))

    # Per-department equity table
    dept_eq_block = eval_report["per_department_equity"]["departments"]
    equity_rows = [{"department": d, **dept_eq_block[d]} for d in IT_DEPARTMENTS]
    equity_df = pd.DataFrame(equity_rows)

    # Cost-ratio sensitivity across 4 enterprise regimes
    cost_rows: list[dict[str, Any]] = []
    for regime_name, spec in COST_REGIMES:
        c_res = compute_operational_cost(y_true, full_decs, novelty_tags=novelty_tags, cost_spec=spec)
        cost_rows.append(
            {
                "regime": regime_name,
                "cost_human_review": spec.cost_human_review,
                "cost_wrong_auto_known": spec.cost_wrong_auto_known,
                "cost_unseen_auto_leak": spec.cost_unseen_auto_leak,
                "eoc_per_1000": c_res["eoc_per_1000"],
                "all_manual_eoc_per_1000": c_res["all_manual_eoc_per_1000"],
                "blind_auto_eoc_per_1000": c_res["blind_auto_eoc_per_1000"],
                "savings_vs_manual_pct": c_res["savings_vs_manual_pct"],
                "savings_vs_blind_auto_pct": c_res["savings_vs_blind_auto_pct"],
            }
        )
    cost_df = pd.DataFrame(cost_rows)

    # Open-set rescue per sub_issue_id
    sub_ids = (
        eval_df["sub_issue_id"].fillna("").astype(str).str.strip().tolist()
        if "sub_issue_id" in eval_df.columns
        else [""] * len(eval_df)
    )
    rescue_map: dict[str, list[int]] = {}
    for idx, (tag, sid) in enumerate(zip(novelty_tags, sub_ids)):
        if tag != "KNOWN":
            key = sid if sid else f"UNLABELED_{tag}"
            rescue_map.setdefault(key, []).append(idx)
    rescue_rows: list[dict[str, Any]] = []
    for sid in sorted(rescue_map.keys()):
        idxs = rescue_map[sid]
        decs_s = [full_decs[i] for i in idxs]
        g1 = sum(1 for d in decs_s if d.gate_stage == GATE_1_NOVELTY)
        g2 = sum(1 for d in decs_s if d.gate_stage == GATE_2_LOW_CONFIDENCE)
        g3 = sum(1 for d in decs_s if d.gate_stage == GATE_3_LOW_MARGIN)
        g4 = sum(1 for d in decs_s if d.gate_stage == GATE_4_CONFLICT)
        leaked = sum(1 for d in decs_s if d.gate_stage == GATE_5_AUTO_ROUTE)
        caught = g1 + g2 + g3 + g4
        rescue_rows.append(
            {
                "sub_issue_id": sid,
                "n_total": len(idxs),
                "caught_gate1_novelty": g1,
                "rescued_gate2_low_conf": g2,
                "rescued_gate3_low_margin": g3,
                "rescued_gate4_conflict": g4,
                "total_caught": caught,
                "total_catch_rate": float(caught / len(idxs)),
                "leaked_auto_routed": leaked,
                "mean_max_sim": float(np.mean([d.max_centroid_sim for d in decs_s])),
                "mean_top1_crs": float(np.mean([d.top1_crs for d in decs_s])),
                "mean_margin": float(np.mean([d.margin for d in decs_s])),
            }
        )
    rescue_df = pd.DataFrame(rescue_rows)

    # PII-Safe Operational Error Catalog
    email_ids = (
        eval_df["email_id"].astype(str).tolist()
        if "email_id" in eval_df.columns
        else [f"ROW_{i:04d}" for i in range(len(eval_df))]
    )
    err_rows: list[dict[str, Any]] = []
    for idx, dec in enumerate(full_decs):
        tag = novelty_tags[idx]
        yt = y_true[idx]
        cat: str | None = None
        if dec.is_auto_routed and tag != "KNOWN":
            cat = "UNSEEN_LEAKED_AUTO"
        elif dec.is_auto_routed and dec.routed_dept != yt:
            cat = "WRONG_AUTO_KNOWN"
        elif dec.gate_stage == GATE_4_CONFLICT:
            cat = "GATE_4_CONFLICT"
        if cat is None:
            continue
        excerpt = " ".join(str(m_bodies[idx]).split())[:120]
        if _RAW_PII_SANITY_RE.search(excerpt):
            excerpt = "[REDACTED_SAFETY_CHECK]"
        err_rows.append(
            {
                "email_id": email_ids[idx],
                "error_category": cat,
                "true_dept": yt,
                "routed_dept": dec.routed_dept,
                "novelty_tag": tag,
                "sub_issue_id": sub_ids[idx],
                "gate_stage": dec.gate_stage,
                "routing_status": dec.routing_status,
                "review_reason": dec.review_reason or "",
                "top1_crs": round(float(dec.top1_crs), 6),
                "margin": round(float(dec.margin), 6),
                "max_centroid_sim": round(float(dec.max_centroid_sim), 6),
                "matched_rule_ids": ",".join(dec.matched_rule_ids),
                "masked_excerpt": excerpt,
            }
        )
    error_df = pd.DataFrame(err_rows)

    # Save tables, locked production config, figures, metadata, and Markdown summary
    out_tables_dir.mkdir(parents=True, exist_ok=True)
    out_figures_dir.mkdir(parents=True, exist_ok=True)

    sweep_df.to_csv(out_tables_dir / f"e4_gate_sweep_{split}.csv", index=False, lineterminator="\n")
    cov_sla_df.to_csv(out_tables_dir / f"e4_dual_sla_coverage_{split}.csv", index=False, lineterminator="\n")
    acc_sla_df.to_csv(out_tables_dir / f"e4_dual_sla_accuracy_{split}.csv", index=False, lineterminator="\n")
    equity_df.to_csv(out_tables_dir / f"e4_dept_equity_{split}.csv", index=False, lineterminator="\n")
    cost_df.to_csv(out_tables_dir / f"e4_cost_sensitivity_{split}.csv", index=False, lineterminator="\n")
    rescue_df.to_csv(out_tables_dir / f"e4_unseen_rescue_per_sub_issue_{split}.csv", index=False, lineterminator="\n")
    error_df.to_csv(out_tables_dir / f"e4_error_catalog_{split}.csv", index=False, lineterminator="\n")

    saved_cfg_path: str | None = None
    cfg_sha256: str | None = None
    if split == "val" and save_routing_config is not None:
        cfg_path = locked_cfg.save_json(save_routing_config)
        saved_cfg_path = str(cfg_path)
        cfg_sha256 = hashlib.sha256(cfg_path.read_bytes()).hexdigest()
    elif locked_routing_config is not None:
        saved_cfg_path = str(locked_routing_config)
        cfg_sha256 = hashlib.sha256(Path(locked_routing_config).read_bytes()).hexdigest()

    # 3 Publication 300-DPI Figures
    nb = eval_report.get("novelty_breakdown", {})
    op_cov = float(nb["known_auto_coverage"] if nb.get("known_auto_coverage") is not None else eval_report["auto_route_coverage"])
    op_risk = float(nb["known_selective_risk"] if nb.get("known_selective_risk") is not None else (eval_report["selective_risk"] or 0.0))
    rc_fig = plot_risk_coverage_curves(
        rc_curves_known if rc_curves_known else rc_curves_all,
        out_figures_dir / f"e4_risk_coverage_{split}.png",
        title=f"Risk-Coverage Curves & Locked 5-Stage Operating Point ({split})",
        operating_point=(op_cov, op_risk, f"Locked ({selection_tier})"),
        highlight_pair=("Full_CRS", "P_only"),
        show_ucb_for="Full_CRS",
    )
    wf_fig = _plot_known_vs_unseen_waterfall(
        y_true, full_decs, novelty_tags, eval_report,
        out_figures_dir / f"e4_gate_waterfall_{split}.png",
        split_name=split,
    )
    pareto_fig = out_figures_dir / f"e4_cost_coverage_pareto_{split}.png"
    if not sweep_df.empty:
        plot_cost_coverage_pareto(
            sweep_df,
            float(eval_report["operational_cost"]["all_manual_eoc_per_1000"]),
            pareto_fig,
            title=f"Operational Cost vs Auto-Route Coverage Pareto ({split})",
        )
    else:
        # On frozen test run, plot single locked operating point cleanly
        single_df = pd.DataFrame(
            [{
                "known_coverage": op_cov,
                "known_selective_accuracy": 1.0 - op_risk,
                "eoc_per_1000": float(eval_report["operational_cost"]["eoc_per_1000"]),
                "is_selected": True,
            }]
        )
        plot_cost_coverage_pareto(
            single_df,
            float(eval_report["operational_cost"]["all_manual_eoc_per_1000"]),
            pareto_fig,
            title=f"Locked Operational Cost vs Coverage ({split})",
        )

    metadata = _json_clean(
        {
            "split": split,
            "config_source": config_source,
            "selection_tier": selection_tier,
            "used_fallback": bool(used_fallback),
            "routing_config": locked_cfg.to_dict(),
            "routing_config_path": saved_cfg_path,
            "routing_config_sha256": cfg_sha256,
            "e3_metadata_path": str(e3_metadata_path),
            "rules_sha256": rule_engine.rules_sha256,
            "targets": {
                "target_selective_accuracy": float(target_selective_accuracy),
                "target_ucb_accuracy": float(target_ucb_accuracy),
                "min_coverage": float(min_coverage),
                "min_dept_coverage": float(min_dept_coverage),
                "max_unseen_leakage": float(max_unseen_leakage),
            },
            "eval_summary": eval_report,
            "eoc_bootstrap_full_vs_p_only": eoc_bs.to_dict(),
            "n_error_catalog_rows": int(len(error_df)),
            "figures": {
                "risk_coverage": str(rc_fig),
                "gate_waterfall": str(wf_fig),
                "cost_coverage_pareto": str(pareto_fig),
            },
            "seed": int(seed),
            "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        }
    )
    (out_tables_dir / f"e4_metadata_{split}.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    md_lines = [
        f"# Experiment E4 Summary (`split={split}`)",
        "",
        f"- **Config Source:** `{config_source}` | **Selection Tier:** `{selection_tier}` | **Fallback:** `{used_fallback}`",
        f"- **Locked Config:** `alpha={locked_cfg.alpha}, beta={locked_cfg.beta}, gamma={locked_cfg.gamma}, tau_nov={locked_cfg.tau_nov}, tau_conf={locked_cfg.tau_conf}, tau_margin={locked_cfg.tau_margin}`",
        f"- **Overall Auto Coverage:** `{eval_report['auto_route_coverage']:.4f}` | **Selective Acc:** `{eval_report['selective_accuracy']}` | **95% CP Risk UCB:** `{eval_report['selective_risk_ucb_95']}`",
        f"- **EOC/1,000:** `{eval_report['operational_cost']['eoc_per_1000']:.2f}` | **Savings vs Manual:** `{eval_report['operational_cost']['savings_vs_manual_pct']}`% | **Savings vs Blind Auto:** `{eval_report['operational_cost']['savings_vs_blind_auto_pct']}`%",
        f"- **Error Catalog Rows:** `{len(error_df)}` | **Saved Config:** `{saved_cfg_path}`",
        "",
        "## Dual SLA Coverage Table (`known_it_only`)",
        "",
        _df_to_md(cov_sla_df),
        "",
        "## Per-Department Equity",
        "",
        _df_to_md(equity_df),
        "",
        "## Cost-Ratio Sensitivity",
        "",
        _df_to_md(cost_df),
        "",
        "## Open-Set Unseen Rescue per `sub_issue_id`",
        "",
        _df_to_md(rescue_df) if not rescue_df.empty else "_No unseen rows in this split._",
        "",
    ]
    (out_tables_dir / f"e4_summary_{split}.md").write_text("\n".join(md_lines), encoding="utf-8")
    return metadata


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Experiment E4: Risk-Coverage, Cost-Sensitive Gates & Config Lock.")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--allow-locked-test", action="store_true", default=False)
    parser.add_argument("--e3-metadata", type=Path, default=RESULTS_TABLES_DIR / "e3_metadata_val.json")
    parser.add_argument("--train-csv", type=Path, default=SPLITS_DIR / "train.csv")
    parser.add_argument("--eval-csv", type=Path, default=None)
    parser.add_argument("--classifier-artifact", type=Path, default=DEFAULT_MODELS_DIR / "e2_winner_classifier.joblib")
    parser.add_argument("--clusterer-artifact", type=Path, default=DEFAULT_MODELS_DIR / "e5_clusterer.joblib")
    parser.add_argument("--novelty-artifact", type=Path, default=DEFAULT_MODELS_DIR / "e5_novelty_gate.json")
    parser.add_argument("--rules-path", type=Path, default=DEFAULT_RULES_PATH)
    parser.add_argument("--locked-routing-config", type=Path, default=None)
    parser.add_argument("--save-routing-config", type=Path, default=DEFAULT_MODELS_DIR / "e4_routing_config.json")
    parser.add_argument("--target-selective-accuracy", type=float, default=0.95)
    parser.add_argument("--target-ucb-accuracy", type=float, default=0.88)
    parser.add_argument("--min-coverage", type=float, default=0.50)
    parser.add_argument("--min-dept-coverage", type=float, default=0.25)
    parser.add_argument("--max-unseen-leakage", type=float, default=0.50)
    parser.add_argument("--out-tables-dir", type=Path, default=RESULTS_TABLES_DIR)
    parser.add_argument("--out-figures-dir", type=Path, default=RESULTS_FIGURES_DIR)
    parser.add_argument("--cache-dir", type=Path, default=PROCESSED_DIR / "embedding_cache")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        meta = run_e4_experiment(
            split=args.split,
            allow_locked_test=args.allow_locked_test,
            e3_metadata_path=args.e3_metadata,
            train_csv=args.train_csv,
            eval_csv=args.eval_csv,
            classifier_artifact=args.classifier_artifact,
            clusterer_artifact=args.clusterer_artifact,
            novelty_artifact=args.novelty_artifact,
            rules_path=args.rules_path,
            locked_routing_config=args.locked_routing_config,
            save_routing_config=args.save_routing_config,
            target_selective_accuracy=args.target_selective_accuracy,
            target_ucb_accuracy=args.target_ucb_accuracy,
            min_coverage=args.min_coverage,
            min_dept_coverage=args.min_dept_coverage,
            max_unseen_leakage=args.max_unseen_leakage,
            out_tables_dir=args.out_tables_dir,
            out_figures_dir=args.out_figures_dir,
            cache_dir=args.cache_dir,
            seed=args.seed,
        )
    except (PermissionError, ValueError, FileNotFoundError) as exc:
        print(f"E4 ERROR ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 1
    cfg = meta["routing_config"]
    print(
        f"E4 COMPLETE ({meta['split']}, tier={meta['selection_tier']}, fallback={meta['used_fallback']}): "
        f"tau_nov={cfg['tau_nov']:.4f}, tau_conf={cfg['tau_conf']:.2f}, tau_margin={cfg['tau_margin']:.2f} | "
        f"EOC/1k={meta['eval_summary']['operational_cost']['eoc_per_1000']:.2f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
