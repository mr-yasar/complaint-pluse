"""Experiment E5: Spherical K-Means++ Clustering, K-Sweep & Constrained Novelty Gate."""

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
from core.cleaner import clean_subject_and_body
from core.clustering import (
    DEFAULT_ARI_STABILITY_FLOOR,
    DEFAULT_K_GRID,
    DEFAULT_MIN_CLUSTER_SIZE,
    DEFAULT_N_INIT,
    SphericalKMeansClusterer,
    run_k_sweep,
    select_optimal_k,
)
from core.embedder import MiniLMEmbedder, format_email_for_embedding
from core.guards import assert_read_allowed, safe_read_csv
from core.novelty import (
    DEFAULT_BOOTSTRAP_SAMPLES,
    DEFAULT_MAX_KNOWN_REJECT_RATE,
    BootstrapCI,
    NoveltyEvalReport,
    NoveltyGate,
    bootstrap_novelty_cis,
    compute_max_centroid_similarities,
    compute_per_sub_issue_unseen_recall,
    evaluate_novelty_at_threshold,
    tune_tau_nov,
    verify_disjoint_unseen_sub_issues,
)
from core.pii_masker import mask_email
from core.seeds import SEEDS

BOOTSTRAP_CI_COLUMNS: list[str] = [
    "metric",
    "point_estimate",
    "ci_lower_95",
    "ci_upper_95",
    "n_bootstrap",
]


def _preprocess_df_for_features(df: pd.DataFrame) -> list[str]:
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


def _guarded_read_csv(
    path: Path,
    allow_locked_test: bool,
    locked_dir: Path,
) -> pd.DataFrame:
    """Enforce default and explicit locked_test firewall checks before reading CSV."""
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


def _resolve_locked_test_params(
    locked_val_metadata: Path | str | None,
    locked_k: int | None,
    locked_tau_nov: float | None,
) -> tuple[int, float, str]:
    """Resolve and cross-validate frozen K* and tau_nov for locked test runs."""
    if locked_val_metadata is None and (locked_k is None or locked_tau_nov is None):
        raise ValueError(
            "Locked test run requires --locked-val-metadata OR both --locked-k and "
            "--locked-tau-nov; tuning on test is forbidden"
        )

    if locked_val_metadata is not None:
        meta_path = Path(locked_val_metadata)
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        if "selected_k" not in payload or "tau_nov" not in payload:
            raise ValueError(
                f"locked_val_metadata '{meta_path}' must contain 'selected_k' and 'tau_nov'"
            )
        meta_k = int(payload["selected_k"])
        meta_tau = float(payload["tau_nov"])

        if locked_k is not None and int(locked_k) != meta_k:
            raise ValueError(
                f"Conflicting locked_k ({locked_k}) != locked_val_metadata selected_k ({meta_k})"
            )
        if locked_tau_nov is not None and not math.isclose(
            float(locked_tau_nov), meta_tau, abs_tol=1e-9
        ):
            raise ValueError(
                f"Conflicting locked_tau_nov ({locked_tau_nov}) != locked_val_metadata "
                f"tau_nov ({meta_tau})"
            )
        return meta_k, meta_tau, "LOCKED_FROM_VAL_METADATA"

    assert locked_k is not None and locked_tau_nov is not None
    return int(locked_k), float(locked_tau_nov), "LOCKED_FROM_CLI"


def plot_k_sweep_stability(
    summary_df: pd.DataFrame,
    selected_k: int,
    min_cluster_size_floor: int,
    ari_stability_floor: float,
    out_path: Path | str,
) -> Path:
    """Render 300-DPI 2-panel K-sweep stability, size-floor, and Davies-Bouldin figure."""
    if summary_df.empty:
        raise ValueError("summary_df cannot be empty for K-sweep plotting")

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    ks = summary_df["k"].to_numpy(dtype=np.int64)
    sil_mean = summary_df["cosine_silhouette_mean"].to_numpy(dtype=np.float64)
    sil_std = summary_df["cosine_silhouette_std"].fillna(0.0).to_numpy(dtype=np.float64)
    ari_mean = summary_df["cross_seed_ari_mean"].to_numpy(dtype=np.float64)
    ari_std = summary_df["cross_seed_ari_std"].fillna(0.0).to_numpy(dtype=np.float64)
    min_sizes = summary_df["min_cluster_size_min"].to_numpy(dtype=np.int64)
    db_mean = summary_df["davies_bouldin_mean"].to_numpy(dtype=np.float64)
    n_seeds = int(summary_df["n_seeds"].iloc[0])

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(12.2, 5.0), dpi=300)
    try:
        # Left panel: Silhouette & Cross-Seed ARI
        ax_left.errorbar(
            ks,
            sil_mean,
            yerr=sil_std,
            color="#0072B2",
            marker="o",
            markersize=6.0,
            capsize=3.0,
            linewidth=2.0,
            label="Cosine Silhouette (mean ± std)",
        )
        ax_left.errorbar(
            ks,
            ari_mean,
            yerr=ari_std,
            color="#009E73",
            marker="s",
            markersize=5.5,
            capsize=3.0,
            linewidth=2.0,
            label="Cross-Seed ARI (mean ± std)",
        )
        ax_left.axvline(
            selected_k,
            color="#222222",
            linestyle="--",
            linewidth=1.4,
            label=f"Selected K* = {selected_k}",
        )
        ax_left.axhline(
            ari_stability_floor,
            color="#009E73",
            linestyle=":",
            linewidth=1.3,
            alpha=0.9,
            label=f"ARI Stability Floor ({ari_stability_floor:.2f})",
        )

        sel_rows = summary_df.loc[summary_df["k"] == selected_k]
        if not sel_rows.empty:
            sel_sil = float(sel_rows["cosine_silhouette_mean"].iloc[0])
            if math.isfinite(sel_sil):
                ax_left.scatter(
                    [selected_k],
                    [sel_sil],
                    marker="*",
                    s=180,
                    color="#E69F00",
                    edgecolors="#222222",
                    linewidths=0.8,
                    zorder=6,
                    label=f"K*={selected_k} Silhouette",
                )

        ax_left.set_title("Semantic Quality & Seed Stability", fontsize=11, fontweight="bold")
        ax_left.set_xlabel("Number of Clusters (K)", fontsize=10.5)
        ax_left.set_ylabel("Metric Score", fontsize=10.5)
        ax_left.set_xticks(ks)
        ax_left.grid(True, linestyle=":", alpha=0.3)
        ax_left.legend(loc="best", fontsize=8.0, framealpha=0.92)

        # Right panel: Worst-seed Min Cluster Size & Davies-Bouldin Index
        bar_width = max(0.5, float(np.min(np.diff(ks))) * 0.45) if len(ks) > 1 else 0.8
        ax_right.bar(
            ks,
            min_sizes,
            width=bar_width,
            color="#D55E00",
            alpha=0.65,
            edgecolor="#8C3B00",
            linewidth=0.8,
            label="Min Cluster Size (worst seed)",
        )
        ax_right.axhline(
            min_cluster_size_floor,
            color="#D55E00",
            linestyle="--",
            linewidth=1.3,
            label=f"Min Size Floor ({min_cluster_size_floor})",
        )
        ax_right.axvline(selected_k, color="#222222", linestyle="--", linewidth=1.2)
        ax_right.set_title("Cluster Size Safety & Compactness", fontsize=11, fontweight="bold")
        ax_right.set_xlabel("Number of Clusters (K)", fontsize=10.5)
        ax_right.set_ylabel("Min Cluster Size (emails)", fontsize=10.5, color="#8C3B00")
        ax_right.set_xticks(ks)
        ax_right.grid(True, axis="y", linestyle=":", alpha=0.3)

        ax_twin = ax_right.twinx()
        ax_twin.plot(
            ks,
            db_mean,
            color="#CC79A7",
            marker="^",
            markersize=6.0,
            linewidth=2.0,
            label="Davies-Bouldin (lower=better)",
        )
        ax_twin.set_ylabel("Davies-Bouldin Index", fontsize=10.5, color="#882255")

        handles_r, labels_r = ax_right.get_legend_handles_labels()
        handles_t, labels_t = ax_twin.get_legend_handles_labels()
        ax_right.legend(
            handles_r + handles_t,
            labels_r + labels_t,
            loc="upper right",
            fontsize=8.0,
            framealpha=0.92,
        )

        fig.suptitle(
            f"Spherical K-Means++ K-Sweep Stability (Selected K* = {selected_k}, n_seeds = {n_seeds})",
            fontsize=12.5,
            fontweight="bold",
            y=1.02,
        )
        fig.tight_layout()
        fig.savefig(out_file, dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)

    return out_file


def plot_novelty_similarity_histogram(
    known_sims: np.ndarray,
    unseen_sims: np.ndarray,
    eval_report: NoveltyEvalReport,
    out_path: Path | str,
    split: str,
) -> Path:
    """Render 300-DPI Known vs Unseen max centroid similarity density histogram."""
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    all_vals = known_sims if len(unseen_sims) == 0 else np.concatenate([known_sims, unseen_sims])
    x_min = min(-0.05, float(np.min(all_vals)) - 0.05)
    bins = np.linspace(x_min, 1.0, 26)

    fig, ax = plt.subplots(figsize=(8.6, 5.2), dpi=300)
    try:
        tau = float(eval_report.tau_nov)
        p05 = float(eval_report.p05_known_sim)

        ax.axvspan(
            x_min,
            tau,
            color="#D55E00",
            alpha=0.08,
            label="EMERGING_CANDIDATE Zone (m(x) < tau_nov)",
        )
        ax.hist(
            known_sims,
            bins=bins,
            density=True,
            color="#0072B2",
            alpha=0.55,
            edgecolor="#004C78",
            linewidth=0.7,
            label=f"Known IT (N={len(known_sims)})",
        )
        if len(unseen_sims) > 0:
            ax.hist(
                unseen_sims,
                bins=bins,
                density=True,
                color="#D55E00",
                alpha=0.60,
                edgecolor="#8C3B00",
                linewidth=0.7,
                label=f"Unseen IT (N={len(unseen_sims)})",
            )

        ax.axvline(
            tau,
            color="#111111",
            linestyle="--",
            linewidth=2.0,
            label=f"tau_nov = {tau:.2f}",
        )
        ax.axvline(
            p05,
            color="#666666",
            linestyle=":",
            linewidth=1.6,
            label=f"Known p05 = {p05:.2f}",
        )

        auroc_str = (
            "N/A"
            if not math.isfinite(eval_report.novelty_auroc)
            else f"{eval_report.novelty_auroc:.4f}"
        )
        pr_auc_str = (
            "N/A"
            if not math.isfinite(eval_report.novelty_pr_auc)
            else f"{eval_report.novelty_pr_auc:.4f}"
        )
        gap_str = (
            "N/A"
            if not math.isfinite(eval_report.sim_separation_gap)
            else f"{eval_report.sim_separation_gap:+.4f}"
        )
        stats_text = "\n".join(
            [
                f"Novelty F1: {eval_report.novelty_f1:.4f}",
                f"Unseen Recall: {eval_report.unseen_recall:.4f}",
                f"Known Reject Rate: {eval_report.known_false_reject_rate:.4f}",
                f"AUROC: {auroc_str}",
                f"PR-AUC: {pr_auc_str}",
                f"Mean Gap (Known - Unseen): {gap_str}",
            ]
        )
        ax.text(
            0.02,
            0.96,
            stats_text,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8.5,
            bbox=dict(
                boxstyle="round,pad=0.4",
                facecolor="white",
                edgecolor="#CCCCCC",
                alpha=0.92,
            ),
        )

        ax.set_xlim(x_min, 1.02)
        ax.set_xlabel("Max Cosine Similarity to Nearest Centroid m(x)", fontsize=10.5)
        ax.set_ylabel("Empirical Density", fontsize=10.5)
        ax.set_title(
            f"Open-Set Novelty Similarity Distribution (split={split}, tau_nov={tau:.2f})",
            fontsize=11.5,
            fontweight="bold",
        )
        ax.grid(True, linestyle=":", alpha=0.3)
        ax.legend(loc="upper right", fontsize=8.0, framealpha=0.92)
        fig.tight_layout()
        fig.savefig(out_file, dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)

    return out_file


def _format_markdown_report(
    metadata: dict[str, Any],
    k_summary_df: pd.DataFrame | None,
    catalog_df: pd.DataFrame,
    sensitivity_df: pd.DataFrame | None,
    per_sub_issue_df: pd.DataFrame,
) -> str:
    """Render thesis-ready Markdown summary containing zero raw PII or email text."""
    eval_dict = metadata["novelty_eval"]
    cis_dict = metadata["bootstrap_cis"]
    db_fields = metadata["db_model_version_fields"]

    lines: list[str] = [
        f"# Experiment E5: Spherical K-Means++ Clustering & Novelty Gate ({metadata['split']})",
        "",
        "## Dataset Hygiene & Split Counts",
        f"- Train IT rows: `{metadata['n_train_it']}` (excluded NON_IT: `{metadata['n_train_non_it_excluded']}`)",
        f"- Eval Known IT rows: `{metadata['n_eval_it_known']}`",
        f"- Eval Unseen IT rows: `{metadata['n_eval_it_unseen']}`",
        f"- Eval excluded NON_IT rows: `{metadata['n_eval_non_it_excluded']}`",
        f"- Selected K*: `{metadata['selected_k']}` | `tau_nov`: `{metadata['tau_nov']:.4f}` (`{metadata['tau_source']}`)",
        "",
    ]

    if k_summary_df is not None and not k_summary_df.empty:
        lines.extend(
            [
                "## K-Sweep Stability Summary (Train-Only Multi-Seed)",
                "| K | Cosine Silhouette | Cross-Seed ARI | Min Size (worst) | Davies-Bouldin | NMI | Purity |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for _, row in k_summary_df.iterrows():
            lines.append(
                f"| {int(row['k'])} | {float(row['cosine_silhouette_mean']):.4f} "
                f"| {float(row['cross_seed_ari_mean']):.4f} | {int(row['min_cluster_size_min'])} "
                f"| {float(row['davies_bouldin_mean']):.4f} | {float(row['nmi_mean']):.4f} "
                f"| {float(row['purity_mean']):.4f} |"
            )
        lines.append("")

    lines.extend(
        [
            "## Validated Cluster Catalog Summary",
            "| idx | label_name | dom_dept | count | prior | purity | S(IT_ACCESS) | S(NETWORK) | S(APPLICATION) |",
            "| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, row in catalog_df.iterrows():
        lines.append(
            f"| {int(row['cluster_index'])} | {row['label_name']} | `{row['dominant_dept']}` "
            f"| {int(row['member_count'])} | {float(row['train_prior']):.4f} | {float(row['purity']):.4f} "
            f"| {float(row['S_IT_ACCESS']):.4f} | {float(row['S_NETWORK']):.4f} | {float(row['S_APPLICATION']):.4f} |"
        )

    lines.extend(
        [
            "",
            "## Novelty Evaluation & Stratified 95% Bootstrap CIs",
            f"- TP (Unseen Detected): `{eval_dict['tp_unseen_detected']}` | FN (Missed): `{eval_dict['fn_unseen_missed']}` | FP (Known Rejected): `{eval_dict['fp_known_rejected']}` | TN (Known Retained): `{eval_dict['tn_known_retained']}`",
            f"- AUROC: `{eval_dict['novelty_auroc']:.4f}` | PR-AUC: `{eval_dict['novelty_pr_auc']:.4f}` | Mean Gap: `{eval_dict['sim_separation_gap']:.4f}`",
            "",
            "| Metric | Point Estimate | 95% CI Lower | 95% CI Upper | N Bootstrap |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for metric_key, ci in cis_dict.items():
        lines.append(
            f"| `{metric_key}` | {float(ci['point_estimate']):.4f} | {float(ci['ci_lower_95']):.4f} "
            f"| {float(ci['ci_upper_95']):.4f} | {int(ci['n_bootstrap'])} |"
        )

    if sensitivity_df is not None and not sensitivity_df.empty:
        lines.extend(
            [
                "",
                "## False-Reject Cap Sensitivity Table (5% / 10% / 15%)",
                "| Max Reject Cap | tau_nov | Fallback | Novelty F1 | Precision | Unseen Recall | Known FRR |",
                "| ---: | ---: | :--- | ---: | ---: | ---: | ---: |",
            ]
        )
        for _, row in sensitivity_df.iterrows():
            lines.append(
                f"| {float(row['max_known_reject_rate']):.2f} | {float(row['tau_nov']):.4f} "
                f"| `{bool(row['used_fallback'])}` | {float(row['novelty_f1']):.4f} "
                f"| {float(row['unseen_precision']):.4f} | {float(row['unseen_recall']):.4f} "
                f"| {float(row['known_false_reject_rate']):.4f} |"
            )

    lines.extend(
        [
            "",
            "## Per-Sub-Issue Unseen Recall",
        ]
    )
    if per_sub_issue_df.empty:
        lines.append("- No unseen IT rows in this evaluation slice.")
    else:
        lines.extend(
            [
                "| sub_issue_id | n_samples | n_detected | unseen_recall | mean_max_sim |",
                "| :--- | ---: | ---: | ---: | ---: |",
            ]
        )
        for _, row in per_sub_issue_df.iterrows():
            lines.append(
                f"| `{row['sub_issue_id']}` | {int(row['n_samples'])} | {int(row['n_detected'])} "
                f"| {float(row['unseen_recall']):.4f} | {float(row['mean_max_sim']):.4f} |"
            )

    lines.extend(
        [
            "",
            "## Production DB Contract (`model_versions`)",
            f"- `clustering_k`: `{db_fields['clustering_k']}`",
            f"- `tau_novelty`: `{db_fields['tau_novelty']}`",
            f"- `clusterer_artifact_path`: `{metadata['clusterer_artifact_path']}`",
            f"- `novelty_artifact_path`: `{metadata['novelty_artifact_path']}`",
            "",
        ]
    )
    return "\n".join(lines)


def run_e5(
    *,
    split: str = "val",
    allow_locked_test: bool = False,
    splits_dir: Path | str = SPLITS_DIR,
    locked_dir: Path | str = LOCKED_TEST_DIR,
    out_tables_dir: Path | str = RESULTS_TABLES_DIR,
    out_figures_dir: Path | str = RESULTS_FIGURES_DIR,
    cache_dir: Path | str = PROCESSED_DIR / "embedding_cache",
    k_values: Sequence[int] = DEFAULT_K_GRID,
    seeds: Sequence[int] = SEEDS,
    min_cluster_size: int = DEFAULT_MIN_CLUSTER_SIZE,
    ari_stability_floor: float = DEFAULT_ARI_STABILITY_FLOOR,
    n_init: int = DEFAULT_N_INIT,
    max_known_reject_rate: float = DEFAULT_MAX_KNOWN_REJECT_RATE,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_SAMPLES,
    locked_val_metadata: Path | str | None = None,
    locked_k: int | None = None,
    locked_tau_nov: float | None = None,
    save_clusterer_artifact: Path | str | None = None,
    save_novelty_artifact: Path | str | None = None,
) -> dict[str, Any]:
    """Execute Experiment E5 clustering sweep and novelty gate benchmark."""
    if split not in ("val", "test"):
        raise ValueError(f"Unsupported split '{split}'; expected 'val' or 'test'")
    if split == "test" and not allow_locked_test:
        raise PermissionError(
            "Refusing to evaluate locked test split without --allow-locked-test"
        )

    seed_list = [int(s) for s in seeds]
    if not seed_list:
        raise ValueError("seeds cannot be empty")
    if int(n_bootstrap) < 50:
        raise ValueError(f"n_bootstrap must be >= 50, got {n_bootstrap}")

    locked_k_resolved: int | None = None
    locked_tau_resolved: float | None = None
    tau_source = "TUNED_ON_VAL"
    if split == "test":
        locked_k_resolved, locked_tau_resolved, tau_source = _resolve_locked_test_params(
            locked_val_metadata=locked_val_metadata,
            locked_k=locked_k,
            locked_tau_nov=locked_tau_nov,
        )

    splits_path = Path(splits_dir)
    locked_path = Path(locked_dir)
    tables_dir = Path(out_tables_dir)
    figures_dir = Path(out_figures_dir)
    cache_path = Path(cache_dir)

    # Step A: Guarded CSV loads & anti-leakage sub_issue disjointness
    train_df = _guarded_read_csv(
        splits_path / "train.csv",
        allow_locked_test=False,
        locked_dir=locked_path,
    )
    val_df = _guarded_read_csv(
        splits_path / "val.csv",
        allow_locked_test=False,
        locked_dir=locked_path,
    )

    if split == "test":
        test_df = _guarded_read_csv(
            locked_path / "test_balanced.csv",
            allow_locked_test=True,
            locked_dir=locked_path,
        )
        disjoint_info = verify_disjoint_unseen_sub_issues(train_df, val_df, test_df)
        eval_df = test_df
        expected_unseen_tag = "TEST_UNSEEN"
    else:
        disjoint_info = verify_disjoint_unseen_sub_issues(train_df, val_df, test_df=None)
        eval_df = val_df
        expected_unseen_tag = "VAL_UNSEEN"

    for df_name, frame in (("train.csv", train_df), (f"{split}.csv", eval_df)):
        missing = [col for col in ("subject", "body") if col not in frame.columns]
        if missing:
            raise ValueError(f"{df_name} missing required text columns: {missing}")

    # Step B: Strict IT-only filtering & canonical single-pass CPU MiniLM encoding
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

    masked_train_texts = _preprocess_df_for_features(train_it_df)
    masked_eval_texts = _preprocess_df_for_features(eval_it_df)
    y_train_labels = train_it_df["department"].astype(str).tolist()

    embedder = MiniLMEmbedder(cache_dir=cache_path)
    X_train_emb = embedder.encode(masked_train_texts, cache_tag="e5_v1_masked_it_train")
    X_eval_emb = embedder.encode(masked_eval_texts, cache_tag=f"e5_v1_masked_it_{split}")

    # Step C: K-sweep selection on val or frozen K* on test
    if split == "val":
        k_per_seed_df, k_summary_df = run_k_sweep(
            X_train_emb,
            y_train_labels,
            k_values=k_values,
            seeds=seed_list,
            n_init=n_init,
        )
        k_selection = select_optimal_k(
            k_summary_df,
            min_cluster_size_floor=min_cluster_size,
            ari_stability_floor=ari_stability_floor,
        )
        selected_k = k_selection.selected_k
        k_selection_dict: dict[str, Any] | None = k_selection.to_dict()
    else:
        assert locked_k_resolved is not None
        k_per_seed_df = None
        k_summary_df = None
        k_selection_dict = None
        selected_k = locked_k_resolved

    clusterer = SphericalKMeansClusterer(
        n_clusters=selected_k,
        n_init=n_init,
        seed=seed_list[0],
    ).fit(X_train_emb, y_train_labels, masked_texts=masked_train_texts)
    assert clusterer.centroids_ is not None
    catalog_df = clusterer.get_cluster_catalog_df()

    # Step D: Novelty evaluation
    eval_tags = eval_it_df["novelty_split_tag"].fillna("").astype(str).str.strip()
    known_mask = eval_tags == "KNOWN"
    unseen_mask = eval_tags == expected_unseen_tag
    if int(known_mask.sum()) < 1:
        raise ValueError(f"Evaluation split '{split}' contains 0 KNOWN IT rows")

    all_eval_sims = compute_max_centroid_similarities(X_eval_emb, clusterer.centroids_)
    known_sims = all_eval_sims[known_mask.to_numpy()]
    unseen_sims = all_eval_sims[unseen_mask.to_numpy()]
    unseen_sub_issues = (
        eval_it_df.loc[unseen_mask, "sub_issue_id"].fillna("").astype(str).str.strip().tolist()
    )

    if split == "val":
        tuning = tune_tau_nov(
            known_sims,
            unseen_sims,
            max_known_reject_rate=max_known_reject_rate,
        )
        tau_nov = tuning.tau_nov
        eval_report = tuning.best_eval
        grid_df = tuning.grid_df
        sensitivity_df = tuning.sensitivity_df
        used_fallback = tuning.used_fallback
        fallback_reason = tuning.fallback_reason
    else:
        assert locked_tau_resolved is not None
        tau_nov = locked_tau_resolved
        eval_report = evaluate_novelty_at_threshold(known_sims, unseen_sims, tau_nov=tau_nov)
        grid_df = None
        sensitivity_df = None
        used_fallback = False
        fallback_reason = None

    bootstrap_cis: dict[str, BootstrapCI] = bootstrap_novelty_cis(
        known_sims,
        unseen_sims,
        tau_nov=tau_nov,
        n_bootstrap=n_bootstrap,
        seed=seed_list[0],
    )
    per_sub_issue_df = compute_per_sub_issue_unseen_recall(
        unseen_sims,
        unseen_sub_issues,
        tau_nov=tau_nov,
    )

    clusterer_artifact_str: str | None = None
    if save_clusterer_artifact is not None:
        clusterer_artifact_str = str(clusterer.save(save_clusterer_artifact))

    novelty_artifact_str: str | None = None
    if save_novelty_artifact is not None:
        gate = NoveltyGate(
            clusterer.centroids_,
            tau_nov=tau_nov,
            metadata={"split": split, "selected_k": selected_k, "used_fallback": used_fallback},
        )
        novelty_artifact_str = str(gate.save_json(save_novelty_artifact))

    # Export Tables, JSON, Markdown & Figures
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    if split == "val":
        assert k_per_seed_df is not None and k_summary_df is not None
        assert grid_df is not None and sensitivity_df is not None
        k_per_seed_df.to_csv(
            tables_dir / "e5_k_sweep_per_seed_val.csv",
            index=False,
            encoding="utf-8",
            lineterminator="\n",
        )
        k_summary_df.to_csv(
            tables_dir / "e5_k_sweep_summary_val.csv",
            index=False,
            encoding="utf-8",
            lineterminator="\n",
        )
        grid_df.to_csv(
            tables_dir / "e5_novelty_grid_val.csv",
            index=False,
            encoding="utf-8",
            lineterminator="\n",
        )
        sensitivity_df.to_csv(
            tables_dir / "e5_novelty_sensitivity_val.csv",
            index=False,
            encoding="utf-8",
            lineterminator="\n",
        )
        plot_k_sweep_stability(
            k_summary_df,
            selected_k=selected_k,
            min_cluster_size_floor=min_cluster_size,
            ari_stability_floor=ari_stability_floor,
            out_path=figures_dir / "e5_k_sweep_stability_val.png",
        )

    catalog_df.to_csv(
        tables_dir / f"e5_cluster_catalog_{split}.csv",
        index=False,
        encoding="utf-8",
        lineterminator="\n",
    )

    metrics_row = {"split": split, **eval_report.to_dict()}
    pd.DataFrame([metrics_row]).to_csv(
        tables_dir / f"e5_novelty_metrics_{split}.csv",
        index=False,
        encoding="utf-8",
        lineterminator="\n",
    )

    ci_rows = [bootstrap_cis[k].to_dict() for k in bootstrap_cis]
    pd.DataFrame(ci_rows, columns=BOOTSTRAP_CI_COLUMNS).to_csv(
        tables_dir / f"e5_novelty_bootstrap_ci_{split}.csv",
        index=False,
        encoding="utf-8",
        lineterminator="\n",
    )

    per_sub_issue_df.to_csv(
        tables_dir / f"e5_novelty_per_sub_issue_{split}.csv",
        index=False,
        encoding="utf-8",
        lineterminator="\n",
    )

    plot_novelty_similarity_histogram(
        known_sims=known_sims,
        unseen_sims=unseen_sims,
        eval_report=eval_report,
        out_path=figures_dir / f"e5_novelty_similarity_hist_{split}.png",
        split=split,
    )

    metadata: dict[str, Any] = {
        "split": split,
        "seeds": seed_list,
        "k_values": [int(k) for k in k_values],
        "n_init": int(n_init),
        "min_cluster_size_floor": int(min_cluster_size),
        "ari_stability_floor": float(ari_stability_floor),
        "max_known_reject_rate": float(max_known_reject_rate),
        "n_bootstrap": int(n_bootstrap),
        "selected_k": int(selected_k),
        "k_selection": k_selection_dict,
        "tau_nov": float(tau_nov),
        "tau_source": tau_source,
        "tau_used_fallback": bool(used_fallback),
        "tau_fallback_reason": fallback_reason,
        "disjoint_sub_issues": disjoint_info,
        "n_train_it": int(len(train_it_df)),
        "n_train_non_it_excluded": n_train_non_it_excluded,
        "n_eval_it_known": int(len(known_sims)),
        "n_eval_it_unseen": int(len(unseen_sims)),
        "n_eval_non_it_excluded": n_eval_non_it_excluded,
        "cluster_summary": {
            "n_clusters": int(clusterer.metadata["n_clusters"]),
            "min_cluster_size": int(clusterer.metadata["min_cluster_size"]),
            "cosine_silhouette": float(clusterer.metadata["cosine_silhouette"]),
            "purity": float(clusterer.metadata["purity"]),
        },
        "novelty_eval": eval_report.to_dict(),
        "bootstrap_cis": {k: v.to_dict() for k, v in bootstrap_cis.items()},
        "db_model_version_fields": {
            "clustering_k": int(selected_k),
            "tau_novelty": float(tau_nov),
        },
        "clusterer_artifact_path": clusterer_artifact_str,
        "novelty_artifact_path": novelty_artifact_str,
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    (tables_dir / f"e5_metadata_{split}.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    (tables_dir / f"e5_summary_{split}.md").write_text(
        _format_markdown_report(
            metadata=metadata,
            k_summary_df=k_summary_df,
            catalog_df=catalog_df,
            sensitivity_df=sensitivity_df,
            per_sub_issue_df=per_sub_issue_df,
        ),
        encoding="utf-8",
    )

    return metadata


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for Experiment E5."""
    parser = argparse.ArgumentParser(
        description="Experiment E5: Spherical K-Means++ K-Sweep & Novelty Gate Benchmark"
    )
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--allow-locked-test", action="store_true", default=False)
    parser.add_argument("--splits-dir", type=Path, default=SPLITS_DIR)
    parser.add_argument("--locked-dir", type=Path, default=LOCKED_TEST_DIR)
    parser.add_argument("--out-tables-dir", type=Path, default=RESULTS_TABLES_DIR)
    parser.add_argument("--out-figures-dir", type=Path, default=RESULTS_FIGURES_DIR)
    parser.add_argument("--cache-dir", type=Path, default=PROCESSED_DIR / "embedding_cache")
    parser.add_argument("--k-values", nargs="+", type=int, default=list(DEFAULT_K_GRID))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--min-cluster-size", type=int, default=DEFAULT_MIN_CLUSTER_SIZE)
    parser.add_argument("--ari-stability-floor", type=float, default=DEFAULT_ARI_STABILITY_FLOOR)
    parser.add_argument("--n-init", type=int, default=DEFAULT_N_INIT)
    parser.add_argument(
        "--max-known-reject-rate", type=float, default=DEFAULT_MAX_KNOWN_REJECT_RATE
    )
    parser.add_argument("--n-bootstrap", type=int, default=DEFAULT_BOOTSTRAP_SAMPLES)
    parser.add_argument("--locked-val-metadata", type=Path, default=None)
    parser.add_argument("--locked-k", type=int, default=None)
    parser.add_argument("--locked-tau-nov", type=float, default=None)
    parser.add_argument("--save-clusterer-artifact", type=Path, default=None)
    parser.add_argument("--save-novelty-artifact", type=Path, default=None)
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for Experiment E5."""
    return build_arg_parser().parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for Experiment E5."""
    args = parse_args(argv)
    try:
        metadata = run_e5(
            split=args.split,
            allow_locked_test=args.allow_locked_test,
            splits_dir=args.splits_dir,
            locked_dir=args.locked_dir,
            out_tables_dir=args.out_tables_dir,
            out_figures_dir=args.out_figures_dir,
            cache_dir=args.cache_dir,
            k_values=args.k_values,
            seeds=args.seeds,
            min_cluster_size=args.min_cluster_size,
            ari_stability_floor=args.ari_stability_floor,
            n_init=args.n_init,
            max_known_reject_rate=args.max_known_reject_rate,
            n_bootstrap=args.n_bootstrap,
            locked_val_metadata=args.locked_val_metadata,
            locked_k=args.locked_k,
            locked_tau_nov=args.locked_tau_nov,
            save_clusterer_artifact=args.save_clusterer_artifact,
            save_novelty_artifact=args.save_novelty_artifact,
        )
    except (PermissionError, ValueError) as exc:
        print(f"FIREWALL / VALIDATION BLOCK: {exc}", file=sys.stderr)
        return 1

    ne = metadata["novelty_eval"]
    print(
        f"E5 COMPLETE ({metadata['split']}, K*={metadata['selected_k']}, "
        f"tau_nov={metadata['tau_nov']:.4f}, source={metadata['tau_source']}): "
        f"Novelty_F1={ne['novelty_f1']:.4f} | Unseen_Recall={ne['unseen_recall']:.4f} | "
        f"Known_FRR={ne['known_false_reject_rate']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
