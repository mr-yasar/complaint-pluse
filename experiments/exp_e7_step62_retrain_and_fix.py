"""Experiment E7 Step 6.2: 3-Arch Priority Repair, Summarizer Cleanup, Fine Gatekeeper CV & 6-Path MLOps Proof."""

from __future__ import annotations

import json
import math
import os
import shutil
import struct
import sys
import tempfile
from datetime import datetime, timedelta, timezone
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
from core.clustering import SphericalKMeansClusterer
from core.db import db_session, init_database
from core.drift_monitor import (
    DRIFT_STATUS_OUTAGE_SKEW,
    DRIFT_STATUS_RETRAIN,
    DriftBaseline,
    DriftMonitor,
)
from core.embedder import MiniLMEmbedder, format_email_for_embedding
from core.gatekeeper import (
    MAX_ARTIFACT_BYTES,
    GatekeeperCostSpec,
    GatekeeperModel,
    calibrate_gatekeeper_threshold_with_oob_audit,
    compute_artifact_sha256,
    compute_gatekeeper_metrics,
    tune_gatekeeper_candidates_cv,
)
from core.guards import safe_read_csv
from core.model_registry import ModelRegistry, compute_file_sha256, sqlite_hot_backup
from core.pii_masker import mask_email
from core.priority import (
    DEFAULT_PRIORITY_CONFIG_PATH,
    PRIORITY_LEVELS,
    PriorityEngine,
    PriorityThresholds,
    SemanticPriorityScorer,
    calibrate_priority_fusion_on_val,
    compute_priority_metrics,
)
from core.retrainer import ClosedLoopShadowRetrainer, RetrainPolicy
from core.router import CompositeRouter, RoutingConfig
from core.rules import DEFAULT_RULES_PATH, RuleEngine
from core.seeds import DEFAULT_SEED, set_global_seed
from core.summarizer import benchmark_summarization_methods

MODELS_DIR: Path = PROJECT_ROOT / "results" / "models"
REGISTRY_DIR: Path = MODELS_DIR / "registry"
CACHE_DIR: Path = PROCESSED_DIR / "embedding_cache"
P15_MANIFEST: Path = MODELS_DIR / "PHASE1_TO_5_ARTIFACT_MANIFEST.json"
P6_MANIFEST: Path = MODELS_DIR / "PHASE6_HARDENING_MANIFEST.json"
MIN_FIG_W: int = 1500

_OKABE_BLUE = "#0072B2"
_OKABE_ORANGE = "#D55E00"
_OKABE_GREEN = "#009E73"
_OKABE_AMBER = "#E69F00"
_OKABE_PURPLE = "#CC79A7"
_OKABE_SLATE = "#4A5568"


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
        return fv if math.isfinite(fv) else None
    if obj is None or isinstance(obj, str):
        return obj
    return str(obj)


def _atomic_write_json(path: Path, payload: Any) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_json_safe(payload), indent=2, sort_keys=True) + "\n"
    fd, tmp = tempfile.mkstemp(prefix=".s62_", suffix=".tmp", dir=str(out.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, out)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return out


def _read_png_dims(path: Path) -> tuple[int, int]:
    data = path.read_bytes()
    w, h = struct.unpack(">II", data[16:24])
    return int(w), int(h)


def _df_to_md(df: pd.DataFrame) -> str:
    if df.empty:
        return "_(empty)_"
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, row in df.iterrows():
        vals = [
            ("N/A" if not math.isfinite(v) else f"{v:.4f}") if isinstance(v, float) else str(v).replace("|", "/")
            for v in (row[c] for c in cols)
        ]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def _preprocess(df: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    ms_l, mb_l, fmt_l = [], [], []
    for rs, rb in zip(df["subject"].tolist(), df["body"].tolist()):
        s_in = None if rs is None or pd.isna(rs) else str(rs)
        b_in = None if rb is None or pd.isna(rb) else str(rb)
        cs, cb = clean_subject_and_body(s_in, b_in)
        ms, mb, _, _ = mask_email(cs, cb)
        ms_l.append(ms)
        mb_l.append(mb)
        fmt_l.append(format_email_for_embedding(ms, mb))
    return ms_l, mb_l, fmt_l


def _sync_manifests_for_paths(updated_rel_paths: list[str]) -> None:
    if not updated_rel_paths or not P15_MANIFEST.exists():
        return
    pm = json.loads(P15_MANIFEST.read_text(encoding="utf-8"))
    for ent in pm.get("artifacts", []):
        p_str = str(ent.get("path", ""))
        if p_str in updated_rel_paths:
            fp = PROJECT_ROOT / p_str
            if fp.exists():
                ent["sha256"] = compute_file_sha256(fp)
                ent["size_bytes"] = int(fp.stat().st_size)
                ent["size_kb"] = round(ent["size_bytes"] / 1024.0, 2)
    _atomic_write_json(P15_MANIFEST, pm)


def _run_six_path_mlops_proof(
    *,
    embedder: MiniLMEmbedder,
    champion_clf: ITDepartmentClassifier,
    X_tr_it: np.ndarray,
    y_tr_it: list[str],
    X_va_it: np.ndarray,
    y_va_it: list[str],
    drift_monitor: DriftMonitor,
) -> dict[str, Any]:
    """Prove all 6 adversarial MLOps safety paths inside an isolated temp SQLite + ModelRegistry."""
    results: dict[str, Any] = {}
    retrainer = ClosedLoopShadowRetrainer(RetrainPolicy(min_override_samples=10, min_distinct_officers=2, min_cooldown_minutes=0, seed=42))

    # Path 1: TRANSIENT_OUTAGE_SKEW -> SKIPPED_NO_RETRAIN_REQUIRED
    b = drift_monitor.baseline
    sk = b.sim_quantile_sketch
    iid_sims = [float(sk[min(len(sk) - 1, int(i * len(sk) / 80))]) for i in range(80)]
    non0 = [i for i in range(b.n_clusters) if i != 0]
    ns_c = (non0 * 20)[:20]
    r_outage = drift_monitor.evaluate_window(
        cluster_indices=[0] * 60 + ns_c,
        departments=[IT_DEPARTMENTS[i % 3] for i in range(80)],
        max_sims=iid_sims,
        routing_statuses=["AUTO_ROUTED"] * 80,
        active_spike_cluster_ids=[0],
    )
    trig = retrainer.trigger_from_drift_report(r_outage)
    results["path1_outage_skip"] = {
        "drift_status": r_outage.overall_status,
        "action": trig["action"],
        "passed": bool(r_outage.overall_status == DRIFT_STATUS_OUTAGE_SKEW and trig["action"] == "SKIPPED_NO_RETRAIN_REQUIRED"),
    }

    with tempfile.TemporaryDirectory(prefix="cp_s62_mlops_") as td:
        td_p = Path(td)
        db_p = td_p / "ops.db"
        init_database(db_path=db_p, reset=True)
        with db_session(db_p) as conn:
            o1 = int(conn.execute("INSERT INTO officers (username, password_hash, full_name, role, department) VALUES ('off1', 'h', 'O1', 'OFFICER', 'ALL')").lastrowid)
            o2 = int(conn.execute("INSERT INTO officers (username, password_hash, full_name, role, department) VALUES ('off2', 'h', 'O2', 'OFFICER', 'ALL')").lastrowid)

            # Path 2: Single-officer monopoly (18/20 overrides from off1)
            for i in range(20):
                eid = int(conn.execute("INSERT INTO emails_ingested (sender_hash, content_sha256, time_bucket, received_at, is_it, gatekeeper_prob, source_type, pii_redaction_count) VALUES (?, ?, '2026-12-22T10', '2026-12-22T10:00:00Z', 1, 0.9, 'MANUAL_UI', 0)", (f"m{i}", f"mc{i}")).lastrowid)
                cid = int(conn.execute("INSERT INTO complaints (email_id, masked_subject, masked_body, max_centroid_sim, predicted_dept, final_dept, routing_status, priority_level, priority_score, priority_breakdown_json) VALUES (?, ?, ?, 0.6, 'IT_ACCESS', 'NETWORK', 'AUTO_ROUTED', 'P3', 0.3, '{}')", (eid, f"VPN issue {i}", f"AnyConnect tunnel drops code {i}.")).lastrowid)
                off = o1 if i < 18 else o2
                lbl = "NETWORK" if i % 2 == 0 else "APPLICATION"
                conn.execute("INSERT INTO feedback_queue (complaint_id, officer_id, corrected_dept, used_for_retraining) VALUES (?, ?, ?, 0)", (cid, off, lbl))
            conn.commit()
            h_mono = retrainer.harvest_verified_overrides_from_sqlite(conn, target="department", n_base_train=len(y_tr_it))
            results["path2_monopoly_block"] = {
                "passed": bool(not h_mono.poisoning_guard_passed and any("monopoly" in r for r in h_mono.rejection_reasons)),
                "max_officer_share": round(h_mono.max_officer_share, 4),
                "reasons": list(h_mono.rejection_reasons),
            }

            # Path 3: Contradictory duplicate label-flip quarantine (> 15% conflict rate)
            conn.execute("DELETE FROM feedback_queue")
            for i in range(12):
                eid = int(conn.execute("INSERT INTO emails_ingested (sender_hash, content_sha256, time_bucket, received_at, is_it, gatekeeper_prob, source_type, pii_redaction_count) VALUES (?, ?, '2026-12-22T11', '2026-12-22T11:00:00Z', 1, 0.9, 'MANUAL_UI', 0)", (f"d{i}", f"dc{i}")).lastrowid)
                cid = int(conn.execute("INSERT INTO complaints (email_id, masked_subject, masked_body, max_centroid_sim, predicted_dept, final_dept, routing_status, priority_level, priority_score, priority_breakdown_json) VALUES (?, 'Identical text', 'Duplicate body for conflict test.', 0.6, 'IT_ACCESS', 'NETWORK', 'AUTO_ROUTED', 'P3', 0.3, '{}')", (eid,)).lastrowid)
                conn.execute("INSERT INTO feedback_queue (complaint_id, officer_id, corrected_dept, used_for_retraining) VALUES (?, ?, ?, 0)", (cid, o1 if i % 2 == 0 else o2, "NETWORK" if i % 2 == 0 else "APPLICATION"))
            conn.commit()
            h_conf = retrainer.harvest_verified_overrides_from_sqlite(conn, target="department", n_base_train=len(y_tr_it))
            results["path3_conflict_quarantine"] = {
                "passed": bool(not h_conf.poisoning_guard_passed and h_conf.n_quarantined_conflicts == 12),
                "quarantined": h_conf.n_quarantined_conflicts,
                "conflict_rate": round(h_conf.conflict_rate, 4),
            }

        # Path 4: Shuffled/poisoned classifier candidate rejected, champion untouched
        reg = ModelRegistry(td_p / "reg", project_root=td_p)
        live_clf = td_p / "live_clf.joblib"
        champion_clf.save(live_clf)
        sha_ch = compute_file_sha256(live_clf)
        reg.register_initial_baseline("classifier_bundle", live_clf, artifact_key="classifier")
        rng_p = np.random.default_rng(77)
        bad_y = [IT_DEPARTMENTS[int(i % 3)] for i in rng_p.permutation(60)]
        verdict_bad = retrainer.shadow_retrain_department_classifier(
            X_train=X_tr_it[:180],
            y_train=y_tr_it[:180],
            X_val=X_va_it,
            y_val=y_va_it,
            champion_clf=champion_clf,
            registry=reg,
            live_artifact_path=live_clf,
            embedder=embedder,
            override_embeddings=X_tr_it[:60],
            override_labels=bad_y,
            override_weight=5.0,
            auto_promote=True,
        )
        results["path4_bad_candidate_rejected"] = {
            "passed": bool(not verdict_bad.shadow_passed and not verdict_bad.promoted and compute_file_sha256(live_clf) == sha_ch),
            "rejection_reasons": list(verdict_bad.rejection_reasons),
        }

        # Path 5: ACID mid-write crash abort on 2-file bundle -> ZERO split-brain
        f_a, f_b = td_p / "live_a.bin", td_p / "live_b.bin"
        c_a, c_b = td_p / "cand_a.bin", td_p / "cand_b.bin"
        f_a.write_bytes(b"CHAMPION_A")
        f_b.write_bytes(b"CHAMPION_B")
        c_a.write_bytes(b"CANDIDATE_A")
        c_b.write_bytes(b"CANDIDATE_B")
        sa, sb = compute_file_sha256(f_a), compute_file_sha256(f_b)
        aborted = False
        try:
            reg.promote_bundle("acid_test", {"a": c_a, "b": c_b}, {"a": f_a, "b": f_b}, simulate_mid_write_failure_idx=1)
        except IOError:
            aborted = True
        results["path5_acid_crash_abort"] = {
            "passed": bool(aborted and compute_file_sha256(f_a) == sa and compute_file_sha256(f_b) == sb),
            "zero_split_brain": bool(compute_file_sha256(f_a) == sa and compute_file_sha256(f_b) == sb),
        }

        # Path 6: Valid bundle promotion + SQLite hot .backup() + Watchdog auto-rollback + integrity verify
        rec = reg.promote_bundle("acid_test", {"a": c_a, "b": c_b}, {"a": f_a, "b": f_b}, sqlite_db_path=db_p, reason="valid_upgrade")
        hot_ok = bool(rec.db_backup is not None and rec.db_backup["integrity_ok"])
        bad_drift = drift_monitor.evaluate_window(
            cluster_indices=[i % b.n_clusters for i in range(60)],
            departments=[IT_DEPARTMENTS[i % 3] for i in range(60)],
            max_sims=[float(sk[min(len(sk) - 1, int(i * len(sk) / 60))]) for i in range(60)],
            routing_statuses=["AUTO_ROUTED"] * 60,
            override_flags=[1] * 24 + [0] * 36,
        )
        wd = retrainer.evaluate_post_promotion_health("acid_test", bad_drift, reg, sqlite_db_path=db_p, auto_rollback=True)
        integ = reg.verify_registry_integrity()
        results["path6_promote_backup_auto_rollback"] = {
            "passed": bool(hot_ok and wd.auto_rollback_triggered and compute_file_sha256(f_a) == sa and compute_file_sha256(f_b) == sb and integ["integrity_ok"]),
            "sqlite_backup_integrity_ok": hot_ok,
            "auto_rollback_triggered": wd.auto_rollback_triggered,
            "registry_integrity_ok": integ["integrity_ok"],
            "entry_count": integ["entry_count"],
        }

    return _json_safe(results)


def _plot_fig1_priority_3arch(tour_df: pd.DataFrame, cv_df: pd.DataFrame, out_path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4))
    try:
        names = tour_df["model_name"].tolist()
        x = np.arange(len(names))
        w = 0.21
        axes[0].bar(x - 1.5 * w, tour_df["train_f1"], w, color=_OKABE_SLATE, label="Train F1")
        axes[0].bar(x - 0.5 * w, tour_df["cv_f1"], w, color=_OKABE_AMBER, label="5-Fold CV F1")
        b_val = axes[0].bar(x + 0.5 * w, tour_df["val_f1"], w, color=_OKABE_BLUE, label="Val F1")
        axes[0].bar(x + 1.5 * w, tour_df["val_qwk"], w, color=_OKABE_GREEN, label="Val QWK")
        for bar, gap in zip(b_val, tour_df["train_val_gap"].tolist()):
            axes[0].text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 0.015, f"gap\n{gap:.3f}", ha="center", va="bottom", fontsize=6.6)
        axes[0].set_xticks(x)
        axes[0].set_xticklabels([n.replace("_", "\n") for n in names], fontsize=7.6)
        axes[0].set_ylim(0.0, 1.05)
        axes[0].set_ylabel("Score", fontsize=10)
        axes[0].set_title("3-Architecture Priority Tournament & Gap", fontsize=11, fontweight="bold")
        axes[0].legend(loc="upper right", fontsize=7.8, frameon=True)
        axes[0].grid(axis="y", linestyle="--", alpha=0.35)

        for arch, col in (("multiclass_lr", _OKABE_BLUE), ("pca_multiclass_lr", _OKABE_GREEN), ("ordinal_cumulative_lr", _OKABE_ORANGE)):
            sub = cv_df.loc[cv_df["architecture"] == arch].groupby("C", as_index=False)["train_oof_f1_gap"].mean().sort_values("C")
            if not sub.empty:
                axes[1].plot(sub["C"], sub["train_oof_f1_gap"], marker="o", color=col, linewidth=2.0, label=arch)
        axes[1].axhline(0.14, color="#C00000", linestyle="--", linewidth=1.3, label="Gap Ceiling (0.14)")
        axes[1].set_xscale("log")
        axes[1].set_xlabel("Regularization C (log scale)", fontsize=10)
        axes[1].set_ylabel("Mean Train–OOF F1 Gap", fontsize=10)
        axes[1].set_title("Regularization C Sweep — Overfitting Collapse", fontsize=11, fontweight="bold")
        axes[1].legend(loc="upper left", fontsize=8, frameon=True)
        axes[1].grid(True, linestyle="--", alpha=0.35)

        fig.suptitle("Phase 6 Step 6.2 — Ordinal & PCA Priority Overfitting Repair (val)", fontsize=12.5, fontweight="bold")
        fig.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path


def _plot_fig2_mlops_security(before_after: dict[str, tuple[float, float]], six_paths: dict[str, Any], out_path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))
    try:
        labels = list(before_after.keys())
        b_vals = [before_after[k][0] for k in labels]
        a_vals = [before_after[k][1] for k in labels]
        x = np.arange(len(labels))
        w = 0.36
        axes[0].bar(x - w / 2.0, b_vals, w, color=_OKABE_ORANGE, label="Before (Step 5.6)")
        axes[0].bar(x + w / 2.0, a_vals, w, color=_OKABE_GREEN, label="After (Step 6.2)")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels([l.replace("_", "\n") for l in labels], fontsize=8.0)
        axes[0].set_ylabel("Metric Value", fontsize=10)
        axes[0].set_title("Before vs After Priority & Summarizer Fixes", fontsize=11, fontweight="bold")
        axes[0].legend(loc="upper right", fontsize=8.2, frameon=True)
        axes[0].grid(axis="y", linestyle="--", alpha=0.35)

        p_labels = [
            "1. Outage Skew Skip",
            "2. Monopoly Block",
            "3. Conflict Quarantine",
            "4. Bad-Cand Reject",
            "5. ACID Crash Abort",
            "6. Backup + Auto-RB",
        ]
        p_keys = [
            "path1_outage_skip",
            "path2_monopoly_block",
            "path3_conflict_quarantine",
            "path4_bad_candidate_rejected",
            "path5_acid_crash_abort",
            "path6_promote_backup_auto_rollback",
        ]
        vals = [1.0 if six_paths[k]["passed"] else 0.0 for k in p_keys]
        cols = [_OKABE_GREEN if v == 1.0 else _OKABE_ORANGE for v in vals]
        y = np.arange(len(p_labels))
        axes[1].barh(y, vals, color=cols, edgecolor="#222222", linewidth=0.5)
        for yi, v in zip(y, vals):
            axes[1].text(v / 2.0 if v > 0 else 0.1, yi, "PASS" if v == 1.0 else "FAIL", va="center", ha="center", color="white" if v > 0 else "#111", fontweight="bold", fontsize=8.8)
        axes[1].set_yticks(y)
        axes[1].set_yticklabels(p_labels, fontsize=8.8)
        axes[1].invert_yaxis()
        axes[1].set_xlim(0.0, 1.15)
        axes[1].set_xticks([0, 1])
        axes[1].set_xticklabels(["FAIL", "PASS"])
        axes[1].set_title("6-Path Adversarial MLOps Defense Matrix", fontsize=11, fontweight="bold")
        axes[1].grid(axis="x", linestyle="--", alpha=0.35)

        fig.suptitle("Phase 6 Step 6.2 — Shadow Retrainer, ACID Registry & Watchdog Proof", fontsize=12.5, fontweight="bold")
        fig.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path


def main() -> int:
    set_global_seed(DEFAULT_SEED)
    RESULTS_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    train_full = safe_read_csv(SPLITS_DIR / "train.csv", allow_locked_test=False, locked_dir=LOCKED_TEST_DIR, dtype=str, keep_default_na=True)
    val_full = safe_read_csv(SPLITS_DIR / "val.csv", allow_locked_test=False, locked_dir=LOCKED_TEST_DIR, dtype=str, keep_default_na=True)
    train_it = train_full.loc[train_full["department"].isin(IT_DEPARTMENTS)].copy().reset_index(drop=True)
    val_it = val_full.loc[val_full["department"].isin(IT_DEPARTMENTS)].copy().reset_index(drop=True)

    tr_ms, tr_mb, tr_texts = _preprocess(train_it)
    va_ms, va_mb, va_texts = _preprocess(val_it)
    embedder = MiniLMEmbedder(cache_dir=CACHE_DIR)
    X_tr_it = embedder.encode(tr_texts, cache_tag="e3_v1_masked_it_train")
    X_va_it = embedder.encode(va_texts, cache_tag="e3_v1_masked_it_val")
    y_tr_prio = train_it["priority_level"].astype(str).str.strip().tolist()
    y_va_prio = val_it["priority_level"].astype(str).str.strip().tolist()
    y_tr_dept = train_it["department"].astype(str).str.strip().tolist()
    y_va_dept = val_it["department"].astype(str).str.strip().tolist()

    # Load live champions & register baselines idempotently in real results/models/registry/
    reg = ModelRegistry(REGISTRY_DIR, project_root=PROJECT_ROOT)
    live_prio_sc = MODELS_DIR / "e6_priority_scorer.joblib"
    live_prio_cfg = MODELS_DIR / "e6_priority_config.json"
    live_gk = MODELS_DIR / "e1_gatekeeper.joblib"
    reg.register_initial_bundle("priority_bundle", {"scorer": live_prio_sc, "config": live_prio_cfg}, reason="step6_2_pre_fix_baseline")
    reg.register_initial_baseline("gatekeeper_bundle", live_gk, artifact_key="gatekeeper")

    champ_prio_sc = SemanticPriorityScorer.load(live_prio_sc)
    champ_prio_th = PriorityThresholds.load_json(live_prio_cfg)
    retrainer = ClosedLoopShadowRetrainer(RetrainPolicy(min_cooldown_minutes=0, max_overfit_gap=0.14, max_cost_regression=0.10, max_metric_regression=0.05, seed=DEFAULT_SEED))

    # FIX 1: 3-Architecture Priority Tournament + Shadow Bundle Evaluation
    prio_verdict, cand_prio_sc, cand_prio_th, prio_extras = retrainer.shadow_retrain_priority_bundle(
        X_train=X_tr_it,
        y_train=y_tr_prio,
        X_val=X_va_it,
        y_val=y_va_prio,
        val_subjects=va_ms,
        val_bodies=va_mb,
        champion_scorer=champ_prio_sc,
        champion_thresholds=champ_prio_th,
        registry=reg,
        live_scorer_path=live_prio_sc,
        live_config_path=live_prio_cfg,
        embedder=embedder,
        priority_rules_path=DEFAULT_PRIORITY_CONFIG_PATH,
        c_grid=(0.02, 0.05, 0.1, 0.25, 0.5, 1.0),
        pca_grid=(24, 48, 64),
        class_weight_grid=("balanced", None),
        n_oob_resamples=100,
        auto_promote=True,
    )
    cv_df: pd.DataFrame = prio_extras["cv_df"]

    # Build clean 4-row tournament table (Champion + best of each of the 3 architectures)
    rules_eng = PriorityEngine(DEFAULT_PRIORITY_CONFIG_PATH, semantic_scorer=None)
    tour_rows: list[dict[str, Any]] = [
        {
            "model_name": "Champion_Legacy_C1",
            "architecture": champ_prio_sc.architecture,
            "pca_components": champ_prio_sc.pca_components,
            "C": champ_prio_sc.C,
            "train_f1": round(prio_verdict.champion_metrics["ml_train_f1"], 4),
            "cv_f1": round(float(cv_df.loc[(cv_df["architecture"] == "multiclass_lr") & (cv_df["C"] == 1.0) & (cv_df["class_weight"] == "balanced"), "oof_macro_f1"].iloc[0]), 4),
            "val_f1": round(prio_verdict.champion_metrics["ml_val_f1"], 4),
            "train_val_gap": round(prio_verdict.champion_metrics["ml_train_val_gap"], 4),
            "cv_qwk": round(float(cv_df.loc[(cv_df["architecture"] == "multiclass_lr") & (cv_df["C"] == 1.0) & (cv_df["class_weight"] == "balanced"), "oof_qwk"].iloc[0]), 4),
            "val_qwk": round(prio_verdict.champion_metrics["val_qwk"], 4),
            "p1_recall": round(prio_verdict.champion_metrics["p1_recall"], 4),
            "sla_cost": round(prio_verdict.champion_metrics["val_sla_cost"], 4),
        }
    ]
    for arch in ("multiclass_lr", "pca_multiclass_lr", "ordinal_cumulative_lr"):
        best_a = cv_df.loc[cv_df["architecture"] == arch].sort_values("selection_score", ascending=False).iloc[0]
        cw_a = None if str(best_a["class_weight"]) == "none" else str(best_a["class_weight"])
        pk_a = None if pd.isna(best_a["pca_components"]) else int(best_a["pca_components"])
        sc_a = SemanticPriorityScorer(C=float(best_a["C"]), seed=DEFAULT_SEED, architecture=arch, pca_components=pk_a, class_weight=cw_a).fit(X_tr_it, y_tr_prio)
        pt_m = compute_priority_metrics(y_tr_prio, [PRIORITY_LEVELS[int(np.argmax(r))] for r in sc_a.predict_proba_matrix(X_tr_it)], rules_eng.cost_matrix)
        pv_m = compute_priority_metrics(y_va_prio, [PRIORITY_LEVELS[int(np.argmax(r))] for r in sc_a.predict_proba_matrix(X_va_it)], rules_eng.cost_matrix)
        tour_rows.append(
            {
                "model_name": f"Best_{arch}",
                "architecture": arch,
                "pca_components": pk_a,
                "C": float(best_a["C"]),
                "train_f1": round(pt_m["macro_f1"], 4),
                "cv_f1": round(float(best_a["oof_macro_f1"]), 4),
                "val_f1": round(pv_m["macro_f1"], 4),
                "train_val_gap": round(pt_m["macro_f1"] - pv_m["macro_f1"], 4),
                "cv_qwk": round(float(best_a["oof_qwk"]), 4),
                "val_qwk": round(pv_m["qwk"], 4),
                "p1_recall": round(pv_m["p1_recall"], 4),
                "sla_cost": round(pv_m["expected_sla_cost"], 4),
            }
        )
    tour_df = pd.DataFrame(tour_rows)
    tour_df.to_csv(RESULTS_TABLES_DIR / "e7_priority_3arch_tournament_val.csv", index=False)

    if prio_verdict.promoted:
        _sync_manifests_for_paths(["results/models/e6_priority_scorer.joblib", "results/models/e6_priority_config.json"])

    # FIX 2: Summarizer Corporate-Footer Cleanup Verification across real K*=6 clusters
    clusterer = SphericalKMeansClusterer.load(MODELS_DIR / "e5_clusterer.joblib")
    val_c_idx, _ = clusterer.predict_cluster_and_max_sim(X_va_it)
    sum_rows = []
    c1_excerpt = ""
    for ci in sorted(set(val_c_idx.tolist())):
        idxs = [i for i, v in enumerate(val_c_idx.tolist()) if v == ci]
        emails = [{"email_id": str(val_it["email_id"].iloc[i]), "masked_subject": va_ms[i], "masked_body": va_mb[i]} for i in idxs]
        bm = benchmark_summarization_methods(emails, embedder=embedder, external_centroid=clusterer.centroids_[ci], max_sentences=3, max_summary_chars=600)
        mmr = bm["personalized_lexrank_submod_mmr"]
        if ci == 1:
            c1_excerpt = str(mmr["summary_text"])[:320]
        sum_rows.append(
            {
                "cluster_index": int(ci),
                "label": clusterer.cluster_metadata_[ci].label_name,
                "n_emails": len(emails),
                "faithfulness": mmr["extractive_faithfulness"],
                "redundancy": round(mmr["mean_pairwise_redundancy"], 4),
                "centroid_coverage": round(mmr["centroid_coverage"], 4),
                "email_coverage_ratio": round(mmr["email_coverage_ratio"], 4),
                "has_corporate_footer": bool("solution engineering" in mmr["summary_text"].lower() or "tower wing" in mmr["summary_text"].lower()),
            }
        )
    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(RESULTS_TABLES_DIR / "e7_summarizer_cleanup_val.csv", index=False)

    # FIX 3: Gatekeeper Fine-CV Check (0.005 step + class_weight_grid)
    _, _, tr_all_t = _preprocess(train_full)
    _, _, va_all_t = _preprocess(val_full)
    X_tr_all = embedder.encode(tr_all_t, cache_tag="e1_train")
    X_va_all = embedder.encode(va_all_t, cache_tag="e1_val")
    y_tr_all = np.asarray([0 if str(d) == "NON_IT" else 1 for d in train_full["department"].tolist()], dtype=np.int64)
    y_va_all = np.asarray([0 if str(d) == "NON_IT" else 1 for d in val_full["department"].tolist()], dtype=np.int64)
    hn_va = np.asarray([int(float(x)) if pd.notna(x) and str(x).strip() != "" else 0 for x in val_full["is_hard_negative"].tolist()], dtype=np.int64)
    leg_gk = GatekeeperModel.load(live_gk, embedder=embedder)
    leg_gk_tr = compute_gatekeeper_metrics(y_tr_all, leg_gk.predict_proba_it(tr_all_t, X_emb=X_tr_all), leg_gk.threshold)
    leg_gk_va = compute_gatekeeper_metrics(y_va_all, leg_gk.predict_proba_it(va_all_t, X_emb=X_va_all), leg_gk.threshold, hn_va)
    gk_cands, _, gk_oof = tune_gatekeeper_candidates_cv(
        tr_all_t, X_tr_all, y_tr_all, class_weight_grid=("balanced", None), n_splits=5, seed=DEFAULT_SEED, embedder=embedder
    )
    gk_best_name = ""
    gk_best_m: dict[str, Any] = {}
    gk_best_gap = 999.0
    gk_best_mdl: GatekeeperModel | None = None
    for gn, gm in gk_cands.items():
        tp = gm.predict_proba_it(tr_all_t, X_emb=X_tr_all)
        vp = gm.predict_proba_it(va_all_t, X_emb=X_va_all)
        tau_s, _ = calibrate_gatekeeper_threshold_with_oob_audit(y_va_all, vp, hn_va, step=0.005, n_bootstrap=100, seed=DEFAULT_SEED)
        gm.threshold = float(tau_s)
        gm.metadata["threshold"] = float(tau_s)
        tm = compute_gatekeeper_metrics(y_tr_all, tp, tau_s)
        vm = compute_gatekeeper_metrics(y_va_all, vp, tau_s, hn_va)
        if not gk_best_m or vm["gk_eoc_per_1000"] < gk_best_m["gk_eoc_per_1000"]:
            gk_best_name, gk_best_m, gk_best_gap, gk_best_mdl = gn, vm, float(tm["macro_f1"] - vm["macro_f1"]), gm

    gk_gates = {
        "gap_reduced_by_0_02": bool(gk_best_gap < (leg_gk_tr["macro_f1"] - leg_gk_va["macro_f1"]) - 0.02),
        "pr_auc_non_regression": bool(gk_best_m["pr_auc"] >= leg_gk_va["pr_auc"] - 0.005),
        "fpr_caps_satisfied": bool(gk_best_m["hard_neg_fpr"] <= 0.10 and gk_best_m["overall_fpr"] <= 0.20),
        "cost_non_regression": bool(gk_best_m["gk_eoc_per_1000"] <= leg_gk_va["gk_eoc_per_1000"] + 25.0),
    }
    gk_promoted = False
    if all(gk_gates.values()) and gk_best_mdl is not None:
        with tempfile.TemporaryDirectory(prefix="cp_gk_s62_") as td_g:
            cg = Path(td_g) / "e1_gatekeeper.joblib"
            gk_best_mdl.save(cg)
            reg.promote_artifact("gatekeeper_bundle", cg, live_gk, artifact_key="gatekeeper", reason="step6_2_fine_cv_upgrade")
            gk_promoted = True
            _sync_manifests_for_paths(["results/models/e1_gatekeeper.joblib"])
    gk_fine_out = _json_safe(
        {
            "legacy_eoc": leg_gk_va["gk_eoc_per_1000"],
            "legacy_gap": leg_gk_tr["macro_f1"] - leg_gk_va["macro_f1"],
            "winner_name": gk_best_name,
            "winner_tau": gk_best_m["threshold"],
            "winner_val_f1": gk_best_m["macro_f1"],
            "winner_pr_auc": gk_best_m["pr_auc"],
            "winner_eoc": gk_best_m["gk_eoc_per_1000"],
            "winner_gap": gk_best_gap,
            "winner_hard_neg_fpr": gk_best_m["hard_neg_fpr"],
            "winner_overall_fpr": gk_best_m["overall_fpr"],
            "gates": gk_gates,
            "promoted": gk_promoted,
        }
    )
    _atomic_write_json(RESULTS_TABLES_DIR / "e7_gatekeeper_fine_cv_val.json", gk_fine_out)

    # 6-Path Adversarial MLOps Lifecycle Proof
    champ_clf = ITDepartmentClassifier.load(MODELS_DIR / "e2_winner_classifier.joblib", embedder=embedder)
    drift_mon = DriftMonitor(DriftBaseline.load_json(MODELS_DIR / "e6_drift_baseline.json"))
    six_paths = _run_six_path_mlops_proof(
        embedder=embedder,
        champion_clf=champ_clf,
        X_tr_it=X_tr_it,
        y_tr_it=y_tr_dept,
        X_va_it=X_va_it,
        y_va_it=y_va_dept,
        drift_monitor=drift_mon,
    )
    _atomic_write_json(RESULTS_TABLES_DIR / "e7_shadow_retrain_lifecycle_val.json", six_paths)

    # Render 2 publication-grade 300-DPI figures
    fig1 = RESULTS_FIGURES_DIR / "e7_priority_ordinal_regularization_val.png"
    fig2 = RESULTS_FIGURES_DIR / "e7_shadow_retrain_security_val.png"
    _plot_fig1_priority_3arch(tour_df, cv_df, fig1)
    before_after = {
        "Prio_Gap": (float(prio_verdict.champion_metrics["ml_train_val_gap"]), float(prio_verdict.candidate_metrics["ml_train_val_gap"])),
        "Prio_Val_QWK": (float(prio_verdict.champion_metrics["val_qwk"]), float(prio_verdict.candidate_metrics["val_qwk"])),
        "Prio_P1_Rec": (float(prio_verdict.champion_metrics["p1_recall"]), float(prio_verdict.candidate_metrics["p1_recall"])),
        "Sum_Redund": (0.3769, float(sum_df["redundancy"].mean())),
    }
    _plot_fig2_mlops_security(before_after, six_paths, fig2)
    f1w, f1h = _read_png_dims(fig1)
    f2w, f2h = _read_png_dims(fig2)
    if f1w < MIN_FIG_W or f2w < MIN_FIG_W:
        raise RuntimeError(f"Figure width < {MIN_FIG_W}px: {f1w}, {f2w}")

    reg_integ = reg.verify_registry_integrity()
    meta = _json_safe(
        {
            "step": "PHASE6_STEP6_2",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "priority_verdict": prio_verdict.to_dict(),
            "priority_oob_audit": prio_extras["oob_audit"],
            "priority_shuffled_qwk": prio_extras["shuffled_qwk"],
            "summarizer_cluster1_excerpt": c1_excerpt,
            "summarizer_cluster1_has_footer": bool(sum_df.loc[sum_df["cluster_index"] == 1, "has_corporate_footer"].iloc[0]) if 1 in set(sum_df["cluster_index"]) else False,
            "summarizer_mean_redundancy": float(sum_df["redundancy"].mean()),
            "summarizer_mean_coverage": float(sum_df["centroid_coverage"].mean()),
            "gatekeeper_fine_cv": gk_fine_out,
            "six_paths_all_passed": all(v["passed"] for v in six_paths.values()),
            "registry_integrity": reg_integ,
            "figures": {
                fig1.name: {"width_px": f1w, "height_px": f1h, "size_kb": round(fig1.stat().st_size / 1024.0, 2)},
                fig2.name: {"width_px": f2w, "height_px": f2h, "size_kb": round(fig2.stat().st_size / 1024.0, 2)},
            },
        }
    )
    _atomic_write_json(RESULTS_TABLES_DIR / "e7_step62_metadata_val.json", meta)

    # Update PHASE6_HARDENING_MANIFEST.json cleanly
    if P6_MANIFEST.exists():
        p6 = json.loads(P6_MANIFEST.read_text(encoding="utf-8"))
        p6["step6_2_priority_promoted"] = bool(prio_verdict.promoted)
        p6["step6_2_gatekeeper_promoted"] = bool(gk_promoted)
        p6["step6_2_six_paths_passed"] = bool(meta["six_paths_all_passed"])
        p6["registry_integrity_ok"] = bool(reg_integ["integrity_ok"])
        _atomic_write_json(P6_MANIFEST, p6)

    md = [
        "# Phase 6 Step 6.2 — MLOps Retrainer, Registry & Past-Phase Fixes Summary",
        "",
        f"- **Priority Bundle Promoted:** `{prio_verdict.promoted}` (`shadow_passed={prio_verdict.shadow_passed}`, winner=`{prio_verdict.candidate_metrics['architecture']}`, `C={prio_verdict.candidate_metrics['C']}`, `pca={prio_verdict.candidate_metrics['pca_components']}`)",
        f"- **Gatekeeper Fine-CV Promoted:** `{gk_promoted}` (`winner={gk_best_name}`, `tau={gk_fine_out['winner_tau']}`, `eoc={gk_fine_out['winner_eoc']}`)",
        f"- **6-Path MLOps Proof:** `{meta['six_paths_all_passed']}` | **Registry Integrity:** `{reg_integ['integrity_ok']}`",
        "",
        "## Priority 3-Architecture Tournament",
        _df_to_md(tour_df),
        "",
        "## Summarizer Cleanup (K*=6 Real Val Clusters)",
        _df_to_md(sum_df),
        "",
    ]
    (RESULTS_TABLES_DIR / "e7_step62_summary_val.md").write_text("\n".join(md), encoding="utf-8", newline="\n")
    print(
        f"STEP 6.2 COMPLETE | prio_promoted={prio_verdict.promoted} | gk_promoted={gk_promoted} "
        f"| 6paths={meta['six_paths_all_passed']} | reg_ok={reg_integ['integrity_ok']} "
        f"| c1_footer={meta['summarizer_cluster1_has_footer']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
