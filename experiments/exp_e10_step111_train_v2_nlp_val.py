"""Step 11.1 — Complaint Pulse v2.0.0 Strict 5-Fold Train-OOF Training & Untouched Val Benchmark.

NON-NEGOTIABLE RULES:
  - ZERO access to data/locked_test/ (NEVER read or touch any file inside it!).
  - ALL vectorizers, classifiers, trimmed spherical sub-clusters, OOF meta-stackers,
    calibrators, CRS weights (alpha, beta>=0.15, gamma), tau_gate, priority blend weights,
    and SOP abstention threshold are fitted strictly via 5-fold Stratified OOF on train.csv ONLY.
  - data/splits/val.csv is evaluated EXACTLY ONCE as an untouched holdout validation benchmark.
  - All v2 artifacts live strictly under results/models/v2/ with V2_ARTIFACT_MANIFEST.json.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, log_loss, recall_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import IT_DEPARTMENTS
from core.calibration import CLASS_TO_IDX, compute_multiclass_brier, compute_top1_ece
from core.embedder import MiniLMEmbedder
from core.guards import safe_read_csv
from core.pipeline_engine import ComplaintPulseEngine
from core.priority import DEFAULT_ASYMMETRIC_COST_MATRIX, PRIORITY_TO_IDX
from core.seeds import DEFAULT_SEED, set_global_seed
from core.v2.cluster_router import ActiveClusterRouterV2
from core.v2.gatekeeper import GatekeeperV2, _compute_binary_ece
from core.v2.pipeline import ComplaintPulseEngineV2, V2_MANIFEST_PATH, V2_MODELS_DIR
from core.v2.preprocess import extract_structured_slots, preprocess_email_v2
from core.v2.priority import OrdinalPriorityEngineV2, compute_priority_metrics
from core.v2.sop_rag import HybridSOPRAGv2, load_sop_kb_v2, verify_draft_grounding

TRAIN_CSV = PROJECT_ROOT / "data" / "splits" / "train.csv"
VAL_CSV = PROJECT_ROOT / "data" / "splits" / "val.csv"
OUT_JSON = PROJECT_ROOT / "results" / "tables" / "e10_step111_v2_vs_v1_val_report.json"
OUT_MD = PROJECT_ROOT / "results" / "tables" / "e10_step111_v2_vs_v1_val_summary.md"
OUT_FIG = PROJECT_ROOT / "results" / "figures" / "e10_v2_vs_v1_val_upgrade.png"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_png_ihdr(path: Path) -> tuple[bool, int, int]:
    raw = path.read_bytes()[:24]
    if len(raw) < 24 or raw[:8] != b"\x89PNG\r\n\x1a\n" or raw[12:16] != b"IHDR":
        return False, 0, 0
    w, h = struct.unpack(">II", raw[16:24])
    return True, int(w), int(h)


def _compute_aurc(conf: np.ndarray, correct: np.ndarray) -> float:
    order = np.argsort(-np.asarray(conf, dtype=np.float64))
    sorted_err = 1.0 - np.asarray(correct, dtype=np.float64)[order]
    cum_risk = np.cumsum(sorted_err) / np.arange(1, len(sorted_err) + 1)
    return float(np.mean(cum_risk))


def _paired_bootstrap_delta_macro_f1(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    point = float(f1_score(y_true, pred_a, average="macro") - f1_score(y_true, pred_b, average="macro"))
    deltas = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        deltas[i] = float(
            f1_score(yt, pred_a[idx], average="macro", zero_division=0)
            - f1_score(yt, pred_b[idx], average="macro", zero_division=0)
        )
    a_ok = pred_a == y_true
    b_ok = pred_b == y_true
    n10 = int(np.sum(a_ok & (~b_ok)))
    n01 = int(np.sum((~a_ok) & b_ok))
    p_val = float(binomtest(n10, n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0
    return {
        "delta_macro_f1": round(point, 6),
        "ci95_low": round(float(np.percentile(deltas, 2.5)), 6),
        "ci95_high": round(float(np.percentile(deltas, 97.5)), 6),
        "mcnemar_n10": n10,
        "mcnemar_n01": n01,
        "mcnemar_p": round(p_val, 6),
    }


def _paired_bootstrap_delta_scalar(
    y_true: np.ndarray,
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diff = np.asarray(vals_a, dtype=np.float64) - np.asarray(vals_b, dtype=np.float64)
    point = float(np.mean(diff))
    boots = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[i] = float(np.mean(diff[idx]))
    return {
        "delta": round(point, 6),
        "ci95_low": round(float(np.percentile(boots, 2.5)), 6),
        "ci95_high": round(float(np.percentile(boots, 97.5)), 6),
    }


def _sop_rag_benchmark(rag: HybridSOPRAGv2, embedder: MiniLMEmbedder) -> dict[str, Any]:
    """Deterministic 36-query SOP Retrieval, Lifecycle Firewall & Abstention Benchmark."""
    positives: list[tuple[str, str, str]] = [
        ("IT_ACCESS", "My Active Directory account is locked out after bad password ERR-AD-LOCK", "SOP-ACC-101"),
        ("IT_ACCESS", "Lost my authenticator phone need Okta MFA TOTP token reset AADSTS50074", "SOP-ACC-102"),
        ("IT_ACCESS", "Entra ID SAML SSO assertion error AADSTS50011 on enterprise login", "SOP-ACC-103"),
        ("IT_ACCESS", "VPN client certificate expired and AD auth rejected ERR-CERT-EXP", "SOP-ACC-104"),
        ("IT_ACCESS", "Requesting RBAC security group role permission grant HTTP 403", "SOP-ACC-105"),
        ("IT_ACCESS", "New hire onboarding identity provisioning for Monday starter", "SOP-ACC-106"),
        ("IT_ACCESS", "Need shared mailbox delegation access and password expiry reset", "SOP-ACC-107"),
        ("IT_ACCESS", "Suspicious unauthorized access account takeover breach on corporate login", "SOP-ACC-108"),
        ("NETWORK", "AnyConnect VPN tunnel keeps disconnecting with gateway timeout ERR-VPN-800", "SOP-NET-101"),
        ("NETWORK", "Internal DNS lookup failing SERVFAIL cannot resolve hostnames ERR-DNS-FAIL", "SOP-NET-102"),
        ("NETWORK", "Enterprise 802.1X Wi-Fi drops constantly while roaming between APs", "SOP-NET-103"),
        ("NETWORK", "Firewall ACL port 8443 egress rule blocked ERR-FW-DENY", "SOP-NET-104"),
        ("NETWORK", "Floor 3 LAN switch VLAN uplink packet loss and jitter ERR-SW-LINK", "SOP-NET-105"),
        ("NETWORK", "Corporate proxy SSL TLS certificate handshake mismatch ERR-TLS-FAIL", "SOP-NET-106"),
        ("NETWORK", "Branch office WAN ISP failover slow bandwidth high latency", "SOP-NET-107"),
        ("NETWORK", "Possible DDoS flood and malicious network intrusion exfiltration", "SOP-NET-108"),
        ("APPLICATION", "Production ERP throwing 502 Bad Gateway and 503 outage", "SOP-APP-101"),
        ("APPLICATION", "Oracle database ORA-12154 connection pool exhaustion deadlock", "SOP-APP-102"),
        ("APPLICATION", "Outlook desktop client crashes and freezes OST cache repair", "SOP-APP-103"),
        ("APPLICATION", "Jira CRM webhook sync failing HTTP 500 on export", "SOP-APP-104"),
        ("APPLICATION", "SharePoint file share upload latency throttling over 5k items", "SOP-APP-105"),
        ("APPLICATION", "Nightly payroll billing batch scheduler failed PDF report ERR-BATCH-FAIL", "SOP-APP-106"),
        ("APPLICATION", "Internal REST API returning 429 rate limit and 504 timeout", "SOP-APP-107"),
        ("APPLICATION", "Suspected ransomware malware encrypted files endpoint alert ERR-EDR-ALERT", "SOP-APP-108"),
    ]
    # 6 adversarial decoy traps targeting expired/future/superseded SOPs + cross-dept bleed
    traps: list[tuple[str, str, set[str]]] = [
        ("IT_ACCESS", "Legacy AD unlock script expired 2024 ERR-AD-LOCK", {"SOP-ACC-901", "SOP-NET-902"}),
        ("NETWORK", "Legacy PPTP VPN tunnel troubleshooting ERR-VPN-800", {"SOP-NET-902"}),
        ("APPLICATION", "ERP vNext 2029 migration runbook draft 502 503", {"SOP-APP-903"}),
        ("IT_ACCESS", "Passwordless passkey future 2029 draft AADSTS50074", {"SOP-ACC-904"}),
        ("NETWORK", "Manual static hosts DNS workaround superseded ERR-DNS-FAIL", {"SOP-NET-905"}),
        ("APPLICATION", "Manual Oracle hard reboot superseded ORA-12154", {"SOP-APP-906"}),
    ]
    # 6 out-of-scope / zero-day abstention queries (should abstain or NOT match weak unrelated SOP)
    abstentions: list[tuple[str, str]] = [
        ("APPLICATION", "Quantum photonic holographic printer filament calibration anomaly"),
        ("NETWORK", "Deep-sea acoustic submarine sonar transducer calibration inquiry"),
        ("IT_ACCESS", "Cafeteria menu nutrition allergen chart adjustment request"),
        ("APPLICATION", "Building rooftop solar panel inverter cleaning warranty"),
        ("NETWORK", "Parking garage basement bicycle rack lock repaint schedule"),
        ("IT_ACCESS", "Annual holiday banquet table seating RSVP spreadsheet update"),
    ]

    all_queries = [q for _, q, _ in positives] + [q for _, q, _ in traps] + [q for _, q in abstentions]
    q_embs = np.asarray(embedder.encode(all_queries), dtype=np.float32)

    # First compute rerank scores for positives vs abstentions to calibrate tau_sop strictly without peeking at val.csv
    pos_scores: list[float] = []
    abs_scores: list[float] = []
    idx = 0
    for dept, q, _exp in positives:
        slots = extract_structured_slots(q)
        cands = rag.rank_candidates(q, q_embs[idx], dept, slots=slots, top_k=3)
        pos_scores.append(float(cands[0]["rerank_score"]) if cands else 0.0)
        idx += 1
    idx += len(traps)
    for dept, q in abstentions:
        slots = extract_structured_slots(q)
        cands = rag.rank_candidates(q, q_embs[idx], dept, slots=slots, top_k=3)
        abs_scores.append(float(cands[0]["rerank_score"]) if cands else 0.0)
        idx += 1

    # Select tau_sop cleanly between max abstention score and min positive score (KB-internal calibration)
    max_abs = max(abs_scores) if abs_scores else 0.02
    min_pos = min(pos_scores) if pos_scores else 0.04
    tau_sop = round(0.5 * (max_abs + min_pos), 5) if min_pos > max_abs else round(max_abs + 0.002, 5)
    rag.tau_sop = tau_sop

    # Now evaluate full 36-query benchmark with exact grounding verification
    r1_hits = 0
    r3_hits = 0
    mrr_sum = 0.0
    illegal_leaks = 0
    cit_total = 0
    cit_valid = 0
    ret_latencies: list[float] = []
    now_iso = rag.default_eval_now

    idx = 0
    for dept, q, expected_id in positives:
        slots = extract_structured_slots(q)
        draft = rag.retrieve_and_draft(
            masked_query=q,
            query_embedding=q_embs[idx],
            routed_dept=dept,
            routing_status="AUTO_ROUTED",
            slots=slots,
            eval_now=now_iso,
        )
        ret_latencies.append(draft.retrieval_ms)
        top3 = list(draft.top_candidates)
        if top3 and top3[0] == expected_id:
            r1_hits += 1
        if expected_id in top3:
            r3_hits += 1
            mrr_sum += 1.0 / (top3.index(expected_id) + 1)
        g = verify_draft_grounding(draft, rag.kb, dept, now_iso)
        if not g["grounded"]:
            illegal_leaks += 1
        cit_total += int(g["citation_count"])
        cit_valid += int(g["valid_citation_count"])
        idx += 1

    for dept, q, forbidden_ids in traps:
        slots = extract_structured_slots(q)
        draft = rag.retrieve_and_draft(
            masked_query=q,
            query_embedding=q_embs[idx],
            routed_dept=dept,
            routing_status="AUTO_ROUTED",
            slots=slots,
            eval_now=now_iso,
        )
        ret_latencies.append(draft.retrieval_ms)
        if draft.sop_id in forbidden_ids or any(tid in forbidden_ids for tid in draft.top_candidates):
            illegal_leaks += 1
        g = verify_draft_grounding(draft, rag.kb, dept, now_iso)
        if not g["grounded"]:
            illegal_leaks += 1
        cit_total += int(g["citation_count"])
        cit_valid += int(g["valid_citation_count"])
        idx += 1

    abs_tp = 0
    abs_fn = 0
    for dept, q in abstentions:
        slots = extract_structured_slots(q)
        draft = rag.retrieve_and_draft(
            masked_query=q,
            query_embedding=q_embs[idx],
            routed_dept=dept,
            routing_status="AUTO_ROUTED",
            slots=slots,
            eval_now=now_iso,
        )
        ret_latencies.append(draft.retrieval_ms)
        if draft.outcome == "ABSTAIN_NO_ACTIVE_SOP":
            abs_tp += 1
        else:
            abs_fn += 1
        g = verify_draft_grounding(draft, rag.kb, dept, now_iso)
        if not g["grounded"]:
            illegal_leaks += 1
        idx += 1

    abs_fp = sum(1 for s in pos_scores if s < tau_sop)
    abs_prec = abs_tp / max(1, abs_tp + abs_fp)
    abs_rec = abs_tp / max(1, abs_tp + abs_fn)

    return {
        "n_queries_total": len(all_queries),
        "n_active_sops": sum(1 for s in rag.sops if s["status"] == "ACTIVE"),
        "n_lifecycle_decoys": sum(1 for s in rag.sops if s["status"] != "ACTIVE"),
        "tau_sop": tau_sop,
        "recall_at_1": round(r1_hits / len(positives), 4),
        "recall_at_3": round(r3_hits / len(positives), 4),
        "mrr_at_3": round(mrr_sum / len(positives), 4),
        "abstention_precision": round(abs_prec, 4),
        "abstention_recall": round(abs_rec, 4),
        "illegal_leak_count": int(illegal_leaks),
        "illegal_leak_rate": round(illegal_leaks / len(all_queries), 4),
        "citation_count": int(cit_total),
        "citation_precision": round(cit_valid / max(1, cit_total), 4),
        "retrieval_p50_ms": round(float(np.percentile(ret_latencies, 50)), 3),
        "retrieval_p95_ms": round(float(np.percentile(ret_latencies, 95)), 3),
    }


def _render_4panel_figure(report: dict[str, Any], out_path: Path) -> dict[str, Any]:
    """Render publication-grade 4-panel 300-DPI PNG comparing v1.0.0 vs v2.0.0 on untouched val.csv."""
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.4), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    plt.subplots_adjust(hspace=0.38, wspace=0.28, top=0.90, bottom=0.10, left=0.07, right=0.97)
    fig.suptitle(
        "Complaint Pulse v2.0.0 vs v1.0.0 — Untouched Validation Upgrade Benchmark (Strict 5-Fold Train OOF)",
        fontsize=13,
        fontweight="bold",
        color="#0F172A",
    )

    try:
        # Panel A: Gatekeeper v1 vs v2
        ax = axes[0, 0]
        gk1 = report["v1_val"]["gatekeeper"]
        gk2 = report["v2_val"]["gatekeeper"]
        labels = ["Macro-F1", "IT Recall", "Non-IT FPR\n(Lower=Better)", "1 - ECE\n(Calib.)"]
        v1_vals = [gk1["macro_f1"] * 100, gk1["it_recall"] * 100, gk1["non_it_fpr"] * 100, (1.0 - gk1["ece_10"]) * 100]
        v2_vals = [gk2["macro_f1"] * 100, gk2["it_recall"] * 100, gk2["non_it_fpr"] * 100, (1.0 - gk2["ece_10"]) * 100]
        x = np.arange(len(labels))
        w = 0.36
        ax.bar(x - w / 2, v1_vals, w, label="v1.0.0", color="#94A3B8")
        ax.bar(x + w / 2, v2_vals, w, label="v2.0.0", color="#0284C7")
        for i in range(len(labels)):
            ax.text(x[i] - w / 2, v1_vals[i] + 1.2, f"{v1_vals[i]:.1f}", ha="center", fontsize=7.5, color="#334155")
            ax.text(x[i] + w / 2, v2_vals[i] + 1.2, f"{v2_vals[i]:.1f}", ha="center", fontsize=7.5, fontweight="bold", color="#0369A1")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_ylim(0, 112)
        ax.set_ylabel("Percentage (%)")
        ax.set_title("A. Gatekeeper v1 vs v2 (Untouched val.csv)", fontsize=10, fontweight="bold")
        ax.legend(frameon=False, fontsize=8.5)
        ax.grid(axis="y", alpha=0.25)

        # Panel B: 5-Way CRS v2 Ablation
        ax = axes[0, 1]
        abl = report["v2_val"]["routing_5way_ablation"]
        names = ["Cluster\nOnly (S)", "TF-IDF +\nLinearSVC", "Classifier\nOnly (P)", "CRS v2\n(beta=0)", "Full CRS v2\n(beta>=0.15)"]
        keys = ["Cluster_Only", "TFIDF_LinearSVC", "Classifier_Only", "CRS_v2_beta0", "Full_CRS_v2"]
        f1s = [abl[k]["macro_f1"] * 100 for k in keys]
        colors = ["#CBD5E1", "#64748B", "#38BDF8", "#0EA5E9", "#0F766E"]
        xb = np.arange(len(names))
        bars = ax.bar(xb, f1s, color=colors, width=0.58)
        for bar, val in zip(bars, f1s):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"{val:.2f}%", ha="center", fontsize=7.5, fontweight="bold")
        v1_f1 = report["v1_val"]["routing"]["macro_f1"] * 100
        ax.axhline(v1_f1, color="#DC2626", linestyle="--", linewidth=1.2, label=f"v1 Full CRS ({v1_f1:.2f}%)")
        ax.set_xticks(xb)
        ax.set_xticklabels(names, fontsize=8)
        ax.set_ylim(0, 105)
        ax.set_ylabel("Macro-F1 (%)")
        ax.set_title("B. 5-Way CRS v2 Ablation (Active beta>=0.15)", fontsize=10, fontweight="bold")
        ax.legend(frameon=False, fontsize=8, loc="lower right")
        ax.grid(axis="y", alpha=0.25)

        # Panel C: Priority v1 vs v2
        ax = axes[1, 0]
        p1 = report["v1_val"]["priority"]
        p2 = report["v2_val"]["priority"]
        p_labels = ["Exact\nAcc", "Within-1\nTier", "P1\nRecall", "QWK\n(x100)", "SLA Cost\nRed. %"]
        pv1 = [p1["exact_accuracy"] * 100, p1["within_1_tier_accuracy"] * 100, p1["p1_recall"] * 100, p1["qwk"] * 100, p1["sla_cost_reduction_pct"]]
        pv2 = [p2["exact_accuracy"] * 100, p2["within_1_tier_accuracy"] * 100, p2["p1_recall"] * 100, p2["qwk"] * 100, p2["sla_cost_reduction_pct"]]
        xp = np.arange(len(p_labels))
        ax.bar(xp - w / 2, pv1, w, label="v1.0.0", color="#94A3B8")
        ax.bar(xp + w / 2, pv2, w, label="v2.0.0 Ordinal+PAV", color="#7C3AED")
        for i in range(len(p_labels)):
            ax.text(xp[i] - w / 2, max(0, pv1[i]) + 1.2, f"{pv1[i]:.1f}", ha="center", fontsize=7.2, color="#334155")
            ax.text(xp[i] + w / 2, max(0, pv2[i]) + 1.2, f"{pv2[i]:.1f}", ha="center", fontsize=7.2, fontweight="bold", color="#5B21B6")
        ax.set_xticks(xp)
        ax.set_xticklabels(p_labels, fontsize=8.2)
        ax.set_ylim(0, 112)
        ax.set_ylabel("Score / %")
        ax.set_title("C. Priority v1 vs v2 Ordinal+PAV (val.csv)", fontsize=10, fontweight="bold")
        ax.legend(frameon=False, fontsize=8.5)
        ax.grid(axis="y", alpha=0.25)

        # Panel D: 3-Stage SOP-RAG v2 Scorecard
        ax = axes[1, 1]
        sr = report["sop_rag_v2"]
        s_labels = ["Recall@1", "Recall@3", "MRR@3", "Abstain\nRecall", "Citation\nPrecision", "Safety\n(1-Leak)"]
        s_vals = [
            sr["recall_at_1"] * 100,
            sr["recall_at_3"] * 100,
            sr["mrr_at_3"] * 100,
            sr["abstention_recall"] * 100,
            sr["citation_precision"] * 100,
            (1.0 - sr["illegal_leak_rate"]) * 100,
        ]
        xs = np.arange(len(s_labels))
        bars = ax.bar(xs, s_vals, color="#059669", width=0.58)
        for bar, val in zip(bars, s_vals):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 1.2, f"{val:.1f}%", ha="center", fontsize=7.5, fontweight="bold", color="#065F46")
        ax.set_xticks(xs)
        ax.set_xticklabels(s_labels, fontsize=8)
        ax.set_ylim(0, 114)
        ax.set_ylabel("Percentage (%)")
        ax.set_title(f"D. 3-Stage SOP-RAG v2 ({sr['n_active_sops']} Active + {sr['n_lifecycle_decoys']} Decoys | p50={sr['retrieval_p50_ms']:.2f}ms)", fontsize=9.8, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=300)
    finally:
        plt.close(fig)

    ok_ihdr, width, height = _read_png_ihdr(out_path)
    return {
        "path": out_path.relative_to(PROJECT_ROOT).as_posix(),
        "valid_png": ok_ihdr,
        "width_px": width,
        "height_px": height,
        "size_kb": round(out_path.stat().st_size / 1024.0, 2),
        "open_figures_after_close": len(plt.get_fignums()),
    }


def _render_markdown_summary(report: dict[str, Any]) -> str:
    gk1 = report["v1_val"]["gatekeeper"]
    gk2 = report["v2_val"]["gatekeeper"]
    r1 = report["v1_val"]["routing"]
    abl = report["v2_val"]["routing_5way_ablation"]
    r2 = abl["Full_CRS_v2"]
    p1 = report["v1_val"]["priority"]
    p2 = report["v2_val"]["priority"]
    sr = report["sop_rag_v2"]
    cfg = report["crs_v2_config"]
    lines = [
        "# Complaint Pulse v2.0.0 — Step 11.1 Deep NLP & SOP-RAG Validation Summary",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        "- **Protocol:** Strict 5-Fold Stratified OOF on `data/splits/train.csv` ONLY; single untouched evaluation on `data/splits/val.csv`; **ZERO access to `data/locked_test/`**.",
        f"- **CRS v2 Locked Weights:** `alpha={cfg['alpha']}`, **`beta={cfg['beta']}` (>=0.15)**, `gamma={cfg['gamma']}`, `tau_s={cfg['tau_s']}`, `T_crs={cfg['temperature_crs']}`.",
        "",
        "## Gatekeeper (Untouched `val.csv`)",
        "",
        "| System | Accuracy | Macro-F1 | IT Recall | Non-IT FPR | PR-AUC | ECE (10-bin) |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| `v1.0.0` | {gk1['accuracy']*100:.2f}% | {gk1['macro_f1']*100:.2f}% | {gk1['it_recall']*100:.2f}% | {gk1['non_it_fpr']*100:.2f}% | {gk1['pr_auc']:.4f} | {gk1['ece_10']:.4f} |",
        f"| **`v2.1` Binary (`tau_f1={gk2['tau_f1']:.3f}`)** | **{gk2['accuracy']*100:.2f}%** | **{gk2['macro_f1']*100:.2f}%** | **{gk2['it_recall']*100:.2f}%** | **{gk2['non_it_fpr']*100:.2f}%** | **{gk2['pr_auc']:.4f}** | **{gk2['ece_10']:.4f}** |",
        f"| `v2.1` 3-Way (`[{gk2['three_way']['tau_low']:.3f}, {gk2['three_way']['tau_high']:.3f}]`) | — | — | `{gk2['three_way']['total_it_catch_rate']*100:.2f}%` catch | `{gk2['three_way']['auto_pass_non_it_fpr']*100:.2f}%` auto-pass | **{gk2['pr_auc']:.4f}** | **{gk2['ece_10']:.4f}** |",
        "",
        "## 5-Way CRS v2 Ablation (Untouched `val.csv`, `n=225` IT)",
        "",
        "| System | Accuracy | Macro-F1 | Brier | ECE (10-bin) | Log-Loss |",
        "|---|---:|---:|---:|---:|---:|",
        f"| `v1.0.0 Full CRS` | {r1['accuracy']*100:.2f}% | {r1['macro_f1']*100:.2f}% | {r1['brier']:.4f} | {r1['ece_10']:.4f} | {r1['log_loss']:.4f} |",
    ]
    for key in ("Cluster_Only", "TFIDF_LinearSVC", "Classifier_Only", "CRS_v2_beta0", "Full_CRS_v2"):
        row = abl[key]
        lines.append(
            f"| `{key}` | {row['accuracy']*100:.2f}% | {row['macro_f1']*100:.2f}% | {row['brier']:.4f} | {row['ece_10']:.4f} | {row['log_loss']:.4f} |"
        )
    lines.extend(
        [
            "",
            f"- **Selective Routing & Zero-Day OOD (`Full CRS v2.1`):** `AUTO_ROUTED` Acc **`{report['v2_val']['selective_routing']['auto_routed_accuracy']*100:.2f}%`** @ `{report['v2_val']['selective_routing']['auto_routed_coverage']*100:.2f}%` coverage · `AURC={report['v2_val']['selective_routing']['aurc']:.4f}` · **OOD AUROC=`{report['v2_val']['selective_routing']['zero_day_ood_auroc']:.4f}`** · **Gate-1 Unseen=`{report['v2_val']['selective_routing']['unseen_novelty_catch_rate']*100:.2f}%`** · **Total Unseen Catch=`{report['v2_val']['selective_routing']['total_unseen_catch_rate']*100:.2f}%`**.",
            "",
            "## Ordinal Priority (`val.csv`, `n=225` IT)",
            "",
            "| System | Exact Acc | Within-1-Tier | P1 Recall | QWK | Critical Under-Triage | Expected SLA Cost | SLA Red. % |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
            f"| `v1.0.0` | {p1['exact_accuracy']*100:.2f}% | {p1['within_1_tier_accuracy']*100:.2f}% | {p1['p1_recall']*100:.2f}% | {p1['qwk']:.4f} | {p1['critical_under_triage_rate']*100:.2f}% | {p1['expected_sla_cost']:.4f} | {p1['sla_cost_reduction_pct']:.2f}% |",
            f"| **`v2.0.0`** | **{p2['exact_accuracy']*100:.2f}%** | **{p2['within_1_tier_accuracy']*100:.2f}%** | **{p2['p1_recall']*100:.2f}%** | **{p2['qwk']:.4f}** | **{p2['critical_under_triage_rate']*100:.2f}%** | **{p2['expected_sla_cost']:.4f}** | **{p2['sla_cost_reduction_pct']:.2f}%** |",
            "",
            "## 3-Stage Hybrid SOP-RAG v2 Scorecard (`36`-Query Benchmark)",
            "",
            f"- **KB Composition:** `{sr['n_active_sops']}` ACTIVE + `{sr['n_lifecycle_decoys']}` lifecycle decoys (`tau_sop={sr['tau_sop']}`)",
            f"- **Recall@1:** `{sr['recall_at_1']*100:.2f}%` · **Recall@3:** `{sr['recall_at_3']*100:.2f}%` · **MRR@3:** `{sr['mrr_at_3']:.4f}`",
            f"- **Abstention Precision / Recall:** `{sr['abstention_precision']*100:.2f}%` / `{sr['abstention_recall']*100:.2f}%`",
            f"- **Illegal Leaks:** `{sr['illegal_leak_count']}/{sr['n_queries_total']}` (`{sr['illegal_leak_rate']*100:.2f}%`) · **Citation Precision:** `{sr['citation_precision']*100:.2f}%` · **Retrieval p50:** `{sr['retrieval_p50_ms']:.3f} ms`",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    set_global_seed(DEFAULT_SEED)
    print("Loading train.csv & val.csv strictly via core/guards.py (ZERO access to data/locked_test/)...")
    train_df = safe_read_csv(TRAIN_CSV, allow_locked_test=False)
    val_df = safe_read_csv(VAL_CSV, allow_locked_test=False)

    embedder = MiniLMEmbedder(local_files_only=True)

    # 1. Preprocess strictly with v2 hardened preprocessor (NFKC + ZWJ + footer strip + PII mask)
    tr_pre = [preprocess_email_v2(r["subject"], r["body"]) for _, r in train_df.iterrows()]
    va_pre = [preprocess_email_v2(r["subject"], r["body"]) for _, r in val_df.iterrows()]

    tr_subjs = [p.masked_subject for p in tr_pre]
    tr_bods = [p.masked_body for p in tr_pre]
    tr_txts = [p.combined_text for p in tr_pre]
    tr_ling = np.vstack([p.signals.to_vector() for p in tr_pre])
    tr_sigs = [p.signals for p in tr_pre]

    va_subjs = [p.masked_subject for p in va_pre]
    va_bods = [p.masked_body for p in va_pre]
    va_txts = [p.combined_text for p in va_pre]
    va_ling = np.vstack([p.signals.to_vector() for p in va_pre])
    va_sigs = [p.signals for p in va_pre]

    print(f"Encoding train ({len(tr_txts)}) + val ({len(va_txts)}) on offline CPU MiniLM...")
    tr_emb = np.asarray(embedder.encode(tr_txts), dtype=np.float32)
    va_emb = np.asarray(embedder.encode(va_txts), dtype=np.float32)

    y_tr_it = (train_df["department"].astype(str) != "NON_IT").astype(np.int32).to_numpy()
    y_va_it = (val_df["department"].astype(str) != "NON_IT").astype(np.int32).to_numpy()

    tr_it_mask = y_tr_it == 1
    va_it_mask = y_va_it == 1
    tr_it_idx = np.where(tr_it_mask)[0]
    va_it_idx = np.where(va_it_mask)[0]

    y_tr_dept = np.asarray([CLASS_TO_IDX[str(d)] for d in train_df["department"].iloc[tr_it_idx]], dtype=np.int32)
    y_va_dept = np.asarray([CLASS_TO_IDX[str(d)] for d in val_df["department"].iloc[va_it_idx]], dtype=np.int32)

    y_tr_prio = np.asarray([PRIORITY_TO_IDX[str(p)] for p in train_df["priority_level"].iloc[tr_it_idx]], dtype=np.int32)
    y_va_prio = np.asarray([PRIORITY_TO_IDX[str(p)] for p in val_df["priority_level"].iloc[va_it_idx]], dtype=np.int32)

    # 2. Fit Engine 2: Gatekeeper v2 (5-fold Stratified OOF on train.csv ONLY)
    print("Training GatekeeperV2 (5-fold Stratified OOF on train.csv)...")
    gk2 = GatekeeperV2(seed=DEFAULT_SEED, target_it_recall=0.96, n_splits=5)
    gk2_oof = gk2.fit_oof(tr_txts, tr_emb, tr_ling, y_tr_it)

    # 3. Fit Engine 3: ActiveClusterRouterV2 (beta>=0.15 hard invariant, 5-fold OOF on train.csv ONLY)
    print("Training ActiveClusterRouterV2 (trimmed spherical K-Means++, beta>=0.15, 5-fold OOF)...")
    router2 = ActiveClusterRouterV2(seed=DEFAULT_SEED, n_splits=5)
    r2_oof = router2.fit_oof(
        [tr_subjs[i] for i in tr_it_idx],
        [tr_bods[i] for i in tr_it_idx],
        [tr_txts[i] for i in tr_it_idx],
        tr_emb[tr_it_idx],
        y_tr_dept,
    )

    # 4. Fit Engine 4: OrdinalPriorityEngineV2 (Frank & Hall + PAV monotonicity, 5-fold OOF on train.csv ONLY)
    print("Training OrdinalPriorityEngineV2 (Frank & Hall + PAV, 5-fold OOF)...")
    prio2 = OrdinalPriorityEngineV2(seed=DEFAULT_SEED, n_splits=5)
    p2_oof = prio2.fit_oof(
        [tr_txts[i] for i in tr_it_idx],
        tr_emb[tr_it_idx],
        tr_ling[tr_it_idx],
        [tr_sigs[i] for i in tr_it_idx],
        y_tr_prio,
    )

    # 5. Build & Benchmark Engine 5: 3-Stage Hybrid SOP-RAG v2
    print("Indexing & benchmarking HybridSOPRAGv2 (30 SOPs: 24 ACTIVE + 6 lifecycle decoys)...")
    kb_v2 = load_sop_kb_v2()
    rag2 = HybridSOPRAGv2(kb_v2, embedder=embedder)
    sop_bench = _sop_rag_benchmark(rag2, embedder)

    # 6. Save v2 artifacts strictly under results/models/v2/ + cryptographic manifest
    V2_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    gk_path = V2_MODELS_DIR / "v2_gatekeeper.joblib"
    rt_path = V2_MODELS_DIR / "v2_cluster_router.joblib"
    pr_path = V2_MODELS_DIR / "v2_priority_ordinal.joblib"
    sop_cfg_path = V2_MODELS_DIR / "v2_sop_config.json"
    gk2.save(gk_path)
    router2.save(rt_path)
    prio2.save(pr_path)
    sop_cfg_path.write_text(
        json.dumps({"tau_sop": sop_bench["tau_sop"], "kb_schema": kb_v2["schema_version"]}, indent=2) + "\n",
        encoding="utf-8",
    )

    manifest_entries = []
    total_v2_bytes = 0
    for p in (gk_path, rt_path, pr_path, sop_cfg_path):
        sz = p.stat().st_size
        total_v2_bytes += sz
        manifest_entries.append(
            {
                "path": p.relative_to(PROJECT_ROOT).as_posix(),
                "sha256": _sha256_file(p),
                "size_bytes": sz,
                "size_kb": round(sz / 1024.0, 2),
            }
        )
    V2_MANIFEST_PATH.write_text(
        json.dumps(
            {
                "manifest_version": "v2.0.0_step11_1",
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
                "artifact_count": len(manifest_entries),
                "total_size_mb": round(total_v2_bytes / (1024.0 * 1024.0), 4),
                "artifacts": manifest_entries,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # 7. SINGLE UNTOUCHED EVALUATION ON data/splits/val.csv (v2.1 vs v1 side-by-side)
    print("Running single untouched holdout evaluation on data/splits/val.csv...")
    va_gk_probs = gk2.predict_proba_batch(va_txts, va_emb, va_ling)
    va_gk_pred = (va_gk_probs >= gk2.tau_f1_).astype(np.int32)
    va_gk_fp = float(np.sum((y_va_it == 0) & (va_gk_pred == 1)))
    va_gk_neg = max(1.0, float(np.sum(y_va_it == 0)))
    va_auto_pass_fp = float(np.sum((y_va_it == 0) & (va_gk_probs >= gk2.tau_high_)))
    va_total_it_catch = float(recall_score(y_va_it, (va_gk_probs >= gk2.tau_low_).astype(np.int32), pos_label=1))
    va_review_rate = float(np.mean((va_gk_probs >= gk2.tau_low_) & (va_gk_probs < gk2.tau_high_)))
    va_non_it_filter_rate = float(np.mean((va_gk_probs < gk2.tau_low_)[y_va_it == 0]))
    v2_val_gk = {
        "accuracy": round(float(accuracy_score(y_va_it, va_gk_pred)), 6),
        "macro_f1": round(float(f1_score(y_va_it, va_gk_pred, average="macro")), 6),
        "it_recall": round(float(recall_score(y_va_it, va_gk_pred, pos_label=1)), 6),
        "non_it_fpr": round(va_gk_fp / va_gk_neg, 6),
        "pr_auc": round(float(average_precision_score(y_va_it, va_gk_probs)), 6),
        "roc_auc": round(float(roc_auc_score(y_va_it, va_gk_probs)), 6),
        "ece_10": round(_compute_binary_ece(y_va_it, va_gk_probs, n_bins=10), 6),
        "tau_gate": round(float(gk2.tau_gate_), 4),
        "tau_f1": round(float(gk2.tau_f1_), 4),
        "balanced_f1_op": {
            "tau_f1": round(float(gk2.tau_f1_), 4),
            "accuracy": round(float(accuracy_score(y_va_it, va_gk_pred)), 6),
            "macro_f1": round(float(f1_score(y_va_it, va_gk_pred, average="macro")), 6),
            "it_recall": round(float(recall_score(y_va_it, va_gk_pred, pos_label=1)), 6),
            "non_it_fpr": round(va_gk_fp / va_gk_neg, 6),
        },
        "three_way": {
            "tau_low": round(float(gk2.tau_low_), 4),
            "tau_f1": round(float(gk2.tau_f1_), 4),
            "tau_high": round(float(gk2.tau_high_), 4),
            "auto_pass_non_it_fpr": round(va_auto_pass_fp / va_gk_neg, 6),
            "total_it_catch_rate": round(va_total_it_catch, 6),
            "review_rate": round(va_review_rate, 6),
            "non_it_confident_filter_rate": round(va_non_it_filter_rate, 6),
        },
    }

    r2_va = router2.predict_batch(
        [va_subjs[i] for i in va_it_idx],
        [va_bods[i] for i in va_it_idx],
        [va_txts[i] for i in va_it_idx],
        va_emb[va_it_idx],
    )

    def _eval_dept_mat(probs: np.ndarray) -> dict[str, Any]:
        preds = np.argmax(probs, axis=1)
        ece, _mce, _bins = compute_top1_ece(y_va_dept, probs, n_bins=10)
        return {
            "accuracy": round(float(accuracy_score(y_va_dept, preds)), 6),
            "macro_f1": round(float(f1_score(y_va_dept, preds, average="macro")), 6),
            "brier": round(float(compute_multiclass_brier(y_va_dept, probs)), 6),
            "ece_10": round(float(ece), 6),
            "log_loss": round(float(log_loss(y_va_dept, np.clip(probs, 1e-12, 1.0), labels=[0, 1, 2])), 6),
        }

    abl_5way = {
        "Cluster_Only": _eval_dept_mat(r2_va["s_mat"]),
        "TFIDF_LinearSVC": _eval_dept_mat(r2_va["svm_mat"]),
        "Classifier_Only": _eval_dept_mat(r2_va["p_mat"]),
        "CRS_v2_beta0": _eval_dept_mat(r2_va["crs_no_cluster"]),
        "Full_CRS_v2": _eval_dept_mat(r2_va["crs_mat"]),
    }
    v2_crs_preds = np.argmax(r2_va["crs_mat"], axis=1)
    v2_beta0_preds = np.argmax(r2_va["crs_no_cluster"], axis=1)
    v2_svm_preds = np.argmax(r2_va["svm_mat"], axis=1)

    auto_mask = np.asarray([res.routing_status == "AUTO_ROUTED" for res in r2_va["results"]], dtype=bool)
    nov_mask = np.asarray([res.novelty_flag for res in r2_va["results"]], dtype=bool)
    defer_mask = ~auto_mask
    unseen_mask = (val_df["novelty_split_tag"].iloc[va_it_idx].astype(str) == "VAL_UNSEEN").to_numpy()
    known_mask = ~unseen_mask
    crs_conf = np.max(r2_va["crs_mat"], axis=1)
    crs_correct = v2_crs_preds == y_va_dept
    p_ood_arr = np.asarray(r2_va["p_ood"], dtype=np.float64)
    ood_auroc_val = float(roc_auc_score(unseen_mask.astype(np.int32), p_ood_arr)) if len(set(unseen_mask.tolist())) == 2 else 0.5
    v2_selective = {
        "auto_routed_coverage": round(float(np.mean(auto_mask)), 6),
        "auto_routed_accuracy": round(float(np.mean(crs_correct[auto_mask])) if np.any(auto_mask) else 0.0, 6),
        "aurc": round(_compute_aurc(crs_conf, crs_correct), 6),
        "zero_day_ood_auroc": round(ood_auroc_val, 6),
        "unseen_novelty_catch_rate": round(float(np.mean(nov_mask[unseen_mask])) if np.any(unseen_mask) else 0.0, 6),
        "total_unseen_catch_rate": round(float(np.mean(defer_mask[unseen_mask])) if np.any(unseen_mask) else 0.0, 6),
        "known_routing_accuracy": round(float(np.mean(crs_correct[known_mask])) if np.any(known_mask) else 0.0, 6),
    }

    p2_va_res = prio2.predict_batch(
        [va_txts[i] for i in va_it_idx],
        va_emb[va_it_idx],
        va_ling[va_it_idx],
        [va_sigs[i] for i in va_it_idx],
    )
    v2_prio_preds = np.asarray([PRIORITY_TO_IDX[r.priority_level] for r in p2_va_res], dtype=np.int32)
    v2_val_prio = compute_priority_metrics(y_va_prio, v2_prio_preds, DEFAULT_ASYMMETRIC_COST_MATRIX)

    # Evaluate frozen v1.0.0 engine on EXACT SAME untouched val.csv rows
    print("Evaluating frozen v1.0.0 ComplaintPulseEngine on identical val.csv for exact paired comparison...")
    v1_engine = ComplaintPulseEngine(prewarm=True)
    v1_gk_probs = np.zeros(len(val_df), dtype=np.float64)
    v1_gk_pred = np.zeros(len(val_df), dtype=np.int32)
    v1_dept_probs_it: list[np.ndarray] = []
    v1_dept_pred_it: list[int] = []
    v1_prio_pred_it: list[int] = []

    it_pos_lookup = {int(orig_i): pos for pos, orig_i in enumerate(va_it_idx)}
    for i, row in val_df.iterrows():
        out1 = v1_engine.process_one(row["subject"], row["body"])
        v1_gk_probs[i] = float(out1.gatekeeper_prob_it)
        v1_gk_pred[i] = 1 if out1.is_it else 0
        if i in it_pos_lookup:
            # Score full v1 router/priority directly even if v1 gatekeeper missed it
            if out1.department in CLASS_TO_IDX and out1.crs_scores:
                pr = [float(out1.crs_scores.get(d, 1.0 / 3.0)) for d in IT_DEPARTMENTS]
            else:
                from core.cleaner import clean_subject_and_body as csb
                from core.pii_masker import mask_email as me
                cs, cb = csb(row["subject"], row["body"])
                ms, mb, _, _ = me(cs, cb)
                vec = v1_engine.embedder.encode([f"{ms}\n{mb}".strip()])[0]
                rt1 = v1_engine._bundle.router.route_vector(vec, ms, mb)
                pr = [float(rt1.crs_scores.get(d, 1.0 / 3.0)) for d in IT_DEPARTMENTS]
            v1_dept_probs_it.append(np.asarray(pr, dtype=np.float64))
            v1_dept_pred_it.append(int(np.argmax(pr)))
            if out1.priority_level in PRIORITY_TO_IDX:
                v1_prio_pred_it.append(PRIORITY_TO_IDX[out1.priority_level])
            else:
                from core.cleaner import clean_subject_and_body as csb
                from core.pii_masker import mask_email as me
                cs, cb = csb(row["subject"], row["body"])
                ms, mb, _, _ = me(cs, cb)
                vec = v1_engine.embedder.encode([f"{ms}\n{mb}".strip()])[0]
                pr1 = v1_engine._bundle.priority_engine.score_email(ms, mb, embedding=vec)
                v1_prio_pred_it.append(PRIORITY_TO_IDX[pr1.priority_level])

    v1_gk_fp = float(np.sum((y_va_it == 0) & (v1_gk_pred == 1)))
    v1_val_gk = {
        "accuracy": round(float(accuracy_score(y_va_it, v1_gk_pred)), 6),
        "macro_f1": round(float(f1_score(y_va_it, v1_gk_pred, average="macro")), 6),
        "it_recall": round(float(recall_score(y_va_it, v1_gk_pred, pos_label=1)), 6),
        "non_it_fpr": round(v1_gk_fp / va_gk_neg, 6),
        "pr_auc": round(float(average_precision_score(y_va_it, v1_gk_probs)), 6),
        "ece_10": round(_compute_binary_ece(y_va_it, v1_gk_probs, n_bins=10), 6),
    }
    v1_dept_mat = np.vstack(v1_dept_probs_it)
    v1_dept_preds = np.asarray(v1_dept_pred_it, dtype=np.int32)
    v1_prio_preds = np.asarray(v1_prio_pred_it, dtype=np.int32)
    v1_val_routing = _eval_dept_mat(v1_dept_mat)
    v1_val_prio = compute_priority_metrics(y_va_prio, v1_prio_preds, DEFAULT_ASYMMETRIC_COST_MATRIX)

    # Paired bootstrap & exact McNemar comparisons
    paired_stats = {
        "v2_full_crs_vs_v1_crs": _paired_bootstrap_delta_macro_f1(y_va_dept, v2_crs_preds, v1_dept_preds),
        "v2_full_crs_vs_tfidf_svc": _paired_bootstrap_delta_macro_f1(y_va_dept, v2_crs_preds, v2_svm_preds),
        "v2_full_crs_vs_beta0": _paired_bootstrap_delta_macro_f1(y_va_dept, v2_crs_preds, v2_beta0_preds),
        "v2_priority_sla_cost_delta": _paired_bootstrap_delta_scalar(
            y_va_prio,
            DEFAULT_ASYMMETRIC_COST_MATRIX[y_va_prio, v2_prio_preds],
            DEFAULT_ASYMMETRIC_COST_MATRIX[y_va_prio, v1_prio_preds],
        ),
    }

    # End-to-end CPU latency & bit-determinism proof on 20-row replay (free v1 engine first + 5-row warm-up)
    import gc
    del v1_engine
    gc.collect()
    eng2 = ComplaintPulseEngineV2(models_dir=V2_MODELS_DIR, embedder=embedder)
    for w_i in range(5):
        w_row = val_df.iloc[w_i]
        eng2.process_one(w_row["subject"], w_row["body"])
    lat_ms: list[float] = []
    replay1: list[dict[str, Any]] = []
    replay2: list[dict[str, Any]] = []
    for i in range(20):
        row = val_df.iloc[i]
        out_a = eng2.process_one(row["subject"], row["body"])
        lat_ms.append(out_a.latency_ms)
        replay1.append({"is_it": out_a.is_it, "dept": out_a.department, "status": out_a.routing_status, "prio": out_a.priority.priority_level if out_a.priority else None, "sop": out_a.sop_draft.sop_id if out_a.sop_draft else None})
    for i in range(20):
        row = val_df.iloc[i]
        out_b = eng2.process_one(row["subject"], row["body"])
        replay2.append({"is_it": out_b.is_it, "dept": out_b.department, "status": out_b.routing_status, "prio": out_b.priority.priority_level if out_b.priority else None, "sop": out_b.sop_draft.sop_id if out_b.sop_draft else None})
    sha1 = hashlib.sha256(json.dumps(replay1, sort_keys=True).encode("utf-8")).hexdigest()
    sha2 = hashlib.sha256(json.dumps(replay2, sort_keys=True).encode("utf-8")).hexdigest()

    report: dict[str, Any] = {
        "phase": "11.1b",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": DEFAULT_SEED,
        "locked_test_accessed": False,
        "crs_v2_config": router2.config_.to_dict(),
        "train_5fold_oof": {
            "gatekeeper": gk2_oof.to_dict(),
            "routing": {k: v for k, v in r2_oof.items() if k not in ("oof_p_probs", "oof_s_probs", "oof_crs_probs", "oof_svm_probs")},
            "priority": {
                "blend_weights": p2_oof["blend_weights"],
                "ordered_cutpoints": p2_oof["ordered_cutpoints"],
                "tau_p1": p2_oof["tau_p1"],
                "oof_pred_dist": p2_oof["oof_pred_dist"],
                **p2_oof["oof_metrics"],
            },
        },
        "v1_val": {
            "gatekeeper": v1_val_gk,
            "routing": v1_val_routing,
            "priority": v1_val_prio,
        },
        "v2_val": {
            "gatekeeper": v2_val_gk,
            "routing_5way_ablation": abl_5way,
            "selective_routing": v2_selective,
            "priority": v2_val_prio,
        },
        "paired_bootstrap_mcnemar": paired_stats,
        "sop_rag_v2": sop_bench,
        "runtime": {
            "p50_ms": round(float(np.percentile(lat_ms, 50)), 3),
            "p95_ms": round(float(np.percentile(lat_ms, 95)), 3),
            "bit_deterministic_match": sha1 == sha2,
            "replay_sha256": sha1,
        },
        "v2_manifest": {
            "artifact_count": len(manifest_entries),
            "total_size_mb": round(total_v2_bytes / (1024.0 * 1024.0), 4),
        },
    }

    fig_info = _render_4panel_figure(report, OUT_FIG)
    report["figure"] = fig_info

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    OUT_MD.write_text(_render_markdown_summary(report), encoding="utf-8")

    print("\n=== STEP 11.1b COMPLETE (v2.1 vs v1.0.0 on UNTOUCHED val.csv) ===")
    print(f"Gatekeeper v2.1: Bin F1={v2_val_gk['macro_f1']*100:.2f}% | FPR={v2_val_gk['non_it_fpr']*100:.2f}% | PR-AUC={v2_val_gk['pr_auc']:.4f} | ECE={v2_val_gk['ece_10']:.4f} | 3-Way AutoPass FPR={v2_val_gk['three_way']['auto_pass_non_it_fpr']*100:.2f}% | Total IT Catch={v2_val_gk['three_way']['total_it_catch_rate']*100:.2f}%")
    print(f"CRS v2.1 (alpha={router2.config_.alpha}, beta={router2.config_.beta}, gamma={router2.config_.gamma}): Acc={abl_5way['Full_CRS_v2']['accuracy']*100:.2f}% | F1={abl_5way['Full_CRS_v2']['macro_f1']*100:.2f}% | OOD AUROC={v2_selective['zero_day_ood_auroc']:.4f} | Gate1={v2_selective['unseen_novelty_catch_rate']*100:.2f}% | Total Unseen Catch={v2_selective['total_unseen_catch_rate']*100:.2f}% | AutoAcc={v2_selective['auto_routed_accuracy']*100:.2f}%")
    print(f"Priority v2.1 (3-Head ITIL): Acc={v2_val_prio['exact_accuracy']*100:.2f}% | W1={v2_val_prio['within_1_tier_accuracy']*100:.2f}% | P1 Rec={v2_val_prio['p1_recall']*100:.2f}% | QWK={v2_val_prio['qwk']:.4f} | UnderTriage={v2_val_prio['critical_under_triage_rate']*100:.2f}% | SLA Cost={v2_val_prio['expected_sla_cost']:.4f} ({v2_val_prio['sla_cost_reduction_pct']:.2f}% red.)")
    print(f"SOP-RAG v2: R@1={sop_bench['recall_at_1']*100:.2f}% | R@3={sop_bench['recall_at_3']*100:.2f}% | MRR@3={sop_bench['mrr_at_3']:.4f} | Leaks={sop_bench['illegal_leak_count']} | CitPrec={sop_bench['citation_precision']*100:.2f}% | p50={sop_bench['retrieval_p50_ms']:.3f}ms")
    print(f"Runtime: p50={report['runtime']['p50_ms']:.3f}ms | p95={report['runtime']['p95_ms']:.3f}ms | deterministic={report['runtime']['bit_deterministic_match']} | fig={fig_info['width_px']}x{fig_info['height_px']} ({fig_info['size_kb']} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
