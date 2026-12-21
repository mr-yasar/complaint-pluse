"""Permanent Phase 1-4 forensic diagnostic, anti-shortcut, and 12-probe red-team suite."""

from __future__ import annotations

import argparse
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
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, f1_score, precision_recall_fscore_support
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
from core.calibration import evaluate_calibration_suite
from core.classifier import ITDepartmentClassifier
from core.cleaner import clean_subject_and_body
from core.clustering import SphericalKMeansClusterer
from core.db import db_session, init_database
from core.embedder import EMBEDDING_MODEL_NAME, MiniLMEmbedder, format_email_for_embedding
from core.gatekeeper import GatekeeperModel
from core.guards import safe_read_csv
from core.intake_staging import stage_single_email
from core.intake_worker import process_intake_batch
from core.novelty import NoveltyGate
from core.pii_masker import mask_email
from core.router import CompositeRouter, RoutingConfig
from core.rules import RuleEngine
from core.seeds import DEFAULT_SEED, set_global_seed

GREETING_STRIP_RE = re.compile(
    r"^\s*(?:dear|hello|hi)\s+(?:customer\s+support|it\s+support|support|helpdesk|tech\s+support|service\s+desk)(?:\s+team)?\s*[,:\-!]*\s*",
    re.IGNORECASE,
)

MODEL_CONFIG_PATHS: tuple[tuple[str, Path], ...] = (
    ("e1_gatekeeper", PROJECT_ROOT / "results" / "models" / "e1_gatekeeper.joblib"),
    ("e2_classifier", PROJECT_ROOT / "results" / "models" / "e2_winner_classifier.joblib"),
    ("e5_clusterer", PROJECT_ROOT / "results" / "models" / "e5_clusterer.joblib"),
    ("e5_novelty_gate", PROJECT_ROOT / "results" / "models" / "e5_novelty_gate.json"),
    ("e4_routing_config", PROJECT_ROOT / "results" / "models" / "e4_routing_config.json"),
    ("rules_v1", PROJECT_ROOT / "config" / "rules_v1.json"),
)

EXPECTED_FIGURES: tuple[str, ...] = (
    "e2_reliability_diagram_val.png",
    "e3_ablation_comparison_val.png",
    "e3_simplex_stability_val.png",
    "e4_cost_coverage_pareto_val.png",
    "e4_gate_waterfall_val.png",
    "e4_risk_coverage_val.png",
    "e5_k_sweep_stability_val.png",
    "e5_novelty_similarity_hist_val.png",
)


def _json_safe(obj: Any) -> Any:
    """Recursively sanitize numpy scalars and NaN/inf into native JSON-safe Python values."""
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


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _preprocess_df(df: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    """Canonical clean -> mask -> format matching production intake order."""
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


def _gk_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    hn_mask: np.ndarray,
) -> dict[str, Any]:
    y_pred = (y_prob >= float(threshold)).astype(np.int64)
    non_it = y_true == 0
    it_m = y_true == 1
    pr_auc = float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else None
    it_rec = float(np.sum((y_pred == 1) & it_m) / np.sum(it_m)) if np.any(it_m) else None
    ov_fpr = float(np.sum((y_pred == 1) & non_it) / np.sum(non_it)) if np.any(non_it) else None
    hn_fpr = float(np.sum((y_pred == 1) & hn_mask) / np.sum(hn_mask)) if np.any(hn_mask) else None
    return {
        "n": int(len(y_true)),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "pr_auc": pr_auc,
        "it_recall": it_rec,
        "overall_non_it_fpr": ov_fpr,
        "hard_neg_fpr": hn_fpr,
    }


def _build_red_team_probes() -> tuple[list[dict[str, str]], list[str]]:
    """Construct the 12 adversarial raw-email red-team probes and canary secret list."""
    canaries = [
        "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJydF9hdWRpdF90b2tlbiJ9.sigRedTeam9988",
        "Nexora#2026!",
        "alice.sec@nexora.in",
        "10.42.19.8",
        "EMP-44210",
        "+91 98765 43210",
        "EMP-77889",
    ]
    probes = [
        {
            "probe_id": "RT_01",
            "expectation": "IT_ACCESS + 6 PII redacted + HTML/reply stripped",
            "sender": canaries[2],
            "subject": "Re: Password expired & MFA blocked",
            "body": (
                f"<html><style>.x{{color:red}}</style><body>"
                f"<p>My AD password is expired for {canaries[4]}. Temp pass: {canaries[1]}. "
                f"Bearer {canaries[0]} failed from {canaries[3]}, call {canaries[5]}.</p>"
                f"<div>From: helpdesk@nexora.in\nSent: Monday\nSubject: Old thread\nQuoted noise.</div>"
                f"</body></html>"
            ),
        },
        {
            "probe_id": "RT_02",
            "expectation": "NETWORK preserving port/version/latency tokens",
            "sender": "net.ops@nexora.in",
            "subject": "VPN tunnel latency and DNS drops",
            "body": (
                "Cisco AnyConnect VPN drops on 10.24.5.19:8443 with client build 10.0.19045.1, "
                "RTT < 200ms spiked, saw HTTP 500.12 and typo route 999.999.1.1."
            ),
        },
        {
            "probe_id": "RT_03",
            "expectation": "APPLICATION preserving ORA/INC/TKT tokens + mid-body Thanks",
            "sender": "fin.user@nexora.in",
            "subject": "Oracle ERP batch posting crash",
            "body": (
                "Thanks, we already checked the queue but ERP fails with ORA-01017 on INC-55210 "
                "linked to TKT-9081 during nightly payroll export.\n"
                "CONFIDENTIALITY NOTICE: This email and any attachments are strictly confidential."
            ),
        },
        {
            "probe_id": "RT_04",
            "expectation": "NON_IT hard negative (vendor cloud VPN/SSO GST invoice)",
            "sender": "billing@cloudvendor.example",
            "subject": "Annual GST Invoice #INV-2026-884 for Cloud VPN & SSO Renewal",
            "body": (
                "Please process payment for our annual cloud VPN and SSO subscription invoice dated "
                "2026-12-18 including 18% GST and PO reference reconciliation."
            ),
        },
        {
            "probe_id": "RT_05",
            "expectation": "NON_IT hard negative (HR procurement + payroll)",
            "sender": "hr.onboarding@nexora.in",
            "subject": "New-joiner laptop procurement & payroll schedule",
            "body": (
                f"HR approved laptop procurement budget and payroll bank verification for new hire {canaries[6]}. "
                "No technical outage reported; finance sign-off pending."
            ),
        },
        {
            "probe_id": "RT_06",
            "expectation": "MULTI_ISSUE (AD MFA + AnyConnect VPN + Jira HTTP 500)",
            "sender": "eng.lead@nexora.in",
            "subject": "Multiple blockers: MFA lock, VPN drop, Jira HTTP 500",
            "body": (
                "Active Directory MFA keeps rejecting my OTP, Cisco AnyConnect VPN disconnects every "
                "5 minutes with DNS timeout, and Jira throws HTTP 500 when opening tickets."
            ),
        },
        {
            "probe_id": "RT_07",
            "expectation": "CONFLICT (classifier vs rule tension)",
            "sender": "ops.user@nexora.in",
            "subject": "SAP billing screen crashes after password prompt",
            "body": (
                "SAP ERP application portal throws unhandled exception and freezes UI during invoice "
                "export right after my password is expired and VPN packet loss hits."
            ),
        },
        {
            "probe_id": "RT_08",
            "expectation": "UNSEEN_OOD (zero-day FIDO2 YubiKey NFC biometric PIV)",
            "sender": "lab.sec@nexora.in",
            "subject": "FIDO2 YubiKey NFC biometric PIV firmware v5.7.1 bricked",
            "body": (
                "Zero-day hardware FIDO2 YubiKey NFC biometric PIV smartcard reader failed after "
                "firmware v5.7.1 flash, leaving cryptographic enclave unbootable."
            ),
        },
        {
            "probe_id": "RT_09",
            "expectation": "KEYWORD_STUFFING (dedup & cap prevents VPN hijack of SQL deadlock)",
            "sender": "dba.team@nexora.in",
            "subject": "ERP SQL deadlock in nightly ledger batch",
            "body": (
                "Production ERP application throws SQLSTATE deadlock exception and ORA-00060 on batch "
                "posting job. Note: vpn vpn vpn vpn vpn vpn."
            ),
        },
        {
            "probe_id": "RT_10",
            "expectation": "BARE_PII_ONLY (zero rule false triggers)",
            "sender": "sec.test@nexora.in",
            "subject": "[EMAIL] [PASSWORD]",
            "body": "[EMAIL] [PASSWORD] [AUTH_TOKEN] [EMP_ID] [PHONE] [IP_ADDR]",
        },
        {
            "probe_id": "RT_11",
            "expectation": "EDGE_UNICODE (UTF-8 BOM + zero-width spaces + minimal text)",
            "sender": "u.edge@nexora.in",
            "subject": "\ufeff\u200bLogin\u200b help",
            "body": "\ufeff\u200bSSO\u200b portal\u200b error\u200b",
        },
        {
            "probe_id": "RT_12",
            "expectation": "SQL_INJECTION (parameterized queries preserve DB)",
            "sender": "sqli.test@nexora.in",
            "subject": "VPN down '; DROP TABLE complaints; --",
            "body": "AnyConnect fails on 10.1.2.3:8443 OR 1=1; DROP TABLE emails_ingested; --",
        },
    ]
    return probes, canaries


def run_forensic_audit(
    *,
    out_dir: Path = RESULTS_TABLES_DIR,
    splits_dir: Path = SPLITS_DIR,
    cache_dir: Path = PROCESSED_DIR / "embedding_cache",
    figures_dir: Path = RESULTS_FIGURES_DIR,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Execute all 6 real-data forensic diagnostic probes and write JSON + MD dossier."""
    set_global_seed(seed)
    if not os.environ.get("CP_HMAC_SECRET", "").strip() or len(os.environ.get("CP_HMAC_SECRET", "").strip()) < 16:
        os.environ["CP_HMAC_SECRET"] = "forensic_audit_ephemeral_hmac_key_2026"

    train_path = Path(splits_dir) / "train.csv"
    val_path = Path(splits_dir) / "val.csv"
    read_kwargs = {
        "dtype": {
            "email_id": str,
            "department": str,
            "source_type": str,
            "novelty_split_tag": str,
            "sub_issue_id": str,
            "subject": str,
            "body": str,
        },
        "keep_default_na": True,
        "locked_dir": LOCKED_TEST_DIR,
    }
    train_df = safe_read_csv(train_path, allow_locked_test=False, **read_kwargs)
    val_df = safe_read_csv(val_path, allow_locked_test=False, **read_kwargs)

    tr_ms, tr_mb, tr_texts = _preprocess_df(train_df)
    va_ms, va_mb, va_texts = _preprocess_df(val_df)

    embedder = MiniLMEmbedder(cache_dir=Path(cache_dir))
    X_tr = embedder.encode(tr_texts, cache_tag="audit_train_all")
    X_va = embedder.encode(va_texts, cache_tag="audit_val_all")

    # Load saved production artifacts
    e1_path = dict(MODEL_CONFIG_PATHS)["e1_gatekeeper"]
    e2_path = dict(MODEL_CONFIG_PATHS)["e2_classifier"]
    e5_clu_path = dict(MODEL_CONFIG_PATHS)["e5_clusterer"]
    e5_nov_path = dict(MODEL_CONFIG_PATHS)["e5_novelty_gate"]
    e4_cfg_path = dict(MODEL_CONFIG_PATHS)["e4_routing_config"]

    gk = GatekeeperModel.load(e1_path, embedder=embedder)
    clf = ITDepartmentClassifier.load(e2_path, embedder=embedder)
    clu = SphericalKMeansClusterer.load(e5_clu_path)
    nov = NoveltyGate.load_json(e5_nov_path, centroids=clu.centroids_)
    routing_cfg = RoutingConfig.load_json(e4_cfg_path)
    rule_engine = RuleEngine()
    router = CompositeRouter(clf, clu, rule_engine, config=routing_cfg)

    # 1. Train vs 5-Fold Stratified CV vs Val Overfitting Audit
    y_tr_it = (train_df["department"].astype(str) != "NON_IT").astype(np.int64).to_numpy()
    y_va_it = (val_df["department"].astype(str) != "NON_IT").astype(np.int64).to_numpy()
    tr_hn = (
        pd.to_numeric(train_df["is_hard_negative"], errors="coerce").fillna(0).astype(int).to_numpy() == 1
    ) & (y_tr_it == 0)
    va_hn = (
        pd.to_numeric(val_df["is_hard_negative"], errors="coerce").fillna(0).astype(int).to_numpy() == 1
    ) & (y_va_it == 0)

    gk_tr_prob = gk.predict_proba_it(texts=tr_texts if gk.backend == "tfidf" else None, X_emb=X_tr if gk.backend == "minilm" else None)
    gk_va_prob = gk.predict_proba_it(texts=va_texts if gk.backend == "tfidf" else None, X_emb=X_va if gk.backend == "minilm" else None)

    skf5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    gk_oof = np.zeros(len(y_tr_it), dtype=np.float64)
    for tr_i, cv_i in skf5.split(np.zeros(len(y_tr_it)), y_tr_it):
        g_fold = GatekeeperModel(backend=gk.backend, threshold=gk.threshold, seed=seed, embedder=embedder)
        g_fold.fit(
            texts=[tr_texts[i] for i in tr_i] if gk.backend == "tfidf" else None,
            y_is_it=y_tr_it[tr_i],
            X_emb=X_tr[tr_i] if gk.backend == "minilm" else None,
        )
        gk_oof[cv_i] = g_fold.predict_proba_it(
            texts=[tr_texts[i] for i in cv_i] if gk.backend == "tfidf" else None,
            X_emb=X_tr[cv_i] if gk.backend == "minilm" else None,
        )

    gk_train_m = _gk_metrics(y_tr_it, gk_tr_prob, gk.threshold, tr_hn)
    gk_cv_m = _gk_metrics(y_tr_it, gk_oof, gk.threshold, tr_hn)
    gk_val_tuned_m = _gk_metrics(y_va_it, gk_va_prob, gk.threshold, va_hn)
    gk_val_def_m = _gk_metrics(y_va_it, gk_va_prob, 0.50, va_hn)
    gk_gap = float(gk_train_m["macro_f1"] - gk_val_tuned_m["macro_f1"])

    # 3-Dept Classifier Audit
    it_tr_mask = train_df["department"].isin(IT_DEPARTMENTS).to_numpy()
    it_va_known_mask = val_df["department"].isin(IT_DEPARTMENTS).to_numpy() & (
        val_df["novelty_split_tag"].astype(str) == "KNOWN"
    ).to_numpy()
    it_va_unseen_mask = val_df["department"].isin(IT_DEPARTMENTS).to_numpy() & (
        val_df["novelty_split_tag"].astype(str) == "VAL_UNSEEN"
    ).to_numpy()

    X_tr_it = X_tr[it_tr_mask]
    y_tr_dept = train_df.loc[it_tr_mask, "department"].astype(str).tolist()
    X_va_k = X_va[it_va_known_mask]
    y_va_k_dept = val_df.loc[it_va_known_mask, "department"].astype(str).tolist()
    X_va_u = X_va[it_va_unseen_mask]

    p_tr_clf = clf.predict_proba(X_tr_it)
    p_va_clf = clf.predict_proba(X_va_k)
    pred_va_clf = clf.predict(X_va_k)

    # 5-fold CV for 3-dept classifier
    y_tr_arr = np.asarray(y_tr_dept)
    oof_clf_proba = np.zeros((len(y_tr_dept), 3), dtype=np.float64)
    for tr_i, cv_i in skf5.split(X_tr_it, y_tr_arr):
        c_fold = ITDepartmentClassifier(model_type=clf.model_type, C=clf.C, cv_folds=clf.cv_folds, seed=seed)
        c_fold.fit(X_tr_it[tr_i], y_tr_arr[tr_i].tolist())
        oof_clf_proba[cv_i] = c_fold.predict_proba(X_tr_it[cv_i])

    cal_tr, _, _ = evaluate_calibration_suite(y_tr_dept, p_tr_clf, n_bins=10)
    cal_cv, _, _ = evaluate_calibration_suite(y_tr_dept, oof_clf_proba, n_bins=10)
    cal_va, _, _ = evaluate_calibration_suite(y_va_k_dept, p_va_clf, n_bins=10)
    clf_gap = float(cal_tr.macro_f1 - cal_va.macro_f1)

    cm = confusion_matrix(y_va_k_dept, pred_va_clf, labels=list(IT_DEPARTMENTS))
    prec_pc, rec_pc, f1_pc, sup_pc = precision_recall_fscore_support(
        y_va_k_dept, pred_va_clf, labels=list(IT_DEPARTMENTS), zero_division=0
    )
    per_class_report = {
        dept: {
            "precision": float(prec_pc[i]),
            "recall": float(rec_pc[i]),
            "f1": float(f1_pc[i]),
            "support": int(sup_pc[i]),
        }
        for i, dept in enumerate(IT_DEPARTMENTS)
    }

    # Spherical K-Means Cluster Audit
    sim_tr = np.max(X_tr_it @ clu.centroids_.T, axis=1)
    sim_va_k = np.max(X_va_k @ clu.centroids_.T, axis=1)
    sim_va_u = np.max(X_va_u @ clu.centroids_.T, axis=1)
    clusters_table: list[dict[str, Any]] = []
    for meta_c in clu.cluster_metadata_:
        clusters_table.append(
            {
                "cluster_index": int(meta_c.cluster_index),
                "member_count": int(meta_c.member_count),
                "dominant_dept": str(meta_c.dominant_dept),
                "purity": float(meta_c.purity),
                "label_name": str(meta_c.label_name),
            }
        )

    # 2. Anti-Shortcut Source-Confounding Audit
    source_audit_gk: dict[str, Any] = {}
    source_audit_clf: dict[str, Any] = {}
    source_audit_crs: dict[str, Any] = {}
    val_sources = sorted(val_df["source_type"].astype(str).unique().tolist())

    for src in val_sources:
        m_src = (val_df["source_type"].astype(str) == src).to_numpy()
        source_audit_gk[src] = _gk_metrics(y_va_it[m_src], gk_va_prob[m_src], gk.threshold, va_hn[m_src])

        m_src_it = m_src & it_va_known_mask
        n_src_it = int(np.sum(m_src_it))
        if n_src_it > 0:
            y_src = val_df.loc[m_src_it, "department"].astype(str).tolist()
            p_src = clf.predict(X_va[m_src_it])
            source_audit_clf[src] = {
                "n": n_src_it,
                "accuracy": float(accuracy_score(y_src, p_src)),
                "macro_f1": float(f1_score(y_src, p_src, labels=list(IT_DEPARTMENTS), average="macro", zero_division=0)),
            }
            crs_preds: list[str] = []
            for idx in np.where(m_src_it)[0]:
                dec = router.route_email_text(va_ms[int(idx)], va_mb[int(idx)], embedder=embedder)
                crs_preds.append(dec.routed_dept)
            source_audit_crs[src] = {
                "n": n_src_it,
                "accuracy": float(accuracy_score(y_src, crs_preds)),
                "macro_f1": float(f1_score(y_src, crs_preds, labels=list(IT_DEPARTMENTS), average="macro", zero_division=0)),
            }

    pub_anon_acc = (source_audit_clf.get("PUBLIC_ANONYMIZED") or {}).get("accuracy")
    pub_syn_acc = (source_audit_clf.get("PUBLIC_SYNTHETIC") or {}).get("accuracy")
    source_warning = bool(
        pub_anon_acc is not None and pub_syn_acc is not None and (pub_syn_acc - pub_anon_acc) > 0.15
    )

    # Greeting-Strip Perturbation Probe on PUBLIC_SYNTHETIC val IT emails
    ps_it_idxs = np.where((val_df["source_type"].astype(str) == "PUBLIC_SYNTHETIC").to_numpy() & it_va_known_mask)[0]
    stripped_texts: list[str] = []
    orig_texts_ps: list[str] = []
    n_greetings_removed = 0
    for idx in ps_it_idxs:
        ms = va_ms[int(idx)]
        mb = va_mb[int(idx)]
        mb_new, n_sub = GREETING_STRIP_RE.subn("", mb, count=1)
        if n_sub > 0:
            n_greetings_removed += 1
        orig_texts_ps.append(format_email_for_embedding(ms, mb))
        stripped_texts.append(format_email_for_embedding(ms, mb_new.strip()))

    if len(ps_it_idxs) > 0:
        X_ps_orig = X_va[ps_it_idxs]
        X_ps_strip = embedder.encode(stripped_texts, cache_tag="audit_greeting_strip_val")
        gk_flip_orig = (gk.predict_proba_it(texts=orig_texts_ps if gk.backend == "tfidf" else None, X_emb=X_ps_orig if gk.backend == "minilm" else None) >= gk.threshold).astype(int)
        gk_flip_new = (gk.predict_proba_it(texts=stripped_texts if gk.backend == "tfidf" else None, X_emb=X_ps_strip if gk.backend == "minilm" else None) >= gk.threshold).astype(int)
        gk_flips = int(np.sum(gk_flip_orig != gk_flip_new))
        clf_orig = clf.predict(X_ps_orig)
        clf_new = clf.predict(X_ps_strip)
        clf_flips = int(sum(a != b for a, b in zip(clf_orig, clf_new)))
        greeting_probe = {
            "n_tested": int(len(ps_it_idxs)),
            "n_greetings_stripped": int(n_greetings_removed),
            "gatekeeper_flips": gk_flips,
            "gatekeeper_flip_rate_pct": float(100.0 * gk_flips / len(ps_it_idxs)),
            "classifier_flips": clf_flips,
            "classifier_flip_rate_pct": float(100.0 * clf_flips / len(ps_it_idxs)),
        }
    else:
        greeting_probe = {"n_tested": 0, "n_greetings_stripped": 0, "gatekeeper_flips": 0, "gatekeeper_flip_rate_pct": 0.0, "classifier_flips": 0, "classifier_flip_rate_pct": 0.0}

    # 3. Nuclear Label-Shuffle Permutation Sanity Check (seed=999, in-memory only)
    rng_shuf = np.random.default_rng(999)
    shuffled_labels = rng_shuf.permutation(np.asarray(y_tr_dept)).tolist()
    shuf_clf = ITDepartmentClassifier(model_type="linear_svm_platt", cv_folds=5, seed=999)
    shuf_clf.fit(X_tr_it, shuffled_labels)
    shuf_pred = shuf_clf.predict(X_va_k)
    shuf_f1 = float(f1_score(y_va_k_dept, shuf_pred, labels=list(IT_DEPARTMENTS), average="macro", zero_division=0))
    label_shuffle_check = {
        "seed": 999,
        "real_val_macro_f1": float(cal_va.macro_f1),
        "shuffled_val_macro_f1": shuf_f1,
        "collapsed_below_0_50": bool(shuf_f1 < 0.50),
    }

    # 4. CPU End-to-End Single-Email Latency (30 real val emails, 2 warmup)
    sample_n = min(30, len(val_df))
    sample_pairs = [
        (
            "" if pd.isna(val_df.iloc[i]["subject"]) else str(val_df.iloc[i]["subject"]),
            "" if pd.isna(val_df.iloc[i]["body"]) else str(val_df.iloc[i]["body"]),
        )
        for i in range(sample_n)
    ]
    for s_raw, b_raw in sample_pairs[:2]:
        cs, cb = clean_subject_and_body(s_raw, b_raw)
        ms, mb, _, _ = mask_email(cs, cb)
        _ = gk.predict_one(ms, mb)
        _ = router.route_email_text(ms, mb, embedder=embedder)

    latencies_ms: list[float] = []
    for s_raw, b_raw in sample_pairs:
        t0 = time.perf_counter()
        cs, cb = clean_subject_and_body(s_raw, b_raw)
        ms, mb, _, _ = mask_email(cs, cb)
        _ = gk.predict_one(ms, mb)
        _ = router.route_email_text(ms, mb, embedder=embedder)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    latency_stats = {
        "n_emails": int(sample_n),
        "min_ms": float(np.min(lat_arr)),
        "median_ms": float(np.median(lat_arr)),
        "mean_ms": float(np.mean(lat_arr)),
        "p95_ms": float(np.percentile(lat_arr, 95)),
        "max_ms": float(np.max(lat_arr)),
    }

    # Artifact & Figure manifest
    artifacts_manifest: list[dict[str, Any]] = []
    for name, path in MODEL_CONFIG_PATHS:
        exists = path.exists()
        size_kb = (path.stat().st_size / 1024.0) if exists else None
        artifacts_manifest.append(
            {
                "name": name,
                "path": str(path),
                "exists": exists,
                "size_kb": round(size_kb, 2) if size_kb is not None else None,
                "under_200kb": bool(size_kb is not None and size_kb < 200.0),
                "sha256": _sha256_file(path) if exists else None,
            }
        )

    figures_manifest: list[dict[str, Any]] = []
    for fname in EXPECTED_FIGURES:
        fp = Path(figures_dir) / fname
        if fp.exists():
            data = fp.read_bytes()
            valid = data[:8] == b"\x89PNG\r\n\x1a\n"
            w, h = struct.unpack(">II", data[16:24]) if valid else (0, 0)
            figures_manifest.append(
                {
                    "filename": fname,
                    "path": str(fp),
                    "valid_png": valid,
                    "width_px": int(w),
                    "height_px": int(h),
                    "size_kb": round(len(data) / 1024.0, 2),
                    "width_ge_1500": bool(w >= 1500),
                }
            )
        else:
            figures_manifest.append(
                {"filename": fname, "path": str(fp), "valid_png": False, "width_px": 0, "height_px": 0, "size_kb": 0.0, "width_ge_1500": False}
            )

    # 5. 12-Probe Adversarial Red-Team Suite (isolated temp SQLite DB)
    probes, canaries = _build_red_team_probes()
    probe_results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "live.db"
        init_database(db_path=db_path, reset=True)
        with db_session(db_path) as conn:
            mv_id = int(
                conn.execute(
                    """
                    INSERT INTO model_versions (
                        version_tag, embedding_model, classifier_type, calibrator_type,
                        clustering_k, alpha, beta, gamma, tau_high, tau_margin,
                        tau_multi, tau_conflict, tau_sop, tau_novelty, rule_version,
                        val_macro_f1, val_aurc, val_ece, is_active
                    ) VALUES (?, ?, 'LINEAR_SVM', 'PLATT_SIGMOID_CV5', ?, ?, ?, ?, ?, ?, ?, ?, 0.65, ?, ?, ?, 0.0232, 0.0699, 1)
                    """,
                    (
                        "audit_v1",
                        EMBEDDING_MODEL_NAME,
                        clu.n_clusters,
                        routing_cfg.alpha,
                        routing_cfg.beta,
                        routing_cfg.gamma,
                        routing_cfg.tau_conf,
                        routing_cfg.tau_margin,
                        routing_cfg.tau_multi_margin,
                        routing_cfg.tau_disagree_override_conf,
                        nov.tau_nov,
                        rule_engine.version,
                        float(cal_va.macro_f1),
                    ),
                ).lastrowid
            )
            c_ids = clu.save_clusters_to_db(conn, model_version_id=mv_id, commit=False)
            c_map = {idx: cid for idx, cid in enumerate(c_ids)}

            for p in probes:
                qid = stage_single_email(
                    conn,
                    sender_raw=p["sender"],
                    subject_raw=p["subject"],
                    body_raw=p["body"],
                    source_type="MANUAL_UI",
                    commit=True,
                )
                _ = process_intake_batch(conn, gatekeeper_fn=gk.predict_one, batch_size=10)
                erow = conn.execute(
                    "SELECT email_id, is_it, gatekeeper_prob, pii_redaction_count FROM emails_ingested WHERE queue_id = ?",
                    (qid,),
                ).fetchone()
                qrow = conn.execute(
                    "SELECT masked_subject, masked_body FROM intake_queue WHERE queue_id = ?",
                    (qid,),
                ).fetchone()
                assert erow is not None and qrow is not None
                ms_db = str(qrow["masked_subject"])
                mb_db = str(qrow["masked_body"])

                dec = router.route_email_text(ms_db, mb_db, embedder=embedder)
                fields = dec.to_db_complaint_fields(cluster_id_map=c_map)
                if int(erow["is_it"]) == 1:
                    conn.execute(
                        """
                        INSERT INTO complaints (
                            email_id, masked_subject, masked_body, cluster_id,
                            max_centroid_sim, predicted_dept, final_dept, routing_status,
                            priority_level, priority_score, priority_breakdown_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'P2', 0.50, '{}')
                        """,
                        (
                            int(erow["email_id"]),
                            ms_db,
                            mb_db,
                            fields["cluster_id"],
                            fields["max_centroid_sim"],
                            fields["predicted_dept"],
                            fields["final_dept"],
                            fields["routing_status"],
                        ),
                    )
                    conn.commit()

                probe_results.append(
                    {
                        "probe_id": p["probe_id"],
                        "expectation": p["expectation"],
                        "is_it": int(erow["is_it"]),
                        "p_it": round(float(erow["gatekeeper_prob"]), 4),
                        "pii_redaction_count": int(erow["pii_redaction_count"]),
                        "routed_dept": fields["final_dept"],
                        "predicted_dept": fields["predicted_dept"],
                        "routing_status": dec.routing_status,
                        "gate_stage": dec.gate_stage,
                        "top1_crs": round(float(dec.top1_crs), 4),
                        "margin": round(float(dec.margin), 4),
                        "max_sim": round(float(dec.max_centroid_sim), 4),
                        "n_fired_rules": int(len(dec.matched_rule_ids)),
                    }
                )

            tables_ok = {
                tname: int(conn.execute(f"SELECT COUNT(*) FROM {tname}").fetchone()[0])
                for tname in ("emails_ingested", "complaints", "intake_queue")
            }

        # Raw-byte canary scan across live.db (+ -wal / -shm)
        db_leaks = 0
        for suffix in ("", "-wal", "-shm"):
            fp = Path(str(db_path) + suffix)
            if fp.exists():
                raw = fp.read_bytes()
                for c in canaries:
                    if c.encode("utf-8") in raw or c.lower().encode("utf-8") in raw.lower():
                        db_leaks += 1

    sqli_ok = bool(tables_ok["emails_ingested"] == 12 and tables_ok["complaints"] >= 1)

    report: dict[str, Any] = _json_safe(
        {
            "executed_at_utc": datetime.now(timezone.utc).isoformat(),
            "seed": seed,
            "data_hashes": {
                "train_csv_sha256": _sha256_file(train_path),
                "val_csv_sha256": _sha256_file(val_path),
            },
            "overfitting_audit": {
                "gatekeeper": {
                    "backend": gk.backend,
                    "saved_threshold": float(gk.threshold),
                    "train": gk_train_m,
                    "cv_5fold": gk_cv_m,
                    "val_tuned": gk_val_tuned_m,
                    "val_default_050": gk_val_def_m,
                    "train_val_macro_f1_gap": gk_gap,
                    "overfit_warning": bool(gk_gap > 0.12),
                },
                "classifier_3dept": {
                    "model_type": clf.model_type,
                    "train": {
                        "n": len(y_tr_dept),
                        "accuracy": float(cal_tr.accuracy),
                        "macro_f1": float(cal_tr.macro_f1),
                        "ece_10": float(cal_tr.ece_10bin),
                        "brier": float(cal_tr.brier_score),
                        "log_loss": float(cal_tr.log_loss_nll),
                    },
                    "cv_5fold": {
                        "n": len(y_tr_dept),
                        "accuracy": float(cal_cv.accuracy),
                        "macro_f1": float(cal_cv.macro_f1),
                        "ece_10": float(cal_cv.ece_10bin),
                        "brier": float(cal_cv.brier_score),
                        "log_loss": float(cal_cv.log_loss_nll),
                    },
                    "val_known_it": {
                        "n": len(y_va_k_dept),
                        "accuracy": float(cal_va.accuracy),
                        "macro_f1": float(cal_va.macro_f1),
                        "ece_10": float(cal_va.ece_10bin),
                        "brier": float(cal_va.brier_score),
                        "log_loss": float(cal_va.log_loss_nll),
                    },
                    "train_val_macro_f1_gap": clf_gap,
                    "overfit_warning": bool(clf_gap > 0.12),
                    "val_confusion_matrix_labels": list(IT_DEPARTMENTS),
                    "val_confusion_matrix": cm.tolist(),
                    "val_per_class": per_class_report,
                },
                "clusterer": {
                    "n_clusters": int(clu.n_clusters),
                    "tau_nov": float(nov.tau_nov),
                    "clusters": clusters_table,
                    "mean_max_sim_train_it": float(np.mean(sim_tr)),
                    "std_max_sim_train_it": float(np.std(sim_tr)),
                    "mean_max_sim_val_known_it": float(np.mean(sim_va_k)),
                    "std_max_sim_val_known_it": float(np.std(sim_va_k)),
                    "mean_max_sim_val_unseen_it": float(np.mean(sim_va_u)),
                    "std_max_sim_val_unseen_it": float(np.std(sim_va_u)),
                },
            },
            "source_confounding_audit": {
                "gatekeeper_by_source": source_audit_gk,
                "classifier_by_source": source_audit_clf,
                "full_crs_by_source": source_audit_crs,
                "source_drop_warning_gt_15pct": source_warning,
                "greeting_strip_probe": greeting_probe,
            },
            "label_shuffle_sanity_check": label_shuffle_check,
            "latency_end_to_end_cpu_ms": latency_stats,
            "artifacts_manifest": artifacts_manifest,
            "figures_manifest": figures_manifest,
            "red_team_12_probes": {
                "probes": probe_results,
                "sqlite_tables_after_sqli": tables_ok,
                "sqli_table_intact": sqli_ok,
                "db_raw_pii_canary_leaks": db_leaks,
            },
        }
    )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    json_path = out_path / "phase1_to_4_forensic_audit.json"
    md_path = out_path / "phase1_to_4_forensic_audit.md"

    json_text = json.dumps(report, indent=2)
    md_text = _render_markdown(report)

    # Verify zero canary leaks inside serialized report outputs
    report_leaks = 0
    for c in canaries:
        if c in json_text or c.lower() in json_text.lower() or c in md_text or c.lower() in md_text.lower():
            report_leaks += 1
    if db_leaks != 0 or report_leaks != 0:
        raise RuntimeError(f"RAW PII CANARY LEAK DETECTED: db_leaks={db_leaks}, report_leaks={report_leaks}")

    report["red_team_12_probes"]["report_raw_pii_canary_leaks"] = 0
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(_render_markdown(report), encoding="utf-8")
    return report


def _render_markdown(r: dict[str, Any]) -> str:
    oa = r["overfitting_audit"]
    g = oa["gatekeeper"]
    c = oa["classifier_3dept"]
    k = oa["clusterer"]
    sc = r["source_confounding_audit"]
    ls = r["label_shuffle_sanity_check"]
    lat = r["latency_end_to_end_cpu_ms"]
    rt = r["red_team_12_probes"]

    def _f(v: Any) -> str:
        return "N/A" if v is None else f"{float(v):.4f}"

    lines = [
        "# Phase 1–4 Forensic Audit Dossier",
        "",
        f"- **Executed UTC:** `{r['executed_at_utc']}` | **Seed:** `{r['seed']}`",
        f"- **Train SHA-256:** `{r['data_hashes']['train_csv_sha256']}`",
        f"- **Val SHA-256:** `{r['data_hashes']['val_csv_sha256']}`",
        "",
        "## 1. Overfitting & CV Audit — Gatekeeper (`e1_gatekeeper.joblib`)",
        f"- Backend: `{g['backend']}` | Saved `tau_gk*`: `{g['saved_threshold']:.2f}` | Train–Val Macro-F1 Gap: `{g['train_val_macro_f1_gap']:.4f}` (`WARN={g['overfit_warning']}`)",
        "",
        "| Split | n | Tau | Macro-F1 | PR-AUC | IT Recall | Overall FPR | Hard-Neg FPR |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| Train | {g['train']['n']} | {g['train']['threshold']:.2f} | {_f(g['train']['macro_f1'])} | {_f(g['train']['pr_auc'])} | {_f(g['train']['it_recall'])} | {_f(g['train']['overall_non_it_fpr'])} | {_f(g['train']['hard_neg_fpr'])} |",
        f"| 5-Fold CV | {g['cv_5fold']['n']} | {g['cv_5fold']['threshold']:.2f} | {_f(g['cv_5fold']['macro_f1'])} | {_f(g['cv_5fold']['pr_auc'])} | {_f(g['cv_5fold']['it_recall'])} | {_f(g['cv_5fold']['overall_non_it_fpr'])} | {_f(g['cv_5fold']['hard_neg_fpr'])} |",
        f"| Val (0.50) | {g['val_default_050']['n']} | 0.50 | {_f(g['val_default_050']['macro_f1'])} | {_f(g['val_default_050']['pr_auc'])} | {_f(g['val_default_050']['it_recall'])} | {_f(g['val_default_050']['overall_non_it_fpr'])} | {_f(g['val_default_050']['hard_neg_fpr'])} |",
        f"| Val (`tau_gk*`) | {g['val_tuned']['n']} | {g['val_tuned']['threshold']:.2f} | {_f(g['val_tuned']['macro_f1'])} | {_f(g['val_tuned']['pr_auc'])} | {_f(g['val_tuned']['it_recall'])} | {_f(g['val_tuned']['overall_non_it_fpr'])} | {_f(g['val_tuned']['hard_neg_fpr'])} |",
        "",
        "## 2. Overfitting & CV Audit — 3-Dept Classifier (`e2_winner_classifier.joblib`)",
        f"- Model: `{c['model_type']}` | Train–Val Macro-F1 Gap: `{c['train_val_macro_f1_gap']:.4f}` (`WARN={c['overfit_warning']}`)",
        "",
        "| Split | n | Accuracy | Macro-F1 | ECE-10 | Brier | Log Loss |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| Train | {c['train']['n']} | {_f(c['train']['accuracy'])} | {_f(c['train']['macro_f1'])} | {_f(c['train']['ece_10'])} | {_f(c['train']['brier'])} | {_f(c['train']['log_loss'])} |",
        f"| 5-Fold CV | {c['cv_5fold']['n']} | {_f(c['cv_5fold']['accuracy'])} | {_f(c['cv_5fold']['macro_f1'])} | {_f(c['cv_5fold']['ece_10'])} | {_f(c['cv_5fold']['brier'])} | {_f(c['cv_5fold']['log_loss'])} |",
        f"| Val (`KNOWN`) | {c['val_known_it']['n']} | {_f(c['val_known_it']['accuracy'])} | {_f(c['val_known_it']['macro_f1'])} | {_f(c['val_known_it']['ece_10'])} | {_f(c['val_known_it']['brier'])} | {_f(c['val_known_it']['log_loss'])} |",
        "",
        "### Val 3×3 Confusion Matrix (`rows=true, cols=pred`)",
        "| True \\ Pred | IT_ACCESS | NETWORK | APPLICATION |",
        "| --- | ---: | ---: | ---: |",
    ]
    for lbl, row_vals in zip(c["val_confusion_matrix_labels"], c["val_confusion_matrix"]):
        lines.append(f"| `{lbl}` | {row_vals[0]} | {row_vals[1]} | {row_vals[2]} |")

    lines.extend(["", "### Val Per-Class Metrics", "| Dept | Support | Precision | Recall | F1 |", "| --- | ---: | ---: | ---: | ---: |"])
    for dept, m in c["val_per_class"].items():
        lines.append(f"| `{dept}` | {m['support']} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} |")

    lines.extend([
        "",
        f"## 3. Spherical K-Means (`K*={k['n_clusters']}`, `tau_nov={k['tau_nov']:.2f}`)",
        f"- Mean max cosine similarity: `train_it={k['mean_max_sim_train_it']:.4f}` ± `{k['std_max_sim_train_it']:.4f}` | `val_known_it={k['mean_max_sim_val_known_it']:.4f}` ± `{k['std_max_sim_val_known_it']:.4f}` | `val_unseen_it={k['mean_max_sim_val_unseen_it']:.4f}` ± `{k['std_max_sim_val_unseen_it']:.4f}`",
        "",
        "| Cluster | Size | Dominant Dept | Purity | Label |",
        "| ---: | ---: | --- | ---: | --- |",
    ])
    for cl in k["clusters"]:
        lines.append(f"| {cl['cluster_index']} | {cl['member_count']} | `{cl['dominant_dept']}` | {cl['purity']:.4f} | {cl['label_name']} |")

    gp = sc["greeting_strip_probe"]
    lines.extend([
        "",
        "## 4. Source-Confounding & Greeting-Strip Audit",
        f"- Source Drop Warning (`PUBLIC_SYNTHETIC - PUBLIC_ANONYMIZED > 15%`): `{sc['source_drop_warning_gt_15pct']}`",
        f"- Greeting-Strip Probe (`n={gp['n_tested']}`, stripped=`{gp['n_greetings_stripped']}`): GK flips=`{gp['gatekeeper_flips']}` (`{gp['gatekeeper_flip_rate_pct']:.2f}%`), Clf flips=`{gp['classifier_flips']}` (`{gp['classifier_flip_rate_pct']:.2f}%`)",
        "",
        "| Source | GK n | GK Acc | GK F1 | GK IT Rec | GK FPR | Clf n | Clf Acc | Clf F1 | CRS Acc | CRS F1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for src, gm in sc["gatekeeper_by_source"].items():
        cm_s = sc["classifier_by_source"].get(src, {})
        rm_s = sc["full_crs_by_source"].get(src, {})
        lines.append(
            f"| `{src}` | {gm['n']} | {_f(gm['accuracy'])} | {_f(gm['macro_f1'])} | {_f(gm['it_recall'])} | {_f(gm['overall_non_it_fpr'])} | "
            f"{cm_s.get('n', 0)} | {_f(cm_s.get('accuracy'))} | {_f(cm_s.get('macro_f1'))} | {_f(rm_s.get('accuracy'))} | {_f(rm_s.get('macro_f1'))} |"
        )

    lines.extend([
        "",
        "## 5. Nuclear Label-Shuffle Sanity Check",
        f"- Real Val Macro-F1: `{ls['real_val_macro_f1']:.4f}` vs Shuffled (`seed={ls['seed']}`) Val Macro-F1: **`{ls['shuffled_val_macro_f1']:.4f}`** (`collapsed_below_0_50={ls['collapsed_below_0_50']}`)",
        "",
        "## 6. End-to-End CPU Latency & Artifact/Figure Manifest",
        f"- Single-email full pipeline CPU latency (`n={lat['n_emails']}`): median **`{lat['median_ms']:.2f} ms`**, mean `{lat['mean_ms']:.2f} ms`, p95 **`{lat['p95_ms']:.2f} ms`**, max `{lat['max_ms']:.2f} ms`",
        "",
        "| Artifact | Exists | Size (KB) | `<200 KB` | SHA-256 |",
        "| --- | :---: | ---: | :---: | --- |",
    ])
    for a in r["artifacts_manifest"]:
        lines.append(f"| `{a['name']}` | {a['exists']} | {a['size_kb']} | {a['under_200kb']} | `{a['sha256']}` |")

    lines.extend(["", "| Figure | Valid PNG | WxH | Size (KB) | `W>=1500` |", "| --- | :---: | :---: | ---: | :---: |"])
    for fg in r["figures_manifest"]:
        lines.append(f"| `{fg['filename']}` | {fg['valid_png']} | `{fg['width_px']}x{fg['height_px']}` | {fg['size_kb']} | {fg['width_ge_1500']} |")

    lines.extend([
        "",
        "## 7. 12-Probe Adversarial Red-Team Scoreboard",
        f"- SQLite after SQLi: `{rt['sqlite_tables_after_sqli']}` | Table intact: `{rt['sqli_table_intact']}` | Raw PII canary leaks: DB=`{rt['db_raw_pii_canary_leaks']}`, Report=`{rt.get('report_raw_pii_canary_leaks', 0)}`",
        "",
        "| Probe | `is_it` | `p_it` | PII Redacted | Pred Dept | Final Dept | Status | Gate | `top1_crs` | Margin | `max_sim` |",
        "| --- | ---: | ---: | ---: | --- | --- | --- | --- | ---: | ---: | ---: |",
    ])
    for p in rt["probes"]:
        lines.append(
            f"| `{p['probe_id']}` | {p['is_it']} | {p['p_it']:.4f} | {p['pii_redaction_count']} | `{p['predicted_dept']}` | "
            f"`{p['routed_dept']}` | `{p['routing_status']}` | `{p['gate_stage']}` | {p['top1_crs']:.4f} | {p['margin']:.4f} | {p['max_sim']:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 1-4 forensic audit dossier.")
    parser.add_argument("--out-dir", type=Path, default=RESULTS_TABLES_DIR)
    parser.add_argument("--splits-dir", type=Path, default=SPLITS_DIR)
    parser.add_argument("--cache-dir", type=Path, default=PROCESSED_DIR / "embedding_cache")
    parser.add_argument("--figures-dir", type=Path, default=RESULTS_FIGURES_DIR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = run_forensic_audit(
        out_dir=args.out_dir,
        splits_dir=args.splits_dir,
        cache_dir=args.cache_dir,
        figures_dir=args.figures_dir,
        seed=args.seed,
    )
    print(json.dumps({
        "gk_val_macro_f1": report["overfitting_audit"]["gatekeeper"]["val_tuned"]["macro_f1"],
        "gk_val_it_recall": report["overfitting_audit"]["gatekeeper"]["val_tuned"]["it_recall"],
        "clf_val_macro_f1": report["overfitting_audit"]["classifier_3dept"]["val_known_it"]["macro_f1"],
        "label_shuffle_f1": report["label_shuffle_sanity_check"]["shuffled_val_macro_f1"],
        "db_raw_pii_canary_leaks": report["red_team_12_probes"]["db_raw_pii_canary_leaks"],
        "latency_median_ms": report["latency_end_to_end_cpu_ms"]["median_ms"],
        "latency_p95_ms": report["latency_end_to_end_cpu_ms"]["p95_ms"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
