"""Step 11.2 — ONE-SHOT READ-ONLY SEALED LOCKED-TEST BENCHMARK (v1.0.0 vs B4_LinearSVC vs v2.1).

ABSOLUTE SCIENTIFIC INTEGRITY:
  - 11/11 v1 models, 4/4 v2.1 models, and 3/3 locked-test files (0o444) are cryptographically
    verified BEFORE and AFTER evaluation.
  - ZERO retraining, ZERO threshold tweaking, ZERO model edits on data/locked_test/.
  - B4_TFIDF_LinearSVC baseline is fitted strictly in-memory on data/splits/train.csv ONLY.
  - ZERO raw PII written to any JSON, Markdown, LaTeX, PNG, or stdout output.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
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
from scipy.stats import binomtest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    log_loss,
    recall_score,
    roc_auc_score,
)
from sklearn.svm import LinearSVC

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import IT_DEPARTMENTS, LOCKED_TEST_DIR, RESULTS_FIGURES_DIR, RESULTS_TABLES_DIR, SPLITS_DIR
from core.calibration import CLASS_TO_IDX, compute_multiclass_brier, compute_top1_ece
from core.cleaner import clean_subject_and_body
from core.embedder import MiniLMEmbedder
from core.guards import safe_read_csv
from core.pii_masker import PII_ENTITY_TYPES, is_secret_leaked, mask_email, mask_text
from core.pipeline_engine import ComplaintPulseEngine
from core.priority import DEFAULT_ASYMMETRIC_COST_MATRIX, PRIORITY_TO_IDX
from core.routing_eval import holm_bonferroni_adjust
from core.seeds import DEFAULT_SEED, set_global_seed
from core.summarizer import LexRankSummarizer, SummarizerConfig
from core.v2.gatekeeper import _compute_binary_ece
from core.v2.pipeline import V2_MANIFEST_PATH, V2_MODELS_DIR, ComplaintPulseEngineV2, verify_v2_artifact_manifest
from core.v2.preprocess import fold_unicode_and_strip_invisible, preprocess_email_v2
from core.v2.priority import compute_priority_metrics
from core.v2.sop_rag import verify_draft_grounding

V1_MANIFEST_PATH = PROJECT_ROOT / "results" / "models" / "PHASE1_TO_5_ARTIFACT_MANIFEST.json"
LOCKED_MANIFEST_PATH = LOCKED_TEST_DIR / "MANIFEST.sha256"

OUT_JSON = RESULTS_TABLES_DIR / "e11_v2_vs_v1_locked_test_report.json"
OUT_MD = RESULTS_TABLES_DIR / "e11_v2_vs_v1_locked_test_summary.md"
OUT_TEX = RESULTS_TABLES_DIR / "e11_v2_vs_v1_locked_test_table.tex"
OUT_FIG = RESULTS_FIGURES_DIR / "e11_v2_vs_v1_locked_test_head_to_head.png"

N_BOOTSTRAP = 2000
_DIAG_TOKEN_RE = re.compile(
    r"\b(?:ORA-\d+|ERR-[A-Z0-9-]+|HTTP\s*[45]\d{2}|v\d+\.\d+\.\d+|KB-?\d+|REQ-?\d+|INC-?\d+)\b",
    re.IGNORECASE,
)

# Okabe-Ito colorblind-safe palette
_OI_GRAY = "#64748B"
_OI_BLUE = "#0072B2"
_OI_GREEN = "#009E73"
_OI_ORANGE = "#D55E00"
_OI_PURPLE = "#CC79A7"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().lower()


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


def _read_png_dims(path: Path) -> tuple[bool, int, int]:
    hdr = path.read_bytes()[:24]
    if len(hdr) < 24 or hdr[:8] != b"\x89PNG\r\n\x1a\n" or hdr[12:16] != b"IHDR":
        return False, 0, 0
    w, h = struct.unpack(">II", hdr[16:24])
    return True, int(w), int(h)


def _verify_all_seals() -> dict[str, Any]:
    # 1. Locked test files (0o444 + SHA-256)
    lines = [ln.strip() for ln in LOCKED_MANIFEST_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    lt_verified: dict[str, str] = {}
    lt_modes: dict[str, str] = {}
    lt_bad: list[str] = []
    for ln in lines:
        exp_sha, fname = ln.split(None, 1)
        fp = LOCKED_TEST_DIR / fname.strip()
        if not fp.is_file():
            lt_bad.append(f"MISSING:{fname}")
            continue
        act = _sha256_file(fp)
        lt_modes[fname.strip()] = oct(stat.S_IMODE(fp.stat().st_mode))
        if act != exp_sha.lower():
            lt_bad.append(f"HASH:{fname}")
        else:
            lt_verified[fname.strip()] = act
    lt_modes["MANIFEST.sha256"] = oct(stat.S_IMODE(LOCKED_MANIFEST_PATH.stat().st_mode))

    # 2. v1 11/11 manifest
    m1 = json.loads(V1_MANIFEST_PATH.read_text(encoding="utf-8"))
    v1_bad: list[str] = []
    v1_ok = 0
    for ent in m1["artifacts"]:
        fp = PROJECT_ROOT / str(ent["path"])
        if not fp.is_file() or _sha256_file(fp) != str(ent["sha256"]).lower():
            v1_bad.append(str(ent["path"]))
        else:
            v1_ok += 1

    # 3. v2 4/4 manifest
    v2_chk = verify_v2_artifact_manifest(V2_MANIFEST_PATH)

    return {
        "all_intact": (len(lt_bad) == 0 and len(lt_verified) == 3 and len(v1_bad) == 0 and v1_ok == len(m1["artifacts"]) and bool(v2_chk["manifest_intact"])),
        "locked_test": {"verified_count": len(lt_verified), "file_modes": lt_modes, "verified_files": lt_verified, "mismatches": lt_bad},
        "v1_models": {"verified_count": v1_ok, "expected_count": len(m1["artifacts"]), "mismatches": v1_bad},
        "v2_models": v2_chk,
    }


def _bootstrap_ci_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, *, seed: int = DEFAULT_SEED) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    pt = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    boots = np.empty(N_BOOTSTRAP, dtype=np.float64)
    for bi in range(N_BOOTSTRAP):
        idx = rng.integers(0, n, size=n)
        boots[bi] = float(f1_score(y_true[idx], y_pred[idx], average="macro", zero_division=0))
    return {
        "point": round(pt, 6),
        "ci95_low": round(float(np.percentile(boots, 2.5)), 6),
        "ci95_high": round(float(np.percentile(boots, 97.5)), 6),
    }


def _paired_contrast(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    pt = float(f1_score(y_true, pred_a, average="macro", zero_division=0) - f1_score(y_true, pred_b, average="macro", zero_division=0))
    deltas = np.empty(N_BOOTSTRAP, dtype=np.float64)
    for bi in range(N_BOOTSTRAP):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        deltas[bi] = float(
            f1_score(yt, pred_a[idx], average="macro", zero_division=0)
            - f1_score(yt, pred_b[idx], average="macro", zero_division=0)
        )
    a_ok = pred_a == y_true
    b_ok = pred_b == y_true
    n10 = int(np.sum(a_ok & (~b_ok)))
    n01 = int(np.sum((~a_ok) & b_ok))
    p_raw = float(binomtest(n10, n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0
    return {
        "delta_macro_f1": round(pt, 6),
        "ci95_low": round(float(np.percentile(deltas, 2.5)), 6),
        "ci95_high": round(float(np.percentile(deltas, 97.5)), 6),
        "mcnemar_n10": n10,
        "mcnemar_n01": n01,
        "mcnemar_p_raw": round(p_raw, 6),
    }


def _paired_scalar_ci(vals_a: np.ndarray, vals_b: np.ndarray, *, seed: int = DEFAULT_SEED) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    diff = np.asarray(vals_a, dtype=np.float64) - np.asarray(vals_b, dtype=np.float64)
    n = len(diff)
    boots = np.empty(N_BOOTSTRAP, dtype=np.float64)
    for bi in range(N_BOOTSTRAP):
        idx = rng.integers(0, n, size=n)
        boots[bi] = float(np.mean(diff[idx]))
    return {
        "delta": round(float(np.mean(diff)), 6),
        "ci95_low": round(float(np.percentile(boots, 2.5)), 6),
        "ci95_high": round(float(np.percentile(boots, 97.5)), 6),
    }


def _compute_aurc(conf: np.ndarray, correct: np.ndarray) -> float:
    order = np.argsort(-np.asarray(conf, dtype=np.float64))
    err = 1.0 - np.asarray(correct, dtype=np.float64)[order]
    return float(np.mean(np.cumsum(err) / np.arange(1, len(err) + 1)))


def _eval_pii_shield() -> tuple[dict[str, Any], set[str]]:
    df = safe_read_csv(
        LOCKED_TEST_DIR / "pii_final_100.csv",
        allow_locked_test=True,
        locked_dir=LOCKED_TEST_DIR,
        dtype=str,
        keep_default_na=False,
    )
    secrets_mem: set[str] = set()

    def _run_mode(use_v2_norm: bool) -> dict[str, Any]:
        tp = fp = fn = diag_fp = 0
        lats: list[float] = []
        for _, row in df.iterrows():
            body = str(row["body"])
            ents = json.loads(str(row["pii_entities_json"]))
            t0 = time.perf_counter()
            if use_v2_norm:
                folded = fold_unicode_and_strip_invisible(body)
                mr = mask_text(folded)
            else:
                mr = mask_text(body)
            lats.append((time.perf_counter() - t0) * 1000.0)

            for tok in _DIAG_TOKEN_RE.findall(body):
                if tok not in mr.masked_text:
                    diag_fp += 1

            exp_c: dict[str, int] = {}
            for ent in ents:
                et = str(ent["type"])
                val = str(ent["value"])
                if len(val) >= 6:
                    secrets_mem.add(val)
                exp_c[et] = exp_c.get(et, 0) + 1
                if is_secret_leaked(mr.masked_text, val):
                    fn += 1
                else:
                    tp += 1
            for et, obs in mr.pii_types.items():
                if obs > exp_c.get(et, 0):
                    fp += int(obs - exp_c.get(et, 0))

        rec = tp / max(1, tp + fn)
        prec = tp / max(1, tp + fp)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        return {
            "n_emails": int(len(df)),
            "total_expected_entities": int(tp + fn),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "raw_leaks": int(fn),
            "diagnostic_token_fps": int(diag_fp),
            "micro_recall": round(rec, 6),
            "micro_precision": round(prec, 6),
            "micro_f1": round(f1, 6),
            "p50_ms": round(float(np.percentile(lats, 50)), 4),
        }

    return {"v1": _run_mode(False), "v2_1": _run_mode(True)}, secrets_mem


def _fit_b4_tfidf_svc_train_only() -> tuple[TfidfVectorizer, CalibratedClassifierCV]:
    """Fit B4_TFIDF_LinearSVC baseline strictly in-memory on data/splits/train.csv ONLY."""
    tr_df = safe_read_csv(SPLITS_DIR / "train.csv", allow_locked_test=False)
    it_tr = tr_df[tr_df["department"].astype(str) != "NON_IT"]
    texts = [f"{s}\n{b}".strip() for s, b in zip(it_tr["subject"].astype(str), it_tr["body"].astype(str))]
    y = np.asarray([CLASS_TO_IDX[str(d)] for d in it_tr["department"]], dtype=np.int32)
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=20000, sublinear_tf=True, min_df=2)
    X = vec.fit_transform(texts)
    clf = CalibratedClassifierCV(
        estimator=LinearSVC(C=0.6, random_state=DEFAULT_SEED, max_iter=3000),
        cv=5,
        method="sigmoid",
    )
    clf.fit(X, y)
    return vec, clf


def _eval_split(
    split_name: str,
    csv_path: Path,
    v1_engine: ComplaintPulseEngine,
    v2_engine: ComplaintPulseEngineV2,
    b4_vec: TfidfVectorizer,
    b4_clf: CalibratedClassifierCV,
    embedder: MiniLMEmbedder,
) -> dict[str, Any]:
    df = safe_read_csv(
        csv_path,
        allow_locked_test=True,
        locked_dir=LOCKED_TEST_DIR,
    )
    y_is_it = (df["department"].astype(str) != "NON_IT").astype(np.int32).to_numpy()
    it_idx = np.where(y_is_it == 1)[0]
    y_dept = np.asarray([CLASS_TO_IDX[str(d)] for d in df["department"].iloc[it_idx]], dtype=np.int32)
    y_prio = np.asarray([PRIORITY_TO_IDX[str(p)] for p in df["priority_level"].iloc[it_idx]], dtype=np.int32)
    novelty_tags = df["novelty_split_tag"].iloc[it_idx].astype(str).to_numpy()
    unseen_mask = novelty_tags == "TEST_UNSEEN"
    known_mask = ~unseen_mask

    # --- Preprocess & encode v2.1 ---
    v2_pre = [preprocess_email_v2(r["subject"], r["body"]) for _, r in df.iterrows()]
    v2_txts = [p.combined_text for p in v2_pre]
    v2_subjs = [p.masked_subject for p in v2_pre]
    v2_bods = [p.masked_body for p in v2_pre]
    v2_ling = np.vstack([p.signals.to_vector() for p in v2_pre])
    v2_sigs = [p.signals for p in v2_pre]
    v2_emb = np.asarray(embedder.encode(v2_txts), dtype=np.float32)

    # --- v2.1 Gatekeeper ---
    gk2_probs = v2_engine.gatekeeper.predict_proba_batch(v2_txts, v2_emb, v2_ling)
    gk2_pred_bin = (gk2_probs >= v2_engine.gatekeeper.tau_f1_).astype(np.int32)
    neg_n = max(1.0, float(np.sum(y_is_it == 0)))
    gk2_res = {
        "accuracy": round(float(accuracy_score(y_is_it, gk2_pred_bin)), 6),
        "macro_f1": _bootstrap_ci_macro_f1(y_is_it, gk2_pred_bin),
        "it_recall": round(float(recall_score(y_is_it, gk2_pred_bin, pos_label=1)), 6),
        "non_it_fpr": round(float(np.sum((y_is_it == 0) & (gk2_pred_bin == 1))) / neg_n, 6),
        "pr_auc": round(float(average_precision_score(y_is_it, gk2_probs)), 6),
        "roc_auc": round(float(roc_auc_score(y_is_it, gk2_probs)), 6),
        "ece_10": round(_compute_binary_ece(y_is_it, gk2_probs, n_bins=10), 6),
        "three_way": {
            "tau_low": round(float(v2_engine.gatekeeper.tau_low_), 4),
            "tau_f1": round(float(v2_engine.gatekeeper.tau_f1_), 4),
            "tau_high": round(float(v2_engine.gatekeeper.tau_high_), 4),
            "auto_pass_non_it_fpr": round(float(np.sum((y_is_it == 0) & (gk2_probs >= v2_engine.gatekeeper.tau_high_))) / neg_n, 6),
            "total_it_catch_rate": round(float(recall_score(y_is_it, (gk2_probs >= v2_engine.gatekeeper.tau_low_).astype(np.int32), pos_label=1)), 6),
            "review_rate": round(float(np.mean((gk2_probs >= v2_engine.gatekeeper.tau_low_) & (gk2_probs < v2_engine.gatekeeper.tau_high_))), 6),
        },
    }

    # --- v2.1 Routing, OOD & Priority ---
    rt2_out = v2_engine.router.predict_batch(
        [v2_subjs[i] for i in it_idx],
        [v2_bods[i] for i in it_idx],
        [v2_txts[i] for i in it_idx],
        v2_emb[it_idx],
    )
    v2_crs_mat = rt2_out["crs_mat"]
    v2_dept_preds = np.argmax(v2_crs_mat, axis=1)
    v2_conf = np.max(v2_crs_mat, axis=1)
    v2_correct = v2_dept_preds == y_dept
    v2_auto_mask = np.asarray([r.routing_status == "AUTO_ROUTED" for r in rt2_out["results"]], dtype=bool)
    v2_nov_mask = np.asarray([r.novelty_flag for r in rt2_out["results"]], dtype=bool)
    v2_p_ood = np.asarray(rt2_out["p_ood"], dtype=np.float64)
    v2_ece, _mce, _ = compute_top1_ece(y_dept, v2_crs_mat, n_bins=10)

    pr2_out = v2_engine.priority.predict_batch(
        [v2_txts[i] for i in it_idx],
        v2_emb[it_idx],
        v2_ling[it_idx],
        [v2_sigs[i] for i in it_idx],
    )
    v2_prio_preds = np.asarray([PRIORITY_TO_IDX[r.priority_level] for r in pr2_out], dtype=np.int32)
    v2_prio_metrics = compute_priority_metrics(y_prio, v2_prio_preds, DEFAULT_ASYMMETRIC_COST_MATRIX)

    # --- v2.1 SOP-RAG Grounding Safety on ALL 225 IT rows ---
    sop_leaks = 0
    sop_cit_total = 0
    sop_cit_valid = 0
    sop_auto_send_violations = 0
    sop_outcomes: dict[str, int] = {}
    now_iso = v2_engine.sop_rag.default_eval_now
    for pos, orig_i in enumerate(it_idx):
        rt_r = rt2_out["results"][pos]
        dr = v2_engine.sop_rag.retrieve_and_draft(
            masked_query=v2_txts[orig_i],
            query_embedding=v2_emb[orig_i],
            routed_dept=rt_r.predicted_dept,
            routing_status=rt_r.routing_status,
            signals=v2_sigs[orig_i],
            slots=v2_pre[orig_i].slots,
            subcluster_keywords=rt_r.matched_subcluster_keywords,
            eval_now=now_iso,
        )
        sop_outcomes[dr.outcome] = sop_outcomes.get(dr.outcome, 0) + 1
        if dr.auto_send is not False:
            sop_auto_send_violations += 1
        g = verify_draft_grounding(dr, v2_engine.kb, rt_r.predicted_dept, now_iso)
        if not g["grounded"]:
            sop_leaks += 1
        sop_cit_total += int(g["citation_count"])
        sop_cit_valid += int(g["valid_citation_count"])

    # --- B4_TFIDF_LinearSVC baseline ---
    X_b4 = b4_vec.transform([v2_txts[i] for i in it_idx])
    b4_probs = b4_clf.predict_proba(X_b4)
    b4_preds = np.argmax(b4_probs, axis=1)
    b4_ece, _mce_b4, _ = compute_top1_ece(y_dept, b4_probs, n_bins=10)

    # --- Frozen v1.0.0 engine evaluation on identical rows ---
    gk1_probs = np.zeros(len(df), dtype=np.float64)
    gk1_pred = np.zeros(len(df), dtype=np.int32)
    v1_dept_probs: list[np.ndarray] = []
    v1_dept_preds_list: list[int] = []
    v1_prio_preds_list: list[int] = []
    it_pos_lookup = {int(orig_i): pos for pos, orig_i in enumerate(it_idx)}

    for i, row in df.iterrows():
        out1 = v1_engine.process_one(row["subject"], row["body"])
        gk1_probs[i] = float(out1.gatekeeper_prob_it)
        gk1_pred[i] = 1 if out1.is_it else 0
        if i in it_pos_lookup:
            if out1.department in CLASS_TO_IDX and out1.crs_scores:
                pr_vec = [float(out1.crs_scores.get(d, 1.0 / 3.0)) for d in IT_DEPARTMENTS]
            else:
                cs, cb = clean_subject_and_body(row["subject"], row["body"])
                ms, mb, _, _ = mask_email(cs, cb)
                vec = v1_engine.embedder.encode([f"{ms}\n{mb}".strip()])[0]
                rt1 = v1_engine._bundle.router.route_vector(vec, ms, mb)
                pr_vec = [float(rt1.crs_scores.get(d, 1.0 / 3.0)) for d in IT_DEPARTMENTS]
            v1_dept_probs.append(np.asarray(pr_vec, dtype=np.float64))
            v1_dept_preds_list.append(int(np.argmax(pr_vec)))
            if out1.priority_level in PRIORITY_TO_IDX:
                v1_prio_preds_list.append(PRIORITY_TO_IDX[out1.priority_level])
            else:
                cs, cb = clean_subject_and_body(row["subject"], row["body"])
                ms, mb, _, _ = mask_email(cs, cb)
                vec = v1_engine.embedder.encode([f"{ms}\n{mb}".strip()])[0]
                pr1 = v1_engine._bundle.priority_engine.score_email(ms, mb, embedding=vec)
                v1_prio_preds_list.append(PRIORITY_TO_IDX[pr1.priority_level])

    gk1_res = {
        "accuracy": round(float(accuracy_score(y_is_it, gk1_pred)), 6),
        "macro_f1": _bootstrap_ci_macro_f1(y_is_it, gk1_pred),
        "it_recall": round(float(recall_score(y_is_it, gk1_pred, pos_label=1)), 6),
        "non_it_fpr": round(float(np.sum((y_is_it == 0) & (gk1_pred == 1))) / neg_n, 6),
        "pr_auc": round(float(average_precision_score(y_is_it, gk1_probs)), 6),
        "roc_auc": round(float(roc_auc_score(y_is_it, gk1_probs)), 6),
        "ece_10": round(_compute_binary_ece(y_is_it, gk1_probs, n_bins=10), 6),
    }

    v1_crs_mat = np.vstack(v1_dept_probs)
    v1_dept_preds = np.asarray(v1_dept_preds_list, dtype=np.int32)
    v1_prio_preds = np.asarray(v1_prio_preds_list, dtype=np.int32)
    v1_ece, _mce1, _ = compute_top1_ece(y_dept, v1_crs_mat, n_bins=10)
    v1_prio_metrics = compute_priority_metrics(y_prio, v1_prio_preds, DEFAULT_ASYMMETRIC_COST_MATRIX)

    # Holm-Bonferroni Exact McNemar across the 3 head-to-head routing contrasts
    c_v2_vs_v1 = _paired_contrast(y_dept, v2_dept_preds, v1_dept_preds, seed=DEFAULT_SEED)
    c_v2_vs_b4 = _paired_contrast(y_dept, v2_dept_preds, b4_preds, seed=DEFAULT_SEED + 1)
    c_v1_vs_b4 = _paired_contrast(y_dept, v1_dept_preds, b4_preds, seed=DEFAULT_SEED + 2)
    holm_p = holm_bonferroni_adjust(
        [
            c_v2_vs_v1["mcnemar_p_raw"],
            c_v2_vs_b4["mcnemar_p_raw"],
            c_v1_vs_b4["mcnemar_p_raw"],
        ]
    )
    c_v2_vs_v1["mcnemar_p_holm"] = round(float(holm_p[0]), 6)
    c_v2_vs_b4["mcnemar_p_holm"] = round(float(holm_p[1]), 6)
    c_v1_vs_b4["mcnemar_p_holm"] = round(float(holm_p[2]), 6)

    # Zero-day OOD & Known vs Unseen slice table
    ood_auroc = float(roc_auc_score(unseen_mask.astype(np.int32), v2_p_ood)) if len(set(unseen_mask.tolist())) == 2 else 0.5
    slices = {
        "n_known": int(np.sum(known_mask)),
        "n_unseen": int(np.sum(unseen_mask)),
        "known_acc_v1": round(float(np.mean(v1_dept_preds[known_mask] == y_dept[known_mask])), 6) if np.any(known_mask) else 0.0,
        "known_acc_v2_1": round(float(np.mean(v2_dept_preds[known_mask] == y_dept[known_mask])), 6) if np.any(known_mask) else 0.0,
        "known_acc_b4": round(float(np.mean(b4_preds[known_mask] == y_dept[known_mask])), 6) if np.any(known_mask) else 0.0,
        "unseen_acc_v1": round(float(np.mean(v1_dept_preds[unseen_mask] == y_dept[unseen_mask])), 6) if np.any(unseen_mask) else 0.0,
        "unseen_acc_v2_1": round(float(np.mean(v2_dept_preds[unseen_mask] == y_dept[unseen_mask])), 6) if np.any(unseen_mask) else 0.0,
        "unseen_acc_b4": round(float(np.mean(b4_preds[unseen_mask] == y_dept[unseen_mask])), 6) if np.any(unseen_mask) else 0.0,
        "zero_day_ood_auroc": round(ood_auroc, 6),
        "gate1_emerging_unseen_recall": round(float(np.mean(v2_nov_mask[unseen_mask])), 6) if np.any(unseen_mask) else 0.0,
        "total_unseen_catch_rate": round(float(np.mean((~v2_auto_mask)[unseen_mask])), 6) if np.any(unseen_mask) else 0.0,
    }

    # Priority paired bootstrap SLA cost delta CI
    cost_delta = _paired_scalar_ci(
        DEFAULT_ASYMMETRIC_COST_MATRIX[y_prio, v2_prio_preds],
        DEFAULT_ASYMMETRIC_COST_MATRIX[y_prio, v1_prio_preds],
    )

    # Gatekeeper paired bootstrap delta Macro-F1
    gk_delta = _paired_contrast(y_is_it, gk2_pred_bin, gk1_pred, seed=DEFAULT_SEED + 3)

    # Verbatim LexRank faithfulness smoke across 15 masked IT bodies
    sm = LexRankSummarizer(SummarizerConfig(max_sentences=3))
    s_out = sm.summarize_emails(
        [
            {
                "email_id": f"e{int(i)}",
                "subject": v2_subjs[int(i)],
                "body": v2_bods[int(i)],
            }
            for i in it_idx[:15]
        ],
        embedder=embedder,
    )

    return {
        "split": split_name,
        "n_total": int(len(df)),
        "n_it": int(len(it_idx)),
        "n_non_it": int(len(df) - len(it_idx)),
        "gatekeeper": {
            "v1_0": gk1_res,
            "v2_1": gk2_res,
            "delta_v2_1_vs_v1_0": gk_delta,
        },
        "routing": {
            "B4_TFIDF_LinearSVC": {
                "accuracy": round(float(accuracy_score(y_dept, b4_preds)), 6),
                "macro_f1": _bootstrap_ci_macro_f1(y_dept, b4_preds),
                "brier": round(float(compute_multiclass_brier(y_dept, b4_probs)), 6),
                "ece_10": round(float(b4_ece), 6),
                "log_loss": round(float(log_loss(y_dept, np.clip(b4_probs, 1e-12, 1.0), labels=[0, 1, 2])), 6),
            },
            "v1_0_Full_CRS": {
                "accuracy": round(float(accuracy_score(y_dept, v1_dept_preds)), 6),
                "macro_f1": _bootstrap_ci_macro_f1(y_dept, v1_dept_preds),
                "brier": round(float(compute_multiclass_brier(y_dept, v1_crs_mat)), 6),
                "ece_10": round(float(v1_ece), 6),
                "log_loss": round(float(log_loss(y_dept, np.clip(v1_crs_mat, 1e-12, 1.0), labels=[0, 1, 2])), 6),
            },
            "v2_1_Full_CRS": {
                "accuracy": round(float(accuracy_score(y_dept, v2_dept_preds)), 6),
                "macro_f1": _bootstrap_ci_macro_f1(y_dept, v2_dept_preds),
                "brier": round(float(compute_multiclass_brier(y_dept, v2_crs_mat)), 6),
                "ece_10": round(float(v2_ece), 6),
                "log_loss": round(float(log_loss(y_dept, np.clip(v2_crs_mat, 1e-12, 1.0), labels=[0, 1, 2])), 6),
                "auto_routed_coverage": round(float(np.mean(v2_auto_mask)), 6),
                "auto_routed_accuracy": round(float(np.mean(v2_correct[v2_auto_mask])) if np.any(v2_auto_mask) else 0.0, 6),
                "aurc": round(_compute_aurc(v2_conf, v2_correct), 6),
            },
            "paired_contrasts": {
                "v2_1_vs_v1_0": c_v2_vs_v1,
                "v2_1_vs_b4_svc": c_v2_vs_b4,
                "v1_0_vs_b4_svc": c_v1_vs_b4,
            },
            "known_vs_unseen_slices": slices,
        },
        "priority": {
            "v1_0": v1_prio_metrics,
            "v2_1": v2_prio_metrics,
            "sla_cost_delta_v2_1_vs_v1_0": cost_delta,
        },
        "sop_rag_v2_1": {
            "n_it_rows": int(len(it_idx)),
            "illegal_leaks": int(sop_leaks),
            "citation_total": int(sop_cit_total),
            "citation_valid": int(sop_cit_valid),
            "citation_precision": round(sop_cit_valid / max(1, sop_cit_total), 6),
            "auto_send_violations": int(sop_auto_send_violations),
            "outcomes": sop_outcomes,
        },
        "lexrank_faithfulness": round(float(s_out.extractive_faithfulness), 6),
    }


def _render_latex_table(report: dict[str, Any]) -> str:
    tb = report["splits"]["test_balanced"]
    ts = report["splits"]["test_skewed"]
    pii = report["pii_final_100"]["v2_1"]
    lines = [
        "% Auto-generated by experiments/exp_e11_step112_v2_vs_v1_locked_eval.py — DO NOT EDIT MANUALLY",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{One-Shot Sealed Locked-Test Head-to-Head Comparison: Frozen \texttt{v1.0.0} vs \texttt{B4\_TFIDF\_LinearSVC} vs Frozen \texttt{v2.1}.}",
        r"\label{tab:e11_v2_vs_v1_locked}",
        r"\small",
        r"\begin{tabular}{l l r r r r}",
        r"\toprule",
        r"Split & System & Accuracy & Macro-F1 (95\% CI) & ECE / Cost & Safety / OOD \\",
        r"\midrule",
    ]
    for label, sp in (("Balanced (300)", tb), ("Skewed (500)", ts)):
        r_b4 = sp["routing"]["B4_TFIDF_LinearSVC"]
        r_v1 = sp["routing"]["v1_0_Full_CRS"]
        r_v2 = sp["routing"]["v2_1_Full_CRS"]
        sl = sp["routing"]["known_vs_unseen_slices"]
        lines.append(
            f"{label} & B4 LinearSVC & {r_b4['accuracy']*100:.2f}\\% & {r_b4['macro_f1']['point']*100:.2f}\\% [{r_b4['macro_f1']['ci95_low']*100:.1f}, {r_b4['macro_f1']['ci95_high']*100:.1f}] & ECE {r_b4['ece_10']:.4f} & — \\\\"
        )
        lines.append(
            f"{label} & v1.0.0 CRS & {r_v1['accuracy']*100:.2f}\\% & {r_v1['macro_f1']['point']*100:.2f}\\% [{r_v1['macro_f1']['ci95_low']*100:.1f}, {r_v1['macro_f1']['ci95_high']*100:.1f}] & ECE {r_v1['ece_10']:.4f} & — \\\\"
        )
        lines.append(
            f"{label} & \\textbf{{v2.1 CRS ($\\beta=0.20$)}} & \\textbf{{{r_v2['accuracy']*100:.2f}\\%}} & \\textbf{{{r_v2['macro_f1']['point']*100:.2f}\\%}} [{r_v2['macro_f1']['ci95_low']*100:.1f}, {r_v2['macro_f1']['ci95_high']*100:.1f}] & ECE {r_v2['ece_10']:.4f} & AutoAcc {r_v2['auto_routed_accuracy']*100:.1f}\\% / OOD {sl['total_unseen_catch_rate']*100:.1f}\\% \\\\"
        )
        lines.append(r"\midrule")

    p_b1 = tb["priority"]["v1_0"]
    p_b2 = tb["priority"]["v2_1"]
    lines.append(
        f"Balanced Prio & v1.0.0 Priority & {p_b1['exact_accuracy']*100:.2f}\\% & {p_b1['macro_f1']*100:.2f}\\% (QWK {p_b1['qwk']:.3f}) & Cost {p_b1['expected_sla_cost']:.3f} & P1 Rec {p_b1['p1_recall']*100:.1f}\\% \\\\"
    )
    lines.append(
        f"Balanced Prio & v2.1 3-Head ITIL & {p_b2['exact_accuracy']*100:.2f}\\% & {p_b2['macro_f1']*100:.2f}\\% (QWK {p_b2['qwk']:.3f}) & Cost {p_b2['expected_sla_cost']:.3f} & P1 Rec {p_b2['p1_recall']*100:.1f}\\% \\\\"
    )
    lines.append(
        f"PII Final (100) & v2.1 Privacy Shield & {pii['micro_recall']*100:.2f}\\% Rec & {pii['micro_f1']*100:.2f}\\% F1 & Leaks {pii['raw_leaks']}/{pii['total_expected_entities']} & Diag FP {pii['diagnostic_token_fps']} \\\\"
    )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "",
        ]
    )
    return "\n".join(lines)


def _render_4panel_figure(report: dict[str, Any], out_path: Path) -> dict[str, Any]:
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.6), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    plt.subplots_adjust(hspace=0.38, wspace=0.28, top=0.90, bottom=0.10, left=0.07, right=0.97)
    fig.suptitle(
        "Complaint Pulse — One-Shot Sealed Locked-Test Comparison (v1.0.0 vs B4_LinearSVC vs v2.1)",
        fontsize=13,
        fontweight="bold",
        color="#0F172A",
    )
    try:
        tb = report["splits"]["test_balanced"]
        ts = report["splits"]["test_skewed"]

        # Panel A: Gatekeeper Comparison (Balanced & Skewed)
        ax = axes[0, 0]
        labels = ["Bal.\nMacro-F1", "Bal.\nECE (inv)", "Skew.\nMacro-F1", "Skew.\nECE (inv)"]
        v1_vals = [
            tb["gatekeeper"]["v1_0"]["macro_f1"]["point"] * 100,
            (1.0 - tb["gatekeeper"]["v1_0"]["ece_10"]) * 100,
            ts["gatekeeper"]["v1_0"]["macro_f1"]["point"] * 100,
            (1.0 - ts["gatekeeper"]["v1_0"]["ece_10"]) * 100,
        ]
        v2_vals = [
            tb["gatekeeper"]["v2_1"]["macro_f1"]["point"] * 100,
            (1.0 - tb["gatekeeper"]["v2_1"]["ece_10"]) * 100,
            ts["gatekeeper"]["v2_1"]["macro_f1"]["point"] * 100,
            (1.0 - ts["gatekeeper"]["v2_1"]["ece_10"]) * 100,
        ]
        x = np.arange(len(labels))
        w = 0.36
        ax.bar(x - w / 2, v1_vals, w, label="v1.0.0", color=_OI_GRAY)
        ax.bar(x + w / 2, v2_vals, w, label="v2.1 Manifold", color=_OI_BLUE)
        for i in range(len(labels)):
            ax.text(x[i] - w / 2, v1_vals[i] + 1.0, f"{v1_vals[i]:.1f}", ha="center", fontsize=7.2)
            ax.text(x[i] + w / 2, v2_vals[i] + 1.0, f"{v2_vals[i]:.1f}", ha="center", fontsize=7.2, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.3)
        ax.set_ylim(0, 112)
        ax.set_ylabel("Percentage (%)")
        ax.set_title("A. Gatekeeper (Locked Balanced & Skewed)", fontsize=10, fontweight="bold")
        ax.legend(frameon=False, fontsize=8.2)
        ax.grid(axis="y", alpha=0.25)

        # Panel B: Routing Macro-F1 (Balanced & Skewed)
        ax = axes[0, 1]
        r_labels = ["B4\nLinearSVC", "v1.0.0\nFull CRS", "v2.1\nFull CRS"]
        bal_f1 = [
            tb["routing"]["B4_TFIDF_LinearSVC"]["macro_f1"]["point"] * 100,
            tb["routing"]["v1_0_Full_CRS"]["macro_f1"]["point"] * 100,
            tb["routing"]["v2_1_Full_CRS"]["macro_f1"]["point"] * 100,
        ]
        v2_auto = tb["routing"]["v2_1_Full_CRS"]["auto_routed_accuracy"] * 100
        xb = np.arange(len(r_labels))
        bars = ax.bar(xb, bal_f1, color=[_OI_GRAY, _OI_BLUE, _OI_GREEN], width=0.55)
        for bar, val in zip(bars, bal_f1):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"{val:.2f}%", ha="center", fontsize=8, fontweight="bold")
        ax.axhline(v2_auto, color=_OI_ORANGE, linestyle="--", linewidth=1.3, label=f"v2.1 AUTO_ROUTED ({v2_auto:.1f}%)")
        ax.set_xticks(xb)
        ax.set_xticklabels(r_labels, fontsize=8.8)
        ax.set_ylim(0, 112)
        ax.set_ylabel("Macro-F1 / Selective Acc (%)")
        ax.set_title("B. Department Routing (test_balanced.csv, n=225 IT)", fontsize=10, fontweight="bold")
        ax.legend(frameon=False, fontsize=8.2, loc="lower right")
        ax.grid(axis="y", alpha=0.25)

        # Panel C: Zero-Day OOD & Selective Safety
        ax = axes[1, 0]
        sl = tb["routing"]["known_vs_unseen_slices"]
        o_labels = ["OOD\nAUROC", "Gate-1\nUnseen", "Total Unseen\nCatch", "AUTO_ROUTED\nAcc", "IT Catch\n(3-Way GK)"]
        o_vals = [
            sl["zero_day_ood_auroc"] * 100,
            sl["gate1_emerging_unseen_recall"] * 100,
            sl["total_unseen_catch_rate"] * 100,
            tb["routing"]["v2_1_Full_CRS"]["auto_routed_accuracy"] * 100,
            tb["gatekeeper"]["v2_1"]["three_way"]["total_it_catch_rate"] * 100,
        ]
        xo = np.arange(len(o_labels))
        bars = ax.bar(xo, o_vals, color=[_OI_PURPLE, _OI_ORANGE, _OI_GREEN, _OI_BLUE, _OI_GREEN], width=0.58)
        for bar, val in zip(bars, o_vals):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 1.2, f"{val:.1f}%", ha="center", fontsize=7.6, fontweight="bold")
        ax.set_xticks(xo)
        ax.set_xticklabels(o_labels, fontsize=7.8)
        ax.set_ylim(0, 114)
        ax.set_ylabel("Percentage (%)")
        ax.set_title("C. v2.1 Zero-Day OOD & Selective Safety (Balanced)", fontsize=10, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)

        # Panel D: Priority v1 vs v2.1 (Balanced)
        ax = axes[1, 1]
        p1 = tb["priority"]["v1_0"]
        p2 = tb["priority"]["v2_1"]
        pl = ["Exact\nAcc", "Macro\nF1", "Within-1\nTier", "P1\nRecall", "QWK\n(x100)", "SLA Red.\n%"]
        pv1 = [p1["exact_accuracy"] * 100, p1["macro_f1"] * 100, p1["within_1_tier_accuracy"] * 100, p1["p1_recall"] * 100, p1["qwk"] * 100, p1["sla_cost_reduction_pct"]]
        pv2 = [p2["exact_accuracy"] * 100, p2["macro_f1"] * 100, p2["within_1_tier_accuracy"] * 100, p2["p1_recall"] * 100, p2["qwk"] * 100, p2["sla_cost_reduction_pct"]]
        xp = np.arange(len(pl))
        ax.bar(xp - w / 2, pv1, w, label="v1.0.0", color=_OI_GRAY)
        ax.bar(xp + w / 2, pv2, w, label="v2.1 3-Head ITIL", color=_OI_PURPLE)
        for i in range(len(pl)):
            ax.text(xp[i] - w / 2, max(0, pv1[i]) + 1.2, f"{pv1[i]:.1f}", ha="center", fontsize=6.9)
            ax.text(xp[i] + w / 2, max(0, pv2[i]) + 1.2, f"{pv2[i]:.1f}", ha="center", fontsize=6.9, fontweight="bold")
        ax.set_xticks(xp)
        ax.set_xticklabels(pl, fontsize=8.0)
        ax.set_ylim(0, 112)
        ax.set_ylabel("Score / %")
        ax.set_title("D. Priority v1.0.0 vs v2.1 (test_balanced.csv)", fontsize=10, fontweight="bold")
        ax.legend(frameon=False, fontsize=8.2)
        ax.grid(axis="y", alpha=0.25)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=300)
    finally:
        plt.close(fig)

    ok, w_px, h_px = _read_png_dims(out_path)
    return {
        "path": out_path.relative_to(PROJECT_ROOT).as_posix(),
        "valid_png": ok,
        "width_px": w_px,
        "height_px": h_px,
        "size_kb": round(out_path.stat().st_size / 1024.0, 2),
        "open_figures_after_close": len(plt.get_fignums()),
    }


def _render_md(report: dict[str, Any]) -> str:
    tb = report["splits"]["test_balanced"]
    ts = report["splits"]["test_skewed"]
    pii1 = report["pii_final_100"]["v1"]
    pii2 = report["pii_final_100"]["v2_1"]
    lines = [
        "# Complaint Pulse — Step 11.2 One-Shot Sealed Locked-Test Evaluation (`v1.0.0` vs `B4_LinearSVC` vs `v2.1`)",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Pre/Post Seals Intact:** `pre={report['seals_pre']['all_intact']}`, `post={report['seals_post']['all_intact']}`",
        f"- **Runtime (20-row replay):** `p50={report['runtime']['p50_ms']:.3f} ms`, `p95={report['runtime']['p95_ms']:.3f} ms`, `deterministic={report['runtime']['bit_deterministic_match']}`",
        "",
        "## 1. Privacy Shield (`pii_final_100.csv`, `100` emails / `190` entities)",
        "",
        "| System | Micro Recall | Micro Precision | Micro F1 | Raw Leaks | Diag Token FPs | p50 ms |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| `v1.0.0` | {pii1['micro_recall']*100:.2f}% | {pii1['micro_precision']*100:.2f}% | {pii1['micro_f1']*100:.2f}% | {pii1['raw_leaks']} | {pii1['diagnostic_token_fps']} | {pii1['p50_ms']:.3f} |",
        f"| **`v2.1`** | **{pii2['micro_recall']*100:.2f}%** | **{pii2['micro_precision']*100:.2f}%** | **{pii2['micro_f1']*100:.2f}%** | **{pii2['raw_leaks']}** | **{pii2['diagnostic_token_fps']}** | **{pii2['p50_ms']:.3f}** |",
        "",
        "## 2. Gatekeeper (`test_balanced.csv` & `test_skewed.csv`)",
        "",
        "| Split | System | Acc | Macro-F1 | IT Rec | Non-IT FPR | PR-AUC | ECE |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for sname, sp in (("test_balanced", tb), ("test_skewed", ts)):
        g1 = sp["gatekeeper"]["v1_0"]
        g2 = sp["gatekeeper"]["v2_1"]
        lines.append(f"| `{sname}` | `v1.0.0` | {g1['accuracy']*100:.2f}% | {g1['macro_f1']['point']*100:.2f}% | {g1['it_recall']*100:.2f}% | {g1['non_it_fpr']*100:.2f}% | {g1['pr_auc']:.4f} | {g1['ece_10']:.4f} |")
        lines.append(f"| `{sname}` | **`v2.1` (bin)** | **{g2['accuracy']*100:.2f}%** | **{g2['macro_f1']['point']*100:.2f}%** | **{g2['it_recall']*100:.2f}%** | **{g2['non_it_fpr']*100:.2f}%** | **{g2['pr_auc']:.4f}** | **{g2['ece_10']:.4f}** |")
        tw = g2["three_way"]
        lines.append(f"| `{sname}` | `v2.1` (3-way) | — | — | `{tw['total_it_catch_rate']*100:.2f}%` catch | `{tw['auto_pass_non_it_fpr']*100:.2f}%` auto-pass | **{g2['pr_auc']:.4f}** | **{g2['ece_10']:.4f}** |")
    lines.extend(["", "## 3. Department Routing, OOD & Known-vs-Unseen Slices", ""])
    lines.append("| Split | System | Acc | Macro-F1 (95% CI) | Brier | ECE | Log-Loss | p_holm vs v2.1 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for sname, sp in (("test_balanced", tb), ("test_skewed", ts)):
        rb = sp["routing"]["B4_TFIDF_LinearSVC"]
        r1 = sp["routing"]["v1_0_Full_CRS"]
        r2 = sp["routing"]["v2_1_Full_CRS"]
        pc = sp["routing"]["paired_contrasts"]
        lines.append(f"| `{sname}` | `B4_LinearSVC` | {rb['accuracy']*100:.2f}% | {rb['macro_f1']['point']*100:.2f}% [{rb['macro_f1']['ci95_low']*100:.1f},{rb['macro_f1']['ci95_high']*100:.1f}] | {rb['brier']:.4f} | {rb['ece_10']:.4f} | {rb['log_loss']:.4f} | {pc['v2_1_vs_b4_svc']['mcnemar_p_holm']:.4f} |")
        lines.append(f"| `{sname}` | `v1.0.0 CRS` | {r1['accuracy']*100:.2f}% | {r1['macro_f1']['point']*100:.2f}% [{r1['macro_f1']['ci95_low']*100:.1f},{r1['macro_f1']['ci95_high']*100:.1f}] | {r1['brier']:.4f} | {r1['ece_10']:.4f} | {r1['log_loss']:.4f} | {pc['v2_1_vs_v1_0']['mcnemar_p_holm']:.4f} |")
        lines.append(f"| `{sname}` | **`v2.1 CRS`** | **{r2['accuracy']*100:.2f}%** | **{r2['macro_f1']['point']*100:.2f}%** [{r2['macro_f1']['ci95_low']*100:.1f},{r2['macro_f1']['ci95_high']*100:.1f}] | **{r2['brier']:.4f}** | **{r2['ece_10']:.4f}** | **{r2['log_loss']:.4f}** | ref |")
    lines.extend(["", "## 4. Priority (`v1.0.0` vs `v2.1`)", ""])
    lines.append("| Split | System | Exact | Macro-F1 | Within-1 | P1 Rec | QWK | Under-Triage | SLA Cost | Red. % |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for sname, sp in (("test_balanced", tb), ("test_skewed", ts)):
        for lbl, pm in (("v1.0.0", sp["priority"]["v1_0"]), ("v2.1", sp["priority"]["v2_1"])):
            lines.append(f"| `{sname}` | `{lbl}` | {pm['exact_accuracy']*100:.2f}% | {pm['macro_f1']*100:.2f}% | {pm['within_1_tier_accuracy']*100:.2f}% | {pm['p1_recall']*100:.2f}% | {pm['qwk']:.4f} | {pm['critical_under_triage_rate']*100:.2f}% | {pm['expected_sla_cost']:.4f} | {pm['sla_cost_reduction_pct']:.2f}% |")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    set_global_seed(DEFAULT_SEED)
    print("Verifying ALL cryptographic seals (11/11 v1 + 4/4 v2.1 + 3/3 locked 0o444)...")
    seals_pre = _verify_all_seals()
    if not seals_pre["all_intact"]:
        raise RuntimeError(f"PRE-EVAL SEAL CHECK FAILED: {seals_pre}")

    print("Evaluating Privacy Shield on pii_final_100.csv (v1 vs v2.1)...")
    pii_res, secrets_mem = _eval_pii_shield()

    print("Fitting B4_TFIDF_LinearSVC baseline strictly in-memory on train.csv ONLY...")
    b4_vec, b4_clf = _fit_b4_tfidf_svc_train_only()

    print("Loading frozen v1.0.0 & v2.1 engines (sharing offline CPU MiniLM)...")
    v1_engine = ComplaintPulseEngine(prewarm=True)
    embedder = v1_engine.embedder
    v2_engine = ComplaintPulseEngineV2(models_dir=V2_MODELS_DIR, embedder=embedder, enforce_offline=True)

    print("Evaluating test_balanced.csv (300 rows)...")
    bal_res = _eval_split(
        "test_balanced",
        LOCKED_TEST_DIR / "test_balanced.csv",
        v1_engine,
        v2_engine,
        b4_vec,
        b4_clf,
        embedder,
    )
    print("Evaluating test_skewed.csv (500 rows)...")
    skew_res = _eval_split(
        "test_skewed",
        LOCKED_TEST_DIR / "test_skewed.csv",
        v1_engine,
        v2_engine,
        b4_vec,
        b4_clf,
        embedder,
    )

    # Warmed CPU latency & bit-determinism replay on 20 locked balanced rows
    bal_df = safe_read_csv(LOCKED_TEST_DIR / "test_balanced.csv", allow_locked_test=True, locked_dir=LOCKED_TEST_DIR)
    for w_i in range(5):
        v2_engine.process_one(bal_df.iloc[w_i]["subject"], bal_df.iloc[w_i]["body"])
    lats: list[float] = []
    rep_a: list[dict[str, Any]] = []
    rep_b: list[dict[str, Any]] = []
    for i in range(20):
        r = bal_df.iloc[i]
        oa = v2_engine.process_one(r["subject"], r["body"])
        lats.append(oa.latency_ms)
        rep_a.append({"it": oa.is_it, "d": oa.department, "st": oa.routing_status, "p": oa.priority.priority_level if oa.priority else None, "s": oa.sop_draft.sop_id if oa.sop_draft else None})
    for i in range(20):
        r = bal_df.iloc[i]
        ob = v2_engine.process_one(r["subject"], r["body"])
        rep_b.append({"it": ob.is_it, "d": ob.department, "st": ob.routing_status, "p": ob.priority.priority_level if ob.priority else None, "s": ob.sop_draft.sop_id if ob.sop_draft else None})
    sha_a = hashlib.sha256(json.dumps(rep_a, sort_keys=True).encode("utf-8")).hexdigest()
    sha_b = hashlib.sha256(json.dumps(rep_b, sort_keys=True).encode("utf-8")).hexdigest()

    # Post-eval cryptographic verification
    seals_post = _verify_all_seals()
    if not seals_post["all_intact"]:
        raise RuntimeError(f"POST-EVAL SEAL CHECK FAILED: {seals_post}")

    report: dict[str, Any] = _json_safe(
        {
            "phase": "11.2",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "seed": DEFAULT_SEED,
            "n_bootstrap": N_BOOTSTRAP,
            "seals_pre": seals_pre,
            "seals_post": seals_post,
            "pii_final_100": pii_res,
            "splits": {
                "test_balanced": bal_res,
                "test_skewed": skew_res,
            },
            "sop_rag_totals_450": {
                "total_it_rows": bal_res["sop_rag_v2_1"]["n_it_rows"] + skew_res["sop_rag_v2_1"]["n_it_rows"],
                "total_illegal_leaks": bal_res["sop_rag_v2_1"]["illegal_leaks"] + skew_res["sop_rag_v2_1"]["illegal_leaks"],
                "total_citations": bal_res["sop_rag_v2_1"]["citation_total"] + skew_res["sop_rag_v2_1"]["citation_total"],
                "total_valid_citations": bal_res["sop_rag_v2_1"]["citation_valid"] + skew_res["sop_rag_v2_1"]["citation_valid"],
                "citation_precision": round(
                    (bal_res["sop_rag_v2_1"]["citation_valid"] + skew_res["sop_rag_v2_1"]["citation_valid"])
                    / max(1, bal_res["sop_rag_v2_1"]["citation_total"] + skew_res["sop_rag_v2_1"]["citation_total"]),
                    6,
                ),
                "auto_send_violations": bal_res["sop_rag_v2_1"]["auto_send_violations"] + skew_res["sop_rag_v2_1"]["auto_send_violations"],
            },
            "runtime": {
                "p50_ms": round(float(np.percentile(lats, 50)), 3),
                "p95_ms": round(float(np.percentile(lats, 95)), 3),
                "bit_deterministic_match": sha_a == sha_b,
                "replay_sha256": sha_a,
            },
        }
    )

    fig_info = _render_4panel_figure(report, OUT_FIG)
    report["figure"] = fig_info

    # Final zero-raw-PII scan over JSON/MD/TeX strings before writing
    json_txt = json.dumps(report, indent=2) + "\n"
    md_txt = _render_md(report)
    tex_txt = _render_latex_table(report)
    for sec in secrets_mem:
        if sec in json_txt or sec in md_txt or sec in tex_txt:
            raise RuntimeError("RAW PII LEAK DETECTED IN E11 OUTPUT — ABORTING!")

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json_txt, encoding="utf-8")
    OUT_MD.write_text(md_txt, encoding="utf-8")
    OUT_TEX.write_text(tex_txt, encoding="utf-8")

    print("\n=== STEP 11.2 ONE-SHOT LOCKED-TEST COMPLETE ===")
    print(f"PII Final (100): v2.1 Rec={pii_res['v2_1']['micro_recall']*100:.2f}% | Prec={pii_res['v2_1']['micro_precision']*100:.2f}% | Leaks={pii_res['v2_1']['raw_leaks']} | DiagFP={pii_res['v2_1']['diagnostic_token_fps']}")
    print(f"Balanced GK: v1 F1={bal_res['gatekeeper']['v1_0']['macro_f1']['point']*100:.2f}% (ECE={bal_res['gatekeeper']['v1_0']['ece_10']:.4f}) vs v2.1 F1={bal_res['gatekeeper']['v2_1']['macro_f1']['point']*100:.2f}% (ECE={bal_res['gatekeeper']['v2_1']['ece_10']:.4f}, 3-way Catch={bal_res['gatekeeper']['v2_1']['three_way']['total_it_catch_rate']*100:.2f}%)")
    print(f"Balanced Routing: B4={bal_res['routing']['B4_TFIDF_LinearSVC']['macro_f1']['point']*100:.2f}% | v1={bal_res['routing']['v1_0_Full_CRS']['macro_f1']['point']*100:.2f}% | v2.1={bal_res['routing']['v2_1_Full_CRS']['macro_f1']['point']*100:.2f}% | AutoAcc={bal_res['routing']['v2_1_Full_CRS']['auto_routed_accuracy']*100:.2f}% | OOD AUROC={bal_res['routing']['known_vs_unseen_slices']['zero_day_ood_auroc']:.4f} | UnseenCatch={bal_res['routing']['known_vs_unseen_slices']['total_unseen_catch_rate']*100:.2f}%")
    print(f"Balanced Priority: v1 QWK={bal_res['priority']['v1_0']['qwk']:.4f} (P1={bal_res['priority']['v1_0']['p1_recall']*100:.1f}%, Cost={bal_res['priority']['v1_0']['expected_sla_cost']:.3f}) | v2.1 QWK={bal_res['priority']['v2_1']['qwk']:.4f} (P1={bal_res['priority']['v2_1']['p1_recall']*100:.1f}%, Cost={bal_res['priority']['v2_1']['expected_sla_cost']:.3f})")
    print(f"SOP-RAG (450 IT): leaks={report['sop_rag_totals_450']['total_illegal_leaks']}/450 | cit_prec={report['sop_rag_totals_450']['citation_precision']*100:.2f}% | auto_send_viol={report['sop_rag_totals_450']['auto_send_violations']}")
    print(f"Runtime: p50={report['runtime']['p50_ms']:.3f}ms | p95={report['runtime']['p95_ms']:.3f}ms | det={report['runtime']['bit_deterministic_match']} | fig={fig_info['width_px']}x{fig_info['height_px']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
