"""v3.6.1 Bidirectional Contrastive OOD Gate Trainer & 5-Slice Gate 1 Stress Benchmark.

Fuses:
  - Real IN_DOMAIN train (6,637 rows) + 186 Contrastive Hard-Positives (across all 6 depts)
  - Real HF OOD negatives (ag_news, sms_spam, sst2, chatter_12) + 106 Adversarial Hard-Negatives
  - 9-Block feature vector (392-d): MiniLM (384-d) + max_dept_sim + max_subcluster_sim +
    mahalanobis_norm + top1_prob + margin + norm_entropy + work_intent_score + promo_spam_score
  - ML-only normalization (`normalize_for_ml`) + calibrated 3-Zone Decision Band (tau_low / tau_high)

Outputs:
  - results/models/v3_6dept/ood_gate.joblib
  - results/v3_6dept_real_eval/ood_evaluation.json
  - results/v3_6dept_real_eval/v361_stress_benchmark.json
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.ml_v3.normalizer import normalize_for_ml, split_clauses  # noqa: E402
from api.ml_v3.ood_gate import build_ood_features  # noqa: E402
from api.security import compute_promo_spam_score, inspect_input_quality  # noqa: E402
from core.embedder import MiniLMEmbedder  # noqa: E402

SEED = 42
MODELS_DIR = ROOT / "results" / "models" / "v3_6dept"
EVAL_DIR = ROOT / "results" / "v3_6dept_real_eval"

TECH_LOG_SLICE: list[tuple[str, str]] = [
    ("ERP Crash Log", "ERP export failed with java.lang.NullPointerException and ERR_CONNECTION_TIMED_OUT at C:\\Users\\meera\\AppData\\Local\\Nexora\\erp_client.log"),
    ("API Gateway Error", "Billing service threw HTTP_502_BAD_GATEWAY and urllib3.exceptions.ReadTimeoutError during checkout sync"),
    ("Windows Error Code", "Outlook failed to initialize plugin with hex error 0x80070005 saved in C:\\ProgramData\\Nexora\\outlook_crash.log"),
    ("Docker Startup Fail", "Local portal failed after editing docker-compose.yml throwing PostgreSQL connection refused on port 5432"),
    ("Linux Auth Trace", "AnyConnect VPN stopped with TLS error in /var/log/anyconnect_daemon.log and ERR_SSL_PROTOCOL_ERROR"),
    ("SQL Deadlock Report", "Nightly report crashed with sqlalchemy.exc.OperationalError and ERROR_CONNECTION_POOL_EXHAUSTED in prod_etl.csv"),
    ("FastAPI Exception", "Service endpoint returned HTTP_500_INTERNAL_SERVER_ERROR with pydantic_core.ValidationError in api_worker.json"),
    ("React Build Crash", "Dashboard bundle crashed in frontend/src/pages/QueuePage.tsx with TypeError cannot read properties"),
]


def load_jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def l2_norm(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    n = np.linalg.norm(a, axis=1, keepdims=True)
    return a / np.where(n > 1e-8, n, 1.0)


def main() -> int:
    t0 = time.perf_counter()
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load datasets (strictly read-only on locked_test_v3_6dept.jsonl!)
    in_train = load_jsonl(ROOT / "data" / "train_v3_6dept_real.jsonl")
    in_test = load_jsonl(ROOT / "data" / "locked_test_v3_6dept.jsonl")
    ood_all = load_jsonl(ROOT / "data" / "ood_negative_corpus.jsonl")
    ood_train = [r for r in ood_all if r.get("split") == "ood_train"]
    ood_test = [r for r in ood_all if r.get("split") == "ood_locked_test"]

    hp_all = load_jsonl(ROOT / "data" / "ood_hard_positives.jsonl")
    hp_train = [r for r in hp_all if r.get("split") == "train"]
    hp_eval = [r for r in hp_all if r.get("split") == "eval"]

    hn_all = load_jsonl(ROOT / "data" / "ood_hard_negatives.jsonl")
    hn_train = [r for r in hn_all if r.get("split") == "train"]
    hn_eval = [r for r in hn_all if r.get("split") == "eval"]

    print(
        f"Loaded pools: in_tr={len(in_train)} (+{len(hp_train)} hp_tr), in_te={len(in_test)}, "
        f"ood_tr={len(ood_train)} (+{len(hn_train)} hn_tr), ood_te={len(ood_test)}, "
        f"hp_ev={len(hp_eval)}, hn_ev={len(hn_eval)}",
        flush=True,
    )

    meta = json.loads((MODELS_DIR / "model_meta.json").read_text(encoding="utf-8"))
    dense_scale = float(meta.get("dense_scale", 1.70))
    sparse_scale = float(meta.get("sparse_scale", 0.65))
    uses_dense_only = bool(meta.get("uses_dense_only", False))
    depts = list(meta["departments"])
    dept_to_i = {d: i for i, d in enumerate(depts)}

    dept_clf = joblib.load(MODELS_DIR / "dept_clf.joblib")
    tfidf_union = joblib.load(MODELS_DIR / "tfidf_union.joblib")
    dept_centroids = np.asarray(np.load(MODELS_DIR / "dept_centroids.npy"), dtype=np.float32)
    subclusters = joblib.load(MODELS_DIR / "subclusters.joblib")
    sub_centroids = np.vstack([subclusters[d]["centroids"] for d in depts]).astype(np.float32)

    embedder = MiniLMEmbedder()

    def prep_rows(rows: list[dict[str, Any]]) -> tuple[list[str], np.ndarray, np.ndarray]:
        norm_texts: list[str] = []
        wi_arr = np.zeros((len(rows),), dtype=np.float32)
        ps_arr = np.zeros((len(rows),), dtype=np.float32)
        for i, r in enumerate(rows):
            s = str(r.get("subject") or "")
            b = str(r.get("body") or r.get("text") or "")
            if not s and r.get("text"):
                b = str(r["text"])
            nm = normalize_for_ml(s, b)
            nt = nm["normalized_text"] or b or s
            norm_texts.append(nt)
            wi_arr[i] = float(nm["work_intent_score"])
            ps_arr[i] = float(compute_promo_spam_score(nt))
        return norm_texts, wi_arr, ps_arr

    print("Normalizing & embedding all contrastive pools (offline CPU MiniLM)...", flush=True)
    pos_tr_rows = in_train + hp_train
    neg_tr_rows = ood_train + hn_train

    t_pos_tr, wi_pos_tr, ps_pos_tr = prep_rows(pos_tr_rows)
    t_neg_tr, wi_neg_tr, ps_neg_tr = prep_rows(neg_tr_rows)
    t_in_te, wi_in_te, ps_in_te = prep_rows(in_test)
    t_ood_te, wi_ood_te, ps_ood_te = prep_rows(ood_test)
    t_hp_ev, wi_hp_ev, ps_hp_ev = prep_rows(hp_eval)
    t_hn_ev, wi_hn_ev, ps_hn_ev = prep_rows(hn_eval)

    # Also embed raw in_test to compute untouched benchmark Macro F1
    raw_in_te_texts = [str(r["text"]) for r in in_test]
    e_raw_in_te = l2_norm(embedder.encode(raw_in_te_texts))

    e_pos_tr = l2_norm(embedder.encode(t_pos_tr))
    e_neg_tr = l2_norm(embedder.encode(t_neg_tr))
    e_in_te = l2_norm(embedder.encode(t_in_te))
    e_ood_te = l2_norm(embedder.encode(t_ood_te))
    e_hp_ev = l2_norm(embedder.encode(t_hp_ev))
    e_hn_ev = l2_norm(embedder.encode(t_hn_ev))

    # Mahalanobis stats strictly on pure real in_train (first len(in_train) rows)
    e_real_tr = e_pos_tr[: len(in_train)]
    y_real_tr = np.array([dept_to_i[r["department"]] for r in in_train], dtype=np.int64)
    class_means = np.zeros((len(depts), e_real_tr.shape[1]), dtype=np.float32)
    class_vars = np.zeros((len(depts), e_real_tr.shape[1]), dtype=np.float32)
    for ci in range(len(depts)):
        E_c = e_real_tr[y_real_tr == ci]
        class_means[ci] = np.mean(E_c, axis=0)
        class_vars[ci] = np.var(E_c, axis=0) + 1e-3

    def dept_probs_for(texts: list[str], emb_u: np.ndarray) -> np.ndarray:
        if uses_dense_only:
            pr = dept_clf.predict_proba(emb_u)
        else:
            sp = tfidf_union.transform(texts)
            xf = hstack([csr_matrix(emb_u * dense_scale), sp * sparse_scale]).tocsr()
            pr = dept_clf.predict_proba(xf)
        return (pr / np.maximum(pr.sum(axis=1, keepdims=True), 1e-12)).astype(np.float32)

    p_pos_tr = dept_probs_for(t_pos_tr, e_pos_tr)
    p_neg_tr = dept_probs_for(t_neg_tr, e_neg_tr)
    p_in_te = dept_probs_for(t_in_te, e_in_te)
    p_ood_te = dept_probs_for(t_ood_te, e_ood_te)
    p_hp_ev = dept_probs_for(t_hp_ev, e_hp_ev)
    p_hn_ev = dept_probs_for(t_hn_ev, e_hn_ev)

    # Verify frozen 6-dept classifier benchmark on untouched locked_test_v3_6dept.jsonl
    p_raw_te = dept_probs_for(raw_in_te_texts, e_raw_in_te)
    y_true_te = np.array([dept_to_i[r["department"]] for r in in_test], dtype=np.int64)
    y_pred_te = np.argmax(p_raw_te, axis=1)
    macro_f1 = float(f1_score(y_true_te, y_pred_te, average="macro"))
    per_dept_f1_arr = f1_score(y_true_te, y_pred_te, average=None, labels=list(range(len(depts))))
    per_dept_f1 = {d: round(float(per_dept_f1_arr[i]), 4) for i, d in enumerate(depts)}

    # Build 9-block (392-d) OOD feature matrices
    X_pos_tr, raw_pos_tr = build_ood_features(e_pos_tr, p_pos_tr, dept_centroids, sub_centroids, class_means, class_vars, wi_pos_tr, ps_pos_tr, include_intent_promo=True)
    X_neg_tr, _ = build_ood_features(e_neg_tr, p_neg_tr, dept_centroids, sub_centroids, class_means, class_vars, wi_neg_tr, ps_neg_tr, include_intent_promo=True)
    X_in_te, raw_in_te = build_ood_features(e_in_te, p_in_te, dept_centroids, sub_centroids, class_means, class_vars, wi_in_te, ps_in_te, include_intent_promo=True)
    X_ood_te, raw_ood_te = build_ood_features(e_ood_te, p_ood_te, dept_centroids, sub_centroids, class_means, class_vars, wi_ood_te, ps_ood_te, include_intent_promo=True)
    X_hp_ev, raw_hp_ev = build_ood_features(e_hp_ev, p_hp_ev, dept_centroids, sub_centroids, class_means, class_vars, wi_hp_ev, ps_hp_ev, include_intent_promo=True)
    X_hn_ev, raw_hn_ev = build_ood_features(e_hn_ev, p_hn_ev, dept_centroids, sub_centroids, class_means, class_vars, wi_hn_ev, ps_hn_ev, include_intent_promo=True)

    # Upweight contrastive hard examples slightly so classifier learns the razor boundary!
    w_pos = np.concatenate([np.ones(len(in_train)), np.full(len(hp_train), 3.0)])
    w_neg = np.concatenate([np.ones(len(ood_train)), np.full(len(hn_train), 3.0)])
    X_tr = np.vstack([X_pos_tr, X_neg_tr])
    y_tr = np.concatenate([np.ones(len(X_pos_tr), dtype=np.int64), np.zeros(len(X_neg_tr), dtype=np.int64)])
    sw_tr = np.concatenate([w_pos, w_neg])

    ood_clf = CalibratedClassifierCV(
        LogisticRegression(C=2.5, max_iter=1500, class_weight="balanced", random_state=SEED),
        cv=5,
        method="sigmoid",
    )
    ood_clf.fit(X_tr, y_tr, sample_weight=sw_tr)

    # Score full + spam-guarded clause max-pooling across evaluation slices
    def eval_with_clauses(texts: list[str], wi_a: np.ndarray, ps_a: np.ndarray, pr_full: np.ndarray, raw_d: dict[str, np.ndarray]) -> np.ndarray:
        eff = pr_full.copy()
        for i, txt in enumerate(texts):
            if float(ps_a[i]) >= 0.45:
                eff[i] = min(float(eff[i]), 0.25)
                continue
            cls_list = [c for c in split_clauses(txt) if len(c.split()) >= 4]
            if not cls_list:
                continue
            ce = l2_norm(embedder.encode(cls_list))
            cp = dept_probs_for(cls_list, ce)
            c_wi = np.array([normalize_for_ml("", c)["work_intent_score"] for c in cls_list], dtype=np.float32)
            c_ps = np.array([compute_promo_spam_score(c) for c in cls_list], dtype=np.float32)
            X_c, _ = build_ood_features(ce, cp, dept_centroids, sub_centroids, class_means, class_vars, c_wi, c_ps, include_intent_promo=True)
            c_probs = ood_clf.predict_proba(X_c)[:, 1]
            # Only non-spam clauses may lift effective_in_domain_prob
            valid_c = [float(c_probs[j]) for j in range(len(cls_list)) if float(c_ps[j]) < 0.45]
            if valid_c:
                eff[i] = max(float(eff[i]), max(valid_c))
        return eff

    pr_in_te = eval_with_clauses(t_in_te, wi_in_te, ps_in_te, ood_clf.predict_proba(X_in_te)[:, 1], raw_in_te)
    pr_ood_te = eval_with_clauses(t_ood_te, wi_ood_te, ps_ood_te, ood_clf.predict_proba(X_ood_te)[:, 1], raw_ood_te)
    pr_hp_ev = eval_with_clauses(t_hp_ev, wi_hp_ev, ps_hp_ev, ood_clf.predict_proba(X_hp_ev)[:, 1], raw_hp_ev)
    pr_hn_ev = eval_with_clauses(t_hn_ev, wi_hn_ev, ps_hn_ev, ood_clf.predict_proba(X_hn_ev)[:, 1], raw_hn_ev)

    y_eval = np.concatenate([np.ones(len(pr_in_te), dtype=np.int64), np.zeros(len(pr_ood_te), dtype=np.int64)])
    s_eval = np.concatenate([pr_in_te, pr_ood_te])
    auroc = float(roc_auc_score(y_eval, s_eval))
    auprc = float(average_precision_score(y_eval, s_eval))

    # Calibrated 3-zone thresholds
    subcluster_floor = round(float(np.quantile(raw_pos_tr["max_subcluster_sim"], 0.008)), 4)
    tau_high = 0.50
    tau_low = 0.22

    def zone_for(eff_p: float, sub_s: float, top1: float, wi: float, ps: float) -> str:
        if ps >= 0.45:
            return "ZONE_3_QUARANTINED"
        if eff_p >= tau_high and not (eff_p < 0.60 and sub_s < subcluster_floor and top1 < 0.78 and wi < 0.35):
            return "ZONE_1_IN_DOMAIN"
        if tau_low <= eff_p and ps < 0.35 and (wi > 0.0 or sub_s >= 0.34):
            return "ZONE_2_GRAY_REVIEW"
        return "ZONE_3_QUARANTINED"

    # Compute 5-slice metrics
    in_pass_mask = [zone_for(float(pr_in_te[i]), float(raw_in_te["max_subcluster_sim"][i]), float(raw_in_te["top1_prob"][i]), float(wi_in_te[i]), float(ps_in_te[i])) != "ZONE_3_QUARANTINED" for i in range(len(in_test))]
    ood_rej_mask = [zone_for(float(pr_ood_te[i]), float(raw_ood_te["max_subcluster_sim"][i]), float(raw_ood_te["top1_prob"][i]), float(wi_ood_te[i]), float(ps_ood_te[i])) == "ZONE_3_QUARANTINED" for i in range(len(ood_test))]
    hp_pass_mask = [zone_for(float(pr_hp_ev[i]), float(raw_hp_ev["max_subcluster_sim"][i]), float(raw_hp_ev["top1_prob"][i]), float(wi_hp_ev[i]), float(ps_hp_ev[i])) != "ZONE_3_QUARANTINED" for i in range(len(hp_eval))]

    promo_idx = [i for i, r in enumerate(hn_eval) if r["category"] == "promo_spam_ent"]
    pers_idx = [i for i, r in enumerate(hn_eval) if r["category"] == "personal_no_ask"]
    hn_rej_all = [zone_for(float(pr_hn_ev[i]), float(raw_hn_ev["max_subcluster_sim"][i]), float(raw_hn_ev["top1_prob"][i]), float(wi_hn_ev[i]), float(ps_hn_ev[i])) == "ZONE_3_QUARANTINED" for i in range(len(hn_eval))]
    promo_rej_rate = float(np.mean([hn_rej_all[i] for i in promo_idx])) if promo_idx else 1.0
    pers_rej_rate = float(np.mean([hn_rej_all[i] for i in pers_idx])) if pers_idx else 1.0

    # Slice 5: Technical stack-trace & error-log anti-false-gibberish check
    tech_pass = 0
    for ts_subj, ts_body in TECH_LOG_SLICE:
        qc = inspect_input_quality(ts_subj, ts_body)
        if not qc["is_junk"]:
            tech_pass += 1
    tech_pass_rate = tech_pass / len(TECH_LOG_SLICE)

    # Save artifact
    artifact = {
        "version": "v3.6.1_contrastive_3zone",
        "clf": ood_clf,
        "threshold": tau_high,
        "threshold_high": tau_high,
        "threshold_low": tau_low,
        "subcluster_floor": subcluster_floor,
        "include_intent_promo": True,
        "dept_centroids": dept_centroids,
        "subcluster_centroids": sub_centroids,
        "class_means": class_means,
        "class_vars": class_vars,
    }
    joblib.dump(artifact, MODELS_DIR / "ood_gate.joblib")

    in_pass_rate = float(np.mean(in_pass_mask))
    ood_rej_rate = float(np.mean(ood_rej_mask))
    hp_pass_rate = float(np.mean(hp_pass_mask))

    per_cat: dict[str, dict[str, Any]] = {}
    cat_tot: Counter[str] = Counter()
    cat_rej: Counter[str] = Counter()
    for r, rej in zip(ood_test, ood_rej_mask):
        cat_tot[r["category"]] += 1
        if rej:
            cat_rej[r["category"]] += 1
    for cat in sorted(cat_tot.keys()):
        per_cat[cat] = {"total": cat_tot[cat], "rejected": cat_rej[cat], "rejection_rate": round(cat_rej[cat] / max(1, cat_tot[cat]), 4)}

    ood_report = {
        "version": "v3.6.1_contrastive_3zone",
        "ood_train_samples": len(neg_tr_rows),
        "ood_locked_test_samples": len(ood_test),
        "in_domain_train_samples": len(pos_tr_rows),
        "in_domain_locked_test_samples": len(in_test),
        "hard_positives_total": len(hp_all),
        "hard_negatives_total": len(hn_all),
        "calibrated_threshold_tau": tau_high,
        "threshold_high": tau_high,
        "threshold_low": tau_low,
        "subcluster_sim_floor": subcluster_floor,
        "ood_auroc": round(auroc, 4),
        "ood_auprc": round(auprc, 4),
        "ood_rejection_rate": round(ood_rej_rate, 4),
        "in_domain_pass_through_rate": round(in_pass_rate, 4),
        "false_quarantine_rate": round(1.0 - in_pass_rate, 4),
        "per_category_ood_rejection": per_cat,
        "train_wall_seconds": round(time.perf_counter() - t0, 2),
        "gate_pass": {
            "auroc_ge_0.96": auroc >= 0.96,
            "ood_rejection_ge_0.95": ood_rej_rate >= 0.95,
            "in_domain_pass_ge_0.975": in_pass_rate >= 0.975,
        },
    }
    (EVAL_DIR / "ood_evaluation.json").write_text(json.dumps(ood_report, indent=2), encoding="utf-8")

    stress_bench = {
        "version": "v3.6.1_stress_benchmark",
        "thresholds": {"tau_low": tau_low, "tau_high": tau_high, "subcluster_floor": subcluster_floor},
        "slice_1_real_locked_test": {
            "count": len(in_test),
            "in_domain_pass_through": round(in_pass_rate, 4),
            "macro_f1": round(macro_f1, 4),
            "per_dept_f1": per_dept_f1,
            "pass": (in_pass_rate >= 0.975) and (macro_f1 >= 0.90) and all(v >= 0.85 for v in per_dept_f1.values()),
        },
        "slice_2_ood_locked_test": {
            "count": len(ood_test),
            "auroc": round(auroc, 4),
            "auprc": round(auprc, 4),
            "ood_rejection_rate": round(ood_rej_rate, 4),
            "pass": (auroc >= 0.96) and (ood_rej_rate >= 0.95),
        },
        "slice_3_promo_spam_hard_neg": {
            "promo_count": len(promo_idx),
            "promo_rejection_rate": round(promo_rej_rate, 4),
            "personal_no_ask_count": len(pers_idx),
            "personal_no_ask_rejection_rate": round(pers_rej_rate, 4),
            "pass": (promo_rej_rate >= 0.95) and (pers_rej_rate >= 0.90),
        },
        "slice_4_contrastive_hard_pos": {
            "count": len(hp_eval),
            "pass_through_rate": round(hp_pass_rate, 4),
            "passed": int(sum(hp_pass_mask)),
            "pass": hp_pass_rate >= 0.95,
        },
        "slice_5_tech_stack_traces": {
            "count": len(TECH_LOG_SLICE),
            "not_gibberish_count": tech_pass,
            "pass_rate": round(tech_pass_rate, 4),
            "pass": tech_pass_rate == 1.0,
        },
    }
    stress_bench["all_5_slices_pass"] = all(stress_bench[k]["pass"] for k in stress_bench if k.startswith("slice_"))
    (EVAL_DIR / "v361_stress_benchmark.json").write_text(json.dumps(stress_bench, indent=2), encoding="utf-8")

    print("\n" + "=" * 76)
    print("V3.6.1 GATE 1 — 5-SLICE BIDIRECTIONAL CONTRASTIVE OOD BENCHMARK")
    print("=" * 76)
    for k in sorted(k for k in stress_bench if k.startswith("slice_")):
        print(f"  [{('PASS' if stress_bench[k]['pass'] else 'FAIL')}] {k}: {stress_bench[k]}")
    print(f"\nALL 5 SLICES PASS: {stress_bench['all_5_slices_pass']}")
    print("=" * 76)
    return 0 if stress_bench["all_5_slices_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
