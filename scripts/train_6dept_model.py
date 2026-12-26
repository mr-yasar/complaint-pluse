"""Train & evaluate the 6-department Hybrid ML Engine (v3_6dept) strictly under results/models/v3_6dept/.

Feature fusion:
  [L2-normalized all-MiniLM-L6-v2 (384d)] + [FeatureUnion(word (1,2) 8000, char_wb (3,5) 6000)]
Classifier:
  CalibratedClassifierCV(LogisticRegression(C=3.0, max_iter=1500, class_weight="balanced"), cv=5, method="sigmoid")
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import FeatureUnion

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.embedder import MiniLMEmbedder  # noqa: E402

DATA_MAIN = ROOT / "data" / "enterprise_6dept_v3.jsonl"
DATA_ADV = ROOT / "data" / "adversarial_eval_v3.jsonl"
OUT_DIR = ROOT / "results" / "models" / "v3_6dept"

DEPTS = ("IT_ACCESS", "NETWORK", "APPLICATION", "SECURITY", "PAYMENT", "NON_IT")
PRIORITIES = ("P1", "P2", "P3", "P4")
DEPT_TO_IDX = {d: i for i, d in enumerate(DEPTS)}
PRIO_TO_IDX = {p: i for i, p in enumerate(PRIORITIES)}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def l2_normalize(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-8, norms, 1.0)
    return arr / norms


def build_tfidf_union() -> FeatureUnion:
    return FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=8000,
                    sublinear_tf=True,
                    strip_accents="unicode",
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    max_features=6000,
                    sublinear_tf=True,
                ),
            ),
        ]
    )


def format_texts(rows: list[dict[str, Any]]) -> list[str]:
    return [f"{r['subject'].strip()}\n{r['body'].strip()}".strip() for r in rows]


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    main_rows = load_jsonl(DATA_MAIN)
    adv_rows = load_jsonl(DATA_ADV)
    print(f"Loaded {len(main_rows)} main samples and {len(adv_rows)} adversarial boundary samples.")

    texts_all = format_texts(main_rows)
    y_all = np.array([DEPT_TO_IDX[r["department"]] for r in main_rows], dtype=np.int64)
    p_all = np.array([PRIO_TO_IDX[r["priority"]] for r in main_rows], dtype=np.int64)

    adv_texts = format_texts(adv_rows)
    y_adv = np.array([DEPT_TO_IDX[r["department"]] for r in adv_rows], dtype=np.int64)

    print("Embedding with frozen offline CPU all-MiniLM-L6-v2...")
    embedder = MiniLMEmbedder()
    emb_all = l2_normalize(embedder.encode(texts_all))
    emb_adv = l2_normalize(embedder.encode(adv_texts))
    print(f"Embeddings ready: main={emb_all.shape}, adv={emb_adv.shape}")

    # 1. Held-out 80/20 stratified evaluation
    idx_all = np.arange(len(main_rows))
    idx_tr, idx_va = train_test_split(idx_all, test_size=0.20, random_state=42, stratify=y_all)

    tfidf_eval = build_tfidf_union()
    X_tr_tf = tfidf_eval.fit_transform([texts_all[i] for i in idx_tr])
    X_va_tf = tfidf_eval.transform([texts_all[i] for i in idx_va])
    X_tr = hstack([csr_matrix(emb_all[idx_tr]), X_tr_tf]).tocsr()
    X_va = hstack([csr_matrix(emb_all[idx_va]), X_va_tf]).tocsr()

    clf_eval = CalibratedClassifierCV(
        LogisticRegression(C=3.0, max_iter=1500, class_weight="balanced", random_state=42),
        cv=5,
        method="sigmoid",
    )
    clf_eval.fit(X_tr, y_all[idx_tr])
    va_pred = clf_eval.predict(X_va)

    heldout_macro_f1 = float(f1_score(y_all[idx_va], va_pred, average="macro"))
    heldout_acc = float(accuracy_score(y_all[idx_va], va_pred))
    per_dept_f1 = {
        DEPTS[i]: round(float(f1_score(y_all[idx_va] == i, va_pred == i)), 4)
        for i in range(len(DEPTS))
    }
    cm_holdout = confusion_matrix(y_all[idx_va], va_pred, labels=list(range(len(DEPTS)))).tolist()

    # 2. 5-Fold Stratified Cross-Validation on full 2,400 dataset
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_f1s: list[float] = []
    for tr_i, va_i in skf.split(emb_all, y_all):
        tf_cv = build_tfidf_union()
        X_cv_tr = hstack([csr_matrix(emb_all[tr_i]), tf_cv.fit_transform([texts_all[k] for k in tr_i])]).tocsr()
        X_cv_va = hstack([csr_matrix(emb_all[va_i]), tf_cv.transform([texts_all[k] for k in va_i])]).tocsr()
        m_cv = LogisticRegression(C=3.0, max_iter=1500, class_weight="balanced", random_state=42)
        m_cv.fit(X_cv_tr, y_all[tr_i])
        cv_f1s.append(float(f1_score(y_all[va_i], m_cv.predict(X_cv_va), average="macro")))

    # 3. Fit final production v3_6dept artifacts on full 2,400 corpus
    tfidf_full = build_tfidf_union()
    X_full_tf = tfidf_full.fit_transform(texts_all)
    X_full = hstack([csr_matrix(emb_all), X_full_tf]).tocsr()

    dept_clf = CalibratedClassifierCV(
        LogisticRegression(C=3.0, max_iter=1500, class_weight="balanced", random_state=42),
        cv=5,
        method="sigmoid",
    )
    dept_clf.fit(X_full, y_all)

    # L2-normalized department centroids (6 x 384)
    centroids = np.zeros((len(DEPTS), emb_all.shape[1]), dtype=np.float32)
    for i in range(len(DEPTS)):
        c = np.mean(emb_all[y_all == i], axis=0)
        n = float(np.linalg.norm(c))
        centroids[i] = (c / n) if n > 1e-8 else c

    # Calibrated priority classifier (P1..P4)
    priority_clf = CalibratedClassifierCV(
        LogisticRegression(C=2.5, max_iter=1500, class_weight="balanced", random_state=42),
        cv=5,
        method="sigmoid",
    )
    priority_clf.fit(X_full, p_all)

    # 4. Evaluate on 60 cross-boundary adversarial emails
    X_adv_tf = tfidf_full.transform(adv_texts)
    X_adv = hstack([csr_matrix(emb_adv), X_adv_tf]).tocsr()
    adv_proba = dept_clf.predict_proba(X_adv)
    adv_pred = np.argmax(adv_proba, axis=1)
    adv_acc = float(accuracy_score(y_adv, adv_pred))
    adv_macro_f1 = float(f1_score(y_adv, adv_pred, average="macro"))
    cm_adv = confusion_matrix(y_adv, adv_pred, labels=list(range(len(DEPTS)))).tolist()
    adv_errors = []
    for i, (yt, yp) in enumerate(zip(y_adv, adv_pred)):
        if yt != yp:
            adv_errors.append(
                {
                    "id": adv_rows[i]["id"],
                    "subject": adv_rows[i]["subject"],
                    "expected": DEPTS[int(yt)],
                    "predicted": DEPTS[int(yp)],
                    "confidence": round(float(adv_proba[i, yp]), 4),
                }
            )

    # 5. Save artifacts strictly under results/models/v3_6dept/
    joblib.dump(dept_clf, OUT_DIR / "dept_clf.joblib")
    joblib.dump(tfidf_full, OUT_DIR / "tfidf_union.joblib")
    np.save(OUT_DIR / "dept_centroids.npy", centroids)
    joblib.dump(priority_clf, OUT_DIR / "priority_clf.joblib")

    report = {
        "model_version": "v3_6dept",
        "departments": list(DEPTS),
        "priorities": list(PRIORITIES),
        "train_samples": len(main_rows),
        "adversarial_samples": len(adv_rows),
        "embedding_dim": int(emb_all.shape[1]),
        "tfidf_features": int(X_full_tf.shape[1]),
        "heldout_accuracy": round(heldout_acc, 4),
        "heldout_macro_f1": round(heldout_macro_f1, 4),
        "per_dept_f1_heldout": per_dept_f1,
        "confusion_matrix_heldout": cm_holdout,
        "cv_5fold_macro_f1_mean": round(float(np.mean(cv_f1s)), 4),
        "cv_5fold_macro_f1_std": round(float(np.std(cv_f1s)), 4),
        "cv_5fold_scores": [round(x, 4) for x in cv_f1s],
        "adversarial_accuracy": round(adv_acc, 4),
        "adversarial_macro_f1": round(adv_macro_f1, 4),
        "confusion_matrix_adversarial": cm_adv,
        "adversarial_errors": adv_errors,
        "train_wall_seconds": round(time.perf_counter() - t0, 2),
        "targets_met": {
            "heldout_macro_f1_ge_0.96": heldout_macro_f1 >= 0.96,
            "payment_f1_ge_0.96": per_dept_f1["PAYMENT"] >= 0.96,
            "non_it_f1_ge_0.96": per_dept_f1["NON_IT"] >= 0.96,
            "adversarial_acc_ge_0.93": adv_acc >= 0.93,
        },
        "classification_report_heldout": classification_report(
            y_all[idx_va], va_pred, target_names=list(DEPTS), output_dict=True
        ),
    }

    (OUT_DIR / "evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n" + "=" * 72)
    print("v3_6dept TRAINING & EVALUATION SUMMARY")
    print("=" * 72)
    print(f"Held-out Macro F1:      {heldout_macro_f1:.4f}  (target >= 0.96)")
    print(f"5-Fold CV Macro F1:     {np.mean(cv_f1s):.4f} +/- {np.std(cv_f1s):.4f}")
    print(f"Per-Dept F1 (held-out): {per_dept_f1}")
    print(f"Adversarial 60 Acc:     {adv_acc:.4f}  ({len(adv_rows)-len(adv_errors)}/{len(adv_rows)}, target >= 0.93)")
    print(f"6x6 Adversarial Confusion Matrix (rows=true, cols=pred {list(DEPTS)}):")
    for d, row in zip(DEPTS, cm_adv):
        print(f"  {d:12s} {row}")
    if adv_errors:
        print("Adversarial misses:")
        for e in adv_errors:
            print(f"  - {e['id']}: {e['expected']} -> {e['predicted']} ({e['confidence']}) | {e['subject']}")
    print(f"Targets met: {report['targets_met']}")
    print(f"Saved artifacts to: {OUT_DIR}")
    print("=" * 72)

    return 0 if all(report["targets_met"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
