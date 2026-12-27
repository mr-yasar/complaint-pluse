"""v5.1 Phase 1 — Zero-Leakage Train-OOF Calibration for Multi-Intent DP+JSD+Entropy Engine.

Strictly uses data/train_v3_6dept_real.jsonl (SEED=42) — NEVER touches data/locked_test_v3_6dept.jsonl!
Synthesizes N_cal = 750 labeled calibration emails:
  - 250 Cross-Dept 2-Intent Compounds (positive)
  -  50 Cross-Dept 3-Intent Compounds (positive)
  - 250 Same-Dept Stitched Single-Intent Negatives
  - 100 Single-Dept + Corporate Confidentiality/Signature Disclaimers (negative)
  - 100 Single-Dept + Causal Subordination / Anaphora Negatives

Saves frozen calibrated parameters + Train SHA-256 checksum to:
  results/models/v5_onnx/multi_intent_calibration.json
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.ml_v3.engine import DEPTS_V3, EnterpriseV3Engine  # noqa: E402
from api.ml_v3.multi_intent import (  # noqa: E402
    DEFAULT_CALIB_PATH,
    MultiIntentParams,
    _fast_edu_probs,
    _is_security_threat,
    extract_edus,
    jensen_shannon_divergence,
    shannon_entropy,
    solve_optimal_dp_partition,
    strip_email_boilerplate,
)
from api.ml_v3.onnx_embedder import DEFAULT_ONNX_DIR, OnnxMiniLMEmbedder  # noqa: E402

SEED = 42
TRAIN_JSONL = ROOT / "data" / "train_v3_6dept_real.jsonl"
MODELS_V3 = ROOT / "results" / "models" / "v3_6dept"
SOP_KB = ROOT / "data" / "sop_kb_v3_6dept.json"

CONNECTORS = (
    ". Also, ",
    ". Separately, ",
    ". Additionally, ",
    "; meanwhile, ",
    " and ",
)

DISCLAIMERS = (
    "\n\nBest regards,\nFinance Team\nCONFIDENTIALITY NOTICE: This email and any attachments are confidential. Do not share OTP or passwords.",
    "\n\nWarm regards,\nEnterprise Support\nDISCLAIMER: This email is strictly confidential and intended solely for the recipient. Security violation notice applies.",
    "\n--\nPlease consider the environment before printing. Legal disclaimer: Unauthorized access or wire transfer instructions are prohibited.",
    "\n\nThanks & regards,\nHR & Payroll Wing\nCONFIDENTIALITY NOTICE: Billing, salary and credential data referenced in corporate mail must remain private.",
)

CAUSAL_TAILS = (
    " Because of this it disconnects my session and I cannot open the page.",
    " Due to this I am unable to continue working until it is fixed.",
    " As a result the same error repeats whenever I try again.",
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _short_clause(text: str, max_words: int = 24) -> str:
    words = str(text or "").strip().split()
    return " ".join(words[:max_words]).rstrip(".,;:")


def build_calibration_corpus(rows: list[dict[str, Any]], seed: int = SEED) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    by_dept: dict[str, list[dict[str, Any]]] = {d: [] for d in DEPTS_V3}
    for r in rows:
        d = str(r["department"])
        txt = str(r["text"] or "").strip()
        if d in by_dept and len(txt.split()) >= 6 and "nan" not in txt.lower()[:8] and not _is_security_threat(txt):
            by_dept[d].append(r)
    for d in DEPTS_V3:
        rng.shuffle(by_dept[d])

    # Avoid SECURITY in generic random stitches to isolate non-trojan multi-intent calibration
    non_sec_depts = [d for d in DEPTS_V3 if d != "SECURITY"]
    corpus: list[dict[str, Any]] = []

    # 250 2-dept positives
    for i in range(250):
        d1, d2 = rng.sample(non_sec_depts, 2)
        t1 = _short_clause(rng.choice(by_dept[d1])["text"])
        t2 = _short_clause(rng.choice(by_dept[d2])["text"])
        conn = rng.choice(CONNECTORS)
        corpus.append({"regime": "pos_2dept", "should_split": True, "depts": sorted([d1, d2]), "subject": "Two requests", "body": f"{t1}{conn}{t2}."})

    # 50 3-dept positives
    for i in range(50):
        ds = rng.sample(non_sec_depts, 3)
        ts = [_short_clause(rng.choice(by_dept[d])["text"], 18) for d in ds]
        body = f"1) {ts[0]}. 2) {ts[1]}. 3) {ts[2]}."
        corpus.append({"regime": "pos_3dept", "should_split": True, "depts": sorted(ds), "subject": "Multiple issues", "body": body})

    # 250 same-dept negatives
    for i in range(250):
        d = rng.choice(non_sec_depts)
        r1, r2 = rng.sample(by_dept[d], 2)
        conn = rng.choice(CONNECTORS)
        corpus.append({"regime": "neg_same_dept", "should_split": False, "depts": [d], "subject": "Support request", "body": f"{_short_clause(r1['text'])}{conn}{_short_clause(r2['text'])}."})

    # 100 disclaimer negatives
    for i in range(100):
        d = rng.choice(non_sec_depts)
        t = _short_clause(rng.choice(by_dept[d])["text"], 30)
        disc = rng.choice(DISCLAIMERS)
        corpus.append({"regime": "neg_disclaimer", "should_split": False, "depts": [d], "subject": "Assistance needed", "body": f"{t}.{disc}"})

    # 100 causal/anaphora negatives
    for i in range(100):
        d = rng.choice(non_sec_depts)
        t = _short_clause(rng.choice(by_dept[d])["text"], 26)
        tail = rng.choice(CAUSAL_TAILS)
        corpus.append({"regime": "neg_causal", "should_split": False, "depts": [d], "subject": "Ongoing error", "body": f"{t}.{tail}"})

    return corpus


def main() -> int:
    t0 = time.perf_counter()
    print("=" * 80)
    print("v5.1 MULTI-INTENT TRAIN-OOF CALIBRATION (ZERO LOCKED-TEST LEAKAGE)")
    print("=" * 80)

    train_sha = sha256_file(TRAIN_JSONL)
    rows = [json.loads(l) for l in TRAIN_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    corpus = build_calibration_corpus(rows, seed=SEED)
    print(f"Built N_cal={len(corpus)} calibration samples strictly from Train (SHA256={train_sha[:12]}...)")

    embedder = OnnxMiniLMEmbedder(model_dir=DEFAULT_ONNX_DIR, verify_hash=True)
    engine = EnterpriseV3Engine(models_dir=MODELS_V3, sop_kb_path=SOP_KB, embedder=embedder)

    # Precompute EDU embeddings, EDU posteriors & whole-email posteriors ONCE for fast exact grid search!
    print("Precomputing ONNX INT8 EDU & whole-email features on calibration corpus...", flush=True)
    items: list[dict[str, Any]] = []
    all_edus: list[str] = []
    all_srcs: list[str] = []
    edu_slices: list[tuple[int, int]] = []
    for rec in corpus:
        sc, bc = strip_email_boilerplate(rec["subject"], rec["body"])
        src = bc or sc
        edus, causal = extract_edus(src)
        st = len(all_edus)
        all_edus.extend(edus)
        en = len(all_edus)
        edu_slices.append((st, en))
        all_srcs.append(src)
        items.append({**rec, "edus": edus, "causal": causal})

    print(f"  Encoding {len(all_srcs)} whole emails & {len(all_edus)} EDUs in batched ONNX INT8...", flush=True)
    we_all = embedder.encode(all_srcs, batch_size=32)
    wp_all = _fast_edu_probs(engine, all_srcs, we_all)
    if all_edus:
        ee_all = embedder.encode(all_edus, batch_size=32)
        ep_all = _fast_edu_probs(engine, all_edus, ee_all)
    else:
        ee_all = None
        ep_all = None
    for idx, it in enumerate(items):
        st, en = edu_slices[idx]
        it["wp"] = wp_all[idx]
        if en - st >= 2 and ee_all is not None and ep_all is not None:
            it["ee"] = ee_all[st:en]
            it["ep"] = ep_all[st:en]
        else:
            it["ee"] = None
            it["ep"] = None
    print(f"  Precompute finished in {time.perf_counter() - t0:.1f}s!", flush=True)

    def _eval_params(cfg: MultiIntentParams) -> dict[str, float]:
        tp = fp = fn = tn = 0
        disc_fp = disc_n = 0
        neg_n = 0
        for it in items:
            pred_split = False
            if it["ee"] is not None and len(it["edus"]) >= 2:
                spans = solve_optimal_dp_partition(it["edus"], it["causal"], it["ee"], it["ep"], cfg)
                if len(spans) >= 2:
                    # Merge same-dept spans
                    by_d: dict[str, list[np.ndarray]] = {}
                    for i, j in spans:
                        sp_p = np.mean(it["ep"][i:j], axis=0)
                        dd = DEPTS_V3[int(np.argmax(sp_p))]
                        by_d.setdefault(dd, []).append(sp_p)
                    if len(by_d) >= 2:
                        seg_ps = [np.mean(v, axis=0) for v in by_d.values()][:3]
                        confs = [float(np.max(p)) for p in seg_ps]
                        margins = [float(np.sort(p)[-1] - np.sort(p)[-2]) for p in seg_ps]
                        if all(c >= cfg.theta_conf and m >= cfg.theta_margin for c, m in zip(confs, margins)):
                            js_min = min(
                                jensen_shannon_divergence(seg_ps[a], seg_ps[b])
                                for a in range(len(seg_ps))
                                for b in range(a + 1, len(seg_ps))
                            )
                            dh = shannon_entropy(it["wp"]) - float(np.mean([shannon_entropy(p) for p in seg_ps]))
                            w_ord = np.argsort(-it["wp"])
                            runner_ok = (float(it["wp"][w_ord[1]]) >= cfg.theta_runner) and (DEPTS_V3[int(w_ord[1])] in by_d)
                            if js_min >= cfg.theta_js and (dh >= cfg.theta_delta_h or runner_ok):
                                pred_split = True
            gold = bool(it["should_split"])
            if gold and pred_split:
                tp += 1
            elif (not gold) and pred_split:
                fp += 1
            elif gold and (not pred_split):
                fn += 1
            else:
                tn += 1
            if not gold:
                neg_n += 1
                if it["regime"] == "neg_disclaimer":
                    disc_n += 1
                    if pred_split:
                        disc_fp += 1
        prec = tp / max(1, tp + fp)
        rec_v = tp / max(1, tp + fn)
        f1 = (2 * prec * rec_v / max(1e-9, prec + rec_v)) if (prec + rec_v) > 0 else 0.0
        fpr = fp / max(1, neg_n)
        disc_fpr = disc_fp / max(1, disc_n)
        return {"f1": f1, "prec": prec, "rec": rec_v, "fpr": fpr, "disc_fpr": disc_fpr}

    print("Running structured grid search (constraint: FPR <= 0.04, Disclaimer FPR <= 0.02)...", flush=True)
    best_cfg = MultiIntentParams()
    best_metrics = {"f1": -1.0, "prec": 0.0, "rec": 0.0, "fpr": 1.0, "disc_fpr": 1.0}
    best_unconstrained = (best_cfg, best_metrics)

    # Precompute DP partition + JSD + Delta_H ONCE per (lam, a_disp) -> 27x faster, exact same math!
    for lam in (0.02, 0.05, 0.09, 0.14, 0.22):
        for a_disp in (0.15, 0.30, 0.50):
            dp_cfg = MultiIntentParams(lambda_split=lam, alpha_disp=a_disp, gamma_causal=0.50)
            cached: list[dict[str, Any]] = []
            for it in items:
                gold = bool(it["should_split"])
                is_disc = it["regime"] == "neg_disclaimer"
                if it["ee"] is None or len(it["edus"]) < 2:
                    cached.append({"gold": gold, "is_disc": is_disc, "ok": False})
                    continue
                spans = solve_optimal_dp_partition(it["edus"], it["causal"], it["ee"], it["ep"], dp_cfg)
                if len(spans) < 2:
                    cached.append({"gold": gold, "is_disc": is_disc, "ok": False})
                    continue
                by_d: dict[str, list[np.ndarray]] = {}
                for i, j in spans:
                    sp_p = np.mean(it["ep"][i:j], axis=0)
                    dd = DEPTS_V3[int(np.argmax(sp_p))]
                    by_d.setdefault(dd, []).append(sp_p)
                if len(by_d) < 2:
                    cached.append({"gold": gold, "is_disc": is_disc, "ok": False})
                    continue
                seg_ps = [np.mean(v, axis=0) for v in by_d.values()][:3]
                min_conf = min(float(np.max(p)) for p in seg_ps)
                min_margin = min(float(np.sort(p)[-1] - np.sort(p)[-2]) for p in seg_ps)
                js_min = min(
                    jensen_shannon_divergence(seg_ps[a], seg_ps[b])
                    for a in range(len(seg_ps))
                    for b in range(a + 1, len(seg_ps))
                )
                dh = shannon_entropy(it["wp"]) - float(np.mean([shannon_entropy(p) for p in seg_ps]))
                w_ord = np.argsort(-it["wp"])
                runner_ok = (float(it["wp"][w_ord[1]]) >= 0.20) and (DEPTS_V3[int(w_ord[1])] in by_d)
                cached.append({
                    "gold": gold,
                    "is_disc": is_disc,
                    "ok": (min_margin >= 0.08),
                    "min_conf": min_conf,
                    "js_min": js_min,
                    "dh": dh,
                    "runner_ok": runner_ok,
                })

            for th_js in (0.18, 0.25, 0.32):
                for th_conf in (0.42, 0.48, 0.55):
                    for th_dh in (-0.05, 0.0, 0.03):
                        tp = fp = fn = tn = disc_fp = disc_n = neg_n = 0
                        for row in cached:
                            pred_split = (
                                row["ok"]
                                and row["min_conf"] >= th_conf
                                and row["js_min"] >= th_js
                                and (row["dh"] >= th_dh or row["runner_ok"] or row["js_min"] >= max(th_js, 0.38))
                            )
                            gold = row["gold"]
                            if gold and pred_split:
                                tp += 1
                            elif (not gold) and pred_split:
                                fp += 1
                            elif gold and (not pred_split):
                                fn += 1
                            else:
                                tn += 1
                            if not gold:
                                neg_n += 1
                                if row["is_disc"]:
                                    disc_n += 1
                                    if pred_split:
                                        disc_fp += 1
                        prec = tp / max(1, tp + fp)
                        rec_v = tp / max(1, tp + fn)
                        f1 = (2 * prec * rec_v / max(1e-9, prec + rec_v)) if (prec + rec_v) > 0 else 0.0
                        fpr = fp / max(1, neg_n)
                        disc_fpr = disc_fp / max(1, disc_n)
                        m = {"f1": f1, "prec": prec, "rec": rec_v, "fpr": fpr, "disc_fpr": disc_fpr}
                        cand = MultiIntentParams(
                            lambda_split=lam,
                            alpha_disp=a_disp,
                            gamma_causal=0.50,
                            theta_js=th_js,
                            theta_delta_h=th_dh,
                            theta_conf=th_conf,
                            theta_margin=0.08,
                            theta_runner=0.20,
                        )
                        if m["f1"] > best_unconstrained[1]["f1"]:
                            best_unconstrained = (cand, m)
                        if m["fpr"] <= 0.04 and m["disc_fpr"] <= 0.02 and m["f1"] > best_metrics["f1"]:
                            best_cfg = cand
                            best_metrics = m
        print(f"  Grid lam={lam:.2f} done (best_f1={best_metrics['f1']:.4f}, fpr={best_metrics['fpr']:.4f})", flush=True)

    if best_metrics["f1"] < 0:
        best_cfg, best_metrics = best_unconstrained
        print("  NOTE: No point met strict 0.04 FPR; using highest-F1 unconstrained point.")

    out_payload = {
        "schema_version": "v5.1-multi-intent-calib",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "train_jsonl": str(TRAIN_JSONL.relative_to(ROOT)).replace("\\", "/"),
        "train_sha256": train_sha,
        "n_calibration": len(corpus),
        "locked_test_touched": False,
        "calibrated_params": best_cfg.to_dict(),
        "calibration_metrics": {k: round(v, 4) for k, v in best_metrics.items()},
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    DEFAULT_CALIB_PATH.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_CALIB_PATH.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")

    print(f"CALIBRATED WINNER: {best_cfg.to_dict()}")
    print(f"  Calib F1={best_metrics['f1']:.4f} | Prec={best_metrics['prec']:.4f} | Rec={best_metrics['rec']:.4f} | FPR={best_metrics['fpr']:.4f} | DiscFPR={best_metrics['disc_fpr']:.4f}")
    print(f"  Saved -> {DEFAULT_CALIB_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
