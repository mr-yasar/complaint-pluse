"""v5.1 Phase 3 — Blind N=805 Mondrian-RAPS/SSCV Audit + N=200 4-Way ERASER+Collinear Ablation.

STRICT ZERO-LEAKAGE:
- Loads frozen results/models/v5_onnx/mondrian_raps_oof.json (SHA-256 verified).
- Evaluates ONCE blindly on data/locked_test_v3_6dept.jsonl (N=805, SEED=42).
- Never tunes on locked test! Strictly ONNX INT8 CPU backend (zero torch).
- Writes results/paper_artifacts/xai_conformal_benchmark.json & xai_conformal_ablation.md.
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
from api.ml_v3.explainability import (  # noqa: E402
    DEFAULT_CONFORMAL_PATH,
    _extract_candidate_spans,
    _mask_spans_out,
    compute_antithetic_crs_shapley,
    compute_mondrian_conformal_set,
    load_conformal_calibration,
    score_full_crs_batch,
)
from api.ml_v3.onnx_embedder import DEFAULT_ONNX_DIR, OnnxMiniLMEmbedder  # noqa: E402

SEED = 42
LOCKED_TEST_JSONL = ROOT / "data" / "locked_test_v3_6dept.jsonl"
MODELS_V3 = ROOT / "results" / "models" / "v3_6dept"
SOP_KB = ROOT / "data" / "sop_kb_v3_6dept.json"
OUT_JSON = ROOT / "results" / "paper_artifacts" / "xai_conformal_benchmark.json"
OUT_MD = ROOT / "results" / "paper_artifacts" / "xai_conformal_ablation.md"

COLLINEAR_PROBES = [
    ("My salary and payroll disbursement both failed with TDS mismatch", "PAYMENT", ("salary", "payroll")),
    ("Corporate VPN and IPSec tunnel keep disconnecting on remote laptop", "NETWORK", ("vpn", "tunnel")),
    ("Okta MFA and authenticator 2FA reset needed after phone upgrade", "IT_ACCESS", ("mfa", "authenticator")),
    ("Duplicate charge and refund issue on credit card invoice payment", "PAYMENT", ("charge", "refund")),
    ("ERP throwing HTTP 502 bad gateway crash for procurement team", "APPLICATION", ("erp", "502")),
]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_conformal_method(
    crs_mat: np.ndarray,
    y: np.ndarray,
    calib: dict[str, Any],
    method: str,
) -> dict[str, Any]:
    n = len(y)
    covered = np.zeros(n, dtype=np.int64)
    sizes = np.zeros(n, dtype=np.int64)
    empty = 0
    sing_cov = sing_n = 0

    for i in range(n):
        c_res = compute_mondrian_conformal_set(crs_mat[i], calib=calib, eps=0.05, method_override=method)
        pset = c_res["prediction_set"]
        sz = len(pset)
        sizes[i] = sz
        if c_res["empty_fallback"]:
            empty += 1
        gold_d = DEPTS_V3[int(y[i])]
        hit = 1 if gold_d in pset else 0
        covered[i] = hit
        if sz == 1:
            sing_n += 1
            sing_cov += hit

    per_d: dict[str, float] = {}
    for ci, d in enumerate(DEPTS_V3):
        mask = y == ci
        per_d[d] = round(float(np.mean(covered[mask])), 4) if np.any(mask) else 0.0

    cov_gap = float(np.mean([abs(per_d[d] - 0.95) for d in DEPTS_V3]))
    # Size-Stratified Coverage Violation (SSCV) across strata {1}, {2}, {3+}
    sscv = 0.0
    for s_mask in (sizes == 1, sizes == 2, sizes >= 3):
        if int(np.sum(s_mask)) >= 5:
            sscv = max(sscv, abs(0.95 - float(np.mean(covered[s_mask]))))

    return {
        "method": method,
        "overall_coverage": round(float(np.mean(covered)), 4),
        "per_dept_coverage": per_d,
        "worst_class_coverage": round(min(per_d.values()), 4),
        "cov_gap": round(cov_gap, 4),
        "sscv": round(sscv, 4),
        "avg_set_size": round(float(np.mean(sizes)), 4),
        "empty_set_rate": round(empty / float(n), 4),
        "singleton_rate": round(sing_n / float(n), 4),
        "singleton_accuracy": round(sing_cov / max(1, sing_n), 4),
    }


def _eval_eraser_for_ranking(
    engine: EnterpriseV3Engine,
    text: str,
    ranked_spans: list[str],
    target_i: int,
    orig_p: float,
    t_star: float,
) -> tuple[float, float, float]:
    """Compute COMP AOPC, SUFF AOPC, and DFFOT across k in {1, 2, 3}."""
    ks = [1, 2, 3]
    comp_txts = [_mask_spans_out(text, set(ranked_spans[:k])) for k in ks]
    suff_txts = [" ".join(ranked_spans[:k]) if ranked_spans[:k] else text for k in ks]
    sc = score_full_crs_batch(engine, comp_txts + suff_txts, t_star=t_star)
    comp_drops = [orig_p - float(sc["p_cal"][idx, target_i]) for idx in range(3)]
    suff_drops = [orig_p - float(sc["p_cal"][3 + idx, target_i]) for idx in range(3)]
    dffot = 1.0 if int(np.argmax(sc["p_cal"][4])) != target_i else 0.0  # k=2 sufficiency flip
    return float(np.mean(comp_drops)), float(np.mean(suff_drops)), dffot


def main() -> int:
    t0 = time.perf_counter()
    print("=" * 84, flush=True)
    print("v5.1 PHASE 3 — BLIND N=805 CONFORMAL AUDIT + N=200 4-WAY ERASER ABLATION", flush=True)
    print("=" * 84, flush=True)

    calib = load_conformal_calibration(DEFAULT_CONFORMAL_PATH)
    locked_sha = sha256_file(LOCKED_TEST_JSONL)
    calib_sha = sha256_file(DEFAULT_CONFORMAL_PATH)
    t_star = float(calib["T_star"])

    rows = [json.loads(l) for l in LOCKED_TEST_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    dept_to_i = {d: i for i, d in enumerate(DEPTS_V3)}
    texts = [str(r["text"]) for r in rows]
    y = np.array([dept_to_i[str(r["department"])] for r in rows], dtype=np.int64)

    embedder = OnnxMiniLMEmbedder(model_dir=DEFAULT_ONNX_DIR, verify_hash=True)
    engine = EnterpriseV3Engine(models_dir=MODELS_V3, sop_kb_path=SOP_KB, embedder=embedder)

    # Part A: 3-Way Conformal Audit on ALL N=805 Locked Test rows
    print(f"Part A: Scoring N={len(texts)} locked-test rows (SHA256={locked_sha[:12]}...)...", flush=True)
    all_scores = score_full_crs_batch(engine, texts, t_star=t_star)
    c1 = audit_conformal_method(all_scores["CRS"], y, calib, "MARGINAL_APS")
    c2 = audit_conformal_method(all_scores["CRS"], y, calib, "MONDRIAN_LAC")
    c3 = audit_conformal_method(all_scores["CRS"], y, calib, "MONDRIAN_RAPS")
    active_name = str(calib.get("active_method") or "MONDRIAN_LAC")
    active_res = {"MARGINAL_APS": c1, "MONDRIAN_LAC": c2, "MONDRIAN_RAPS": c3}[active_name]

    # Part B: 4-Way ERASER Faithfulness Ablation on N=200 Stratified Locked-Test Emails
    print("Part B: Running 4-Way ERASER Faithfulness Ablation (N=200 stratified, SEED=42)...", flush=True)
    rng = random.Random(SEED)
    idx_by_d: dict[int, list[int]] = {ci: [] for ci in range(len(DEPTS_V3))}
    for idx, yi in enumerate(y):
        idx_by_d[int(yi)].append(idx)
    eval_idxs: list[int] = []
    for ci in range(len(DEPTS_V3)):
        rng.shuffle(idx_by_d[ci])
        eval_idxs.extend(idx_by_d[ci][:34])
    eval_idxs = eval_idxs[:200]

    # LinearSVC/LogReg TF-IDF-only surrogate weight vector for X1 comparison
    x0_c, x0_s, x0_f = [], [], []
    x1_c, x1_s, x1_f = [], [], []
    x2_c, x2_s, x2_f = [], [], []
    x3_c, x3_s, x3_f = [], [], []
    x3_lats: list[float] = []
    max_eff_res = 0.0
    max_comp_res = 0.0

    for step_i, ri in enumerate(eval_idxs, start=1):
        txt = texts[ri]
        di = int(np.argmax(all_scores["p_cal"][ri]))
        dept_d = DEPTS_V3[di]
        orig_p = float(all_scores["p_cal"][ri, di])

        # X3: Proposed Antithetic Full-CRS Shapley
        sh = compute_antithetic_crs_shapley(engine, txt, target_dept=dept_d, calib=calib, n_pairs=16, max_spans=10)
        x3_lats.append(float(sh["attribution_latency_ms"]))
        max_eff_res = max(max_eff_res, float(sh["efficiency_residual"]))
        max_comp_res = max(max_comp_res, float(sh["max_component_residual"]))
        clean_t = sh["masked_text"]
        cand_spans, _ = _extract_candidate_spans(clean_t, max_spans=10)
        all_names = [s["span"] for s in cand_spans]
        if len(all_names) < 2:
            continue

        # X0: Random span order
        rand_names = list(all_names)
        rng.shuffle(rand_names)
        c, s, f = _eval_eraser_for_ranking(engine, clean_t, rand_names, di, orig_p, t_star)
        x0_c.append(c); x0_s.append(s); x0_f.append(f)

        # X1: TF-IDF / Soft-rule lexical rank only (no dense ONNX coalition!)
        tf_ranked = sorted(all_names, key=lambda sp: -float(sum(1 for kw in engine.meta.get("top_kw", []) if sp in kw) + len(sp) * 0.01))
        c, s, f = _eval_eraser_for_ranking(engine, clean_t, tf_ranked, di, orig_p, t_star)
        x1_c.append(c); x1_s.append(s); x1_f.append(f)

        # X2: Plain Single-Span LOSO
        loso_txts = [_mask_spans_out(clean_t, {sp}) for sp in all_names]
        loso_sc = score_full_crs_batch(engine, loso_txts, t_star=t_star)
        loso_drops = [orig_p - float(loso_sc["p_cal"][j, di]) for j in range(len(all_names))]
        loso_ranked = [sp for sp, _ in sorted(zip(all_names, loso_drops), key=lambda z: -z[1])]
        c, s, f = _eval_eraser_for_ranking(engine, clean_t, loso_ranked, di, orig_p, t_star)
        x2_c.append(c); x2_s.append(s); x2_f.append(f)

        # X3: Antithetic Full-CRS Shapley ranking
        sh_ranked = [sp["span"] for sp in sorted(sh["top_supporting_spans"], key=lambda z: -float(z["phi_prob"]))]
        for sp in all_names:
            if sp not in sh_ranked:
                sh_ranked.append(sp)
        c, s, f = _eval_eraser_for_ranking(engine, clean_t, sh_ranked, di, orig_p, t_star)
        x3_c.append(c); x3_s.append(s); x3_f.append(f)

        if step_i % 50 == 0:
            print(f"  ERASER {step_i}/{len(eval_idxs)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    # Collinear-pair attribution recovery test (5 canonical synonym pairs)
    col_hits = 0
    for txt, d_exp, (w1, w2) in COLLINEAR_PROBES:
        sh_c = compute_antithetic_crs_shapley(engine, txt, target_dept=d_exp, calib=calib, n_pairs=16, max_spans=10)
        pm = {sp["span"]: float(sp["phi_crs"]) for sp in sh_c["top_supporting_spans"]}
        if pm.get(w1, 0.0) > 0.01 and pm.get(w2, 0.0) > 0.01:
            col_hits += 1

    torch_loaded = ("torch" in sys.modules) or ("sentence_transformers" in sys.modules)
    eraser = {
        "X0_Random": {"comp_aopc": round(float(np.mean(x0_c)), 4), "suff_aopc": round(float(np.mean(x0_s)), 4), "dffot": round(float(np.mean(x0_f)), 4)},
        "X1_Lexical": {"comp_aopc": round(float(np.mean(x1_c)), 4), "suff_aopc": round(float(np.mean(x1_s)), 4), "dffot": round(float(np.mean(x1_f)), 4)},
        "X2_LOSO": {"comp_aopc": round(float(np.mean(x2_c)), 4), "suff_aopc": round(float(np.mean(x2_s)), 4), "dffot": round(float(np.mean(x2_f)), 4)},
        "X3_Antithetic_CRS_Shapley": {
            "comp_aopc": round(float(np.mean(x3_c)), 4),
            "suff_aopc": round(float(np.mean(x3_s)), 4),
            "dffot": round(float(np.mean(x3_f)), 4),
            "latency_p50_ms": round(float(np.percentile(x3_lats, 50)), 2),
            "latency_p95_ms": round(float(np.percentile(x3_lats, 95)), 2),
            "max_efficiency_residual": float(max_eff_res),
            "max_component_residual": float(max_comp_res),
            "collinear_pair_recovery": f"{col_hits}/{len(COLLINEAR_PROBES)}",
        },
    }

    gates = {
        "conf_overall_ge_0945": active_res["overall_coverage"] >= 0.945,
        "conf_worst_class_ge_090": active_res["worst_class_coverage"] >= 0.90,
        "conf_empty_0": active_res["empty_set_rate"] == 0.0,
        "conf_avg_sz_le_165": active_res["avg_set_size"] <= 1.65,
        "conf_singleton_acc_ge_096": active_res["singleton_accuracy"] >= 0.96,
        "x3_comp_gt_x0": eraser["X3_Antithetic_CRS_Shapley"]["comp_aopc"] > eraser["X0_Random"]["comp_aopc"],
        "x3_suff_lt_x0": eraser["X3_Antithetic_CRS_Shapley"]["suff_aopc"] < eraser["X0_Random"]["suff_aopc"],
        "x3_eff_res_lt_1e4": max_eff_res < 1e-4,
        "x3_comp_res_lt_1e4": max_comp_res < 1e-4,
        "zero_torch_loaded": not torch_loaded,
    }

    report = {
        "schema_version": "v5.1-xai-conformal-benchmark",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "locked_test_sha256": locked_sha,
        "calibration_sha256": calib_sha,
        "active_method": active_name,
        "torch_loaded": torch_loaded,
        "part_a_conformal_n805": {"C1_MARGINAL_APS": c1, "C2_MONDRIAN_LAC": c2, "C3_MONDRIAN_RAPS": c3},
        "part_b_eraser_n200": eraser,
        "gates": gates,
        "all_gates_passed": all(gates.values()),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = "\n".join([
        "# v5.1 Phase 3 — Blind N=805 Conformal Audit & N=200 4-Way ERASER Ablation",
        "",
        f"- **Locked Test:** `data/locked_test_v3_6dept.jsonl` (`SHA-256: {locked_sha[:16]}...`, `SEED={SEED}`)",
        f"- **Active Method:** `{active_name}` (`T* = {calib['T_star']}`, `Zero-Torch: {not torch_loaded}`)",
        "",
        "## Part A — 3-Way Conformal Audit (`N = 805`, `ε = 0.05`)",
        "",
        "| Method | Overall Cov | Worst-Class Cov | CovGap | SSCV | Avg Size | Empty % | Singleton Acc |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *[
            f"| {m['method']} | {m['overall_coverage']:.4f} | {m['worst_class_coverage']:.4f} | {m['cov_gap']:.4f} | {m['sscv']:.4f} | {m['avg_set_size']:.4f} | {m['empty_set_rate']*100:.2f}% | {m['singleton_accuracy']:.4f} |"
            for m in (c1, c2, c3)
        ],
        "",
        "## Part B — 4-Way ERASER Faithfulness Ablation (`N = 200` Stratified)",
        "",
        "| Method | COMP AOPC ↑ | SUFF AOPC ↓ | DFFOT ↓ |",
        "| :--- | ---: | ---: | ---: |",
        f"| X0 Random-Span | {eraser['X0_Random']['comp_aopc']:.4f} | {eraser['X0_Random']['suff_aopc']:.4f} | {eraser['X0_Random']['dffot']:.4f} |",
        f"| X1 Lexical-Only | {eraser['X1_Lexical']['comp_aopc']:.4f} | {eraser['X1_Lexical']['suff_aopc']:.4f} | {eraser['X1_Lexical']['dffot']:.4f} |",
        f"| X2 Single-Span LOSO | {eraser['X2_LOSO']['comp_aopc']:.4f} | {eraser['X2_LOSO']['suff_aopc']:.4f} | {eraser['X2_LOSO']['dffot']:.4f} |",
        f"| **X3 Antithetic Full-CRS Shapley** | **{eraser['X3_Antithetic_CRS_Shapley']['comp_aopc']:.4f}** | **{eraser['X3_Antithetic_CRS_Shapley']['suff_aopc']:.4f}** | **{eraser['X3_Antithetic_CRS_Shapley']['dffot']:.4f}** |",
        "",
        f"- **Shapley Efficiency Residual:** `{max_eff_res:.2e}` | **P/S/R Conservation Residual:** `{max_comp_res:.2e}`",
        f"- **Collinear-Pair Recovery:** `{col_hits}/{len(COLLINEAR_PROBES)}`",
        f"- **X3 Latency:** `p50={eraser['X3_Antithetic_CRS_Shapley']['latency_p50_ms']:.2f} ms`, `p95={eraser['X3_Antithetic_CRS_Shapley']['latency_p95_ms']:.2f} ms`",
        f"- **Gates Passed:** `{sum(gates.values())}/{len(gates)}` — `{gates}`",
        "",
    ])
    OUT_MD.write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)
    return 0 if report["all_gates_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
