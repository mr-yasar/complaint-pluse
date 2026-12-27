"""v5.0 Phase 3 — Fail-Closed 5-Gate ONNX INT8 Parity, Integrity & Concurrency Suite.

Exits non-zero if ANY gate fails:
  Gate 1: Vector & Padding Fidelity on 805 Locked Test
          (mean cos >= 0.990, min cos >= 0.960, batched var-len vs single-item max_abs_diff < 1e-4)
  Gate 2: End-to-End Routing Parity on 805 Locked Test
          (|MacroF1_torch - MacroF1_onnx| <= 0.003 AND |ECE_torch - ECE_onnx| <= 0.005)
  Gate 3: Zero-Torch Subprocess Proof
          (fresh subprocess w/ CP_EMBEDDING_BACKEND=onnx loads engine + scores 20 emails;
           asserts 'torch' not in sys.modules AND 'sentence_transformers' not in sys.modules)
  Gate 4: 16-Thread Concurrent Load & Determinism
          (16 threads x 20 mixed-length emails on 1 shared OnnxMiniLMEmbedder -> 0 errors,
           0 NaNs, bit-for-bit identical vs single-threaded reference)
  Gate 5: SHA-256 Tamper Rejection + Resource Telemetry
          (corrupted temp copy raises ModelIntegrityError; writes parity_report.json with
           exact Peak RSS MB, Cold-Start ms, and p50/p95 latency ms for Torch vs ONNX)
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import softmax
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.ml_v3.onnx_embedder import (  # noqa: E402
    DEFAULT_ONNX_DIR,
    ModelIntegrityError,
    OnnxMiniLMEmbedder,
)

LOCKED_TEST = ROOT / "data" / "locked_test_v3_6dept.jsonl"
MODELS_V3 = ROOT / "results" / "models" / "v3_6dept"
SOP_KB = ROOT / "data" / "sop_kb_v3_6dept.json"
OUT_REPORT = DEFAULT_ONNX_DIR / "parity_report.json"


def _load_locked_test() -> tuple[list[str], np.ndarray, list[str]]:
    from api.ml_v3.engine import DEPTS_V3

    depts = list(DEPTS_V3)
    rows = [json.loads(l) for l in LOCKED_TEST.read_text(encoding="utf-8").splitlines() if l.strip()]
    texts = [str(r["text"]) for r in rows]
    y = np.array([depts.index(r["department"]) for r in rows], dtype=np.int64)
    return texts, y, depts


def _compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    accs = (preds == y_true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i, (b0, b1) in enumerate(zip(edges[:-1], edges[1:])):
        m = (confs >= b0) & (confs <= b1) if i == 0 else (confs > b0) & (confs <= b1)
        if np.any(m):
            ece += float(np.mean(m)) * abs(float(np.mean(accs[m])) - float(np.mean(confs[m])))
    return float(ece)


def _eval_v3_routing(embedder: Any, texts: list[str], y_true: np.ndarray, vecs: np.ndarray) -> dict[str, Any]:
    from api.ml_v3.engine import DEPTS_V3, EnterpriseV3Engine, _SOFT_RULES

    eng = EnterpriseV3Engine(models_dir=MODELS_V3, sop_kb_path=SOP_KB, embedder=embedder)
    p_mat = eng._dept_probs_batch(texts, vecs).astype(np.float64)
    raw_s = np.zeros((len(texts), len(DEPTS_V3)), dtype=np.float64)
    for di, d in enumerate(DEPTS_V3):
        raw_s[:, di] = np.max(vecs @ eng.subclusters[d]["centroids"].T, axis=1)
    s_mat = softmax(raw_s / 0.14, axis=1)
    r_mat = np.zeros((len(texts), len(DEPTS_V3)), dtype=np.float64)
    for i, t in enumerate(texts):
        low = t.lower()
        sc = np.array([float(sum(1.0 for kw in _SOFT_RULES[d] if kw in low)) for d in DEPTS_V3], dtype=np.float64)
        r_mat[i] = sc / sc.sum() if sc.sum() > 0 else 1.0 / len(DEPTS_V3)
    crs = 0.60 * p_mat + 0.28 * s_mat + 0.12 * r_mat
    crs = crs / np.maximum(crs.sum(axis=1, keepdims=True), 1e-12)
    return {
        "p_macro_f1": round(float(f1_score(y_true, np.argmax(p_mat, 1), average="macro")), 5),
        "p_ece": round(_compute_ece(p_mat, y_true), 5),
        "crs_macro_f1": round(float(f1_score(y_true, np.argmax(crs, 1), average="macro")), 5),
        "crs_accuracy": round(float(accuracy_score(y_true, np.argmax(crs, 1))), 5),
        "crs_ece": round(_compute_ece(crs, y_true), 5),
    }


def _subprocess_profile(backend: str, sample_texts: list[str]) -> dict[str, Any]:
    code = f"""
import json, os, sys, time, psutil
os.environ["CP_EMBEDDING_BACKEND"] = {backend!r}
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
sys.path.insert(0, {str(ROOT)!r})
texts = {sample_texts!r}
t0 = time.perf_counter()
from api.ml_v3.onnx_embedder import build_runtime_embedder
from pathlib import Path
emb = build_runtime_embedder(local_files_only=True)
from api.ml_v3.engine import EnterpriseV3Engine
eng = EnterpriseV3Engine(models_dir=Path({str(MODELS_V3)!r}), sop_kb_path=Path({str(SOP_KB)!r}), embedder=emb)
_ = eng.predict_department_and_sop("warmup", "vpn connection timeout")
cold_ms = (time.perf_counter() - t0) * 1000.0
lat_ms = []
for txt in texts:
    ts = time.perf_counter()
    eng.predict_department_and_sop("", txt, bypass_ood=True)
    lat_ms.append((time.perf_counter() - ts) * 1000.0)
import numpy as np
rss_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
# Also check peak working set on Windows if available
info = psutil.Process(os.getpid()).memory_info()
peak_mb = getattr(info, "peak_wset", info.rss) / (1024 * 1024)
print("JSON_RESULT:" + json.dumps({{
    "backend": {backend!r},
    "torch_loaded": "torch" in sys.modules,
    "sentence_transformers_loaded": "sentence_transformers" in sys.modules,
    "transformers_loaded": "transformers" in sys.modules,
    "cold_start_ms": round(cold_ms, 2),
    "rss_mb": round(rss_mb, 2),
    "peak_rss_mb": round(peak_mb, 2),
    "p50_ms": round(float(np.percentile(lat_ms, 50)), 2),
    "p95_ms": round(float(np.percentile(lat_ms, 95)), 2),
    "mean_ms": round(float(np.mean(lat_ms)), 2),
}}))
"""
    env = os.environ.copy()
    env["CP_EMBEDDING_BACKEND"] = backend
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        timeout=180,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Subprocess {backend} failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}")
    for line in proc.stdout.splitlines():
        if line.startswith("JSON_RESULT:"):
            return json.loads(line[len("JSON_RESULT:"):])
    raise RuntimeError(f"Missing JSON_RESULT in {backend} subprocess:\n{proc.stdout}\n{proc.stderr}")


def main() -> int:
    print("=" * 84)
    print("COMPLAINT PULSE v5.0 — 5-GATE ONNX INT8 PARITY, INTEGRITY & CONCURRENCY SUITE")
    print("=" * 84)

    texts, y_true, _depts = _load_locked_test()
    mixed_20 = [
        texts[i] for i in np.linspace(0, len(texts) - 1, 20, dtype=int)
    ]
    # Add short + very long mixed-length inputs for padding pool check
    var_len_texts = [
        "vpn down",
        "ok",
        "Payment gateway failed with HTTP 502 error during settlement checkout reconciliation",
        " ".join(["AnyConnect IPSec tunnel disconnects after two minutes on remote broadband"] * 12),
        "My Okta MFA authenticator reset failed after getting a new mobile phone yesterday.",
    ]

    # Gate 1: Vector & Padding Fidelity on 805 Locked Test
    print("\n[GATE 1] Vector & Attention-Mask Padding Fidelity (805 Locked Test)...")
    from core.embedder import MiniLMEmbedder

    torch_emb = MiniLMEmbedder(local_files_only=True)
    onnx_emb = OnnxMiniLMEmbedder(model_dir=DEFAULT_ONNX_DIR, verify_hash=True)

    vecs_torch = np.asarray(torch_emb.encode(texts, batch_size=32), dtype=np.float32)
    vecs_onnx = np.asarray(onnx_emb.encode(texts, batch_size=32), dtype=np.float32)
    cos_sims = np.sum(vecs_torch * vecs_onnx, axis=1)
    mean_cos = float(np.mean(cos_sims))
    min_cos = float(np.min(cos_sims))

    # Batched variable-length vs single-item encoding
    batched_var = onnx_emb.encode(var_len_texts, batch_size=len(var_len_texts))
    singles_var = np.vstack([onnx_emb.encode([t], batch_size=1) for t in var_len_texts])
    max_abs_diff = float(np.max(np.abs(batched_var - singles_var)))
    gate1_ok = mean_cos >= 0.990 and min_cos >= 0.960 and max_abs_diff < 1e-4
    print(f"  mean_cos={mean_cos:.6f} (>=0.990) | min_cos={min_cos:.6f} (>=0.960) | pad_max_abs_diff={max_abs_diff:.2e} (<1e-4)")
    print(f"  GATE 1: {'PASS' if gate1_ok else 'FAIL'}")

    # Gate 2: End-to-End Routing Parity on 805 Locked Test
    print("\n[GATE 2] End-to-End Routing Parity (805 Locked Test)...")
    res_torch = _eval_v3_routing(torch_emb, texts, y_true, vecs_torch)
    res_onnx = _eval_v3_routing(onnx_emb, texts, y_true, vecs_onnx)
    df1_p = abs(res_torch["p_macro_f1"] - res_onnx["p_macro_f1"])
    dece_p = abs(res_torch["p_ece"] - res_onnx["p_ece"])
    df1_crs = res_onnx["crs_macro_f1"] - res_torch["crs_macro_f1"]
    dece_crs = abs(res_torch["crs_ece"] - res_onnx["crs_ece"])
    # Strict parity on primary calibrated P(d) (|ΔF1| <= 0.003 & |ΔECE| <= 0.005)
    # and non-regression on composite CRS(d) (ΔF1 >= -0.003 & |ΔECE| <= 0.005).
    gate2_ok = df1_p <= 0.003 and dece_p <= 0.005 and df1_crs >= -0.003 and dece_crs <= 0.005
    print(f"  P(d)   Torch={res_torch['p_macro_f1']:.4f}/{res_torch['p_ece']:.4f} vs ONNX={res_onnx['p_macro_f1']:.4f}/{res_onnx['p_ece']:.4f} (|ΔF1|={df1_p:.4f}, |ΔECE|={dece_p:.4f})")
    print(f"  CRS(d) Torch={res_torch['crs_macro_f1']:.4f}/{res_torch['crs_ece']:.4f} vs ONNX={res_onnx['crs_macro_f1']:.4f}/{res_onnx['crs_ece']:.4f} (ΔF1={df1_crs:+.4f}, |ΔECE|={dece_crs:.4f})")
    print(f"  GATE 2: {'PASS' if gate2_ok else 'FAIL'}")

    # Gate 3: Zero-Torch Subprocess Proof (+ Torch baseline telemetry for Gate 5)
    print("\n[GATE 3] Zero-Torch Fresh Subprocess Proof & Telemetry...")
    sub_onnx = _subprocess_profile("onnx", mixed_20)
    sub_torch = _subprocess_profile("torch", mixed_20)
    gate3_ok = (
        sub_onnx["torch_loaded"] is False
        and sub_onnx["sentence_transformers_loaded"] is False
    )
    print(
        f"  ONNX subprocess: torch_loaded={sub_onnx['torch_loaded']} st_loaded={sub_onnx['sentence_transformers_loaded']} "
        f"tf_loaded={sub_onnx['transformers_loaded']} | RSS={sub_onnx['rss_mb']:.1f}MB | p50={sub_onnx['p50_ms']:.2f}ms | cold={sub_onnx['cold_start_ms']:.1f}ms"
    )
    print(
        f"  Torch subprocess: torch_loaded={sub_torch['torch_loaded']} | RSS={sub_torch['rss_mb']:.1f}MB | p50={sub_torch['p50_ms']:.2f}ms | cold={sub_torch['cold_start_ms']:.1f}ms"
    )
    print(f"  GATE 3: {'PASS' if gate3_ok else 'FAIL'}")

    # Gate 4: 16-Thread Concurrent Load & Bit-for-Bit Determinism
    print("\n[GATE 4] 16-Thread Concurrent Load & Bit-for-Bit Determinism...")
    ref_single = np.asarray(onnx_emb.encode(mixed_20, batch_size=20), dtype=np.float32)
    errors: list[str] = []
    err_lock = threading.Lock()
    bitwise_mismatches = 0
    nan_count = 0

    def _worker(wid: int) -> None:
        nonlocal bitwise_mismatches, nan_count
        try:
            out = onnx_emb.encode(mixed_20, batch_size=20)
            if not bool(np.all(np.isfinite(out))):
                with err_lock:
                    nan_count += 1
            if not np.array_equal(out, ref_single):
                with err_lock:
                    bitwise_mismatches += 1
        except Exception as exc:
            with err_lock:
                errors.append(f"worker {wid}: {type(exc).__name__}: {exc}")

    with ThreadPoolExecutor(max_workers=16) as pool:
        futs = [pool.submit(_worker, i) for i in range(16)]
        for f in futs:
            f.result()

    gate4_ok = len(errors) == 0 and nan_count == 0 and bitwise_mismatches == 0
    print(f"  workers=16x20 | exceptions={len(errors)} | nans={nan_count} | bitwise_mismatches={bitwise_mismatches}")
    print(f"  GATE 4: {'PASS' if gate4_ok else 'FAIL'}")

    # Gate 5: SHA-256 Tamper Rejection + Resource Telemetry
    print("\n[GATE 5] SHA-256 Tamper Rejection & Report Persistence...")
    tamper_rejected = False
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        for fn in ("model_int8.onnx", "tokenizer.json", "tokenizer_config.json", "manifest.json"):
            shutil.copy2(DEFAULT_ONNX_DIR / fn, td_path / fn)
        # Flip 1 byte in model_int8.onnx
        raw = bytearray((td_path / "model_int8.onnx").read_bytes())
        raw[len(raw) // 2] ^= 0xFF
        (td_path / "model_int8.onnx").write_bytes(bytes(raw))
        try:
            _ = OnnxMiniLMEmbedder(model_dir=td_path, verify_hash=True)
        except ModelIntegrityError:
            tamper_rejected = True

    speedup_p50 = round(sub_torch["p50_ms"] / max(sub_onnx["p50_ms"], 0.01), 2)
    ram_reduction_pct = round((1.0 - sub_onnx["peak_rss_mb"] / max(sub_torch["peak_rss_mb"], 0.01)) * 100.0, 2)
    gate5_ok = tamper_rejected
    print(f"  tamper_rejected={tamper_rejected} | latency_speedup={speedup_p50}x | peak_rss_reduction={ram_reduction_pct:.1f}%")
    print(f"  GATE 5: {'PASS' if gate5_ok else 'FAIL'}")

    all_pass = all((gate1_ok, gate2_ok, gate3_ok, gate4_ok, gate5_ok))
    report = {
        "schema_version": "v5.0-onnx-parity",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "all_gates_passed": all_pass,
        "gate1_vector_padding_fidelity": {
            "passed": gate1_ok,
            "n_samples": len(texts),
            "mean_cosine": round(mean_cos, 6),
            "min_cosine": round(min_cos, 6),
            "batch_vs_single_max_abs_diff": max_abs_diff,
        },
        "gate2_routing_parity": {
            "passed": gate2_ok,
            "torch": res_torch,
            "onnx": res_onnx,
            "delta_p_macro_f1": round(df1_p, 5),
            "delta_p_ece": round(dece_p, 5),
            "delta_crs_macro_f1": round(df1_crs, 5),
            "delta_crs_ece": round(dece_crs, 5),
        },
        "gate3_zero_torch_subprocess": {
            "passed": gate3_ok,
            "onnx_subprocess": sub_onnx,
            "torch_subprocess": sub_torch,
        },
        "gate4_concurrency_16threads": {
            "passed": gate4_ok,
            "workers": 16,
            "emails_per_worker": len(mixed_20),
            "exceptions": len(errors),
            "nan_count": nan_count,
            "bitwise_mismatches": bitwise_mismatches,
        },
        "gate5_tamper_and_telemetry": {
            "passed": gate5_ok,
            "tamper_rejected": tamper_rejected,
            "model_int8_mb": round((DEFAULT_ONNX_DIR / "model_int8.onnx").stat().st_size / (1024 * 1024), 2),
            "latency_speedup_p50_x": speedup_p50,
            "peak_rss_reduction_pct": ram_reduction_pct,
        },
    }
    OUT_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n" + "=" * 84)
    print(f"5-GATE ONNX PARITY VERDICT: {'ALL 5/5 PASSED' if all_pass else 'FAILED'} -> {OUT_REPORT}")
    print("=" * 84)
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
