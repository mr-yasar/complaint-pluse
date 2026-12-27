"""v5.0 Phase 3 — Export & Dual-Variant INT8 Quantize sentence-transformers/all-MiniLM-L6-v2.

Produces a slim, SHA-256-verified ONNX runtime bundle under results/models/v5_onnx/:
  - model_int8.onnx      (best-fidelity QInt8 variant: MatMul-only vs full dynamic)
  - tokenizer.json       (Rust-backed HuggingFace tokenizers fast file)
  - tokenizer_config.json
  - manifest.json        (SHA-256 checksums, opset=17, max_seq_length=256, calibration stats)

Removes the bulky intermediate model_fp32.onnx after calibration unless --keep-fp32 is passed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from sentence_transformers import SentenceTransformer
from tokenizers import Tokenizer

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results" / "models" / "v5_onnx"
TRAIN_JSONL = ROOT / "data" / "train_v3_6dept_real.jsonl"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MAX_SEQ_LEN = 256
OPSET = 17


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class _MeanPoolExportWrapper(torch.nn.Module):
    """Exports pure transformer last_hidden_state (attention-mask pooling runs in NumPy)."""

    def __init__(self, transformer_module: torch.nn.Module) -> None:
        super().__init__()
        self.auto_model = transformer_module

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor,
    ) -> torch.Tensor:
        out = self.auto_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        return out.last_hidden_state


def _onnx_encode(
    session: ort.InferenceSession,
    tokenizer: Tokenizer,
    texts: list[str],
    batch_size: int = 32,
) -> np.ndarray:
    input_names = {i.name for i in session.get_inputs()}
    outputs: list[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        enc = tokenizer.encode_batch(batch)
        input_ids = np.array([e.ids for e in enc], dtype=np.int64)
        attn_mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        type_ids = np.array([e.type_ids for e in enc], dtype=np.int64)
        feed: dict[str, np.ndarray] = {
            "input_ids": input_ids,
            "attention_mask": attn_mask,
        }
        if "token_type_ids" in input_names:
            feed["token_type_ids"] = type_ids
        lhs = session.run(None, feed)[0]  # (B, L, 384)
        mask_f = attn_mask[..., None].astype(np.float32)
        pooled = np.sum(lhs * mask_f, axis=1) / np.clip(np.sum(mask_f, axis=1), 1e-9, None)
        norms = np.clip(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12, None)
        outputs.append((pooled / norms).astype(np.float32))
    return np.vstack(outputs) if outputs else np.zeros((0, 384), dtype=np.float32)


def _load_calib_texts(n_samples: int = 200) -> list[str]:
    rows = []
    with TRAIN_JSONL.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    rng = np.random.default_rng(42)
    idx = rng.choice(len(rows), size=min(n_samples, len(rows)), replace=False)
    return [str(rows[int(i)]["text"]) for i in idx]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep-fp32", action="store_true", help="Keep intermediate model_fp32.onnx on disk")
    parser.add_argument("--calib-samples", type=int, default=200)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fp32_path = OUT_DIR / "model_fp32.onnx"
    int8_path = OUT_DIR / "model_int8.onnx"
    tok_json_path = OUT_DIR / "tokenizer.json"
    tok_cfg_path = OUT_DIR / "tokenizer_config.json"

    print(f"[1/4] Loading {MODEL_NAME} (offline CPU)...")
    try:
        st_model = SentenceTransformer(MODEL_NAME, device="cpu", local_files_only=True)
    except OSError:
        st_model = SentenceTransformer(MODEL_NAME, device="cpu", local_files_only=False)
    st_model.eval()
    st_model.max_seq_length = MAX_SEQ_LEN
    hf_tok = st_model.tokenizer
    auto_model = st_model[0].auto_model
    auto_model.eval()

    # Export Rust fast tokenizer JSON + config
    print("[2/4] Exporting Rust-backed tokenizer.json & tokenizer_config.json...")
    hf_tok.save_pretrained(str(OUT_DIR))
    if not tok_json_path.is_file():
        raise RuntimeError(f"Expected fast tokenizer file missing: {tok_json_path}")

    # Load and configure tokenizers.Tokenizer identically to export verification
    tok = Tokenizer.from_file(str(tok_json_path))
    tok.enable_truncation(max_length=MAX_SEQ_LEN)
    tok.enable_padding(pad_id=0, pad_token="[PAD]")

    # Export FP32 ONNX (opset 17, dynamic batch & sequence length)
    print(f"[3/4] Exporting FP32 ONNX (opset={OPSET}, dynamic batch/seq) -> {fp32_path.name}...")
    wrapper = _MeanPoolExportWrapper(auto_model).eval()
    dummy = hf_tok(
        ["Hello corporate VPN timeout", "Salary payment failed twice today"],
        padding=True,
        truncation=True,
        max_length=MAX_SEQ_LEN,
        return_tensors="pt",
    )
    torch.onnx.export(
        wrapper,
        (
            dummy["input_ids"],
            dummy["attention_mask"],
            dummy.get("token_type_ids", torch.zeros_like(dummy["input_ids"])),
        ),
        str(fp32_path),
        input_names=["input_ids", "attention_mask", "token_type_ids"],
        output_names=["last_hidden_state"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
            "token_type_ids": {0: "batch_size", 1: "sequence_length"},
            "last_hidden_state": {0: "batch_size", 1: "sequence_length"},
        },
        opset_version=OPSET,
        do_constant_folding=True,
        dynamo=False,
    )
    onnx.checker.check_model(str(fp32_path))
    fp32_mb = fp32_path.stat().st_size / (1024 * 1024)
    print(f"  FP32 ONNX verified OK ({fp32_mb:.2f} MB)")

    # Dual-variant dynamic INT8 quantization calibration on 200 Train samples
    calib_texts = _load_calib_texts(args.calib_samples)
    print(f"[4/4] Calibrating dual QInt8 variants on {len(calib_texts)} Train samples...")
    with torch.no_grad():
        ref_vecs = np.asarray(
            st_model.encode(calib_texts, batch_size=32, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False),
            dtype=np.float32,
        )

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = max(1, min(4, os.cpu_count() or 1))
    so.inter_op_num_threads = 1

    # Check FP32 ONNX baseline fidelity
    sess_fp32 = ort.InferenceSession(str(fp32_path), sess_options=so, providers=["CPUExecutionProvider"])
    fp32_vecs = _onnx_encode(sess_fp32, tok, calib_texts)
    fp32_cos = np.sum(ref_vecs * fp32_vecs, axis=1)
    print(f"  FP32 ONNX vs Torch: mean_cos={float(np.mean(fp32_cos)):.6f} min_cos={float(np.min(fp32_cos)):.6f}")
    del sess_fp32

    variant_results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as td:
        from onnxruntime.quantization.shape_inference import quant_pre_process

        prep_path = Path(td) / "model_prep.onnx"
        try:
            quant_pre_process(str(fp32_path), str(prep_path), skip_symbolic_shape=False)
            src_quant = prep_path
            print("  Applied quant_pre_process shape/graph optimization before INT8 calibration")
        except Exception as exc:
            print(f"  quant_pre_process skipped ({type(exc).__name__}); using verified FP32 ONNX")
            src_quant = fp32_path

        variants = [
            ("matmul_qint8_pc", ["MatMul"], QuantType.QInt8, True, False, Path(td) / "m1.onnx"),
            ("matmul_quint8_pc", ["MatMul"], QuantType.QUInt8, True, False, Path(td) / "m2.onnx"),
            ("full_qint8_pc_rr", None, QuantType.QInt8, True, True, Path(td) / "m3.onnx"),
            ("full_quint8_pc_rr", None, QuantType.QUInt8, True, True, Path(td) / "m4.onnx"),
            ("matmul_qint8_pc_rr", ["MatMul"], QuantType.QInt8, True, True, Path(td) / "m5.onnx"),
            ("matmul_quint8_pc_rr", ["MatMul"], QuantType.QUInt8, True, True, Path(td) / "m6.onnx"),
            ("full_qint8_pc", None, QuantType.QInt8, True, False, Path(td) / "m7.onnx"),
        ]
        # Also test selective quantization excluding final attention/output projection if needed
        best_score = -1.0
        best_entry: dict[str, Any] | None = None
        best_path: Path | None = None

        for vname, op_types, wt, pc, rr, vpath in variants:
            t0 = time.perf_counter()
            quantize_dynamic(
                model_input=str(src_quant),
                model_output=str(vpath),
                op_types_to_quantize=op_types,
                weight_type=wt,
                per_channel=pc,
                reduce_range=rr,
            )
            q_sec = time.perf_counter() - t0
            sess_v = ort.InferenceSession(str(vpath), sess_options=so, providers=["CPUExecutionProvider"])
            vecs_v = _onnx_encode(sess_v, tok, calib_texts)
            cos_v = np.sum(ref_vecs * vecs_v, axis=1)
            mean_c = float(np.mean(cos_v))
            min_c = float(np.min(cos_v))
            sz_mb = vpath.stat().st_size / (1024 * 1024)
            entry = {
                "variant": vname,
                "op_types_to_quantize": op_types if op_types is not None else "ALL_SUPPORTED",
                "quant_type": "QInt8" if wt == QuantType.QInt8 else "QUInt8",
                "per_channel": pc,
                "reduce_range": rr,
                "size_mb": round(sz_mb, 2),
                "quantize_seconds": round(q_sec, 2),
                "calib_mean_cosine": round(mean_c, 6),
                "calib_min_cosine": round(min_c, 6),
            }
            variant_results.append(entry)
            print(f"  {vname:22s}: size={sz_mb:5.2f} MB | mean_cos={mean_c:.6f} | min_cos={min_c:.6f}")
            # Prefer highest fidelity (with strong bonus for clearing Gate 1 mean>=0.990 & min>=0.960)
            bonus = 1.0 if (mean_c >= 0.990 and min_c >= 0.960) else 0.0
            score = bonus + mean_c + 0.1 * min_c - 0.0001 * sz_mb
            if score > best_score:
                best_score = score
                best_entry = entry
                best_path = vpath
            del sess_v

        assert best_path is not None and best_entry is not None
        # Also evaluate FP16-weight or selective last-layer exclusion fallback only if no QInt8 cleared 0.990
        if best_entry["calib_mean_cosine"] < 0.990 or best_entry["calib_min_cosine"] < 0.960:
            # Exclude layer.5 (final encoder layer) which amplifies pooling cosine drift on MiniLM-L6
            m_onnx = onnx.load(str(src_quant))
            l5_nodes = [n.name for n in m_onnx.graph.node if "layer.5" in n.name and n.name]
            vpath_sel = Path(td) / "m_sel_qint8_l04.onnx"
            t0 = time.perf_counter()
            quantize_dynamic(
                model_input=str(src_quant),
                model_output=str(vpath_sel),
                op_types_to_quantize=["MatMul"],
                weight_type=QuantType.QUInt8,
                per_channel=True,
                reduce_range=True,
                nodes_to_exclude=l5_nodes,
            )
            q_sec = time.perf_counter() - t0
            sess_v = ort.InferenceSession(str(vpath_sel), sess_options=so, providers=["CPUExecutionProvider"])
            vecs_v = _onnx_encode(sess_v, tok, calib_texts)
            cos_v = np.sum(ref_vecs * vecs_v, axis=1)
            mean_c = float(np.mean(cos_v))
            min_c = float(np.min(cos_v))
            sz_mb = vpath_sel.stat().st_size / (1024 * 1024)
            entry = {
                "variant": "selective_quint8_pc_rr_ex_l5",
                "op_types_to_quantize": ["MatMul"],
                "quant_type": "QUInt8",
                "per_channel": True,
                "reduce_range": True,
                "excluded_nodes": len(l5_nodes),
                "size_mb": round(sz_mb, 2),
                "quantize_seconds": round(q_sec, 2),
                "calib_mean_cosine": round(mean_c, 6),
                "calib_min_cosine": round(min_c, 6),
            }
            variant_results.append(entry)
            print(f"  {'sel_quint8_ex_l5':22s}: size={sz_mb:5.2f} MB | mean_cos={mean_c:.6f} | min_cos={min_c:.6f}")
            bonus = 1.0 if (mean_c >= 0.990 and min_c >= 0.960) else 0.0
            score = bonus + mean_c + 0.1 * min_c - 0.0001 * sz_mb
            if score > best_score:
                best_score = score
                best_entry = entry
                best_path = vpath_sel
            del sess_v

        int8_path.write_bytes(best_path.read_bytes())
        print(f"  SELECTED WINNER: {best_entry['variant']} -> {int8_path.name} ({best_entry['size_mb']:.2f} MB)")

    # Remove bulky FP32 ONNX unless requested
    if not args.keep_fp32 and fp32_path.exists():
        fp32_path.unlink()
        print("  Removed intermediate model_fp32.onnx (slim runtime bundle)")

    # Verify tokenizer_config.json exists
    if not tok_cfg_path.is_file():
        tok_cfg_path.write_text(json.dumps({"max_len": MAX_SEQ_LEN, "model_max_length": MAX_SEQ_LEN}, indent=2), encoding="utf-8")

    # Write SHA-256 manifest.json
    manifest = {
        "schema_version": "v5.0-onnx-int8",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_model": MODEL_NAME,
        "embedding_dim": 384,
        "max_seq_length": MAX_SEQ_LEN,
        "pooling": "attention_mask_mean_pooling",
        "normalize": "l2_unit",
        "opset_version": OPSET,
        "selected_variant": best_entry,
        "calibration_samples": len(calib_texts),
        "fp32_baseline_calib": {
            "size_mb": round(fp32_mb, 2),
            "calib_mean_cosine": round(float(np.mean(fp32_cos)), 6),
            "calib_min_cosine": round(float(np.min(fp32_cos)), 6),
        },
        "variants_compared": variant_results,
        "files": {
            "model_int8.onnx": {
                "sha256": sha256_file(int8_path),
                "bytes": int8_path.stat().st_size,
            },
            "tokenizer.json": {
                "sha256": sha256_file(tok_json_path),
                "bytes": tok_json_path.stat().st_size,
            },
            "tokenizer_config.json": {
                "sha256": sha256_file(tok_cfg_path),
                "bytes": tok_cfg_path.stat().st_size,
            },
        },
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"  Wrote manifest.json (model_int8 sha256={manifest['files']['model_int8.onnx']['sha256'][:16]}...)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
