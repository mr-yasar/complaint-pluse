"""v5.0 Phase 3 — Zero-Torch, Thread-Safe, SHA-256 Verified ONNX INT8 MiniLM Embedder.

STRICT ZERO-TORCH IMPORT CONTRACT:
  Imports ONLY Python stdlib + onnxruntime + tokenizers + numpy.
  NEVER imports torch, sentence_transformers, or transformers.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM: int = 384
DEFAULT_MAX_SEQ_LEN: int = 256
DEFAULT_ONNX_DIR: Path = Path(__file__).resolve().parent.parent.parent / "results" / "models" / "v5_onnx"


class ModelIntegrityError(RuntimeError):
    """Raised when ONNX model or tokenizer fails SHA-256 integrity verification."""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_manifest_hashes(model_dir: Path, *, verify_hash: bool) -> dict:
    manifest_path = model_dir / "manifest.json"
    if not manifest_path.is_file():
        if verify_hash:
            raise ModelIntegrityError(f"ONNX manifest missing: {manifest_path}")
        return {}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ModelIntegrityError(f"Failed to parse ONNX manifest {manifest_path}: {exc}") from exc

    if verify_hash:
        files_meta = manifest.get("files") or {}
        for fname in ("model_int8.onnx", "tokenizer.json"):
            fpath = model_dir / fname
            if not fpath.is_file():
                raise ModelIntegrityError(f"Required ONNX runtime artifact missing: {fpath}")
            expected = str((files_meta.get(fname) or {}).get("sha256") or "").strip().lower()
            if not expected:
                raise ModelIntegrityError(f"Missing expected SHA-256 for {fname} in {manifest_path}")
            actual = _sha256_file(fpath).lower()
            if actual != expected:
                raise ModelIntegrityError(
                    f"SHA-256 integrity mismatch for {fname}: expected {expected[:16]}..., got {actual[:16]}..."
                )
    return manifest


class OnnxMiniLMEmbedder:
    """Thread-safe, CPU-only ONNX Runtime INT8 embedder for all-MiniLM-L6-v2 (384-d unit L2)."""

    def __init__(
        self,
        model_dir: Path | str = DEFAULT_ONNX_DIR,
        *,
        max_seq_length: int | None = None,
        verify_hash: bool | None = None,
        intra_op_threads: int | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.model_name: str = EMBEDDING_MODEL_NAME
        self.device: str = "cpu"
        self.backend: str = "onnx_int8"

        if verify_hash is None:
            raw_v = os.environ.get("CP_VERIFY_MODEL_HASH", "true").strip().lower()
            verify_hash = raw_v not in ("0", "false", "no", "off")
        self.verify_hash: bool = bool(verify_hash)

        self.manifest = _verify_manifest_hashes(self.model_dir, verify_hash=self.verify_hash)
        self.max_seq_length: int = int(
            max_seq_length if max_seq_length is not None else self.manifest.get("max_seq_length", DEFAULT_MAX_SEQ_LEN)
        )

        model_path = self.model_dir / "model_int8.onnx"
        tok_path = self.model_dir / "tokenizer.json"
        if not model_path.is_file():
            raise ModelIntegrityError(f"ONNX model not found: {model_path}")
        if not tok_path.is_file():
            raise ModelIntegrityError(f"ONNX tokenizer.json not found: {tok_path}")

        self._tok_lock = threading.Lock()
        self._tokenizer = Tokenizer.from_file(str(tok_path))
        self._tokenizer.enable_truncation(max_length=self.max_seq_length)
        self._tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if intra_op_threads is not None:
            n_thr = max(1, int(intra_op_threads))
        else:
            env_thr = os.environ.get("CP_ONNX_INTRA_OP_THREADS", "").strip()
            n_thr = max(1, int(env_thr)) if env_thr.isdigit() else max(1, min(4, os.cpu_count() or 1))
        so.intra_op_num_threads = n_thr
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        self._session = ort.InferenceSession(
            str(model_path),
            sess_options=so,
            providers=["CPUExecutionProvider"],
        )
        self._input_names = {inp.name for inp in self._session.get_inputs()}

    def _tokenize_batch_threadsafe(self, batch: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        with self._tok_lock:
            enc = self._tokenizer.encode_batch(batch)
        input_ids = np.array([e.ids for e in enc], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        type_ids = np.array([e.type_ids for e in enc], dtype=np.int64)
        return input_ids, attention_mask, type_ids

    def encode(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
        cache_tag: str | None = None,
        force_recompute: bool = False,
    ) -> np.ndarray:
        """Encode texts into finite unit-L2 (N, 384) float32 vectors via exact mask-weighted mean pooling.

        Executes each sequence independently on the dynamically quantized INT8 graph so
        DynamicQuantizeLinear activation scaling is strictly isolated per email:
          - ZERO cross-sample quantization drift (batch vs single max_abs_diff == 0.0)
          - ZERO wasted attention compute on padding tokens
          - Bit-for-bit identical output across concurrent threads and batch sizes.
        """
        _ = (batch_size, cache_tag, force_recompute)
        text_list = ["" if t is None else str(t) for t in texts]
        n = len(text_list)
        if n == 0:
            return np.zeros((0, EMBEDDING_DIM), dtype=np.float32)

        out = np.zeros((n, EMBEDDING_DIM), dtype=np.float32)
        for i, text in enumerate(text_list):
            input_ids, attn_mask, type_ids = self._tokenize_batch_threadsafe([text])
            feed: dict[str, np.ndarray] = {
                "input_ids": input_ids,
                "attention_mask": attn_mask,
            }
            if "token_type_ids" in self._input_names:
                feed["token_type_ids"] = type_ids
            last_hidden = self._session.run(None, feed)[0]
            mask_f = attn_mask[..., None].astype(np.float32)
            pooled = np.sum(last_hidden * mask_f, axis=1) / np.clip(
                np.sum(mask_f, axis=1), 1e-9, None
            )
            norms = np.clip(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12, None)
            out[i] = (pooled / norms)[0].astype(np.float32)

        if not bool(np.all(np.isfinite(out))):
            raise RuntimeError("OnnxMiniLMEmbedder produced non-finite values (NaN/Inf).")
        return out

    def encode_emails(
        self,
        subjects: Sequence[str | None],
        bodies: Sequence[str | None],
        batch_size: int = 32,
        cache_tag: str | None = None,
    ) -> np.ndarray:
        if len(subjects) != len(bodies):
            raise ValueError(f"subjects ({len(subjects)}) and bodies ({len(bodies)}) length mismatch")
        formatted = []
        for s, b in zip(subjects, bodies):
            ss = "" if s is None else str(s).strip()
            bb = "" if b is None else str(b).strip()
            formatted.append(f"{ss}\n{bb}" if (ss and bb) else (ss or bb))
        return self.encode(formatted, batch_size=batch_size, cache_tag=cache_tag)

    def benchmark_single_latency(
        self,
        sample_texts: Sequence[str],
        warmup: int = 2,
    ) -> dict[str, float | int | bool]:
        if len(sample_texts) == 0:
            raise ValueError("sample_texts must contain at least 1 text")
        for idx in range(max(0, warmup)):
            self.encode([sample_texts[idx % len(sample_texts)]], batch_size=1)
        timings_ms = []
        for txt in sample_texts:
            t0 = time.perf_counter()
            self.encode([txt], batch_size=1)
            timings_ms.append((time.perf_counter() - t0) * 1000.0)
        arr = np.asarray(timings_ms, dtype=np.float64)
        med = float(np.median(arr))
        return {
            "count": int(len(arr)),
            "median_ms": round(med, 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
            "mean_ms": round(float(np.mean(arr)), 3),
            "target_ms": 50.0,
            "meets_target": bool(med <= 50.0),
        }


def resolve_embedding_backend(model_dir: Path | str = DEFAULT_ONNX_DIR) -> str:
    """Resolve active embedding backend from CP_EMBEDDING_BACKEND=onnx|torch (default onnx if verified bundle exists)."""
    raw = os.environ.get("CP_EMBEDDING_BACKEND", "").strip().lower()
    if raw == "torch":
        return "torch"
    if raw == "onnx":
        return "onnx"
    # Auto-default to onnx when model_int8.onnx exists
    mdir = Path(model_dir)
    if (mdir / "model_int8.onnx").is_file() and (mdir / "manifest.json").is_file():
        return "onnx"
    return "torch"


def build_runtime_embedder(
    *,
    model_dir: Path | str = DEFAULT_ONNX_DIR,
    local_files_only: bool = True,
):
    """Instantiate configured runtime embedder WITHOUT importing torch/sentence_transformers in ONNX mode."""
    backend = resolve_embedding_backend(model_dir)
    if backend == "onnx":
        return OnnxMiniLMEmbedder(model_dir=model_dir)
    from core.embedder import MiniLMEmbedder

    return MiniLMEmbedder(local_files_only=local_files_only)
