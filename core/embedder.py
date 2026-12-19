"""CPU-only all-MiniLM-L6-v2 embedder, SHA-256 disk cache, and 1536-byte BLOB helpers."""

from __future__ import annotations

import hashlib
import os
import re
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM: int = 384
EMBEDDING_DTYPE = np.float32
VECTOR_BLOB_BYTES: int = 384 * 4

_MODEL_ALIASES: frozenset[str] = frozenset({EMBEDDING_MODEL_NAME, "all-MiniLM-L6-v2"})


def format_email_for_embedding(subject: str | None, body: str | None) -> str:
    """Deterministically format masked subject and body into a single embedding text."""
    subj = "" if subject is None else str(subject).strip()
    bod = "" if body is None else str(body).strip()
    if subj and bod:
        return f"{subj}\n{bod}"
    return subj or bod


def compute_texts_fingerprint(
    texts: Sequence[str],
    model_name: str = EMBEDDING_MODEL_NAME,
) -> str:
    """Compute collision-free length-prefixed SHA-256 fingerprint over model name and texts."""
    digest = hashlib.sha256()
    model_bytes = str(model_name).encode("utf-8")
    digest.update(len(model_bytes).to_bytes(4, "little"))
    digest.update(model_bytes)
    digest.update(len(texts).to_bytes(8, "little"))
    for text in texts:
        raw = ("" if text is None else str(text)).encode("utf-8")
        digest.update(len(raw).to_bytes(8, "little"))
        digest.update(raw)
    return digest.hexdigest()


def validate_unit_embeddings(arr: np.ndarray, expected_rows: int) -> np.ndarray:
    """Validate (expected_rows, 384) finite float32 matrix with unit L2 row norms."""
    if not isinstance(arr, np.ndarray):
        raise ValueError(f"Expected np.ndarray embeddings, got {type(arr).__name__}")
    if arr.ndim != 2 or arr.shape != (expected_rows, EMBEDDING_DIM):
        raise ValueError(
            f"Expected embeddings shape ({expected_rows}, {EMBEDDING_DIM}), got {arr.shape}"
        )
    if arr.dtype != EMBEDDING_DTYPE:
        raise ValueError(f"Expected embeddings dtype float32, got {arr.dtype}")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("Embeddings contain non-finite values (NaN or Inf)")
    if expected_rows > 0:
        norms = np.linalg.norm(arr, axis=1)
        if not bool(np.allclose(norms, 1.0, atol=1e-5)):
            max_dev = float(np.max(np.abs(norms - 1.0)))
            raise ValueError(f"Embeddings are not unit L2 normalized (max deviation={max_dev:.6g})")
    return arr


def serialize_vector_blob(vec: np.ndarray) -> bytes:
    """Serialize a 1D (384,) unit float32 vector into exact 1536 little-endian bytes."""
    arr = np.asarray(vec)
    if arr.dtype == bool or not np.issubdtype(arr.dtype, np.number):
        raise ValueError(f"Vector must be numeric, got dtype {arr.dtype}")
    if arr.ndim != 1 or arr.shape != (EMBEDDING_DIM,):
        raise ValueError(f"Expected 1D vector of shape ({EMBEDDING_DIM},), got {arr.shape}")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("Cannot serialize vector containing NaN or Inf")
    vec_le = arr.astype("<f4")
    norm = float(np.linalg.norm(vec_le))
    if not bool(np.isclose(norm, 1.0, atol=1e-5)):
        raise ValueError(f"Cannot serialize non-unit vector (L2 norm={norm:.6g})")
    blob = vec_le.tobytes()
    if len(blob) != VECTOR_BLOB_BYTES:
        raise ValueError(f"Serialized blob length {len(blob)} != {VECTOR_BLOB_BYTES}")
    return blob


def deserialize_vector_blob(blob: bytes) -> np.ndarray:
    """Deserialize 1536 little-endian bytes into a writable unit (384,) float32 vector."""
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise ValueError(f"Expected bytes-like BLOB, got {type(blob).__name__}")
    if len(blob) != VECTOR_BLOB_BYTES:
        raise ValueError(
            f"Expected {VECTOR_BLOB_BYTES}-byte vector BLOB, got {len(blob)} bytes"
        )
    vec = np.frombuffer(blob, dtype="<f4").astype(EMBEDDING_DTYPE, copy=True)
    if not bool(np.all(np.isfinite(vec))):
        raise ValueError("Deserialized vector BLOB contains NaN or Inf")
    norm = float(np.linalg.norm(vec))
    if not bool(np.isclose(norm, 1.0, atol=1e-5)):
        raise ValueError(f"Deserialized vector BLOB is not unit-normalized (L2 norm={norm:.6g})")
    return vec


class MiniLMEmbedder:
    """Lazy-loaded, CPU-locked all-MiniLM-L6-v2 embedder with atomic .npy caching."""

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL_NAME,
        device: str = "cpu",
        cache_dir: Path | str | None = None,
        local_files_only: bool = False,
    ) -> None:
        if model_name not in _MODEL_ALIASES:
            raise ValueError(
                f"Unsupported embedding model '{model_name}'. "
                f"Only '{EMBEDDING_MODEL_NAME}' is permitted."
            )
        if device != "cpu":
            raise ValueError(f"CPU-only execution enforced; got device='{device}'.")

        self.model_name: str = EMBEDDING_MODEL_NAME
        self.device: str = "cpu"
        self.cache_dir: Path | None = Path(cache_dir) if cache_dir is not None else None
        self.local_files_only: bool = bool(local_files_only)
        self._model = None

    def _get_model(self):
        """Lazily load SentenceTransformer on CPU in eval mode (cache-first for offline speed)."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            if self.local_files_only:
                try:
                    model = SentenceTransformer(
                        self.model_name,
                        device="cpu",
                        local_files_only=True,
                    )
                except OSError as exc:
                    raise FileNotFoundError(
                        f"Offline mode failed: '{self.model_name}' was not found in the local "
                        "HuggingFace cache. Pre-download it once with internet access before running offline."
                    ) from exc
            else:
                try:
                    model = SentenceTransformer(
                        self.model_name,
                        device="cpu",
                        local_files_only=True,
                    )
                except OSError:
                    model = SentenceTransformer(
                        self.model_name,
                        device="cpu",
                        local_files_only=False,
                    )
            model.eval()
            self._model = model
        return self._model

    def cache_path_for(self, texts: Sequence[str], cache_tag: str) -> Path:
        """Compute sanitized cache file path for a text sequence and tag."""
        if self.cache_dir is None:
            raise ValueError("cache_dir must be set to compute cache_path_for")
        safe_tag = re.sub(r"[^A-Za-z0-9_-]+", "_", str(cache_tag)).strip("_") or "default"
        fingerprint = compute_texts_fingerprint(texts, model_name=self.model_name)
        return self.cache_dir / f"emb_{safe_tag}_{fingerprint[:16]}.npy"

    def encode(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
        cache_tag: str | None = None,
        force_recompute: bool = False,
    ) -> np.ndarray:
        """Encode texts into L2-normalized (N, 384) float32 embeddings with atomic cache."""
        if len(texts) == 0:
            return np.zeros((0, EMBEDDING_DIM), dtype=EMBEDDING_DTYPE)

        cache_path: Path | None = None
        if cache_tag is not None and self.cache_dir is not None:
            cache_path = self.cache_path_for(texts, cache_tag)
            if not force_recompute and cache_path.exists():
                try:
                    cached = np.load(cache_path, allow_pickle=False)
                    return validate_unit_embeddings(cached, len(texts))
                except (OSError, ValueError, EOFError):
                    cache_path = cache_path

        import torch

        model = self._get_model()
        with torch.no_grad():
            raw = model.encode(
                list(texts),
                batch_size=batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )

        arr = np.asarray(raw, dtype=EMBEDDING_DTYPE)
        arr = validate_unit_embeddings(arr, len(texts))

        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = cache_path.with_suffix(".tmp.npy")
            with tmp_path.open("wb") as handle:
                np.save(handle, arr, allow_pickle=False)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, cache_path)

        return arr

    def encode_emails(
        self,
        subjects: Sequence[str | None],
        bodies: Sequence[str | None],
        batch_size: int = 32,
        cache_tag: str | None = None,
    ) -> np.ndarray:
        """Format paired subjects and bodies canonically and encode them."""
        if len(subjects) != len(bodies):
            raise ValueError(
                f"subjects ({len(subjects)}) and bodies ({len(bodies)}) length mismatch"
            )
        formatted = [format_email_for_embedding(s, b) for s, b in zip(subjects, bodies)]
        return self.encode(formatted, batch_size=batch_size, cache_tag=cache_tag)

    def benchmark_single_latency(
        self,
        sample_texts: Sequence[str],
        warmup: int = 2,
    ) -> dict[str, float | int | bool]:
        """Measure single-email steady-state CPU encoding latency in milliseconds."""
        if len(sample_texts) == 0:
            raise ValueError("sample_texts must contain at least 1 text")

        for idx in range(max(0, warmup)):
            self.encode([sample_texts[idx % len(sample_texts)]], batch_size=1)

        timings_ms: list[float] = []
        for text in sample_texts:
            t0 = time.perf_counter()
            self.encode([text], batch_size=1)
            timings_ms.append((time.perf_counter() - t0) * 1000.0)

        arr = np.asarray(timings_ms, dtype=np.float64)
        median_ms = float(np.median(arr))
        return {
            "count": int(len(arr)),
            "min_ms": round(float(np.min(arr)), 3),
            "median_ms": round(median_ms, 3),
            "mean_ms": round(float(np.mean(arr)), 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
            "max_ms": round(float(np.max(arr)), 3),
            "target_ms": 50.0,
            "meets_target": bool(median_ms <= 50.0),
        }
