"""Adversarial unit and real CPU inference tests for core/embedder.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from core.embedder import (
    EMBEDDING_DIM,
    VECTOR_BLOB_BYTES,
    MiniLMEmbedder,
    compute_texts_fingerprint,
    deserialize_vector_blob,
    format_email_for_embedding,
    serialize_vector_blob,
    validate_unit_embeddings,
)


class _DeterministicFakeModel:
    """Lightweight CPU stub returning deterministic L2-normalized (N, 384) float32 vectors."""

    def __init__(self) -> None:
        self.calls: int = 0

    def encode(
        self,
        texts: list[str],
        *,
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        self.calls += 1
        out = np.zeros((len(texts), EMBEDDING_DIM), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            seed = sum(ord(ch) for ch in text) + row_idx + 1
            vec = np.cos(np.arange(EMBEDDING_DIM, dtype=np.float32) + float(seed))
            out[row_idx] = vec / np.linalg.norm(vec)
        return out


def test_fingerprint_length_prefix_prevents_boundary_collision() -> None:
    """Length-prefixed SHA-256 prevents boundary collisions and invalidates on 1-char edit."""
    fp1 = compute_texts_fingerprint(["ab", "c"])
    fp2 = compute_texts_fingerprint(["a", "bc"])
    fp3 = compute_texts_fingerprint(["ab", "d"])
    assert fp1 != fp2
    assert fp1 != fp3
    assert len(fp1) == 64


def test_banned_embedding_model_and_gpu_device_rejected() -> None:
    """Banned models (bge-small/e5-small) and non-CPU devices are rejected immediately."""
    with pytest.raises(ValueError, match="Only 'sentence-transformers/all-MiniLM-L6-v2'"):
        MiniLMEmbedder(model_name="BAAI/bge-small-en-v1.5")

    with pytest.raises(ValueError, match="Only 'sentence-transformers/all-MiniLM-L6-v2'"):
        MiniLMEmbedder(model_name="intfloat/e5-small-v2")

    with pytest.raises(ValueError, match="CPU-only execution enforced"):
        MiniLMEmbedder(device="cuda")


def test_empty_texts_returns_zero_row_float32_matrix() -> None:
    """Encoding empty sequence returns (0, 384) float32 without loading PyTorch model."""
    embedder = MiniLMEmbedder()
    result = embedder.encode([])
    assert result.shape == (0, EMBEDDING_DIM)
    assert result.dtype == np.float32
    assert embedder._model is None


def test_vector_blob_roundtrip_and_corruption_guards() -> None:
    """Unit float32 vector roundtrips through exact 1536 bytes; corrupted inputs fail."""
    raw_vec = np.linspace(1.0, 2.0, EMBEDDING_DIM, dtype=np.float32)
    unit_vec = (raw_vec / np.linalg.norm(raw_vec)).astype(np.float32)

    blob = serialize_vector_blob(unit_vec)
    assert isinstance(blob, bytes)
    assert len(blob) == VECTOR_BLOB_BYTES == 1536

    restored = deserialize_vector_blob(blob)
    assert restored.shape == (EMBEDDING_DIM,)
    assert restored.dtype == np.float32
    assert restored.flags.writeable is True
    assert np.array_equal(restored, unit_vec)

    with pytest.raises(ValueError, match="non-unit"):
        serialize_vector_blob(np.ones(EMBEDDING_DIM, dtype=np.float32))

    with pytest.raises(ValueError, match="1536-byte"):
        deserialize_vector_blob(b"short_bytes")

    bad_nan = unit_vec.copy()
    bad_nan[0] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        deserialize_vector_blob(bad_nan.astype("<f4").tobytes())


def test_format_email_for_embedding_handles_none_and_whitespace() -> None:
    """Canonical formatting handles None, blanks, and trims cleanly."""
    assert format_email_for_embedding("  VPN down ", "  Tunnel lost  ") == "VPN down\nTunnel lost"
    assert format_email_for_embedding(None, "  Body only ") == "Body only"
    assert format_email_for_embedding("  Subject only ", None) == "Subject only"
    assert format_email_for_embedding("   ", None) == ""


def test_corrupted_cache_file_auto_recovers_cleanly(tmp_path: Path) -> None:
    """Corrupted .npy cache triggers recomputation and atomic replacement."""
    embedder = MiniLMEmbedder(cache_dir=tmp_path)
    fake_model = _DeterministicFakeModel()
    embedder._model = fake_model

    texts = ["VPN tunnel drop", "Okta MFA failure"]
    cache_path = embedder.cache_path_for(texts, "corrupt_test")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_bytes(b"NOT_A_VALID_NUMPY_FILE")

    arr = embedder.encode(texts, cache_tag="corrupt_test")
    assert fake_model.calls == 1
    assert arr.shape == (2, EMBEDDING_DIM)
    assert cache_path.exists()

    # Second call now hits repaired cache without calling model again
    arr2 = embedder.encode(texts, cache_tag="corrupt_test")
    assert fake_model.calls == 1
    assert np.array_equal(arr, arr2)


def test_encode_emails_length_mismatch_and_formatting(tmp_path: Path) -> None:
    """encode_emails validates paired lengths and matches encode(format_email_for_embedding)."""
    embedder = MiniLMEmbedder(cache_dir=tmp_path)
    embedder._model = _DeterministicFakeModel()

    with pytest.raises(ValueError, match="length mismatch"):
        embedder.encode_emails(["S1", "S2"], ["B1"])

    subjects = ["VPN error", None]
    bodies = ["Drop on gateway", "Password reset"]
    via_emails = embedder.encode_emails(subjects, bodies)
    via_texts = embedder.encode([format_email_for_embedding(s, b) for s, b in zip(subjects, bodies)])
    assert np.array_equal(via_emails, via_texts)


def test_cache_tag_sanitization_and_force_recompute(tmp_path: Path) -> None:
    """Unsafe cache_tag characters are sanitized and force_recompute bypasses cache."""
    embedder = MiniLMEmbedder(cache_dir=tmp_path)
    fake_model = _DeterministicFakeModel()
    embedder._model = fake_model

    texts = ["Ticket A", "Ticket B"]
    path = embedder.cache_path_for(texts, "../weird/tag name!")
    assert path.parent == tmp_path
    assert ".." not in path.name

    embedder.encode(texts, cache_tag="unit")
    embedder.encode(texts, cache_tag="unit")
    assert fake_model.calls == 1

    embedder.encode(texts, cache_tag="unit", force_recompute=True)
    assert fake_model.calls == 2


def test_validate_unit_embeddings_rejects_bad_shape_dtype_nan_and_norm() -> None:
    """validate_unit_embeddings enforces exact shape, float32, finiteness, and unit norms."""
    with pytest.raises(ValueError, match="shape"):
        validate_unit_embeddings(np.zeros((2, 10), dtype=np.float32), 2)
    with pytest.raises(ValueError, match="dtype float32"):
        validate_unit_embeddings(np.zeros((2, EMBEDDING_DIM), dtype=np.float64), 2)

    bad_nan = np.zeros((1, EMBEDDING_DIM), dtype=np.float32)
    bad_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        validate_unit_embeddings(bad_nan, 1)

    with pytest.raises(ValueError, match="unit L2"):
        validate_unit_embeddings(np.zeros((1, EMBEDDING_DIM), dtype=np.float32), 1)


def test_real_minilm_cpu_shape_l2_norm_determinism_and_cache_hit(tmp_path: Path) -> None:
    """Real all-MiniLM-L6-v2 CPU inference returns unit float32 vectors, caches, and preserves semantics."""
    embedder = MiniLMEmbedder(cache_dir=tmp_path)
    tickets = [
        "VPN tunnel drops repeatedly\nCorporate VPN disconnects every five minutes on Wi-Fi.",
        "Corporate VPN connection lost\nRemote VPN client fails DNS resolution and drops.",
        "Okta MFA token rejected\nMy authenticator push notification failed during SSO login.",
        "Townhall catering invoice\nPlease approve attached lunch catering vendor invoice for Friday.",
    ]

    emb1 = embedder.encode(tickets, cache_tag="real_cpu_4")
    assert emb1.shape == (4, EMBEDDING_DIM)
    assert emb1.dtype == np.float32
    assert bool(np.all(np.isfinite(emb1)))
    assert bool(np.allclose(np.linalg.norm(emb1, axis=1), 1.0, atol=1e-5))

    cache_file = embedder.cache_path_for(tickets, "real_cpu_4")
    assert cache_file.exists()

    # Second embedder instance loads directly from disk cache without re-encoding
    embedder_cached = MiniLMEmbedder(cache_dir=tmp_path)
    emb2 = embedder_cached.encode(tickets, cache_tag="real_cpu_4")
    assert embedder_cached._model is None
    assert np.array_equal(emb1, emb2)

    # Semantic sanity: two VPN tickets are closer than VPN vs catering invoice
    sim_vpn_vpn = float(np.dot(emb1[0], emb1[1]))
    sim_vpn_invoice = float(np.dot(emb1[0], emb1[3]))
    assert sim_vpn_vpn > sim_vpn_invoice


def test_real_minilm_latency_benchmark_returns_valid_stats() -> None:
    """benchmark_single_latency reports valid positive steady-state CPU timings on real MiniLM."""
    embedder = MiniLMEmbedder()
    with pytest.raises(ValueError, match="at least 1 text"):
        embedder.benchmark_single_latency([])

    samples = [
        "Okta MFA push timed out during SSO login.",
        "VPN gateway dropped packets on branch subnet.",
        "ERP payroll export threw HTTP 500 error.",
        "Quarterly software vendor invoice approval.",
        "Active Directory account locked after password expiry.",
    ]
    stats = embedder.benchmark_single_latency(samples, warmup=2)
    assert stats["count"] == 5
    assert stats["target_ms"] == 50.0
    assert isinstance(stats["meets_target"], bool)
    for key in ("min_ms", "median_ms", "mean_ms", "p95_ms", "max_ms"):
        assert np.isfinite(stats[key])
        assert stats[key] > 0.0
