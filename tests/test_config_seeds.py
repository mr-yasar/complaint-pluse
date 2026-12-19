"""Unit tests for global seed determinism and environment configuration."""

import random

import numpy as np
import pytest

from config.settings import get_hmac_secret
from core.seeds import set_global_seed


def test_seed_determinism() -> None:
    """Calling set_global_seed(42) twice yields identical Python and NumPy draws."""
    set_global_seed(42)
    py_first = random.random()
    np_first = np.random.rand(5)

    set_global_seed(42)
    py_second = random.random()
    np_second = np.random.rand(5)

    assert py_first == py_second
    assert np.array_equal(np_first, np_second)


def test_hmac_secret_missing_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing CP_HMAC_SECRET must raise RuntimeError with no default fallback."""
    monkeypatch.delenv("CP_HMAC_SECRET", raising=False)
    with pytest.raises(RuntimeError, match="CP_HMAC_SECRET must be set and >= 16 chars"):
        get_hmac_secret()


def test_hmac_secret_too_short_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """Short CP_HMAC_SECRET (< 16 chars) must raise RuntimeError."""
    monkeypatch.setenv("CP_HMAC_SECRET", "short")
    with pytest.raises(RuntimeError, match="CP_HMAC_SECRET must be set and >= 16 chars"):
        get_hmac_secret()


def test_hmac_secret_valid_returns_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Valid 32-char CP_HMAC_SECRET returns UTF-8 encoded bytes."""
    valid_secret = "a1b2c3d4e5f60718293a4b5c6d7e8f90"
    monkeypatch.setenv("CP_HMAC_SECRET", valid_secret)
    result = get_hmac_secret()
    assert isinstance(result, bytes)
    assert result == valid_secret.encode("utf-8")
