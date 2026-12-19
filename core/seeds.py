"""Deterministic global seed management for reproducible Complaint Pulse runs."""

import importlib.util
import os
import random

import numpy as np

SEEDS: tuple[int, ...] = (42, 101, 202, 303, 404)
DEFAULT_SEED: int = 42


def set_global_seed(seed: int = DEFAULT_SEED) -> None:
    """Set deterministic RNG seeds across Python, NumPy, and PyTorch (if installed)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    if importlib.util.find_spec("torch") is not None:
        try:
            import torch
        except (ImportError, OSError):
            torch = None
        if torch is not None:
            torch.manual_seed(seed)
