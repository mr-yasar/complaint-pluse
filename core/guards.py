"""Central locked-test firewall enforcing read/access isolation on data/locked_test/."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from config.settings import LOCKED_TEST_DIR


def is_under_locked_test(
    path: Path | str,
    locked_dir: Path | None = None,
) -> bool:
    """Return True if path resolves to locked_dir or any descendant (traversal-safe)."""
    resolved_target = Path(path).resolve()
    resolved_locked = (Path(locked_dir) if locked_dir is not None else LOCKED_TEST_DIR).resolve()
    return resolved_target == resolved_locked or resolved_locked in resolved_target.parents


def assert_read_allowed(
    path: Path | str,
    allow_locked_test: bool = False,
    locked_dir: Path | None = None,
) -> Path:
    """Validate that reading path is permitted; raise PermissionError for locked_test unless allowed."""
    candidate = Path(path)
    if is_under_locked_test(candidate, locked_dir=locked_dir) and not allow_locked_test:
        raise PermissionError(
            f"Access denied: '{candidate.resolve()}' is inside locked_test. "
            "Pass allow_locked_test=True (--allow-locked-test) only in final evaluation/audit."
        )
    return candidate


def safe_read_csv(
    path: Path | str,
    allow_locked_test: bool = False,
    *,
    locked_dir: Path | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """Read a CSV file after enforcing the locked_test firewall."""
    allowed_path = assert_read_allowed(
        path,
        allow_locked_test=allow_locked_test,
        locked_dir=locked_dir,
    )
    return pd.read_csv(allowed_path, **kwargs)
