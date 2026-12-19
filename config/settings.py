"""Centralized paths, fixed taxonomy constants, and environment configuration."""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"
SPLITS_DIR: Path = DATA_DIR / "splits"
PII_EVAL_DIR: Path = DATA_DIR / "pii_eval"
LOCKED_TEST_DIR: Path = DATA_DIR / "locked_test"

RESULTS_TABLES_DIR: Path = PROJECT_ROOT / "results" / "tables"
RESULTS_FIGURES_DIR: Path = PROJECT_ROOT / "results" / "figures"

SCHEMA_PATH: Path = PROJECT_ROOT / "schema.sql"

_db_path_env = os.environ.get("CP_DB_PATH", "").strip()
if _db_path_env:
    _candidate_db_path = Path(_db_path_env)
    DB_PATH: Path = (
        _candidate_db_path
        if _candidate_db_path.is_absolute()
        else PROJECT_ROOT / _candidate_db_path
    )
else:
    DB_PATH = DATA_DIR / "complaint_pulse.db"

IT_DEPARTMENTS: tuple[str, ...] = ("IT_ACCESS", "NETWORK", "APPLICATION")
ALL_CLASSES: tuple[str, ...] = ("IT_ACCESS", "NETWORK", "APPLICATION", "NON_IT")
PRIORITIES: tuple[str, ...] = ("P1", "P2", "P3", "P4")
SOURCE_TYPES: tuple[str, ...] = (
    "PUBLIC_ANONYMIZED",
    "PUBLIC_SYNTHETIC",
    "SYNTHETIC_CONTROLLED",
    "MANUAL_UI",
)
GENERATION_METHODS: tuple[str, ...] = (
    "REAL_PUBLIC",
    "HAND_AUTHORED",
    "TEMPLATE_CONTROLLED",
)
NOVELTY_TAGS: tuple[str, ...] = ("KNOWN", "VAL_UNSEEN", "TEST_UNSEEN")
CANONICAL_COLUMNS: tuple[str, ...] = (
    "email_id",
    "sender_raw",
    "subject",
    "body",
    "department",
    "priority_level",
    "is_multi_issue",
    "is_hard_negative",
    "source_type",
    "generation_method",
    "template_id",
    "sub_issue_id",
    "novelty_split_tag",
)


def get_hmac_secret() -> bytes:
    """Return the configured HMAC secret as UTF-8 bytes or raise RuntimeError."""
    secret = os.environ.get("CP_HMAC_SECRET", "").strip()
    if len(secret) < 16:
        raise RuntimeError("CP_HMAC_SECRET must be set and >= 16 chars")
    return secret.encode("utf-8")
