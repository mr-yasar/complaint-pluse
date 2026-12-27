"""v5.0 SaaS — Dual Repository Abstraction (SQLite Local + Postgres/pgvector RLS)."""

from api.repositories.base import (
    ComplaintRepository,
    TenantEnvelopeVault,
)
from api.repositories.postgres_repo import PostgresRepository
from api.repositories.sqlite_repo import SQLiteRepository, ensure_saas_sqlite_tables

__all__ = [
    "ComplaintRepository",
    "PostgresRepository",
    "SQLiteRepository",
    "TenantEnvelopeVault",
    "ensure_saas_sqlite_tables",
]
