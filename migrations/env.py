"""Alembic migration environment for Complaint Pulse v5.0 SaaS (Postgres + pgvector + RLS)."""

from __future__ import annotations

import os
from alembic import context
from sqlalchemy import engine_from_config, pool

config = context.config
if os.environ.get("CP_POSTGRES_DSN"):
    config.set_main_option("sqlalchemy.url", os.environ["CP_POSTGRES_DSN"])

target_metadata = None


def run_migrations_offline() -> None:
    url = config.get_main_option("sqlalchemy.url")
    context.configure(url=url, target_metadata=target_metadata, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    with connectable.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
