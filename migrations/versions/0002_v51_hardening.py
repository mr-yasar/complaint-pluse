"""v5.1 Hardening additive migration: pending subscriber partial index + 6 operational RLS tables.

Revision ID: 0002_v51_hardening
Revises: 0001_v5_saas_rls
"""

from __future__ import annotations

from alembic import op

revision = "0002_v51_hardening"
down_revision = "0001_v5_saas_rls"
branch_labels = None
depends_on = None

HARDENING_RLS_TABLES = (
    "auth_failed_attempts",
    "auth_lockouts",
    "auth_login_events",
    "auth_sessions",
    "drift_snapshots",
    "feedback_queue",
)


def upgrade() -> None:
    op.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_incident_subscribers_pending
        ON incident_subscribers (tenant_id, cluster_key)
        WHERE notified_at IS NULL;
        """
    )
    op.execute(
        """
        ALTER TABLE tickets
        ADD COLUMN IF NOT EXISTS xai_conformal_json JSONB;
        """
    )
    op.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_tickets_tenant_dept_created
        ON tickets (tenant_id, department, created_at DESC);
        """
    )

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS auth_failed_attempts (
            id          BIGSERIAL PRIMARY KEY,
            tenant_id   TEXT NOT NULL DEFAULT 'default',
            username    TEXT NOT NULL,
            ip_hash     TEXT NOT NULL,
            attempted_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        """
    )
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS auth_lockouts (
            id           BIGSERIAL PRIMARY KEY,
            tenant_id    TEXT NOT NULL DEFAULT 'default',
            lock_key     TEXT NOT NULL UNIQUE,
            locked_until TIMESTAMPTZ NOT NULL,
            created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        """
    )
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS auth_login_events (
            id         BIGSERIAL PRIMARY KEY,
            tenant_id  TEXT NOT NULL DEFAULT 'default',
            username   TEXT NOT NULL,
            role       TEXT NOT NULL,
            outcome    TEXT NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        """
    )
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS auth_sessions (
            jti          TEXT PRIMARY KEY,
            tenant_id    TEXT NOT NULL DEFAULT 'default',
            username     TEXT NOT NULL,
            role         TEXT NOT NULL,
            issued_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            last_seen_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            expires_at   TIMESTAMPTZ NOT NULL,
            revoked      BOOLEAN NOT NULL DEFAULT FALSE
        );
        """
    )
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS drift_snapshots (
            id           BIGSERIAL PRIMARY KEY,
            tenant_id    TEXT NOT NULL DEFAULT 'default',
            status       TEXT NOT NULL,
            report_json  JSONB NOT NULL,
            created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        """
    )
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS feedback_queue (
            id          BIGSERIAL PRIMARY KEY,
            tenant_id   TEXT NOT NULL DEFAULT 'default',
            ticket_code TEXT NOT NULL,
            old_dept    TEXT NOT NULL,
            new_dept    TEXT NOT NULL,
            status      TEXT NOT NULL DEFAULT 'PENDING',
            created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        """
    )

    for tbl in HARDENING_RLS_TABLES:
        op.execute(f"ALTER TABLE {tbl} ENABLE ROW LEVEL SECURITY;")
        op.execute(f"ALTER TABLE {tbl} FORCE ROW LEVEL SECURITY;")
        op.execute(f"DROP POLICY IF EXISTS {tbl}_tenant_isolation ON {tbl};")
        op.execute(
            f"""
            CREATE POLICY {tbl}_tenant_isolation ON {tbl}
            USING (tenant_id = current_setting('app.current_tenant_id', true))
            WITH CHECK (tenant_id = current_setting('app.current_tenant_id', true));
            """
        )


def downgrade() -> None:
    for tbl in reversed(HARDENING_RLS_TABLES):
        op.execute(f"DROP POLICY IF EXISTS {tbl}_tenant_isolation ON {tbl};")
        op.execute(f"DROP TABLE IF EXISTS {tbl} CASCADE;")
    op.execute("DROP INDEX IF EXISTS idx_tickets_tenant_dept_created;")
    op.execute("DROP INDEX IF EXISTS idx_incident_subscribers_pending;")
    op.execute("ALTER TABLE tickets DROP COLUMN IF EXISTS xai_conformal_json;")
