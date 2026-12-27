"""v5.0 SaaS initial schema: pgvector HNSW VECTOR(384), strict FORCE RLS & transactional outbox.

Revision ID: 0001_v5_saas_rls
Revises: None
"""

from __future__ import annotations

from alembic import op

revision = "0001_v5_saas_rls"
down_revision = None
branch_labels = None
depends_on = None

RLS_DOMAIN_TABLES = (
    "tenants",
    "tenant_deks",
    "tickets",
    "split_parent_groups",
    "deflection_sessions",
    "incident_subscribers",
    "sop_deflection_health",
    "conformal_coverage_log",
    "email_thread_state",
    "email_thread_messages",
    "mailbox_watermarks",
    "outbox_events",
    "outbound_dlq",
    "tenant_departments",
    "tenant_sops",
    "tenant_business_calendars",
    "csat_responses",
    "audit_events",
)


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector;")

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS tenants (
            tenant_id   TEXT PRIMARY KEY,
            name        TEXT NOT NULL,
            status      TEXT NOT NULL DEFAULT 'ACTIVE',
            created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        """
    )
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS tenant_deks (
            tenant_id   TEXT PRIMARY KEY REFERENCES tenants(tenant_id),
            wrapped_dek TEXT NOT NULL,
            created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        """
    )
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS tickets (
            id                  BIGSERIAL PRIMARY KEY,
            tenant_id           TEXT NOT NULL REFERENCES tenants(tenant_id),
            ticket_code         TEXT NOT NULL,
            sender_cipher       TEXT NOT NULL,
            sender_hmac_hash    TEXT NOT NULL,
            department          TEXT NOT NULL,
            priority_level      TEXT NOT NULL DEFAULT 'P3',
            status              TEXT NOT NULL DEFAULT 'OPEN',
            subject_masked      TEXT NOT NULL,
            body_masked         TEXT NOT NULL,
            embedding           VECTOR(384),
            reopen_count        INT NOT NULL DEFAULT 0,
            trace_id            TEXT NOT NULL,
            split_group_id      TEXT,
            clause_index        INT,
            clause_excerpt      TEXT,
            due_at_utc          TIMESTAMPTZ,
            created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            UNIQUE (tenant_id, ticket_code)
        );
        """
    )
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS split_parent_groups (
            group_id        TEXT PRIMARY KEY,
            tenant_id       TEXT NOT NULL REFERENCES tenants(tenant_id),
            rfc_message_id  TEXT,
            idempotency_key TEXT,
            subject_masked  TEXT NOT NULL DEFAULT '',
            sender_enc      TEXT NOT NULL DEFAULT '',
            sender_hash     TEXT NOT NULL DEFAULT '',
            pii_record_uid  TEXT NOT NULL DEFAULT '',
            derived_status  TEXT NOT NULL DEFAULT 'OPEN'
                CHECK (derived_status IN ('OPEN', 'PARTIALLY_RESOLVED', 'RESOLVED', 'REOPENED')),
            child_count     INT NOT NULL DEFAULT 0,
            telemetry_json  JSONB NOT NULL DEFAULT '{}'::jsonb,
            created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        """
    )
    op.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS uq_split_groups_tenant_msgid
        ON split_parent_groups(tenant_id, rfc_message_id)
        WHERE rfc_message_id IS NOT NULL AND rfc_message_id <> '';
        """
    )
    op.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS uq_split_groups_tenant_idem
        ON split_parent_groups(tenant_id, idempotency_key)
        WHERE idempotency_key IS NOT NULL AND idempotency_key <> '';
        """
    )
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS deflection_sessions (
            session_id       TEXT PRIMARY KEY,
            token_nonce      TEXT UNIQUE NOT NULL,
            tenant_id        TEXT NOT NULL DEFAULT 'default',
            sender_hash      TEXT NOT NULL,
            mode             TEXT NOT NULL,
            department       TEXT NOT NULL,
            cluster_key      TEXT,
            sop_id           TEXT,
            draft_embedding  VECTOR(384),
            outcome          TEXT NOT NULL DEFAULT 'SHOWN'
                CHECK (outcome IN ('SHOWN', 'SOP_SELF_SOLVED', 'OUTAGE_ME_TOO', 'DECLINED_SENT', 'BOUNCED_BACK')),
            bounce_ticket_id TEXT,
            created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            confirmed_at     TIMESTAMPTZ,
            bounced_at       TIMESTAMPTZ
        );
        """
    )
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS incident_subscribers (
            id             BIGSERIAL PRIMARY KEY,
            tenant_id      TEXT NOT NULL DEFAULT 'default',
            cluster_key    TEXT NOT NULL,
            department     TEXT NOT NULL,
            sender_enc     TEXT NOT NULL,
            sender_hash    TEXT NOT NULL,
            pii_record_uid TEXT NOT NULL,
            created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            notified_at    TIMESTAMPTZ,
            delivery_id    TEXT UNIQUE,
            UNIQUE(tenant_id, cluster_key, sender_hash)
        );
        """
    )
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS sop_deflection_health (
            sop_id                TEXT PRIMARY KEY,
            tenant_id             TEXT NOT NULL DEFAULT 'default',
            paused                BOOLEAN NOT NULL DEFAULT FALSE,
            posterior_breach_prob DOUBLE PRECISION NOT NULL DEFAULT 0.0,
            paused_at             TIMESTAMPTZ,
            resumed_by            TEXT,
            resumed_at            TIMESTAMPTZ
        );
        """
    )
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS conformal_coverage_log (
            id                  BIGSERIAL PRIMARY KEY,
            tenant_id           TEXT NOT NULL DEFAULT 'default',
            ticket_id           TEXT UNIQUE NOT NULL,
            predicted_dept      TEXT NOT NULL,
            final_dept          TEXT NOT NULL,
            prediction_set_json JSONB NOT NULL,
            set_size            INT NOT NULL,
            covered             BOOLEAN NOT NULL,
            was_singleton       BOOLEAN NOT NULL,
            recorded_at         TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        """
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS idx_tickets_emb_hnsw ON tickets USING hnsw (embedding vector_cosine_ops);"
    )
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS email_thread_state (
            id                  BIGSERIAL PRIMARY KEY,
            tenant_id           TEXT NOT NULL,
            ticket_id           BIGINT NOT NULL,
            rfc_message_id      TEXT NOT NULL,
            rfc_thread_root_id  TEXT NOT NULL,
            sender_hmac_hash    TEXT NOT NULL,
            ticket_status       TEXT NOT NULL DEFAULT 'OPEN',
            reopen_count        INT NOT NULL DEFAULT 0,
            auth_boost          DOUBLE PRECISION NOT NULL DEFAULT 0.0,
            last_trace_id       TEXT,
            updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            UNIQUE (tenant_id, rfc_message_id)
        );
        """
    )
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS email_thread_messages (
            id                  BIGSERIAL PRIMARY KEY,
            tenant_id           TEXT NOT NULL,
            ticket_id           BIGINT NOT NULL,
            rfc_message_id      TEXT NOT NULL,
            rfc_thread_root_id  TEXT NOT NULL,
            sender_hmac_hash    TEXT NOT NULL,
            direction           TEXT NOT NULL,
            subject_masked      TEXT NOT NULL,
            body_excerpt        TEXT NOT NULL,
            auth_boost          DOUBLE PRECISION NOT NULL DEFAULT 0.0,
            hijack_blocked      BOOLEAN NOT NULL DEFAULT FALSE,
            trace_id            TEXT,
            created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            UNIQUE (tenant_id, rfc_message_id)
        );
        """
    )
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS mailbox_watermarks (
            tenant_id     TEXT NOT NULL,
            adapter_name  TEXT NOT NULL,
            folder        TEXT NOT NULL,
            uidvalidity   TEXT NOT NULL DEFAULT '',
            last_uid      BIGINT NOT NULL DEFAULT 0,
            history_id    TEXT NOT NULL DEFAULT '',
            delta_link    TEXT NOT NULL DEFAULT '',
            updated_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            PRIMARY KEY (tenant_id, adapter_name, folder)
        );
        """
    )
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS outbox_events (
            id               BIGSERIAL PRIMARY KEY,
            tenant_id        TEXT NOT NULL,
            delivery_id      TEXT NOT NULL UNIQUE,
            event_type       TEXT NOT NULL,
            payload_json     JSONB NOT NULL,
            trace_id         TEXT NOT NULL,
            status           TEXT NOT NULL DEFAULT 'PENDING',
            attempts         INT NOT NULL DEFAULT 0,
            max_attempts     INT NOT NULL DEFAULT 3,
            next_attempt_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            last_error       TEXT NOT NULL DEFAULT '',
            created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            updated_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        """
    )
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS outbound_dlq (
            id            BIGSERIAL PRIMARY KEY,
            tenant_id     TEXT NOT NULL,
            delivery_id   TEXT NOT NULL UNIQUE,
            event_kind    TEXT NOT NULL,
            payload_json  JSONB NOT NULL,
            attempts      INT NOT NULL DEFAULT 0,
            last_error    TEXT NOT NULL DEFAULT '',
            status        TEXT NOT NULL DEFAULT 'PENDING',
            created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            updated_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        """
    )
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS tenant_departments (
            id                BIGSERIAL PRIMARY KEY,
            tenant_id         TEXT NOT NULL,
            dept_code         TEXT NOT NULL,
            display_name      TEXT NOT NULL,
            description       TEXT NOT NULL DEFAULT '',
            seed_examples     JSONB NOT NULL DEFAULT '[]'::jsonb,
            centroid          VECTOR(384),
            sla_minutes       INT NOT NULL DEFAULT 240,
            approved_tickets  INT NOT NULL DEFAULT 0,
            created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            updated_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            UNIQUE (tenant_id, dept_code)
        );
        """
    )
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS tenant_sops (
            id           BIGSERIAL PRIMARY KEY,
            tenant_id    TEXT NOT NULL,
            sop_code     TEXT NOT NULL,
            dept_code    TEXT NOT NULL,
            title        TEXT NOT NULL,
            body_text    TEXT NOT NULL,
            sla_minutes  INT NOT NULL DEFAULT 240,
            version      TEXT NOT NULL DEFAULT 'v1.0',
            created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            updated_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            UNIQUE (tenant_id, sop_code)
        );
        """
    )
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS tenant_business_calendars (
            tenant_id       TEXT PRIMARY KEY,
            timezone_name   TEXT NOT NULL DEFAULT 'Asia/Kolkata',
            work_days_json  JSONB NOT NULL DEFAULT '[0,1,2,3,4]'::jsonb,
            start_hhmm      TEXT NOT NULL DEFAULT '09:00',
            end_hhmm        TEXT NOT NULL DEFAULT '18:00',
            holidays_json   JSONB NOT NULL DEFAULT '[]'::jsonb,
            updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        """
    )
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS csat_responses (
            id          BIGSERIAL PRIMARY KEY,
            tenant_id   TEXT NOT NULL,
            ticket_id   TEXT NOT NULL,
            rating      INT NOT NULL CHECK (rating BETWEEN 1 AND 5),
            nonce       TEXT NOT NULL UNIQUE,
            created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        """
    )
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS audit_events (
            id            BIGSERIAL PRIMARY KEY,
            tenant_id     TEXT NOT NULL,
            event_type    TEXT NOT NULL,
            actor_name    TEXT NOT NULL,
            summary       TEXT NOT NULL,
            prev_hash     TEXT NOT NULL,
            row_hash      TEXT NOT NULL,
            trace_id      TEXT,
            created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        """
    )

    # STRICT MULTI-TENANT ROW-LEVEL SECURITY ON EVERY DOMAIN TABLE
    for tbl in RLS_DOMAIN_TABLES:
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
    for tbl in reversed(RLS_DOMAIN_TABLES):
        op.execute(f"DROP POLICY IF EXISTS {tbl}_tenant_isolation ON {tbl};")
        op.execute(f"DROP TABLE IF EXISTS {tbl} CASCADE;")
