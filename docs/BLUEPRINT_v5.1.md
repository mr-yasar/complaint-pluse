# Complaint Pulse v5.1 — Locked Blueprint (Paste Google Doc v5.1 text below)

> **[PARTIAL — SECTION 5 LOCKED]**
>
> Section 5 (SQLite Relational Schema) is locked below. Paste remaining sections of the **Blueprint v5.1 specification Markdown** above or below as needed.

## 5. Complete SQLite Relational Schema (schema.sql)

```sql
PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;

-- 1. Authenticated Officers
CREATE TABLE officers (
    officer_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    username        TEXT NOT NULL UNIQUE,
    password_hash   TEXT NOT NULL,
    full_name       TEXT NOT NULL,
    role            TEXT NOT NULL CHECK (role IN ('OFFICER', 'ADMIN')),
    department      TEXT CHECK (department IN ('IT_ACCESS', 'NETWORK', 'APPLICATION', 'ALL')),
    is_active       INTEGER NOT NULL DEFAULT 1,
    created_at      TEXT NOT NULL DEFAULT (datetime('now'))
);

-- 2. Masked-Only Intake Queue (Sanitized Error Logging; No Raw Text Stored)
CREATE TABLE intake_queue (
    queue_id            INTEGER PRIMARY KEY AUTOINCREMENT,
    sender_hash         TEXT NOT NULL,
    masked_subject      TEXT NOT NULL,
    masked_body         TEXT NOT NULL,
    pii_redaction_count INTEGER NOT NULL DEFAULT 0,
    pii_types_json      TEXT NOT NULL DEFAULT '{}',
    source_type         TEXT NOT NULL CHECK (source_type IN (
                            'PUBLIC_ANONYMIZED', 'PUBLIC_SYNTHETIC',
                            'SYNTHETIC_CONTROLLED', 'MANUAL_UI'
                        )),
    status              TEXT NOT NULL DEFAULT 'PENDING' CHECK (status IN ('PENDING', 'PROCESSING', 'DONE', 'FAILED')),
    retry_count         INTEGER NOT NULL DEFAULT 0,
    error_class         TEXT,
    error_hash          TEXT,
    last_error_at       TEXT,
    created_at          TEXT NOT NULL DEFAULT (datetime('now')),
    processed_at        TEXT
);

-- 3. Ingested Email Registry (Spike-Safe Composite Deduplication Key)
CREATE TABLE emails_ingested (
    email_id            INTEGER PRIMARY KEY AUTOINCREMENT,
    queue_id            INTEGER UNIQUE REFERENCES intake_queue(queue_id),
    sender_hash         TEXT NOT NULL,
    content_sha256      TEXT NOT NULL,
    time_bucket         TEXT NOT NULL,
    received_at         TEXT NOT NULL,
    is_it               INTEGER NOT NULL CHECK (is_it IN (0, 1)),
    gatekeeper_prob     REAL NOT NULL CHECK (gatekeeper_prob BETWEEN 0.0 AND 1.0),
    source_type         TEXT NOT NULL CHECK (source_type IN (
                            'PUBLIC_ANONYMIZED', 'PUBLIC_SYNTHETIC',
                            'SYNTHETIC_CONTROLLED', 'MANUAL_UI'
                        )),
    pii_redaction_count INTEGER NOT NULL DEFAULT 0,
    UNIQUE (sender_hash, content_sha256, time_bucket)
);

-- 4. Fully Versioned Model & Decision Parameters
CREATE TABLE model_versions (
    model_version_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    version_tag             TEXT NOT NULL UNIQUE,
    embedding_model         TEXT NOT NULL,
    classifier_type         TEXT NOT NULL,
    calibrator_type         TEXT NOT NULL,
    clustering_k            INTEGER NOT NULL,
    alpha                   REAL NOT NULL,
    beta                    REAL NOT NULL,
    gamma                   REAL NOT NULL,
    tau_high                REAL NOT NULL,
    tau_margin              REAL NOT NULL,
    tau_multi               REAL NOT NULL,
    tau_conflict            REAL NOT NULL,
    tau_sop                 REAL NOT NULL,
    tau_novelty             REAL NOT NULL,
    rule_version            TEXT NOT NULL,
    val_macro_f1            REAL NOT NULL,
    val_aurc                REAL NOT NULL,
    val_ece                 REAL NOT NULL,
    is_active               INTEGER NOT NULL DEFAULT 0 CHECK (is_active IN (0, 1)),
    approved_by_officer_id  INTEGER REFERENCES officers(officer_id),
    deployed_at             TEXT NOT NULL DEFAULT (datetime('now')),
    CHECK (ABS((alpha + beta + gamma) - 1.0) < 0.001)
);

-- 5. Version-Bound K-Means++ Semantic Clusters
CREATE TABLE clusters (
    cluster_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    model_version_id    INTEGER NOT NULL REFERENCES model_versions(model_version_id),
    cluster_index       INTEGER NOT NULL,
    label_name          TEXT NOT NULL,
    status              TEXT NOT NULL CHECK (status IN ('VALIDATED', 'EMERGING_CANDIDATE', 'ARCHIVED')),
    dept_dist_json      TEXT NOT NULL,
    member_count        INTEGER NOT NULL DEFAULT 0,
    centroid_blob       BLOB NOT NULL,
    created_at          TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE (model_version_id, cluster_index)
);

-- 6. Active Masked IT Complaints
CREATE TABLE complaints (
    complaint_id            INTEGER PRIMARY KEY AUTOINCREMENT,
    email_id                INTEGER NOT NULL UNIQUE REFERENCES emails_ingested(email_id),
    masked_subject          TEXT NOT NULL,
    masked_body             TEXT NOT NULL,
    cluster_id              INTEGER REFERENCES clusters(cluster_id),
    max_centroid_sim        REAL NOT NULL,
    predicted_dept          TEXT NOT NULL CHECK (predicted_dept IN ('IT_ACCESS', 'NETWORK', 'APPLICATION')),
    final_dept              TEXT CHECK (final_dept IN ('IT_ACCESS', 'NETWORK', 'APPLICATION')),
    routing_status          TEXT NOT NULL CHECK (routing_status IN (
                                'AUTO_ROUTED', 'HUMAN_REVIEW', 'CONFLICT_FLAGGED',
                                'MULTI_ISSUE', 'EMERGING_CANDIDATE'
                            )),
    priority_level          TEXT NOT NULL CHECK (priority_level IN ('P1', 'P2', 'P3', 'P4')),
    priority_score          REAL NOT NULL CHECK (priority_score BETWEEN 0.0 AND 1.0),
    priority_breakdown_json TEXT NOT NULL,
    missing_evidence_flag   INTEGER NOT NULL DEFAULT 0 CHECK (missing_evidence_flag IN (0, 1)),
    ticket_status           TEXT NOT NULL DEFAULT 'OPEN' CHECK (ticket_status IN ('OPEN', 'IN_PROGRESS', 'RESOLVED')),
    assigned_officer_id     INTEGER REFERENCES officers(officer_id),
    created_at              TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at              TEXT NOT NULL DEFAULT (datetime('now'))
);

-- 7. Auditable Per-Complaint Routing Decisions
CREATE TABLE routing_decisions (
    decision_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    complaint_id        INTEGER NOT NULL REFERENCES complaints(complaint_id),
    model_version_id    INTEGER NOT NULL REFERENCES model_versions(model_version_id),
    p_scores_json       TEXT NOT NULL,
    s_scores_json       TEXT NOT NULL,
    r_scores_json       TEXT NOT NULL,
    rule_hits_json      TEXT NOT NULL,
    crs_scores_json     TEXT NOT NULL,
    triggered_gate      TEXT NOT NULL,
    routing_reason      TEXT NOT NULL,
    decided_at          TEXT NOT NULL DEFAULT (datetime('now'))
);

-- 8. Guarded Rolling Z-Score Spike Alerts
CREATE TABLE spike_alerts (
    alert_id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    cluster_id                  INTEGER NOT NULL REFERENCES clusters(cluster_id),
    window_start                TEXT NOT NULL,
    window_end                  TEXT NOT NULL,
    unique_sender_count         INTEGER NOT NULL,
    raw_email_count             INTEGER NOT NULL,
    baseline_mean               REAL NOT NULL,
    baseline_std                REAL NOT NULL,
    z_score                     REAL NOT NULL,
    status                      TEXT NOT NULL DEFAULT 'OPEN' CHECK (status IN ('OPEN', 'ACKNOWLEDGED', 'RESOLVED', 'FALSE_POSITIVE')),
    acknowledged_by_officer_id  INTEGER REFERENCES officers(officer_id),
    created_at                  TEXT NOT NULL DEFAULT (datetime('now'))
);

-- 9. Versioned Standard Operating Procedures (15 SOPs: 12 Active + 3 Expired)
CREATE TABLE sops (
    sop_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    department      TEXT NOT NULL CHECK (department IN ('IT_ACCESS', 'NETWORK', 'APPLICATION')),
    title           TEXT NOT NULL,
    content         TEXT NOT NULL,
    version         TEXT NOT NULL,
    effective_date  TEXT NOT NULL,
    expiry_date     TEXT NOT NULL,
    is_approved     INTEGER NOT NULL DEFAULT 0 CHECK (is_approved IN (0, 1)),
    embedding_blob  BLOB NOT NULL,
    updated_at      TEXT NOT NULL DEFAULT (datetime('now')),
    CHECK (expiry_date >= effective_date)
);

-- 10. Evidence-Gated Deterministic Reply Drafts (Links SOP ID + Version)
CREATE TABLE reply_drafts (
    draft_id                INTEGER PRIMARY KEY AUTOINCREMENT,
    complaint_id            INTEGER NOT NULL REFERENCES complaints(complaint_id),
    sop_id                  INTEGER REFERENCES sops(sop_id),
    sop_version             TEXT,
    similarity_score        REAL NOT NULL,
    draft_mode              TEXT NOT NULL CHECK (draft_mode IN ('TEMPLATE_GROUNDED', 'ABSTAINED_SAFE')),
    draft_text              TEXT NOT NULL,
    officer_approved        INTEGER NOT NULL DEFAULT 0 CHECK (officer_approved IN (0, 1)),
    approved_by_officer_id  INTEGER REFERENCES officers(officer_id),
    created_at              TEXT NOT NULL DEFAULT (datetime('now'))
);

-- 11. Append-Only Immutable Audit Trail (Protected by SQLite Triggers)
CREATE TABLE audit_logs (
    log_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    complaint_id    INTEGER NOT NULL REFERENCES complaints(complaint_id),
    officer_id      INTEGER NOT NULL REFERENCES officers(officer_id),
    action_type     TEXT NOT NULL,
    old_value       TEXT,
    new_value       TEXT,
    reason          TEXT NOT NULL,
    timestamp       TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TRIGGER trg_audit_logs_no_update
BEFORE UPDATE ON audit_logs
BEGIN
    SELECT RAISE(ABORT, 'audit_logs is append-only: UPDATE forbidden');
END;

CREATE TRIGGER trg_audit_logs_no_delete
BEFORE DELETE ON audit_logs
BEGIN
    SELECT RAISE(ABORT, 'audit_logs is append-only: DELETE forbidden');
END;

-- 12. Officer Corrections Queue (Retained for Governance & Conditional Retraining)
CREATE TABLE feedback_queue (
    feedback_id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    complaint_id                INTEGER NOT NULL REFERENCES complaints(complaint_id),
    officer_id                  INTEGER NOT NULL REFERENCES officers(officer_id),
    corrected_dept              TEXT CHECK (corrected_dept IN ('IT_ACCESS', 'NETWORK', 'APPLICATION')),
    corrected_priority          TEXT CHECK (corrected_priority IN ('P1', 'P2', 'P3', 'P4')),
    used_for_retraining         INTEGER NOT NULL DEFAULT 0 CHECK (used_for_retraining IN (0, 1)),
    retrained_model_version_id  INTEGER REFERENCES model_versions(model_version_id),
    created_at                  TEXT NOT NULL DEFAULT (datetime('now'))
);

-- 13. Operational & Cluster PSI Drift Snapshots
CREATE TABLE drift_snapshots (
    snapshot_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    model_version_id    INTEGER NOT NULL REFERENCES model_versions(model_version_id),
    window_end          TEXT NOT NULL,
    sample_size         INTEGER NOT NULL,
    override_rate       REAL NOT NULL,
    mean_crs_confidence REAL NOT NULL,
    novelty_rate        REAL NOT NULL,
    cluster_psi         REAL NOT NULL,
    drift_status        TEXT NOT NULL CHECK (drift_status IN ('NORMAL', 'OPERATIONAL_WARNING', 'CLUSTER_PSI_WARNING')),
    created_at          TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX idx_intake_status ON intake_queue(status, created_at);
CREATE INDEX idx_emails_dedup ON emails_ingested(sender_hash, content_sha256, time_bucket);
CREATE INDEX idx_complaints_routing ON complaints(routing_status, predicted_dept);
CREATE INDEX idx_complaints_cluster_time ON complaints(cluster_id, created_at);
CREATE UNIQUE INDEX idx_one_active_model ON model_versions(is_active) WHERE is_active = 1;
```
