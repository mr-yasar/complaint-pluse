"""Real-Time 6-Department Enterprise Core (Migrations, NLP Router, Clustering, SOPs, Spikes & Audit Events).

Preserves all frozen core/ and core/v2/ artifacts and SHA-256 manifests untouched.
Runs 100% locally on CPU using existing all-MiniLM-L6-v2 embedder + deterministic safety rules.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import time
import uuid
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np

from api.crypto_vault import (
    blind_index_pii,
    build_sender_aad,
    encrypt_pii,
    migrate_encrypt_plaintext_pii,
    safe_decrypt_sender,
)
from api.resilience import aggregate_ttl_cache, bridge_circuit_breaker
from api.text_normalizer import normalize_complaint
from api.security import (
    backfill_missing_audit_hashes,
    compute_audit_row_hash,
    detect_and_sanitize_adversarial,
    ensure_security_tables,
    sanitize_attachment_name,
    sign_bridge_payload_v2,
    validate_bridge_url,
)
from core.db_ops import execute_write_with_retry
from core.embedder import MiniLMEmbedder, deserialize_vector_blob, serialize_vector_blob
from core.pii_masker import mask_text

ENTERPRISE_DEPTS: tuple[str, ...] = (
    "IT_ACCESS",
    "NETWORK",
    "APPLICATION",
    "SECURITY",
    "PAYMENT",
    "NON_IT",
)

DEPT_DISPLAY_NAMES: dict[str, str] = {
    "IT_ACCESS": "IT Access & Identity",
    "NETWORK": "Network & Connectivity",
    "APPLICATION": "Application & Software",
    "SECURITY": "Security & InfoSec",
    "PAYMENT": "Payment & Billing",
    "NON_IT": "Non-IT (HR & Facilities)",
    "UNASSIGNED": "Needs Review (Out-of-Domain)",
}

DEPT_SHORT_NAMES: dict[str, str] = {
    "IT_ACCESS": "IT Access",
    "NETWORK": "Network",
    "APPLICATION": "Application",
    "SECURITY": "Security",
    "PAYMENT": "Payment",
    "NON_IT": "Non-IT",
    "UNASSIGNED": "Out-of-Domain",
}

ROLE_DISPLAY_NAMES: dict[str, str] = {
    "ROLE_TRIAGE_ADMIN": "System Admin",
    "ROLE_IT_ACCESS": "IT Access Officer",
    "ROLE_NETWORK": "Network Officer",
    "ROLE_APPLICATION": "Application Officer",
    "ROLE_SECURITY": "Security Officer",
    "ROLE_PAYMENT": "Payment Officer",
    "ROLE_NON_IT": "Non-IT Officer",
}

# Maps 6 enterprise depts into the 3 legacy CHECK-constrained departments inside complaints table
LEGACY_DEPT_MAP: dict[str, str] = {
    "IT_ACCESS": "IT_ACCESS",
    "NETWORK": "NETWORK",
    "APPLICATION": "APPLICATION",
    "SECURITY": "IT_ACCESS",
    "PAYMENT": "APPLICATION",
    "NON_IT": "APPLICATION",
    "UNASSIGNED": "UNASSIGNED",
}

PRIORITY_RANK: dict[str, int] = {"P1": 1, "P2": 2, "P3": 3, "P4": 4}
SLA_BY_PRIORITY: dict[str, int] = {"P1": 15, "P2": 60, "P3": 240, "P4": 480}

_ENTERPRISE_DDL: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS audit_events (
        id            INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp     TEXT NOT NULL,
        actor_name    TEXT NOT NULL,
        actor_role    TEXT NOT NULL,
        event_type    TEXT NOT NULL,
        target_id     TEXT,
        target_dept   TEXT,
        outcome       TEXT NOT NULL CHECK (outcome IN ('SUCCESS', 'BLOCKED', 'FAILED')),
        summary       TEXT NOT NULL,
        metadata_json TEXT NOT NULL DEFAULT '{}',
        reversible    INTEGER NOT NULL DEFAULT 0 CHECK (reversible IN (0, 1)),
        rolled_back   INTEGER NOT NULL DEFAULT 0 CHECK (rolled_back IN (0, 1))
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_audit_events_ts ON audit_events(timestamp DESC, id DESC);",
    "CREATE INDEX IF NOT EXISTS idx_audit_events_type ON audit_events(event_type, timestamp DESC);",
    """
    CREATE TABLE IF NOT EXISTS auth_login_events (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp   TEXT NOT NULL,
        username    TEXT NOT NULL,
        actor_name  TEXT NOT NULL,
        actor_role  TEXT NOT NULL,
        department  TEXT,
        outcome     TEXT NOT NULL,
        reason      TEXT NOT NULL DEFAULT 'login_ok'
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_auth_logins_ts ON auth_login_events(timestamp DESC, id DESC);",
    """
    CREATE TABLE IF NOT EXISTS enterprise_clusters (
        cluster_key       TEXT PRIMARY KEY,
        department        TEXT NOT NULL,
        label             TEXT NOT NULL,
        summary           TEXT NOT NULL,
        dominant_priority TEXT NOT NULL DEFAULT 'P3',
        keywords_json     TEXT NOT NULL DEFAULT '[]',
        centroid_blob     BLOB NOT NULL,
        ticket_count      INTEGER NOT NULL DEFAULT 0,
        created_at        TEXT NOT NULL,
        updated_at        TEXT NOT NULL
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_ent_clusters_dept ON enterprise_clusters(department, ticket_count DESC);",
    """
    CREATE TABLE IF NOT EXISTS ticket_enterprise_meta (
        complaint_id          INTEGER PRIMARY KEY,
        ticket_code           TEXT NOT NULL,
        sender_original       TEXT NOT NULL DEFAULT 'Unknown Sender',
        sender_masked         TEXT NOT NULL DEFAULT '[EMAIL]',
        predicted_dept        TEXT NOT NULL,
        final_dept            TEXT NOT NULL,
        routing_status        TEXT NOT NULL DEFAULT 'AUTO_ROUTED',
        routing_confidence    REAL NOT NULL DEFAULT 0.0,
        routing_mode          TEXT NOT NULL DEFAULT 'Auto',
        priority_level        TEXT NOT NULL DEFAULT 'P3',
        priority_score        REAL NOT NULL DEFAULT 0.5,
        cluster_key           TEXT,
        cluster_label         TEXT NOT NULL DEFAULT 'Unclustered Issue',
        cluster_keywords_json TEXT NOT NULL DEFAULT '[]',
        ticket_status         TEXT NOT NULL DEFAULT 'New',
        security_hold         INTEGER NOT NULL DEFAULT 0 CHECK (security_hold IN (0, 1)),
        active_weights_json   TEXT NOT NULL DEFAULT '{}',
        p_scores_json         TEXT NOT NULL DEFAULT '{}',
        s_scores_json         TEXT NOT NULL DEFAULT '{}',
        r_scores_json         TEXT NOT NULL DEFAULT '{}',
        crs_scores_json       TEXT NOT NULL DEFAULT '{}',
        ood_score             REAL NOT NULL DEFAULT 0.0,
        nearest_centroid_cos  REAL NOT NULL DEFAULT 0.0,
        sop_id                TEXT,
        sop_version           TEXT,
        sop_decision          TEXT,
        sop_citations_json    TEXT NOT NULL DEFAULT '[]',
        sop_preconditions_json TEXT NOT NULL DEFAULT '[]',
        sop_verification_json TEXT NOT NULL DEFAULT '[]',
        sop_rollback_json     TEXT NOT NULL DEFAULT '[]',
        sla_target_minutes    INTEGER NOT NULL DEFAULT 240,
        received_at           TEXT NOT NULL,
        updated_at            TEXT NOT NULL,
        is_deleted            INTEGER NOT NULL DEFAULT 0 CHECK (is_deleted IN (0, 1)),
        latency_ms            REAL NOT NULL DEFAULT 0.0,
        source_channel        TEXT NOT NULL DEFAULT 'LIVE_API'
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_ent_meta_dept ON ticket_enterprise_meta(is_deleted, final_dept, received_at DESC);",
    "CREATE INDEX IF NOT EXISTS idx_ent_meta_cluster ON ticket_enterprise_meta(is_deleted, cluster_key);",
    """
    CREATE TABLE IF NOT EXISTS enterprise_spikes (
        spike_id        INTEGER PRIMARY KEY AUTOINCREMENT,
        department      TEXT NOT NULL,
        cluster_key     TEXT NOT NULL,
        cluster_label   TEXT NOT NULL,
        ticket_count    INTEGER NOT NULL,
        window_minutes  INTEGER NOT NULL DEFAULT 60,
        severity        TEXT NOT NULL,
        z_score         REAL NOT NULL DEFAULT 0.0,
        started_at      TEXT NOT NULL,
        ticket_ids_json TEXT NOT NULL DEFAULT '[]',
        status          TEXT NOT NULL DEFAULT 'ACTIVE',
        trigger_mode    TEXT NOT NULL DEFAULT 'BURST',
        acknowledged_by TEXT,
        note            TEXT,
        updated_at      TEXT NOT NULL
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_ent_spikes_status ON enterprise_spikes(status, updated_at DESC);",
)

# Multi-prototype semantic anchors for CPU all-MiniLM-L6-v2 6-department routing
_DEPT_PROTOTYPES: dict[str, tuple[str, ...]] = {
    "IT_ACCESS": (
        "SSO login error, SAML assertion invalid, Okta MFA authenticator reset, new phone 2FA token code missing",
        "Active Directory account locked out, password expired reset, Windows domain login unlock request",
        "Requesting shared mailbox access, RBAC role permission grant, laptop provisioning, Confluence or repo access",
    ),
    "NETWORK": (
        "Corporate VPN disconnecting, AnyConnect IPSec gateway not responding, remote workforce cannot connect",
        "Office Wi-Fi keeps dropping, 802.1X RADIUS authentication failed, slow LAN ethernet connection",
        "Firewall blocking outbound port 8443, internal DNS server not found, cannot resolve intranet hostnames",
    ),
    "APPLICATION": (
        "ERP or CRM web application throwing HTTP 502 Bad Gateway 503 service unavailable or ORA-01017 database error",
        "Outlook email client crashes closing itself when opening Excel attachments, SaaS desktop bug",
        "Order service timing out, database connection pool exhausted, stuck API deployment glitch or dashboard export failure",
    ),
    "SECURITY": (
        "Ransomware malware files encrypted with .lockd extension, READ_ME_TO_RECOVER crypto ransom note on shared drive",
        "Phishing suspicious login alert from unknown foreign country, unauthorized MFA prompt, hacked account takeover",
        "Credential leak password exposure, PII customer data breach, unauthorized bank account emails sent from Sent folder",
    ),
    "PAYMENT": (
        "Salary credit delayed, December payroll batch stuck in progress, bank file payout failed, employee reimbursement overdue",
        "Payment gateway transaction failed, card checkout HTTP 500 billing error, double charged refund pending",
        "Vendor invoice discrepancy, billing period mismatch, purchase order payout approval, accounts payable error",
    ),
    "NON_IT": (
        "Casual leave request, vacation PTO dates, HR policy question, experience letter or onboarding documentation",
        "Broken office chair armrest, air conditioning AC too hot, workstation desk maintenance, conference room facilities",
        "Cafeteria lunch preferences, basement parking closed, office transport shuttle bus, physical ID badge card replacement",
    ),
}

# Domain keyword rule banks (linear-time lowercase substring checks)
_DEPT_RULES: dict[str, tuple[tuple[str, float], ...]] = {
    "SECURITY": (
        ("ransomware", 1.0),
        (".lockd", 1.0),
        ("read_me_to_recover", 1.0),
        ("payment in crypto", 0.95),
        ("ransom note", 1.0),
        ("phishing", 0.95),
        ("malware", 0.95),
        ("trojan", 0.9),
        ("suspicious login", 0.9),
        ("country i've never been", 0.9),
        ("someone else is logging", 0.95),
        ("unauthorized access", 0.95),
        ("account takeover", 0.95),
        ("did not write those", 0.85),
        ("new bank account", 0.8),
        ("credential leak", 0.95),
        ("data breach", 0.95),
        ("pii exposure", 0.95),
        ("compromised", 0.85),
        ("security breach", 0.95),
    ),
    "PAYMENT": (
        ("salary", 0.9),
        ("payroll", 0.95),
        ("bank file", 0.85),
        ("reimbursement", 0.95),
        ("invoice", 0.9),
        ("billing", 0.85),
        ("payment gateway", 1.0),
        ("payment failed", 0.95),
        ("failed transaction", 0.95),
        ("vendor payout", 0.95),
        ("double charged", 0.95),
        ("refund", 0.9),
        ("discrepancy", 0.65),
        ("salaries slip", 0.9),
        ("transaction id", 0.75),
        ("upi", 0.75),
        ("neft", 0.85),
        ("rtgs", 0.85),
        ("settlement", 0.75),
        ("po number", 0.6),
    ),
    "NON_IT": (
        ("casual leave", 0.95),
        ("annual leave", 0.95),
        ("sick leave", 0.95),
        ("apply for leave", 0.95),
        ("leave on ", 0.85),
        ("pto", 0.8),
        ("broken chair", 0.95),
        ("chair at my workstation", 0.95),
        ("cracked armrest", 0.9),
        ("facilities", 0.85),
        ("air conditioning", 0.9),
        ("office ac", 0.95),
        ("ac not working", 0.95),
        ("cafeteria", 0.9),
        ("lunch", 0.75),
        ("basement parking", 0.95),
        ("parking", 0.8),
        ("townhall", 0.85),
        ("transport shuttle", 0.9),
        ("id card", 0.75),
        ("hr policy", 0.9),
        ("experience letter", 0.9),
        ("wedding", 0.7),
        ("housekeeping", 0.85),
        ("cleaning crew", 0.75),
    ),
    "IT_ACCESS": (
        ("mfa", 0.85),
        ("authenticator", 0.9),
        ("6 digit code", 0.85),
        ("totp", 0.9),
        ("okta", 0.8),
        ("sso", 0.85),
        ("saml", 0.95),
        ("password expired", 0.9),
        ("reset my password", 0.9),
        ("locked out", 0.9),
        ("account is locked", 0.95),
        ("unlock", 0.75),
        ("shared mailbox", 0.9),
        ("send-as access", 0.9),
        ("permission", 0.65),
        ("rbac", 0.9),
        ("role isn't assigned", 0.85),
        ("active directory", 0.8),
        ("windows login", 0.85),
    ),
    "NETWORK": (
        ("vpn", 0.9),
        ("anyconnect", 0.95),
        ("ipsec", 0.95),
        ("wi-fi", 0.9),
        ("wifi", 0.9),
        ("802.1x", 0.95),
        ("radius", 0.9),
        ("firewall", 0.9),
        ("port 8443", 0.95),
        ("outbound 8443", 0.95),
        ("dns", 0.9),
        ("server not found", 0.85),
        ("not resolving", 0.9),
        ("lan", 0.7),
        ("switch port", 0.85),
        ("packet loss", 0.9),
        ("gateway not responding", 0.95),
        ("network cable", 0.75),
    ),
    "APPLICATION": (
        ("502 bad gateway", 0.95),
        ("502/503", 0.95),
        ("503 service", 0.9),
        ("erp", 0.85),
        ("crm", 0.7),
        ("outlook closes", 0.95),
        ("outlook just disappears", 0.95),
        ("connection pool", 0.95),
        ("ora-", 0.95),
        ("stack trace", 0.9),
        ("deployment", 0.75),
        ("timesheet app", 0.85),
        ("project tracker", 0.8),
        ("webmail", 0.6),
        ("order service", 0.9),
        ("order management app", 0.9),
        ("stuck sessions", 0.85),
        ("jira", 0.8),
        ("dashboard", 0.55),
        ("bug", 0.65),
        ("crashes", 0.8),
    ),
}

# Grounded Enterprise SOP Playbooks across all 6 departments (adds SECURITY, PAYMENT, NON_IT!)
ENTERPRISE_SOPS: dict[str, list[dict[str, Any]]] = {
    "SECURITY": [
        {
            "sop_id": "SOP-SEC-01",
            "version": "2.0",
            "title": "Ransomware & Malware Host Containment",
            "keywords": ["ransom", "lockd", "encrypt", "crypto", "malware", "recover", "shared drive"],
            "security_hold": True,
            "sla_minutes": 15,
            "preconditions": [
                "Do NOT shut down or wipe the affected endpoint (preserve volatile memory forensics).",
                "Confirm host remains disconnected from corporate LAN, Wi-Fi, and mapped team drives.",
            ],
            "steps": [
                ("S1", "Isolate the endpoint IP at the switch/NAC layer and revoke active Kerberos/VPN sessions immediately."),
                ("S2", "Freeze write permissions on affected shared drives and verify immutable snapshot backups."),
                ("S3", "Open a P1 SOC Incident Bridge and notify CISO / IR Lead before any recovery actions."),
            ],
            "verification": [
                "Confirm zero outbound command-and-control beacons in firewall telemetry.",
                "Validate clean shadow copy integrity prior to restoration.",
            ],
            "rollback": [
                "Keep endpoint quarantined until full EDR forensic clearance is signed off.",
            ],
        },
        {
            "sop_id": "SOP-SEC-02",
            "version": "2.0",
            "title": "Account Takeover, Phishing & Credential Leak Response",
            "keywords": ["phishing", "suspicious", "country", "logging", "mfa", "bank", "leak", "unauthorized", "password"],
            "security_hold": True,
            "sla_minutes": 15,
            "preconditions": [
                "Do NOT reply to external suspicious addresses or forward unredacted credentials.",
                "Verify caller identity over an out-of-band corporate channel before restoring access.",
            ],
            "steps": [
                ("S1", "Disable the compromised account, revoke all active refresh tokens/SSO sessions, and quarantine outbound emails."),
                ("S2", "Force password rotation, wipe unverified MFA factors, and inspect mail forwarding/inbox rules."),
                ("S3", "Escalate to SOC Tier 2 to notify affected clients and trace source IP telemetry."),
            ],
            "verification": [
                "Confirm zero rogue OAuth grants or suspicious sign-in logs remain active.",
                "Require fresh MFA re-enrollment under manager approval.",
            ],
            "rollback": [
                "Maintain account lock until SOC confirms credential hygiene and client notification.",
            ],
        },
    ],
    "PAYMENT": [
        {
            "sop_id": "SOP-PAY-01",
            "version": "1.2",
            "title": "Payroll Batch & Salary Disbursement Delay",
            "keywords": ["salary", "payroll", "batch", "bank file", "stipend", "slip", "disbursement"],
            "security_hold": False,
            "sla_minutes": 120,
            "preconditions": [
                "Do NOT cancel an in-progress payroll batch manually (prevents duplicate bank disbursements).",
                "Confirm payroll cutoff window and batch reference ID with Finance Controller.",
            ],
            "steps": [
                ("S1", "Inspect payroll job queue locks and database batch execution logs at the stalled checkpoint."),
                ("S2", "Coordinate with Finance Ops to verify partial disbursement status against bank reconciliation ledger."),
                ("S3", "Resume or safely re-run the idempotent batch before bank upload cutoff and publish ETA to Payroll."),
            ],
            "verification": [
                "Confirm bank upload receipt checksum matches total employee headcount and net payout.",
                "Notify Payroll Lead with signed batch completion timestamp.",
            ],
            "rollback": [
                "Halt outbound bank file transmission immediately if reconciliation mismatch exceeds zero.",
            ],
        },
        {
            "sop_id": "SOP-PAY-02",
            "version": "1.1",
            "title": "Payment Gateway, Invoice & Vendor Payout Discrepancy",
            "keywords": ["payment", "gateway", "invoice", "billing", "refund", "reimbursement", "vendor", "payout", "transaction"],
            "security_hold": False,
            "sla_minutes": 180,
            "preconditions": [
                "Verify invoice PO match and redact full bank account/card numbers before escalation.",
                "Confirm transaction ID exists in payment processor settlement report.",
            ],
            "steps": [
                ("S1", "Cross-check gateway error codes, settlement logs, and duplicate idempotency records."),
                ("S2", "Route billing-period or PO mismatch to Procurement for written sign-off prior to payout release."),
                ("S3", "Initiate verified refund/re-dispatch or schedule next clearing window and update requester."),
            ],
            "verification": [
                "Confirm updated transaction state reads SETTLED or REFUNDED in ledger.",
                "Attach redacted reconciliation reference to ticket.",
            ],
            "rollback": [
                "Place vendor payout on manual hold if Procurement approval is missing or disputed.",
            ],
        },
    ],
    "NON_IT": [
        {
            "sop_id": "SOP-NONIT-01",
            "version": "1.0",
            "title": "HR Policy, Leave Request & Employee Records",
            "keywords": ["leave", "vacation", "pto", "hr", "policy", "letter", "wedding", "townhall", "onboarding"],
            "security_hold": False,
            "sla_minutes": 480,
            "preconditions": [
                "Confirm requester employee record and reporting manager coverage note.",
                "Never include personal medical or private family documents in public threads.",
            ],
            "steps": [
                ("S1", "Acknowledge the employee request and verify leave balance / policy eligibility inside HRMS."),
                ("S2", "Route to reporting manager for formal coverage confirmation and update attendance ledger."),
                ("S3", "Send written confirmation of approved dates or requested HR document timeline."),
            ],
            "verification": [
                "Verify HRMS status reflects updated balance and backup contact.",
            ],
            "rollback": [
                "Allow requester to withdraw or amend dates prior to payroll lock cutoff.",
            ],
        },
        {
            "sop_id": "SOP-NONIT-02",
            "version": "1.0",
            "title": "Facilities, AC, Seating & Office Maintenance",
            "keywords": ["chair", "ac", "air conditioning", "desk", "parking", "cafeteria", "lunch", "seat", "maintenance", "badge"],
            "security_hold": False,
            "sla_minutes": 480,
            "preconditions": [
                "Record exact floor, wing, and workstation seat code before dispatching vendor/staff.",
            ],
            "steps": [
                ("S1", "Log a Facilities work order referencing the floor/seat location and safety risk level."),
                ("S2", "Assign onsite maintenance technician or furniture swap from inventory store."),
                ("S3", "Notify employee with scheduled replacement/repair window and confirm safe resolution."),
            ],
            "verification": [
                "Confirm requester inspects repaired fixture or replacement chair and closes ticket.",
            ],
            "rollback": [
                "Provide temporary alternate workstation immediately if replacement part is backordered.",
            ],
        },
    ],
    "IT_ACCESS": [
        {
            "sop_id": "SOP-ACC-102",
            "version": "2.0",
            "title": "MFA, SSO & Account Access Provisioning",
            "keywords": ["mfa", "authenticator", "sso", "saml", "password", "locked", "unlock", "mailbox", "access", "permission", "role"],
            "security_hold": False,
            "sla_minutes": 60,
            "preconditions": [
                "Verify caller identity via secondary corporate channel or manager approval.",
                "Confirm zero active SOC security hold on the account.",
            ],
            "steps": [
                ("S1", "Revoke stale MFA factors or clear bad-password lockouts in the Identity Provider console."),
                ("S2", "Issue time-bound enrollment link or apply approved least-privilege RBAC/mailbox group."),
                ("S3", "Verify fresh sign-in / SAML handshake completes cleanly across target enterprise app."),
            ],
            "verification": [
                "Confirm account stays unlocked and MFA challenge succeeds in under 10 seconds.",
            ],
            "rollback": [
                "Re-lock account or revoke temporary grant immediately if anomalous sign-in events appear.",
            ],
        },
    ],
    "NETWORK": [
        {
            "sop_id": "SOP-NET-101",
            "version": "2.0",
            "title": "VPN, Wi-Fi, DNS & Firewall Diagnostics",
            "keywords": ["vpn", "anyconnect", "wi-fi", "wifi", "radius", "802.1x", "dns", "firewall", "8443", "resolving", "network"],
            "security_hold": False,
            "sla_minutes": 60,
            "preconditions": [
                "Confirm whether impact is single-user or multi-user across branch subnet/floors.",
                "Verify no planned network maintenance window is active.",
            ],
            "steps": [
                ("S1", "Inspect VPN concentrator / RADIUS auth / internal DNS resolver health and error counters."),
                ("S2", "Validate firewall ACL egress rule (e.g., approved vendor port) and DHCP lease pool headroom."),
                ("S3", "Restart degraded service node or restore clean route and confirm connectivity from affected subnet."),
            ],
            "verification": [
                "Confirm sustained packet delivery, hostname resolution, and 0 auth-failure loops over 10 minutes.",
            ],
            "rollback": [
                "Revert firewall ACL change or fail back to secondary gateway immediately if latency spikes.",
            ],
        },
    ],
    "APPLICATION": [
        {
            "sop_id": "SOP-APP-101",
            "version": "2.0",
            "title": "Enterprise App, ERP/CRM & Client Crash Remediation",
            "keywords": ["erp", "crm", "502", "503", "outlook", "attachment", "connection pool", "timeout", "ora-", "crash", "bug", "app"],
            "security_hold": False,
            "sla_minutes": 60,
            "preconditions": [
                "Capture redacted HTTP status / error code and confirm affected business workflow.",
                "Do NOT perform destructive database restarts before collecting stuck-session snapshots.",
            ],
            "steps": [
                ("S1", "Inspect upstream gateway health, app pod saturation, and DB connection pool wait queues."),
                ("S2", "Identify stuck database sessions or offending client add-in/patch and apply targeted mitigation."),
                ("S3", "Execute smoke transaction on ERP/CRM/client workflow and confirm HTTP 200 responses."),
            ],
            "verification": [
                "Verify error rate stays below 0.5% and p95 latency returns to normal baseline.",
            ],
            "rollback": [
                "Roll back recent release artifact or restore previous safe add-in configuration if errors persist.",
            ],
        },
    ],
}

_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "have", "has", "had", "not",
        "but", "are", "was", "were", "been", "will", "would", "can", "could", "should",
        "please", "help", "team", "hello", "hi", "hey", "thanks", "thank", "regards",
        "need", "needs", "all", "our", "your", "you", "they", "them", "their", "just",
        "into", "about", "after", "before", "when", "what", "which", "who", "also",
        "still", "only", "very", "more", "some", "any", "get", "got", "one", "two",
        "three", "now", "today", "tomorrow", "yesterday", "week", "morning", "afternoon",
        "evening", "since", "email", "mail", "sent", "dear", "notice", "confidential",
    }
)

_NEGATED_URGENCY_PATTERNS: tuple[str, ...] = (
    "no longer urgent",
    "disregard my earlier",
    "false alarm",
    "wasn't an outage",
    "was not an outage",
    "not an outage",
    "nothing to action",
    "no need to call",
    "already resolved",
    "back up and i was able",
    "no impact on production",
    "just logging this for records",
    "tabletop fire drill",
    "planned dr",
    "maintenance drill",
)

_P1_SECURITY_PATTERNS: tuple[str, ...] = (
    "ransomware",
    ".lockd",
    "read_me_to_recover",
    "payment in crypto",
    "ransom note",
    "someone else is logging",
    "country i've never been",
    "did not write those",
    "new bank account",
    "account takeover",
    "unauthorized access",
    "data breach",
    "credential leak",
)

_P1_OUTAGE_PATTERNS: tuple[str, ...] = (
    "whole remote workforce",
    "everyone working remotely",
    "all of finance",
    "502/503",
    "502 bad gateway",
    "entire company",
    "half the company",
    "whole devops team",
    "pipelines are failing",
    "top priority",
    "cannot raise pos",
    "year-end close",
    "salaries slip",
    "bank file has to be uploaded",
    "connection pool",
    "all floors",
)

_TEMP_PW_RE = re.compile(
    r"(?i)\b(password|passwd|passcode|temp\s+pw|temporary\s+password)\b([^.\n]{0,48}?\b(?:was|is|:|=)\s+)([A-Za-z0-9@#$%^&*!._-]{6,32})"
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_WORD_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]{2,}")

# Cached normalized 6-dept prototype centroids keyed by embedder id
_PROTO_CACHE: dict[int, dict[str, np.ndarray]] = {}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def format_ticket_code(complaint_id: int) -> str:
    return f"#CP-{int(complaint_id):03d}"


# --- v3.7 Dual-Audience Sanitizer, First-Name Personalization & Live SLA Metadata ---

_SOP_GUIDANCE_CACHE: dict[str, dict[str, Any]] | None = None
_CIT_TAG_RE = re.compile(r"\[\s*CIT\s*:[^\]]*\]\s*", re.I)
_INTERNAL_PHRASE_RES: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)Please\s+(?:verify|review)\s+the\s+(?:recommended\s+)?steps\s+above\s+before\s+approving\s+and\s+sending\.?"),
    re.compile(r"(?i)[^.\n]*\bbefore\s+approving\s+and\s+sending\b[^.\n]*\.?"),
    re.compile(r"(?i)SECURITY\s+HOLD:\s*Human\s+SOC\s+acknowledgement\s+is\s+required\s+before\s+sending\s+this\s+response\.?"),
    re.compile(r"(?i)\[\s*SECURITY_HOLD_ESCALATION\s*\]\s*"),
    re.compile(r"(?i)[^.\n]*\bHR\s+directory\s+photo\s+match\b[^.\n]*\.?"),
    re.compile(r"(?i)Verify\s+employee\s+identity\s+via\s+HR\s+directory[^.\n]*\.?"),
    re.compile(r"(?i)Recommended\s+Action\s+Steps\s*:\s*"),
    re.compile(r"(?i)HUMAN\s+ACKNOWLEDGEMENT\s+REQUIRED\s+before\s+any\s+outbound\s+reply\.?"),
)
_PII_PRIORITY_SLA_FALLBACK: dict[str, int] = {"P1": 60, "P2": 240, "P3": 480, "P4": 1440}


def load_sop_guidance_map() -> dict[str, dict[str, Any]]:
    global _SOP_GUIDANCE_CACHE
    if _SOP_GUIDANCE_CACHE is not None:
        return _SOP_GUIDANCE_CACHE
    from pathlib import Path

    out: dict[str, dict[str, Any]] = {}
    kb = Path(__file__).resolve().parent.parent / "data" / "sop_kb_v3_6dept.json"
    if kb.is_file():
        data = json.loads(kb.read_text(encoding="utf-8"))
        for s in data.get("sops", []):
            sid = str(s.get("sop_id") or "")
            if sid:
                out[sid] = s
    _SOP_GUIDANCE_CACHE = out
    return out


def extract_sender_first_name(sender_raw: str | None) -> str | None:
    """Safely extract employee first name server-side for warm reply personalization."""
    raw = str(sender_raw or "").strip()
    if not raw or raw.lower() in ("unknown", "unknown sender"):
        return None
    # Format: "Meera Krishnan <meera.krishnan@nexora.example>"
    if "<" in raw:
        name_part = raw.split("<", 1)[0].strip().strip('"')
        if name_part:
            first = re.split(r"[\s._-]+", name_part)[0]
            if first.isalpha() and len(first) >= 2:
                return first.capitalize()
    # Format: "meera.krishnan@nexora.example"
    m = _EMAIL_RE.search(raw)
    if m:
        local = m.group(0).split("@", 1)[0]
        parts = [p for p in re.split(r"[._+-]+", local) if p.isalpha() and len(p) >= 2 and p.lower() not in ("emp", "qa", "user", "test", "admin", "info", "support", "hr")]
        if parts:
            return parts[0].capitalize()
    tok = re.split(r"[\s._-]+", raw)[0]
    if tok.isalpha() and len(tok) >= 2 and tok.lower() not in ("unknown", "employee"):
        return tok.capitalize()
    return None


def sanitize_employee_reply(
    text: str,
    *,
    first_name: str | None = None,
    department: str | None = None,
    split_prefix: str | None = None,
) -> str:
    """Hard outbound anti-jargon sanitizer + server-side first-name personalization."""
    cleaned = str(text or "")
    cleaned = _CIT_TAG_RE.sub("", cleaned)
    for pat in _INTERNAL_PHRASE_RES:
        cleaned = pat.sub("", cleaned)
    # Collapse extra spaces left after inline tag/clause removal
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"(?m)^-\s*$", "", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    if first_name:
        if re.match(r"^Hello\s*,", cleaned):
            cleaned = re.sub(r"^Hello\s*,", f"Hi {first_name},", cleaned, count=1)
        elif re.match(r"^Dear\s+Employee\s*,", cleaned, re.I):
            cleaned = re.sub(r"^Dear\s+Employee\s*,", f"Hi {first_name},", cleaned, count=1, flags=re.I)
        elif not re.match(r"^(?:Hi|Hello|Dear)\s+[A-Z]", cleaned):
            cleaned = f"Hi {first_name},\n\n{cleaned}" if cleaned else f"Hi {first_name},"
    if split_prefix and str(split_prefix).strip():
        pfx = str(split_prefix).strip()
        if not cleaned.startswith(pfx):
            cleaned = f"{pfx}\n\n{cleaned}" if cleaned else pfx
    return cleaned


def compute_ticket_sla_fields(
    *,
    priority_level: str,
    sop_sla_minutes: int | None,
    received_at: str,
    ticket_status: str,
    final_dept: str,
) -> dict[str, Any]:
    """Return deterministic SLA metadata: sla_target_minutes, sla_due_at, sla_state."""
    target = int(sop_sla_minutes) if (sop_sla_minutes and int(sop_sla_minutes) > 0) else _PII_PRIORITY_SLA_FALLBACK.get(str(priority_level).upper(), 480)
    try:
        base_dt = datetime.strptime(str(received_at)[:19].replace("T", " "), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    except Exception:
        base_dt = datetime.now(timezone.utc)
    due_dt = base_dt + timedelta(minutes=target)
    now_dt = datetime.now(timezone.utc)

    st_up = str(ticket_status or "").upper()
    if str(final_dept).upper() == "UNASSIGNED":
        state = "HELD"
    elif "RESOLVED" in st_up or "CLOSED" in st_up:
        state = "MET"
    else:
        rem_sec = (due_dt - now_dt).total_seconds()
        if rem_sec <= 0:
            state = "BREACHED"
        elif rem_sec <= (target * 60.0 * 0.25):
            state = "AT_RISK"
        else:
            state = "HEALTHY"
    return {
        "sla_target_minutes": target,
        "sla_due_at": due_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sla_state": state,
    }


def mask_text_enterprise(text: str) -> tuple[str, int]:
    """Wrap core linear-time PII masker plus catch separated temp-password phrasing."""
    res = mask_text(text or "")
    masked = res.masked_text
    extra = 0

    def _sub_pw(m: re.Match[str]) -> str:
        nonlocal extra
        tok = m.group(3)
        if tok == "[PASSWORD]" or tok.startswith("["):
            return m.group(0)
        # Require at least one digit or symbol so ordinary English words aren't over-masked
        if any(ch.isdigit() or not ch.isalnum() for ch in tok):
            extra += 1
            return f"{m.group(1)}{m.group(2)}[PASSWORD]"
        return m.group(0)

    masked = _TEMP_PW_RE.sub(_sub_pw, masked)
    return masked, int(res.redaction_count) + extra


def mask_sender_display(sender_raw: str | None) -> tuple[str, str]:
    """Return (original_display, masked_display) cleanly."""
    clean = str(sender_raw or "").strip()
    if not clean:
        return "unknown@nexora.example", "u***@nexora.example"
    m = _EMAIL_RE.search(clean)
    if not m:
        safe = clean[:64]
        return safe, f"{safe[:1]}***" if len(safe) > 1 else "***"
    email = m.group(0)
    local, dom = email.split("@", 1)
    if len(local) <= 2:
        mloc = local[:1] + "***"
    else:
        mloc = f"{local[0]}***{local[-1]}"
    return clean[:160], f"{mloc}@{dom}"


class FeedbackSafetyBlockedError(ValueError):
    """Raised when attempting to teach feedback memory from SECURITY_HOLD or Stage-2 junk (HTTP 422)."""


def compute_3regime_spike_stats(
    current_count: int,
    hist_counts: list[int | float],
    *,
    cluster_cohesion: float = 1.0,
) -> dict[str, Any]:
    """3-Regime Statistical Spike Detector (zero NaN/Inf, zero divide-by-zero).

    - Regime 1 (NORMAL_Z): n_hist >= 8 and std > 0.25
      Standard rolling Z-score; triggers on current_count >= 3 and Z >= 2.0.
    - Regime 2 (ZERO_VAR_MODIFIED_Z_POISSON): n_hist >= 8 and std <= 0.25
      Modified Z-score (Median/MAD) + Poisson upper-tail p < 0.01; avoids 0/0 explosions.
    - Regime 3 (COLD_START_GAMMA_POISSON): n_hist < 8
      Bayesian Gamma-Poisson conjugate shrinkage (prior alpha_0=1, beta_0=1 -> NegBin predictive)
      requiring current_count >= 3 AND posterior predictive p < 0.01 AND cohesion >= 0.65.
    """
    from scipy.stats import nbinom, norm, poisson

    k = max(0, int(current_count))
    hist = [max(0.0, float(x)) for x in hist_counts]
    n_hist = len(hist)
    coh = float(max(0.0, min(1.0, cluster_cohesion if math.isfinite(cluster_cohesion) else 0.0)))

    if n_hist > 0:
        arr = np.asarray(hist, dtype=np.float64)
        mean = float(np.mean(arr))
        std = float(np.std(arr))
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med)))
    else:
        mean = 0.0
        std = 0.0
        med = 0.0
        mad = 0.0

    if n_hist >= 8 and std > 0.25:
        detector_mode = "NORMAL_Z"
        score = float((k - mean) / std)
        p_value = float(norm.sf(score))
        is_spike = bool(k >= 3 and score >= 2.0)
        stat_hit = is_spike
    elif n_hist >= 8:
        detector_mode = "ZERO_VAR_MODIFIED_Z_POISSON"
        denom = max(mad, 0.5)
        score = float(0.6745 * (k - med) / denom)
        lam = max(mean, 0.5)
        p_value = float(poisson.sf(k - 1, mu=lam)) if k > 0 else 1.0
        is_spike = bool(k >= 3 and score >= 3.5 and p_value < 0.01)
        stat_hit = is_spike
    else:
        detector_mode = "COLD_START_GAMMA_POISSON"
        alpha_post = 1.0 + float(sum(hist))
        beta_post = 1.0 + float(n_hist)
        p_nb = beta_post / (beta_post + 1.0)
        post_mean = alpha_post / beta_post
        post_var = post_mean + (post_mean ** 2) / max(alpha_post, 1e-6)
        score = float((k - post_mean) / math.sqrt(max(post_var, 0.25)))
        p_value = float(nbinom.sf(k - 1, n=alpha_post, p=p_nb)) if k > 0 else 1.0
        is_spike = bool(k >= 3 and p_value < 0.01 and coh >= 0.65)
        stat_hit = is_spike

    if not math.isfinite(score):
        score = 0.0
    if not math.isfinite(p_value):
        p_value = 1.0
    p_value = max(0.0, min(1.0, p_value))
    conf = max(0.0, min(1.0, 1.0 - p_value))

    return {
        "is_spike": is_spike,
        "stat_hit": stat_hit,
        "detector_mode": detector_mode,
        "score": round(score, 2),
        "p_value": round(p_value, 6),
        "statistical_confidence": round(conf, 4),
        "baseline_n": n_hist,
        "baseline_mean": round(mean, 3),
        "baseline_std": round(std, 3),
        "cluster_cohesion": round(coh, 4),
    }


def _ensure_v41_additive_columns(conn: sqlite3.Connection) -> None:
    """Idempotent additive migrations for v4.1/v5.1 (embedding_vec, tenant_id + covering index, spike metadata)."""
    meta_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(ticket_enterprise_meta);").fetchall()}
    if "embedding_vec" not in meta_cols:
        conn.execute("ALTER TABLE ticket_enterprise_meta ADD COLUMN embedding_vec BLOB;")
    if "tenant_id" not in meta_cols:
        conn.execute("ALTER TABLE ticket_enterprise_meta ADD COLUMN tenant_id TEXT DEFAULT 'default';")
        conn.execute("UPDATE ticket_enterprise_meta SET tenant_id = 'default' WHERE tenant_id IS NULL;")
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_meta_tenant_deleted_dept_ts
        ON ticket_enterprise_meta(tenant_id, is_deleted, final_dept, received_at);
        """
    )

    spike_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(enterprise_spikes);").fetchall()}
    if "detector_mode" not in spike_cols:
        conn.execute("ALTER TABLE enterprise_spikes ADD COLUMN detector_mode TEXT NOT NULL DEFAULT 'NORMAL_Z';")
    if "statistical_confidence" not in spike_cols:
        conn.execute("ALTER TABLE enterprise_spikes ADD COLUMN statistical_confidence REAL NOT NULL DEFAULT 0.0;")
    if "p_value" not in spike_cols:
        conn.execute("ALTER TABLE enterprise_spikes ADD COLUMN p_value REAL;")
    conn.commit()


def ensure_enterprise_tables(conn: sqlite3.Connection) -> None:
    """Safely create all Phase 1 upgrade tables + security tables + PII AES-256-GCM migration + HMAC audit triggers."""
    for ddl in _ENTERPRISE_DDL:
        conn.execute(ddl)
    ensure_security_tables(conn)
    backfill_missing_audit_hashes(conn)
    migrate_encrypt_plaintext_pii(conn)
    migrate_to_native_6dept_schema(conn)
    _ensure_v41_additive_columns(conn)
    from api.split_groups import ensure_split_group_tables
    ensure_split_group_tables(conn)
    from api.deflection_shield import ensure_deflection_tables
    ensure_deflection_tables(conn)
    from api.ml_v3.explainability import ensure_conformal_tables
    ensure_conformal_tables(conn)


def record_audit_event(
    conn: sqlite3.Connection,
    *,
    actor_name: str,
    actor_role: str,
    event_type: str,
    target_id: str | None,
    target_dept: str | None,
    outcome: str,
    summary: str,
    metadata: dict[str, Any] | None = None,
    reversible: bool = False,
    timestamp: str | None = None,
) -> int:
    ts = timestamp or utc_now_iso()
    clean_outcome = outcome if outcome in ("SUCCESS", "BLOCKED", "FAILED") else "SUCCESS"
    meta_json = json.dumps(metadata or {}, separators=(",", ":"), ensure_ascii=False)
    prev_row = conn.execute("SELECT row_hash FROM audit_events ORDER BY id DESC LIMIT 1;").fetchone()
    prev_hash = str(prev_row["row_hash"]) if (prev_row is not None and prev_row["row_hash"]) else "GENESIS"
    summary_clean = str(summary)[:500]
    row_hash = compute_audit_row_hash(
        prev_hash=prev_hash,
        timestamp=ts,
        actor_name=str(actor_name),
        event_type=str(event_type),
        target_id=None if target_id is None else str(target_id),
        outcome=clean_outcome,
        summary=summary_clean,
    )
    cur = conn.execute(
        """
        INSERT INTO audit_events (
            timestamp, actor_name, actor_role, event_type, target_id,
            target_dept, outcome, summary, metadata_json, reversible, rolled_back,
            prev_hash, row_hash
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?);
        """,
        (
            ts,
            str(actor_name),
            str(actor_role),
            str(event_type),
            None if target_id is None else str(target_id),
            None if target_dept is None else str(target_dept),
            clean_outcome,
            summary_clean,
            meta_json,
            1 if reversible else 0,
            prev_hash,
            row_hash,
        ),
    )
    return int(cur.lastrowid)


def record_login_event(
    conn: sqlite3.Connection,
    *,
    username: str,
    actor_name: str,
    actor_role: str,
    department: str | None,
    outcome: str,
    reason: str = "login_ok",
) -> int:
    ts = utc_now_iso()
    cur = conn.execute(
        """
        INSERT INTO auth_login_events (timestamp, username, actor_name, actor_role, department, outcome, reason)
        VALUES (?, ?, ?, ?, ?, ?, ?);
        """,
        (ts, str(username), str(actor_name), str(actor_role), department, str(outcome), str(reason)[:200]),
    )
    return int(cur.lastrowid)


def _get_proto_centroids(embedder: MiniLMEmbedder) -> dict[str, np.ndarray]:
    key = id(embedder)
    cached = _PROTO_CACHE.get(key)
    if cached is not None:
        return cached
    out: dict[str, np.ndarray] = {}
    for dept, texts in _DEPT_PROTOTYPES.items():
        vecs = embedder.encode(list(texts))
        arr = np.asarray(vecs, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms > 1e-8, norms, 1.0)
        out[dept] = arr / norms
    _PROTO_CACHE[key] = out
    return out


def _softmax(scores: dict[str, float], temp: float = 0.25) -> dict[str, float]:
    vals = np.array([scores[d] for d in ENTERPRISE_DEPTS], dtype=np.float64)
    vals = (vals - np.max(vals)) / max(temp, 1e-4)
    exps = np.exp(vals)
    denom = float(np.sum(exps)) or 1.0
    return {d: round(float(exps[i] / denom), 5) for i, d in enumerate(ENTERPRISE_DEPTS)}


def _extract_keywords(text: str, top_k: int = 5) -> list[str]:
    counts: Counter[str] = Counter()
    for tok in _WORD_RE.findall(text.lower()):
        if tok in _STOPWORDS or tok.startswith("[") or tok.isdigit():
            continue
        if len(tok) < 3 or len(tok) > 28:
            continue
        counts[tok] += 1
    return [w for w, _ in counts.most_common(top_k)]


def _make_cluster_label(department: str, subject: str, keywords: list[str]) -> str:
    s_clean = re.sub(r"\[[A-Z_]+\]", "", subject).strip()
    s_clean = re.sub(r"^(re|fwd):\s*", "", s_clean, flags=re.I).strip()
    words = [w for w in re.split(r"\s+", s_clean) if w and len(w) > 1][:5]
    if len(words) >= 2:
        lbl = " ".join(words).rstrip(".,:-?")
        if len(lbl) > 42:
            lbl = lbl[:42].rsplit(" ", 1)[0]
        return lbl
    if keywords:
        return " ".join(k.capitalize() for k in keywords[:3])
    return f"{DEPT_SHORT_NAMES.get(department, department)} Issue"


def _make_cluster_summary(department: str, label: str, keywords: list[str], count: int) -> str:
    d_name = DEPT_DISPLAY_NAMES.get(department, department)
    kw_str = ", ".join(keywords[:4]) if keywords else label.lower()
    if count <= 1:
        return f"Single {d_name} report matching '{label}' (signals: {kw_str})."
    return f"{count} semantically grouped {d_name} reports centered on '{label}' with recurring signals: {kw_str}."


def select_enterprise_sop(
    department: str,
    text: str,
    *,
    security_hold: bool,
    priority_level: str,
) -> dict[str, Any]:
    low = text.lower()
    candidates = ENTERPRISE_SOPS.get(department, ENTERPRISE_SOPS["APPLICATION"])
    best_sop = candidates[0]
    best_score = -1
    for sop in candidates:
        sc = sum(1 for kw in sop["keywords"] if kw in low)
        if sc > best_score:
            best_score = sc
            best_sop = sop
    # Security hold override
    if security_hold and department != "SECURITY":
        best_sop = ENTERPRISE_SOPS["SECURITY"][0]
    sop_id = str(best_sop["sop_id"])
    ver = str(best_sop["version"])
    steps = best_sop["steps"]
    citations = [f"{sop_id}#{sid}" for sid, _ in steps]
    step_lines = "\n".join(f"- [{CIT_SID}] {txt}" for CIT_SID, txt in [(f"CIT: {sop_id}#{sid}", s) for sid, s in steps])
    outcome = "SECURITY_HOLD_ESCALATION" if (security_hold or best_sop.get("security_hold")) else "TEMPLATE_GROUNDED_RAG"
    sla = min(int(best_sop["sla_minutes"]), SLA_BY_PRIORITY.get(priority_level, 240))
    draft_text = (
        f"Hello,\n\n"
        f"Thank you for contacting Nexora {DEPT_DISPLAY_NAMES.get(department, department)}. "
        f"Your ticket has been logged under {best_sop['title']} (SLA Target: {sla} min).\n\n"
        f"Recommended Action Steps:\n{step_lines}\n\n"
        f"{'SECURITY HOLD: Human SOC acknowledgement is required before sending this response.' if outcome == 'SECURITY_HOLD_ESCALATION' else 'Please review the steps above before approving and sending.'}"
    )
    return {
        "sop_id": sop_id,
        "sop_version": ver,
        "sop_decision": outcome,
        "sop_citations": citations,
        "sop_preconditions": list(best_sop["preconditions"]),
        "sop_verification_steps": list(best_sop["verification"]),
        "sop_rollback_steps": list(best_sop["rollback"]),
        "sla_target_minutes": sla,
        "draft_text": draft_text,
        "security_hold": outcome == "SECURITY_HOLD_ESCALATION",
    }


def analyze_enterprise_email(
    *,
    subject: str | None,
    body: str | None,
    sender: str | None,
    embedder: MiniLMEmbedder,
    v2_result: Any | None = None,
    attachment_name: str | None = None,
    attachment_notes: str | None = None,
) -> dict[str, Any]:
    """Full 6-department CPU analysis with REAL per-stage perf_counter() timings."""
    t_total0 = time.perf_counter()

    # Stage 1: Adversarial XSS sanitization + Dual-Check prompt-injection detection (RAW + NORMALIZED) + PII masking
    t_pii0 = time.perf_counter()
    adv_raw = detect_and_sanitize_adversarial(subject, body)
    s_raw = str(adv_raw["sanitized_subject"]).strip()
    b_raw = str(adv_raw["sanitized_body"]).strip()
    cog_sec = normalize_complaint(s_raw, b_raw)
    adv_norm = detect_and_sanitize_adversarial(cog_sec["normalized_subject"], cog_sec["normalized_body"])
    adv = {
        "sanitized_subject": s_raw,
        "sanitized_body": b_raw,
        "injection_detected": bool(adv_raw["injection_detected"] or adv_norm["injection_detected"]),
        "injection_triggers": list(dict.fromkeys([*adv_raw["injection_triggers"], *adv_norm["injection_triggers"]])),
        "xss_detected": bool(adv_raw["xss_detected"] or adv_norm["xss_detected"]),
        "xss_hit_count": int(adv_raw["xss_hit_count"]) + int(adv_norm["xss_hit_count"]),
    }
    masked_subject, pii_s = mask_text_enterprise(s_raw)
    masked_body, pii_b = mask_text_enterprise(b_raw)
    total_pii = pii_s + pii_b
    sender_orig, sender_masked = mask_sender_display(sender)
    combined = f"{masked_subject}\n{masked_body}".strip()
    low = combined.lower()
    pii_ms = round((time.perf_counter() - t_pii0) * 1000.0, 2)

    # Stage 2 & 3 & 4: Prefer trained v3_6dept Hybrid ML Engine when available
    from api.ml_v3.engine import load_v3_engine
    v3_eng = load_v3_engine(embedder)
    if v3_eng is not None:
        v3_out = v3_eng.predict_department_and_sop(
            masked_subject,
            masked_body,
            injection_detected=bool(adv["injection_detected"]),
        )
        total_ms = round((time.perf_counter() - t_total0) * 1000.0, 2)
        return {
            "masked_subject": masked_subject,
            "masked_body": masked_body,
            "sender_original": sender_orig,
            "sender_masked": sender_masked,
            "pii_redaction_count": total_pii,
            "department": v3_out["department"],
            "legacy_department": LEGACY_DEPT_MAP[v3_out["department"]],
            "routing_confidence": v3_out["routing_confidence"],
            "routing_mode": v3_out["routing_mode"],
            "routing_status": v3_out["routing_status"],
            "priority_level": v3_out["priority_level"],
            "priority_score": v3_out["priority_score"],
            "security_hold": v3_out["security_hold"],
            "injection_flagged": bool(adv["injection_detected"]),
            "injection_triggers": list(adv["injection_triggers"]),
            "xss_detected": bool(adv["xss_detected"]),
            "active_weights": v3_out["active_weights"],
            "p_scores": v3_out["p_scores"],
            "s_scores": v3_out["s_scores"],
            "r_scores": v3_out["r_scores"],
            "crs_scores": v3_out["crs_scores"],
            "ood_score": v3_out["ood_score"],
            "in_domain_prob": float(v3_out.get("in_domain_prob", 1.0)),
            "quarantine_category": str(v3_out.get("quarantine_category", "")),
            "quarantine_reason": str(v3_out.get("quarantine_reason", "")),
            "ood_signals": dict(v3_out.get("ood_signals") or {}),
            "nearest_centroid_cos": v3_out["nearest_centroid_cos"],
            "keywords": v3_out["keywords"],
            "embedding": v3_out["embedding"],
            "sop": v3_out["sop"],
            "is_negated": v3_out["is_negated"],
            "attachment_name": sanitize_attachment_name(attachment_name),
            "attachment_notes": str(attachment_notes).strip()[:2000] if attachment_notes else None,
            "timings_ms": {
                "pii_ms": pii_ms,
                "embed_ms": v3_out["embed_ms"],
                "route_ms": v3_out["route_ms"],
                "cluster_ms": 0.0,
                "sop_ms": v3_out["sop_ms"],
                "total_ms": total_ms,
            },
        }

    # Fallback: prototype semantic similarity + rule + classifier fusion
    t_emb0 = time.perf_counter()
    vec_raw = np.asarray(embedder.encode([combined or "empty ticket"])[0], dtype=np.float32)
    norm = float(np.linalg.norm(vec_raw))
    vec = vec_raw / norm if norm > 1e-8 else vec_raw
    embed_ms = round((time.perf_counter() - t_emb0) * 1000.0, 2)

    # Stage 3: Semantic prototype similarity + rule + classifier fusion
    t_rt0 = time.perf_counter()
    proto_map = _get_proto_centroids(embedder)
    raw_sem: dict[str, float] = {}
    for dept in ENTERPRISE_DEPTS:
        sims = proto_map[dept] @ vec
        raw_sem[dept] = float(np.max(sims))
    s_scores = _softmax(raw_sem, temp=0.14)

    raw_rule: dict[str, float] = {d: 0.0 for d in ENTERPRISE_DEPTS}
    for dept, rules in _DEPT_RULES.items():
        acc = 0.0
        for pat, wt in rules:
            if pat in low:
                acc += wt
        raw_rule[dept] = min(2.4, acc)
    rule_sum = sum(raw_rule.values())
    if rule_sum > 0:
        r_scores = {d: round(raw_rule[d] / rule_sum, 5) for d in ENTERPRISE_DEPTS}
    else:
        r_scores = {d: round(1.0 / len(ENTERPRISE_DEPTS), 5) for d in ENTERPRISE_DEPTS}

    if v2_result is not None and getattr(v2_result, "routing", None) is not None:
        v2_p = getattr(v2_result.routing, "p_scores", {}) or {}
        base_p = {
            "IT_ACCESS": float(v2_p.get("IT_ACCESS", 0.0)),
            "NETWORK": float(v2_p.get("NETWORK", 0.0)),
            "APPLICATION": float(v2_p.get("APPLICATION", 0.0)),
            "SECURITY": float(raw_rule["SECURITY"] > 0) * 0.65 + s_scores["SECURITY"] * 0.35,
            "PAYMENT": float(raw_rule["PAYMENT"] > 0) * 0.65 + s_scores["PAYMENT"] * 0.35,
            "NON_IT": float(raw_rule["NON_IT"] > 0) * 0.65 + s_scores["NON_IT"] * 0.35,
        }
        p_sum = sum(base_p.values()) or 1.0
        p_scores = {d: round(base_p[d] / p_sum, 5) for d in ENTERPRISE_DEPTS}
    else:
        p_scores = _softmax(raw_sem, temp=0.18)

    alpha, beta, gamma = 0.55, 0.25, 0.20
    crs_scores = {
        d: round(alpha * p_scores[d] + beta * s_scores[d] + gamma * r_scores[d], 5)
        for d in ENTERPRISE_DEPTS
    }
    crs_sum = sum(crs_scores.values()) or 1.0
    crs_norm = {d: round(crs_scores[d] / crs_sum, 5) for d in ENTERPRISE_DEPTS}

    ranked = sorted(ENTERPRISE_DEPTS, key=lambda d: crs_norm[d], reverse=True)
    top_dept = ranked[0]
    top_score = crs_norm[top_dept]
    second_score = crs_norm[ranked[1]]
    margin = top_score - second_score

    is_negated = any(pat in low for pat in _NEGATED_URGENCY_PATTERNS)
    is_injection = bool(adv["injection_detected"])
    is_sec_hold = is_injection or ((not is_negated) and any(pat in low for pat in _P1_SECURITY_PATTERNS))
    is_outage_p1 = (not is_negated) and any(pat in low for pat in _P1_OUTAGE_PATTERNS)

    if is_sec_hold:
        top_dept = "SECURITY"
        prio = "P1"
        prio_score = 0.98 if is_injection else 0.96
    elif is_negated:
        prio = "P4"
        prio_score = 0.16
    elif is_outage_p1:
        prio = "P1"
        prio_score = 0.88
    elif any(k in low for k in ("multiple", "team", "7 people", "12 of us", "six people", "sales", "payroll", "deadline", "demo at", "cannot reach", "locked out", "urgent", "immediately")):
        prio = "P2"
        prio_score = 0.68
    elif top_dept == "NON_IT" and any(k in low for k in ("leave", "lunch", "parking", "townhall", "chair", "when they get a chance")):
        prio = "P4"
        prio_score = 0.24
    else:
        prio = "P3"
        prio_score = 0.45

    if is_sec_hold:
        routing_mode = "SECURITY_HOLD_ESCALATION"
        routing_status = "SECURITY_HOLD_ESCALATION"
    elif margin < 0.08 or top_score < 0.34:
        routing_mode = "NEEDS_REVIEW"
        routing_status = "HUMAN_REVIEW"
    else:
        routing_mode = "AUTO_ROUTED"
        routing_status = "AUTO_ROUTED"

    ood_score = float(getattr(getattr(v2_result, "routing", None), "p_ood", 0.0) or 0.0)
    if ood_score == 0.0:
        max_sim = max(raw_sem.values())
        ood_score = round(max(0.0, min(1.0, 1.0 - max_sim)), 4)

    keywords = _extract_keywords(combined, top_k=5)
    route_ms = round((time.perf_counter() - t_rt0) * 1000.0, 2)

    # Stage 4: Grounded SOP selection
    t_sop0 = time.perf_counter()
    sop = select_enterprise_sop(top_dept, combined, security_hold=is_sec_hold, priority_level=prio)
    sop_ms = round((time.perf_counter() - t_sop0) * 1000.0, 2)
    total_ms = round((time.perf_counter() - t_total0) * 1000.0, 2)

    return {
        "masked_subject": masked_subject,
        "masked_body": masked_body,
        "sender_original": sender_orig,
        "sender_masked": sender_masked,
        "pii_redaction_count": total_pii,
        "department": top_dept,
        "legacy_department": LEGACY_DEPT_MAP[top_dept],
        "routing_confidence": round(float(top_score), 4),
        "routing_mode": routing_mode,
        "routing_status": routing_status,
        "priority_level": prio,
        "priority_score": round(float(prio_score), 4),
        "security_hold": bool(sop["security_hold"]) or is_injection,
        "injection_flagged": is_injection,
        "injection_triggers": list(adv["injection_triggers"]),
        "xss_detected": bool(adv["xss_detected"]),
        "active_weights": {"alpha": alpha, "beta": beta, "gamma": gamma},
        "p_scores": p_scores,
        "s_scores": s_scores,
        "r_scores": r_scores,
        "crs_scores": crs_norm,
        "ood_score": round(ood_score, 4),
        "in_domain_prob": 1.0,
        "quarantine_category": "",
        "quarantine_reason": "",
        "ood_signals": {},
        "nearest_centroid_cos": round(float(raw_sem[top_dept]), 4),
        "keywords": keywords,
        "embedding": vec,
        "sop": sop,
        "is_negated": is_negated,
        "attachment_name": sanitize_attachment_name(attachment_name),
        "attachment_notes": str(attachment_notes).strip()[:2000] if attachment_notes else None,
        "timings_ms": {
            "pii_ms": pii_ms,
            "embed_ms": embed_ms,
            "route_ms": route_ms,
            "cluster_ms": 0.0,
            "sop_ms": sop_ms,
            "total_ms": total_ms,
        },
    }


def assign_or_create_cluster(
    conn: sqlite3.Connection,
    *,
    department: str,
    subject: str,
    body: str,
    embedding: np.ndarray,
    priority_level: str,
    keywords: list[str],
    now_iso: str,
    sim_threshold: float = 0.60,
) -> tuple[str, str, list[str], int]:
    """Assign ticket to nearest semantic cluster in department or create a new one."""
    rows = conn.execute(
        """
        SELECT cluster_key, label, dominant_priority, keywords_json, centroid_blob, ticket_count
        FROM enterprise_clusters
        WHERE department = ?;
        """,
        (department,),
    ).fetchall()

    best_row = None
    best_sim = -1.0
    for r in rows:
        c_vec = deserialize_vector_blob(r["centroid_blob"])
        c_norm = float(np.linalg.norm(c_vec))
        if c_norm > 1e-8:
            c_vec = c_vec / c_norm
        sim = float(np.dot(embedding, c_vec))
        if sim > best_sim:
            best_sim = sim
            best_row = r

    if best_row is not None and best_sim >= sim_threshold:
        c_key = str(best_row["cluster_key"])
        old_n = int(best_row["ticket_count"])
        old_vec = deserialize_vector_blob(best_row["centroid_blob"])
        new_vec = (old_vec * max(1, old_n) + embedding) / float(max(1, old_n) + 1)
        nv_norm = float(np.linalg.norm(new_vec))
        if nv_norm > 1e-8:
            new_vec = (new_vec / nv_norm).astype(np.float32)
        old_kws = json.loads(str(best_row["keywords_json"] or "[]"))
        merged_kws = list(dict.fromkeys(old_kws + keywords))[:6]
        old_prio = str(best_row["dominant_priority"])
        dom_prio = priority_level if PRIORITY_RANK.get(priority_level, 3) < PRIORITY_RANK.get(old_prio, 3) else old_prio
        new_n = old_n + 1
        label = str(best_row["label"])
        summary = _make_cluster_summary(department, label, merged_kws, new_n)
        conn.execute(
            """
            UPDATE enterprise_clusters
            SET centroid_blob = ?, keywords_json = ?, dominant_priority = ?,
                ticket_count = ?, summary = ?, updated_at = ?
            WHERE cluster_key = ?;
            """,
            (serialize_vector_blob(new_vec), json.dumps(merged_kws), dom_prio, new_n, summary, now_iso, c_key),
        )
        return c_key, label, merged_kws, new_n

    label = _make_cluster_label(department, subject, keywords)
    slug = hashlib.sha256(f"{department}:{label}:{now_iso}:{len(rows)}".encode("utf-8")).hexdigest()[:8]
    c_key = f"{department}_{slug}"
    summary = _make_cluster_summary(department, label, keywords, 1)
    conn.execute(
        """
        INSERT INTO enterprise_clusters (
            cluster_key, department, label, summary, dominant_priority,
            keywords_json, centroid_blob, ticket_count, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?);
        """,
        (
            c_key,
            department,
            label,
            summary,
            priority_level,
            json.dumps(keywords),
            serialize_vector_blob(embedding.astype(np.float32)),
            now_iso,
            now_iso,
        ),
    )
    return c_key, label, keywords, 1


def recompute_cluster_counts(conn: sqlite3.Connection) -> None:
    """Refresh active ticket counts and dominant priorities after delete/override/rollback."""
    rows = conn.execute(
        """
        SELECT cluster_key, department, label, keywords_json
        FROM enterprise_clusters;
        """
    ).fetchall()
    now_iso = utc_now_iso()
    for r in rows:
        ck = str(r["cluster_key"])
        active = conn.execute(
            """
            SELECT priority_level FROM ticket_enterprise_meta
            WHERE cluster_key = ? AND is_deleted = 0;
            """,
            (ck,),
        ).fetchall()
        cnt = len(active)
        if cnt == 0:
            conn.execute("UPDATE enterprise_clusters SET ticket_count = 0, updated_at = ? WHERE cluster_key = ?;", (now_iso, ck))
        else:
            dom = min((str(x["priority_level"]) for x in active), key=lambda p: PRIORITY_RANK.get(p, 3))
            kws = json.loads(str(r["keywords_json"] or "[]"))
            summary = _make_cluster_summary(str(r["department"]), str(r["label"]), kws, cnt)
            conn.execute(
                """
                UPDATE enterprise_clusters
                SET ticket_count = ?, dominant_priority = ?, summary = ?, updated_at = ?
                WHERE cluster_key = ?;
                """,
                (cnt, dom, summary, now_iso, ck),
            )


def persist_enterprise_ticket(
    conn: sqlite3.Connection,
    *,
    complaint_id: int,
    analysis: dict[str, Any],
    embedder: MiniLMEmbedder,
    actor_name: str = "AI Pipeline",
    actor_role: str = "System",
    received_at: str | None = None,
    latency_ms: float = 0.0,
    source_channel: str = "LIVE_API",
    tenant_id: str = "default",
) -> dict[str, Any]:
    """Persist 6-dept metadata, semantic cluster, reply draft override & audit_events cleanly."""
    now_iso = received_at or utc_now_iso()
    dept = str(analysis["department"])
    tcode = format_ticket_code(complaint_id)
    sop = analysis["sop"]

    existing = conn.execute(
        "SELECT complaint_id FROM ticket_enterprise_meta WHERE complaint_id = ?;",
        (int(complaint_id),),
    ).fetchone()
    if existing is not None:
        return {"complaint_id": int(complaint_id), "ticket_code": tcode, "already_synced": True}

    is_quarantined = (dept == "UNASSIGNED") or (str(analysis.get("routing_mode")) == "OOD_QUARANTINED")
    if is_quarantined:
        c_key = None
        c_label = "Quarantined • Out-of-Domain"
        c_kws: list[str] = []
        c_count = 0
        cluster_ms = 0.0
        t_status = "Needs Review"
    else:
        t_cl0 = time.perf_counter()
        from api.ml_v3.clustering import IncrementalSemanticClusterer
        _clusterer = IncrementalSemanticClusterer(threshold=0.62)
        c_key, c_label, c_kws, c_count, _c_sim = _clusterer.assign(
            conn,
            department=dept,
            subject=str(analysis["masked_subject"]),
            body=str(analysis["masked_body"]),
            embedding=analysis["embedding"],
            priority_level=str(analysis["priority_level"]),
            now_iso=now_iso,
        )
        cluster_ms = round((time.perf_counter() - t_cl0) * 1000.0, 2)
        t_status = "Security Hold" if sop["security_hold"] else ("Draft Ready" if sop.get("sop_id") else "Clustered")

    if isinstance(analysis.get("timings_ms"), dict):
        analysis["timings_ms"]["cluster_ms"] = cluster_ms
        analysis["timings_ms"]["total_ms"] = round(
            float(analysis["timings_ms"]["pii_ms"])
            + float(analysis["timings_ms"]["embed_ms"])
            + float(analysis["timings_ms"]["route_ms"])
            + cluster_ms
            + float(analysis["timings_ms"]["sop_ms"]),
            2,
        )

    pii_uid = uuid.uuid4().hex
    raw_sender_plain = str(analysis["sender_original"])
    enc_sender = encrypt_pii(raw_sender_plain, build_sender_aad(pii_uid))
    sender_bidx = blind_index_pii(raw_sender_plain)
    emb_arr = np.asarray(analysis.get("embedding"), dtype=np.float32).reshape(-1)
    emb_blob: bytes | None = None
    if emb_arr.size == 384 and float(np.linalg.norm(emb_arr)) > 1e-6:
        emb_blob = serialize_vector_blob((emb_arr / float(np.linalg.norm(emb_arr))).astype(np.float32))
    conn.execute(
        """
        INSERT INTO ticket_enterprise_meta (
            complaint_id, ticket_code, pii_record_uid, sender_original, sender_blind_index, sender_masked,
            predicted_dept, final_dept, routing_status, routing_confidence, routing_mode,
            priority_level, priority_score, cluster_key, cluster_label, cluster_keywords_json,
            ticket_status, security_hold, active_weights_json, p_scores_json, s_scores_json,
            r_scores_json, crs_scores_json, ood_score, nearest_centroid_cos,
            sop_id, sop_version, sop_decision, sop_citations_json,
            sop_preconditions_json, sop_verification_json, sop_rollback_json,
            sla_target_minutes, received_at, updated_at, is_deleted, latency_ms, source_channel,
            attachment_name, attachment_notes,
            quarantine_category, quarantine_reason, in_domain_prob, ood_signals_json, embedding_vec, tenant_id
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
        """,
        (
            int(complaint_id),
            tcode,
            pii_uid,
            enc_sender,
            sender_bidx,
            str(analysis["sender_masked"]),
            dept,
            dept,
            str(analysis["routing_status"]),
            float(analysis["routing_confidence"]),
            str(analysis["routing_mode"]),
            str(analysis["priority_level"]),
            float(analysis["priority_score"]),
            c_key,
            c_label,
            json.dumps(c_kws),
            t_status,
            1 if sop["security_hold"] else 0,
            json.dumps(analysis["active_weights"]),
            json.dumps(analysis["p_scores"]),
            json.dumps(analysis["s_scores"]),
            json.dumps(analysis["r_scores"]),
            json.dumps(analysis["crs_scores"]),
            float(analysis["ood_score"]),
            float(analysis["nearest_centroid_cos"]),
            sop["sop_id"],
            sop["sop_version"],
            sop["sop_decision"],
            json.dumps(sop["sop_citations"]),
            json.dumps(sop["sop_preconditions"]),
            json.dumps(sop["sop_verification_steps"]),
            json.dumps(sop["sop_rollback_steps"]),
            int(sop["sla_target_minutes"]),
            now_iso,
            now_iso,
            round(float(analysis.get("timings_ms", {}).get("total_ms", latency_ms)), 2),
            str(source_channel),
            analysis.get("attachment_name"),
            analysis.get("attachment_notes"),
            str(analysis.get("quarantine_category") or ""),
            str(analysis.get("quarantine_reason") or ""),
            float(analysis.get("in_domain_prob", 1.0)),
            json.dumps(analysis.get("ood_signals") or {}, separators=(",", ":")),
            emb_blob,
            str(tenant_id or "default"),
        ),
    )

    if analysis.get("injection_flagged"):
        record_audit_event(
            conn,
            actor_name="Security Firewall",
            actor_role="System",
            event_type="SECURITY_INJECTION_FLAGGED",
            target_id=tcode,
            target_dept="SECURITY",
            outcome="BLOCKED",
            summary=f"Adversarial prompt-injection detected on {tcode}: {', '.join(analysis.get('injection_triggers', [])[:3])} — escalated to SECURITY P1 Hold",
            metadata={"complaint_id": int(complaint_id), "triggers": analysis.get("injection_triggers", [])},
            timestamp=now_iso,
        )

    # Keep complaints masked text, priority & reply_drafts synced for Drawer / SOP approval flow
    conn.execute(
        """
        UPDATE complaints
        SET masked_subject = ?, masked_body = ?, priority_level = ?, priority_score = ?, updated_at = ?
        WHERE complaint_id = ?;
        """,
        (
            str(analysis["masked_subject"]),
            str(analysis["masked_body"]),
            str(analysis["priority_level"]),
            float(analysis["priority_score"]),
            now_iso,
            int(complaint_id),
        ),
    )
    if is_quarantined:
        q_note = str(analysis.get("quarantine_reason") or "Quarantined pending admin review.")
        conn.execute(
            """
            UPDATE reply_drafts
            SET sop_id = NULL, draft_mode = 'ABSTAINED_SAFE', draft_text = ?, similarity_score = ?
            WHERE complaint_id = ? AND officer_approved = 0;
            """,
            (
                f"[OOD_QUARANTINED] Auto-reply abstained. {q_note}",
                float(analysis["nearest_centroid_cos"]),
                int(complaint_id),
            ),
        )
        record_audit_event(
            conn,
            actor_name="OOD Firewall",
            actor_role="System",
            event_type="OOD_QUARANTINED",
            target_id=tcode,
            target_dept="UNASSIGNED",
            outcome="BLOCKED",
            summary=f"Quarantined {tcode} ({analysis.get('quarantine_category') or 'OUT_OF_DOMAIN'}): {q_note[:160]}",
            metadata={
                "complaint_id": int(complaint_id),
                "quarantine_category": str(analysis.get("quarantine_category") or ""),
                "in_domain_prob": float(analysis.get("in_domain_prob", 0.0)),
            },
            timestamp=now_iso,
        )
        return {
            "complaint_id": int(complaint_id),
            "ticket_code": tcode,
            "department": "UNASSIGNED",
            "cluster_key": None,
            "cluster_label": c_label,
            "cluster_count": 0,
            "quarantined": True,
        }

    draft_text_out = str(sop["draft_text"])
    conn.execute(
        """
        UPDATE reply_drafts
        SET draft_mode = ?, draft_text = ?, similarity_score = ?
        WHERE complaint_id = ? AND officer_approved = 0;
        """,
        (
            "TEMPLATE_GROUNDED",
            draft_text_out,
            float(analysis["nearest_centroid_cos"]),
            int(complaint_id),
        ),
    )

    # Structured human-readable audit events
    d_name = DEPT_DISPLAY_NAMES.get(dept, dept)
    record_audit_event(
        conn,
        actor_name=actor_name,
        actor_role=actor_role,
        event_type="EMAIL_RECEIVED",
        target_id=tcode,
        target_dept=dept,
        outcome="SUCCESS",
        summary=f"Received email '{analysis['masked_subject'][:70]}' from {analysis['sender_masked']} ({analysis['pii_redaction_count']} PII masked)",
        metadata={"complaint_id": int(complaint_id), "source": source_channel},
        timestamp=now_iso,
    )
    record_audit_event(
        conn,
        actor_name="AI Pipeline",
        actor_role="System",
        event_type="DEPT_ROUTED",
        target_id=tcode,
        target_dept=dept,
        outcome="SUCCESS",
        summary=f"Routed {tcode} to {d_name} ({analysis['priority_level']}, {int(analysis['routing_confidence']*100)}% {analysis['routing_mode']}) in cluster '{c_label} ({c_count})'",
        metadata={"complaint_id": int(complaint_id), "cluster_key": c_key, "department": dept, "priority": analysis["priority_level"]},
        timestamp=now_iso,
    )

    # v5.1 Phase 2: 24h Bounce-Back Attribution + Bayesian Stale-SOP Auto-Circuit-Breaker
    try:
        from api.deflection_shield import check_and_record_bounce_back
        check_and_record_bounce_back(
            conn,
            sender_email=raw_sender_plain,
            department=dept,
            ticket_code=tcode,
            embedding=emb_arr,
        )
    except Exception:
        pass

    # Evaluate dual-mode spikes inline right after every ingested ticket
    evaluate_enterprise_spikes(conn, now_iso=now_iso)
    aggregate_ttl_cache.invalidate_all()
    return {
        "complaint_id": int(complaint_id),
        "ticket_code": tcode,
        "department": dept,
        "cluster_key": c_key,
        "cluster_label": c_label,
        "cluster_count": c_count,
    }


def evaluate_enterprise_spikes(
    conn: sqlite3.Connection,
    *,
    now_iso: str | None = None,
    window_minutes: int = 60,
) -> list[dict[str, Any]]:
    """Dual-Mode Real-Time Spike Detector:
    1. Burst Rule: >= 3 active tickets in the same cluster (or same dept similarity) within rolling 60 min.
    2. Statistical Rule: Rolling hourly Z-Score >= 2.0 against historical hourly baseline.
    """
    ref_dt = (
        datetime.strptime(now_iso, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
        if now_iso
        else datetime.now(timezone.utc)
    )
    win_start = (ref_dt - timedelta(minutes=int(window_minutes))).strftime("%Y-%m-%d %H:%M:%S")
    cur_ts = ref_dt.strftime("%Y-%m-%d %H:%M:%S")

    rows = conn.execute(
        """
        SELECT complaint_id, final_dept, cluster_key, cluster_label, priority_level, received_at
        FROM ticket_enterprise_meta
        WHERE is_deleted = 0
          AND final_dept != 'UNASSIGNED'
          AND routing_mode != 'OOD_QUARANTINED'
          AND received_at >= ?
        ORDER BY received_at ASC;
        """,
        (win_start,),
    ).fetchall()

    # Group by cluster_key in rolling 60-min window
    by_cluster: dict[str, list[sqlite3.Row]] = {}
    for r in rows:
        ck = str(r["cluster_key"] or f"{r['final_dept']}_misc")
        by_cluster.setdefault(ck, []).append(r)

    # Historical hourly counts for 3-regime statistical baseline (last 24h excluding current window)
    # Strictly excludes UNASSIGNED / OOD_QUARANTINED and soft-deleted rows!
    hist_start = (ref_dt - timedelta(hours=24)).strftime("%Y-%m-%d %H:%M:%S")
    hist_rows = conn.execute(
        """
        SELECT cluster_key, substr(received_at, 1, 13) AS hr, COUNT(*) AS cnt
        FROM ticket_enterprise_meta
        WHERE is_deleted = 0
          AND final_dept != 'UNASSIGNED'
          AND routing_mode != 'OOD_QUARANTINED'
          AND received_at >= ? AND received_at < ?
        GROUP BY cluster_key, hr;
        """,
        (hist_start, win_start),
    ).fetchall()
    hist_by_cluster: dict[str, dict[str, int]] = {}
    for hr in hist_rows:
        hist_by_cluster.setdefault(str(hr["cluster_key"]), {})[str(hr["hr"])] = int(hr["cnt"])

    # Compute cluster cohesion from stored 384-d embeddings when available
    meta_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(ticket_enterprise_meta);").fetchall()}
    emb_by_id: dict[int, np.ndarray] = {}
    if "embedding_vec" in meta_cols and rows:
        id_list = [int(r["complaint_id"]) for r in rows]
        ph = ",".join("?" for _ in id_list)
        for er in conn.execute(
            f"SELECT complaint_id, embedding_vec FROM ticket_enterprise_meta WHERE complaint_id IN ({ph}) AND embedding_vec IS NOT NULL;",
            tuple(id_list),
        ).fetchall():
            blob = er["embedding_vec"]
            if blob is not None and len(blob) == 384 * 4:
                v = deserialize_vector_blob(blob).astype(np.float32)
                vn = float(np.linalg.norm(v))
                if vn > 1e-6:
                    emb_by_id[int(er["complaint_id"])] = v / vn

    detected: list[dict[str, Any]] = []
    active_keys: set[str] = set()
    spike_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(enterprise_spikes);").fetchall()}
    has_v41_spike_cols = "detector_mode" in spike_cols

    for ck, grp in by_cluster.items():
        cnt = len(grp)
        dept = str(grp[-1]["final_dept"])
        lbl = str(grp[-1]["cluster_label"])
        t_ids = [int(x["complaint_id"]) for x in grp]
        started = str(grp[0]["received_at"])

        # Compute real semantic cohesion of cluster tickets (mean cosine to normalized centroid)
        vecs_g = [emb_by_id[tid] for tid in t_ids if tid in emb_by_id]
        if len(vecs_g) >= 2:
            mat_g = np.vstack(vecs_g)
            cent_g = np.mean(mat_g, axis=0)
            cn = float(np.linalg.norm(cent_g))
            cohesion = float(np.mean(mat_g @ (cent_g / cn))) if cn > 1e-6 else 0.70
        else:
            cohesion = 0.75

        # Build hourly baseline counts (zero-fill quiet hours inside observed 6h minimum lookback)
        hr_map = hist_by_cluster.get(ck, {})
        if len(hr_map) >= 8:
            hist_series = [hr_map[h] for h in sorted(hr_map.keys())]
        else:
            hist_vals = list(hr_map.values())
            hist_series = hist_vals + [0] * max(0, 6 - len(hist_vals))

        stats = compute_3regime_spike_stats(cnt, hist_series, cluster_cohesion=cohesion)
        z_score = float(stats["score"])
        det_mode = str(stats["detector_mode"])
        stat_conf = float(stats["statistical_confidence"])
        p_val = float(stats["p_value"])

        if not bool(stats["is_spike"]):
            continue

        active_keys.add(ck)
        if cnt >= 6 or z_score >= 4.0:
            sev = "CRITICAL"
        elif cnt >= 4 or z_score >= 3.0:
            sev = "HIGH"
        else:
            sev = "WARNING"
        mode = f"BURST+{det_mode}" if cnt >= 3 else det_mode

        existing = conn.execute(
            "SELECT spike_id FROM enterprise_spikes WHERE cluster_key = ? AND status = 'ACTIVE' LIMIT 1;",
            (ck,),
        ).fetchone()
        if existing is not None:
            sid = int(existing["spike_id"])
            if has_v41_spike_cols:
                conn.execute(
                    """
                    UPDATE enterprise_spikes
                    SET department = ?, cluster_label = ?, ticket_count = ?, severity = ?,
                        z_score = ?, ticket_ids_json = ?, trigger_mode = ?,
                        detector_mode = ?, statistical_confidence = ?, p_value = ?, updated_at = ?
                    WHERE spike_id = ?;
                    """,
                    (dept, lbl, cnt, sev, z_score, json.dumps(t_ids), mode, det_mode, stat_conf, p_val, cur_ts, sid),
                )
            else:
                conn.execute(
                    """
                    UPDATE enterprise_spikes
                    SET department = ?, cluster_label = ?, ticket_count = ?, severity = ?,
                        z_score = ?, ticket_ids_json = ?, trigger_mode = ?, updated_at = ?
                    WHERE spike_id = ?;
                    """,
                    (dept, lbl, cnt, sev, z_score, json.dumps(t_ids), mode, cur_ts, sid),
                )
        else:
            if has_v41_spike_cols:
                sid = int(
                    conn.execute(
                        """
                        INSERT INTO enterprise_spikes (
                            department, cluster_key, cluster_label, ticket_count, window_minutes,
                            severity, z_score, started_at, ticket_ids_json, status, trigger_mode,
                            detector_mode, statistical_confidence, p_value, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'ACTIVE', ?, ?, ?, ?, ?);
                        """,
                        (dept, ck, lbl, cnt, int(window_minutes), sev, z_score, started, json.dumps(t_ids), mode, det_mode, stat_conf, p_val, cur_ts),
                    ).lastrowid
                )
            else:
                sid = int(
                    conn.execute(
                        """
                        INSERT INTO enterprise_spikes (
                            department, cluster_key, cluster_label, ticket_count, window_minutes,
                            severity, z_score, started_at, ticket_ids_json, status, trigger_mode, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'ACTIVE', ?, ?);
                        """,
                        (dept, ck, lbl, cnt, int(window_minutes), sev, z_score, started, json.dumps(t_ids), mode, cur_ts),
                    ).lastrowid
                )
            record_audit_event(
                conn,
                actor_name="Spike Detector",
                actor_role="System",
                event_type="TICKET_CLUSTERED",
                target_id=f"SPK-{sid}",
                target_dept=dept,
                outcome="SUCCESS",
                summary=f"Active {sev} spike detected in {DEPT_SHORT_NAMES.get(dept, dept)} — '{lbl}' ({cnt} tickets / {window_minutes}m, {det_mode}, score={z_score:.2f}, p={p_val:.4f})",
                metadata={"spike_id": sid, "cluster_key": ck, "ticket_ids": t_ids, "detector_mode": det_mode, "p_value": p_val},
                timestamp=cur_ts,
            )

        detected.append(
            {
                "spike_id": sid,
                "department": dept,
                "department_label": DEPT_DISPLAY_NAMES.get(dept, dept),
                "cluster_key": ck,
                "cluster_label": lbl,
                "ticket_count": cnt,
                "window_minutes": int(window_minutes),
                "severity": sev,
                "z_score": z_score,
                "detector_mode": det_mode,
                "statistical_confidence": stat_conf,
                "p_value": p_val,
                "trigger_mode": mode,
                "started_at": started,
                "ticket_ids": t_ids,
                "status": "ACTIVE",
            }
        )

    # Auto-resolve stale spikes whose cluster no longer breaches thresholds
    open_rows = conn.execute("SELECT spike_id, cluster_key FROM enterprise_spikes WHERE status = 'ACTIVE';").fetchall()
    for r in open_rows:
        if str(r["cluster_key"]) not in active_keys:
            conn.execute(
                "UPDATE enterprise_spikes SET status = 'RESOLVED', updated_at = ? WHERE spike_id = ?;",
                (cur_ts, int(r["spike_id"])),
            )
    return detected


def backfill_existing_complaints(conn: sqlite3.Connection, embedder: MiniLMEmbedder) -> int:
    """Non-destructively migrate any pre-existing complaints rows into ticket_enterprise_meta."""
    rows = conn.execute(
        """
        SELECT c.complaint_id, c.masked_subject, c.masked_body, c.created_at
        FROM complaints c
        LEFT JOIN ticket_enterprise_meta m ON m.complaint_id = c.complaint_id
        WHERE m.complaint_id IS NULL
        ORDER BY c.complaint_id ASC;
        """
    ).fetchall()
    if not rows:
        return 0
    count = 0
    for r in rows:
        analysis = analyze_enterprise_email(
            subject=str(r["masked_subject"]),
            body=str(r["masked_body"]),
            sender="employee@nexora.example",
            embedder=embedder,
        )
        persist_enterprise_ticket(
            conn,
            complaint_id=int(r["complaint_id"]),
            analysis=analysis,
            embedder=embedder,
            actor_name="AI Pipeline",
            actor_role="System",
            received_at=str(r["created_at"]),
            source_channel="MIGRATED",
        )
        count += 1
    conn.commit()
    return count


def build_v2_intel_dict_from_meta(meta: sqlite3.Row | dict[str, Any]) -> dict[str, Any]:
    """Build exact V2IntelligenceOut-compatible dict from a ticket_enterprise_meta row."""
    m = dict(meta)
    return {
        "engine_version": "v2.1",
        "gate_decision": "IT_CONFIDENT" if str(m["routing_mode"]) == "Auto" else "GATE_HUMAN_REVIEW",
        "p_it": round(float(m["routing_confidence"]), 5),
        "routing_status": str(m["routing_status"]),
        "active_weights": json.loads(str(m["active_weights_json"] or "{}")),
        "p_scores": json.loads(str(m["p_scores_json"] or "{}")),
        "s_scores": json.loads(str(m["s_scores_json"] or "{}")),
        "r_scores": json.loads(str(m["r_scores_json"] or "{}")),
        "crs_scores": json.loads(str(m["crs_scores_json"] or "{}")),
        "matched_subcluster_id": str(m["cluster_label"]),
        "matched_subcluster_keywords": json.loads(str(m["cluster_keywords_json"] or "[]")),
        "nearest_centroid_cos": round(float(m["nearest_centroid_cos"]), 5),
        "ood_score": round(float(m["ood_score"]), 5),
        "novelty_flag": float(m["ood_score"]) >= 0.45,
        "itil_impact": 3.0 if str(m["priority_level"]) == "P1" else (2.2 if str(m["priority_level"]) == "P2" else 1.4),
        "itil_urgency": 3.0 if str(m["priority_level"]) == "P1" else (2.1 if str(m["priority_level"]) == "P2" else 1.2),
        "hard_floor_applied": bool(m["security_hold"]) or str(m["priority_level"]) == "P1",
        "sop_id": m["sop_id"],
        "sop_version": m["sop_version"],
        "sop_decision": m["sop_decision"],
        "sla_target_minutes": int(m["sla_target_minutes"]),
        "sop_preconditions": json.loads(str(m["sop_preconditions_json"] or "[]")),
        "sop_verification_steps": json.loads(str(m["sop_verification_json"] or "[]")),
        "sop_rollback_steps": json.loads(str(m["sop_rollback_json"] or "[]")),
        "sop_citations": json.loads(str(m["sop_citations_json"] or "[]")),
        "sop_grounding_verified": bool(m["sop_id"]),
    }


def apply_ticket_override_db(
    conn: sqlite3.Connection,
    *,
    complaint_id: int,
    new_department: str | None,
    new_priority_level: str | None,
    reason: str,
    actor_name: str,
    actor_role: str,
    db_officer_id: int,
    embedder: MiniLMEmbedder | None = None,
) -> dict[str, Any]:
    """Override ticket across all 6 departments, log reversible audit_events row, update clusters & spikes.
    When promoting a quarantined UNASSIGNED ticket into a valid department, automatically runs
    bypass_ood=True sub-clustering and grounded SOP lookup so it enters the officer queue cleanly.
    """
    row = conn.execute(
        """
        SELECT m.*, c.masked_subject, c.masked_body
        FROM ticket_enterprise_meta m
        JOIN complaints c ON c.complaint_id = m.complaint_id
        WHERE m.complaint_id = ? AND m.is_deleted = 0;
        """,
        (int(complaint_id),),
    ).fetchone()
    if row is None:
        raise KeyError("Ticket not found.")

    old_dept = str(row["final_dept"])
    old_prio = str(row["priority_level"])
    target_dept = str(new_department or old_dept)
    target_prio = str(new_priority_level or old_prio)
    if target_dept not in ENTERPRISE_DEPTS:
        raise ValueError(f"Unsupported department: {target_dept}")
    if target_prio not in PRIORITY_RANK:
        raise ValueError(f"Unsupported priority: {target_prio}")
    if target_dept == old_dept and target_prio == old_prio:
        raise ValueError("Override must change department and/or priority level.")

    now_iso = utc_now_iso()
    tcode = str(row["ticket_code"])
    old_cluster_key = row["cluster_key"]
    was_quarantined = (old_dept == "UNASSIGNED") or (str(row["routing_mode"]) == "OOD_QUARANTINED")

    assigned_sop_id = row["sop_id"]
    assigned_cluster_label = str(row["cluster_label"] or "")
    assigned_sop_grounded = bool(row["sop_id"])

    if was_quarantined:
        new_c_key = old_cluster_key
        new_c_label = f"{DEPT_SHORT_NAMES.get(target_dept, target_dept)} Issue"
        new_c_kws: list[str] = []
        new_sop: dict[str, Any] = select_enterprise_sop(
            target_dept,
            f"{row['masked_subject']} {row['masked_body']}",
            security_hold=(target_dept == "SECURITY"),
            priority_level=target_prio,
        )
        new_cos = float(row["nearest_centroid_cos"] or 0.0)
        if embedder is not None:
            from api.ml_v3.engine import load_v3_engine
            from api.ml_v3.clustering import IncrementalSemanticClusterer

            v3_eng = load_v3_engine(embedder)
            if v3_eng is not None:
                v3_res = v3_eng.predict_department_and_sop(
                    str(row["masked_subject"]),
                    str(row["masked_body"]),
                    bypass_ood=True,
                )
                new_sop = v3_eng.select_sop(
                    target_dept,
                    f"{row['masked_subject']} {row['masked_body']}",
                    v3_res["embedding"],
                    security_hold=(target_dept == "SECURITY" and bool(v3_res.get("security_hold"))),
                    priority_level=target_prio,
                )
                new_cos = float(v3_res["nearest_centroid_cos"])
                _cl = IncrementalSemanticClusterer(threshold=0.62)
                new_c_key, new_c_label, new_c_kws, _cc, _cs = _cl.assign(
                    conn,
                    department=target_dept,
                    subject=str(row["masked_subject"]),
                    body=str(row["masked_body"]),
                    embedding=v3_res["embedding"],
                    priority_level=target_prio,
                    now_iso=now_iso,
                )
        new_t_status = "Security Hold" if new_sop.get("security_hold") else "ROUTED"
        conn.execute(
            """
            UPDATE ticket_enterprise_meta
            SET final_dept = ?, priority_level = ?, routing_status = 'AUTO_ROUTED',
                routing_mode = 'ADMIN_OVERRIDDEN', ticket_status = ?,
                cluster_key = ?, cluster_label = ?, cluster_keywords_json = ?,
                sop_id = ?, sop_version = ?, sop_decision = ?, sop_citations_json = ?,
                sop_preconditions_json = ?, sop_verification_json = ?, sop_rollback_json = ?,
                sla_target_minutes = ?, security_hold = ?, nearest_centroid_cos = ?,
                quarantine_category = '', quarantine_reason = '', updated_at = ?
            WHERE complaint_id = ?;
            """,
            (
                target_dept,
                target_prio,
                new_t_status,
                new_c_key,
                new_c_label,
                json.dumps(new_c_kws),
                new_sop["sop_id"],
                new_sop["sop_version"],
                new_sop["sop_decision"],
                json.dumps(new_sop["sop_citations"]),
                json.dumps(new_sop["sop_preconditions"]),
                json.dumps(new_sop["sop_verification_steps"]),
                json.dumps(new_sop["sop_rollback_steps"]),
                int(new_sop["sla_target_minutes"]),
                1 if new_sop.get("security_hold") else 0,
                new_cos,
                now_iso,
                int(complaint_id),
            ),
        )
        conn.execute(
            """
            UPDATE reply_drafts
            SET draft_mode = 'TEMPLATE_GROUNDED', draft_text = ?, similarity_score = ?
            WHERE complaint_id = ? AND officer_approved = 0;
            """,
            (str(new_sop["draft_text"]), new_cos, int(complaint_id)),
        )
        conn.execute(
            """
            UPDATE complaints
            SET final_dept = ?, priority_level = ?, routing_status = 'AUTO_ROUTED', updated_at = ?
            WHERE complaint_id = ?;
            """,
            (LEGACY_DEPT_MAP[target_dept], target_prio, now_iso, int(complaint_id)),
        )
        assigned_sop_id = new_sop["sop_id"]
        assigned_cluster_label = new_c_label
        assigned_sop_grounded = bool(new_sop["sop_id"])
    else:
        conn.execute(
            """
            UPDATE ticket_enterprise_meta
            SET final_dept = ?, priority_level = ?, routing_status = 'OVERRIDDEN',
                routing_mode = 'Override', updated_at = ?
            WHERE complaint_id = ?;
            """,
            (target_dept, target_prio, now_iso, int(complaint_id)),
        )
        conn.execute(
            """
            UPDATE complaints
            SET final_dept = ?, priority_level = ?, updated_at = ?
            WHERE complaint_id = ?;
            """,
            (LEGACY_DEPT_MAP[target_dept], target_prio, now_iso, int(complaint_id)),
        )
    conn.execute(
        """
        INSERT INTO audit_logs (complaint_id, officer_id, action_type, old_value, new_value, reason, timestamp)
        VALUES (?, ?, 'DEPT_OVERRIDE', ?, ?, ?, ?);
        """,
        (
            int(complaint_id),
            int(db_officer_id),
            f"dept={old_dept}|prio={old_prio}",
            f"dept={target_dept}|prio={target_prio}",
            reason,
            now_iso,
        ),
    )

    old_label = DEPT_SHORT_NAMES.get(old_dept, old_dept)
    new_label = DEPT_SHORT_NAMES.get(target_dept, target_dept)
    summary_bits = []
    if target_dept != old_dept:
        summary_bits.append(f"reassigned {tcode} from {old_label} to {new_label}")
    if target_prio != old_prio:
        summary_bits.append(f"changed priority of {tcode} from {old_prio} to {target_prio}")
    summary = f"{actor_name} " + " and ".join(summary_bits) + f" — {reason}"

    ev_id = record_audit_event(
        conn,
        actor_name=actor_name,
        actor_role=actor_role,
        event_type="DEPT_OVERRIDDEN",
        target_id=tcode,
        target_dept=target_dept,
        outcome="SUCCESS",
        summary=summary,
        metadata={
            "complaint_id": int(complaint_id),
            "previous_department": old_dept,
            "new_department": target_dept,
            "previous_priority": old_prio,
            "new_priority": target_prio,
            "previous_cluster_key": old_cluster_key,
            "previous_routing_status": str(row["routing_status"]),
            "previous_routing_mode": str(row["routing_mode"]),
            "promoted_from_quarantine": was_quarantined,
        },
        reversible=True,
        timestamp=now_iso,
    )

    # Phase 2.1: Conflict-safe Admin Feedback Memory learning (strictly post-Stage 1 & Stage 2!)
    learned_memory: dict[str, Any] | None = None
    row_ood_sig = {}
    try:
        row_ood_sig = json.loads(str(row["ood_signals_json"] or "{}"))
    except Exception:
        row_ood_sig = {}
    was_gray_zone = str(row_ood_sig.get("zone") or "") == "ZONE_2_GRAY_REVIEW"
    stage2_blocked = str(row["quarantine_category"] or "") in (
        "EMPTY_OR_NON_TEXT", "REPEATED_CHAR_SPAM", "REPEATED_WORD_SPAM",
        "KEYBOARD_SMASH", "MIXED_GIBBERISH_BODY", "TRIVIAL_NOISE", "PROMO_SPAM",
    )
    stage1_security = bool(row["security_hold"]) or str(row_ood_sig.get("stage1_security") or "") == "HOLD"
    was_mem_matched = bool(row_ood_sig.get("feedback_memory_match"))
    if (stage1_security or stage2_blocked) and (was_quarantined or was_gray_zone or stage1_security):
        raise FeedbackSafetyBlockedError(
            "FEEDBACK_BLOCKED_SAFETY: SECURITY_HOLD and Stage-2 spam/gibberish tickets cannot be persisted into active-learning feedback memory or bulk-reassigned via override learning."
        )
    if (was_quarantined or was_gray_zone or was_mem_matched) and (not stage1_security) and (not stage2_blocked) and embedder is not None:
        from api.ml_v3.feedback_memory import get_feedback_memory
        from api.ml_v3.normalizer import normalize_for_ml

        nm = normalize_for_ml(str(row["masked_subject"]), str(row["masked_body"]))
        mem_text = nm["normalized_text"] or f"{row['masked_subject']} {row['masked_body']}"
        mem_vec = np.asarray(embedder.encode([mem_text])[0], dtype=np.float32)
        learned_memory = get_feedback_memory().learn(
            embedding=mem_vec,
            preview_text=f"{row['masked_subject']} — {row['masked_body']}",
            target_department=target_dept,
            approved_by=actor_name,
            source_ticket_id=tcode,
            previous_dept=old_dept,
        )
        record_audit_event(
            conn,
            actor_name=actor_name,
            actor_role=actor_role,
            event_type="FEEDBACK_MEMORY_LEARNED",
            target_id=str(learned_memory["id"]),
            target_dept=target_dept,
            outcome="SUCCESS",
            summary=f"{actor_name} {learned_memory['action'].lower()} feedback memory {learned_memory['id']} -> {DEPT_SHORT_NAMES.get(target_dept, target_dept)} from {tcode}",
            metadata={
                "memory_id": learned_memory["id"],
                "action": learned_memory["action"],
                "previous_department": learned_memory.get("previous_department"),
                "source_ticket_id": tcode,
            },
            reversible=False,
            timestamp=now_iso,
        )

    recompute_cluster_counts(conn)
    evaluate_enterprise_spikes(conn, now_iso=now_iso)
    return {
        "audit_event_id": ev_id,
        "complaint_id": int(complaint_id),
        "ticket_code": tcode,
        "old_department": old_dept,
        "new_department": target_dept,
        "old_priority_level": old_prio,
        "new_priority_level": target_prio,
        "routing_mode": "ADMIN_OVERRIDDEN" if was_quarantined else "Override",
        "sop_id": assigned_sop_id,
        "sop_grounded": assigned_sop_grounded,
        "cluster_label": assigned_cluster_label,
        "promoted_from_quarantine": was_quarantined,
        "sender_original": safe_decrypt_sender(row),
        "masked_subject": str(row["masked_subject"]),
        "learned_memory": learned_memory,
    }


def apply_rollback_audit_event(
    conn: sqlite3.Connection,
    *,
    audit_event_id: int,
    actor_name: str,
    actor_role: str,
    db_officer_id: int,
) -> dict[str, Any]:
    """Revert a reversible DEPT_OVERRIDDEN audit event and record ROLLBACK_EXECUTED (zero UPDATE on audit_events!)."""
    ev = conn.execute("SELECT * FROM audit_events WHERE id = ?;", (int(audit_event_id),)).fetchone()
    if ev is None:
        raise KeyError("Audit event not found.")
    if not bool(ev["reversible"]):
        raise ValueError("This audit event is not reversible.")
    rb_exists = conn.execute(
        "SELECT 1 FROM audit_rollbacks WHERE audit_event_id = ?;", (int(audit_event_id),)
    ).fetchone()
    if bool(ev["rolled_back"]) or rb_exists is not None:
        raise ValueError("This audit event has already been rolled back.")

    meta = json.loads(str(ev["metadata_json"] or "{}"))
    cid = int(meta["complaint_id"])
    prev_dept = str(meta["previous_department"])
    prev_prio = str(meta.get("previous_priority") or "P3")
    prev_status = str(meta.get("previous_routing_status") or "AUTO_ROUTED")
    prev_mode = str(meta.get("previous_routing_mode") or "Auto")
    now_iso = utc_now_iso()

    trow = conn.execute(
        "SELECT ticket_code, final_dept, priority_level FROM ticket_enterprise_meta WHERE complaint_id = ? AND is_deleted = 0;",
        (cid,),
    ).fetchone()
    if trow is None:
        raise KeyError("Target ticket no longer active.")

    cur_dept = str(trow["final_dept"])
    tcode = str(trow["ticket_code"])

    conn.execute(
        """
        UPDATE ticket_enterprise_meta
        SET final_dept = ?, priority_level = ?, routing_status = ?, routing_mode = ?, updated_at = ?
        WHERE complaint_id = ?;
        """,
        (prev_dept, prev_prio, prev_status, prev_mode, now_iso, cid),
    )
    conn.execute(
        "UPDATE complaints SET final_dept = ?, priority_level = ?, updated_at = ? WHERE complaint_id = ?;",
        (LEGACY_DEPT_MAP[prev_dept], prev_prio, now_iso, cid),
    )
    conn.execute(
        "INSERT OR IGNORE INTO audit_rollbacks (audit_event_id, rolled_back_by, rolled_back_at) VALUES (?, ?, ?);",
        (int(audit_event_id), str(actor_name), now_iso),
    )
    conn.execute(
        """
        INSERT INTO audit_logs (complaint_id, officer_id, action_type, old_value, new_value, reason, timestamp)
        VALUES (?, ?, 'ROLLBACK_EXECUTED', ?, ?, ?, ?);
        """,
        (
            cid,
            int(db_officer_id),
            cur_dept,
            prev_dept,
            f"Reverted audit event #{audit_event_id}",
            now_iso,
        ),
    )
    rb_ev_id = record_audit_event(
        conn,
        actor_name=actor_name,
        actor_role=actor_role,
        event_type="ROLLBACK_EXECUTED",
        target_id=tcode,
        target_dept=prev_dept,
        outcome="SUCCESS",
        summary=f"{actor_name} rolled back {tcode} from {DEPT_SHORT_NAMES.get(cur_dept, cur_dept)} back to {DEPT_SHORT_NAMES.get(prev_dept, prev_dept)} (ref Audit #{audit_event_id})",
        metadata={"complaint_id": cid, "reverted_event_id": int(audit_event_id), "restored_department": prev_dept},
        reversible=False,
        timestamp=now_iso,
    )
    recompute_cluster_counts(conn)
    evaluate_enterprise_spikes(conn, now_iso=now_iso)
    return {
        "rollback_event_id": rb_ev_id,
        "reverted_event_id": int(audit_event_id),
        "complaint_id": cid,
        "ticket_code": tcode,
        "restored_department": prev_dept,
        "restored_priority_level": prev_prio,
    }


def soft_delete_enterprise_ticket(
    conn: sqlite3.Connection,
    *,
    complaint_id: int,
    actor_name: str,
    actor_role: str,
    reason: str = "Deleted by System Admin",
) -> dict[str, Any]:
    """Safely remove ticket from active queue, clusters & spikes while preserving immutable audit_logs FK."""
    row = conn.execute(
        "SELECT m.ticket_code, m.final_dept, m.cluster_key, m.routing_mode, m.pii_record_uid, m.sender_original, c.masked_subject FROM ticket_enterprise_meta m JOIN complaints c ON c.complaint_id = m.complaint_id WHERE m.complaint_id = ? AND m.is_deleted = 0;",
        (int(complaint_id),),
    ).fetchone()
    if row is None:
        raise KeyError("Ticket not found.")
    tcode = str(row["ticket_code"])
    dept = str(row["final_dept"])
    was_ood = (dept == "UNASSIGNED") or (str(row["routing_mode"]) == "OOD_QUARANTINED")
    now_iso = utc_now_iso()

    conn.execute(
        "UPDATE ticket_enterprise_meta SET is_deleted = 1, updated_at = ? WHERE complaint_id = ?;",
        (now_iso, int(complaint_id)),
    )
    recompute_cluster_counts(conn)
    evaluate_enterprise_spikes(conn, now_iso=now_iso)
    ev_type = "OOD_DISMISSED" if was_ood else "TICKET_DELETED"
    record_audit_event(
        conn,
        actor_name=actor_name,
        actor_role=actor_role,
        event_type=ev_type,
        target_id=tcode,
        target_dept=dept,
        outcome="SUCCESS",
        summary=f"{actor_name} {'dismissed quarantined junk' if was_ood else 'deleted'} {tcode} ({DEPT_SHORT_NAMES.get(dept, dept)}) — {reason}",
        metadata={"complaint_id": int(complaint_id), "department": dept, "was_ood": was_ood},
        reversible=False,
        timestamp=now_iso,
    )
    total_active = int(
        conn.execute("SELECT COUNT(*) FROM ticket_enterprise_meta WHERE is_deleted = 0;").fetchone()[0]
    )
    return {
        "deleted": True,
        "dismissed_ood": was_ood,
        "complaint_id": int(complaint_id),
        "ticket_code": tcode,
        "department": dept,
        "sender_original": safe_decrypt_sender(row),
        "masked_subject": str(row["masked_subject"]),
        "total_active_tickets": total_active,
    }


def safe_run_enterprise_write(pool_writer: sqlite3.Connection, fn: Any, ops_config: Any, tracker: Any) -> Any:
    res = execute_write_with_retry(pool_writer, fn, config=ops_config, tracker=tracker)
    aggregate_ttl_cache.invalidate_all()
    return res


CLEAN_STARTER_6_TICKETS: tuple[tuple[str, str, str, str, str], ...] = (
    (
        "daniel.joseph@nexora.example",
        "Okta MFA authenticator reset after phone upgrade",
        "Hi IT Support, I replaced my mobile device over the weekend and my Okta 2FA authenticator codes did not transfer. Please help reset my MFA enrollment so I can complete morning sign-in.",
        "okta_mfa_screen.png",
        "Shows 6-digit MFA code rejection prompt on corporate login",
    ),
    (
        "arvind.rao@nexora.example",
        "AnyConnect VPN tunnel dropping on remote broadband",
        "Hi Network Team, every time I connect from home broadband my corporate AnyConnect VPN tunnel disconnects after two minutes with gateway timeout error 800. Remote engineering cannot reach internal repos.",
        "vpn_disconnect_trace.log",
        "IPSec handshake drops after 120 seconds on gateway pool",
    ),
    (
        "meera.krishnan@nexora.example",
        "Quarterly dashboard export freezes ERP with HTTP 502",
        "Hi Application Team, clicking export on the quarterly finance dashboard freezes the browser tab and our ERP returns HTTP 502 Bad Gateway errors since 10:15 AM.",
        "erp_502_screenshot.png",
        "Bad Gateway error captured during quarterly PO export",
    ),
    (
        "priya.raman@nexora.example",
        "Suspicious director impersonation phishing email received",
        "Hi Security Team, someone sent an urgent spoofed email pretending to be our director asking me to confirm corporate login details and approve a wire transfer via a suspicious link. I did not click it.",
        "phishing_headers.txt",
        "Preserved raw sender headers showing spoofed external domain",
    ),
    (
        "deepa.nair@nexora.example",
        "Double-charged card checkout awaiting refund settlement",
        "Hi Billing Team, money left the customer bank account twice after clicking confirm during checkout and the order still shows failed. Please verify the duplicate charge and issue a refund settlement.",
        "checkout_receipt_dup.pdf",
        "Duplicate transaction charge IDs on customer billing statement",
    ),
    (
        "nisha.george@nexora.example",
        "Third floor meeting room AC leaking & chair armrest broken",
        "Hi Facilities Team, the third floor meeting room air conditioning is freezing with water dripping from the ceiling vent, and the ergonomic chair armrest at seat 2A-09 is cracked. Please inspect when convenient.",
        "meeting_room_vent.jpg",
        "Water droplets near ceiling AC diffuser in Bay 3C",
    ),
)


def migrate_to_native_6dept_schema(conn: sqlite3.Connection) -> dict[str, Any]:
    """Safely migrate SQLite `officers` and `complaints` CHECK constraints to native 6 departments."""
    migrated: list[str] = []
    # Check officers DDL
    off_row = conn.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='officers';").fetchone()
    if off_row and off_row[0] and "'PAYMENT'" not in str(off_row[0]):
        conn.commit()
        conn.execute("PRAGMA foreign_keys = OFF;")
        try:
            conn.execute("BEGIN IMMEDIATE;")
            conn.execute("DROP TABLE IF EXISTS officers_v3_new;")
            conn.execute(
                """
                CREATE TABLE officers_v3_new (
                    officer_id      INTEGER PRIMARY KEY AUTOINCREMENT,
                    username        TEXT NOT NULL UNIQUE,
                    password_hash   TEXT NOT NULL,
                    full_name       TEXT NOT NULL,
                    role            TEXT NOT NULL CHECK (role IN ('OFFICER', 'ADMIN')),
                    department      TEXT CHECK (department IN ('IT_ACCESS', 'NETWORK', 'APPLICATION', 'SECURITY', 'PAYMENT', 'NON_IT', 'ALL', 'ALL_DEPTS')),
                    is_active       INTEGER NOT NULL DEFAULT 1,
                    created_at      TEXT NOT NULL DEFAULT (datetime('now'))
                );
                """
            )
            conn.execute(
                """
                INSERT INTO officers_v3_new (officer_id, username, password_hash, full_name, role, department, is_active, created_at)
                SELECT officer_id, username, password_hash, full_name, role, department, is_active, created_at FROM officers;
                """
            )
            conn.execute("DROP TABLE officers;")
            conn.execute("ALTER TABLE officers_v3_new RENAME TO officers;")
            conn.execute("COMMIT;")
            migrated.append("officers")
        except Exception:
            conn.execute("ROLLBACK;")
            raise
        finally:
            conn.execute("PRAGMA foreign_keys = ON;")

    # Backfill native 6-dept values inside officers
    for uname, dept in (("sec_officer", "SECURITY"), ("pay_officer", "PAYMENT"), ("nonit_officer", "NON_IT")):
        conn.execute("UPDATE officers SET department = ? WHERE username = ? AND department != ?;", (dept, uname, dept))

    # Check complaints DDL (upgrade to native 6 departments + UNASSIGNED + OOD_QUARANTINED + SECURITY_HOLD_ESCALATION)
    cmp_row = conn.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='complaints';").fetchone()
    if cmp_row and cmp_row[0] and (
        "'PAYMENT'" not in str(cmp_row[0])
        or "'UNASSIGNED'" not in str(cmp_row[0])
        or "'OOD_QUARANTINED'" not in str(cmp_row[0])
    ):
        old_sql = str(cmp_row[0])
        new_sql = old_sql
        if "'PAYMENT'" not in new_sql:
            new_sql = new_sql.replace(
                "('IT_ACCESS', 'NETWORK', 'APPLICATION')",
                "('IT_ACCESS', 'NETWORK', 'APPLICATION', 'SECURITY', 'PAYMENT', 'NON_IT', 'UNASSIGNED')",
            )
        elif "'UNASSIGNED'" not in new_sql:
            new_sql = new_sql.replace(
                "'SECURITY', 'PAYMENT', 'NON_IT'",
                "'SECURITY', 'PAYMENT', 'NON_IT', 'UNASSIGNED'",
            )
        new_sql = re.sub(
            r'CREATE\s+TABLE\s+"?complaints"?',
            'CREATE TABLE complaints_v3_new',
            new_sql,
            count=1,
            flags=re.IGNORECASE,
        )
        if "'SECURITY_HOLD_ESCALATION'" not in new_sql:
            new_sql = new_sql.replace(
                "'MULTI_ISSUE', 'EMERGING_CANDIDATE'",
                "'MULTI_ISSUE', 'EMERGING_CANDIDATE', 'SECURITY_HOLD_ESCALATION', 'OOD_QUARANTINED'",
            )
        elif "'OOD_QUARANTINED'" not in new_sql:
            new_sql = new_sql.replace(
                "'SECURITY_HOLD_ESCALATION'",
                "'SECURITY_HOLD_ESCALATION', 'OOD_QUARANTINED'",
            )
        # Preserve any existing indexes on complaints
        idx_rows = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='index' AND tbl_name='complaints' AND sql IS NOT NULL;"
        ).fetchall()
        cols = [str(r[1]) for r in conn.execute("PRAGMA table_info(complaints);").fetchall()]
        col_list = ", ".join(cols)

        conn.commit()
        conn.execute("PRAGMA foreign_keys = OFF;")
        try:
            conn.execute("BEGIN IMMEDIATE;")
            conn.execute("DROP TABLE IF EXISTS complaints_v3_new;")
            conn.execute(new_sql)
            conn.execute(f"INSERT INTO complaints_v3_new ({col_list}) SELECT {col_list} FROM complaints;")
            conn.execute("DROP TABLE complaints;")
            conn.execute("ALTER TABLE complaints_v3_new RENAME TO complaints;")
            for ir in idx_rows:
                try:
                    conn.execute(str(ir[0]))
                except Exception:
                    pass
            conn.execute("COMMIT;")
            migrated.append("complaints")
        except Exception:
            conn.execute("ROLLBACK;")
            raise
        finally:
            conn.execute("PRAGMA foreign_keys = ON;")

    # Backfill native 6-dept values inside complaints from ticket_enterprise_meta
    try:
        conn.execute(
            """
            UPDATE complaints
            SET predicted_dept = (SELECT m.predicted_dept FROM ticket_enterprise_meta m WHERE m.complaint_id = complaints.complaint_id),
                final_dept = (SELECT m.final_dept FROM ticket_enterprise_meta m WHERE m.complaint_id = complaints.complaint_id)
            WHERE EXISTS (SELECT 1 FROM ticket_enterprise_meta m WHERE m.complaint_id = complaints.complaint_id);
            """
        )
    except Exception:
        pass

    # Verify zero FK violations
    fk_issues = conn.execute("PRAGMA foreign_key_check;").fetchall()
    conn.commit()
    return {"migrated_tables": migrated, "fk_violations": len(fk_issues)}


def compute_6dept_drift_report(conn: sqlite3.Connection, embedder: MiniLMEmbedder) -> dict[str, Any]:
    """Compute all 7 drift signals natively across all 6 departments using drift_baseline.json."""
    from pathlib import Path

    bp = Path(__file__).resolve().parent.parent / "results" / "models" / "v3_6dept" / "drift_baseline.json"
    if not bp.is_file():
        return {"status": "NO_BASELINE", "signals": {}}
    base = json.loads(bp.read_text(encoding="utf-8"))

    quarantined_ood_count = int(
        conn.execute(
            "SELECT COUNT(*) FROM ticket_enterprise_meta WHERE is_deleted = 0 AND (routing_mode = 'OOD_QUARANTINED' OR final_dept = 'UNASSIGNED');"
        ).fetchone()[0]
    )
    rows = conn.execute(
        """
        SELECT m.final_dept, m.routing_confidence, m.routing_mode, m.cluster_key, c.masked_subject, c.masked_body
        FROM ticket_enterprise_meta m
        JOIN complaints c ON c.complaint_id = m.complaint_id
        WHERE m.is_deleted = 0
          AND m.routing_mode != 'OOD_QUARANTINED'
          AND m.final_dept != 'UNASSIGNED';
        """
    ).fetchall()
    n = len(rows)
    if n == 0:
        return {"status": "INSUFFICIENT_DATA", "sample_size": 0, "quarantined_ood_count": quarantined_ood_count, "departments": list(ENTERPRISE_DEPTS), "signals": {}}

    # Signal 1: 6-Dept Class Share PSI / JS-Divergence
    base_shares = base["signal_1_dept_shares"]
    cur_shares = {d: sum(1 for r in rows if str(r["final_dept"]) == d) / n for d in ENTERPRISE_DEPTS}
    eps = 1e-4
    p_vec = np.array([max(eps, float(base_shares.get(d, eps))) for d in ENTERPRISE_DEPTS])
    q_vec = np.array([max(eps, float(cur_shares.get(d, eps))) for d in ENTERPRISE_DEPTS])
    p_vec /= p_vec.sum()
    q_vec /= q_vec.sum()
    m_vec = 0.5 * (p_vec + q_vec)
    jsd = float(0.5 * np.sum(p_vec * np.log(p_vec / m_vec)) + 0.5 * np.sum(q_vec * np.log(q_vec / m_vec)))
    psi = float(np.sum((q_vec - p_vec) * np.log(q_vec / p_vec)))

    # Signal 2: Embedding centroid cosine distance
    texts = [f"{r['masked_subject']} {r['masked_body']}" for r in rows]
    vecs = np.asarray(embedder.encode(texts), dtype=np.float32)
    vn = np.linalg.norm(vecs, axis=1, keepdims=True)
    vecs = vecs / np.where(vn > 1e-8, vn, 1.0)
    b_cent = np.asarray(base["signal_2_embedding_centroid"], dtype=np.float32)
    cos_dists = 1.0 - (vecs @ b_cent)
    ood_rate = float(np.mean(cos_dists > float(base["signal_2_cos_dist_quantiles"]["p95"])))

    # Signal 3: Confidence drift
    confs = np.array([float(r["routing_confidence"]) for r in rows], dtype=np.float64)
    conf_mean = float(np.mean(confs))
    conf_shift = abs(conf_mean - float(base["signal_3_confidence_hist"]["mean"]))

    # Signal 4: Token length drift
    tok_lens = np.array([len(t.split()) for t in texts], dtype=np.float64)
    len_mean = float(np.mean(tok_lens))
    len_z = abs(len_mean - float(base["signal_4_token_length"]["mean"])) / max(1.0, float(base["signal_4_token_length"]["std"]))

    # Signal 5: Lexical proxy (unique word ratio vs baseline vocab)
    uniq_words = len({w.lower() for t in texts for w in _WORD_RE.findall(t)})
    lex_ratio = uniq_words / max(1, int(base["signal_5_vocab_size"]))

    # Signal 6: Cluster entropy drift
    cl_cnt = Counter(str(r["cluster_key"] or "misc") for r in rows)
    cp = np.array(list(cl_cnt.values()), dtype=np.float64) / n
    cl_ent = float(-np.sum(cp * np.log(np.maximum(cp, 1e-12))))
    ent_delta = abs(cl_ent - float(base["signal_6_cluster_entropy"]))

    # Signal 7: Review / Uncertainty rate drift
    rev_rate = float(np.mean([str(r["routing_mode"]) in ("Review", "NEEDS_REVIEW", "SECURITY_HOLD_ESCALATION") for r in rows]))
    rev_delta = rev_rate - float(base["signal_7_review_baseline_rate"])

    overall = "HEALTHY"
    if psi > 0.25 or ood_rate > 0.25 or conf_shift > 0.20:
        overall = "WARN"
    if psi > 0.50 or ood_rate > 0.45:
        overall = "DRIFT_DETECTED"

    return {
        "version": "v3.6_6dept_ood",
        "overall_status": overall,
        "sample_size": n,
        "quarantined_ood_count": quarantined_ood_count,
        "departments": list(ENTERPRISE_DEPTS),
        "signals": {
            "1_dept_share_psi_jsd": {"psi": round(psi, 4), "jsd": round(jsd, 4), "shares": {d: round(cur_shares[d], 4) for d in ENTERPRISE_DEPTS}, "status": "OK" if psi < 0.25 else "WARN"},
            "2_embedding_ood": {"mean_cos_dist": round(float(np.mean(cos_dists)), 4), "ood_rate_above_p95": round(ood_rate, 4), "status": "OK" if ood_rate < 0.25 else "WARN"},
            "3_confidence_drift": {"mean_conf": round(conf_mean, 4), "baseline_mean": base["signal_3_confidence_hist"]["mean"], "shift": round(conf_shift, 4), "status": "OK" if conf_shift < 0.20 else "WARN"},
            "4_length_drift": {"mean_tokens": round(len_mean, 2), "baseline_mean": base["signal_4_token_length"]["mean"], "z_shift": round(len_z, 2), "status": "OK" if len_z < 2.5 else "WARN"},
            "5_lexical_coverage": {"unique_terms": uniq_words, "baseline_vocab": base["signal_5_vocab_size"], "ratio": round(lex_ratio, 4), "status": "OK"},
            "6_cluster_entropy": {"entropy": round(cl_ent, 4), "baseline_entropy": base["signal_6_cluster_entropy"], "delta": round(ent_delta, 4), "status": "OK" if ent_delta < 1.8 else "WARN"},
            "7_uncertainty_rate": {"review_rate": round(rev_rate, 4), "baseline_rate": base["signal_7_review_baseline_rate"], "delta": round(rev_delta, 4), "status": "OK" if rev_delta < 0.25 else "WARN"},
        },
    }


def get_webmail_base_url() -> str:
    """Resolve NexoraMail peer base URL from CP_WEBMAIL_URL with safe local 127.0.0.1 fallback."""
    import os

    raw = os.environ.get("CP_WEBMAIL_URL", "").strip()
    if raw:
        return raw.rstrip("/")
    return "http://127.0.0.1:8080"


def dispatch_nexoramail_event(
    *,
    conn: sqlite3.Connection,
    ticket_code: str,
    complaint_id: int,
    event_kind: str,
    payload: dict[str, Any],
    actor_name: str,
    actor_role: str,
    department: str,
    target_url: str | None = None,
    ops_config: Any = None,
    tracker: Any = None,
) -> tuple[str, str | None]:
    """Send HMAC+Nonce signed event to NexoraMail (:8080/api/mail/deliver-reply).
    Returns (delivery_status, error_str_or_none). Falls back cleanly to outbound_dlq on failure.
    """
    import os
    import httpx

    url = validate_bridge_url(
        target_url
        or os.environ.get("NEXORA_WEBMAIL_CALLBACK_URL", "").strip()
        or f"{get_webmail_base_url()}/api/mail/deliver-reply"
    )
    raw_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    last_err = ""
    delivered = False
    attempts = 0
    if not bridge_circuit_breaker.allow_request():
        last_err = "CircuitBreaker OPEN — fail-fast queued to outbound_dlq"
    else:
        for attempt in range(2):
            attempts += 1
            ts_s, nonce_s, sig_s = sign_bridge_payload_v2(raw_bytes)
            hdrs = {
                "Content-Type": "application/json",
                "Accept": "application/json",
                "X-Nexora-Timestamp": ts_s,
                "X-Nexora-Nonce": nonce_s,
                "X-Nexora-Signature": sig_s,
                "X-Bridge-Timestamp": ts_s,
                "X-Bridge-Nonce": nonce_s,
                "X-Bridge-Signature": sig_s,
            }
            try:
                with httpx.Client(timeout=5.0) as client:
                    resp = client.post(url, content=raw_bytes, headers=hdrs)
                bridge_circuit_breaker.record_http_status(resp.status_code, resp.text[:180])
                if 200 <= resp.status_code < 300:
                    delivered = True
                    break
                last_err = f"HTTP {resp.status_code}: {resp.text[:180]}"
                if 400 <= resp.status_code < 500:
                    break
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {str(exc)[:180]}"
                bridge_circuit_breaker.record_failure(last_err)
            if attempt == 0:
                time.sleep(0.4)

    now_iso = utc_now_iso()
    delivery_id = str(payload.get("delivery_id") or "")
    if delivered:
        def _mark_ok(c: sqlite3.Connection) -> None:
            c.execute(
                "UPDATE ticket_enterprise_meta SET delivery_status = 'DELIVERED_TO_NEXORAMAIL', updated_at = ? WHERE complaint_id = ?;",
                (now_iso, int(complaint_id)),
            )
            ev_t = "RESOLUTION_DELIVERED" if event_kind == "RESOLVED" else "REPLY_DELIVERED"
            record_audit_event(
                c,
                actor_name=actor_name,
                actor_role=actor_role,
                event_type=ev_t,
                target_id=ticket_code,
                target_dept=department,
                outcome="SUCCESS",
                summary=f"Delivered {event_kind.lower()} for {ticket_code} to NexoraMail (delivery_id={delivery_id[:8]})",
                metadata={"delivery_id": delivery_id, "event_kind": event_kind},
                timestamp=now_iso,
            )

        if ops_config is not None:
            execute_write_with_retry(conn, _mark_ok, config=ops_config, tracker=tracker)
        else:
            _mark_ok(conn)
        return "DELIVERED_TO_NEXORAMAIL", None

    # Queue in outbound_dlq so officer action is never lost
    def _queue_dlq(c: sqlite3.Connection) -> None:
        c.execute(
            """
            INSERT OR IGNORE INTO outbound_dlq (
                ticket_id, delivery_id, event_kind, target_url, payload_json,
                attempts, last_error, status, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 'PENDING', ?, ?);
            """,
            (
                ticket_code,
                delivery_id,
                event_kind,
                url,
                raw_bytes.decode("utf-8"),
                attempts,
                last_err,
                now_iso,
                now_iso,
            ),
        )
        c.execute(
            "UPDATE ticket_enterprise_meta SET delivery_status = 'QUEUED_IN_DLQ', updated_at = ? WHERE complaint_id = ?;",
            (now_iso, int(complaint_id)),
        )
        record_audit_event(
            c,
            actor_name=actor_name,
            actor_role=actor_role,
            event_type="DELIVERY_QUEUED_DLQ",
            target_id=ticket_code,
            target_dept=department,
            outcome="FAILED",
            summary=f"Outbound delivery for {ticket_code} queued in DLQ after {attempts} attempts ({last_err[:120]})",
            metadata={"delivery_id": delivery_id, "target_url": url},
            timestamp=now_iso,
        )

    if ops_config is not None:
        execute_write_with_retry(conn, _queue_dlq, config=ops_config, tracker=tracker)
    else:
        _queue_dlq(conn)
    return "QUEUED_IN_DLQ", last_err


def retry_outbound_dlq_entry(
    *,
    conn: sqlite3.Connection,
    dlq_id: int,
    actor_name: str,
    actor_role: str,
    override_target_url: str | None = None,
    ops_config: Any = None,
    tracker: Any = None,
) -> dict[str, Any]:
    """Re-sign stored payload_json with fresh timestamp + nonce and retry delivery to NexoraMail."""
    import os
    import httpx

    row = conn.execute(
        "SELECT * FROM outbound_dlq WHERE id = ?;", (int(dlq_id),)
    ).fetchone()
    if row is None:
        raise KeyError("DLQ entry not found.")

    url = validate_bridge_url(
        override_target_url
        or str(row["target_url"] or "").strip()
        or os.environ.get("NEXORA_WEBMAIL_CALLBACK_URL", "").strip()
        or f"{get_webmail_base_url()}/api/mail/deliver-reply"
    )
    raw_bytes = str(row["payload_json"]).encode("utf-8")
    ts_s, nonce_s, sig_s = sign_bridge_payload_v2(raw_bytes)
    hdrs = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "X-Nexora-Timestamp": ts_s,
        "X-Nexora-Nonce": nonce_s,
        "X-Nexora-Signature": sig_s,
    }
    attempts = int(row["attempts"] or 0) + 1
    now_iso = utc_now_iso()
    ticket_code = str(row["ticket_id"])
    delivery_id = str(row["delivery_id"])

    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.post(url, content=raw_bytes, headers=hdrs)
        ok = 200 <= resp.status_code < 300
        err_str = "" if ok else f"HTTP {resp.status_code}: {resp.text[:180]}"
    except Exception as exc:
        ok = False
        err_str = f"{type(exc).__name__}: {str(exc)[:180]}"

    new_status = "DELIVERED" if ok else "PENDING"

    def _update(c: sqlite3.Connection) -> None:
        c.execute(
            """
            UPDATE outbound_dlq
            SET status = ?, attempts = ?, last_error = ?, target_url = ?, updated_at = ?
            WHERE id = ?;
            """,
            (new_status, attempts, err_str, url, now_iso, int(dlq_id)),
        )
        if ok:
            c.execute(
                "UPDATE ticket_enterprise_meta SET delivery_status = 'DELIVERED_TO_NEXORAMAIL', updated_at = ? WHERE ticket_code = ?;",
                (now_iso, ticket_code),
            )
            record_audit_event(
                c,
                actor_name=actor_name,
                actor_role=actor_role,
                event_type="DLQ_RETRY_SUCCEEDED",
                target_id=ticket_code,
                target_dept="ALL",
                outcome="SUCCESS",
                summary=f"DLQ retry #{dlq_id} delivered {ticket_code} to NexoraMail (attempt {attempts})",
                metadata={"dlq_id": int(dlq_id), "delivery_id": delivery_id},
                timestamp=now_iso,
            )

    if ops_config is not None:
        execute_write_with_retry(conn, _update, config=ops_config, tracker=tracker)
    else:
        _update(conn)

    return {
        "dlq_id": int(dlq_id),
        "ticket_id": ticket_code,
        "delivery_id": delivery_id,
        "status": new_status,
        "attempts": attempts,
        "last_error": err_str,
    }
