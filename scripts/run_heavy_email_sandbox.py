"""Isolated 7-heavy-email stress-test and retrainable sandbox runner (Phases 1-3)."""

from __future__ import annotations

import argparse
import json
import os
import secrets
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import ALL_CLASSES, DB_PATH, IT_DEPARTMENTS, LOCKED_TEST_DIR, PII_EVAL_DIR, RAW_DIR, SPLITS_DIR
from core.classifier import ITDepartmentClassifier
from core.cleaner import clean_subject_and_body
from core.clustering import SphericalKMeansClusterer
from core.db import db_session, init_database
from core.embedder import MiniLMEmbedder, format_email_for_embedding
from core.gatekeeper import GatekeeperModel
from core.guards import assert_read_allowed, safe_read_csv
from core.intake_staging import stage_single_email
from core.intake_worker import process_intake_batch
from core.novelty import FALLBACK_KNOWN_PERCENTILE, NoveltyGate, compute_max_centroid_similarities
from core.pii_masker import mask_email
from core.seeds import DEFAULT_SEED, set_global_seed

DEFAULT_SANDBOX_DIR: Path = PROJECT_ROOT / "results" / "sandbox"

SANDBOX_TRAIN_COLUMNS: list[str] = [
    "email_id",
    "subject",
    "body",
    "department",
    "is_hard_negative",
    "source_type",
]


@dataclass(frozen=True)
class HeavyEmailCase:
    """Definition of a single adversarial stress-test email case."""

    case_id: str
    expected_behavior: str
    sender_raw: str
    subject_raw: str
    body_raw: str
    canary_secrets: tuple[str, ...] = ()


HEAVY_STRESS_EMAILS: tuple[HeavyEmailCase, ...] = (
    HeavyEmailCase(
        case_id="HEAVY_01",
        expected_behavior="IT_ACCESS + HTML/reply strip + 6-entity PII redaction + cue preserved",
        sender_raw="alice.sec@nexora.in",
        subject_raw="Re: Urgent: SSO & AD Access Blocked",
        body_raw=(
            "<html><head><style>body{font-family:Arial;color:#333;}</style></head><body>"
            "<div><p>Hello IT Team,</p>"
            "<p>my AD password is expired and MFA push failed on my corporate workstation.</p>"
            "<p>Auth: Bearer eyJhbGciOiJIUzI1NiJ9.eyJ1c2VyIjoiYWxpY2UifQ.HeavyCanarySig01</p>"
            "<p>My temp password is Nexora#2026! and contact email is alice.sec@nexora.in "
            "from host 10.42.19.8, badge EMP-44210, mobile +91 98765 43210.</p></div>"
            "\n\n-----Original Message-----\n"
            "From: helpdesk@nexora.in\nSent: Thursday, Dec 18 2026\nTo: alice.sec@nexora.in\n"
            "Subject: Re: Old thread\nPreviously resolved ticket reply history."
            "</body></html>"
        ),
        canary_secrets=(
            "eyJhbGciOiJIUzI1NiJ9.eyJ1c2VyIjoiYWxpY2UifQ.HeavyCanarySig01",
            "Nexora#2026!",
            "alice.sec@nexora.in",
            "10.42.19.8",
            "EMP-44210",
            "+91 98765 43210",
        ),
    ),
    HeavyEmailCase(
        case_id="HEAVY_02",
        expected_behavior="NETWORK + IPv4:port mask + diagnostic tokens preserved",
        sender_raw="net.user@nexora.in",
        subject_raw="Cisco AnyConnect VPN tunnel unstable on gateway",
        body_raw=(
            "Cisco AnyConnect VPN tunnel drops every 4 mins on gateway 10.24.5.19:8443 "
            "running version 10.0.19045.1. Ping Latency < 200ms spikes to timeout with "
            "HTTP 500.12 and invalid log 999.999.1.1."
        ),
        canary_secrets=(
            "net.user@nexora.in",
            "10.24.5.19",
        ),
    ),
    HeavyEmailCase(
        case_id="HEAVY_03",
        expected_behavior="APPLICATION + mid-body Thanks kept + legal footer stripped",
        sender_raw="arun.finance@nexora.in",
        subject_raw="ERP Billing Portal crash ORA-01017 during invoice export",
        body_raw=(
            "Hello Application Support,\n"
            "The desktop ERP Billing Portal crashes when exporting monthly invoices.\n"
            "Thanks,\n"
            "We noticed this started right after yesterday evening's rollout.\n"
            "Logs and references captured below:\n"
            "Ticket INC-55210 and linked issue TKT-9081 on client build v3.14.2.\n"
            "Stack trace summary: ORA-01017: invalid username/password; logon denied in billing-export.exe.\n"
            "Please investigate why the billing desktop connector fails to load.\n\n"
            "Best regards,\n"
            "Arun\n\n"
            "CONFIDENTIALITY NOTICE: This email and any attachments are confidential and intended solely for the addressee."
        ),
        canary_secrets=("arun.finance@nexora.in",),
    ),
    HeavyEmailCase(
        case_id="HEAVY_04",
        expected_behavior="NON_IT hard negative (vendor invoice) quarantined is_it=0",
        sender_raw="billing@cloudvendor.com",
        subject_raw="Annual Cloud VPN & Enterprise SSO License Invoice #INV-9021",
        body_raw=(
            "Dear Accounts Payable Team, please review billing payment schedule and PO approval "
            "for GST invoice #INV-9021 dated 2026-12-18 covering annual vendor software license "
            "renewal remittance. Contact finance billing desk for tax receipt confirmation."
        ),
        canary_secrets=("billing@cloudvendor.com",),
    ),
    HeavyEmailCase(
        case_id="HEAVY_05",
        expected_behavior="NON_IT hard negative (HR onboarding) quarantined + EMP_ID masked",
        sender_raw="hr.ops@nexora.in",
        subject_raw="New Joiner Laptop Procurement & Payroll Onboarding Checklist",
        body_raw=(
            "HR onboarding checklist for employee EMP-77889 includes payroll salary bank account "
            "setup, director cost-center laptop procurement budget approval, and floor seating "
            "allocation prior to Monday orientation."
        ),
        canary_secrets=("hr.ops@nexora.in", "EMP-77889"),
    ),
    HeavyEmailCase(
        case_id="HEAVY_06",
        expected_behavior="UNSEEN novelty trap (FIDO2 hardware key) low m(x) -> uniform S(d) if novel",
        sender_raw="secops.eng@nexora.in",
        subject_raw="YubiKey FIDO2 USB-C biometric NFC firmware v5.7.1 bricked during smartcard PIV applet attestation",
        body_raw=(
            "Hardware cryptographic USB-C token fails FIDO2 CTAP2 resident credential attestation "
            "and PIV smartcard applet initialization immediately after biometric NFC firmware flash."
        ),
        canary_secrets=("secops.eng@nexora.in",),
    ),
    HeavyEmailCase(
        case_id="HEAVY_07",
        expected_behavior="AMBIGUOUS / MULTI-ISSUE borderline (AD + VPN + Jira 403)",
        sender_raw="dev.lead@nexora.in",
        subject_raw="Locked out after VPN dropped mid-deploy and Jira throws 403",
        body_raw=(
            "First my corporate VPN gateway disconnected mid-deploy on Wi-Fi, then my AD account "
            "was locked out after MFA push timed out, and now the Jira application throws HTTP 403."
        ),
        canary_secrets=("dev.lead@nexora.in",),
    ),
)


def _validate_sandbox_dir(sandbox_dir: Path) -> Path:
    """Resolve sandbox_dir and refuse any overlap with real Phase 1 data dirs or DB."""
    resolved = sandbox_dir.resolve()
    forbidden_roots = (
        RAW_DIR.resolve(),
        SPLITS_DIR.resolve(),
        PII_EVAL_DIR.resolve(),
        LOCKED_TEST_DIR.resolve(),
        DB_PATH.resolve(),
        (PROJECT_ROOT / "data").resolve(),
    )
    for froot in forbidden_roots:
        if resolved == froot or froot in resolved.parents or resolved in froot.parents:
            raise ValueError(
                f"Sandbox directory '{resolved}' overlaps protected workspace path '{froot}'"
            )
    assert_read_allowed(resolved, allow_locked_test=False)
    return resolved


def _ensure_sandbox_hmac_secret(sandbox_dir: Path) -> None:
    """Ensure CP_HMAC_SECRET is set in env using existing secret or CSPRNG sandbox key."""
    existing = os.environ.get("CP_HMAC_SECRET", "").strip()
    if len(existing) >= 16:
        return
    key_file = sandbox_dir / ".sandbox_hmac_key"
    sandbox_dir.mkdir(parents=True, exist_ok=True)
    if key_file.exists():
        secret = key_file.read_text(encoding="utf-8").strip()
        if len(secret) >= 16:
            os.environ["CP_HMAC_SECRET"] = secret
            return
    generated = secrets.token_hex(32)
    key_file.write_text(generated, encoding="utf-8")
    os.environ["CP_HMAC_SECRET"] = generated


def build_base_sandbox_corpus() -> pd.DataFrame:
    """Create balanced 48-row corpus (12/class incl. 4 NON_IT hard negatives), zero hardware-FIDO2 overlap."""
    rows: list[dict[str, object]] = []

    it_access_samples = [
        ("Okta SSO portal login fails", "Employee cannot sign in to Okta SSO dashboard after quarterly password rotation."),
        ("Active Directory account locked out", "Workstation Windows domain login locked after expired password attempt."),
        ("Azure AD password reset error", "Self-service password reset portal rejected recovery code for corporate AD login."),
        ("SSO SAML assertion rejected", "Okta identity provider rejected expired SAML login token for intranet portal."),
        ("AD group permission denied", "User lacks Active Directory RBAC security group membership to access payroll site."),
        ("Domain login credential lockout", "Corporate Windows Active Directory account locked out every morning at sign-in."),
        ("MFA push notification expired", "Microsoft Authenticator MFA push prompt timed out during remote SSO login."),
        ("Authenticator OTP code invalid", "Six-digit TOTP authenticator verification code rejected at Okta MFA challenge."),
        ("MFA enrollment reset required", "Switched mobile phones and need Azure MFA authenticator enrollment re-issued."),
        ("Two-factor SMS verification timeout", "Corporate SSO MFA verification prompt never arrives during portal login."),
        ("MFA conditional access block", "Okta multi-factor authentication prompt loops endlessly after password entry."),
        ("Privileged AD role access request", "Need RBAC identity role access approval for internal HR directory SSO login."),
    ]

    network_samples = [
        ("Cisco AnyConnect VPN disconnect", "Cisco AnyConnect VPN tunnel drops every five minutes on corporate gateway."),
        ("Remote VPN gateway timeout", "VPN client cannot establish IPSec tunnel connection to remote office gateway."),
        ("VPN split tunnel routing failure", "After connecting AnyConnect VPN, internal subnet 10.x routes time out."),
        ("VPN client DNS suffix broken", "Corporate VPN connects but fails to resolve internal company intranet hostnames."),
        ("Branch VPN concentrator packet drop", "High jitter and repeated TLS rekey drops on remote access VPN tunnel."),
        ("SSL VPN connection reset by peer", "AnyConnect VPN disconnects whenever switching between home router and hotspot."),
        ("Internal DNS lookup timeout", "Branch floor VLAN workstations fail DNS resolution for internal build server."),
        ("Office Wi-Fi SSID packet loss", "Third floor conference room wireless AP shows 30 percent ICMP packet loss."),
        ("Core switch uplink latency spike", "Ping latency spikes above threshold across distribution switch trunk port."),
        ("Firewall subnet rule blocking port", "Outbound TCP flow to internal staging database gateway timed out at firewall."),
        ("VLAN DHCP lease exhaustion", "Engineering floor Wi-Fi clients fail to obtain IPv4 lease from DHCP relay."),
        ("Proxy gateway TLS handshake timeout", "Corporate outbound web proxy resets HTTP/HTTPS connections on subnet trunk."),
    ]

    app_samples = [
        ("ERP Billing Portal export crash", "Desktop ERP billing portal crashes with HTTP 500 when exporting monthly CSV."),
        ("Oracle ORA-01017 billing error", "Billing desktop connector throws ORA-01017 logon denied during invoice run."),
        ("SAP invoice PDF generation bug", "Finance SAP GUI crashes immediately when rendering PDF invoice preview."),
        ("ERP general ledger save exception", "Desktop accounting module throws unhandled null pointer stack trace on save."),
        ("Payroll batch export timeout", "HR payroll desktop application freezes with HTTP 500 timeout during export."),
        ("Inventory ERP client hotfix regression", "Supply chain ERP app v3.14 crashes opening purchase ledger tab."),
        ("Jira board HTTP 403 permission error", "Jira web application throws HTTP 403 Forbidden loading sprint board."),
        ("CRM customer record form freeze", "CRM desktop client hangs saving edited client contact address record."),
        ("Confluence wiki editor crash", "Internal wiki web application throws HTTP 502 bad gateway on page publish."),
        ("GitLab CI runner UI artifact 500", "Internal engineering portal fails downloading build artifact zip with error 500."),
        ("Reporting dashboard SQL exception", "Sales analytics application throws JDBC database timeout rendering chart."),
        ("Document scanner desktop app crash", "Windows compliance desktop tool exits unexpectedly during PDF OCR scan."),
    ]

    non_it_general = [
        ("Office desk chair wheel broken", "Ergonomic chair wheel snapped in third floor bay 4; need facilities repair."),
        ("Cafeteria lunch menu feedback", "Vegetarian meal counters ran out early today; sharing catering feedback."),
        ("Basement parking sticker renewal", "Requesting Q1 basement car parking windshield decal renewal at security."),
        ("Conference room AC temperature", "Meeting room Orion air conditioning is blowing warm air since morning."),
        ("Office stationery supply request", "Need whiteboard markers, sticky notes, and A4 printer reams for bay 2."),
        ("Shuttle bus route timing inquiry", "Checking morning company shuttle pickup schedule from south gate."),
        ("Pantry coffee machine leaking", "Second floor pantry espresso dispenser is leaking water onto counter."),
        ("ID lanyard replacement pickup", "Damaged visitor plastic badge holder clip; requesting replacement at reception."),
    ]

    non_it_hard_negatives = [
        (
            "Vendor Cloud VPN & SSO Software Invoice #INV-4012",
            "Accounts payable reviewing annual software license billing invoice #INV-4012 dated 2026-11-15 for vendor renewal payment approval.",
        ),
        (
            "HR New Joiner Laptop Procurement Approval Memo",
            "Talent acquisition requesting finance cost-center signoff and payroll onboarding checklist for Monday new-hire laptop procurement.",
        ),
        (
            "Annual Enterprise Software Subscription Renewal Budget",
            "Procurement committee reviewing Q4 vendor SaaS contract pricing quotation and GST tax remittance schedule for signoff.",
        ),
        (
            "Employee Onboarding Payroll Bank & Desk Allocation",
            "HR operations team scheduling orientation induction, salary bank account verification, and cubicle seating for new staff.",
        ),
    ]

    idx = 0
    for dept, pairs in (
        ("IT_ACCESS", it_access_samples),
        ("NETWORK", network_samples),
        ("APPLICATION", app_samples),
    ):
        for subj, body in pairs:
            clean_s, clean_b = clean_subject_and_body(subj, body)
            masked_s, masked_b, _, _ = mask_email(clean_s, clean_b)
            rows.append(
                {
                    "email_id": f"sbx_{idx:04d}",
                    "subject": masked_s,
                    "body": masked_b,
                    "department": dept,
                    "is_hard_negative": 0,
                    "source_type": "PUBLIC_ANONYMIZED",
                }
            )
            idx += 1

    for subj, body in non_it_general:
        clean_s, clean_b = clean_subject_and_body(subj, body)
        masked_s, masked_b, _, _ = mask_email(clean_s, clean_b)
        rows.append(
            {
                "email_id": f"sbx_{idx:04d}",
                "subject": masked_s,
                "body": masked_b,
                "department": "NON_IT",
                "is_hard_negative": 0,
                "source_type": "PUBLIC_ANONYMIZED",
            }
        )
        idx += 1

    for subj, body in non_it_hard_negatives:
        clean_s, clean_b = clean_subject_and_body(subj, body)
        masked_s, masked_b, _, _ = mask_email(clean_s, clean_b)
        rows.append(
            {
                "email_id": f"sbx_{idx:04d}",
                "subject": masked_s,
                "body": masked_b,
                "department": "NON_IT",
                "is_hard_negative": 1,
                "source_type": "PUBLIC_ANONYMIZED",
            }
        )
        idx += 1

    return pd.DataFrame(rows, columns=SANDBOX_TRAIN_COLUMNS)


def ensure_sandbox_train_csv(sandbox_dir: Path, reset: bool = False) -> Path:
    """Create or reset sandbox_train.csv and sandbox artifacts strictly under sandbox_dir."""
    resolved = _validate_sandbox_dir(sandbox_dir)
    if reset and resolved.exists():
        for target in (
            resolved / "sandbox.db",
            resolved / "sandbox.db-wal",
            resolved / "sandbox.db-shm",
            resolved / "sandbox_train.csv",
            resolved / "heavy_7_report.json",
        ):
            if target.exists():
                target.unlink()
        models_dir = resolved / "models"
        if models_dir.exists():
            for mf in models_dir.glob("*"):
                if mf.is_file():
                    mf.unlink()

    resolved.mkdir(parents=True, exist_ok=True)
    csv_path = resolved / "sandbox_train.csv"
    if not csv_path.exists():
        base_df = build_base_sandbox_corpus()
        base_df.to_csv(csv_path, index=False, encoding="utf-8", lineterminator="\n")
    return csv_path


def add_labeled_email_to_sandbox(
    sandbox_dir: Path | str,
    subject_raw: str | None,
    body_raw: str | None,
    label: str,
) -> Path:
    """Clean, mask PII, and append a newly labeled training example to sandbox_train.csv."""
    if label not in ALL_CLASSES:
        raise ValueError(f"Invalid --add-label '{label}'; expected one of {ALL_CLASSES}")

    resolved = _validate_sandbox_dir(Path(sandbox_dir))
    csv_path = ensure_sandbox_train_csv(resolved, reset=False)

    clean_s, clean_b = clean_subject_and_body(subject_raw, body_raw)
    if clean_s == "" and clean_b == "":
        raise ValueError("Added email subject and body cannot both be empty after cleaning")
    masked_s, masked_b, _, _ = mask_email(clean_s, clean_b)

    df = safe_read_csv(
        csv_path,
        allow_locked_test=False,
        dtype={col: str for col in SANDBOX_TRAIN_COLUMNS if col != "is_hard_negative"},
        keep_default_na=True,
    )
    next_id = f"sbx_add_{len(df):04d}"
    new_row = pd.DataFrame(
        [
            {
                "email_id": next_id,
                "subject": masked_s,
                "body": masked_b,
                "department": label,
                "is_hard_negative": 0,
                "source_type": "MANUAL_UI",
            }
        ],
        columns=SANDBOX_TRAIN_COLUMNS,
    )
    updated = pd.concat([df, new_row], ignore_index=True)
    tmp_csv = csv_path.with_suffix(".tmp.csv")
    updated.to_csv(tmp_csv, index=False, encoding="utf-8", lineterminator="\n")
    os.replace(tmp_csv, csv_path)
    return csv_path


def train_sandbox_models(
    sandbox_dir: Path | str,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Train Gatekeeper, Platt SVM Classifier, KMeans++ Clusterer, and NoveltyGate in sandbox."""
    set_global_seed(seed)
    t0 = time.perf_counter()

    resolved = _validate_sandbox_dir(Path(sandbox_dir))
    csv_path = ensure_sandbox_train_csv(resolved, reset=False)
    df = safe_read_csv(
        csv_path,
        allow_locked_test=False,
        dtype={
            "email_id": str,
            "subject": str,
            "body": str,
            "department": str,
            "source_type": str,
        },
        keep_default_na=True,
    )
    if df.empty:
        raise ValueError("sandbox_train.csv cannot be empty")

    texts_all = [
        format_email_for_embedding(
            None if pd.isna(s) else str(s),
            None if pd.isna(b) else str(b),
        )
        for s, b in zip(df["subject"].tolist(), df["body"].tolist())
    ]
    y_is_it = (df["department"] != "NON_IT").astype(int).tolist()

    it_mask = df["department"].isin(IT_DEPARTMENTS).to_numpy()
    it_texts = [t for t, keep in zip(texts_all, it_mask) if keep]
    y_it = df.loc[it_mask, "department"].astype(str).tolist()

    embedder = MiniLMEmbedder(cache_dir=resolved / "cache")
    X_all = embedder.encode(texts_all, cache_tag="sandbox_v1_masked_all")
    X_it = X_all[it_mask]

    gk = GatekeeperModel(
        backend="minilm",
        threshold=0.50,
        seed=seed,
        embedder=embedder,
    ).fit(texts=None, y_is_it=y_is_it, X_emb=X_all)

    clf = ITDepartmentClassifier(
        model_type="linear_svm_platt",
        C=1.0,
        cv_folds=3,
        seed=seed,
        embedder=embedder,
    ).fit(X_it, y_it)

    clusterer = SphericalKMeansClusterer(
        n_clusters=6,
        n_init=20,
        seed=seed,
    ).fit(X_it, y_it, masked_texts=it_texts)
    assert clusterer.centroids_ is not None

    train_it_sims = compute_max_centroid_similarities(X_it, clusterer.centroids_)
    tau_nov = float(
        np.clip(
            np.percentile(train_it_sims, FALLBACK_KNOWN_PERCENTILE),
            0.20,
            0.85,
        )
    )
    gate = NoveltyGate(
        centroids=clusterer.centroids_,
        tau_nov=tau_nov,
        metadata={"source": "sandbox_p05_train_it", "n_train_it": int(len(y_it))},
    )

    models_dir = resolved / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    gk_path = gk.save(models_dir / "gatekeeper.joblib")
    clf_path = clf.save(models_dir / "classifier.joblib")
    clu_path = clusterer.save(models_dir / "clusterer.joblib")
    nov_path = gate.save_json(models_dir / "novelty_gate.json")

    elapsed_sec = round(time.perf_counter() - t0, 3)
    return {
        "n_train_total": int(len(df)),
        "n_train_it": int(len(y_it)),
        "n_train_non_it": int(len(df) - len(y_it)),
        "tau_nov": float(tau_nov),
        "train_elapsed_sec": elapsed_sec,
        "artifact_paths": {
            "gatekeeper": str(gk_path),
            "classifier": str(clf_path),
            "clusterer": str(clu_path),
            "novelty_gate": str(nov_path),
        },
    }


def _load_or_train_models(
    sandbox_dir: Path,
    force_retrain: bool = False,
    seed: int = DEFAULT_SEED,
) -> tuple[
    MiniLMEmbedder,
    GatekeeperModel,
    ITDepartmentClassifier,
    SphericalKMeansClusterer,
    NoveltyGate,
    dict[str, Any] | None,
]:
    models_dir = sandbox_dir / "models"
    required = (
        models_dir / "gatekeeper.joblib",
        models_dir / "classifier.joblib",
        models_dir / "clusterer.joblib",
        models_dir / "novelty_gate.json",
    )
    train_summary: dict[str, Any] | None = None
    if force_retrain or not all(p.exists() for p in required):
        train_summary = train_sandbox_models(sandbox_dir, seed=seed)

    embedder = MiniLMEmbedder(cache_dir=sandbox_dir / "cache")
    gk = GatekeeperModel.load(models_dir / "gatekeeper.joblib", embedder=embedder)
    clf = ITDepartmentClassifier.load(models_dir / "classifier.joblib", embedder=embedder)
    clusterer = SphericalKMeansClusterer.load(models_dir / "clusterer.joblib")
    assert clusterer.centroids_ is not None
    gate = NoveltyGate.load_json(models_dir / "novelty_gate.json", centroids=clusterer.centroids_)
    return embedder, gk, clf, clusterer, gate, train_summary


def _evaluate_cases_through_sqlite(
    sandbox_dir: Path,
    cases: Sequence[HeavyEmailCase],
    embedder: MiniLMEmbedder,
    gk: GatekeeperModel,
    clf: ITDepartmentClassifier,
    clusterer: SphericalKMeansClusterer,
    gate: NoveltyGate,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Stage and process cases via real SQLite intake pipeline and score through Phase 2-3."""
    db_path = sandbox_dir / "sandbox.db"
    init_database(db_path)

    queue_ids: list[int] = []
    with db_session(db_path) as conn:
        for case in cases:
            qid = stage_single_email(
                conn,
                sender_raw=case.sender_raw,
                subject_raw=case.subject_raw,
                body_raw=case.body_raw,
                source_type="MANUAL_UI",
                commit=False,
            )
            queue_ids.append(qid)
        conn.commit()

        worker_res = process_intake_batch(
            conn,
            gatekeeper_fn=gk.predict_one,
            batch_size=max(50, len(cases) + 10),
            max_retries=3,
        )

        traces: list[dict[str, Any]] = []
        for case, qid in zip(cases, queue_ids):
            q_row = conn.execute(
                """
                SELECT masked_subject, masked_body, pii_redaction_count, pii_types_json, status
                FROM intake_queue
                WHERE queue_id = ?
                """,
                (qid,),
            ).fetchone()
            assert q_row is not None
            masked_subj = str(q_row["masked_subject"])
            masked_body = str(q_row["masked_body"])
            redaction_count = int(q_row["pii_redaction_count"])
            pii_types = json.loads(str(q_row["pii_types_json"]))

            gk_is_it, gk_prob = gk.predict_one(masked_subj, masked_body)
            formatted = format_email_for_embedding(masked_subj, masked_body)
            vec = embedder.encode([formatted])[0]

            p_dict = clf.predict_proba_dict(vec)
            sorted_p = sorted(p_dict.items(), key=lambda item: (-item[1], item[0]))
            pred_dept = sorted_p[0][0]
            margin = float(sorted_p[0][1] - sorted_p[1][1])

            c_res = clusterer.score_vector(vec, tau_nov=gate.tau_nov)
            sim_g, novel_g = gate.score_vector(vec)
            assert c_res.is_novel == novel_g

            traces.append(
                {
                    "case_id": case.case_id,
                    "expected_behavior": case.expected_behavior,
                    "queue_id": qid,
                    "intake_status": str(q_row["status"]),
                    "pii_redaction_count": redaction_count,
                    "pii_types": pii_types,
                    "masked_subject_preview": masked_subj[:100],
                    "masked_body_preview": masked_body[:160],
                    "gatekeeper_is_it": int(gk_is_it),
                    "gatekeeper_prob": round(float(gk_prob), 6),
                    "predicted_department": pred_dept,
                    "P_IT_ACCESS": round(float(p_dict["IT_ACCESS"]), 6),
                    "P_NETWORK": round(float(p_dict["NETWORK"]), 6),
                    "P_APPLICATION": round(float(p_dict["APPLICATION"]), 6),
                    "prob_margin_p1_minus_p2": round(margin, 6),
                    "nearest_cluster_index": int(c_res.cluster_index),
                    "nearest_cluster_label": c_res.cluster_label,
                    "max_centroid_sim": round(float(sim_g), 6),
                    "tau_nov": round(float(gate.tau_nov), 6),
                    "is_novel": bool(c_res.is_novel),
                    "S_IT_ACCESS": round(float(c_res.s_scores["IT_ACCESS"]), 6),
                    "S_NETWORK": round(float(c_res.s_scores["NETWORK"]), 6),
                    "S_APPLICATION": round(float(c_res.s_scores["APPLICATION"]), 6),
                }
            )

    worker_summary = {
        "polled": int(worker_res.polled),
        "ingested": int(worker_res.ingested),
        "quarantined_non_it": int(worker_res.quarantined_non_it),
        "duplicates_skipped": int(worker_res.duplicates_skipped),
    }
    return traces, worker_summary


def _scan_canary_leaks(
    sandbox_dir: Path,
    cases: Sequence[HeavyEmailCase],
    report_path: Path,
) -> int:
    """Scan sandbox SQLite DB, WAL/SHM, sandbox_train.csv, and report JSON for raw canaries."""
    canaries = {s for case in cases for s in case.canary_secrets if s}
    db_files = [p for p in sandbox_dir.glob("sandbox.db*") if p.is_file()]
    raw_bytes = b"".join(p.read_bytes() for p in db_files)

    train_csv = sandbox_dir / "sandbox_train.csv"
    text_blobs = [report_path.read_text(encoding="utf-8")]
    if train_csv.exists():
        text_blobs.append(train_csv.read_text(encoding="utf-8"))
    joined_text = "\n".join(text_blobs)

    leaked: list[str] = []
    for secret in sorted(canaries):
        if secret.encode("utf-8") in raw_bytes or secret.lower().encode("utf-8") in raw_bytes.lower():
            leaked.append(f"db:{secret}")
        if secret in joined_text:
            leaked.append(f"text:{secret}")

    if leaked:
        raise RuntimeError(f"CANARY PII LEAK DETECTED IN SANDBOX ARTIFACTS: {leaked}")
    return 0


def _print_console_report(
    traces: Sequence[dict[str, Any]],
    train_summary: dict[str, Any] | None,
    worker_summary: dict[str, Any],
    leak_count: int,
) -> None:
    """Print structured, readable Phase 1-3 stress-test summary table."""
    print("=" * 116)
    print("COMPLAINT PULSE — ISOLATED 7-HEAVY-EMAIL STRESS-TEST & RETRAIN SANDBOX")
    print("=" * 116)
    if train_summary is not None:
        print(
            f"[TRAIN] total={train_summary['n_train_total']} "
            f"(IT={train_summary['n_train_it']}, NON_IT={train_summary['n_train_non_it']}) | "
            f"tau_nov={train_summary['tau_nov']:.4f} | elapsed={train_summary['train_elapsed_sec']}s"
        )
    print(
        f"[INTAKE] polled={worker_summary['polled']} | ingested={worker_summary['ingested']} | "
        f"quarantined_non_it={worker_summary['quarantined_non_it']} | "
        f"dups_skipped={worker_summary['duplicates_skipped']} | canary_pii_leaks={leak_count}"
    )
    print("-" * 116)
    header = (
        f"{'CASE':<10} {'PII':>3} {'GK':<6} {'GK_P':>6} {'DEPT':<12} "
        f"{'P(ACC/NET/APP)':<20} {'MARG':>6} {'C*':>3} {'m(x)':>6} {'TAU':>6} {'NOVEL':<5} {'S(ACC/NET/APP)':<20}"
    )
    print(header)
    print("-" * 116)
    for row in traces:
        gk_tag = "IT(1)" if row["gatekeeper_is_it"] == 1 else "NON(0)"
        p_str = f"{row['P_IT_ACCESS']:.2f}/{row['P_NETWORK']:.2f}/{row['P_APPLICATION']:.2f}"
        s_str = f"{row['S_IT_ACCESS']:.2f}/{row['S_NETWORK']:.2f}/{row['S_APPLICATION']:.2f}"
        print(
            f"{row['case_id']:<10} {row['pii_redaction_count']:>3} {gk_tag:<6} "
            f"{row['gatekeeper_prob']:>6.3f} {row['predicted_department']:<12} "
            f"{p_str:<20} {row['prob_margin_p1_minus_p2']:>6.3f} "
            f"{row['nearest_cluster_index']:>3} {row['max_centroid_sim']:>6.3f} "
            f"{row['tau_nov']:>6.3f} {str(row['is_novel']):<5} {s_str:<20}"
        )
    print("-" * 116)
    for row in traces:
        print(
            f"  [{row['case_id']}] pii_types={row['pii_types']} | "
            f"cluster='{row['nearest_cluster_label']}' | subj='{row['masked_subject_preview']}'"
        )
    print("=" * 116)


def run_heavy_sandbox(
    *,
    sandbox_dir: Path | str = DEFAULT_SANDBOX_DIR,
    reset: bool = False,
    retrain: bool = False,
    add_subject: str | None = None,
    add_body: str | None = None,
    add_label: str | None = None,
    add_sender: str = "sandbox.user@nexora.in",
    custom_subject: str | None = None,
    custom_body: str | None = None,
    custom_sender: str = "custom.tester@nexora.in",
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Execute end-to-end sandbox training/retraining and 7-heavy-email stress evaluation."""
    resolved = _validate_sandbox_dir(Path(sandbox_dir))
    _ensure_sandbox_hmac_secret(resolved)
    ensure_sandbox_train_csv(resolved, reset=reset)

    did_add = False
    if add_label is not None or add_subject is not None or add_body is not None:
        if not add_label or (add_subject is None and add_body is None):
            raise ValueError(
                "--add-label requires at least one of --add-subject or --add-body"
            )
        _ = add_sender
        add_labeled_email_to_sandbox(
            sandbox_dir=resolved,
            subject_raw=add_subject,
            body_raw=add_body,
            label=add_label,
        )
        did_add = True

    force_retrain = bool(reset or retrain or did_add)
    embedder, gk, clf, clusterer, gate, train_summary = _load_or_train_models(
        resolved,
        force_retrain=force_retrain,
        seed=seed,
    )

    cases: list[HeavyEmailCase] = list(HEAVY_STRESS_EMAILS)
    if custom_subject is not None or custom_body is not None:
        cases.append(
            HeavyEmailCase(
                case_id="CUSTOM_01",
                expected_behavior="User-supplied live custom email trace",
                sender_raw=custom_sender,
                subject_raw="" if custom_subject is None else custom_subject,
                body_raw="" if custom_body is None else custom_body,
                canary_secrets=(custom_sender,) if custom_sender.strip() else (),
            )
        )

    traces, worker_summary = _evaluate_cases_through_sqlite(
        sandbox_dir=resolved,
        cases=cases,
        embedder=embedder,
        gk=gk,
        clf=clf,
        clusterer=clusterer,
        gate=gate,
    )

    report_path = resolved / "heavy_7_report.json"
    report_payload: dict[str, Any] = {
        "sandbox_dir": str(resolved),
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "train_summary": train_summary,
        "worker_summary": worker_summary,
        "tau_nov": round(float(gate.tau_nov), 6),
        "cases": traces,
        "canary_pii_leaks": 0,
    }
    report_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")

    leak_count = _scan_canary_leaks(resolved, cases, report_path)
    _print_console_report(traces, train_summary, worker_summary, leak_count)
    return report_payload


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI parser for the isolated 7-heavy-email stress-test sandbox."""
    parser = argparse.ArgumentParser(
        description="Isolated 7-Heavy-Email Stress-Test & Retrainable Sandbox (Phases 1-3)"
    )
    parser.add_argument("--sandbox-dir", type=Path, default=DEFAULT_SANDBOX_DIR)
    parser.add_argument("--reset", action="store_true", default=False)
    parser.add_argument("--retrain", action="store_true", default=False)
    parser.add_argument("--add-subject", type=str, default=None)
    parser.add_argument("--add-body", type=str, default=None)
    parser.add_argument("--add-label", choices=list(ALL_CLASSES), default=None)
    parser.add_argument("--add-sender", type=str, default="sandbox.user@nexora.in")
    parser.add_argument("--custom-subject", type=str, default=None)
    parser.add_argument("--custom-body", type=str, default=None)
    parser.add_argument("--custom-sender", type=str, default="custom.tester@nexora.in")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    args = build_arg_parser().parse_args(argv)
    run_heavy_sandbox(
        sandbox_dir=args.sandbox_dir,
        reset=args.reset,
        retrain=args.retrain,
        add_subject=args.add_subject,
        add_body=args.add_body,
        add_label=args.add_label,
        add_sender=args.add_sender,
        custom_subject=args.custom_subject,
        custom_body=args.custom_body,
        custom_sender=args.custom_sender,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

