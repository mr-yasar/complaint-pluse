"""Unbroken Phase 1 -> Phase 2 -> Phase 3 Grand E2E verification suite."""

from __future__ import annotations

import ast
import json
import os
import re
import struct
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from config.settings import CANONICAL_COLUMNS, IT_DEPARTMENTS, PROJECT_ROOT
from core.classifier import ITDepartmentClassifier
from core.clustering import SphericalKMeansClusterer
from core.data_validator import validate_canonical_df, validate_pii_entities_column
from core.db import db_session, init_database
from core.dedup import remove_near_duplicates
from core.embedder import EMBEDDING_DIM, EMBEDDING_MODEL_NAME, VECTOR_BLOB_BYTES, MiniLMEmbedder
from core.gatekeeper import GatekeeperModel
from core.guards import safe_read_csv
from core.intake_staging import ingest_batch_file, stage_single_email
from core.intake_worker import process_intake_batch
from core.novelty import NoveltyGate, verify_disjoint_unseen_sub_issues
from core.splitter import stratified_group_split_70_15_15
from experiments.exp_e1_gatekeeper_pii import preprocess_df_for_features, run_e1
from experiments.exp_e2_calibration import run_e2
from experiments.exp_e5_clustering_novelty import run_e5
from scripts.check_leakage import run_leakage_audit
from scripts.compute_kappa import compute_kappa_report
from scripts.export_dual_annotation import export_dual_annotation
from scripts.prepare_splits import prepare_splits

_CANARY_SECRETS: tuple[str, ...] = (
    "canary.grand@nexora.in",
    "GrandPwd#7788!",
    "10.99.44.22",
    "EMP-77889",
    "+91 98765 77889",
)

_IT_SCENARIOS: dict[str, list[tuple[str, str]]] = {
    "IT_ACCESS": [
        ("Okta SSO sign-in error", "User blocked after password rotation and Kerberos ticket expiry."),
        ("MFA push prompt timeout", "Authenticator approval notification expired during domain login."),
        ("Active Directory group unlock", "Workstation credential locked after repeated smartcard attempts."),
        ("RBAC admin role grant", "Identity provider portal rejected SAML assertion claim."),
    ],
    "NETWORK": [
        ("Corporate VPN tunnel drops", "Remote IPSec gateway disconnects every four minutes on Wi-Fi."),
        ("Internal DNS lookup timeout", "Branch subnet fails hostname lookup over VLAN trunk."),
        ("Core switch packet loss", "High jitter and dropped ICMP frames across floor uplink."),
        ("Proxy TLS handshake reset", "Firewall subnet NAT rule drops outbound port 8443 flow."),
    ],
    "APPLICATION": [
        ("ERP billing export crash", "Desktop accounting module throws HTTP 500 stack trace on save."),
        ("CRM customer ledger freeze", "Desktop form hangs with unhandled null pointer exception."),
        ("Inventory CSV parser bug", "Supply chain client fails decimal validation during import."),
        ("SAP report rendering fault", "Payroll PDF export widget crashes after hotfix patch."),
    ],
}

_NON_IT_SCENARIOS: list[tuple[str, str, int]] = [
    ("Ergonomic chair wheel broken", "Requesting facilities carpenter repair in building B.", 0),
    ("Cafeteria meal voucher count", "Submitting weekly lunch catering invoice adjustments.", 0),
    ("Software vendor invoice check", "Finance accounts payable reviewing annual ERP license billing receipt.", 1),
    ("HR laptop procurement budget", "Talent acquisition requesting director cost-center signoff for onboarding.", 1),
]


def _make_row(
    email_id: str,
    sender_raw: str,
    subject: str,
    body: str,
    department: str,
    priority_level: str,
    *,
    is_multi_issue: int = 0,
    is_hard_negative: int = 0,
    source_type: str = "PUBLIC_ANONYMIZED",
    generation_method: str = "REAL_PUBLIC",
    template_id: str = "",
    sub_issue_id: str = "",
    novelty_split_tag: str = "KNOWN",
) -> dict[str, object]:
    return {
        "email_id": email_id,
        "sender_raw": sender_raw,
        "subject": subject,
        "body": body,
        "department": department,
        "priority_level": priority_level,
        "is_multi_issue": is_multi_issue,
        "is_hard_negative": is_hard_negative,
        "source_type": source_type,
        "generation_method": generation_method,
        "template_id": template_id,
        "sub_issue_id": sub_issue_id,
        "novelty_split_tag": novelty_split_tag,
    }


def _build_grand_raw_datasets() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create raw core (with duplicates & blank cells), skewed, and 6-entity PII datasets."""
    core_rows: list[dict[str, object]] = []
    idx = 0
    priorities = ("P1", "P2", "P3", "P4")

    for dept in IT_DEPARTMENTS:
        templates = _IT_SCENARIOS[dept]
        # 16 REAL_PUBLIC KNOWN rows with genuine blank template_id & sub_issue_id
        for k in range(16):
            base_s, base_b = templates[k % len(templates)]
            canary_tail = ""
            if idx == 0:
                canary_tail = " Contact canary.grand@nexora.in; Temporary password is GrandPwd#7788!."
            elif idx == 1:
                canary_tail = " Host 10.99.44.22 logged by EMP-77889 call +91 98765 77889."
            core_rows.append(
                _make_row(
                    f"core_it_{idx:03d}",
                    f"user{idx}@nexora.in",
                    f"{base_s} ticket {idx} code {100 + idx}",
                    f"{base_b}{canary_tail} Diagnostic log token ref_{dept}_{k}.",
                    dept,
                    priorities[k % 4],
                    is_multi_issue=1 if k == 0 else 0,
                    source_type="PUBLIC_ANONYMIZED",
                    generation_method="REAL_PUBLIC",
                    template_id="",
                    sub_issue_id="",
                    novelty_split_tag="KNOWN",
                )
            )
            idx += 1

        # 4 SYNTHETIC_CONTROLLED KNOWN rows with distinct templates & distinct vocabulary
        for s in range(4):
            core_rows.append(
                _make_row(
                    f"core_synth_{idx:03d}",
                    f"synth{idx}@nexora.in",
                    f"Synth_{dept}_{s} distinctive appliance alert {500 + idx}",
                    f"Controlled scenario {dept} module_{s} subsystem_{idx} diagnostic event_{s * 17 + idx}.",
                    dept,
                    priorities[s % 4],
                    source_type="SYNTHETIC_CONTROLLED",
                    generation_method="TEMPLATE_CONTROLLED",
                    template_id=f"TPL_KNOWN_{dept}_{s}",
                    sub_issue_id=f"SUB_KNOWN_{dept}_{s}",
                    novelty_split_tag="KNOWN",
                )
            )
            idx += 1

    # Disjoint VAL_UNSEEN IT rows
    for v_idx, (dept, sub_id, subj, body) in enumerate(
        [
            ("APPLICATION", "UNSEEN_VAL_K8S", "Kubernetes ingress OOM eviction", "Cluster ingress pod killed by memory cgroup limit."),
            ("APPLICATION", "UNSEEN_VAL_K8S", "Helm chart webhook backoff", "Container admission webhook TLS handshake timed out."),
            ("NETWORK", "UNSEEN_VAL_BGP", "BGP ASN route flap alert", "Edge router BGP peering session reset on fiber trunk."),
            ("NETWORK", "UNSEEN_VAL_BGP", "MPLS circuit jitter event", "Backbone WAN MPLS tunnel dropped BGP hold timer."),
        ]
    ):
        core_rows.append(
            _make_row(
                f"core_val_unseen_{v_idx:03d}",
                f"val_u{v_idx}@nexora.in",
                subj,
                body,
                dept,
                "P2",
                source_type="SYNTHETIC_CONTROLLED",
                generation_method="TEMPLATE_CONTROLLED",
                template_id=f"TPL_VAL_UNSEEN_{v_idx}",
                sub_issue_id=sub_id,
                novelty_split_tag="VAL_UNSEEN",
            )
        )

    # Disjoint TEST_UNSEEN IT rows
    for t_idx, (dept, sub_id, subj, body) in enumerate(
        [
            ("IT_ACCESS", "UNSEEN_TEST_FIDO", "FIDO2 biometric key failure", "Hardware security key NFC attestation failed at SSO gate."),
            ("IT_ACCESS", "UNSEEN_TEST_FIDO", "WebAuthn passkey sync error", "Roaming authenticator cryptographic signature rejected."),
            ("NETWORK", "UNSEEN_TEST_MCAST", "IPv6 multicast flood storm", "Distribution switch CPU spiked from rogue ICMPv6 RA packets."),
            ("NETWORK", "UNSEEN_TEST_MCAST", "Rogue router advertisement", "Edge port received unauthorized IPv6 prefix delegation."),
        ]
    ):
        core_rows.append(
            _make_row(
                f"core_test_unseen_{t_idx:03d}",
                f"test_u{t_idx}@nexora.in",
                subj,
                body,
                dept,
                "P2",
                source_type="SYNTHETIC_CONTROLLED",
                generation_method="TEMPLATE_CONTROLLED",
                template_id=f"TPL_TEST_UNSEEN_{t_idx}",
                sub_issue_id=sub_id,
                novelty_split_tag="TEST_UNSEEN",
            )
        )

    # 20 NON_IT rows (blank priority_level + 10 hard negatives)
    for n in range(20):
        subj, body, is_hn = _NON_IT_SCENARIOS[n % len(_NON_IT_SCENARIOS)]
        core_rows.append(
            _make_row(
                f"core_nonit_{n:03d}",
                f"admin{n}@nexora.in",
                f"{subj} batch {n}",
                f"{body} Administrative memo reference #{700 + n}.",
                "NON_IT",
                "",
                is_hard_negative=is_hn,
                source_type="PUBLIC_ANONYMIZED",
                generation_method="REAL_PUBLIC",
                template_id="",
                sub_issue_id="",
                novelty_split_tag="KNOWN",
            )
        )

    # Inject 1 EXACT duplicate and 1 NEAR_DUP (cosine > 0.92) targeting core_it_002
    base_target = core_rows[2]
    core_rows.append(
        _make_row(
            "zz_dup_exact_001",
            "dup1@nexora.in",
            str(base_target["subject"]),
            str(base_target["body"]),
            str(base_target["department"]),
            str(base_target["priority_level"]),
        )
    )
    core_rows.append(
        _make_row(
            "zz_dup_near_002",
            "dup2@nexora.in",
            f"{base_target['subject']}",
            f"{base_target['body']} urgent",
            str(base_target["department"]),
            str(base_target["priority_level"]),
        )
    )

    skewed_rows: list[dict[str, object]] = []
    for k, dept in enumerate(
        ["NON_IT", "NON_IT", "NON_IT", "IT_ACCESS", "NETWORK", "APPLICATION"]
    ):
        is_it = dept != "NON_IT"
        skewed_rows.append(
            _make_row(
                f"skewed_{k:03d}",
                f"skew{k}@nexora.in",
                f"Skewed unique subject_{k}_{dept}",
                f"Distinct skewed scenario omega_{k * 31}_{dept} telemetry observation.",
                dept,
                "P2" if is_it else "",
                is_hard_negative=1 if k == 0 else 0,
                source_type="PUBLIC_ANONYMIZED",
                generation_method="REAL_PUBLIC",
                template_id="",
                sub_issue_id="",
                novelty_split_tag="KNOWN",
            )
        )

    # 12 PII rows covering all 6 canonical types + 1 spaced-digits FN case
    pii_specs = [
        ("Bearer eyJhbGciOiJIUzI1NiJ9.eyJwYXlsb2FkIjoxfQ.GrandSigToken112233", "AUTH_TOKEN"),
        ("Temporary password is SecretPiiPwd#90", "PASSWORD"),
        ("Please write back to alice.pii@nexora.in for update", "EMAIL"),
        ("Server at 192.168.100.44 stopped responding", "IP_ADDR"),
        ("Associate EMP-44551 requested workstation unlock", "EMP_ID"),
        ("Reach helpdesk via +91 98765 11223 today", "PHONE"),
    ]
    pii_rows: list[dict[str, object]] = []
    for p_idx in range(12):
        snippet, ent_type = pii_specs[p_idx % len(pii_specs)]
        ent_val = snippet.split()[-1] if ent_type != "PHONE" else "+91 98765 11223"
        if ent_type == "EMAIL":
            ent_val = "alice.pii@nexora.in"
        elif ent_type == "IP_ADDR":
            ent_val = "192.168.100.44"
        elif ent_type == "EMP_ID":
            ent_val = "EMP-44551"
        elif ent_type == "AUTH_TOKEN":
            ent_val = "eyJhbGciOiJIUzI1NiJ9.eyJwYXlsb2FkIjoxfQ.GrandSigToken112233"

        body = f"Issue telemetry detail #{p_idx}: {snippet}."
        entities = [{"type": ent_type, "value": ent_val}]
        if p_idx == 10:
            obfuscated = "9 8 7 6 5 0 1 2 3 4"
            body += f" Spaced callback digits {obfuscated}."
            entities.append({"type": "PHONE", "value": obfuscated})

        row = _make_row(
            f"pii_{p_idx:03d}",
            f"pii_sender{p_idx}@nexora.in",
            f"PII incident case #{p_idx}",
            body,
            "IT_ACCESS" if p_idx % 2 == 0 else "NETWORK",
            "P2",
            source_type="SYNTHETIC_CONTROLLED",
            generation_method="TEMPLATE_CONTROLLED",
            template_id=f"TPL_PII_{p_idx}",
            sub_issue_id=f"SUB_PII_{p_idx}",
        )
        row["pii_entities_json"] = json.dumps(entities)
        pii_rows.append(row)

    return pd.DataFrame(core_rows), pd.DataFrame(skewed_rows), pd.DataFrame(pii_rows)


def _unlock_readonly_tree(root: Path) -> None:
    if not root.exists():
        return
    for p in root.rglob("*"):
        if p.is_file():
            try:
                os.chmod(p, 0o666)
            except OSError:
                pass


def test_unbroken_phase1_to_phase3_full_pipeline_chain(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Execute Phases 1 -> 2 -> 3 unbroken end-to-end with real CPU MiniLM and SQLite."""
    monkeypatch.setenv("CP_HMAC_SECRET", "0123456789abcdef0123456789abcdef")

    raw_dir = tmp_path / "raw_inputs"
    proc_dir = tmp_path / "processed"
    splits_dir = tmp_path / "splits"
    pii_eval_dir = tmp_path / "pii_eval"
    locked_dir = tmp_path / "locked_test"
    tables_dir = tmp_path / "results_tables"
    figures_dir = tmp_path / "results_figures"
    cache_dir = tmp_path / "emb_cache"
    models_dir = tmp_path / "models"
    db_path = tmp_path / "grand_e2e.db"

    for d in (raw_dir, proc_dir, splits_dir, pii_eval_dir, locked_dir, tables_dir, figures_dir, models_dir):
        d.mkdir(parents=True, exist_ok=True)

    try:
        # Step 1: Curate, Deduplicate & Validate
        raw_core_df, raw_skewed_df, raw_pii_df = _build_grand_raw_datasets()
        clean_core_df, dropped_df = remove_near_duplicates(raw_core_df, threshold=0.92)
        assert len(dropped_df) == 2
        assert set(dropped_df["reason"].tolist()) == {"EXACT", "NEAR_DUP"}

        assert validate_canonical_df(clean_core_df, "core").passed
        assert validate_canonical_df(raw_skewed_df, "skewed").passed
        assert validate_canonical_df(raw_pii_df, "pii").passed
        pii_errs, _ = validate_pii_entities_column(raw_pii_df, "pii")
        assert pii_errs == []

        core_csv = proc_dir / "clean_core.csv"
        skewed_csv = raw_dir / "skewed.csv"
        pii_csv = raw_dir / "pii.csv"
        clean_core_df.to_csv(core_csv, index=False, encoding="utf-8", lineterminator="\n")
        raw_skewed_df.to_csv(skewed_csv, index=False, encoding="utf-8", lineterminator="\n")
        raw_pii_df.to_csv(pii_csv, index=False, encoding="utf-8", lineterminator="\n")

        # Step 2: Export Blind Dual Annotation & Compute Cohen's Kappa
        dual_paths = export_dual_annotation(
            input_path=core_csv,
            out_dir=proc_dir,
            pilot_size=8,
            dept_size=16,
            priority_size=6,
            seed=42,
        )
        dept_blind = pd.read_csv(dual_paths["blind_dept"], dtype={"email_id": str})
        key_df = pd.read_csv(dual_paths["key"], dtype={"email_id": str})
        dept_filled = dept_blind.merge(key_df[["email_id", "department"]], on="email_id", how="left")
        dept_filled["annotator2_department"] = dept_filled["department"]
        dept_filled.loc[0, "annotator2_department"] = (
            "NETWORK" if dept_filled.loc[0, "department"] != "NETWORK" else "APPLICATION"
        )
        dept_filled = dept_filled.drop(columns=["department"])
        ann2_dept_csv = proc_dir / "ann2_dept.csv"
        dept_filled.to_csv(ann2_dept_csv, index=False, encoding="utf-8", lineterminator="\n")

        kappa_summary = compute_kappa_report(
            primary_key_path=dual_paths["key"],
            annotator2_dept_path=ann2_dept_csv,
            out_dir=tables_dir,
        )
        assert kappa_summary["department"]["disagreement_count"] == 1
        assert (tables_dir / "kappa_summary.json").exists()
        assert (tables_dir / "dept_disagreements.csv").exists()

        # Step 3: Template-Grouped Splits + Read-Only Seal + 6-Check Leakage Audit
        exit_prep = prepare_splits(
            core_path=core_csv,
            skewed_path=skewed_csv,
            pii_path=pii_csv,
            splits_dir=splits_dir,
            pii_eval_dir=pii_eval_dir,
            locked_dir=locked_dir,
            results_dir=tables_dir,
            seed=42,
            skip_suite_counts=True,
            lock_readonly=True,
        )
        assert exit_prep == 0

        leakage_report = run_leakage_audit(
            splits_dir=splits_dir,
            pii_eval_dir=pii_eval_dir,
            locked_dir=locked_dir,
            out_report=tables_dir / "leakage_audit_report.json",
        )
        assert leakage_report["status"] == "PASS", leakage_report

        # Step 4: Feed EXACT Phase 1 outputs directly into E1, E2, E5 (real CPU MiniLM)
        e1_res = run_e1(
            split="val",
            splits_dir=splits_dir,
            pii_eval_dir=pii_eval_dir,
            locked_dir=locked_dir,
            out_dir=tables_dir,
            cache_dir=cache_dir,
            seeds=[42, 101],
            skip_minilm=False,
        )
        assert e1_res["metadata"]["skip_minilm"] is False
        assert int(e1_res["fn_catalog"].shape[0]) == 1
        assert e1_res["fn_catalog"].iloc[0]["pattern_shape"] == "d d d d d d d d d d"

        winner_art = models_dir / "e2_winner.joblib"
        e2_meta = run_e2(
            split="val",
            splits_dir=splits_dir,
            locked_dir=locked_dir,
            out_tables_dir=tables_dir,
            out_figures_dir=figures_dir,
            cache_dir=cache_dir,
            seeds=[42, 101],
            cv_folds=3,
            save_winner_artifact=winner_art,
        )
        assert e2_meta["selection_slice"] == "known_it_only"
        assert winner_art.stat().st_size < 200 * 1024
        rel_png = (figures_dir / "e2_reliability_diagram_val.png").read_bytes()
        assert struct.unpack(">II", rel_png[16:24])[0] >= 1500

        clusterer_art = models_dir / "e5_clusterer.joblib"
        novelty_art = models_dir / "e5_novelty.json"
        e5_val = run_e5(
            split="val",
            splits_dir=splits_dir,
            locked_dir=locked_dir,
            out_tables_dir=tables_dir,
            out_figures_dir=figures_dir,
            cache_dir=cache_dir,
            k_values=[3, 6],
            seeds=[42, 101],
            min_cluster_size=3,
            n_init=5,
            n_bootstrap=100,
            save_clusterer_artifact=clusterer_art,
            save_novelty_artifact=novelty_art,
        )
        assert clusterer_art.stat().st_size < 200 * 1024
        for fig_name in ("e5_k_sweep_stability_val.png", "e5_novelty_similarity_hist_val.png"):
            raw_png = (figures_dir / fig_name).read_bytes()
            assert struct.unpack(">II", raw_png[16:24])[0] >= 1500

        # Chain frozen val metadata into locked test evaluation
        e5_test = run_e5(
            split="test",
            allow_locked_test=True,
            splits_dir=splits_dir,
            locked_dir=locked_dir,
            out_tables_dir=tables_dir,
            out_figures_dir=figures_dir,
            cache_dir=cache_dir,
            seeds=[42],
            n_init=5,
            n_bootstrap=100,
            locked_val_metadata=tables_dir / "e5_metadata_val.json",
        )
        assert e5_test["selected_k"] == e5_val["selected_k"]
        assert e5_test["tau_nov"] == e5_val["tau_nov"]
        assert e5_test["tau_source"] == "LOCKED_FROM_VAL_METADATA"

        # Step 5: Live SQLite Lifecycle (Intake + ModelVersion + Clusters + Complaints + Audit Triggers)
        init_database(db_path)
        embedder = MiniLMEmbedder(cache_dir=cache_dir, local_files_only=True)
        train_split_df = safe_read_csv(splits_dir / "train.csv", allow_locked_test=False)
        gk = GatekeeperModel(backend="minilm", seed=42, embedder=embedder).fit(
            preprocess_df_for_features(train_split_df),
            (train_split_df["department"] != "NON_IT").astype(int).tolist(),
        )
        clf = ITDepartmentClassifier.load(winner_art, embedder=embedder)
        clusterer = SphericalKMeansClusterer.load(clusterer_art)
        assert clusterer.centroids_ is not None
        gate = NoveltyGate.load_json(novelty_art, centroids=clusterer.centroids_)

        with db_session(db_path) as conn:
            off_cur = conn.execute(
                """
                INSERT INTO officers (username, password_hash, full_name, role, department)
                VALUES ('officer1', 'pbkdf2_hash_placeholder', 'Audit Officer', 'ADMIN', 'ALL')
                """
            )
            officer_id = int(off_cur.lastrowid)

            mv_cur = conn.execute(
                """
                INSERT INTO model_versions (
                    version_tag, embedding_model, classifier_type, calibrator_type,
                    clustering_k, alpha, beta, gamma,
                    tau_high, tau_margin, tau_multi, tau_conflict, tau_sop, tau_novelty,
                    rule_version, val_macro_f1, val_aurc, val_ece, is_active, approved_by_officer_id
                ) VALUES ('v1_grand_e2e', ?, ?, ?, ?, 0.55, 0.25, 0.20,
                          0.80, 0.15, 0.10, 0.25, 0.55, ?, 'rules_v1_placeholder', ?, 0.04, ?, 1, ?)
                """,
                (
                    EMBEDDING_MODEL_NAME,
                    e2_meta["winner"]["db_classifier_type"],
                    e2_meta["winner"]["db_calibrator_type"],
                    e5_val["selected_k"],
                    e5_val["tau_nov"],
                    e2_meta["winner"]["val_macro_f1_mean"],
                    e2_meta["winner"]["val_ece_mean"],
                    officer_id,
                ),
            )
            mv_id = int(mv_cur.lastrowid)
            clusterer.save_clusters_to_db(conn, mv_id, commit=False)
            _, db_clusters = SphericalKMeansClusterer.load_centroids_from_db(conn, mv_id)
            cid_map = {int(r["cluster_index"]): int(r["cluster_id"]) for r in db_clusters}

            stage_single_email(
                conn,
                "canary.grand@nexora.in",
                "Corporate VPN tunnel drops",
                "Host 10.99.44.22 failed with Temporary password is GrandPwd#7788! for EMP-77889.",
                "MANUAL_UI",
                commit=False,
            )
            stage_single_email(
                conn,
                "canary.grand@nexora.in",
                "Kubernetes ingress pod OOM",
                "Call +91 98765 77889 about pod cgroup eviction.",
                "MANUAL_UI",
                commit=False,
            )
            conn.commit()

            worker_res = process_intake_batch(conn, gatekeeper_fn=gk.predict_one, batch_size=10)
            assert worker_res.ingested == 2

            ingested = conn.execute(
                """
                SELECT e.email_id, q.masked_subject, q.masked_body
                FROM emails_ingested e
                JOIN intake_queue q ON e.queue_id = q.queue_id
                ORDER BY e.email_id ASC
                """
            ).fetchall()
            assert len(ingested) == 2

            vec0 = embedder.encode([f"{ingested[0]['masked_subject']}\n{ingested[0]['masked_body']}"])[0]
            cs0 = clusterer.score_vector(vec0, tau_nov=None)
            p0 = clf.predict_proba_dict(vec0)
            comp_cur = conn.execute(
                """
                INSERT INTO complaints (
                    email_id, masked_subject, masked_body, cluster_id, max_centroid_sim,
                    predicted_dept, routing_status, priority_level, priority_score, priority_breakdown_json
                ) VALUES (?, ?, ?, ?, ?, ?, 'AUTO_ROUTED', 'P2', 0.65, '{}')
                """,
                (
                    int(ingested[0]["email_id"]),
                    str(ingested[0]["masked_subject"]),
                    str(ingested[0]["masked_body"]),
                    cid_map[cs0.cluster_index],
                    float(cs0.max_centroid_sim),
                    max(p0, key=lambda d: p0[d]),
                ),
            )
            comp_id = int(comp_cur.lastrowid)

            vec1 = embedder.encode([f"{ingested[1]['masked_subject']}\n{ingested[1]['masked_body']}"])[0]
            sim1, _ = gate.score_vector(vec1)
            p1 = clf.predict_proba_dict(vec1)
            conn.execute(
                """
                INSERT INTO complaints (
                    email_id, masked_subject, masked_body, cluster_id, max_centroid_sim,
                    predicted_dept, routing_status, priority_level, priority_score, priority_breakdown_json
                ) VALUES (?, ?, ?, NULL, ?, ?, 'EMERGING_CANDIDATE', 'P2', 0.70, '{}')
                """,
                (
                    int(ingested[1]["email_id"]),
                    str(ingested[1]["masked_subject"]),
                    str(ingested[1]["masked_body"]),
                    float(sim1),
                    max(p1, key=lambda d: p1[d]),
                ),
            )

            log_cur = conn.execute(
                """
                INSERT INTO audit_logs (complaint_id, officer_id, action_type, old_value, new_value, reason)
                VALUES (?, ?, 'ROUTED', NULL, 'AUTO_ROUTED', 'Grand E2E audit verification')
                """,
                (comp_id, officer_id),
            )
            log_id = int(log_cur.lastrowid)

            import sqlite3 as _sqlite3

            with pytest.raises(_sqlite3.IntegrityError, match="append-only"):
                conn.execute("UPDATE audit_logs SET reason = 'tamper' WHERE log_id = ?", (log_id,))
            with pytest.raises(_sqlite3.IntegrityError, match="append-only"):
                conn.execute("DELETE FROM audit_logs WHERE log_id = ?", (log_id,))

        # Grand Zero-PII Scan across DB + WAL/SHM + ALL E1/E2/E5 artifacts
        sqlite_bytes = b"".join(
            p.read_bytes() for p in db_path.parent.glob(f"{db_path.name}*") if p.is_file()
        )
        for secret in _CANARY_SECRETS:
            assert secret.encode("utf-8") not in sqlite_bytes
            assert secret.lower().encode("utf-8") not in sqlite_bytes.lower()

        for ext in ("*.csv", "*.json", "*.md"):
            for out_file in tables_dir.glob(ext):
                txt = out_file.read_text(encoding="utf-8")
                for secret in _CANARY_SECRETS:
                    assert secret not in txt, f"{out_file.name} leaked {secret}"
    finally:
        _unlock_readonly_tree(locked_dir)


def test_pandas_nan_blank_cells_never_become_literal_nan_strings(tmp_path: Path) -> None:
    """Real empty CSV cells (,,) survive Phases 1-3 without turning into 'nan' strings."""
    core_df, skewed_df, pii_df = _build_grand_raw_datasets()
    clean_df, _ = remove_near_duplicates(core_df)
    raw_csv = tmp_path / "blank_cells.csv"
    clean_df.to_csv(raw_csv, index=False, encoding="utf-8", lineterminator="\n")

    # Verify raw CSV truly writes blank cells (trailing commas / consecutive commas)
    raw_text = raw_csv.read_text(encoding="utf-8")
    assert ",," in raw_text

    reloaded = safe_read_csv(
        raw_csv,
        allow_locked_test=False,
        dtype={"email_id": str, "template_id": str, "sub_issue_id": str, "priority_level": str},
        keep_default_na=True,
    )
    assert validate_canonical_df(reloaded, "nan_check").passed

    train_df, val_df, test_df = stratified_group_split_70_15_15(reloaded, seed=42)
    disjoint = verify_disjoint_unseen_sub_issues(train_df, val_df, test_df)
    assert "nan" not in disjoint["train_sub_issues"]
    assert "nan" not in disjoint["val_unseen_sub_issues"]
    assert "nan" not in disjoint["test_unseen_sub_issues"]

    splits_dir = tmp_path / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(splits_dir / "train.csv", index=False, encoding="utf-8", lineterminator="\n")
    val_df.to_csv(splits_dir / "val.csv", index=False, encoding="utf-8", lineterminator="\n")

    e2_meta = run_e2(
        split="val",
        splits_dir=splits_dir,
        out_tables_dir=tmp_path / "tables",
        out_figures_dir=tmp_path / "figs",
        cache_dir=tmp_path / "cache",
        seeds=[42],
        cv_folds=3,
    )
    e5_meta = run_e5(
        split="val",
        splits_dir=splits_dir,
        out_tables_dir=tmp_path / "tables",
        out_figures_dir=tmp_path / "figs",
        cache_dir=tmp_path / "cache",
        k_values=[3],
        seeds=[42],
        min_cluster_size=2,
        n_init=5,
        n_bootstrap=50,
    )
    assert e2_meta["n_eval_it_unseen"] == 4
    assert e5_meta["n_eval_it_unseen"] == 4
    assert "nan" not in e5_meta["disjoint_sub_issues"]["train_sub_issues"]


def test_100_percent_offline_viva_mode_minilm_loads_without_internet(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MiniLMEmbedder(local_files_only=True) encodes CPU vectors with HF_HUB_OFFLINE=1."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")

    embedder = MiniLMEmbedder(local_files_only=True)
    vecs = embedder.encode(
        [
            "Okta MFA prompt rejected during workstation SSO sign-in.",
            "Corporate VPN tunnel disconnects every 5 minutes on Wi-Fi.",
        ]
    )
    assert vecs.shape == (2, EMBEDDING_DIM)
    assert vecs.dtype == np.float32
    norms = np.linalg.norm(vecs, axis=1)
    assert bool(np.allclose(norms, 1.0, atol=1e-5))


def test_cross_phase_reproducibility_two_runs_identical(tmp_path: Path) -> None:
    """Two independent E2 + E5 runs with identical seed produce bit-identical metrics."""
    core_df, _, _ = _build_grand_raw_datasets()
    clean_df, _ = remove_near_duplicates(core_df)
    train_df, val_df, _ = stratified_group_split_70_15_15(clean_df, seed=42)

    splits_dir = tmp_path / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(splits_dir / "train.csv", index=False, encoding="utf-8", lineterminator="\n")
    val_df.to_csv(splits_dir / "val.csv", index=False, encoding="utf-8", lineterminator="\n")

    run_a_tables = tmp_path / "run_a_tables"
    run_b_tables = tmp_path / "run_b_tables"
    cache_dir = tmp_path / "cache"

    e2_a = run_e2(
        split="val",
        splits_dir=splits_dir,
        out_tables_dir=run_a_tables,
        out_figures_dir=tmp_path / "run_a_figs",
        cache_dir=cache_dir,
        seeds=[42],
        cv_folds=3,
    )
    e2_b = run_e2(
        split="val",
        splits_dir=splits_dir,
        out_tables_dir=run_b_tables,
        out_figures_dir=tmp_path / "run_b_figs",
        cache_dir=cache_dir,
        seeds=[42],
        cv_folds=3,
    )
    assert e2_a["winner"]["model_type"] == e2_b["winner"]["model_type"]
    assert abs(e2_a["winner"]["val_ece_mean"] - e2_b["winner"]["val_ece_mean"]) < 1e-12
    assert abs(e2_a["winner"]["val_brier_mean"] - e2_b["winner"]["val_brier_mean"]) < 1e-12

    e5_a = run_e5(
        split="val",
        splits_dir=splits_dir,
        out_tables_dir=run_a_tables,
        out_figures_dir=tmp_path / "run_a_figs",
        cache_dir=cache_dir,
        k_values=[3, 6],
        seeds=[42],
        min_cluster_size=3,
        n_init=5,
        n_bootstrap=100,
    )
    e5_b = run_e5(
        split="val",
        splits_dir=splits_dir,
        out_tables_dir=run_b_tables,
        out_figures_dir=tmp_path / "run_b_figs",
        cache_dir=cache_dir,
        k_values=[3, 6],
        seeds=[42],
        min_cluster_size=3,
        n_init=5,
        n_bootstrap=100,
    )
    assert e5_a["selected_k"] == e5_b["selected_k"]
    assert abs(e5_a["tau_nov"] - e5_b["tau_nov"]) < 1e-12
    assert abs(e5_a["novelty_eval"]["novelty_f1"] - e5_b["novelty_eval"]["novelty_f1"]) < 1e-12


def test_all_locked_test_firewalls_unified_across_phases_1_to_3(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Locked test guard blocks unauthorized access across Phases 1, 2, and 3 without mutating files."""
    monkeypatch.setenv("CP_HMAC_SECRET", "0123456789abcdef0123456789abcdef")

    locked_dir = tmp_path / "locked_test"
    locked_dir.mkdir(parents=True, exist_ok=True)
    locked_file = locked_dir / "test_balanced.csv"
    locked_file.write_text("email_id,subject,body,department\n1,VPN down,Drops,NETWORK\n", encoding="utf-8")

    with pytest.raises(PermissionError):
        safe_read_csv(locked_file, allow_locked_test=False, locked_dir=locked_dir)

    db_path = tmp_path / "firewall.db"
    init_database(db_path)
    with db_session(db_path) as conn:
        with pytest.raises(PermissionError):
            ingest_batch_file(locked_file, conn, allow_locked_test=False, locked_dir=locked_dir)
    assert locked_file.exists()

    with pytest.raises(PermissionError):
        run_e1(split="test", allow_locked_test=False, locked_dir=locked_dir)
    with pytest.raises(PermissionError):
        run_e2(split="test", allow_locked_test=False, locked_dir=locked_dir)
    with pytest.raises(PermissionError):
        run_e5(split="test", allow_locked_test=False, locked_dir=locked_dir, locked_k=6, locked_tau_nov=0.45)


def test_requirements_txt_covers_all_third_party_imports_in_repo() -> None:
    """Every third-party import across production Python files must be declared in requirements.txt."""
    import sys

    req_lines = (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    declared_pkgs = {
        re.split(r"[<>=!~\[]", line.strip())[0].lower().replace("_", "-")
        for line in req_lines
        if line.strip() and not line.strip().startswith("#")
    }

    import_to_pkg = {
        "dotenv": "python-dotenv",
        "sklearn": "scikit-learn",
        "sentence_transformers": "sentence-transformers",
    }

    stdlib = getattr(sys, "stdlib_module_names", set())
    local_pkgs = {"core", "config", "scripts", "experiments", "api"}
    missing: list[str] = []

    for subdir in ("core", "config", "scripts", "experiments"):
        for py_file in (PROJECT_ROOT / subdir).glob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                tops: list[str] = []
                if isinstance(node, ast.Import):
                    tops.extend(alias.name.split(".")[0] for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                    tops.append(node.module.split(".")[0])

                for top in tops:
                    if top in stdlib or top in local_pkgs:
                        continue
                    pkg_name = import_to_pkg.get(top, top).lower().replace("_", "-")
                    if pkg_name not in declared_pkgs:
                        missing.append(f"{py_file.name}: {top} -> {pkg_name}")

    assert not missing, f"Undeclared third-party dependencies in requirements.txt: {missing}"
