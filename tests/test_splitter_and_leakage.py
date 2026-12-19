"""End-to-end tests for template-grouped splitting, sealing, and all 6 anti-leakage checks."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import pytest

from config.settings import ALL_CLASSES, IT_DEPARTMENTS
from scripts.check_leakage import main as leakage_cli_main, run_leakage_audit
from scripts.prepare_splits import main as prepare_cli_main


@pytest.fixture(autouse=True)
def _restore_readonly_permissions(tmp_path: Path):
    """Ensure any 0o444 sealed files in tmp_path become writable before pytest teardown."""
    yield
    if tmp_path.exists():
        for path in tmp_path.rglob("*"):
            if path.is_file():
                os.chmod(path, 0o666)


def _distinct_topic_body(dept: str, idx: int, kind: str) -> tuple[str, str]:
    """Generate distinct non-overlapping text across splits/classes to keep cos < 0.85."""
    vocab_bank = {
        "IT_ACCESS": [
            "authenticator hardware fob synchronization failure",
            "active directory kerberos ticket expiration lock",
            "single sign on saml assertion timeout",
            "okta push notification enrollment reset",
            "privileged bastion ssh key revocation",
            "smartcard certificate pin blocked",
            "ldap group membership propagation delay",
            "bitlocker recovery key escrowed lookup",
            "azure conditional access device compliance",
            "oauth refresh token invalid grant",
            "unix sudoers entitlement approval",
            "radius dialin credential rejection",
        ],
        "NETWORK": [
            "border gateway protocol flapping core router",
            "campus wireless access point dhcp exhaustion",
            "dns resolver forwarding recursive timeout",
            "packet loss ethernet switch trunk port",
            "ipsec site tunnel phase two rekeying",
            "proxy pac script autoconfig failure",
            "vlan tagging mismatch conference wing",
            "fiber uplink latency jitter threshold",
            "firewall nat translation table saturation",
            "voip sip trunk rtp audio dropouts",
            "captive portal guest subnet isolation",
            "ipv6 neighbor discovery multicast storm",
        ],
        "APPLICATION": [
            "payroll ledger export unhandled nullpointer",
            "erp procurement workflow approval deadlock",
            "ticketing portal attachment upload timeout",
            "crm customer search indexing stale",
            "tableau dashboard refresh snowflake connector",
            "git ci runner artifact checksum failure",
            "desktop spreadsheet macro crash startup",
            "inventory barcode scanner api 502",
            "hr onboarding form validation freeze",
            "calendar addin outlook ribbon missing",
            "invoice pdf renderer font clipping",
            "warehouse api rate limit exceeded",
        ],
        "NON_IT": [
            "quarterly vendor software invoice remittance",
            "new hire laptop procurement purchase order",
            "annual department budget variance spreadsheet",
            "mandatory ethics compliance training reminder",
            "cafeteria catering schedule townhall",
            "facilities badge parking garage renewal",
            "travel expense reimbursement receipt inquiry",
            "office ergonomics chair delivery notice",
            "marketing brochure print vendor quote",
            "library journal subscription renewal",
            "conference room projector bulb replacement",
            "shipping dock courier parcel pickup",
        ],
    }
    phrases = vocab_bank[dept]
    phrase = phrases[idx % len(phrases)]
    if kind.startswith("val_unseen"):
        subject = f"Emerging val anomaly {dept} #{idx}"
        body = f"Unseen validation subissue affecting quantum telemetry module {dept.lower()} alpha_{idx}."
        return subject, body
    if kind.startswith("test_unseen"):
        subject = f"Emerging test anomaly {dept} #{idx}"
        body = f"Holdout test novel failure signature mainframe subsystem {dept.lower()} omega_{idx}."
        return subject, body
    if kind.startswith("known_tpl"):
        subject = f"Template cluster {dept} variant {idx}"
        body = f"Repeated canonical template pattern {dept.lower()} group_{idx} needing triage."
        return subject, body
    if kind.startswith("skewed_only"):
        subject = f"Skewed distribution ticket {dept} #{idx}"
        body = f"Realistic imbalanced queue arrival {dept.lower()} sample_{idx} for robustness."
        return subject, body

    subject = f"{kind} {dept} case{idx} {phrase}"
    body = f"Public support ticket {kind}_{dept}_{idx} reporting {phrase} on workstation ws_{idx}."
    return subject, body


def _build_fixture_suites(base_dir: Path) -> tuple[Path, Path, Path]:
    """Create Core (80 rows with template groups + unseen tags), Skewed (16), and PII (12) CSVs."""
    core_rows: list[dict] = []
    idx = 1

    for dept in ALL_CLASSES:
        # 14 KNOWN public rows
        for offset in range(14):
            subj, body = _distinct_topic_body(dept, offset, f"known_pub_{idx}")
            core_rows.append(
                {
                    "email_id": f"CORE_{idx:04d}",
                    "sender_raw": f"user{idx}@example.edu",
                    "subject": subj,
                    "body": body,
                    "department": dept,
                    "priority_level": "P4" if dept == "NON_IT" else f"P{(offset % 4) + 1}",
                    "is_multi_issue": 0,
                    "is_hard_negative": 1 if (dept == "NON_IT" and offset < 4) else 0,
                    "source_type": "PUBLIC_ANONYMIZED",
                    "generation_method": "REAL_PUBLIC",
                    "template_id": "",
                    "sub_issue_id": "",
                    "novelty_split_tag": "KNOWN",
                }
            )
            idx += 1

        # 2 KNOWN synthetic rows sharing one template_id per dept (must stay together in 1 split)
        for rep in range(2):
            subj, body = _distinct_topic_body(dept, 9 + rep, f"known_tpl_{dept}_{rep}")
            core_rows.append(
                {
                    "email_id": f"CORE_{idx:04d}",
                    "sender_raw": f"synth{idx}@example.edu",
                    "subject": subj,
                    "body": body,
                    "department": dept,
                    "priority_level": "P4" if dept == "NON_IT" else "P2",
                    "is_multi_issue": 0,
                    "is_hard_negative": 0,
                    "source_type": "SYNTHETIC_CONTROLLED",
                    "generation_method": "TEMPLATE_CONTROLLED",
                    "template_id": f"TPL_KNOWN_{dept}",
                    "sub_issue_id": f"SUB_KNOWN_{dept}",
                    "novelty_split_tag": "KNOWN",
                }
            )
            idx += 1

        if dept in IT_DEPARTMENTS:
            # 2 VAL_UNSEEN synthetic rows (distinct sub_issue_id & template_id)
            for rep in range(2):
                subj, body = _distinct_topic_body(dept, 10 + rep, f"val_unseen_{dept}_{rep}")
                core_rows.append(
                    {
                        "email_id": f"CORE_{idx:04d}",
                        "sender_raw": f"val{idx}@example.edu",
                        "subject": subj,
                        "body": body,
                        "department": dept,
                        "priority_level": "P1",
                        "is_multi_issue": 0,
                        "is_hard_negative": 0,
                        "source_type": "SYNTHETIC_CONTROLLED",
                        "generation_method": "TEMPLATE_CONTROLLED",
                        "template_id": f"TPL_VAL_UNSEEN_{dept}",
                        "sub_issue_id": f"SUB_VAL_UNSEEN_{dept}",
                        "novelty_split_tag": "VAL_UNSEEN",
                    }
                )
                idx += 1

            # 2 TEST_UNSEEN synthetic rows (distinct sub_issue_id & template_id)
            for rep in range(2):
                subj, body = _distinct_topic_body(dept, 11 + rep, f"test_unseen_{dept}_{rep}")
                core_rows.append(
                    {
                        "email_id": f"CORE_{idx:04d}",
                        "sender_raw": f"test{idx}@example.edu",
                        "subject": subj,
                        "body": body,
                        "department": dept,
                        "priority_level": "P3",
                        "is_multi_issue": 0,
                        "is_hard_negative": 0,
                        "source_type": "SYNTHETIC_CONTROLLED",
                        "generation_method": "TEMPLATE_CONTROLLED",
                        "template_id": f"TPL_TEST_UNSEEN_{dept}",
                        "sub_issue_id": f"SUB_TEST_UNSEEN_{dept}",
                        "novelty_split_tag": "TEST_UNSEEN",
                    }
                )
                idx += 1
        else:
            for rep in range(4):
                subj, body = _distinct_topic_body(dept, 20 + rep, f"known_non_it_{rep}")
                core_rows.append(
                    {
                        "email_id": f"CORE_{idx:04d}",
                        "sender_raw": f"nonit{idx}@example.edu",
                        "subject": subj,
                        "body": body,
                        "department": dept,
                        "priority_level": "P4",
                        "is_multi_issue": 0,
                        "is_hard_negative": 1,
                        "source_type": "PUBLIC_ANONYMIZED",
                        "generation_method": "REAL_PUBLIC",
                        "template_id": "",
                        "sub_issue_id": "",
                        "novelty_split_tag": "KNOWN",
                    }
                )
                idx += 1

    # Skewed suite: 16 distinct rows
    skewed_rows: list[dict] = []
    for s_idx, dept in enumerate(ALL_CLASSES * 4):
        is_synth = s_idx < 4
        subj, body = _distinct_topic_body(dept, s_idx, f"skewed_only_{s_idx}")
        skewed_rows.append(
            {
                "email_id": f"SKEW_{s_idx + 1:04d}",
                "sender_raw": f"skew{s_idx}@example.edu",
                "subject": subj,
                "body": body,
                "department": dept,
                "priority_level": "P4" if dept == "NON_IT" else "P2",
                "is_multi_issue": 0,
                "is_hard_negative": 0,
                "source_type": "SYNTHETIC_CONTROLLED" if is_synth else "PUBLIC_ANONYMIZED",
                "generation_method": "TEMPLATE_CONTROLLED" if is_synth else "REAL_PUBLIC",
                "template_id": f"TPL_SKEW_{s_idx}" if is_synth else "",
                "sub_issue_id": f"SUB_SKEW_{s_idx}" if is_synth else "",
                "novelty_split_tag": "KNOWN",
            }
        )

    # PII suite: 12 rows across 2 source_types (6 each >= 2 for stratified split)
    pii_rows: list[dict] = []
    for p_idx in range(12):
        src = "SYNTHETIC_CONTROLLED" if p_idx < 6 else "PUBLIC_ANONYMIZED"
        gen = "HAND_AUTHORED" if p_idx < 6 else "REAL_PUBLIC"
        subj, body = _distinct_topic_body("IT_ACCESS", p_idx, f"pii_eval_{p_idx}")
        email_val = f"pii{p_idx}@example.edu"
        body = f"{body} Contact {email_val} for access."
        pii_rows.append(
            {
                "email_id": f"PII_{p_idx + 1:04d}",
                "sender_raw": email_val,
                "subject": subj,
                "body": body,
                "department": "IT_ACCESS",
                "priority_level": "P2",
                "is_multi_issue": 0,
                "is_hard_negative": 0,
                "source_type": src,
                "generation_method": gen,
                "template_id": f"TPL_PII_{p_idx}" if src == "SYNTHETIC_CONTROLLED" else "",
                "sub_issue_id": f"SUB_PII_{p_idx}" if src == "SYNTHETIC_CONTROLLED" else "",
                "novelty_split_tag": "KNOWN",
                "pii_entities_json": json.dumps([{"type": "EMAIL", "value": email_val}]),
            }
        )

    core_csv = base_dir / "core.csv"
    skewed_csv = base_dir / "skewed.csv"
    pii_csv = base_dir / "pii.csv"
    pd.DataFrame(core_rows).to_csv(core_csv, index=False)
    pd.DataFrame(skewed_rows).to_csv(skewed_csv, index=False)
    pd.DataFrame(pii_rows).to_csv(pii_csv, index=False)
    return core_csv, skewed_csv, pii_csv


def _prepare_clean_env(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    """Run prepare_splits on a clean fixture and return (splits_dir, pii_dir, locked_dir, results_dir)."""
    core_csv, skewed_csv, pii_csv = _build_fixture_suites(tmp_path)
    splits_dir = tmp_path / "splits"
    pii_dir = tmp_path / "pii_eval"
    locked_dir = tmp_path / "locked_test"
    results_dir = tmp_path / "results"

    rc = prepare_cli_main(
        [
            "--core", str(core_csv),
            "--skewed", str(skewed_csv),
            "--pii", str(pii_csv),
            "--splits-dir", str(splits_dir),
            "--pii-eval-dir", str(pii_dir),
            "--locked-dir", str(locked_dir),
            "--results-dir", str(results_dir),
            "--seed", "42",
            "--skip-suite-counts",
            "--lock-readonly",
        ]
    )
    assert rc == 0
    return splits_dir, pii_dir, locked_dir, results_dir


def _edit_locked_csv(path: Path, fn) -> None:
    """Temporarily make a sealed CSV writable, apply mutation fn(df)->df, and re-lock 0o444."""
    os.chmod(path, 0o666)
    df = pd.read_csv(path, dtype=str, keep_default_na=True)
    df = fn(df)
    df.to_csv(path, index=False)
    os.chmod(path, 0o444)


def test_clean_split_and_all_6_leakage_checks_pass(tmp_path: Path) -> None:
    """End-to-end clean split seals locked_test and passes all 6 leakage checks (exit 0)."""
    splits_dir, pii_dir, locked_dir, results_dir = _prepare_clean_env(tmp_path)
    report_path = results_dir / "leakage_audit_report.json"

    train_df = pd.read_csv(splits_dir / "train.csv")
    val_df = pd.read_csv(splits_dir / "val.csv")
    test_bal_df = pd.read_csv(locked_dir / "test_balanced.csv")

    assert set(val_df.loc[val_df["novelty_split_tag"] == "VAL_UNSEEN", "department"]) == set(IT_DEPARTMENTS)
    assert "VAL_UNSEEN" not in set(train_df["novelty_split_tag"])
    assert "VAL_UNSEEN" not in set(test_bal_df["novelty_split_tag"])
    assert "TEST_UNSEEN" not in set(train_df["novelty_split_tag"])
    assert "TEST_UNSEEN" not in set(val_df["novelty_split_tag"])
    assert (locked_dir / "MANIFEST.sha256").exists()
    assert (results_dir / "split_summary.csv").exists()

    rc = leakage_cli_main(
        [
            "--splits-dir", str(splits_dir),
            "--pii-eval-dir", str(pii_dir),
            "--locked-dir", str(locked_dir),
            "--out-report", str(report_path),
        ]
    )
    assert rc == 0
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["status"] == "PASS"
    assert all(check["passed"] for check in report["checks"].values())


def test_check1_catches_email_id_overlap(tmp_path: Path) -> None:
    """Check 1 catches email_id overlap in both train/val and pii_dev/pii_final."""
    splits_dir, pii_dir, locked_dir, results_dir = _prepare_clean_env(tmp_path)

    # Inject train/val overlap
    train_df = pd.read_csv(splits_dir / "train.csv", dtype=str)
    val_df = pd.read_csv(splits_dir / "val.csv", dtype=str)
    val_df.loc[0, "email_id"] = train_df.loc[0, "email_id"]
    val_df.to_csv(splits_dir / "val.csv", index=False)

    # Also inject pii_dev / pii_final overlap
    pii_dev_df = pd.read_csv(pii_dir / "pii_dev_100.csv", dtype=str)
    pii_final_df = pd.read_csv(locked_dir / "pii_final_100.csv", dtype=str)
    pii_dev_df.loc[0, "email_id"] = pii_final_df.loc[0, "email_id"]
    pii_dev_df.to_csv(pii_dir / "pii_dev_100.csv", index=False)

    report_path = results_dir / "leakage_report_c1.json"
    rc = leakage_cli_main(
        [
            "--splits-dir", str(splits_dir),
            "--pii-eval-dir", str(pii_dir),
            "--locked-dir", str(locked_dir),
            "--out-report", str(report_path),
        ]
    )
    assert rc == 1
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["status"] == "FAIL"
    assert report["checks"]["id_disjointness"]["passed"] is False
    assert "train__val" in report["checks"]["id_disjointness"]["overlaps"]
    assert "pii_dev_100__pii_final_100" in report["checks"]["id_disjointness"]["overlaps"]


def test_check2_catches_template_id_leak(tmp_path: Path) -> None:
    """Check 2 catches shared template_id across train and val."""
    splits_dir, pii_dir, locked_dir, results_dir = _prepare_clean_env(tmp_path)

    train_df = pd.read_csv(splits_dir / "train.csv", dtype=str)
    val_df = pd.read_csv(splits_dir / "val.csv", dtype=str)
    train_df.loc[0, "template_id"] = "TPL_LEAKED_SHARED"
    val_df.loc[0, "template_id"] = "TPL_LEAKED_SHARED"
    train_df.to_csv(splits_dir / "train.csv", index=False)
    val_df.to_csv(splits_dir / "val.csv", index=False)

    report = run_leakage_audit(
        splits_dir, pii_dir, locked_dir, results_dir / "leakage_report_c2.json"
    )
    assert report["status"] == "FAIL"
    assert report["checks"]["template_disjointness"]["passed"] is False
    assert "TPL_LEAKED_SHARED" in report["checks"]["template_disjointness"]["overlaps"]["train__val"]


def test_check3_catches_exact_text_hash_leak(tmp_path: Path) -> None:
    """Check 3 catches normalized subject+body text hash overlap across train and val."""
    splits_dir, pii_dir, locked_dir, results_dir = _prepare_clean_env(tmp_path)

    train_df = pd.read_csv(splits_dir / "train.csv", dtype=str)
    val_df = pd.read_csv(splits_dir / "val.csv", dtype=str)
    val_df.loc[0, "subject"] = f"<b>{str(train_df.loc[0, 'subject']).upper()}</b>"
    val_df.loc[0, "body"] = f"  {train_df.loc[0, 'body']}  "
    val_df.to_csv(splits_dir / "val.csv", index=False)

    report = run_leakage_audit(
        splits_dir, pii_dir, locked_dir, results_dir / "leakage_report_c3.json"
    )
    assert report["status"] == "FAIL"
    assert report["checks"]["text_hash_disjointness"]["passed"] is False
    assert "train__val" in report["checks"]["text_hash_disjointness"]["overlaps"]


def test_check4_catches_unseen_sub_issue_overlap(tmp_path: Path) -> None:
    """Check 4 catches VAL_UNSEEN and TEST_UNSEEN sharing a sub_issue_id."""
    splits_dir, pii_dir, locked_dir, results_dir = _prepare_clean_env(tmp_path)

    def _inject_overlap(df: pd.DataFrame) -> pd.DataFrame:
        mask = df["novelty_split_tag"] == "TEST_UNSEEN"
        df.loc[mask, "sub_issue_id"] = "SUB_VAL_UNSEEN_IT_ACCESS"
        return df

    _edit_locked_csv(locked_dir / "test_balanced.csv", _inject_overlap)

    report = run_leakage_audit(
        splits_dir, pii_dir, locked_dir, results_dir / "leakage_report_c4.json"
    )
    assert report["status"] == "FAIL"
    assert report["checks"]["disjoint_unseen_sub_issues"]["passed"] is False
    assert "SUB_VAL_UNSEEN_IT_ACCESS" in report["checks"]["disjoint_unseen_sub_issues"]["val_test_unseen_overlap"]


def test_check5_catches_synthetic_near_copy(tmp_path: Path) -> None:
    """Check 5 catches a SYNTHETIC_CONTROLLED Val row with cos >= 0.85 to Train."""
    splits_dir, pii_dir, locked_dir, results_dir = _prepare_clean_env(tmp_path)

    train_df = pd.read_csv(splits_dir / "train.csv", dtype=str)
    val_df = pd.read_csv(splits_dir / "val.csv", dtype=str)
    synth_indices = val_df.index[val_df["source_type"] == "SYNTHETIC_CONTROLLED"].tolist()
    assert len(synth_indices) > 0
    target_idx = synth_indices[0]

    val_df.loc[target_idx, "subject"] = train_df.loc[0, "subject"]
    val_df.loc[target_idx, "body"] = f"{train_df.loc[0, 'body']} extra"
    val_df.to_csv(splits_dir / "val.csv", index=False)

    report_path = results_dir / "leakage_report_c5.json"
    rc = leakage_cli_main(
        [
            "--splits-dir", str(splits_dir),
            "--pii-eval-dir", str(pii_dir),
            "--locked-dir", str(locked_dir),
            "--out-report", str(report_path),
        ]
    )
    assert rc == 1
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["status"] == "FAIL"
    assert report["checks"]["synthetic_train_similarity_ceiling"]["passed"] is False
    assert len(report["checks"]["synthetic_train_similarity_ceiling"]["violations"]) >= 1


def test_check6_catches_tampered_locked_file(tmp_path: Path) -> None:
    """Check 6 catches a 1-byte modification in sealed test_balanced.csv."""
    splits_dir, pii_dir, locked_dir, results_dir = _prepare_clean_env(tmp_path)

    target_file = locked_dir / "test_balanced.csv"
    os.chmod(target_file, 0o666)
    raw = target_file.read_bytes()
    tampered = raw[:-1] + (b"X" if raw[-1:] != b"X" else b"Y")
    target_file.write_bytes(tampered)
    os.chmod(target_file, 0o444)

    report_path = results_dir / "leakage_report_c6.json"
    rc = leakage_cli_main(
        [
            "--splits-dir", str(splits_dir),
            "--pii-eval-dir", str(pii_dir),
            "--locked-dir", str(locked_dir),
            "--out-report", str(report_path),
        ]
    )
    assert rc == 1
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["status"] == "FAIL"
    assert report["checks"]["locked_manifest_integrity"]["passed"] is False
    assert any(
        m["file"] == "test_balanced.csv" and m["reason"] == "sha256_mismatch"
        for m in report["checks"]["locked_manifest_integrity"]["mismatches"]
    )
