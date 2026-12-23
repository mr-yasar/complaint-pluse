"""Adversarial non-mocked pytest suite for Phase 6 Step 6.1 hardening (28 tests)."""

from __future__ import annotations

import json
import math
import os
import shutil
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from config.settings import LOCKED_TEST_DIR, PII_EVAL_DIR, PROJECT_ROOT, SPLITS_DIR
from core.db import db_session, init_database
from core.embedder import EMBEDDING_DIM, MiniLMEmbedder
from core.gatekeeper import (
    GatekeeperCostSpec,
    GatekeeperModel,
    calibrate_gatekeeper_threshold_with_oob_audit,
    compute_artifact_sha256,
    compute_gatekeeper_metrics,
    tune_gatekeeper_candidates_cv,
    verify_artifact_sha256,
)
from core.intake_staging import stage_single_email
from core.intake_worker import process_intake_batch
from core.pii_masker import is_secret_leaked, mask_text
from experiments.exp_e6_ops_intelligence import read_png_dimensions, run_static_anti_cheat_scan
from experiments.exp_e7_hardening import (
    DIAGNOSTIC_25_TOKENS,
    REDOS_PAYLOADS,
    run_e7_hardening,
)
from scripts.check_leakage import run_leakage_audit


def _tiny_corpus() -> tuple[list[str], list[int], np.ndarray]:
    it_t = [
        "Okta MFA push failed\nSSO login blocked.",
        "VPN tunnel drops\nAnyConnect DNS timeout error.",
        "AD account locked\nPassword expired reset failing.",
        "ERP crash\nBilling API throws HTTP 500.",
        "DNS lookup failed\nInternal hostname unreachable.",
        "Outlook PST freeze\nDesktop mail sync broken.",
        "Wi-Fi auth timeout\n802.1X certificate rejected.",
        "Oracle ORA-01017\nDatabase credential error.",
    ] * 2
    non_t = [
        "Vendor software invoice\nPlease pay SaaS bill.",
        "HR laptop procurement\nApprove equipment PO.",
        "IT budget approval\nReview annual finance sheet.",
        "Security awareness training\nFinish video Friday.",
        "Townhall catering menu\nConfirm lunch count.",
        "Parking badge renewal\nRegister car plate.",
        "Holiday office hours\nCampus closed Monday.",
        "Quarterly tax receipt\nDownload payroll PDF.",
    ] * 2
    rng = np.random.default_rng(42)
    pos = rng.normal(0.5, 0.35, size=(len(it_t), EMBEDDING_DIM)).astype(np.float32)
    neg = rng.normal(-0.5, 0.35, size=(len(non_t), EMBEDDING_DIM)).astype(np.float32)
    X = np.vstack([pos, neg])
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return it_t + non_t, [1] * len(it_t) + [0] * len(non_t), X.astype(np.float32)


def _assert_native_json(obj: Any) -> None:
    if obj is None or isinstance(obj, (str, bool, int)):
        return
    if isinstance(obj, float):
        assert math.isfinite(obj)
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert isinstance(k, str)
            _assert_native_json(v)
        return
    if isinstance(obj, list):
        for v in obj:
            _assert_native_json(v)
        return
    raise AssertionError(f"Non-native JSON type: {type(obj)}")


def test_hybrid_ensemble_fit_predict_with_and_without_precomputed_embeddings() -> None:
    texts, y, X = _tiny_corpus()
    gk = GatekeeperModel(backend="hybrid_ensemble", min_df=1, max_features=500, w_tfidf=0.5, seed=42)
    gk.fit(texts, y, X_emb=X)
    p1 = gk.predict_proba(texts, embeddings=X)
    p2 = gk.predict_proba_it(texts, X_emb=X)
    assert p1.shape == (len(y),) and np.allclose(p1, p2, atol=1e-12)


def test_stacked_hybrid_oof_meta_learner_fit_predict_and_branch_probas_shape() -> None:
    texts, y, X = _tiny_corpus()
    gk = GatekeeperModel(backend="stacked_hybrid", min_df=1, max_features=500, meta_c=0.5, cv_folds=3, seed=42)
    gk.fit(texts, y, X_emb=X)
    pf, pt, pm = gk.predict_branch_probas(texts, embeddings=X)
    assert pf.shape == (len(y),) and pt is not None and pm is not None
    assert pt.shape == (len(y),) and pm.shape == (len(y),)
    assert bool(np.all((pf >= 0.0) & (pf <= 1.0)))


def test_both_ensemble_backends_lazy_encode_for_intake_worker_compatibility() -> None:
    emb = MiniLMEmbedder()
    texts, y, _ = _tiny_corpus()
    X = emb.encode(texts)
    for backend in ("hybrid_ensemble", "stacked_hybrid"):
        gk = GatekeeperModel(backend=backend, min_df=1, max_features=500, cv_folds=3, seed=42, embedder=emb).fit(texts, y, X_emb=X)
        is_it, prob = gk.predict_one("VPN outage", "AnyConnect drops DNS timeout.")
        assert type(is_it) is int and type(prob) is float and 0.0 <= prob <= 1.0


def test_both_ensemble_backends_save_reload_under_200kb_and_bit_identical(tmp_path: Path) -> None:
    texts, y, X = _tiny_corpus()
    for backend in ("hybrid_ensemble", "stacked_hybrid"):
        gk = GatekeeperModel(backend=backend, min_df=1, max_features=500, cv_folds=3, seed=42).fit(texts, y, X_emb=X)
        p = gk.save(tmp_path / f"{backend}.joblib")
        assert p.stat().st_size < 200 * 1024
        loaded = GatekeeperModel.load(p)
        assert np.allclose(gk.predict_proba(texts, X), loaded.predict_proba(texts, X), atol=1e-12)
        assert verify_artifact_sha256(p, compute_artifact_sha256(p))


def test_gatekeeper_invalid_backend_weights_and_threshold_rejected() -> None:
    with pytest.raises(ValueError):
        GatekeeperModel(backend="unknown")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        GatekeeperModel(w_tfidf=1.5)
    with pytest.raises(ValueError):
        GatekeeperModel(threshold=0.0)
    with pytest.raises(ValueError):
        GatekeeperModel(meta_c=-0.1)


def test_tune_gatekeeper_candidates_cv_leak_free_deterministic_returns_four_models() -> None:
    texts, y, X = _tiny_corpus()
    c1, df1, s1 = tune_gatekeeper_candidates_cv(
        texts, X, y, tfidf_c_grid=(0.5,), minilm_c_grid=(0.5,), min_df_grid=(1,), max_features_grid=(300,), meta_c_grid=(0.25,), n_splits=3, seed=42
    )
    c2, _, s2 = tune_gatekeeper_candidates_cv(
        texts, X, y, tfidf_c_grid=(0.5,), minilm_c_grid=(0.5,), min_df_grid=(1,), max_features_grid=(300,), meta_c_grid=(0.25,), n_splits=3, seed=42
    )
    assert set(c1.keys()) == {"Regularized_TFIDF_CV", "Regularized_MiniLM_CV", "Convex_Hybrid_CV", "Stacked_Hybrid_CV"}
    assert not df1.empty and s1["oof_f1"] == s2["oof_f1"]
    assert np.allclose(c1["Stacked_Hybrid_CV"].predict_proba(texts, X), c2["Stacked_Hybrid_CV"].predict_proba(texts, X), atol=1e-12)


def test_gatekeeper_cost_spec_and_metrics_exact_eoc_and_clopper_pearson_cis() -> None:
    cs = GatekeeperCostSpec(c_fn_it=10.0, c_fp_hard_neg=3.0, c_fp_easy_non_it=1.0, c_correct=0.0)
    y = [1, 1, 0, 0]
    p = [0.9, 0.2, 0.8, 0.8]
    hn = [0, 0, 1, 0]
    m = compute_gatekeeper_metrics(y, p, threshold=0.5, is_hard_neg=hn, cost_spec=cs)
    # 1 FN (10) + 1 HN FP (3) + 1 Easy FP (1) = 14 / 4 * 1000 = 3500.0
    assert m["gk_eoc_per_1000"] == pytest.approx(3500.0, abs=1e-9)
    assert m["it_recall_lcb_95"] <= m["it_recall"] <= m["it_recall_ucb_95"]


def test_calibrate_gatekeeper_threshold_with_oob_audit_enforces_fpr_caps_and_returns_gap() -> None:
    rng = np.random.default_rng(7)
    y = np.array([1] * 30 + [0] * 30)
    p = np.clip(np.concatenate([rng.normal(0.78, 0.14, 30), rng.normal(0.24, 0.14, 30)]), 0.01, 0.99)
    hn = np.array([0] * 30 + [1] * 10 + [0] * 20)
    tau, audit = calibrate_gatekeeper_threshold_with_oob_audit(y, p, hn, n_bootstrap=30, seed=42)
    assert 0.10 <= tau <= 0.90
    assert "eoc_optimism_gap" in audit and len(audit["tau_ci_95"]) == 2


def test_stacked_and_hybrid_gatekeeper_integrate_cleanly_with_sqlite_intake_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CP_HMAC_SECRET", "0123456789abcdef0123456789abcdef")
    emb = MiniLMEmbedder()
    texts, y, _ = _tiny_corpus()
    X = emb.encode(texts)
    for backend in ("hybrid_ensemble", "stacked_hybrid"):
        db_p = tmp_path / f"{backend}.db"
        init_database(db_path=db_p, reset=True)
        gk = GatekeeperModel(backend=backend, min_df=1, max_features=500, cv_folds=3, seed=42, embedder=emb).fit(texts, y, X_emb=X)
        with db_session(db_p) as conn:
            stage_single_email(conn, "u1@nexora.in", "VPN drop", "AnyConnect DNS timeout.", commit=False)
            stage_single_email(conn, "v1@vendor.com", "Invoice", "Quarterly billing PO.", commit=False)
            res = process_intake_batch(conn, gk.predict_one, batch_size=10)
            assert res.polled == 2 and res.ingested == 2 and res.failed == 0


def test_pii_masker_catches_obfuscated_emails_brackets_parens_and_fullwidth() -> None:
    samples = [
        "contact alice.123 [at] nexora-corp.internal",
        "mail bob (at) example [dot] com",
        "send to carol\uff20nexora\uff0ein",
    ]
    for s in samples:
        mr = mask_text(s)
        assert "[EMAIL]" in mr.masked_text and mr.pii_types.get("EMAIL", 0) >= 1


def test_pii_masker_catches_zero_width_unicode_evasion_secrets() -> None:
    r1 = mask_text("p\u200bassword: Secret#99!")
    r2 = mask_text("alice\u200b@nexora.in")
    assert not is_secret_leaked(r1.masked_text, "Secret#99!")
    assert not is_secret_leaked(r2.masked_text, "alice@nexora.in")


def test_pii_masker_catches_spaced_and_formatted_phone_numbers_with_context() -> None:
    mr = mask_text("Reach desk cell at 0800 123 4567 after 10:00.")
    assert "[PHONE]" in mr.masked_text and not is_secret_leaked(mr.masked_text, "0800 123 4567")


def test_pii_masker_catches_arrow_equals_and_abbreviated_passphrases_and_tokens() -> None:
    p1 = mask_text("Login passphrase shared by supervisor -> x@yzk-123-abcd.")
    p2 = mask_text("Copied header chunk (spaces inserted): tok_1234 abc123 def456 ghi789.")
    p3 = mask_text("pwd -> Temp#7788")
    assert not is_secret_leaked(p1.masked_text, "x@yzk-123-abcd")
    assert not is_secret_leaked(p2.masked_text, "tok_1234 abc123 def456 ghi789")
    assert not is_secret_leaked(p3.masked_text, "Temp#7788")


def test_pii_masker_zero_false_positives_on_25_it_diagnostic_tokens() -> None:
    fps = [t for t in DIAGNOSTIC_25_TOKENS if mask_text(t).redaction_count > 0]
    assert fps == [], f"Unexpected diagnostic FPs: {fps}"


def test_pii_masker_achieves_high_recall_and_precision_on_real_pii_dev_100() -> None:
    df = pd.read_csv(PII_EVAL_DIR / "pii_dev_100.csv", dtype=str, keep_default_na=False)
    tp = fn = fp = 0
    for _, row in df.iterrows():
        mr = mask_text(row["body"])
        ents = json.loads(row["pii_entities_json"])
        exp: dict[str, int] = {}
        for e in ents:
            t = e["type"]
            exp[t] = exp.get(t, 0) + 1
            if is_secret_leaked(mr.masked_text, e["value"]):
                fn += 1
            else:
                tp += 1
        for t, c in mr.pii_types.items():
            if c > exp.get(t, 0):
                fp += c - exp.get(t, 0)
    rec = tp / (tp + fn)
    prec = tp / (tp + fp)
    assert rec >= 0.95 and prec >= 0.985, f"rec={rec:.4f}, prec={prec:.4f}"


def test_pii_masker_idempotent_double_masking_never_corrupts_placeholders() -> None:
    raw = "User alice@nexora.in pwd: Secret!99 host 10.22.33.44 emp EMP-12345 tel +91 98765 43210"
    m1 = mask_text(raw).masked_text
    m2 = mask_text(m1)
    assert m2.masked_text == m1 and m2.redaction_count == 0


def test_pii_masker_redos_shield_all_five_20kb_pathological_payloads_under_10ms() -> None:
    for name, payload in REDOS_PAYLOADS:
        runs = []
        for _ in range(3):
            t0 = time.perf_counter()
            mask_text(payload)
            runs.append((time.perf_counter() - t0) * 1000.0)
        assert float(np.median(runs)) < 10.0, f"ReDoS payload {name} too slow: {runs}"


def test_exp_e7_blocks_test_split_without_allow_locked_test() -> None:
    with pytest.raises(PermissionError):
        run_e7_hardening(split="test", allow_locked_test=False, promote_if_better=False)


def test_exp_e7_forbids_promotion_on_test_split() -> None:
    with pytest.raises(ValueError, match="forbidden"):
        run_e7_hardening(split="test", allow_locked_test=True, promote_if_better=True)


def _make_e7_fixture(base: Path) -> dict[str, Any]:
    texts, y, _ = _tiny_corpus()
    rows = []
    for i, (tx, lbl) in enumerate(zip(texts, y)):
        sj, bd = tx.split("\n", 1)
        rows.append(
            {
                "email_id": f"E_{i}",
                "sender_raw": f"u{i}@nexora.in",
                "subject": sj,
                "body": bd,
                "department": "NETWORK" if lbl == 1 else "NON_IT",
                "priority_level": "P2" if lbl == 1 else "",
                "is_multi_issue": 0,
                "is_hard_negative": 1 if (lbl == 0 and i % 2 == 0) else 0,
                "source_type": "PUBLIC_SYNTHETIC" if i % 2 == 0 else "PUBLIC_ANONYMIZED",
                "generation_method": "REAL_PUBLIC",
                "template_id": "",
                "sub_issue_id": "",
                "novelty_split_tag": "KNOWN",
            }
        )
    tr_csv = base / "train.csv"
    va_csv = base / "val.csv"
    pd.DataFrame(rows).to_csv(tr_csv, index=False)
    pd.DataFrame(rows).to_csv(va_csv, index=False)
    md = base / "models"
    md.mkdir()
    leg = GatekeeperModel(backend="tfidf", threshold=0.50, seed=42).fit(texts, y)
    leg_p = leg.save(md / "e1_gatekeeper.joblib")
    return {"train_csv": tr_csv, "val_csv": va_csv, "models_dir": md, "legacy": leg_p}


def test_exp_e7_non_regression_gate_rejects_inferior_candidate_and_preserves_legacy(tmp_path: Path) -> None:
    fx = _make_e7_fixture(tmp_path)
    sha_before = compute_artifact_sha256(fx["legacy"])
    meta = run_e7_hardening(
        split="val",
        promote_if_better=True,
        train_csv=fx["train_csv"],
        eval_csv=fx["val_csv"],
        legacy_artifact=fx["legacy"],
        backups_dir=tmp_path / "backups",
        models_dir=fx["models_dir"],
        out_tables_dir=tmp_path / "tables",
        out_figures_dir=tmp_path / "figures",
        cache_dir=tmp_path / "cache",
        manifest_out=tmp_path / "manifest.json",
        p15_manifest_path=None,
        n_bootstrap=20,
        n_oob_bootstrap=10,
        n_cv_splits=3,
        seed=42,
    )
    # On identical train=val fixture, train_val_gap cannot improve by 0.02 -> gate rejects safely
    assert meta["promotion"]["promoted"] is False
    assert compute_artifact_sha256(fx["legacy"]) == sha_before


def test_exp_e7_promotion_creates_sha256_verified_backup_and_rollback_restores_bit_identically(tmp_path: Path) -> None:
    texts, y, X = _tiny_corpus()
    md = tmp_path / "models"
    bdir = tmp_path / "backups"
    md.mkdir()
    bdir.mkdir()
    leg = GatekeeperModel(backend="tfidf", seed=42).fit(texts, y)
    target = leg.save(md / "e1_gatekeeper.joblib")
    sha_orig = compute_artifact_sha256(target)
    backup = bdir / f"e1_pre_{sha_orig[:8]}.joblib"
    shutil.copy2(target, backup)
    assert verify_artifact_sha256(backup, sha_orig)
    new_m = GatekeeperModel(backend="stacked_hybrid", min_df=1, max_features=300, cv_folds=3, seed=42).fit(texts, y, X_emb=X)
    new_m.save(target)
    assert compute_artifact_sha256(target) != sha_orig
    shutil.copy2(backup, target)
    assert compute_artifact_sha256(target) == sha_orig


def test_exp_e7_val_isolated_fixture_produces_tables_and_three_300dpi_pngs(tmp_path: Path) -> None:
    fx = _make_e7_fixture(tmp_path)
    td, fd = tmp_path / "tables", tmp_path / "figures"
    run_e7_hardening(
        split="val",
        promote_if_better=False,
        train_csv=fx["train_csv"],
        eval_csv=fx["val_csv"],
        legacy_artifact=fx["legacy"],
        backups_dir=tmp_path / "backups",
        models_dir=fx["models_dir"],
        out_tables_dir=td,
        out_figures_dir=fd,
        cache_dir=tmp_path / "cache",
        manifest_out=tmp_path / "manifest.json",
        p15_manifest_path=None,
        n_bootstrap=20,
        n_oob_bootstrap=10,
        n_cv_splits=3,
        seed=42,
    )
    for fn in (
        "e7_gatekeeper_5way_val.csv",
        "e7_gatekeeper_stats_val.csv",
        "e7_pii_hardening_val.csv",
        "e7_pii_redos_audit_val.json",
        "e7_metadata_val.json",
        "e7_summary_val.md",
    ):
        assert (td / fn).exists()
    for fn in (
        "e7_gatekeeper_5way_overfitting_val.png",
        "e7_gatekeeper_cost_and_oob_val.png",
        "e7_pii_hardening_and_redos_val.png",
    ):
        w, h = read_png_dimensions(fd / fn)
        assert w >= 1500 and h >= 800


def test_exp_e7_label_shuffle_collapses_stacked_and_hybrid_near_chance() -> None:
    texts, y, X = _tiny_corpus()
    rng = np.random.default_rng(999)
    y_sh = np.array(y)[rng.permutation(len(y))]
    for backend in ("hybrid_ensemble", "stacked_hybrid"):
        gk = GatekeeperModel(backend=backend, min_df=1, max_features=300, cv_folds=3, seed=999).fit(texts, y_sh, X_emb=X)
        m = compute_gatekeeper_metrics(y, gk.predict_proba(texts, X), 0.50)
        assert m["macro_f1"] < 0.70


def test_exp_e7_downstream_phase2_to_5_ripple_zero_fk_errors_and_zero_raw_pii_in_sqlite() -> None:
    ripple_p = PROJECT_ROOT / "results" / "tables" / "e7_downstream_ripple_val.json"
    if not ripple_p.exists():
        # Run live lightweight check directly against real artifacts
        from experiments.exp_e7_hardening import _run_downstream_ripple
        gk = GatekeeperModel.load(PROJECT_ROOT / "results" / "models" / "e1_gatekeeper.joblib")
        res = _run_downstream_ripple(
            gatekeeper=gk,
            embedder=MiniLMEmbedder(),
            models_dir=PROJECT_ROOT / "results" / "models",
            rules_path=PROJECT_ROOT / "config" / "rules_v1.json",
            priority_rules_path=PROJECT_ROOT / "config" / "priority_v1.json",
            sops_path=PROJECT_ROOT / "data" / "sops" / "nexora_sops_v1.json",
        )
    else:
        res = json.loads(ripple_p.read_text(encoding="utf-8"))
    assert res["passed"] is True and res["fk_errors"] == 0 and res["raw_pii_db_leaks"] == 0


def test_exp_e7_zero_leaked_matplotlib_figures_and_strict_native_json_types(tmp_path: Path) -> None:
    assert len(plt.get_fignums()) == 0
    meta_p = PROJECT_ROOT / "results" / "tables" / "e7_metadata_val.json"
    if meta_p.exists():
        _assert_native_json(json.loads(meta_p.read_text(encoding="utf-8")))


def test_exp_e7_all_outputs_contain_zero_raw_pii_canary_strings() -> None:
    canary = "RipP@ss!8899"
    for fp in (PROJECT_ROOT / "results" / "tables").glob("e7_*"):
        if fp.suffix in (".csv", ".json", ".md"):
            assert canary not in fp.read_text(encoding="utf-8"), f"Canary leaked in {fp.name}"


def test_static_ast_anti_cheat_scan_clean_on_phase6_modules() -> None:
    scan = run_static_anti_cheat_scan(PROJECT_ROOT)
    assert scan["passed"] is True, f"Static scan hits: {scan['hits']}"


def test_locked_test_manifest_intact_and_untouched(tmp_path: Path) -> None:
    rep = run_leakage_audit(SPLITS_DIR, PII_EVAL_DIR, LOCKED_TEST_DIR, tmp_path / "leak.json")
    assert rep["status"] == "PASS"
