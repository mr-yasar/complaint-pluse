"""Adversarial unit and integration tests for dual-backend GatekeeperModel."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pytest

from core.db import db_session, init_database
from core.embedder import EMBEDDING_DIM, MiniLMEmbedder
from core.gatekeeper import ARTIFACT_SCHEMA_VERSION, GatekeeperModel
from core.intake_staging import stage_single_email
from core.intake_worker import process_intake_batch


def _sample_training_corpus() -> tuple[list[str], list[int]]:
    """Build realistic IT vs NON_IT (including IT-adjacent hard negatives) fixture."""
    it_texts = [
        "Okta MFA push failed\nCannot sign into SSO portal after phone reset.",
        "VPN tunnel drops\nCorporate VPN disconnects every 5 minutes on Wi-Fi.",
        "Active Directory account locked\nPassword expired and reset portal throws 500.",
        "ERP payroll export crash\nApplication throws HTTP 500.12 unhandled exception.",
        "DNS lookup timeout\nInternal hostnames fail to resolve on campus subnet.",
        "Outlook add-in freeze\nCalendar plugin crashes desktop application on startup.",
    ]
    non_it_texts = [
        "Vendor software invoice PO-8821\nPlease process quarterly SaaS billing remittance.",
        "HR laptop procurement request\nApprove purchase order for new hire onboarding equipment.",
        "IT budget approval sheet\nFinance review of annual infrastructure allocation.",
        "Mandatory security awareness training\nComplete compliance video course by Friday.",
        "Townhall catering menu\nConfirm vegetarian meal count for office gathering.",
        "Parking garage badge renewal\nSubmit vehicle registration for basement access.",
    ]
    return it_texts + non_it_texts, [1] * len(it_texts) + [0] * len(non_it_texts)


def test_tfidf_fit_predict_save_load_bit_identical(tmp_path: Path) -> None:
    """TF-IDF gatekeeper save/load reproduces probabilities within 1e-12 and exact classes."""
    texts, labels = _sample_training_corpus()
    gk = GatekeeperModel(backend="tfidf", seed=42).fit(texts, labels)

    probes = [
        "VPN refuses connection\nDNS timeout on corporate gateway.",
        "Vendor software invoice\nPlease sign purchase order PO-991.",
    ]
    probs_before = gk.predict_proba_it(probes)
    preds_before = gk.predict(probes)
    assert preds_before.tolist() == [1, 0]

    artifact = gk.save(tmp_path / "gk_tfidf.joblib")
    loaded = GatekeeperModel.load(artifact)

    probs_after = loaded.predict_proba_it(probes)
    preds_after = loaded.predict(probes)
    assert np.allclose(probs_before, probs_after, atol=1e-12)
    assert np.array_equal(preds_before, preds_after)


def test_tfidf_gatekeeper_plugs_directly_into_intake_worker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GatekeeperModel.predict_one plugs seamlessly into process_intake_batch."""
    monkeypatch.setenv("CP_HMAC_SECRET", "0123456789abcdef0123456789abcdef")
    db_path = tmp_path / "gk_worker.db"
    init_database(db_path=db_path, reset=True)

    texts, labels = _sample_training_corpus()
    gk = GatekeeperModel(backend="tfidf", seed=42).fit(texts, labels)

    with db_session(db_path) as conn:
        stage_single_email(conn, "u1@nexora.in", "Okta MFA lock", "SSO token rejected.", commit=False)
        stage_single_email(conn, "u2@nexora.in", "VPN drops", "Corporate VPN loses DNS.", commit=False)
        stage_single_email(conn, "u3@nexora.in", "ERP crash", "Payroll throws HTTP 500.", commit=False)
        stage_single_email(conn, "u4@nexora.in", "Vendor invoice", "Quarterly SaaS billing PO.", commit=False)
        stage_single_email(conn, "u5@nexora.in", "Catering menu", "Lunch count for Friday.", commit=False)

    with db_session(db_path) as conn:
        res = process_intake_batch(conn, gatekeeper_fn=gk.predict_one, batch_size=20)
        assert res.polled == 5
        assert res.ingested == 5
        assert res.failed == 0

        rows = conn.execute(
            "SELECT is_it, gatekeeper_prob FROM emails_ingested ORDER BY email_id;"
        ).fetchall()
        assert len(rows) == 5
        for row in rows:
            assert row["is_it"] in (0, 1)
            assert 0.0 <= float(row["gatekeeper_prob"]) <= 1.0


def test_minilm_precomputed_embeddings_fit_save_load_tiny_artifact(tmp_path: Path) -> None:
    """MiniLM gatekeeper fits on precomputed (40, 384) float32 embeddings and stays < 200 KB."""
    rng = np.random.default_rng(42)
    pos = rng.normal(loc=0.5, scale=0.3, size=(20, EMBEDDING_DIM)).astype(np.float32)
    neg = rng.normal(loc=-0.5, scale=0.3, size=(20, EMBEDDING_DIM)).astype(np.float32)
    X = np.vstack([pos, neg])
    X = (X / np.linalg.norm(X, axis=1, keepdims=True)).astype(np.float32)
    y = [1] * 20 + [0] * 20

    gk = GatekeeperModel(backend="minilm", seed=42).fit(texts=None, y_is_it=y, X_emb=X)
    probs_before = gk.predict_proba_it(X_emb=X)

    artifact = gk.save(tmp_path / "gk_minilm.joblib")
    assert artifact.stat().st_size < 200 * 1024

    loaded = GatekeeperModel.load(artifact)
    probs_after = loaded.predict_proba_it(X_emb=X)
    assert np.allclose(probs_before, probs_after, atol=1e-12)
    assert loaded.metadata["schema_version"] == ARTIFACT_SCHEMA_VERSION


def test_minilm_load_rejects_mismatched_embedder_model_name(tmp_path: Path) -> None:
    """Tampered embedding_model_name in artifact metadata raises ValueError on load."""
    rng = np.random.default_rng(7)
    X = rng.normal(size=(10, EMBEDDING_DIM)).astype(np.float32)
    X = (X / np.linalg.norm(X, axis=1, keepdims=True)).astype(np.float32)
    y = [1] * 5 + [0] * 5

    gk = GatekeeperModel(backend="minilm", seed=42).fit(texts=None, y_is_it=y, X_emb=X)
    artifact = gk.save(tmp_path / "gk_tamper.joblib")

    payload = joblib.load(artifact)
    payload["metadata"]["embedding_model_name"] = "BAAI/bge-small-en-v1.5"
    joblib.dump(payload, artifact)

    with pytest.raises(ValueError, match="Embedding model mismatch"):
        GatekeeperModel.load(artifact, embedder=MiniLMEmbedder())


def test_unfitted_predict_and_save_raise_runtime_error(tmp_path: Path) -> None:
    """Calling predict_proba_it, predict, predict_one, or save before fit raises RuntimeError."""
    gk = GatekeeperModel(backend="tfidf")
    with pytest.raises(RuntimeError, match="not fitted"):
        gk.predict_proba_it(["hello"])
    with pytest.raises(RuntimeError, match="not fitted"):
        gk.predict(["hello"])
    with pytest.raises(RuntimeError, match="not fitted"):
        gk.predict_one("sub", "body")
    with pytest.raises(RuntimeError, match="unfitted"):
        gk.save(tmp_path / "unfitted.joblib")


def test_invalid_backend_threshold_and_single_class_raise_value_error() -> None:
    """Invalid backend, threshold, C, or single-class y_is_it fail fast with ValueError."""
    with pytest.raises(ValueError, match="Unsupported backend"):
        GatekeeperModel(backend="invalid_backend")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="threshold"):
        GatekeeperModel(threshold=1.0)

    with pytest.raises(ValueError, match="C must be"):
        GatekeeperModel(C=0.0)

    gk = GatekeeperModel(backend="tfidf")
    with pytest.raises(ValueError, match="both classes 0 and 1"):
        gk.fit(["a", "b"], [1, 1])


def test_deterministic_across_repeated_fits_with_same_seed() -> None:
    """Two fits with the same seed produce identical predictions and probabilities."""
    texts, labels = _sample_training_corpus()
    gk1 = GatekeeperModel(backend="tfidf", seed=101).fit(texts, labels)
    gk2 = GatekeeperModel(backend="tfidf", seed=101).fit(texts, labels)

    probes = ["VPN gateway drops", "Catering lunch menu", "Password reset HTTP 500"]
    assert np.allclose(gk1.predict_proba_it(probes), gk2.predict_proba_it(probes), atol=1e-12)


def test_predict_one_returns_native_python_int_and_float() -> None:
    """predict_one strictly returns Python int in {0, 1} and float in [0.0, 1.0]."""
    texts, labels = _sample_training_corpus()
    gk = GatekeeperModel(backend="tfidf", seed=42).fit(texts, labels)

    is_it, prob = gk.predict_one("Okta SSO error", "MFA authenticator times out")
    assert type(is_it) is int
    assert type(prob) is float
    assert is_it in (0, 1)
    assert 0.0 <= prob <= 1.0


def test_empty_inputs_and_length_mismatch_handled_cleanly() -> None:
    """Empty predict returns shape (0,) float64; mismatched fit lengths raise ValueError."""
    texts, labels = _sample_training_corpus()
    gk = GatekeeperModel(backend="tfidf", seed=42).fit(texts, labels)
    assert gk.predict_proba_it([]).shape == (0,)
    assert gk.predict([]).shape == (0,)

    with pytest.raises(ValueError, match="length mismatch"):
        GatekeeperModel(backend="tfidf").fit(["only one"], [1, 0])

    with pytest.raises(ValueError, match="Either X_emb or texts"):
        GatekeeperModel(backend="minilm").fit(None, [1, 0], X_emb=None)


def test_load_rejects_bad_schema_version(tmp_path: Path) -> None:
    """Loading an artifact with incompatible schema_version raises ValueError."""
    texts, labels = _sample_training_corpus()
    gk = GatekeeperModel(backend="tfidf", seed=42).fit(texts, labels)
    artifact = gk.save(tmp_path / "bad_ver.joblib")

    payload = joblib.load(artifact)
    payload["metadata"]["schema_version"] = "gatekeeper_v999"
    joblib.dump(payload, artifact)

    with pytest.raises(ValueError, match="Incompatible gatekeeper schema_version"):
        GatekeeperModel.load(artifact)
