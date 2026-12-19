"""Adversarial unit and real MiniLM runtime tests for core/classifier.py."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pytest
from sklearn.metrics import accuracy_score

from core.calibration import CLASS_NAMES, validate_proba_matrix
from core.classifier import (
    ARTIFACT_SCHEMA_VERSION,
    MODEL_DB_METADATA,
    SUPPORTED_CLASSIFIERS,
    ITDepartmentClassifier,
    softmax_stable,
)
from core.embedder import EMBEDDING_DIM, MiniLMEmbedder


def _make_separable_3class_embeddings(
    n_per_class: int = 30,
    seed: int = 42,
) -> tuple[np.ndarray, list[str]]:
    """Build deterministic separable 384-D unit-normalized embeddings for 3 IT classes."""
    rng = np.random.default_rng(seed)
    centers = np.zeros((3, EMBEDDING_DIM), dtype=np.float32)
    centers[0, 0:40] = 1.0
    centers[1, 100:140] = 1.0
    centers[2, 200:240] = 1.0

    chunks: list[np.ndarray] = []
    labels: list[str] = []
    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        noise = rng.normal(loc=0.0, scale=0.18, size=(n_per_class, EMBEDDING_DIM)).astype(np.float32)
        pts = centers[cls_idx] + noise
        pts = (pts / np.linalg.norm(pts, axis=1, keepdims=True)).astype(np.float32)
        chunks.append(pts)
        labels.extend([cls_name] * n_per_class)

    return np.vstack(chunks), labels


def test_all_three_models_fit_predict_high_accuracy_and_valid_proba() -> None:
    """All 3 models achieve >= 0.90 accuracy and produce valid (N, 3) probabilities."""
    X_train, y_train = _make_separable_3class_embeddings(n_per_class=30, seed=42)
    X_val, y_val = _make_separable_3class_embeddings(n_per_class=10, seed=99)

    for model_type in SUPPORTED_CLASSIFIERS:
        clf = ITDepartmentClassifier(model_type=model_type, seed=42).fit(X_train, y_train)
        probs = clf.predict_proba(X_val)
        preds = clf.predict(X_val)

        validate_proba_matrix(probs, len(y_val), 3)
        acc = accuracy_score(y_val, preds)
        assert acc >= 0.90


def test_save_load_bit_identical_and_tiny_artifact_size_all_three(tmp_path: Path) -> None:
    """Save/load across all 3 models yields < 1e-12 diff, < 200 KB file, and exact DB metadata."""
    X_train, y_train = _make_separable_3class_embeddings(n_per_class=20, seed=42)
    X_test, _ = _make_separable_3class_embeddings(n_per_class=5, seed=123)

    for model_type in SUPPORTED_CLASSIFIERS:
        clf = ITDepartmentClassifier(model_type=model_type, seed=42).fit(X_train, y_train)
        probs_before = clf.predict_proba(X_test)

        artifact = clf.save(tmp_path / f"{model_type}.joblib")
        assert artifact.stat().st_size < 200 * 1024

        loaded = ITDepartmentClassifier.load(artifact)
        probs_after = loaded.predict_proba(X_test)
        assert float(np.max(np.abs(probs_before - probs_after))) < 1e-12
        assert loaded.metadata["schema_version"] == ARTIFACT_SCHEMA_VERSION
        assert loaded.metadata["classifier_type"] == MODEL_DB_METADATA[model_type]["classifier_type"]
        assert loaded.metadata["calibrator_type"] == MODEL_DB_METADATA[model_type]["calibrator_type"]
        assert loaded.metadata["is_production_eligible"] == MODEL_DB_METADATA[model_type]["is_production_eligible"]


def test_platt_svm_bit_deterministic_across_repeated_fits() -> None:
    """Two Platt-calibrated SVM fits with identical seed=42 match within 1e-12."""
    X, y = _make_separable_3class_embeddings(n_per_class=20, seed=42)
    clf1 = ITDepartmentClassifier(model_type="linear_svm_platt", seed=42).fit(X, y)
    clf2 = ITDepartmentClassifier(model_type="linear_svm_platt", seed=42).fit(X, y)
    assert float(np.max(np.abs(clf1.predict_proba(X) - clf2.predict_proba(X)))) < 1e-12


def test_predict_proba_dict_phase4_contract_1d_and_2d() -> None:
    """predict_proba_dict accepts (384,) and (1, 384) float32/float64 and rejects bad shapes."""
    X, y = _make_separable_3class_embeddings(n_per_class=15, seed=42)
    clf = ITDepartmentClassifier(model_type="linear_svm_platt", seed=42).fit(X, y)

    vec_1d_f32 = X[0]
    vec_1d_f64 = X[0].astype(np.float64)
    vec_2d_f64 = X[0:1].astype(np.float64)

    for v in (vec_1d_f32, vec_1d_f64, vec_2d_f64):
        out = clf.predict_proba_dict(v)
        assert set(out.keys()) == {"IT_ACCESS", "NETWORK", "APPLICATION"}
        assert all(type(val) is float for val in out.values())
        assert abs(sum(out.values()) - 1.0) < 1e-6

    with pytest.raises(ValueError):
        clf.predict_proba_dict(X[0:2])
    with pytest.raises(ValueError):
        clf.predict_proba_dict(np.ones(128, dtype=np.float32))


def test_real_minilm_predict_email_proba_dict_runtime_wiring(tmp_path: Path) -> None:
    """Real MiniLM Platt SVM fit -> save -> reload -> predict_email_proba_dict predicts NETWORK."""
    emails = [
        # IT_ACCESS (6)
        ("Okta MFA push rejected", "My authenticator push is not arriving during SSO login."),
        ("Active Directory account locked", "Locked out of AD account after password expiry."),
        ("SSO SAML login error", "Unable to sign in with corporate single sign-on credentials."),
        ("VPN MFA token denied", "RADIUS rejected my MFA one-time passcode on login."),
        ("Password reset portal failure", "Cannot reset expired domain password on self-service page."),
        ("GitHub SSH key access revoked", "Permission denied publickey when authenticating to bastion."),
        # NETWORK (6)
        ("Corporate VPN drops every 5 min", "Cisco AnyConnect VPN tunnel disconnects on home Wi-Fi."),
        ("Campus DNS resolution timeout", "Internal hostnames fail DNS lookup on floor 3 subnet."),
        ("High packet loss on branch LAN", "Ethernet switch port drops packets and spikes ping latency."),
        ("Wi-Fi DHCP lease exhausted", "Wireless clients cannot obtain IP address in building B."),
        ("Firewall routing blocked", "Outbound TCP traffic to staging subnet times out on gateway."),
        ("Proxy autoconfig PAC error", "Corporate proxy drops HTTPS connections across branch office."),
        # APPLICATION (6)
        ("ERP payroll export HTTP 500", "Clicking export ledger throws unhandled HTTP 500.12 error."),
        ("Outlook calendar add-in crash", "Desktop Outlook freezes when opening the scheduling plugin."),
        ("CRM search indexing stale", "Customer lookup inside Salesforce returns 502 gateway error."),
        ("Tableau dashboard refresh error", "Snowflake connector crashes during scheduled report refresh."),
        ("PDF invoice renderer bug", "Billing web app clips line items when generating PDF output."),
        ("HR onboarding form freeze", "Submitting employee form hangs with JavaScript console error."),
    ]
    labels = ["IT_ACCESS"] * 6 + ["NETWORK"] * 6 + ["APPLICATION"] * 6

    emb1 = MiniLMEmbedder(cache_dir=tmp_path / "cache")
    X_emb = emb1.encode_emails([s for s, _ in emails], [b for _, b in emails], cache_tag="step33")

    clf = ITDepartmentClassifier(model_type="linear_svm_platt", cv_folds=3, seed=42, embedder=emb1)
    clf.fit(X_emb, labels)
    artifact = clf.save(tmp_path / "it_platt.joblib")

    emb2 = MiniLMEmbedder(cache_dir=tmp_path / "cache")
    loaded = ITDepartmentClassifier.load(artifact, embedder=emb2)
    p_dict = loaded.predict_email_proba_dict(
        "VPN tunnel drops",
        "Cisco AnyConnect disconnects every 5 min due to DNS drop.",
    )
    assert set(p_dict.keys()) == {"IT_ACCESS", "NETWORK", "APPLICATION"}
    assert abs(sum(p_dict.values()) - 1.0) < 1e-6
    assert max(p_dict, key=p_dict.get) == "NETWORK"  # type: ignore[arg-type]


def test_rejects_non_it_labels_and_missing_department() -> None:
    """NON_IT label or missing any of the 3 IT departments raises ValueError."""
    X, y = _make_separable_3class_embeddings(n_per_class=10, seed=42)
    clf = ITDepartmentClassifier(model_type="l2_lr", seed=42)

    bad_y = list(y)
    bad_y[0] = "NON_IT"
    with pytest.raises(ValueError, match="NON_IT"):
        clf.fit(X, bad_y)

    # Missing APPLICATION (only 2 classes)
    mask_2 = [lbl != "APPLICATION" for lbl in y]
    with pytest.raises(ValueError, match="All 3 IT departments"):
        clf.fit(X[mask_2], [lbl for lbl in y if lbl != "APPLICATION"])


def test_rejects_non_unit_embeddings_wrong_dim_and_nans() -> None:
    """Non-unit norm, wrong embedding dim, and NaN entries raise ValueError."""
    X, y = _make_separable_3class_embeddings(n_per_class=10, seed=42)
    clf = ITDepartmentClassifier(model_type="l2_lr", seed=42).fit(X, y)

    with pytest.raises(ValueError):
        clf.fit(X * 2.0, y)
    with pytest.raises(ValueError):
        clf.fit(np.ones((len(y), 128), dtype=np.float32), y)

    bad_nan = X.copy()
    bad_nan[0, 0] = np.nan
    with pytest.raises(ValueError):
        clf.predict_proba(bad_nan)


def test_platt_rejects_insufficient_samples_for_cv_folds() -> None:
    """Fewer samples per class than cv_folds raises ValueError for linear_svm_platt."""
    X, y = _make_separable_3class_embeddings(n_per_class=3, seed=42)
    clf = ITDepartmentClassifier(model_type="linear_svm_platt", cv_folds=5, seed=42)
    with pytest.raises(ValueError, match="Platt CV requires >= 5"):
        clf.fit(X, y)


def test_unfitted_predict_predict_proba_dict_and_save_raise_runtime_error(tmp_path: Path) -> None:
    """Calling prediction or save methods before fit raises RuntimeError."""
    clf = ITDepartmentClassifier()
    unit_vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    unit_vec[0] = 1.0

    with pytest.raises(RuntimeError):
        clf.predict_proba(unit_vec.reshape(1, -1))
    with pytest.raises(RuntimeError):
        clf.predict(unit_vec.reshape(1, -1))
    with pytest.raises(RuntimeError):
        clf.predict_proba_dict(unit_vec)
    with pytest.raises(RuntimeError):
        clf.predict_email_proba_dict("Sub", "Body")
    with pytest.raises(RuntimeError):
        clf.save(tmp_path / "unfitted.joblib")


def test_load_rejects_tampered_schema_version_or_embedding_model_name(tmp_path: Path) -> None:
    """Tampered schema_version or embedding_model_name raises ValueError on load."""
    X, y = _make_separable_3class_embeddings(n_per_class=10, seed=42)
    clf = ITDepartmentClassifier(model_type="l2_lr", seed=42).fit(X, y)
    path = clf.save(tmp_path / "clean.joblib")

    payload = joblib.load(path)
    bad_schema = dict(payload)
    bad_schema["metadata"] = {**payload["metadata"], "schema_version": "bad_v99"}
    bad_schema_path = tmp_path / "bad_schema.joblib"
    joblib.dump(bad_schema, bad_schema_path)
    with pytest.raises(ValueError, match="schema_version"):
        ITDepartmentClassifier.load(bad_schema_path)

    bad_emb = dict(payload)
    bad_emb["metadata"] = {**payload["metadata"], "embedding_model_name": "wrong-model"}
    bad_emb_path = tmp_path / "bad_emb.joblib"
    joblib.dump(bad_emb, bad_emb_path)
    with pytest.raises(ValueError, match="Embedding model mismatch"):
        ITDepartmentClassifier.load(bad_emb_path)


def test_invalid_init_args_raise_value_error() -> None:
    """Bad model_type, C <= 0, and cv_folds < 2 raise ValueError."""
    with pytest.raises(ValueError, match="Unsupported model_type"):
        ITDepartmentClassifier(model_type="random_forest")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="C must be"):
        ITDepartmentClassifier(C=-1.0)
    with pytest.raises(ValueError, match="cv_folds"):
        ITDepartmentClassifier(cv_folds=1)


def test_softmax_stable_extreme_logits_no_overflow() -> None:
    """Extreme logits [1e5, 1e5 - 1, -1e5] yield finite probabilities summing to 1.0."""
    logits = np.array([[1e5, 1e5 - 1.0, -1e5]], dtype=np.float64)
    probs = softmax_stable(logits)
    assert bool(np.all(np.isfinite(probs)))
    assert abs(float(np.sum(probs[0])) - 1.0) < 1e-12
    assert probs[0, 0] > probs[0, 1] > probs[0, 2]
