"""3-department IT classifier (L2 LR, uncalibrated LinearSVM, Platt-calibrated LinearSVM)."""

from __future__ import annotations

import math
import numbers
import os
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC

from core.calibration import CLASS_NAMES, encode_it_labels, validate_proba_matrix
from core.embedder import (
    EMBEDDING_DIM,
    EMBEDDING_MODEL_NAME,
    MiniLMEmbedder,
    format_email_for_embedding,
    validate_unit_embeddings,
)
from core.seeds import DEFAULT_SEED, set_global_seed

SUPPORTED_CLASSIFIERS: tuple[str, ...] = ("l2_lr", "linear_svm_uncal", "linear_svm_platt")
CALIBRATED_PRODUCTION_ELIGIBLE: tuple[str, ...] = ("l2_lr", "linear_svm_platt")
ARTIFACT_SCHEMA_VERSION: str = "it_classifier_v1"

MODEL_DB_METADATA: dict[str, dict[str, str | bool]] = {
    "l2_lr": {
        "display_name": "L2 Logistic Regression",
        "classifier_type": "L2_LR",
        "calibrator_type": "NONE_NATIVE_LOGISTIC",
        "is_production_eligible": True,
    },
    "linear_svm_uncal": {
        "display_name": "Uncalibrated Linear SVM",
        "classifier_type": "LINEAR_SVM",
        "calibrator_type": "UNCALIBRATED_SOFTMAX_BASELINE",
        "is_production_eligible": False,
    },
    "linear_svm_platt": {
        "display_name": "Platt-Calibrated Linear SVM",
        "classifier_type": "LINEAR_SVM",
        "calibrator_type": "PLATT_SIGMOID_CV5",
        "is_production_eligible": True,
    },
}


def softmax_stable(logits: np.ndarray) -> np.ndarray:
    """Compute numerically stable row-wise softmax over 2D (N, C) finite logits."""
    try:
        arr = np.asarray(logits, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"logits cannot be converted to float64 matrix: {exc}") from exc

    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 2:
        raise ValueError(f"Expected 2D logits with N >= 1 and C >= 2, got shape {arr.shape}")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("logits matrix contains NaN or Inf")

    shifted = arr - np.max(arr, axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    row_sums = np.sum(exp_vals, axis=1, keepdims=True)
    return (exp_vals / row_sums).astype(np.float64)


class ITDepartmentClassifier:
    """3-class IT department classifier producing calibrated P(d) dicts for Phase 4."""

    def __init__(
        self,
        model_type: Literal["l2_lr", "linear_svm_uncal", "linear_svm_platt"] = "linear_svm_platt",
        C: float = 1.0,
        cv_folds: int = 5,
        seed: int = DEFAULT_SEED,
        embedder: MiniLMEmbedder | None = None,
    ) -> None:
        if model_type not in SUPPORTED_CLASSIFIERS:
            raise ValueError(
                f"Unsupported model_type '{model_type}'; expected {SUPPORTED_CLASSIFIERS}"
            )
        if (
            isinstance(C, bool)
            or not isinstance(C, numbers.Real)
            or not math.isfinite(float(C))
            or float(C) <= 0.0
        ):
            raise ValueError(f"C must be finite and > 0.0, got {C!r}")
        if (
            isinstance(cv_folds, bool)
            or not isinstance(cv_folds, numbers.Integral)
            or int(cv_folds) < 2
        ):
            raise ValueError(f"cv_folds must be an integer >= 2, got {cv_folds!r}")
        if embedder is not None and embedder.model_name != EMBEDDING_MODEL_NAME:
            raise ValueError(
                f"Embedder model '{embedder.model_name}' != required '{EMBEDDING_MODEL_NAME}'"
            )

        self.model_type: Literal["l2_lr", "linear_svm_uncal", "linear_svm_platt"] = model_type
        self.C: float = float(C)
        self.cv_folds: int = int(cv_folds)
        self.seed: int = int(seed)
        self.embedder: MiniLMEmbedder | None = embedder
        self.estimator: Any = None
        self.is_fitted: bool = False
        self.metadata: dict[str, Any] = {}

    def fit(self, X_emb: np.ndarray, y_labels: Sequence[str]) -> ITDepartmentClassifier:
        """Fit classifier strictly on 3-class IT unit embeddings."""
        set_global_seed(self.seed)
        y_idx = encode_it_labels(y_labels)
        X = validate_unit_embeddings(np.asarray(X_emb), len(y_idx))

        class_counts = {CLASS_NAMES[c]: int(np.sum(y_idx == c)) for c in range(len(CLASS_NAMES))}
        if any(cnt == 0 for cnt in class_counts.values()):
            raise ValueError(
                f"All 3 IT departments must be present in training data, got {class_counts}"
            )
        if self.model_type == "linear_svm_platt" and min(class_counts.values()) < self.cv_folds:
            raise ValueError(
                f"Platt CV requires >= {self.cv_folds} samples per class, got {class_counts}"
            )

        if self.model_type == "l2_lr":
            estimator: Any = LogisticRegression(
                C=self.C,
                max_iter=1000,
                solver="lbfgs",
                random_state=self.seed,
            )
        elif self.model_type == "linear_svm_uncal":
            estimator = LinearSVC(
                C=self.C,
                dual="auto",
                max_iter=3000,
                random_state=self.seed,
            )
        else:
            base_svm = LinearSVC(
                C=self.C,
                dual="auto",
                max_iter=3000,
                random_state=self.seed,
            )
            cv = StratifiedKFold(
                n_splits=self.cv_folds,
                shuffle=True,
                random_state=self.seed,
            )
            estimator = CalibratedClassifierCV(
                estimator=base_svm,
                method="sigmoid",
                cv=cv,
            )

        estimator.fit(X, y_idx)
        self.estimator = estimator

        db_meta = MODEL_DB_METADATA[self.model_type]
        self.metadata = {
            "schema_version": ARTIFACT_SCHEMA_VERSION,
            "model_type": self.model_type,
            "display_name": db_meta["display_name"],
            "classifier_type": db_meta["classifier_type"],
            "calibrator_type": db_meta["calibrator_type"],
            "is_production_eligible": db_meta["is_production_eligible"],
            "C": self.C,
            "cv_folds": self.cv_folds,
            "seed": self.seed,
            "embedding_model_name": EMBEDDING_MODEL_NAME,
            "embedding_dim": EMBEDDING_DIM,
            "class_names": list(CLASS_NAMES),
            "n_train": int(len(y_idx)),
            "class_counts": class_counts,
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        self.is_fitted = True
        return self

    def _align_columns_to_canonical(
        self,
        raw_matrix: np.ndarray,
        estimator_classes: np.ndarray,
    ) -> np.ndarray:
        """Align raw estimator columns onto canonical [0, 1, 2] CLASS_NAMES order."""
        arr = np.asarray(raw_matrix, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != len(CLASS_NAMES):
            raise ValueError(
                f"Expected raw score matrix with {len(CLASS_NAMES)} columns, got {arr.shape}"
            )
        classes_list = [int(c) for c in estimator_classes]
        if set(classes_list) != {0, 1, 2}:
            raise ValueError(f"Unexpected estimator classes {classes_list}; expected {{0, 1, 2}}")

        aligned = np.empty_like(arr, dtype=np.float64)
        for src_col, cls_idx in enumerate(classes_list):
            aligned[:, cls_idx] = arr[:, src_col]
        return aligned

    def predict_proba(self, X_emb: np.ndarray) -> np.ndarray:
        """Predict canonical (N, 3) float64 class probabilities."""
        if not self.is_fitted or self.estimator is None:
            raise RuntimeError("ITDepartmentClassifier is not fitted")

        arr = np.asarray(X_emb)
        X = validate_unit_embeddings(arr, len(arr))
        if len(X) == 0:
            return np.zeros((0, len(CLASS_NAMES)), dtype=np.float64)

        if self.model_type in ("l2_lr", "linear_svm_platt"):
            raw_probs = self.estimator.predict_proba(X)
            probs = self._align_columns_to_canonical(raw_probs, self.estimator.classes_)
        else:
            raw_logits = self.estimator.decision_function(X)
            aligned_logits = self._align_columns_to_canonical(raw_logits, self.estimator.classes_)
            probs = softmax_stable(aligned_logits)

        return validate_proba_matrix(probs, len(X), len(CLASS_NAMES))

    def predict(self, X_emb: np.ndarray) -> list[str]:
        """Predict canonical IT department string labels."""
        probs = self.predict_proba(X_emb)
        if len(probs) == 0:
            return []
        return [CLASS_NAMES[int(idx)] for idx in np.argmax(probs, axis=1)]

    def predict_proba_dict(self, vec: np.ndarray) -> dict[str, float]:
        """Phase 4 P(d) interface accepting a (384,) or (1, 384) float32/float64 unit vector."""
        if not self.is_fitted or self.estimator is None:
            raise RuntimeError("ITDepartmentClassifier is not fitted")

        arr = np.asarray(vec)
        if arr.dtype == bool or not np.issubdtype(arr.dtype, np.number):
            raise ValueError(f"Expected numeric vector, got dtype {arr.dtype}")

        if arr.ndim == 1:
            if arr.shape != (EMBEDDING_DIM,):
                raise ValueError(f"Expected shape ({EMBEDDING_DIM},), got {arr.shape}")
            arr_2d = arr.reshape(1, EMBEDDING_DIM)
        elif arr.ndim == 2:
            if arr.shape != (1, EMBEDDING_DIM):
                raise ValueError(f"Expected shape (1, {EMBEDDING_DIM}), got {arr.shape}")
            arr_2d = arr
        else:
            raise ValueError(f"Expected 1D or 2D vector, got ndim={arr.ndim}")

        arr_f64 = arr_2d.astype(np.float64)
        if not bool(np.all(np.isfinite(arr_f64))):
            raise ValueError("Input vector contains NaN or Inf")
        norm = float(np.linalg.norm(arr_f64[0]))
        if not bool(np.isclose(norm, 1.0, atol=1e-5)):
            raise ValueError(f"Input vector is not unit L2 normalized (norm={norm:.6g})")

        probs = self.predict_proba(arr_f64.astype(np.float32))[0]
        return {
            CLASS_NAMES[0]: float(probs[0]),
            CLASS_NAMES[1]: float(probs[1]),
            CLASS_NAMES[2]: float(probs[2]),
        }

    def predict_email_proba_dict(
        self,
        masked_subject: str | None,
        masked_body: str | None,
    ) -> dict[str, float]:
        """Runtime helper encoding masked subject+body with MiniLM and returning P(d) dict."""
        if not self.is_fitted or self.estimator is None:
            raise RuntimeError("ITDepartmentClassifier is not fitted")
        text = format_email_for_embedding(masked_subject, masked_body)
        if self.embedder is None:
            self.embedder = MiniLMEmbedder()
        vec = self.embedder.encode([text])
        return self.predict_proba_dict(vec)

    def save(self, path: Path | str) -> Path:
        """Atomically persist fitted estimator and metadata without pickling PyTorch weights."""
        if not self.is_fitted or self.estimator is None:
            raise RuntimeError("Cannot save an unfitted ITDepartmentClassifier")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(".tmp.joblib")
        payload = {
            "metadata": dict(self.metadata),
            "estimator": self.estimator,
        }
        joblib.dump(payload, tmp_path)
        os.replace(tmp_path, out_path)
        return out_path

    @classmethod
    def load(
        cls,
        path: Path | str,
        embedder: MiniLMEmbedder | None = None,
    ) -> ITDepartmentClassifier:
        """Load persisted ITDepartmentClassifier and validate schema, class, and embedder metadata."""
        payload = joblib.load(Path(path))
        if not isinstance(payload, dict) or "metadata" not in payload or "estimator" not in payload:
            raise ValueError("Invalid ITDepartmentClassifier artifact structure")

        meta = payload["metadata"]
        if not isinstance(meta, dict):
            raise ValueError("Invalid artifact metadata type")
        if meta.get("schema_version") != ARTIFACT_SCHEMA_VERSION:
            raise ValueError(
                f"Incompatible schema_version '{meta.get('schema_version')}', "
                f"expected '{ARTIFACT_SCHEMA_VERSION}'"
            )

        model_type = meta.get("model_type")
        if model_type not in SUPPORTED_CLASSIFIERS:
            raise ValueError(f"Unsupported artifact model_type '{model_type}'")
        if meta.get("class_names") != list(CLASS_NAMES):
            raise ValueError(
                f"Class names mismatch: artifact has {meta.get('class_names')}, "
                f"expected {list(CLASS_NAMES)}"
            )
        if meta.get("embedding_model_name") != EMBEDDING_MODEL_NAME:
            raise ValueError(
                f"Embedding model mismatch: artifact expects '{meta.get('embedding_model_name')}', "
                f"supported '{EMBEDDING_MODEL_NAME}'"
            )
        if embedder is not None and embedder.model_name != meta["embedding_model_name"]:
            raise ValueError(
                f"Provided embedder '{embedder.model_name}' != artifact '{meta['embedding_model_name']}'"
            )

        clf = cls(
            model_type=model_type,
            C=float(meta["C"]),
            cv_folds=int(meta["cv_folds"]),
            seed=int(meta["seed"]),
            embedder=embedder,
        )
        clf.estimator = payload["estimator"]
        clf.metadata = dict(meta)
        clf.is_fitted = True
        return clf
