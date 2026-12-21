"""Binary IT vs. NON_IT gatekeeper supporting TF-IDF and all-MiniLM-L6-v2 backends."""

from __future__ import annotations

import math
import numbers
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from core.embedder import (
    EMBEDDING_MODEL_NAME,
    MiniLMEmbedder,
    format_email_for_embedding,
    validate_unit_embeddings,
)
from core.seeds import DEFAULT_SEED, set_global_seed

SUPPORTED_BACKENDS: tuple[str, ...] = ("tfidf", "minilm")
ARTIFACT_SCHEMA_VERSION: str = "gatekeeper_v1"


class GatekeeperModel:
    """Binary IT vs. NON_IT classifier compatible with intake_worker and offline E1."""

    def __init__(
        self,
        backend: Literal["tfidf", "minilm"] = "tfidf",
        threshold: float = 0.50,
        seed: int = DEFAULT_SEED,
        embedder: MiniLMEmbedder | None = None,
        C: float = 1.0,
    ) -> None:
        if backend not in SUPPORTED_BACKENDS:
            raise ValueError(f"Unsupported backend '{backend}'; expected one of {SUPPORTED_BACKENDS}")
        if not isinstance(threshold, numbers.Real) or isinstance(threshold, bool) or not math.isfinite(float(threshold)) or not (0.0 < float(threshold) < 1.0):
            raise ValueError(f"threshold must be finite and strictly in (0.0, 1.0), got {threshold!r}")
        if not isinstance(C, numbers.Real) or isinstance(C, bool) or not math.isfinite(float(C)) or float(C) <= 0.0:
            raise ValueError(f"C must be finite and > 0.0, got {C!r}")

        self.backend: Literal["tfidf", "minilm"] = backend
        self.threshold: float = float(threshold)
        self.seed: int = int(seed)
        self.C: float = float(C)
        self.embedder: MiniLMEmbedder | None = embedder
        self.is_fitted: bool = False
        self.metadata: dict[str, Any] = {}

        if self.backend == "tfidf":
            self._vectorizer: TfidfVectorizer | None = TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=10000,
                sublinear_tf=True,
            )
        else:
            self._vectorizer = None

        self._classifier = LogisticRegression(
            C=self.C,
            class_weight="balanced",
            max_iter=1000,
            solver="lbfgs",
            random_state=self.seed,
        )

    @staticmethod
    def _validate_binary_targets(y_is_it: Sequence[int]) -> np.ndarray:
        """Validate binary {0, 1} targets with both classes present."""
        raw_list = list(y_is_it)
        if len(raw_list) == 0:
            raise ValueError("y_is_it cannot be empty")

        validated: list[int] = []
        for item in raw_list:
            if isinstance(item, bool):
                validated.append(int(item))
            elif isinstance(item, numbers.Integral):
                val = int(item)
                if val not in (0, 1):
                    raise ValueError(f"y_is_it must contain only 0 or 1, found {val!r}")
                validated.append(val)
            else:
                raise ValueError(f"y_is_it elements must be integers in {{0, 1}}, found {item!r}")

        arr = np.asarray(validated, dtype=np.int64)
        if len(np.unique(arr)) < 2:
            raise ValueError("y_is_it must contain both classes 0 and 1 for training")
        return arr

    def fit(
        self,
        texts: Sequence[str] | None,
        y_is_it: Sequence[int],
        X_emb: np.ndarray | None = None,
    ) -> GatekeeperModel:
        """Fit binary gatekeeper on texts (tfidf) or texts / precomputed embeddings (minilm)."""
        set_global_seed(self.seed)
        y = self._validate_binary_targets(y_is_it)

        if self.backend == "tfidf":
            if texts is None:
                raise ValueError("texts is required when backend='tfidf'")
            if len(texts) != len(y):
                raise ValueError(f"texts ({len(texts)}) and y_is_it ({len(y)}) length mismatch")
            assert self._vectorizer is not None
            clean_texts = ["" if t is None else str(t) for t in texts]
            X = self._vectorizer.fit_transform(clean_texts)
            self._classifier.fit(X, y)
            emb_model_name = None
        else:
            if X_emb is not None:
                X = validate_unit_embeddings(X_emb, len(y))
            else:
                if texts is None:
                    raise ValueError("Either X_emb or texts must be provided when backend='minilm'")
                if len(texts) != len(y):
                    raise ValueError(f"texts ({len(texts)}) and y_is_it ({len(y)}) length mismatch")
                if self.embedder is None:
                    self.embedder = MiniLMEmbedder()
                X = self.embedder.encode(["" if t is None else str(t) for t in texts])
            self._classifier.fit(X, y)
            emb_model_name = (
                self.embedder.model_name if self.embedder is not None else EMBEDDING_MODEL_NAME
            )

        self.metadata = {
            "schema_version": ARTIFACT_SCHEMA_VERSION,
            "backend": self.backend,
            "threshold": self.threshold,
            "seed": self.seed,
            "C": self.C,
            "embedding_model_name": emb_model_name,
            "n_train": int(len(y)),
            "n_pos_it": int(np.sum(y == 1)),
            "n_neg_non_it": int(np.sum(y == 0)),
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        self.is_fitted = True
        return self

    def predict_proba_it(
        self,
        texts: Sequence[str] | None = None,
        X_emb: np.ndarray | None = None,
    ) -> np.ndarray:
        """Predict P(is_it == 1) in [0.0, 1.0] as a 1D float64 NumPy array."""
        if not self.is_fitted:
            raise RuntimeError("GatekeeperModel is not fitted yet")

        if self.backend == "tfidf":
            if texts is None:
                raise ValueError("texts must be provided when backend='tfidf'")
            if len(texts) == 0:
                return np.zeros((0,), dtype=np.float64)
            assert self._vectorizer is not None
            X = self._vectorizer.transform(["" if t is None else str(t) for t in texts])
        else:
            if X_emb is not None:
                if len(X_emb) == 0:
                    return np.zeros((0,), dtype=np.float64)
                X = validate_unit_embeddings(X_emb, len(X_emb))
            else:
                if texts is None:
                    raise ValueError("Either texts or X_emb must be provided when backend='minilm'")
                if len(texts) == 0:
                    return np.zeros((0,), dtype=np.float64)
                if self.embedder is None:
                    self.embedder = MiniLMEmbedder()
                X = self.embedder.encode(["" if t is None else str(t) for t in texts])

        classes = list(self._classifier.classes_)
        pos_idx = classes.index(1)
        probs = self._classifier.predict_proba(X)[:, pos_idx].astype(np.float64)
        if not bool(np.all(np.isfinite(probs))):
            raise RuntimeError("Classifier produced non-finite probabilities")
        return np.clip(probs, 0.0, 1.0)

    def predict(
        self,
        texts: Sequence[str] | None = None,
        X_emb: np.ndarray | None = None,
    ) -> np.ndarray:
        """Predict binary IT (1) vs NON_IT (0) labels using self.threshold."""
        probs = self.predict_proba_it(texts=texts, X_emb=X_emb)
        return (probs >= self.threshold).astype(np.int64)

    def predict_one(self, masked_subject: str, masked_body: str) -> tuple[int, float]:
        """Worker-compatible prediction returning native Python (is_it, prob)."""
        formatted = format_email_for_embedding(masked_subject, masked_body)
        prob = float(self.predict_proba_it([formatted])[0])
        return int(prob >= self.threshold), prob

    def save(self, path: Path | str) -> Path:
        """Persist fitted classifier/vectorizer/metadata without pickling PyTorch embedder."""
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted GatekeeperModel")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "metadata": dict(self.metadata),
            "classifier": self._classifier,
            "vectorizer": self._vectorizer if self.backend == "tfidf" else None,
        }
        joblib.dump(payload, out_path, compress=3)
        return out_path

    @classmethod
    def load(
        cls,
        path: Path | str,
        embedder: MiniLMEmbedder | None = None,
    ) -> GatekeeperModel:
        """Load persisted GatekeeperModel artifact and verify schema and embedder compatibility."""
        payload = joblib.load(Path(path))
        if not isinstance(payload, dict) or "metadata" not in payload:
            raise ValueError("Invalid GatekeeperModel artifact format")

        meta = payload["metadata"]
        if meta.get("schema_version") != ARTIFACT_SCHEMA_VERSION:
            raise ValueError(
                f"Incompatible gatekeeper schema_version '{meta.get('schema_version')}'"
            )

        backend = meta.get("backend")
        if backend not in SUPPORTED_BACKENDS:
            raise ValueError(f"Unsupported artifact backend '{backend}'")

        if backend == "minilm":
            expected_emb = meta.get("embedding_model_name")
            if expected_emb != EMBEDDING_MODEL_NAME:
                raise ValueError(
                    f"Embedding model mismatch: artifact expects '{expected_emb}', "
                    f"supported '{EMBEDDING_MODEL_NAME}'"
                )
            if embedder is not None and embedder.model_name != expected_emb:
                raise ValueError(
                    f"Embedder model mismatch: passed '{embedder.model_name}', "
                    f"artifact expects '{expected_emb}'"
                )

        model = cls(
            backend=backend,
            threshold=float(meta["threshold"]),
            seed=int(meta["seed"]),
            embedder=embedder,
            C=float(meta["C"]),
        )
        model._classifier = payload["classifier"]
        model._vectorizer = payload.get("vectorizer")
        model.metadata = dict(meta)
        model.is_fitted = True
        return model
