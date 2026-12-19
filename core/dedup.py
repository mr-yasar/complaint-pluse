"""Deterministic exact and TF-IDF blockwise near-duplicate removal."""

from __future__ import annotations

import html
import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

DROPPED_COLUMNS: list[str] = [
    "kept_email_id",
    "dropped_email_id",
    "cosine_sim",
    "reason",
]
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")
_BLOCK_SIZE: int = 500


def _safe_str(value: Any) -> str:
    """Convert potentially null/non-string field safely to string."""
    if value is None or pd.isna(value):
        return ""
    return str(value)


def normalize_for_dedup(subject: str, body: str) -> str:
    """Lowercase, strip HTML tags, and collapse whitespace to single spaces."""
    combined = f"{_safe_str(subject)} {_safe_str(body)}"
    unescaped = html.unescape(combined)
    no_html = _HTML_TAG_RE.sub(" ", unescaped)
    return _WHITESPACE_RE.sub(" ", no_html).strip().lower()


def remove_near_duplicates(
    df: pd.DataFrame,
    threshold: float = 0.92,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministically drop exact and blockwise TF-IDF near-duplicates (> threshold)."""
    required = {"email_id", "subject", "body"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Input DataFrame missing required columns for dedup: {missing}")

    if len(df) == 0:
        return df.copy().reset_index(drop=True), pd.DataFrame(columns=DROPPED_COLUMNS)

    for raw_eid in df["email_id"].tolist():
        if raw_eid is None or pd.isna(raw_eid) or str(raw_eid).strip() == "":
            raise ValueError("Input DataFrame contains null or blank 'email_id' values.")

    sorted_df = df.sort_values("email_id", ascending=True, kind="mergesort").reset_index(drop=True)
    normalized_texts = [
        normalize_for_dedup(subj, body)
        for subj, body in zip(sorted_df["subject"].tolist(), sorted_df["body"].tolist())
    ]

    # Pass 1: Exact deduplication on normalized subject + body
    seen_exact: dict[str, str] = {}
    pass1_indices: list[int] = []
    pass1_texts: list[str] = []
    dropped_records: list[dict[str, Any]] = []

    for idx, norm_text in enumerate(normalized_texts):
        email_id = str(sorted_df.at[idx, "email_id"])
        if norm_text in seen_exact:
            dropped_records.append(
                {
                    "kept_email_id": seen_exact[norm_text],
                    "dropped_email_id": email_id,
                    "cosine_sim": 1.0,
                    "reason": "EXACT",
                }
            )
        else:
            seen_exact[norm_text] = email_id
            pass1_indices.append(idx)
            pass1_texts.append(norm_text)

    pass1_df = sorted_df.iloc[pass1_indices].reset_index(drop=True)
    if len(pass1_df) <= 1:
        return pass1_df, pd.DataFrame(dropped_records, columns=DROPPED_COLUMNS)

    # Pass 2: TF-IDF (1,2)-gram sublinear TF, L2-normalized, blockwise cosine similarity
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, norm="l2")
    try:
        tfidf_matrix = vectorizer.fit_transform(pass1_texts)
    except ValueError:
        return pass1_df, pd.DataFrame(dropped_records, columns=DROPPED_COLUMNS)

    n_rows = len(pass1_df)
    email_ids = [str(eid) for eid in pass1_df["email_id"].tolist()]
    is_dropped = np.zeros(n_rows, dtype=bool)

    for block_start in range(0, n_rows, _BLOCK_SIZE):
        block_end = min(block_start + _BLOCK_SIZE, n_rows)
        sim_block = (tfidf_matrix[block_start:block_end] @ tfidf_matrix[block_start:].T).toarray()

        for local_i, global_i in enumerate(range(block_start, block_end)):
            if is_dropped[global_i]:
                continue
            row_sims = sim_block[local_i]
            offset_start = local_i + 1
            if offset_start >= len(row_sims):
                continue
            candidate_rel = np.flatnonzero(row_sims[offset_start:] > threshold)
            for rel_idx in candidate_rel:
                global_j = block_start + offset_start + int(rel_idx)
                if not is_dropped[global_j]:
                    is_dropped[global_j] = True
                    dropped_records.append(
                        {
                            "kept_email_id": email_ids[global_i],
                            "dropped_email_id": email_ids[global_j],
                            "cosine_sim": round(float(row_sims[offset_start + int(rel_idx)]), 6),
                            "reason": "NEAR_DUP",
                        }
                    )

    clean_df = pass1_df.loc[~is_dropped].reset_index(drop=True)
    dropped_df = pd.DataFrame(dropped_records, columns=DROPPED_COLUMNS)
    return clean_df, dropped_df
