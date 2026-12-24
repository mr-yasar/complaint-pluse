"""CPU Extractive LexRank Summarizer using all-MiniLM-L6-v2 sentence embeddings.

Graph: Cosine similarity adjacency matrix thresholded at sim >= 0.25.
Ranking: Damped power-iteration PageRank (d = 0.85).
Extracts the 1-2 most central verbatim sentences + cohesion score (mean pairwise cosine).
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def split_sentences(text: str, *, min_len: int = 20, max_len: int = 280) -> list[str]:
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    if not cleaned:
        return []
    parts = [p.strip() for p in _SENT_SPLIT_RE.split(cleaned) if p.strip()]
    out: list[str] = []
    for p in parts:
        # Skip boilerplate greetings/signoffs
        low = p.lower().rstrip(",.!:")
        if low in {"hi", "hello", "hi team", "hello team", "thanks", "regards", "best", "dear support", "dear team"}:
            continue
        if len(p) < min_len:
            continue
        if len(p) > max_len:
            p = p[:max_len].rsplit(" ", 1)[0] + "..."
        out.append(p)
    if not out and len(cleaned) >= 12:
        out.append(cleaned[:max_len])
    return out


def lexrank_scores(sim_matrix: np.ndarray, *, threshold: float = 0.25, damping: float = 0.85, max_iter: int = 50, tol: float = 1e-6) -> np.ndarray:
    n = sim_matrix.shape[0]
    if n == 0:
        return np.zeros((0,), dtype=np.float64)
    if n == 1:
        return np.ones((1,), dtype=np.float64)

    adj = np.where(sim_matrix >= threshold, sim_matrix, 0.0).astype(np.float64)
    np.fill_diagonal(adj, 0.0)
    row_sums = adj.sum(axis=1, keepdims=True)
    # Handle isolated nodes with uniform distribution
    trans = np.divide(adj, row_sums, out=np.full_like(adj, 1.0 / n), where=row_sums > 1e-12)
    scores = np.full((n,), 1.0 / n, dtype=np.float64)
    base = (1.0 - damping) / n
    for _ in range(max_iter):
        nxt = base + damping * (trans.T @ scores)
        if np.linalg.norm(nxt - scores, ord=1) < tol:
            scores = nxt
            break
        scores = nxt
    return scores


def summarize_cluster_texts(
    texts: list[str],
    embedder: Any,
    *,
    max_sentences: int = 2,
    threshold: float = 0.25,
    damping: float = 0.85,
    max_input_sentences: int = 36,
) -> dict[str, Any]:
    """Compute LexRank extractive summary & cohesion score for a cluster's masked ticket texts."""
    candidates: list[str] = []
    seen_low: set[str] = set()
    for t in texts:
        for s in split_sentences(t):
            key = s.lower()
            if key in seen_low:
                continue
            seen_low.add(key)
            candidates.append(s)
            if len(candidates) >= max_input_sentences:
                break
        if len(candidates) >= max_input_sentences:
            break

    if not candidates:
        return {"lexrank_summary": "No masked ticket text available for summary.", "cohesion_score": 0.0, "selected_sentences": []}

    vecs = np.asarray(embedder.encode(candidates), dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.where(norms > 1e-8, norms, 1.0)
    unit = vecs / norms
    sim = np.clip(unit @ unit.T, -1.0, 1.0)

    n = len(candidates)
    if n > 1:
        iu = np.triu_indices(n, k=1)
        cohesion = float(np.mean(np.clip(sim[iu], 0.0, 1.0)))
    else:
        cohesion = 1.0

    scores = lexrank_scores(sim, threshold=threshold, damping=damping)
    ranked_idx = list(np.argsort(-scores))

    selected: list[str] = []
    selected_vecs: list[np.ndarray] = []
    for idx in ranked_idx:
        if len(selected) >= max_sentences:
            break
        # Light redundancy filter so 2 selected sentences add distinct info
        if any(float(np.dot(unit[idx], sv)) > 0.88 for sv in selected_vecs):
            continue
        selected.append(candidates[int(idx)])
        selected_vecs.append(unit[int(idx)])

    if not selected:
        selected = [candidates[int(ranked_idx[0])]]

    return {
        "lexrank_summary": " ".join(selected),
        "cohesion_score": round(max(0.0, min(1.0, cohesion)), 4),
        "selected_sentences": selected,
    }
