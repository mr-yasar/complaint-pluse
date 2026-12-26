"""Incremental MiniLM semantic clustering (cos >= 0.62, L2 running centroid, top-5 TF-IDF keywords)."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from collections import Counter
from typing import Any

import numpy as np

from core.embedder import deserialize_vector_blob, serialize_vector_blob

CLUSTER_COS_THRESHOLD = 0.62

_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "have", "has", "had",
        "not", "but", "you", "your", "our", "all", "can", "will", "just", "been", "into", "when", "they",
        "them", "their", "about", "there", "please", "thank", "thanks", "hello", "dear", "team", "regards",
        "best", "hi", "hey", "morning", "afternoon", "today", "yesterday", "tomorrow", "very", "also",
        "more", "some", "any", "need", "needs", "help", "issue", "issues", "ticket", "update", "email",
        "sent", "getting", "still", "since", "because", "while", "after", "before", "cannot", "unable",
        "does", "did", "could", "would", "should", "may", "might", "only", "both", "each", "over",
    }
)
_TOKEN_RE = re.compile(r"[a-z][a-z0-9._-]{2,26}")
_PRIORITY_RANK = {"P1": 1, "P2": 2, "P3": 3, "P4": 4}


def extract_top_keywords_tfidf_like(text: str, *, doc_freqs: dict[str, int] | None = None, total_docs: int = 1, top_k: int = 5) -> list[str]:
    """Compute lightweight sublinear TF-IDF top-K keywords for cluster explainability."""
    raw_tokens = [t for t in _TOKEN_RE.findall(str(text or "").lower()) if t not in _STOPWORDS and not t.startswith("[")]
    if not raw_tokens:
        return []
    tf = Counter(raw_tokens)
    scores: list[tuple[float, str]] = []
    for tok, cnt in tf.items():
        sub_tf = 1.0 + math.log(cnt)
        if doc_freqs:
            df = int(doc_freqs.get(tok, 0))
            idf = math.log((total_docs + 1.0) / (df + 1.0)) + 1.0
        else:
            idf = 1.0 + (0.2 if any(ch.isdigit() or ch in ".-_" for ch in tok) else 0.0)
        scores.append((sub_tf * idf, tok))
    scores.sort(key=lambda x: (-x[0], x[1]))
    return [tok for _, tok in scores[:top_k]]


def make_cluster_title(department: str, subject: str, keywords: list[str]) -> str:
    """Build a concise 3-to-6 word human-readable cluster title."""
    s = re.sub(r"\[[A-Z_]+\]", " ", str(subject or "")).strip()
    s = re.sub(r"^(re|fwd):\s*", "", s, flags=re.I).strip()
    s = re.sub(r"[^\w\s./-]", " ", s)
    words = [w for w in s.split() if len(w) > 1 and w.lower() not in {"hi", "hello", "urgent", "help", "please"}]
    if len(words) >= 3:
        title = " ".join(words[:6])
        return title[:48].rstrip(" .,:-")
    if keywords:
        return " ".join(k.replace("_", " ").capitalize() for k in keywords[:4])
    return f"{department.replace('_', ' ').title()} Incident"


class IncrementalSemanticClusterer:
    """Pure CPU L2-centroid incremental clusterer (cosine >= 0.62)."""

    def __init__(self, threshold: float = CLUSTER_COS_THRESHOLD) -> None:
        self.threshold = float(threshold)

    def assign(
        self,
        conn: sqlite3.Connection,
        *,
        department: str,
        subject: str,
        body: str,
        embedding: np.ndarray,
        priority_level: str,
        now_iso: str,
    ) -> tuple[str, str, list[str], int, float]:
        """Return (cluster_key, cluster_label, keywords, ticket_count, best_cosine)."""
        vec = np.asarray(embedding, dtype=np.float32)
        vn = float(np.linalg.norm(vec))
        if vn > 1e-8:
            vec = vec / vn

        rows = conn.execute(
            """
            SELECT cluster_key, label, dominant_priority, keywords_json, centroid_blob, ticket_count
            FROM enterprise_clusters
            WHERE department = ?;
            """,
            (department,),
        ).fetchall()

        doc_freqs: dict[str, int] = Counter()
        for r in rows:
            for kw in json.loads(str(r["keywords_json"] or "[]")):
                doc_freqs[str(kw)] += 1

        keywords = extract_top_keywords_tfidf_like(
            f"{subject} {body}", doc_freqs=doc_freqs, total_docs=max(1, len(rows)), top_k=5
        )

        best_row = None
        best_sim = -1.0
        for r in rows:
            c_vec = deserialize_vector_blob(r["centroid_blob"])
            cn = float(np.linalg.norm(c_vec))
            if cn > 1e-8:
                c_vec = c_vec / cn
            sim = float(np.dot(vec, c_vec))
            if sim > best_sim:
                best_sim = sim
                best_row = r

        if best_row is not None and best_sim >= self.threshold:
            c_key = str(best_row["cluster_key"])
            old_n = int(best_row["ticket_count"])
            old_vec = deserialize_vector_blob(best_row["centroid_blob"])
            new_vec = (old_vec * max(1, old_n) + vec) / float(max(1, old_n) + 1)
            nn = float(np.linalg.norm(new_vec))
            if nn > 1e-8:
                new_vec = (new_vec / nn).astype(np.float32)
            old_kws = json.loads(str(best_row["keywords_json"] or "[]"))
            merged_kws = list(dict.fromkeys(old_kws + keywords))[:5]
            old_prio = str(best_row["dominant_priority"])
            dom_prio = (
                priority_level
                if _PRIORITY_RANK.get(priority_level, 3) < _PRIORITY_RANK.get(old_prio, 3)
                else old_prio
            )
            new_n = old_n + 1
            label = str(best_row["label"])
            kw_str = ", ".join(merged_kws[:4]) if merged_kws else label.lower()
            summary = f"{new_n} semantically grouped {department} reports centered on '{label}' (signals: {kw_str})."
            conn.execute(
                """
                UPDATE enterprise_clusters
                SET centroid_blob = ?, keywords_json = ?, dominant_priority = ?,
                    ticket_count = ?, summary = ?, updated_at = ?
                WHERE cluster_key = ?;
                """,
                (serialize_vector_blob(new_vec), json.dumps(merged_kws), dom_prio, new_n, summary, now_iso, c_key),
            )
            return c_key, label, merged_kws, new_n, round(best_sim, 4)

        label = make_cluster_title(department, subject, keywords)
        slug = hashlib.sha256(f"{department}:{label}:{now_iso}:{len(rows)}".encode("utf-8")).hexdigest()[:8]
        c_key = f"{department}_{slug}"
        kw_str = ", ".join(keywords[:4]) if keywords else label.lower()
        summary = f"Single {department} report matching '{label}' (signals: {kw_str})."
        conn.execute(
            """
            INSERT INTO enterprise_clusters (
                cluster_key, department, label, summary, dominant_priority,
                keywords_json, centroid_blob, ticket_count, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?);
            """,
            (
                c_key,
                department,
                label,
                summary,
                priority_level,
                json.dumps(keywords),
                serialize_vector_blob(vec.astype(np.float32)),
                now_iso,
                now_iso,
            ),
        )
        return c_key, label, keywords, 1, round(max(0.0, best_sim), 4)
