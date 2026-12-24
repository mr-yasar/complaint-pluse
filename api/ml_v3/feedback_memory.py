"""Phase 2.1 — Conflict-Safe, Governed Admin Active-Learning Feedback Memory.

Stores normalized L2 vectors + metadata in data/admin_feedback_memory.jsonl with atomic
temp-file + os.replace writes, cosine >= 0.94 deduplication/superseding (zero conflicting
duplicates), instant RAM hot-reload, and strict refusal for Stage-1/Stage-2 junk.
"""

from __future__ import annotations

import json
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_MEMORY_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "admin_feedback_memory.jsonl"
VALID_DEPTS = ("IT_ACCESS", "NETWORK", "APPLICATION", "SECURITY", "PAYMENT", "NON_IT")


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _l2_unit(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 1e-8 else v


class AdminFeedbackMemory:
    """Thread-safe, conflict-safe active-learning memory matrix."""

    def __init__(self, path: Path | str = DEFAULT_MEMORY_PATH) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()
        self._entries: list[dict[str, Any]] = []
        self._matrix: np.ndarray | None = None
        self.reload()

    def reload(self) -> int:
        with self._lock:
            entries: list[dict[str, Any]] = []
            vecs: list[np.ndarray] = []
            if self.path.is_file():
                for line in self.path.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        emb = obj.get("embedding")
                        dept = str(obj.get("target_department") or "").upper()
                        if dept in VALID_DEPTS and isinstance(emb, list) and len(emb) == 384:
                            entries.append(obj)
                            vecs.append(_l2_unit(np.asarray(emb, dtype=np.float32)))
                    except Exception:
                        continue
            self._entries = entries
            self._matrix = np.vstack(vecs).astype(np.float32) if vecs else None
            return len(self._entries)

    def _atomic_save_unlocked(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".jsonl.tmp")
        with tmp.open("w", encoding="utf-8") as f:
            for e in self._entries:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        os.replace(tmp, self.path)
        if self._entries:
            self._matrix = np.vstack([_l2_unit(np.asarray(e["embedding"], dtype=np.float32)) for e in self._entries]).astype(np.float32)
        else:
            self._matrix = None

    def list_entries(self) -> list[dict[str, Any]]:
        with self._lock:
            out: list[dict[str, Any]] = []
            for e in self._entries:
                out.append(
                    {
                        "id": str(e["id"]),
                        "preview": str(e.get("preview") or "")[:160],
                        "target_department": str(e["target_department"]),
                        "approved_by": str(e.get("approved_by") or "System Admin"),
                        "source_ticket_id": str(e.get("source_ticket_id") or ""),
                        "created_at": str(e.get("created_at") or ""),
                        "updated_at": str(e.get("updated_at") or e.get("created_at") or ""),
                    }
                )
            return out

    def learn(
        self,
        *,
        embedding: np.ndarray,
        preview_text: str,
        target_department: str,
        approved_by: str,
        source_ticket_id: str,
        dedup_threshold: float = 0.94,
    ) -> dict[str, Any]:
        """Insert or supersede (when cos >= 0.94) an Admin-approved memory vector atomically."""
        dept = str(target_department).strip().upper()
        if dept not in VALID_DEPTS:
            raise ValueError(f"Unsupported feedback memory department: {dept}")
        uvec = _l2_unit(embedding)
        if float(np.linalg.norm(uvec)) < 0.5:
            raise ValueError("Refusing to memorize empty or zero-norm embedding.")
        now_s = _utc_now()
        clean_preview = " ".join(str(preview_text or "").split())[:160]

        with self._lock:
            superseded_id: str | None = None
            superseded_prev_dept: str | None = None
            if self._matrix is not None and len(self._entries) > 0:
                sims = self._matrix @ uvec
                best_i = int(np.argmax(sims))
                best_sim = float(sims[best_i])
                if best_sim >= float(dedup_threshold):
                    existing = self._entries[best_i]
                    superseded_id = str(existing["id"])
                    superseded_prev_dept = str(existing["target_department"])
                    existing["embedding"] = [round(float(x), 6) for x in uvec.tolist()]
                    existing["preview"] = clean_preview
                    existing["target_department"] = dept
                    existing["approved_by"] = str(approved_by)
                    existing["source_ticket_id"] = str(source_ticket_id)
                    existing["updated_at"] = now_s
                    self._atomic_save_unlocked()
                    return {
                        "id": superseded_id,
                        "action": "SUPERSEDED",
                        "previous_department": superseded_prev_dept,
                        "target_department": dept,
                        "similarity_to_replaced": round(best_sim, 4),
                        "preview": clean_preview,
                        "total_entries": len(self._entries),
                    }

            mem_id = f"mem_{uuid.uuid4().hex[:10]}"
            self._entries.append(
                {
                    "id": mem_id,
                    "preview": clean_preview,
                    "target_department": dept,
                    "approved_by": str(approved_by),
                    "source_ticket_id": str(source_ticket_id),
                    "created_at": now_s,
                    "updated_at": now_s,
                    "embedding": [round(float(x), 6) for x in uvec.tolist()],
                }
            )
            self._atomic_save_unlocked()
            return {
                "id": mem_id,
                "action": "CREATED",
                "previous_department": None,
                "target_department": dept,
                "similarity_to_replaced": None,
                "preview": clean_preview,
                "total_entries": len(self._entries),
            }

    def match(
        self,
        embedding: np.ndarray,
        *,
        min_sim: float = 0.85,
    ) -> dict[str, Any] | None:
        uvec = _l2_unit(embedding)
        with self._lock:
            if self._matrix is None or len(self._entries) == 0:
                return None
            sims = self._matrix @ uvec
            best_i = int(np.argmax(sims))
            best_sim = float(sims[best_i])
            if best_sim < float(min_sim):
                return None
            entry = self._entries[best_i]
            return {
                "feedback_memory_match": True,
                "feedback_memory_id": str(entry["id"]),
                "feedback_memory_sim": round(best_sim, 4),
                "feedback_memory_dept": str(entry["target_department"]),
                "feedback_memory_preview": str(entry.get("preview") or "")[:100],
            }

    def revoke(self, memory_id: str) -> dict[str, Any] | None:
        mid = str(memory_id).strip()
        with self._lock:
            idx = next((i for i, e in enumerate(self._entries) if str(e["id"]) == mid), None)
            if idx is None:
                return None
            removed = self._entries.pop(idx)
            self._atomic_save_unlocked()
            return {
                "revoked": True,
                "id": str(removed["id"]),
                "target_department": str(removed["target_department"]),
                "preview": str(removed.get("preview") or "")[:120],
                "remaining_entries": len(self._entries),
            }

    def clear_all(self) -> int:
        with self._lock:
            cnt = len(self._entries)
            self._entries = []
            self._atomic_save_unlocked()
            return cnt


_SINGLETON_MEM: AdminFeedbackMemory | None = None


def get_feedback_memory() -> AdminFeedbackMemory:
    global _SINGLETON_MEM
    if _SINGLETON_MEM is None:
        _SINGLETON_MEM = AdminFeedbackMemory()
    return _SINGLETON_MEM
