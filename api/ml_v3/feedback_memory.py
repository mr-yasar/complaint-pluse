"""Phase 2.1 + v4.1 — Conflict-Safe, Anti-Poisoning Admin Active-Learning Feedback Memory.

Stores normalized L2 vectors + provenance metadata in data/admin_feedback_memory.jsonl with:
  - Atomic temp-file + os.replace writes
  - Cosine >= 0.94 deduplication / superseding (zero conflicting duplicates)
  - Per-hour override burst cap (CP_FEEDBACK_MAX_PER_HOUR, default 20)
  - Soft-revoke flag (`active: true/false`) preserving full audit history while
    immediately removing revoked vectors from the active routing matrix
  - Instant RAM hot-reload
"""

from __future__ import annotations

import json
import os
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_MEMORY_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "admin_feedback_memory.jsonl"
VALID_DEPTS = ("IT_ACCESS", "NETWORK", "APPLICATION", "SECURITY", "PAYMENT", "NON_IT")


class FeedbackRateLimitError(RuntimeError):
    """Raised when active-learning memory writes exceed CP_FEEDBACK_MAX_PER_HOUR."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _parse_utc(ts: str) -> datetime | None:
    try:
        return datetime.strptime(ts[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    except Exception:
        return None


def _max_per_hour() -> int:
    raw = os.environ.get("CP_FEEDBACK_MAX_PER_HOUR", "").strip()
    if not raw:
        return 20
    try:
        return max(1, min(1000, int(raw)))
    except ValueError:
        return 20


def _l2_unit(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 1e-8 else v


class AdminFeedbackMemory:
    """Thread-safe, conflict-safe, soft-revocable active-learning memory matrix."""

    def __init__(self, path: Path | str = DEFAULT_MEMORY_PATH) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()
        self._entries: list[dict[str, Any]] = []
        self._active_indices: list[int] = []
        self._matrix: np.ndarray | None = None
        self.reload()

    def _rebuild_matrix_unlocked(self) -> None:
        active_idx: list[int] = []
        vecs: list[np.ndarray] = []
        for idx, e in enumerate(self._entries):
            if not bool(e.get("active", True)):
                continue
            emb = e.get("embedding")
            if isinstance(emb, list) and len(emb) == 384:
                active_idx.append(idx)
                vecs.append(_l2_unit(np.asarray(emb, dtype=np.float32)))
        self._active_indices = active_idx
        self._matrix = np.vstack(vecs).astype(np.float32) if vecs else None

    def reload(self) -> int:
        with self._lock:
            entries: list[dict[str, Any]] = []
            if self.path.is_file():
                for line in self.path.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        emb = obj.get("embedding")
                        dept = str(obj.get("target_department") or obj.get("override_dept") or "").upper()
                        if dept in VALID_DEPTS and isinstance(emb, list) and len(emb) == 384:
                            obj.setdefault("active", True)
                            obj.setdefault("entry_id", str(obj.get("id") or ""))
                            obj.setdefault("actor", str(obj.get("approved_by") or "System Admin"))
                            obj.setdefault("override_dept", dept)
                            obj.setdefault("previous_dept", str(obj.get("previous_dept") or "UNASSIGNED"))
                            entries.append(obj)
                    except Exception:
                        continue
            self._entries = entries
            self._rebuild_matrix_unlocked()
            return len(self._active_indices)

    def _atomic_save_unlocked(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".jsonl.tmp")
        with tmp.open("w", encoding="utf-8") as f:
            for e in self._entries:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        os.replace(tmp, self.path)
        self._rebuild_matrix_unlocked()

    def _count_writes_last_hour_unlocked(self) -> int:
        cutoff = datetime.now(timezone.utc) - timedelta(hours=1)
        count = 0
        for e in self._entries:
            dt = _parse_utc(str(e.get("updated_at") or e.get("created_at") or ""))
            if dt is not None and dt >= cutoff:
                count += 1
        return count

    def list_entries(self, *, include_revoked: bool = True) -> list[dict[str, Any]]:
        with self._lock:
            out: list[dict[str, Any]] = []
            for e in self._entries:
                is_active = bool(e.get("active", True))
                if not include_revoked and not is_active:
                    continue
                mid = str(e["id"])
                dept = str(e.get("target_department") or e.get("override_dept") or "")
                actor = str(e.get("actor") or e.get("approved_by") or "System Admin")
                out.append(
                    {
                        "id": mid,
                        "entry_id": str(e.get("entry_id") or mid),
                        "preview": str(e.get("preview") or "")[:160],
                        "target_department": dept,
                        "override_dept": dept,
                        "previous_dept": str(e.get("previous_dept") or "UNASSIGNED"),
                        "approved_by": actor,
                        "actor": actor,
                        "source_ticket_id": str(e.get("source_ticket_id") or ""),
                        "active": is_active,
                        "revoked_by": e.get("revoked_by"),
                        "revoked_at": e.get("revoked_at"),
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
        previous_dept: str = "UNASSIGNED",
        dedup_threshold: float = 0.94,
        bypass_rate_limit: bool = False,
    ) -> dict[str, Any]:
        """Insert or supersede (when cos >= 0.94 against active vectors) atomically with burst cap."""
        dept = str(target_department).strip().upper()
        if dept not in VALID_DEPTS:
            raise ValueError(f"Unsupported feedback memory department: {dept}")
        uvec = _l2_unit(embedding)
        if float(np.linalg.norm(uvec)) < 0.5:
            raise ValueError("Refusing to memorize empty or zero-norm embedding.")
        now_s = _utc_now()
        clean_preview = " ".join(str(preview_text or "").split())[:160]
        prev_d = str(previous_dept or "UNASSIGNED").strip().upper()

        with self._lock:
            cap = _max_per_hour()
            if not bypass_rate_limit and self._count_writes_last_hour_unlocked() >= cap:
                raise FeedbackRateLimitError(
                    f"Feedback memory burst cap reached ({cap} overrides/hour). Please review before teaching more patterns."
                )

            if self._matrix is not None and len(self._active_indices) > 0:
                sims = self._matrix @ uvec
                best_pos = int(np.argmax(sims))
                best_sim = float(sims[best_pos])
                if best_sim >= float(dedup_threshold):
                    existing = self._entries[self._active_indices[best_pos]]
                    superseded_id = str(existing["id"])
                    superseded_prev_dept = str(existing["target_department"])
                    existing["embedding"] = [round(float(x), 6) for x in uvec.tolist()]
                    existing["preview"] = clean_preview
                    existing["target_department"] = dept
                    existing["override_dept"] = dept
                    existing["previous_dept"] = superseded_prev_dept
                    existing["approved_by"] = str(approved_by)
                    existing["actor"] = str(approved_by)
                    existing["source_ticket_id"] = str(source_ticket_id)
                    existing["active"] = True
                    existing["updated_at"] = now_s
                    self._atomic_save_unlocked()
                    return {
                        "id": superseded_id,
                        "entry_id": superseded_id,
                        "action": "SUPERSEDED",
                        "previous_department": superseded_prev_dept,
                        "previous_dept": superseded_prev_dept,
                        "target_department": dept,
                        "override_dept": dept,
                        "active": True,
                        "similarity_to_replaced": round(best_sim, 4),
                        "preview": clean_preview,
                        "total_entries": len(self._active_indices),
                    }

            mem_id = f"mem_{uuid.uuid4().hex[:10]}"
            self._entries.append(
                {
                    "id": mem_id,
                    "entry_id": mem_id,
                    "preview": clean_preview,
                    "target_department": dept,
                    "override_dept": dept,
                    "previous_dept": prev_d,
                    "approved_by": str(approved_by),
                    "actor": str(approved_by),
                    "source_ticket_id": str(source_ticket_id),
                    "active": True,
                    "revoked_by": None,
                    "revoked_at": None,
                    "created_at": now_s,
                    "updated_at": now_s,
                    "embedding": [round(float(x), 6) for x in uvec.tolist()],
                }
            )
            self._atomic_save_unlocked()
            return {
                "id": mem_id,
                "entry_id": mem_id,
                "action": "CREATED",
                "previous_department": prev_d,
                "previous_dept": prev_d,
                "target_department": dept,
                "override_dept": dept,
                "active": True,
                "similarity_to_replaced": None,
                "preview": clean_preview,
                "total_entries": len(self._active_indices),
            }

    def match(
        self,
        embedding: np.ndarray,
        *,
        min_sim: float = 0.85,
    ) -> dict[str, Any] | None:
        uvec = _l2_unit(embedding)
        with self._lock:
            if self._matrix is None or len(self._active_indices) == 0:
                return None
            sims = self._matrix @ uvec
            best_pos = int(np.argmax(sims))
            best_sim = float(sims[best_pos])
            if best_sim < float(min_sim):
                return None
            entry = self._entries[self._active_indices[best_pos]]
            if not bool(entry.get("active", True)):
                return None
            return {
                "feedback_memory_match": True,
                "feedback_memory_id": str(entry["id"]),
                "feedback_memory_sim": round(best_sim, 4),
                "feedback_memory_dept": str(entry["target_department"]),
                "feedback_memory_preview": str(entry.get("preview") or "")[:100],
            }

    def revoke(self, memory_id: str, *, revoked_by: str = "System Admin") -> dict[str, Any] | None:
        """Soft-revoke entry (active = False) so routing immediately ignores it without deleting history."""
        mid = str(memory_id).strip()
        with self._lock:
            entry = next(
                (e for e in self._entries if str(e["id"]) == mid or str(e.get("entry_id") or "") == mid),
                None,
            )
            if entry is None:
                return None
            already_revoked = not bool(entry.get("active", True))
            now_s = _utc_now()
            if not already_revoked:
                entry["active"] = False
                entry["revoked_by"] = str(revoked_by)
                entry["revoked_at"] = now_s
                entry["updated_at"] = now_s
                self._atomic_save_unlocked()
            return {
                "revoked": True,
                "already_revoked": already_revoked,
                "id": str(entry["id"]),
                "entry_id": str(entry.get("entry_id") or entry["id"]),
                "active": False,
                "target_department": str(entry["target_department"]),
                "previous_dept": str(entry.get("previous_dept") or "UNASSIGNED"),
                "preview": str(entry.get("preview") or "")[:120],
                "revoked_by": str(entry.get("revoked_by") or revoked_by),
                "revoked_at": str(entry.get("revoked_at") or now_s),
                "remaining_entries": len(self._active_indices),
                "total_history_entries": len(self._entries),
            }

    def clear_all(self) -> int:
        with self._lock:
            cnt = len(self._entries)
            self._entries = []
            self._active_indices = []
            self._matrix = None
            self._atomic_save_unlocked()
            return cnt


_SINGLETON_MEM: AdminFeedbackMemory | None = None


def get_feedback_memory() -> AdminFeedbackMemory:
    global _SINGLETON_MEM
    if _SINGLETON_MEM is None:
        _SINGLETON_MEM = AdminFeedbackMemory()
    return _SINGLETON_MEM
