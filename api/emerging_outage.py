"""v4.1 Phase 2 — Admin-Only Emerging Unmapped Outage Watch.

Closes the OOD-quarantine vs unseen-tool/outage blind spot with ZERO spam or PII leakage
to Department Officers:
  - Strictly includes ONLY active `UNASSIGNED` tickets inside the rolling window.
  - Hard-excludes: SECURITY_HOLD / threat-flagged tickets, Stage-2 gibberish/promo-spam,
    and short tickets with < 4 clean alphanumeric normalized tokens.
  - Anti-chaining density clustering: L2-normalized 384-d embeddings, graph edges
    cos(e_i, e_j) >= cos_threshold (0.72), connected components of size >= min_size (3),
    iterative centroid-outlier pruning (cos >= 0.68), AND mean_pairwise_cosine >= 0.70.
  - Deterministic cluster_id = "EMO-" + sha256(sorted_ticket_ids)[:10].
  - Atomic single-transaction promotion into one of the 6 enterprise departments with
    409 Conflict guard on stale/double-click state and immutable HMAC audit logging.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from api.ml_v3.clustering import IncrementalSemanticClusterer
from api.ml_v3.normalizer import normalize_for_ml
from core.embedder import MiniLMEmbedder, deserialize_vector_blob, serialize_vector_blob
from core.pii_masker import mask_text

VALID_TARGET_DEPTS: tuple[str, ...] = (
    "IT_ACCESS",
    "NETWORK",
    "APPLICATION",
    "SECURITY",
    "PAYMENT",
    "NON_IT",
)

STAGE2_BLOCK_CATEGORIES: frozenset[str] = frozenset(
    {
        "EMPTY_OR_NON_TEXT",
        "REPEATED_CHAR_SPAM",
        "REPEATED_WORD_SPAM",
        "KEYBOARD_SMASH",
        "MIXED_GIBBERISH_BODY",
        "TRIVIAL_NOISE",
        "PROMO_SPAM",
    }
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
_STOP_TERMS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "have", "has",
        "had", "not", "but", "you", "your", "our", "all", "can", "will", "just", "been", "into",
        "when", "they", "them", "their", "about", "there", "please", "thank", "thanks", "hello",
        "dear", "team", "regards", "email", "phone", "redacted", "masked", "issue", "help", "need",
        "getting", "after", "since", "today", "unable", "cannot", "working", "also", "very", "more",
    }
)


class EmergingOutageConflictError(RuntimeError):
    """Raised when promoting stale, already-promoted, deleted, or security-held tickets (HTTP 409)."""


def _env_int(name: str, default: int, *, low: int = 1, high: int = 10080) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return max(low, min(high, int(raw)))
    except ValueError:
        return default


def _env_float(name: str, default: float, *, low: float = 0.0, high: float = 1.0) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return max(low, min(high, float(raw)))
    except ValueError:
        return default


def get_emerging_config() -> dict[str, Any]:
    return {
        "window_minutes": _env_int("CP_EMERGING_OUTAGE_WINDOW_MIN", 60, low=5, high=10080),
        "cos_threshold": _env_float("CP_EMERGING_OUTAGE_COS_THRESHOLD", 0.72, low=0.40, high=0.98),
        "min_pairwise_cohesion": _env_float("CP_EMERGING_OUTAGE_MIN_COHESION", 0.70, low=0.40, high=0.98),
        "centroid_floor": _env_float("CP_EMERGING_OUTAGE_CENTROID_FLOOR", 0.68, low=0.40, high=0.98),
        "min_cluster_size": _env_int("CP_EMERGING_OUTAGE_MIN_SIZE", 3, low=2, high=50),
        "min_clean_tokens": 4,
    }


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _l2_unit(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 1e-8 else np.zeros((384,), dtype=np.float32)


def _count_clean_alnum_tokens(text: str) -> int:
    toks = _TOKEN_RE.findall(text or "")
    clean = [t for t in toks if sum(1 for ch in t if ch.isalnum()) >= 2]
    return len(clean)


def _extract_scrubbed_tfidf_terms(texts: list[str], top_k: int = 5) -> list[str]:
    scrubbed = [mask_text(t or "").masked_text for t in texts]
    if not any(s.strip() for s in scrubbed):
        return []
    try:
        vec = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=1,
            max_features=200,
            stop_words=list(_STOP_TERMS),
            token_pattern=r"(?u)\b[A-Za-z0-9][A-Za-z0-9_.-]{1,}\b",
        )
        mat = np.asarray(vec.fit_transform(scrubbed).sum(axis=0)).ravel()
        names = vec.get_feature_names_out()
        order = np.argsort(-mat)
        out: list[str] = []
        for idx in order:
            term = str(names[idx]).strip()
            if not term or "@" in term or term in ("email", "masked"):
                continue
            if mat[idx] <= 0:
                break
            out.append(term)
            if len(out) >= top_k:
                break
        return out
    except Exception:
        return []


def _is_eligible_unmapped_row(row: sqlite3.Row, min_clean_tokens: int) -> tuple[bool, str, str]:
    """Return (eligible, exclusion_reason, normalized_text)."""
    if int(row["security_hold"] or 0) == 1:
        return False, "security_hold", ""
    rmode = str(row["routing_mode"] or "")
    if rmode == "SECURITY_HOLD_ESCALATION":
        return False, "security_hold_mode", ""
    qcat = str(row["quarantine_category"] or "").strip().upper()
    if qcat in STAGE2_BLOCK_CATEGORIES:
        return False, f"stage2:{qcat}", ""

    sig: dict[str, Any] = {}
    try:
        sig = json.loads(str(row["ood_signals_json"] or "{}"))
    except Exception:
        sig = {}
    if str(sig.get("stage1_security") or "").upper() == "HOLD":
        return False, "stage1_security_hold", ""
    if str(sig.get("stage2_hygiene") or "").upper() == "GIBBERISH":
        return False, "stage2_gibberish", ""
    if float(sig.get("promo_spam_score") or 0.0) >= 0.45:
        return False, "promo_spam_score", ""

    subj = str(row["masked_subject"] or "")
    body = str(row["masked_body"] or "")
    norm_txt = str(normalize_for_ml(subj, body).get("normalized_text") or f"{subj} {body}").strip()
    if _count_clean_alnum_tokens(norm_txt) < min_clean_tokens:
        return False, "too_few_tokens", ""
    return True, "ok", norm_txt


def _cluster_id_for_ticket_ids(ticket_ids: list[int]) -> str:
    payload = ",".join(str(x) for x in sorted(int(t) for t in ticket_ids))
    return "EMO-" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:10]


def _mean_pairwise_cosine(mat: np.ndarray) -> float:
    n = mat.shape[0]
    if n < 2:
        return 1.0
    sim = mat @ mat.T
    iu = np.triu_indices(n, k=1)
    return float(np.mean(sim[iu]))


def _prune_component_anti_chaining(
    member_indices: list[int],
    emb_matrix: np.ndarray,
    *,
    min_size: int,
    centroid_floor: float,
    min_pairwise_cohesion: float,
) -> tuple[list[int], float, float] | None:
    """Iteratively prune members below centroid cosine floor, then verify pairwise cohesion."""
    cur = list(member_indices)
    while len(cur) >= min_size:
        sub = emb_matrix[cur]
        cent = _l2_unit(np.mean(sub, axis=0))
        if float(np.linalg.norm(cent)) < 0.5:
            return None
        c_sims = sub @ cent
        worst_pos = int(np.argmin(c_sims))
        worst_sim = float(c_sims[worst_pos])
        if worst_sim >= centroid_floor:
            pair_coh = _mean_pairwise_cosine(sub)
            if pair_coh >= min_pairwise_cohesion:
                return cur, pair_coh, worst_sim
            # Drop the single most distant member and re-check cohesion
            cur.pop(worst_pos)
        else:
            cur.pop(worst_pos)
    return None


def detect_emerging_outages(
    conn: sqlite3.Connection,
    embedder: MiniLMEmbedder | None = None,
    *,
    now_iso: str | None = None,
    window_minutes: int | None = None,
    cos_threshold: float | None = None,
    min_pairwise_cohesion: float | None = None,
    centroid_floor: float | None = None,
    min_cluster_size: int | None = None,
) -> dict[str, Any]:
    """Read-only scan of rolling UNASSIGNED tickets producing anti-chained emerging outage candidates.

    Strictly omits sender_original / raw email addresses from every returned field.
    """
    cfg = get_emerging_config()
    win_min = int(window_minutes if window_minutes is not None else cfg["window_minutes"])
    cos_thr = float(cos_threshold if cos_threshold is not None else cfg["cos_threshold"])
    min_coh = float(min_pairwise_cohesion if min_pairwise_cohesion is not None else cfg["min_pairwise_cohesion"])
    cent_flr = float(centroid_floor if centroid_floor is not None else cfg["centroid_floor"])
    min_sz = int(min_cluster_size if min_cluster_size is not None else cfg["min_cluster_size"])
    min_tok = int(cfg["min_clean_tokens"])

    ref_dt = (
        datetime.strptime(now_iso, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
        if now_iso
        else datetime.now(timezone.utc)
    )
    win_start = (ref_dt - timedelta(minutes=win_min)).strftime("%Y-%m-%d %H:%M:%S")

    # Never select sender_original or sender_masked PII fields!
    meta_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(ticket_enterprise_meta);").fetchall()}
    emb_col_sql = "m.embedding_vec" if "embedding_vec" in meta_cols else "NULL AS embedding_vec"
    ten_sql = "AND COALESCE(m.tenant_id, 'default') = 'default'" if "tenant_id" in meta_cols else ""
    rows = conn.execute(
        f"""
        SELECT m.complaint_id, m.ticket_code, m.final_dept, m.routing_mode, m.ticket_status,
               m.security_hold, m.quarantine_category, m.ood_signals_json, m.received_at,
               {emb_col_sql}, c.masked_subject, c.masked_body
        FROM ticket_enterprise_meta m
        JOIN complaints c ON c.complaint_id = m.complaint_id
        WHERE m.is_deleted = 0
          {ten_sql}
          AND m.final_dept = 'UNASSIGNED'
          AND m.ticket_status NOT IN ('Resolved', 'Closed', 'ROUTED')
          AND m.received_at >= ?
        ORDER BY m.received_at ASC, m.complaint_id ASC;
        """,
        (win_start,),
    ).fetchall()

    eligible_rows: list[sqlite3.Row] = []
    eligible_texts: list[str] = []
    eligible_vecs: list[np.ndarray] = []
    excluded_counts: dict[str, int] = {}

    lazy_indices: list[int] = []
    lazy_texts: list[str] = []

    for row in rows:
        ok, reason, norm_txt = _is_eligible_unmapped_row(row, min_tok)
        if not ok:
            excluded_counts[reason] = excluded_counts.get(reason, 0) + 1
            continue
        vec: np.ndarray | None = None
        blob = row["embedding_vec"]
        if blob is not None and len(blob) == 384 * 4:
            cand = _l2_unit(deserialize_vector_blob(blob))
            if float(np.linalg.norm(cand)) >= 0.5:
                vec = cand
        pos = len(eligible_rows)
        eligible_rows.append(row)
        eligible_texts.append(norm_txt)
        if vec is not None:
            eligible_vecs.append(vec)
        else:
            eligible_vecs.append(np.zeros((384,), dtype=np.float32))
            lazy_indices.append(pos)
            lazy_texts.append(norm_txt)

    if lazy_indices and embedder is not None:
        encoded = np.asarray(embedder.encode(lazy_texts), dtype=np.float32)
        for k, pos in enumerate(lazy_indices):
            eligible_vecs[pos] = _l2_unit(encoded[k])

    # Drop any rows that still have zero-norm vectors (no embedder available)
    valid_pos = [i for i, v in enumerate(eligible_vecs) if float(np.linalg.norm(v)) >= 0.5]
    if len(valid_pos) < min_sz:
        return {
            "clusters": [],
            "count": 0,
            "window_minutes": win_min,
            "scanned_unassigned": len(rows),
            "eligible_count": len(valid_pos),
            "excluded_counts": excluded_counts,
            "thresholds": {
                "cos_threshold": cos_thr,
                "min_pairwise_cohesion": min_coh,
                "centroid_floor": cent_flr,
                "min_cluster_size": min_sz,
            },
        }

    mat = np.vstack([eligible_vecs[i] for i in valid_pos]).astype(np.float32)
    sim = mat @ mat.T
    n = mat.shape[0]
    visited = [False] * n
    components: list[list[int]] = []
    for start in range(n):
        if visited[start]:
            continue
        stack = [start]
        visited[start] = True
        comp: list[int] = []
        while stack:
            u = stack.pop()
            comp.append(u)
            nbrs = np.where(sim[u] >= cos_thr)[0]
            for v in nbrs:
                iv = int(v)
                if not visited[iv]:
                    visited[iv] = True
                    stack.append(iv)
        if len(comp) >= min_sz:
            components.append(comp)

    clusters_out: list[dict[str, Any]] = []
    for comp in components:
        pruned = _prune_component_anti_chaining(
            comp,
            mat,
            min_size=min_sz,
            centroid_floor=cent_flr,
            min_pairwise_cohesion=min_coh,
        )
        if pruned is None:
            continue
        kept_local, pair_coh, min_cent_sim = pruned
        kept_rows = [eligible_rows[valid_pos[i]] for i in kept_local]
        kept_texts = [eligible_texts[valid_pos[i]] for i in kept_local]
        ticket_ids = sorted(int(r["complaint_id"]) for r in kept_rows)
        ticket_codes = [str(r["ticket_code"]) for r in sorted(kept_rows, key=lambda x: int(x["complaint_id"]))]
        cid = _cluster_id_for_ticket_ids(ticket_ids)
        terms = _extract_scrubbed_tfidf_terms(
            [f"{r['masked_subject']} {r['masked_body']}" for r in kept_rows],
            top_k=5,
        )
        label = " / ".join(t.title() for t in terms[:3]) if terms else f"Unmapped Incident ({len(ticket_ids)})"
        samples = [
            {
                "complaint_id": int(r["complaint_id"]),
                "ticket_code": str(r["ticket_code"]),
                "masked_subject": mask_text(str(r["masked_subject"] or "")).masked_text[:120],
                "received_at": str(r["received_at"]),
            }
            for r in sorted(kept_rows, key=lambda x: str(x["received_at"]))[:5]
        ]
        # Defensive PII sanity check: strip any residual '@' inside descriptive fields
        safe_terms = [t for t in terms if "@" not in t][:5]
        clusters_out.append(
            {
                "cluster_id": cid,
                "label": label.replace("@", "[at]"),
                "ticket_count": len(ticket_ids),
                "ticket_ids": ticket_ids,
                "ticket_codes": ticket_codes,
                "mean_pairwise_cosine": round(float(pair_coh), 4),
                "min_centroid_cosine": round(float(min_cent_sim), 4),
                "top_terms": safe_terms,
                "first_seen_at": str(min(str(r["received_at"]) for r in kept_rows)),
                "last_seen_at": str(max(str(r["received_at"]) for r in kept_rows)),
                "window_minutes": win_min,
                "sample_tickets": samples,
            }
        )

    clusters_out.sort(key=lambda c: (-int(c["ticket_count"]), -float(c["mean_pairwise_cosine"]), str(c["cluster_id"])))
    return {
        "clusters": clusters_out,
        "count": len(clusters_out),
        "window_minutes": win_min,
        "scanned_unassigned": len(rows),
        "eligible_count": len(valid_pos),
        "excluded_counts": excluded_counts,
        "thresholds": {
            "cos_threshold": cos_thr,
            "min_pairwise_cohesion": min_coh,
            "centroid_floor": cent_flr,
            "min_cluster_size": min_sz,
        },
    }


def promote_emerging_outage_cluster(
    conn: sqlite3.Connection,
    *,
    cluster_id: str,
    target_department: str,
    ticket_ids: list[int],
    reason: str,
    actor_name: str,
    actor_role: str,
    db_officer_id: int,
    embedder: MiniLMEmbedder,
) -> dict[str, Any]:
    """Atomically promote a verified set of UNASSIGNED tickets inside a single SQLite transaction."""
    from api.enterprise import (
        DEPT_SHORT_NAMES,
        LEGACY_DEPT_MAP,
        evaluate_enterprise_spikes,
        recompute_cluster_counts,
        record_audit_event,
        select_enterprise_sop,
    )
    from api.ml_v3.engine import load_v3_engine

    dept = str(target_department or "").strip().upper()
    if dept not in VALID_TARGET_DEPTS:
        raise ValueError(f"Invalid target_department '{target_department}'. Must be one of {VALID_TARGET_DEPTS}.")
    clean_ids = sorted({int(t) for t in ticket_ids if int(t) > 0})
    if not clean_ids:
        raise ValueError("ticket_ids must be a non-empty list of positive complaint IDs.")

    placeholders = ",".join("?" for _ in clean_ids)
    meta_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(ticket_enterprise_meta);").fetchall()}
    emb_col_sql = "m.embedding_vec" if "embedding_vec" in meta_cols else "NULL AS embedding_vec"
    rows = conn.execute(
        f"""
        SELECT m.complaint_id, m.ticket_code, m.final_dept, m.is_deleted, m.security_hold,
               m.routing_mode, m.priority_level, m.ood_signals_json, {emb_col_sql},
               c.masked_subject, c.masked_body
        FROM ticket_enterprise_meta m
        JOIN complaints c ON c.complaint_id = m.complaint_id
        WHERE m.complaint_id IN ({placeholders});
        """,
        tuple(clean_ids),
    ).fetchall()

    if len(rows) != len(clean_ids):
        found = {int(r["complaint_id"]) for r in rows}
        missing = [tid for tid in clean_ids if tid not in found]
        raise EmergingOutageConflictError(f"Stale or missing tickets in cluster {cluster_id}: {missing}")

    # Strict atomic pre-flight state verification (409 on double-click / promoted / security-held)
    for r in rows:
        if int(r["is_deleted"] or 0) == 1:
            raise EmergingOutageConflictError(f"Ticket {r['ticket_code']} has already been deleted.")
        if str(r["final_dept"]) != "UNASSIGNED":
            raise EmergingOutageConflictError(
                f"Ticket {r['ticket_code']} was already promoted or reassigned to {r['final_dept']}."
            )
        if int(r["security_hold"] or 0) == 1 or str(r["routing_mode"] or "") == "SECURITY_HOLD_ESCALATION":
            raise EmergingOutageConflictError(
                f"Ticket {r['ticket_code']} is under SECURITY_HOLD and cannot be bulk-promoted."
            )
        try:
            sig = json.loads(str(r["ood_signals_json"] or "{}"))
            if str(sig.get("stage1_security") or "").upper() == "HOLD":
                raise EmergingOutageConflictError(
                    f"Ticket {r['ticket_code']} is flagged by Stage-1 Security Firewall."
                )
        except EmergingOutageConflictError:
            raise
        except Exception:
            pass

    now_iso = _utc_now_iso()
    v3_eng = load_v3_engine(embedder)
    clusterer = IncrementalSemanticClusterer(threshold=0.62)
    promoted_codes: list[str] = []

    for r in rows:
        cid = int(r["complaint_id"])
        tcode = str(r["ticket_code"])
        subj = str(r["masked_subject"] or "")
        body = str(r["masked_body"] or "")
        prio = str(r["priority_level"] or "P3")
        if prio not in ("P1", "P2", "P3", "P4"):
            prio = "P3"

        blob = r["embedding_vec"]
        if blob is not None and len(blob) == 384 * 4:
            vec = _l2_unit(deserialize_vector_blob(blob))
        else:
            vec = _l2_unit(np.asarray(embedder.encode([f"{subj} {body}"])[0], dtype=np.float32))

        if v3_eng is not None:
            new_sop = v3_eng.select_sop(dept, f"{subj} {body}", vec, security_hold=False, priority_level=prio)
        else:
            new_sop = select_enterprise_sop(dept, f"{subj} {body}", security_hold=False, priority_level=prio)

        c_key, c_label, c_kws, _cc, c_sim = clusterer.assign(
            conn,
            department=dept,
            subject=subj,
            body=body,
            embedding=vec,
            priority_level=prio,
            now_iso=now_iso,
        )
        t_status = "Security Hold" if new_sop.get("security_hold") else "ROUTED"
        conn.execute(
            """
            UPDATE ticket_enterprise_meta
            SET final_dept = ?, priority_level = ?, routing_status = 'AUTO_ROUTED',
                routing_mode = 'ADMIN_OVERRIDDEN', ticket_status = ?,
                cluster_key = ?, cluster_label = ?, cluster_keywords_json = ?,
                sop_id = ?, sop_version = ?, sop_decision = ?, sop_citations_json = ?,
                sop_preconditions_json = ?, sop_verification_json = ?, sop_rollback_json = ?,
                sla_target_minutes = ?, security_hold = ?, nearest_centroid_cos = ?,
                quarantine_category = '', quarantine_reason = '', embedding_vec = ?, updated_at = ?
            WHERE complaint_id = ?;
            """,
            (
                dept,
                prio,
                t_status,
                c_key,
                c_label,
                json.dumps(c_kws),
                new_sop.get("sop_id"),
                new_sop.get("sop_version"),
                new_sop.get("sop_decision"),
                json.dumps(new_sop.get("sop_citations") or []),
                json.dumps(new_sop.get("sop_preconditions") or []),
                json.dumps(new_sop.get("sop_verification_steps") or []),
                json.dumps(new_sop.get("sop_rollback_steps") or []),
                int(new_sop.get("sla_target_minutes") or 240),
                1 if new_sop.get("security_hold") else 0,
                round(float(c_sim), 4),
                serialize_vector_blob(vec),
                now_iso,
                cid,
            ),
        )
        conn.execute(
            """
            UPDATE complaints
            SET final_dept = ?, priority_level = ?, routing_status = 'AUTO_ROUTED', updated_at = ?
            WHERE complaint_id = ?;
            """,
            (LEGACY_DEPT_MAP[dept], prio, now_iso, cid),
        )
        conn.execute(
            """
            UPDATE reply_drafts
            SET draft_mode = 'TEMPLATE_GROUNDED', draft_text = ?, similarity_score = ?
            WHERE complaint_id = ? AND officer_approved = 0;
            """,
            (str(new_sop.get("draft_text") or ""), round(float(c_sim), 4), cid),
        )
        conn.execute(
            """
            INSERT INTO audit_logs (complaint_id, officer_id, action_type, old_value, new_value, reason, timestamp)
            VALUES (?, ?, 'DEPT_OVERRIDE', 'dept=UNASSIGNED', ?, ?, ?);
            """,
            (cid, int(db_officer_id), f"dept={dept}|cluster={cluster_id}", reason, now_iso),
        )
        promoted_codes.append(tcode)

    recompute_cluster_counts(conn)
    evaluate_enterprise_spikes(conn, now_iso=now_iso)
    ev_id = record_audit_event(
        conn,
        actor_name=actor_name,
        actor_role=actor_role,
        event_type="EMERGING_OUTAGE_PROMOTED",
        target_id=str(cluster_id),
        target_dept=dept,
        outcome="SUCCESS",
        summary=(
            f"{actor_name} promoted emerging outage {cluster_id} ({len(promoted_codes)} tickets: "
            f"{', '.join(promoted_codes[:5])}) to {DEPT_SHORT_NAMES.get(dept, dept)} — {reason}"
        ),
        metadata={
            "cluster_id": str(cluster_id),
            "target_department": dept,
            "ticket_ids": clean_ids,
            "ticket_codes": promoted_codes,
            "reason": reason[:300],
        },
        reversible=False,
        timestamp=now_iso,
    )
    return {
        "promoted": True,
        "cluster_id": str(cluster_id),
        "target_department": dept,
        "promoted_count": len(promoted_codes),
        "ticket_ids": clean_ids,
        "ticket_codes": promoted_codes,
        "audit_event_id": ev_id,
    }
