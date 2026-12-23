"""4-layer anti-poisoning closed-loop shadow-eval auto-retrainer & post-promotion rollback watchdog."""

from __future__ import annotations

import math
import numbers
import re
import sqlite3
import tempfile
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import brier_score_loss, f1_score

from config.settings import IT_DEPARTMENTS
from core.classifier import ITDepartmentClassifier
from core.drift_monitor import (
    DRIFT_STATUS_HEALTHY,
    DRIFT_STATUS_INSUFFICIENT,
    DRIFT_STATUS_OUTAGE_SKEW,
    DRIFT_STATUS_RETRAIN_CONFIRMED,
    DriftReport,
)
from core.embedder import MiniLMEmbedder, format_email_for_embedding, validate_unit_embeddings
from core.model_registry import ModelRegistry
from core.priority import (
    DEFAULT_ASYMMETRIC_COST_MATRIX,
    DEFAULT_PRIORITY_CONFIG_PATH,
    PRIORITY_LEVELS,
    PRIORITY_TO_IDX,
    PriorityEngine,
    PriorityThresholds,
    SemanticPriorityScorer,
    calibrate_priority_fusion_on_val,
    compute_priority_metrics,
    tune_semantic_priority_cv,
)
from core.seeds import DEFAULT_SEED

_RAW_CANARY_RE = re.compile(
    r"(?:\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    r"|\beyJ[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]{6,}\b"
    r"|\b(?:AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{20,})\b)"
)
_WS_RE = re.compile(r"\s+")


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    if obj is None or isinstance(obj, str):
        return obj
    return str(obj)


@dataclass(frozen=True)
class RetrainPolicy:
    """Validated anti-poisoning, shadow non-regression, cooldown & watchdog thresholds."""

    min_override_samples: int = 15
    min_distinct_officers: int = 2
    max_single_officer_share: float = 0.70
    min_distinct_classes: int = 2
    max_conflict_duplicate_rate: float = 0.15
    override_sample_weight: float = 2.0
    max_override_effective_weight_share: float = 0.20
    min_cooldown_minutes: int = 60
    max_overfit_gap: float = 0.14
    max_metric_regression: float = 0.005
    max_per_class_recall_regression: float = 0.05
    max_cost_regression: float = 0.05
    require_label_shuffle_collapse: bool = True
    require_canary_smoke_pass: bool = True
    max_artifact_bytes: int = 200 * 1024
    post_promote_override_rollback_threshold: float = 0.25
    post_promote_atc_drop_rollback_threshold: float = 0.12
    seed: int = DEFAULT_SEED

    def __post_init__(self) -> None:
        if isinstance(self.min_override_samples, bool) or self.min_override_samples < 5:
            raise ValueError("min_override_samples must be >= 5.")
        if isinstance(self.min_distinct_officers, bool) or self.min_distinct_officers < 1:
            raise ValueError("min_distinct_officers must be >= 1.")
        if not (0.4 < float(self.max_single_officer_share) <= 1.0):
            raise ValueError("max_single_officer_share must lie in (0.4, 1.0].")
        if self.min_distinct_classes < 2:
            raise ValueError("min_distinct_classes must be >= 2.")
        if not (0.0 <= float(self.max_conflict_duplicate_rate) <= 0.5):
            raise ValueError("max_conflict_duplicate_rate must lie in [0.0, 0.5].")
        if not (1.0 <= float(self.override_sample_weight) <= 5.0):
            raise ValueError("override_sample_weight must lie in [1.0, 5.0].")
        if not (0.0 < float(self.max_override_effective_weight_share) <= 0.5):
            raise ValueError("max_override_effective_weight_share must lie in (0.0, 0.5].")
        if self.min_cooldown_minutes < 0:
            raise ValueError("min_cooldown_minutes must be >= 0.")
        if float(self.max_overfit_gap) <= 0.0:
            raise ValueError("max_overfit_gap must be > 0.0.")
        if float(self.max_metric_regression) < 0.0 or float(self.max_per_class_recall_regression) < 0.0:
            raise ValueError("Regression tolerances must be >= 0.0.")
        if float(self.max_cost_regression) < 0.0:
            raise ValueError("max_cost_regression must be >= 0.0.")
        if not (0.0 < float(self.post_promote_override_rollback_threshold) <= 1.0):
            raise ValueError("post_promote_override_rollback_threshold must lie in (0.0, 1.0].")
        if not (0.0 < float(self.post_promote_atc_drop_rollback_threshold) <= 1.0):
            raise ValueError("post_promote_atc_drop_rollback_threshold must lie in (0.0, 1.0].")


@dataclass(frozen=True)
class FeedbackHarvestResult:
    n_raw_rows: int
    n_clean_rows: int
    n_quarantined_conflicts: int
    conflict_rate: float
    n_distinct_officers: int
    officer_counts: dict[str, int]
    max_officer_share: float
    class_counts: dict[str, int]
    effective_override_weight: float
    poisoning_guard_passed: bool
    rejection_reasons: tuple[str, ...]
    masked_texts: tuple[str, ...]
    corrected_labels: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(
            {
                "n_raw_rows": self.n_raw_rows,
                "n_clean_rows": self.n_clean_rows,
                "n_quarantined_conflicts": self.n_quarantined_conflicts,
                "conflict_rate": round(self.conflict_rate, 6),
                "n_distinct_officers": self.n_distinct_officers,
                "officer_counts": dict(self.officer_counts),
                "max_officer_share": round(self.max_officer_share, 6),
                "class_counts": dict(self.class_counts),
                "effective_override_weight": round(self.effective_override_weight, 6),
                "poisoning_guard_passed": self.poisoning_guard_passed,
                "rejection_reasons": list(self.rejection_reasons),
            }
        )


@dataclass(frozen=True)
class ShadowEvalVerdict:
    target_component: str
    retrain_scope: str
    shadow_passed: bool
    promoted: bool
    gate_checks: dict[str, bool]
    canary_checks: dict[str, bool]
    per_class_deltas: dict[str, float]
    rejection_reasons: tuple[str, ...]
    champion_metrics: dict[str, Any]
    candidate_metrics: dict[str, Any]
    metric_deltas: dict[str, float]
    label_shuffle_collapsed: bool
    artifact_size_bytes: int
    promotion_receipt: dict[str, Any] | None
    created_utc: str

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(
            {
                "target_component": self.target_component,
                "retrain_scope": self.retrain_scope,
                "shadow_passed": self.shadow_passed,
                "promoted": self.promoted,
                "gate_checks": dict(self.gate_checks),
                "canary_checks": dict(self.canary_checks),
                "per_class_deltas": dict(self.per_class_deltas),
                "rejection_reasons": list(self.rejection_reasons),
                "champion_metrics": dict(self.champion_metrics),
                "candidate_metrics": dict(self.candidate_metrics),
                "metric_deltas": dict(self.metric_deltas),
                "label_shuffle_collapsed": self.label_shuffle_collapsed,
                "artifact_size_bytes": self.artifact_size_bytes,
                "promotion_receipt": self.promotion_receipt,
                "created_utc": self.created_utc,
            }
        )


@dataclass(frozen=True)
class WatchdogHealthDecision:
    healthy: bool
    auto_rollback_triggered: bool
    trigger_reasons: tuple[str, ...]
    rollback_receipt: dict[str, Any] | None

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(
            {
                "healthy": self.healthy,
                "auto_rollback_triggered": self.auto_rollback_triggered,
                "trigger_reasons": list(self.trigger_reasons),
                "rollback_receipt": self.rollback_receipt,
            }
        )


CANARY_DEPT_PROBES: tuple[tuple[str, str, str], ...] = (
    ("canary_dept_access", "AD password locked", "My corporate Active Directory domain password expired and account is locked out."),
    ("canary_dept_network", "VPN tunnel drop", "Cisco AnyConnect VPN disconnects every 2 minutes with DNS resolution timeout."),
    ("canary_dept_app", "ORA-01017 deadlock", "Production Oracle ERP billing service throws ORA-01017 database crash error."),
)

CANARY_PRIO_PROBES: tuple[tuple[str, str, frozenset[str]], ...] = (
    ("canary_prio_ransomware", "Ransomware breach", frozenset({"P1", "P2"})),
    ("canary_prio_outage", "Entire company production outage impacting all users", frozenset({"P1", "P2"})),
    ("canary_prio_cosmetic", "Minor cosmetic font spacing question in internal wiki", frozenset({"P2", "P3", "P4"})),
)


class ClosedLoopShadowRetrainer:
    """Anti-poisoning feedback harvester, shadow-eval retrainer & post-promotion watchdog."""

    def __init__(self, policy: RetrainPolicy | None = None) -> None:
        self.policy: RetrainPolicy = RetrainPolicy() if policy is None else policy

    def harvest_verified_overrides_from_sqlite(
        self,
        conn: sqlite3.Connection,
        *,
        target: str = "department",
        n_base_train: int = 1050,
    ) -> FeedbackHarvestResult:
        """4-layer poisoning-hardened feedback harvest from schema.sql feedback_queue + audit_logs."""
        p = self.policy
        valid_labels = set(IT_DEPARTMENTS) if target == "department" else set(PRIORITY_LEVELS)

        raw_entries: list[tuple[str, str, str]] = []
        if target == "department":
            fq_rows = conn.execute(
                """
                SELECT c.masked_subject, c.masked_body, f.officer_id, f.corrected_dept AS label
                FROM feedback_queue f
                JOIN complaints c ON f.complaint_id = c.complaint_id
                WHERE f.corrected_dept IS NOT NULL AND f.used_for_retraining = 0
                """
            ).fetchall()
            for r in fq_rows:
                raw_entries.append((format_email_for_embedding(r["masked_subject"], r["masked_body"]), str(r["officer_id"]), str(r["label"]).strip()))
            al_rows = conn.execute(
                """
                SELECT c.masked_subject, c.masked_body, a.officer_id, a.new_value AS label
                FROM audit_logs a
                JOIN complaints c ON a.complaint_id = c.complaint_id
                WHERE UPPER(a.action_type) LIKE '%OVERRIDE%' AND a.new_value IS NOT NULL
                """
            ).fetchall()
            for r in al_rows:
                raw_entries.append((format_email_for_embedding(r["masked_subject"], r["masked_body"]), str(r["officer_id"]), str(r["label"]).strip()))
        else:
            fq_rows = conn.execute(
                """
                SELECT c.masked_subject, c.masked_body, f.officer_id, f.corrected_priority AS label
                FROM feedback_queue f
                JOIN complaints c ON f.complaint_id = c.complaint_id
                WHERE f.corrected_priority IS NOT NULL AND f.used_for_retraining = 0
                """
            ).fetchall()
            for r in fq_rows:
                raw_entries.append((format_email_for_embedding(r["masked_subject"], r["masked_body"]), str(r["officer_id"]), str(r["label"]).strip()))

        n_raw = len(raw_entries)
        reasons: list[str] = []

        # Layer 1: Label validity & raw PII sanity filter
        pii_clean: list[tuple[str, str, str]] = []
        pii_violations = 0
        for txt, oid, lbl in raw_entries:
            if lbl not in valid_labels or not txt.strip():
                continue
            if _RAW_CANARY_RE.search(txt):
                pii_violations += 1
                continue
            pii_clean.append((txt, oid, lbl))
        if pii_violations > 0:
            reasons.append(f"raw_pii_detected:{pii_violations}")

        # Layer 2: Contradictory duplicate quarantine
        by_norm: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
        for txt, oid, lbl in pii_clean:
            nk = _WS_RE.sub(" ", txt.strip().lower())
            by_norm[nk].append((txt, oid, lbl))

        clean_rows: list[tuple[str, str, str]] = []
        n_quarantined = 0
        for grp in by_norm.values():
            distinct_lbls = {g[2] for g in grp}
            if len(distinct_lbls) > 1:
                n_quarantined += len(grp)
            else:
                clean_rows.extend(grp)
        conflict_rate = float(n_quarantined / max(1, len(pii_clean))) if pii_clean else 0.0
        if conflict_rate > p.max_conflict_duplicate_rate:
            reasons.append(f"conflict_rate_exceeded:{conflict_rate:.3f}>{p.max_conflict_duplicate_rate:.3f}")

        # Layer 3: Multi-officer consensus & class diversity
        n_clean = len(clean_rows)
        off_counts = Counter(r[1] for r in clean_rows)
        cls_counts = Counter(r[2] for r in clean_rows)
        n_off = len(off_counts)
        max_share = float(max(off_counts.values()) / n_clean) if n_clean > 0 else 1.0

        if n_clean < p.min_override_samples:
            reasons.append(f"insufficient_samples:{n_clean}<{p.min_override_samples}")
        if n_off < p.min_distinct_officers:
            reasons.append(f"insufficient_distinct_officers:{n_off}<{p.min_distinct_officers}")
        if n_clean > 0 and max_share > p.max_single_officer_share:
            reasons.append(f"single_officer_monopoly:{max_share:.3f}>{p.max_single_officer_share:.3f}")
        if len(cls_counts) < p.min_distinct_classes:
            reasons.append(f"insufficient_distinct_classes:{len(cls_counts)}<{p.min_distinct_classes}")

        # Layer 4: Bounded effective override weight share (prevents catastrophic forgetting)
        if n_clean > 0 and n_base_train > 0:
            max_w_ratio = p.max_override_effective_weight_share / (1.0 - p.max_override_effective_weight_share)
            cap_w = max_w_ratio * (float(n_base_train) / float(n_clean))
            eff_weight = float(min(p.override_sample_weight, cap_w))
        else:
            eff_weight = float(p.override_sample_weight)

        return FeedbackHarvestResult(
            n_raw_rows=n_raw,
            n_clean_rows=n_clean,
            n_quarantined_conflicts=n_quarantined,
            conflict_rate=conflict_rate,
            n_distinct_officers=n_off,
            officer_counts={str(k): int(v) for k, v in sorted(off_counts.items())},
            max_officer_share=max_share,
            class_counts={str(k): int(v) for k, v in sorted(cls_counts.items())},
            effective_override_weight=eff_weight,
            poisoning_guard_passed=(len(reasons) == 0),
            rejection_reasons=tuple(reasons),
            masked_texts=tuple(r[0] for r in clean_rows),
            corrected_labels=tuple(r[2] for r in clean_rows),
        )

    def check_cooldown_allowed(
        self,
        registry: ModelRegistry,
        bundle_name: str,
        now_utc: datetime | None = None,
    ) -> tuple[bool, str | None]:
        if self.policy.min_cooldown_minutes <= 0:
            return True, None
        active = registry.get_active_bundle(bundle_name)
        if active is None or active.parent_bundle_id is None:
            return True, None
        now = datetime.now(timezone.utc) if now_utc is None else now_utc
        last_dt = datetime.fromisoformat(active.created_utc.replace("Z", "+00:00"))
        if last_dt.tzinfo is None:
            last_dt = last_dt.replace(tzinfo=timezone.utc)
        elapsed_min = (now - last_dt).total_seconds() / 60.0
        if elapsed_min < float(self.policy.min_cooldown_minutes):
            return False, f"cooldown_active:{elapsed_min:.1f}m<{self.policy.min_cooldown_minutes}m"
        return True, None

    def run_canary_smoke_suite(
        self,
        *,
        embedder: MiniLMEmbedder,
        priority_engine: PriorityEngine | None = None,
        classifier: ITDepartmentClassifier | None = None,
    ) -> dict[str, bool]:
        checks: dict[str, bool] = {}
        if priority_engine is not None:
            for cid, text, allowed in CANARY_PRIO_PROBES:
                vec = embedder.encode([text])[0]
                pa = priority_engine.score_email(text, text, embedding=vec, mode="HYBRID", apply_hard_floors=True)
                checks[cid] = bool(pa.priority_level in allowed)
        if classifier is not None:
            for cid, subj, body in CANARY_DEPT_PROBES:
                expected = "IT_ACCESS" if "access" in cid else ("NETWORK" if "network" in cid else "APPLICATION")
                vec = embedder.encode([format_email_for_embedding(subj, body)])[0]
                probs = classifier.predict_proba_dict(vec)
                top = max(probs.items(), key=lambda kv: kv[1])[0]
                checks[cid] = bool(top == expected)
        return checks

    def shadow_retrain_priority_bundle(
        self,
        *,
        X_train: np.ndarray,
        y_train: Sequence[str],
        X_val: np.ndarray,
        y_val: Sequence[str],
        val_subjects: Sequence[str],
        val_bodies: Sequence[str],
        champion_scorer: SemanticPriorityScorer,
        champion_thresholds: PriorityThresholds,
        registry: ModelRegistry,
        live_scorer_path: Path | str,
        live_config_path: Path | str,
        embedder: MiniLMEmbedder,
        priority_rules_path: Path | str = DEFAULT_PRIORITY_CONFIG_PATH,
        c_grid: Sequence[float] = (0.02, 0.05, 0.1, 0.25, 0.5, 1.0),
        pca_grid: Sequence[int] = (24, 48, 64),
        class_weight_grid: Sequence[str | None] = ("balanced", None),
        n_oob_resamples: int = 100,
        auto_promote: bool = True,
        sqlite_db_path: Path | str | None = None,
        conn: sqlite3.Connection | None = None,
        bundle_name: str = "priority_bundle",
    ) -> tuple[ShadowEvalVerdict, SemanticPriorityScorer, PriorityThresholds, dict[str, Any]]:
        """3-architecture CV tournament + OOB threshold calibration + ACID bundle shadow promotion."""
        p = self.policy
        rules_eng = PriorityEngine(config_path=priority_rules_path, semantic_scorer=None)
        cost_mat = rules_eng.cost_matrix
        val_rules_res = rules_eng.score_batch(val_subjects, val_bodies, mode="RULES_ONLY", apply_hard_floors=True)
        val_rule_scores = [float(a.rule_subtotal) for a in val_rules_res]
        val_floors: list[str | None] = []
        for a in val_rules_res:
            tags = {m.tag for m in a.matched_rules}
            if a.deescalation_active:
                val_floors.append(None)
            elif "SECURITY_BREACH" in tags:
                val_floors.append(rules_eng.hard_floor_policies["security_breach_floor"])
            elif "TOTAL_OUTAGE" in tags and "ENTERPRISE_BLAST" in tags:
                val_floors.append(rules_eng.hard_floor_policies["outage_plus_enterprise_blast_floor"])
            else:
                val_floors.append(None)

        # Champion evaluation on val
        ch_eng = PriorityEngine(priority_rules_path, semantic_scorer=champion_scorer, thresholds_override=champion_thresholds)
        ch_preds = [a.priority_level for a in ch_eng.score_batch(val_subjects, val_bodies, embeddings=X_val, mode="HYBRID", apply_hard_floors=True)]
        ch_m = compute_priority_metrics(y_val, ch_preds, cost_matrix=cost_mat)
        ch_tr_p = champion_scorer.predict_proba_matrix(X_train)
        ch_tr_preds = [PRIORITY_LEVELS[int(np.argmax(ch_tr_p[i]))] for i in range(len(y_train))]
        ch_tr_m = compute_priority_metrics(y_train, ch_tr_preds, cost_matrix=cost_mat)
        ch_ev_p = champion_scorer.predict_proba_matrix(X_val)
        ch_ev_ml = compute_priority_metrics(y_val, [PRIORITY_LEVELS[int(np.argmax(ch_ev_p[i]))] for i in range(len(y_val))], cost_matrix=cost_mat)

        # Candidate CV tournament strictly on train
        cand_scorer, cv_df, cv_summary = tune_semantic_priority_cv(
            X_train,
            y_train,
            c_grid=c_grid,
            pca_grid=pca_grid,
            class_weight_grid=class_weight_grid,
            cost_matrix=cost_mat,
            seed=p.seed,
        )
        cand_ml_scores = [float(cand_scorer.predict_one(X_val[i])[1]) for i in range(len(X_val))]
        cand_th, _ = calibrate_priority_fusion_on_val(
            rule_scores=val_rule_scores,
            ml_scores=cand_ml_scores,
            hard_floors=val_floors,
            y_true=y_val,
            cost_matrix=cost_mat,
            config_version=f"e7_priority_{cand_scorer.architecture}_v1",
        )
        cand_eng = PriorityEngine(priority_rules_path, semantic_scorer=cand_scorer, thresholds_override=cand_th)
        cand_preds = [a.priority_level for a in cand_eng.score_batch(val_subjects, val_bodies, embeddings=X_val, mode="HYBRID", apply_hard_floors=True)]
        cand_m = compute_priority_metrics(y_val, cand_preds, cost_matrix=cost_mat)

        cand_tr_p = cand_scorer.predict_proba_matrix(X_train)
        cand_tr_m = compute_priority_metrics(y_train, [PRIORITY_LEVELS[int(np.argmax(cand_tr_p[i]))] for i in range(len(y_train))], cost_matrix=cost_mat)
        cand_ev_p = cand_scorer.predict_proba_matrix(X_val)
        cand_ev_ml = compute_priority_metrics(y_val, [PRIORITY_LEVELS[int(np.argmax(cand_ev_p[i]))] for i in range(len(y_val))], cost_matrix=cost_mat)
        cand_gap = float(cand_tr_m["macro_f1"] - cand_ev_ml["macro_f1"])

        # Label-shuffle sanity check (seed=999)
        rng_sh = np.random.default_rng(999)
        y_shuf = [str(y_train[int(i)]) for i in rng_sh.permutation(len(y_train))]
        shuf_sc = SemanticPriorityScorer(
            C=cand_scorer.C,
            seed=999,
            architecture=cand_scorer.architecture,
            pca_components=cand_scorer.pca_components,
            class_weight=cand_scorer.class_weight,
        ).fit(X_train, y_shuf)
        sh_p = shuf_sc.predict_proba_matrix(X_val)
        sh_m = compute_priority_metrics(y_val, [PRIORITY_LEVELS[int(np.argmax(sh_p[i]))] for i in range(len(y_val))], cost_matrix=cost_mat)
        shuffle_collapsed = bool(sh_m["qwk"] < 0.15 and sh_m["macro_f1"] < 0.40)

        # 100-resample OOB optimism audit for candidate thresholds
        oob_in_qwks: list[float] = []
        oob_out_qwks: list[float] = []
        if n_oob_resamples > 0 and len(y_val) >= 12:
            rng_oob = np.random.default_rng(p.seed)
            n_ev = len(y_val)
            for _ in range(int(n_oob_resamples)):
                in_i = rng_oob.integers(0, n_ev, size=n_ev)
                in_s = set(in_i.tolist())
                oob_i = [j for j in range(n_ev) if j not in in_s]
                in_y = [str(y_val[int(j)]) for j in in_i]
                if len(oob_i) < 5 or len(set(in_y)) < 2:
                    continue
                th_b, _ = calibrate_priority_fusion_on_val(
                    rule_scores=[val_rule_scores[int(j)] for j in in_i],
                    ml_scores=[cand_ml_scores[int(j)] for j in in_i],
                    hard_floors=[val_floors[int(j)] for j in in_i],
                    y_true=in_y,
                    cost_matrix=cost_mat,
                    weight_grid=(0.0, 0.3, 0.5, 0.7, 1.0),
                )

                def _sc_idx(idxs: Sequence[int]) -> list[str]:
                    out_p: list[str] = []
                    for jj in idxs:
                        s_v = float(np.clip(th_b.w_rule * val_rule_scores[int(jj)] + th_b.w_ml * cand_ml_scores[int(jj)], 0.0, 100.0))
                        lv = "P1" if s_v >= th_b.p1_min else ("P2" if s_v >= th_b.p2_min else ("P3" if s_v >= th_b.p3_min else "P4"))
                        fl = val_floors[int(jj)]
                        if fl is not None and PRIORITY_TO_IDX[fl] < PRIORITY_TO_IDX[lv]:
                            lv = fl
                        out_p.append(lv)
                    return out_p

                oob_in_qwks.append(float(compute_priority_metrics(in_y, _sc_idx(in_i.tolist()), cost_matrix=cost_mat)["qwk"]))
                oob_out_qwks.append(float(compute_priority_metrics([str(y_val[j]) for j in oob_i], _sc_idx(oob_i), cost_matrix=cost_mat)["qwk"]))

        oob_info = _json_safe(
            {
                "n_resamples": len(oob_in_qwks),
                "mean_in_qwk": float(np.mean(oob_in_qwks)) if oob_in_qwks else None,
                "mean_oob_qwk": float(np.mean(oob_out_qwks)) if oob_out_qwks else None,
                "qwk_optimism_gap": float(np.mean(oob_in_qwks) - np.mean(oob_out_qwks)) if oob_in_qwks else 0.0,
            }
        )

        canary_ok = self.run_canary_smoke_suite(embedder=embedder, priority_engine=cand_eng)
        cooldown_ok, cooldown_reason = self.check_cooldown_allowed(registry, bundle_name)

        with tempfile.TemporaryDirectory(prefix="cp_shadow_prio_") as td:
            c_sc_p = Path(td) / "e6_priority_scorer.joblib"
            c_th_p = Path(td) / "e6_priority_config.json"
            cand_scorer.save(c_sc_p)
            cand_th.save_json(c_th_p)
            sc_sz = int(c_sc_p.stat().st_size)

            gate_checks = {
                "overfit_gap_ok": bool(cand_gap <= p.max_overfit_gap),
                "qwk_non_regression": bool(cand_m["qwk"] >= ch_m["qwk"] - p.max_metric_regression),
                "sla_cost_non_regression": bool(cand_m["expected_sla_cost"] <= ch_m["expected_sla_cost"] + p.max_cost_regression),
                "p1_recall_non_regression": bool(cand_m["p1_recall"] >= ch_m["p1_recall"] - p.max_per_class_recall_regression),
                "label_shuffle_collapsed": shuffle_collapsed if p.require_label_shuffle_collapse else True,
                "canary_smoke_pass": all(canary_ok.values()) if p.require_canary_smoke_pass else True,
                "cooldown_ok": cooldown_ok,
                "size_under_200kb": bool(sc_sz < p.max_artifact_bytes),
            }
            shadow_passed = all(gate_checks.values())
            rej_reasons = [k for k, v in gate_checks.items() if not v]
            if cooldown_reason is not None:
                rej_reasons.append(cooldown_reason)

            promo_rec: dict[str, Any] | None = None
            promoted = False
            if shadow_passed and auto_promote:
                receipt = registry.promote_bundle(
                    bundle_name,
                    candidate_paths_by_key={"scorer": c_sc_p, "config": c_th_p},
                    live_paths_by_key={"scorer": Path(live_scorer_path), "config": Path(live_config_path)},
                    metrics={"val_qwk": cand_m["qwk"], "val_macro_f1": cand_m["macro_f1"], "train_val_f1_gap": cand_gap, "val_sla_cost": cand_m["expected_sla_cost"]},
                    promoted_by="shadow_retrainer",
                    reason=f"priority_shadow_upgrade:{cand_scorer.architecture}",
                    sqlite_db_path=sqlite_db_path,
                    conn=conn,
                    max_size_bytes=p.max_artifact_bytes,
                )
                promo_rec = receipt.to_dict()
                promoted = True

        verdict = ShadowEvalVerdict(
            target_component="priority_bundle",
            retrain_scope="FULL_PIPELINE_RETRAIN",
            shadow_passed=shadow_passed,
            promoted=promoted,
            gate_checks=gate_checks,
            canary_checks=canary_ok,
            per_class_deltas={"p1_recall": round(float(cand_m["p1_recall"] - ch_m["p1_recall"]), 4)},
            rejection_reasons=tuple(rej_reasons),
            champion_metrics={"val_qwk": ch_m["qwk"], "val_macro_f1": ch_m["macro_f1"], "val_sla_cost": ch_m["expected_sla_cost"], "p1_recall": ch_m["p1_recall"], "ml_train_f1": ch_tr_m["macro_f1"], "ml_val_f1": ch_ev_ml["macro_f1"], "ml_train_val_gap": ch_tr_m["macro_f1"] - ch_ev_ml["macro_f1"]},
            candidate_metrics={"val_qwk": cand_m["qwk"], "val_macro_f1": cand_m["macro_f1"], "val_sla_cost": cand_m["expected_sla_cost"], "p1_recall": cand_m["p1_recall"], "ml_train_f1": cand_tr_m["macro_f1"], "ml_val_f1": cand_ev_ml["macro_f1"], "ml_train_val_gap": cand_gap, "architecture": cand_scorer.architecture, "C": cand_scorer.C, "pca_components": cand_scorer.pca_components},
            metric_deltas={"qwk_delta": round(float(cand_m["qwk"] - ch_m["qwk"]), 4), "sla_cost_delta": round(float(cand_m["expected_sla_cost"] - ch_m["expected_sla_cost"]), 4), "gap_delta": round(float(cand_gap - (ch_tr_m["macro_f1"] - ch_ev_ml["macro_f1"])), 4)},
            label_shuffle_collapsed=shuffle_collapsed,
            artifact_size_bytes=sc_sz,
            promotion_receipt=promo_rec,
            created_utc=datetime.now(timezone.utc).isoformat(),
        )
        extras = {
            "cv_df": cv_df,
            "cv_summary": cv_summary,
            "oob_audit": oob_info,
            "shuffled_qwk": float(sh_m["qwk"]),
            "shuffled_macro_f1": float(sh_m["macro_f1"]),
        }
        return verdict, cand_scorer, cand_th, extras

    def shadow_retrain_department_classifier(
        self,
        *,
        X_train: np.ndarray,
        y_train: Sequence[str],
        X_val: np.ndarray,
        y_val: Sequence[str],
        champion_clf: ITDepartmentClassifier,
        registry: ModelRegistry,
        live_artifact_path: Path | str,
        embedder: MiniLMEmbedder,
        override_embeddings: np.ndarray | None = None,
        override_labels: Sequence[str] | None = None,
        override_weight: float = 1.0,
        model_type: str = "linear_svm_platt",
        auto_promote: bool = True,
        sqlite_db_path: Path | str | None = None,
        conn: sqlite3.Connection | None = None,
        bundle_name: str = "classifier_bundle",
    ) -> ShadowEvalVerdict:
        """Shadow-retrain 3-department classifier enforcing per-department recall non-regression."""
        p = self.policy
        y_tr = [str(v) for v in y_train]
        y_va = [str(v) for v in y_val]
        X_tr = validate_unit_embeddings(X_train, len(y_tr))
        X_va = validate_unit_embeddings(X_val, len(y_va))

        if override_embeddings is not None and override_labels is not None and len(override_labels) > 0:
            X_ov = validate_unit_embeddings(override_embeddings, len(override_labels))
            y_ov = [str(v) for v in override_labels]
            reps = max(1, int(round(float(override_weight))))
            X_comb = np.vstack([X_tr] + [X_ov] * reps)
            y_comb = y_tr + y_ov * reps
        else:
            X_comb, y_comb = X_tr, y_tr

        cand_clf = ITDepartmentClassifier(model_type=model_type, C=champion_clf.C, cv_folds=3, seed=p.seed).fit(X_comb, y_comb)

        def _cls_metrics(clf: ITDepartmentClassifier, X_m: np.ndarray, y_m: Sequence[str]) -> dict[str, Any]:
            probs = clf.predict_proba(X_m)
            preds = [IT_DEPARTMENTS[int(np.argmax(probs[i]))] for i in range(len(y_m))]
            f1 = float(f1_score(y_m, preds, labels=list(IT_DEPARTMENTS), average="macro", zero_division=0))
            per_d_rec: dict[str, float] = {}
            for d in IT_DEPARTMENTS:
                idx_d = [i for i, yv in enumerate(y_m) if yv == d]
                per_d_rec[d] = float(sum(1 for i in idx_d if preds[i] == d) / len(idx_d)) if idx_d else 1.0
            y_oh = np.zeros_like(probs)
            for i, yv in enumerate(y_m):
                y_oh[i, list(IT_DEPARTMENTS).index(yv)] = 1.0
            brier = float(np.mean(np.sum((probs - y_oh) ** 2, axis=1)))
            return {"macro_f1": f1, "brier": brier, "per_dept_recall": per_d_rec}

        ch_val = _cls_metrics(champion_clf, X_va, y_va)
        ca_tr = _cls_metrics(cand_clf, X_comb, y_comb)
        ca_val = _cls_metrics(cand_clf, X_va, y_va)
        gap = float(ca_tr["macro_f1"] - ca_val["macro_f1"])

        per_d_deltas = {d: round(ca_val["per_dept_recall"][d] - ch_val["per_dept_recall"][d], 4) for d in IT_DEPARTMENTS}
        min_dept_delta = min(per_d_deltas.values())

        # Label-shuffle sanity check
        rng_sh = np.random.default_rng(999)
        y_sh = [y_comb[int(i)] for i in rng_sh.permutation(len(y_comb))]
        sh_clf = ITDepartmentClassifier(model_type="l2_lr", C=champion_clf.C, seed=999).fit(X_comb, y_sh)
        sh_f1 = _cls_metrics(sh_clf, X_va, y_va)["macro_f1"]
        shuffle_collapsed = bool(sh_f1 < 0.55)

        canary_ok = self.run_canary_smoke_suite(embedder=embedder, classifier=cand_clf)
        cooldown_ok, cd_reason = self.check_cooldown_allowed(registry, bundle_name)

        with tempfile.TemporaryDirectory(prefix="cp_shadow_clf_") as td:
            c_p = Path(td) / "e2_winner_classifier.joblib"
            cand_clf.save(c_p)
            c_sz = int(c_p.stat().st_size)
            gate_checks = {
                "macro_f1_non_regression": bool(ca_val["macro_f1"] >= ch_val["macro_f1"] - p.max_metric_regression),
                "per_dept_recall_non_regression": bool(min_dept_delta >= -p.max_per_class_recall_regression),
                "overfit_gap_ok": bool(gap <= p.max_overfit_gap),
                "label_shuffle_collapsed": shuffle_collapsed if p.require_label_shuffle_collapse else True,
                "canary_smoke_pass": all(canary_ok.values()) if p.require_canary_smoke_pass else True,
                "cooldown_ok": cooldown_ok,
                "size_under_200kb": bool(c_sz < p.max_artifact_bytes),
            }
            shadow_passed = all(gate_checks.values())
            rejs = [k for k, v in gate_checks.items() if not v]
            if cd_reason:
                rejs.append(cd_reason)
            promo_rec: dict[str, Any] | None = None
            promoted = False
            if shadow_passed and auto_promote:
                receipt = registry.promote_artifact(
                    bundle_name,
                    c_p,
                    live_artifact_path,
                    artifact_key="classifier",
                    metrics={"val_macro_f1": ca_val["macro_f1"], "val_brier": ca_val["brier"], "train_val_gap": gap},
                    promoted_by="shadow_retrainer",
                    reason="classifier_shadow_upgrade",
                    sqlite_db_path=sqlite_db_path,
                    conn=conn,
                    max_size_bytes=p.max_artifact_bytes,
                )
                promo_rec = receipt.to_dict()
                promoted = True

        return ShadowEvalVerdict(
            target_component="classifier_bundle",
            retrain_scope="FULL_PIPELINE_RETRAIN",
            shadow_passed=shadow_passed,
            promoted=promoted,
            gate_checks=gate_checks,
            canary_checks=canary_ok,
            per_class_deltas=per_d_deltas,
            rejection_reasons=tuple(rejs),
            champion_metrics={"val_macro_f1": ch_val["macro_f1"], "val_brier": ch_val["brier"], "per_dept_recall": ch_val["per_dept_recall"]},
            candidate_metrics={"val_macro_f1": ca_val["macro_f1"], "val_brier": ca_val["brier"], "train_val_gap": gap, "per_dept_recall": ca_val["per_dept_recall"]},
            metric_deltas={"macro_f1_delta": round(ca_val["macro_f1"] - ch_val["macro_f1"], 4), "brier_delta": round(ca_val["brier"] - ch_val["brier"], 4)},
            label_shuffle_collapsed=shuffle_collapsed,
            artifact_size_bytes=c_sz,
            promotion_receipt=promo_rec,
            created_utc=datetime.now(timezone.utc).isoformat(),
        )

    def trigger_from_drift_report(self, report: DriftReport) -> dict[str, Any]:
        """Map DriftReport governance verdict strictly to safe retraining action."""
        if report.overall_status in (DRIFT_STATUS_HEALTHY, DRIFT_STATUS_INSUFFICIENT, DRIFT_STATUS_OUTAGE_SKEW):
            return {
                "action": "SKIPPED_NO_RETRAIN_REQUIRED",
                "retrain_scope": report.retrain_scope,
                "reason": f"status={report.overall_status}",
            }
        if report.retrain_scope == "CALIBRATE_THRESHOLDS_ONLY":
            return {
                "action": "CALIBRATE_THRESHOLDS_ONLY",
                "retrain_scope": report.retrain_scope,
                "reason": f"status={report.overall_status}",
            }
        if report.retrain_scope == "ADD_EMERGING_CLUSTER_AND_RULES":
            return {
                "action": "ADD_EMERGING_CLUSTER_AND_RULES",
                "retrain_scope": report.retrain_scope,
                "reason": f"status={report.overall_status}",
            }
        return {
            "action": "TRIGGER_FULL_SHADOW_RETRAIN",
            "retrain_scope": report.retrain_scope,
            "reason": f"status={report.overall_status}",
        }

    def evaluate_post_promotion_health(
        self,
        bundle_name: str,
        post_drift_report: DriftReport,
        registry: ModelRegistry,
        *,
        sqlite_db_path: Path | str | None = None,
        conn: sqlite3.Connection | None = None,
        auto_rollback: bool = True,
    ) -> WatchdogHealthDecision:
        """Automated post-promotion watchdog rolling back immediately on severe live collapse."""
        p = self.policy
        triggers: list[str] = []
        ov_rate = float(post_drift_report.override_stats.get("override_rate", 0.0))
        ov_eval = bool(post_drift_report.override_stats.get("is_evaluated", False))
        atc_drop = float(post_drift_report.atc_stats.get("atc_acc_drop") or 0.0)

        if ov_eval and ov_rate >= p.post_promote_override_rollback_threshold:
            triggers.append(f"override_rate_collapse:{ov_rate:.3f}>={p.post_promote_override_rollback_threshold:.3f}")
        if atc_drop >= p.post_promote_atc_drop_rollback_threshold:
            triggers.append(f"atc_acc_drop_collapse:{atc_drop:.3f}>={p.post_promote_atc_drop_rollback_threshold:.3f}")
        if post_drift_report.overall_status == DRIFT_STATUS_RETRAIN_CONFIRMED:
            triggers.append("retrain_confirmed_persistent_drift")

        if not triggers:
            return WatchdogHealthDecision(healthy=True, auto_rollback_triggered=False, trigger_reasons=(), rollback_receipt=None)

        rb_rec: dict[str, Any] | None = None
        did_rb = False
        if auto_rollback:
            receipt = registry.rollback_bundle(
                bundle_name,
                rolled_back_by="auto_rollback_watchdog",
                reason=";".join(triggers),
                sqlite_db_path=sqlite_db_path,
                conn=conn,
            )
            rb_rec = receipt.to_dict()
            did_rb = True
        return WatchdogHealthDecision(
            healthy=False,
            auto_rollback_triggered=did_rb,
            trigger_reasons=tuple(triggers),
            rollback_receipt=rb_rec,
        )
