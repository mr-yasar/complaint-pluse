# Complaint Pulse — Phase 5 Architectural Contract & Operational Intelligence Specification

This contract is the authoritative engineering specification connecting **Phases 1–4 (Data, Cleaner, PII Masker, CPU `all-MiniLM-L6-v2`, Calibrated `P(d)`, Spherical K-Means++ `S(d)` & `tau_nov`, Rules `R(d)`, 5-Stage `CompositeRouter`)** $\leftrightarrow$ **Phase 5 (Priority, Spike Detection, Summarization, SOP Drafting, Drift Monitoring & Experiment E6)** $\leftrightarrow$ **Phase 6 (Flask + Jinja2 Governance UI)**.

**Global Runtime Invariants:** 100% offline CPU execution, zero paid APIs, `sentence-transformers/all-MiniLM-L6-v2` ONLY, zero raw PII bytes in SQLite/JSON/logs, pure native Python JSON types (`NaN`/`inf` $\rightarrow$ `None`), saved model artifacts `< 200 KB` (`compress=3`), headless `Agg` 300-DPI PNGs (`width >= 1500 px`), and `data/locked_test/` strictly sealed.

---

## 1. Exact 1-to-1 SQLite Schema Mapping (`schema.sql`)

Verified verbatim against [schema.sql](file:///e:/complaint%20pluse/schema.sql):

| Phase 5 Engine | SQLite Table | Key Columns & Verified `CHECK` / FK Constraints |
| --- | --- | --- |
| **5.1 Priority** | `complaints` | `priority_level TEXT NOT NULL CHECK (priority_level IN ('P1', 'P2', 'P3', 'P4'))`, **`priority_score REAL NOT NULL CHECK (priority_score BETWEEN 0.0 AND 1.0)`** (internal `[0, 100]` score MUST be divided by `100.0` in `to_db_fields()`!), `priority_breakdown_json TEXT NOT NULL`. |
| **5.2 Spike Detector** | `spike_alerts` | `alert_id`, `cluster_id NOT NULL REFERENCES clusters(cluster_id)`, `window_start`, `window_end`, `unique_sender_count`, `raw_email_count`, `baseline_mean`, `baseline_std`, `z_score`, `status CHECK (status IN ('OPEN', 'ACKNOWLEDGED', 'RESOLVED', 'FALSE_POSITIVE'))`, `acknowledged_by_officer_id REFERENCES officers(officer_id)`, `created_at`. |
| **5.3 Summarizer** | (Read-only analytics / UI & `audit_logs` metadata) | Summarizes `complaints.masked_subject` / `masked_body` grouped by `cluster_id`; writes no raw PII and modifies zero locked tables. |
| **5.4 SOP Drafter** | `sops` + `reply_drafts` | `sops`: `sop_id`, `department CHECK IN ('IT_ACCESS', 'NETWORK', 'APPLICATION')`, `title`, `content`, `version`, `effective_date`, `expiry_date`, `is_approved CHECK IN (0, 1)`, `embedding_blob BLOB NOT NULL`, `CHECK (expiry_date >= effective_date)`. `reply_drafts`: `draft_id`, `complaint_id NOT NULL REFERENCES complaints(complaint_id)`, `sop_id REFERENCES sops(sop_id)`, `sop_version`, `similarity_score`, `draft_mode CHECK IN ('TEMPLATE_GROUNDED', 'ABSTAINED_SAFE')`, `draft_text`, `officer_approved CHECK IN (0, 1)`, `approved_by_officer_id REFERENCES officers(officer_id)`. |
| **5.5 Drift Monitor** | `drift_snapshots` | Exact table name is **`drift_snapshots`** (not `drift_metrics`): `snapshot_id`, `model_version_id NOT NULL REFERENCES model_versions(model_version_id)`, `window_end`, `sample_size`, `override_rate`, `mean_crs_confidence`, `novelty_rate`, `cluster_psi`, `drift_status CHECK IN ('NORMAL', 'OPERATIONAL_WARNING', 'CLUSTER_PSI_WARNING')`, `created_at`. |
| Governance Trail | `audit_logs` | Append-only (`trg_audit_logs_no_update`, `trg_audit_logs_no_delete`): `complaint_id`, `officer_id`, `action_type`, `old_value`, `new_value`, `reason`, `timestamp`. |
| Active Params | `model_versions` | `tau_sop`, `tau_novelty`, `clustering_k`, `alpha/beta/gamma` (`CHECK ABS((alpha+beta+gamma)-1.0) < 0.001`), unique partial index `idx_one_active_model`. |

---

## 2. Step 5.1 — Hybrid Explainable Priority & SLA Escalation Engine

**Files:** `config/priority_v1.json`, `core/priority.py`, `tests/test_priority.py`

### Mathematical Formula
For every cleaned + PII-masked complaint $x$:
- Rule factor subtotals (each rule fires **at most once** per email; `subject_boost = 1.20` applied once if matched in subject or both):
  - `severity` $\in [0, 40.0]$ (sum of fired severity rule weights, clipped to `[0.0, 40.0]`)
  - `blast_radius` $\in [0, 25.0]$
  - `critical_asset` $\in [0, 20.0]$
  - `spike_boost` $\in [0, 15.0]$ (`NONE=0.0, WATCH=5.0, SPIKE=10.0, CRITICAL_OUTAGE=15.0`)
  - Sum of 4 factor caps $= 40 + 25 + 20 + 15 = 100.0$.
- Context bonus (from Phase 4 `RoutingDecision`): `MULTI_ISSUE = +6.0`, `EMERGING_CANDIDATE = +5.0`, `CONFLICT_FLAGGED = +3.0`.
- De-escalation adjustment: negative penalty (`-22.0` default when negation/maintenance/drill cues fire) recorded explicitly in `deescalation` factor and suppressing all hard-floor escalations.
- Rule subtotal:
  $$S_{\text{rule}} = \operatorname{clip}\!\left(\text{severity} + \text{blast\_radius} + \text{critical\_asset} + \text{spike\_boost} + \text{deescalation},\; 0.0,\; 100.0\right)$$
- Semantic ML severity score (optional CPU `all-MiniLM-L6-v2` multinomial L2 `LogisticRegression`, balanced weights):
  $$S_{\text{ml}} = \sum_{k \in \{\text{P1},\text{P2},\text{P3},\text{P4}\}} v_k \cdot P(Y=k \mid e(x)), \qquad v = (100.0, 66.67, 33.33, 0.0)$$
- Final score:
  - `HYBRID`: $S_{\text{final}} = \operatorname{clip}(w_{\text{rule}} S_{\text{rule}} + w_{\text{ml}} S_{\text{ml}} + S_{\text{context}}, 0, 100)$, $w_{\text{rule}}, w_{\text{ml}} \ge 0$, $w_{\text{rule}} + w_{\text{ml}} = 1.0$.
  - `RULES_ONLY`: $S_{\text{final}} = \operatorname{clip}(S_{\text{rule}} + S_{\text{context}}, 0, 100)$.
  - `ML_ONLY`: $S_{\text{final}} = \operatorname{clip}(S_{\text{ml}}, 0, 100)$ (optional `apply_hard_floors=False` for pure ablation).
- **Tier mapping** (`100 > p1_min > p2_min > p3_min > 0`): `P1 >= p1_min` (`SLA 15m`), `P2 >= p2_min` (`SLA 60m`), `P3 >= p3_min` (`SLA 240m`), else `P4` (`SLA 1440m`).
- **Hard safety floors** (suppressed when `deescalation_active=True`; only lift upward, never downgrade):
  1. `security_breach_floor` $\rightarrow$ `P1`
  2. `outage_plus_enterprise_blast_floor` $\rightarrow$ `P1`
  3. `critical_outage_spike_floor` $\rightarrow$ `P1`
  4. `active_spike_floor` $\rightarrow$ `P2`
- **Asymmetric SLA Cost Matrix (`P1, P2, P3, P4`):** Heavily penalizes under-triage (`P1→P4 = 16.0`, `P1→P3 = 10.0`, `P1→P2 = 4.0`) vs over-triage (`P4→P3 = 1.0`, `P3→P2 = 1.5`, diagonal `0.0`).
- **DB Storage Mapping:** `priority_score_db = round(priority_score / 100.0, 6)` strictly satisfying `CHECK (priority_score BETWEEN 0.0 AND 1.0)`.
- **E6 3-Way Ablation:** Compare `Rules-Only` vs `MiniLM-Only` vs `Hybrid Explainable` on exact `QWK`, `Macro-F1`, `Within-1-Tier Acc`, `P1 Recall`, `Critical Under-Triage Rate`, and `Expected SLA Cost`.

---

## 3. Step 5.2 — 3-Signal Causal Spike Detector (`core/spike_detector.py`)

- Causal sliding hourly UTC windows (`emails_ingested.time_bucket`) detecting emerging cluster bursts via 3 signals:
  1. Rolling Z-Score ($\mu, \sigma$ over causal history window)
  2. Robust MAD Z-Score ($0.6745 \cdot (x_t - \text{median}) / \text{MAD}$)
  3. Exact Poisson EWMA Upper-Tail Surprisal ($-\log_{10} P(\text{Pois}(\lambda_t) \ge x_t)$)
- **Guards:** Distinct-sender breadth guard (`unique_sender_count >= min_unique_senders`) + duplicate-cron-storm guard (collapses single-sender floods).
- **State Machine:** Hysteresis cooldown & auto-close mapped to `spike_alerts.status` (`OPEN`, `ACKNOWLEDGED`, `RESOLVED`, `FALSE_POSITIVE`) and exported `active_spike_level` $\in \{\texttt{NONE}, \texttt{WATCH}, \texttt{SPIKE}, \texttt{CRITICAL\_OUTAGE}\}$ feeding Step 5.1.

---

## 4. Step 5.3 — Extractive Cluster Summarizer (`core/summarizer.py`)

> **AGENTS.md Alignment Note:** `AGENTS.md` permanently bans the term/package `LexRank` inside production code. Step 5.3 will implement a pure NumPy/scikit-learn **centroid-biased cosine-graph eigenvector (PageRank) extractive summarizer + MMR diversity** achieving identical mathematical functionality with zero banned dependencies or imports (confirm exact naming with project owner prior to coding Step 5.3).

- IT-safe sentence segmentation preserving diagnostic tokens (`ORA-xxxxx`, `HTTP 5xx`, `[IP_ADDR]:8443`, `vX.Y.Z`).
- **100% Verbatim Provenance Invariant:** Every summary sentence is an unmodified substring of a masked complaint in the cluster (`masked_subject`/`masked_body`), with zero hallucinated text and zero raw PII.

---

## 5. Step 5.4 — Evidence-Gated SOP Drafter (`core/sop_drafter.py`)

- Hybrid retrieval via **CPU `all-MiniLM-L6-v2` cosine + BM25/TF-IDF Reciprocal-Rank Fusion (RRF)** against approved rows in `sops`.
- **Strict Temporal Validity:** Only considers `is_approved = 1` AND `effective_date <= as_of_date <= expiry_date`.
- **3-Gate Safety Abstention (`ABSTAINED_SAFE` vs `TEMPLATE_GROUNDED`):**
  1. Non-auto routing status (`routing_status != 'AUTO_ROUTED'`)
  2. Low similarity (`similarity_score < tau_sop`)
  3. Ambiguous top-1 vs top-2 margin
- **Active-Outage Banner Override:** Injects deterministic outage advisory when `active_spike_level` is `SPIKE` or `CRITICAL_OUTAGE`.
- **Governance Lock:** Every draft persists with `officer_approved = 0` (`DRAFT_PENDING_APPROVAL`) linking exact `sop_id` + `sop_version`.

---

## 6. Step 5.5 — 5-Signal Drift Monitor (`core/drift_monitor.py`)

- Minimum sample guard: refuses warning escalation when window `sample_size < 30`.
- **5-Signal Suite** writing to `drift_snapshots`:
  1. Per-cluster Population Stability Index (`cluster_psi`)
  2. Department distribution JSD + Chi-Square test
  3. Two-sample KS + Wasserstein-1 shift on `max_centroid_sim`
  4. Exact Binomial novelty-rate surge
  5. CRS entropy / queue-load shift
- Status mapping strictly matching `schema.sql`: `NORMAL`, `OPERATIONAL_WARNING`, `CLUSTER_PSI_WARNING`.

---

## 7. Step 5.6 — Experiment E6 & Phase 5 Sign-Off (`experiments/exp_e6_*`)

- Real validation benchmarks for Priority (`Rules-Only` vs `MiniLM-Only` vs `Hybrid`), Spike Detection (precision/recall/lead-time/false-cron rejection), Extractive Summarization (verbatim provenance 100%, token retention), SOP Drafting (temporal expiry rejection, RRF Recall@1/@3, abstention safety), and Drift Detection (clean vs injected shift).
- 10-probe Phase 5 red-team suite, 5 headless 300-DPI PNGs (`width >= 1500 px`), locked `< 200 KB` artifacts, zero raw PII, and zero access to `data/locked_test/`.
