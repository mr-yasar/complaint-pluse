# Complaint Pulse — Phase 4 Architectural Contract & Composite Routing Specification

This contract is the authoritative specification connecting **Phases 2–3 (Cleaner, PII Masker, CPU Embedder, Calibrated Classifier `P(d)`, Spherical K-Means++ `S(d)`, Novelty Gate `m(x)`)** $\leftrightarrow$ **Phase 4 (Versioned Rule Engine `R(d)`, Composite Routing Score `CRS(d)`, 5-Stage Sequential Waterfall, E3 Ablation & E4 Risk-Coverage Evaluation)** $\leftrightarrow$ **Phases 5–6 (SQLite Persistence, Priority, Spikes, SOPs, Drift & Flask Governance UI)**.

---

## 1. Composite Routing Score Formula

For every masked complaint $x$ across the three fixed IT departments $d \in \{\texttt{IT\_ACCESS}, \texttt{NETWORK}, \texttt{APPLICATION}\}$ (canonical index order $0, 1, 2$):

$$\text{CRS}(d) = \alpha \cdot P(d) + \beta \cdot S(d) + \gamma \cdot R(d)$$

with constraints matching `schema.sql` (`model_versions`):
- $\alpha, \beta, \gamma \ge 0.0$
- $|\alpha + \beta + \gamma - 1.0| \le 10^{-6}$ (enforced by SQLite `CHECK (ABS((alpha + beta + gamma) - 1.0) < 0.001)`)
- Every component vector $P$, $S$, $R$, and output $\text{CRS}$ lies strictly on the 3-department probability simplex ($\sum_d \text{CRS}(d) = 1.0$).

Signal sources:
- $P(d)$: Calibrated 3-class posterior from `core/classifier.py` (`ITDepartmentClassifier.predict_proba_dict`).
- $S(d)$ & $m(x)$: Laplace-smoothed cluster prior and nearest-centroid cosine similarity from `core/clustering.py` (`SphericalKMeansClusterer.score_vector`).
- $R(d)$: Dirichlet/Laplace-smoothed deterministic rule support from `core/rules.py` (`RuleEngine.score_email`), executed strictly on cleaned + PII-masked text.

---

## 2. Smooth Deterministic Rule Support $R(d)$

1. **Rule Definition**: Each rule $r$ belongs to exactly one IT department $d \in \{\texttt{IT\_ACCESS}, \texttt{NETWORK}, \texttt{APPLICATION}\}$, has positive finite `weight > 0`, `tier` $\in \{\texttt{"STRONG"}, \texttt{"MODERATE"}\}$, case-insensitive compiled `pattern`, optional `exclude_pattern`, and shared `subject_boost` ($\ge 1.0$, default `1.25`).
2. **Per-Rule Deduplication Invariant**: Each `rule_id` fires **at most once** per email. If it matches in `subject` (including `both`), `effective_weight = base_weight * subject_boost`; if it matches only in `body`, `effective_weight = base_weight`. Repeated keywords or stack-trace dumps cannot inflate a rule beyond its single weight.
3. **Per-Department Raw Weight Cap**:
   $$w_d = \min\!\left(\texttt{max\_dept\_raw\_weight},\; \sum_{r \in \text{fired}(d)} \text{effective\_weight}(r)\right)$$
   (default `max_dept_raw_weight = 10.0`).
4. **Dirichlet / Laplace-Smoothed Simplex Normalization**:
   $$R(d) = \frac{w_d + \varepsilon}{\sum_{d'} w_{d'} + 3\varepsilon}, \qquad \varepsilon = \texttt{smoothing\_epsilon} > 0 \;\; (\text{default } 0.50)$$
   - Zero-match property: when $w = (0, 0, 0)$, $R(d) = (1/3, 1/3, 1/3)$ continuously with no branch discontinuity.
   - Strict simplex property: $R(d) > 0$ for all $d$ and $|\sum_d R(d) - 1.0| < 10^{-9}$.
   - Strong-signal & multi-issue flags: $d$ is a strong rule department iff $w_d \ge \texttt{strong\_dept\_weight\_threshold}$ (default `1.5`); `is_multi_dept_rule_conflict` is `True` iff at least 2 IT departments reach strong weight simultaneously.
5. **Privacy & Masked-Text Invariant**: Rules operate exclusively on cleaned + PII-masked text (`masked_subject`, `masked_body`), never rely on bare PII placeholders (`[EMAIL]`, `[PASSWORD]`, `[AUTH_TOKEN]`, `[EMP_ID]`, `[PHONE]`, `[IP_ADDR]`) as department cues, and exploit preserved diagnostic markers (`:port` on `[IP_ADDR]:8443`, `ORA-xxxxx`, `HTTP 5xx`, `password is expired`, `locked out`).

---

## 3. 5-Stage Sequential Routing Waterfall & `schema.sql` Mapping

Let $d_1 = \arg\max_d \text{CRS}(d)$ and $d_2$ be the runner-up department. Routing decisions map 1-to-1 to `complaints.routing_status` (`CHECK (routing_status IN ('AUTO_ROUTED', 'HUMAN_REVIEW', 'CONFLICT_FLAGGED', 'MULTI_ISSUE', 'EMERGING_CANDIDATE'))`):

1. **Stage 1 (`GATE_1_NOVELTY`)**: $m(x) < \tau_{\text{nov}}$ (strict `<`) $\rightarrow$ `routing_status = "EMERGING_CANDIDATE"`, `complaints.cluster_id = NULL`, cluster prior falls back to uniform $S(d) = 1/3$.
2. **Stage 2 (`GATE_2_LOW_CONFIDENCE`)**: $\text{CRS}(d_1) < \tau_{\text{high}}$ (strict `<`) $\rightarrow$ `routing_status = "HUMAN_REVIEW"` (recorded with `triggered_gate = "GATE_2_LOW_CONFIDENCE"`).
3. **Stage 3 (`GATE_3_LOW_MARGIN`)**: $\text{CRS}(d_1) - \text{CRS}(d_2) < \tau_{\text{margin}}$ (strict `<`) $\rightarrow$ `routing_status = "HUMAN_REVIEW"` (recorded with `triggered_gate = "GATE_3_LOW_MARGIN"`).
4. **Stage 4 (`GATE_4_CONFLICT`)**:
   - Multi-issue strong rule conflict ($n_{\text{strong\_depts}} \ge 2$) $\rightarrow$ manual triage (`routing_status = "MULTI_ISSUE"`).
   - High-confidence classifier vs. strong rule disagreement ($P(d_p) \ge \tau_{\text{conflict}}$ with $d_p \ne d_r$ for strong dominant rule $d_r$) $\rightarrow$ manual triage (`routing_status = "CONFLICT_FLAGGED"`).
5. **Stage 5 (`GATE_5_AUTO_ROUTE`)**: Passes Gates 1–4 $\rightarrow$ `routing_status = "AUTO_ROUTED"` to `predicted_dept = d_1` with assigned validated `cluster_id`.

---

## 4. Ablation & Selective Prediction Evaluation Scope (`E3` & `E4`)

- All ablations — `P-only (1,0,0)`, `R-only (0,0,1)`, `P+S`, `P+R`, and `Full CRS (alpha*, beta*, gamma*)` — execute through the single `CompositeRouter` implementation (zero duplicate scoring math).
- Risk-Coverage Curves, `AURC`, `E-AURC`, and Selective Accuracy at Coverages $\{60\%, 70\%, 80\%, 90\%, 100\%\}$ and weights/thresholds $(\alpha^*, \beta^*, \gamma^*, \tau_{\text{high}}, \tau_{\text{margin}}, \tau_{\text{conflict}})$ are tuned strictly on `val.csv` and frozen prior to locked test evaluation.
