# Complaint Pulse — 5-Minute Live Viva Demo & Examiner Defense Kit

Battle-ready defense guide grounded verbatim in the sealed Phase 7, Phase 8, and Phase 9 artifacts (`0` fabricated metrics, `0` raw PII, `100%` offline).

---

## 1. Pre-Demo 30-Second Airplane-Mode Checklist & 3-Tier Fallback

```powershell
# Step 1 (T-5 min): Verify offline lock, 11/11 SHA-256 artifacts, and frontend/dist (0 CDN)
.venv\Scripts\python.exe scripts/run_complaint_pulse.py --check-only

# Step 2 (T-3 min): Ephemeral hardened smoke test (isolated temp DB)
.venv\Scripts\python.exe scripts/run_complaint_pulse.py --smoke-test --hardened

# Step 3 (T-1 min): Launch single-origin live demo server (Wi-Fi OFF for air-gap proof!)
.venv\Scripts\python.exe scripts/run_complaint_pulse.py --host 127.0.0.1 --port 8000
```

- **Browser Prep:** Open `http://127.0.0.1:8000` at `100%` zoom, clear cache once (`Ctrl+Shift+R`), keep DevTools Console open on a second window if asked to verify `0` `localStorage` tokens and `0` external network requests.
- **3-Tier Emergency Fallback Protocol:**
  - **Tier 1 (Projector / Scaling Glitch):** Zoom browser to `90%` (`Ctrl+-`) and switch directly to full-screen `TicketDetailDrawer` view.
  - **Tier 2 (Browser State / Stale Session):** Log out, press `Ctrl+Shift+R`, sign in fresh (in-memory JWT wipes instantly on refresh by design).
  - **Tier 3 (Live Server Unavailable):** Open the pre-rendered 300-DPI PNG showcase in `results/figures/` (`e9_locked_test_confusion_and_ablation.png`, `e9_step93_baselines_slices_and_tco.png`, `e8_chaos_8drill_and_fuzzer120_val.png`, `e9_step92_iaa_kappa_and_ceiling.png`).

---

## 2. 1-Page "Numbers to Memorize" Cheat-Sheet & 60-Second Whiteboard Box

| # | Headline Metric | Exact Memorized Value | Sealed Source |
|---:|---|---|---|
| 1 | Automated Tests | **`891 / 891`** (`855` Python + `36` Vitest) | Single-pass full-repo gate |
| 2 | PII Privacy Shield | **`100.00%` Recall · `99.74%` F1 · `0 / 190` Leaks · `0.110 ms` p50** | [e9_locked_test_final_report.json](../results/tables/e9_locked_test_final_report.json) |
| 3 | Full CRS Forced Routing | **`81.78%` Bal · `89.78%` Skw** (`+2.29 pp` vs `LinearSVC` on Bal!) | [e9_step93_baselines_slices_report.json](../results/tables/e9_step93_baselines_slices_report.json) |
| 4 | Selective `AUTO_ROUTED` | **`94.63%` @ `66.2%` cov (Bal) · `95.38%` @ `76.9%` cov (Skw)** | [e9_locked_test_final_report.json](../results/tables/e9_locked_test_final_report.json) |
| 5 | Zero-Day Unseen Catch | **`76.19%` caught** (`40.48%` Gate-1, `100%` `AUTO_ROUTED` precision) | [e9_step93_baselines_slices_report.json](../results/tables/e9_step93_baselines_slices_report.json) |
| 6 | Priority SLA Cost Reduction | **`-34.61%` Bal · `-29.95%` Skw** vs majority `P3` | [e9_locked_test_final_report.json](../results/tables/e9_locked_test_final_report.json) |
| 7 | SOP & Summarizer Safety | **`0.00%` illegal leaks · `100.00%` human lock · `1.0000` LexRank** | [e9_locked_test_final_report.json](../results/tables/e9_locked_test_final_report.json) |
| 8 | Offline Footprint & TCO | **`0.3758 MB` (`11/11`) · `53.88 emails/s` · `17.436 ms` p50 · `$0.00/mo`** | [e9_step93_baselines_slices_report.json](../results/tables/e9_step93_baselines_slices_report.json) |
| 9 | 50-VU Stampede Coalescing | **`50×200` · `1` MiniLM encode · `49` avoided · `1` DB row** | [e8_step82_chaos_races_report.json](../results/tables/e8_step82_chaos_races_report.json) |
| 10 | 10-Way Atomic Approval Race | **`{200: 1, 409: 9}` · `1` audit row · `0` locks** | [e8_step82_chaos_races_report.json](../results/tables/e8_step82_chaos_races_report.json) |
| 11 | 120-Payload API Fuzzer | **`120/120` · `0` 5xx · `0` PII · `322/322` collateral @ `79.047 ms` p95** | [e8_step83_fuzzer_report.json](../results/tables/e8_step83_fuzzer_report.json) |
| 12 | Anti-Leakage & SPA | **`6/6 PASS` (`max_cos = 0.702722 < 0.85`) · `74.42 KB` gzip (`0` CDN)** | [phase7_pentest_report.json](../results/tables/phase7_pentest_report.json) |

### 60-Second Whiteboard Formula Cheat-Sheet

```text
1. Composite Routing Score:  CRS(d) = 0.75 * P(d) + 0.00 * S(d) + 0.25 * R(d)
   Gates: AUTO_ROUTED iff not_novel(m(x) >= 0.41) AND top1 >= 0.60 AND margin >= 0.05

2. Rolling Z-Score Spike:    z_t = (c_t - mu_base) / max(sigma_base, sigma_floor)
   Guarded by distinct-sender floor + cron-storm dedup (prevents single-sender spam)

3. Priority Expected Cost:   E[Cost] = sum_i C[y_true_i, y_pred_i] / N
   Asymmetric penalties: P1->P4 = 16.0 vs P4->P1 = 8.0 (under-triage costs 2x more)

4. Prevalence-Adjusted IAA:  PABAK = 2 * P_o - 1   (paired with Gwet's AC1/AC2 & Bowker)

5. Optimistic HITL Lock:     POST /drafts/{id}/decision requires If-Match == draft_etag
                             SQLite BEGIN IMMEDIATE -> exact 1x 200 OK, 9x 409 CONFLICT
```

---

## 3. 3-Second Live Code-Jump Map (100% Verified Files & Symbols)

| Examiner Asks To See… | Exact File Path | Exact Class / Function | 1-Line Talking Point |
|---|---|---|---|
| Linear-time PII masking | `core/pii_masker.py` | `mask_text`, `mask_email`, `is_secret_leaked`, `PII_ENTITY_TYPES` | Redacts 6 entities in `0.110 ms` p50 with `0` diag-token FPs |
| Offline MiniLM embedder | `core/embedder.py` | `MiniLMEmbedder`, `EMBEDDING_MODEL_NAME` | Frozen `all-MiniLM-L6-v2` forced offline (`HF_HUB_OFFLINE=1`) |
| Single-flight LRU cache | `core/pipeline_engine.py` | `ComplaintPulseEngine`, `EmbeddingLRUCache`, `get_or_compute_single_flight` | Turns 50 simultaneous VPN emails into 1 CPU encode |
| CRS scoring & 5 gates | `core/router.py` | `CompositeRouter`, `RoutingConfig`, `route_vector` | Fuses calibrated SVM + centroid support + deterministic rules |
| Asymmetric SLA priority | `core/priority.py` | `PriorityEngine`, `DEFAULT_ASYMMETRIC_COST_MATRIX`, `score_email` | Cuts expected SLA cost `-34.61%` Bal / `-29.95%` Skw |
| Grounded SOP & lock | `core/sop_drafter.py` | `GroundedSOPDrafter`, `draft_reply`, `transition_draft_approval` | `0.00%` illegal leaks, `officer_approved=0`, zero auto-SMTP |
| Verbatim LexRank summary | `core/summarizer.py` | `LexRankSummarizer`, `summarize_emails` | Centroid-personalized extractive summary (`1.0000` faithfulness) |
| Spike-vs-drift logic | `core/drift_monitor.py` | `DriftMonitor`, `evaluate_drift_from_sqlite` | Distinguishes `TRANSIENT_OUTAGE_SKEW` from real model drift |
| Registry & hot rollback | `core/model_registry.py` | `ModelRegistry`, `rollback_bundle` | SHA-256 hash chain + WAL-safe `.backup()` before swap |
| SQLite WAL & DLQ retry | `core/db_ops.py` | `SQLiteConnectionPool`, `execute_write_with_retry`, `replay_dead_letters` | `query_only=ON` readers, `BEGIN IMMEDIATE` backoff, poison cap |
| API hardening & 4 fixes | `api/middleware.py`, `api/schemas.py`, `api/app.py` | `AppSecASGIMiddleware`, `_overflow_exc_handler`, `StrictBool`, `auth_login` | Patched `C08-03`, `C11-02`, `C12-05`, `C10-08` caught by fuzzer |
| `draft_etag` & OWASP ops | `api/routers/ops.py`, `api/routers/governance.py`, `api/routers/demo.py` | `decide_draft`, `_draft_etag`, `validate_officer_text_safe`, `trigger_retrain`, `replay_outage_burst` | Enforces `If-Match`, PII/XSS/CRLF/BiDi `422`, mutex `409` |
| Zero-XSS SPA client | `frontend/src/api/client.ts`, `frontend/src/components/TicketDetailDrawer.tsx` | `ComplaintPulseClient`, `invalidateOfficerCache`, `TicketDetailDrawer` | In-memory JWT only, auto ETag busting, `draft_etag` drawer |
| Launcher & leak audit | `scripts/run_complaint_pulse.py`, `scripts/check_leakage.py` | `run_preflight`, `run_ephemeral_smoke_test`, `run_leakage_audit` | 1-command air-gapped boot + `6/6` anti-leakage gate |

---

## 4. Minute-by-Minute 5-Minute Live Demo Choreography (`0:00–5:00`)

| Window | Beat | Exact Clicks | 2–3 Spoken Sentences | Visual Proof on Screen |
|---|---|---|---|---|
| **0:00–0:45** | Air-Gap Boot & Auth | Open `http://127.0.0.1:8000` → Sign in as `triage_admin` (note DevTools `localStorage` is empty) | "Complaint Pulse runs 100% offline on local CPU with zero paid APIs and zero CDN calls. Notice our JWT lives strictly in memory—never `localStorage` or cookies." | Dashboard loads offline; `74.53 KB` gzipped bundle; `/ready` `200` WAL |
| **0:45–2:00** | 5-Engine Outage Cascade | Go to **Replay Studio** → Select `vpn_outage_cascade` → Click **Run Replay** → Open **Spikes** & cluster summary | "One click replays a realistic multi-sender VPN outage burst alongside a quiet baseline. All five engines cascade live: spike alert, `P1` escalation, outage advisory draft, verbatim LexRank summary, and Spike-vs-Drift correctly labels it `TRANSIENT_OUTAGE_SKEW` instead of falsely retraining." | `CRITICAL_OUTAGE`, `P1`, `1.0000` verbatim summary, `TRANSIENT_OUTAGE_SKEW` |
| **2:00–3:15** | Security Hold & Edit Firewall | Trigger `adversarial_security_and_pii_wave` → Open Ransomware ticket drawer → Try **Approve** without checkbox (`422`) → Try injecting `<script>` or email (`422`) → Check ack box & Approve (`200`) | "Here is our mandatory human-in-the-loop gate: raw PII is already masked, auto-SMTP is disabled, approving a ransomware security hold without explicit acknowledgment fails `422`, and any edited reply containing PII, XSS, CRLF, or BiDi characters is blocked before save." | Masked PII placeholders, pure-SVG CRS bars, `422` gate blocked → `200` approved |
| **3:15–4:15** | Strict Department Isolation | Logout `triage_admin` (DB-revoked JTI) → Sign in as `acc_officer` → Inspect navigation & queue | "Logging out revokes the JWT inside SQLite—surviving full server restarts. As `IT_ACCESS` officer, admin tabs vanish, `NETWORK` tickets are invisible, and any cross-department API probe returns `403` and increments the immutable audit posture counter." | Locked `IT_ACCESS` scope badge, zero admin tabs, zero cross-dept rows |
| **4:15–5:00** | Governance, Rollback & Close | Sign back in as `triage_admin` → Open **Governance** console (7-signal drift, DLQ, registry, keyset audit) → Show locked-test takeaway | "Admins see 7-signal drift, dead-letter poison-pill capping, hash-chained bundles, and 1-click atomic rollback with WAL hot backup. On our sealed one-shot test set we reach `94.6%–95.4%` `AUTO_ROUTED` precision, `0` raw PII leaks, `0` illegal SOP leaks, and `$0/mo` API cost." | Governance posture card, registry integrity `OK`, audit timeline |

---

## 5. 10-Slide Viva PPT Blueprint

| Slide | Title | 3 Sharp Bullets | Exact 300-DPI Visual / Diagram |
|---:|---|---|---|
| 1 | Complaint Pulse — Overview | Offline CPU-first IT triage · Nexora 4-role isolation · Zero paid APIs (`$0/mo`) | Mermaid pipeline (`README.md`) |
| 2 | Architecture & Trust Boundaries | 5 trust boundaries (`TB-1..5`) · Single-flight LRU cache · SQLite WAL + FastAPI | Sequence diagram (`ARCHITECTURE_AND_SECURITY.md`) |
| 3 | Linear-Time PII Privacy Shield | `100.00%` recall / `99.74%` F1 · `0/190` leaks · `0` diagnostic FPs (`0.11 ms`) | `e9_locked_test_confusion_and_ablation.png` (Panel D) |
| 4 | Composite Routing & Calibration | `CRS = 0.75 P + 0.25 R` · `94.63%–95.38%` `AUTO_ROUTED` · `76.19%` zero-day catch | `e9_locked_test_calibration_and_risk_coverage.png` |
| 5 | External Baselines & Slices | Beats all 4 baselines on open-set Balanced (`+2.29 pp` vs `LinearSVC`) · 4-axis slice audit | `e9_step93_baselines_slices_and_tco.png` |
| 6 | Priority, SOP & LexRank Safety | `-34.61% / -29.95%` SLA cost reduction · `0.00%` illegal SOP leaks · `1.0000` verbatim | `e9_locked_test_confusion_and_ablation.png` (Panel B) |
| 7 | Psychometrics & Honest IAA | `PENDING_HUMAN_ANNOTATOR_B` zero fabrication · AC1/AC2/PABAK/Bowker · blind CLI ready | `e9_step92_iaa_kappa_and_ceiling.png` |
| 8 | OWASP AppSec & React 18 SPA | `29/29` auth `401` · `14/14` admin `403` · `28/28` contract sync · `74.42 KB` gzip (`0` CDN) | `phase7_pentest_report.json` summary table |
| 9 | Load, Chaos, Races & Fuzzer | `50-VU -> 1` encode · `1x200 / 9x409` draft race · `120/120` fuzzer (`4` real bugs fixed!) | `e8_chaos_8drill_and_fuzzer120_val.png` |
| 10 | Tradeoffs, Roadmap & Live Demo | Honest `P1` recall shift (`-17.97 pp`) · `891/891` tests · Transition to live demo | `e9_val_vs_locked_test_generalization.png` |

---

## 6. 30 Hard Examiner Questions & Evidence-Backed Answers

### A. NLP & Composite Routing (`Q1–Q5`)

- **Q1 (Curveball): Isn't this just a wrapper around MiniLM + LogisticRegression?**
  - **Answer:** No—MiniLM produces only the frozen embedding. Production couples 5 specialized offline engines (PII firewall, Platt-calibrated LinearSVC + K-Means++ + rule-engine CRS router with 5 gates, asymmetric-cost priority + 3-signal spike detector, DAG-governed BM25F+dense SOP drafter, and verbatim LexRank summarizer) plus 7-signal drift and hash-chained rollback.
  - **Evidence:** `core/pipeline_engine.py`, `core/router.py`, `results/tables/e9_locked_test_final_report.json`.
- **Q2: Why are your locked CRS weights `(0.75, 0.0, 0.25)`?**
  - **Answer:** Simplex tuning on `val.csv` selected `α = 0.75` (calibrated classifier), `γ = 0.25` (deterministic masked-text rules), and `β = 0.0` for linear scoring while retaining spherical K-Means++ (`τ_nov = 0.41`) for Gate-1 zero-day novelty detection and cluster-level spike/summary aggregation.
  - **Evidence:** `results/models/e4_routing_config.json`, `results/tables/e3_ablation_summary_val.csv`.
- **Q3 (Curveball): On `test_skewed.csv`, `LinearSVC` got `90.70%` vs your `88.99%`. Did your system fail?**
  - **Answer:** No—the `-1.71 pp` forced-coverage gap is statistically non-significant (`p_holm = 0.8816`), and on open-set `test_balanced.csv` (with `42` zero-day tickets), ComplaintPulse **beat** `LinearSVC` (`81.83%` vs `79.55%`, `+2.29 pp`). Plus `ComplaintPulse` adds `95.38%` `AUTO_ROUTED` precision, zero-day deferral, SLA escalation, and SOP governance.
  - **Evidence:** `results/tables/e9_step93_baselines_slices_report.json`.
- **Q4: How does selective routing lift accuracy from `81.78%` to `94.63%`?**
  - **Answer:** Low-confidence (`<0.60`), narrow-margin (`<0.05`), or novel (`sim < 0.41`) tickets are routed to `HUMAN_REVIEW` instead of forced auto-routing. Deferred Balanced tickets actually have only `56.58%` accuracy, concentrating errors cleanly (`AURC = 0.0438` vs `0.1822` random).
  - **Evidence:** `results/figures/e9_locked_test_calibration_and_risk_coverage.png`.
- **Q5: How do you handle unseen zero-day incident types?**
  - **Answer:** Gate-1 flags `max_centroid_sim < 0.41` directly (`40.48%` recall), and Gates 2–4 rescue additional uncertain unseen tickets—achieving **`76.19%` total unseen catch rate** on `test_balanced.csv`, while the rare unseen tickets auto-routed achieved `100.00%` accuracy.
  - **Evidence:** `results/tables/e9_step93_baselines_slices_report.json`.

### B. Statistical Rigor, Honesty & IAA (`Q6–Q10`)

- **Q6 (Curveball): Balanced `P1 Recall` dropped `-17.97 pp` (`73.53% → 55.56%`). Why didn't you fix it?**
  - **Answer:** Fixing thresholds after seeing `test_balanced.csv` would invalidate the One-Shot Sealed Locked-Test Evaluation covenant via test leakage. We reported it honestly (`SHIFT_DROP`), verified `test_skewed.csv` held `74.19%`, noted SLA cost still fell `-34.61%`, and queued ordinal retraining as v2 work.
  - **Evidence:** `docs/PHASE9_CONTRACT.md`, `results/tables/e9_val_vs_locked_test_comparison.csv`.
- **Q7: Isn't a Gatekeeper FPR of `26.91%–30.67%` too high?**
  - **Answer:** It reflects a deliberate recall-first SLA tradeoff: missing a critical IT outage is far costlier than filtering an extra HR invoice in human review. IT recall hit **`98.22%`** on both splits (only `4` missed IT tickets each) with strong `PR-AUC` (`0.9679` / `0.9534`).
  - **Evidence:** `results/tables/e9_locked_test_final_report.json`.
- **Q8: How do you prove there was zero train–test leakage?**
  - **Answer:** Six automated hard-fail checks in `scripts/check_leakage.py` verify ID, `template_id`, exact text-hash, and unseen `sub_issue_id` disjointness, locked SHA-256 integrity, and a synthetic-to-train cosine ceiling (`max_observed_cos = 0.702722 < 0.85`).
  - **Evidence:** `results/tables/leakage_audit_report.json`.
- **Q9: Why report Holm–Bonferroni, Bootstrap CIs, ECE, and AURC instead of plain accuracy?**
  - **Answer:** Plain accuracy ignores multiple comparisons, sample variance, miscalibration, and asymmetric costs. Reporting `2,000`-resample Bootstrap CIs, Holm–Bonferroni exact McNemar, 10-bin ECE, Brier, AURC, and SLA cost reduction meets IEEE/ACM evaluation rigor.
  - **Evidence:** `results/tables/e9_thesis_chapter4_tables.tex`.
- **Q10 (Curveball): Do you have a human second annotator's Cohen's $\kappa$?**
  - **Answer:** No—and we refuse to fabricate one. Step 9.2 honestly reports `PENDING_HUMAN_ANNOTATOR_B_WITH_MODEL_REFERENCE` with model-vs-primary reference stats (`dept κ = 0.8750`, `prio QWK = 0.5145`, `Gwet AC2 = 0.7382`, `Bowker p = 0.0197`) plus a masked 400-row template and `--validate-annotator-b` validator ready for a real human.
  - **Evidence:** `results/tables/e9_step92_iaa_report.json`, `docs/annotation_guidelines.md`.

### C. Privacy, Safety & Offensive AppSec (`Q11–Q15`)

- **Q11: Does masking PII break error codes like `ORA-01017` or version strings?**
  - **Answer:** No—our regexes preserve diagnostic tokens explicitly. On `pii_final_100.csv`, we recorded **`100.00%` recall (`0/190` leaks)** and **`0` diagnostic-token false positives** in `0.110 ms` p50.
  - **Evidence:** `core/pii_masker.py`, `results/tables/e9_locked_test_final_report.json`.
- **Q12: How do you guarantee expired or wrong-department SOPs never leak?**
  - **Answer:** `GroundedSOPDrafter` enforces DAG temporal validity (`is_governed_valid(as_of_date)`) and department filtering before ranking, and always writes `officer_approved = 0`. Across all `450` locked-test IT tickets: **`0.00%` illegal leaks** and **`100.00%` human lock**.
  - **Evidence:** `core/sop_drafter.py`, `results/tables/e9_locked_test_final_report.json`.
- **Q13: Where is the JWT stored in the React SPA, and does logout persist across restarts?**
  - **Answer:** Strictly in JavaScript memory (`0` `localStorage`/`sessionStorage`/`document.cookie` usage). Logout inserts the token's `jti` into SQLite `revoked_tokens`, returning `401` even after a full uncheckpointed cold server restart.
  - **Evidence:** `api/auth.py`, `frontend/src/api/client.ts`, Chaos 7 (`e8_step82_chaos_races_report.json`).
- **Q14: Did your 120-payload fuzzer actually find real bugs, or was it rubber-stamped?**
  - **Answer:** It caught **4 genuine bugs** that we fixed and re-tested: (1) `C08-03` 128-bit `OverflowError` HTTP `500`, (2) `C11-02` Pydantic lax-`bool` `"yes"` bypassing `SECURITY_HOLD_ESCALATION`, (3) `C12-05` duplicate `Authorization` header smuggling, and (4) `C10-08` raw unknown-username email stored in `security_audit_logs`.
  - **Evidence:** `docs/ARCHITECTURE_AND_SECURITY.md`, `results/tables/e8_step83_fuzzer_report.json`.
- **Q15: How do you block XSS, SSTI, CRLF, BiDi, path traversal, and ReDoS?**
  - **Answer:** Middleware blocks raw/double-encoded traversal, null bytes, backslashes, and forged `Host` (`400`/`404`). Officer inputs pass `validate_officer_text_safe` (`422` on PII/XSS/SSTI/CRLF/BiDi). Direct cleaner+PII handles ten `20 KB` ReDoS bombs in `50.316 ms` max (`0.31–20.27 ms` standalone).
  - **Evidence:** `api/middleware.py`, `api/routers/ops.py`, `results/tables/phase7_pentest_report.json`.

### D. Concurrency, Chaos & SQLite WAL (`Q16–Q20`)

- **Q16: Doesn't SQLite throw `database is locked` under 50 concurrent users?**
  - **Answer:** No—readers use thread-local `PRAGMA query_only=ON` connections, while writers execute `BEGIN IMMEDIATE` with full-jitter exponential backoff (`busy_timeout = 10,000 ms`). Under 3-phase 50-VU load and 500-email soak: **`0` lock errors**, **`0` HTTP 5xx**, WAL shrank **`4120.03 KB → 4.05 KB`**.
  - **Evidence:** `core/db_ops.py`, `results/tables/e8_step81_load_soak_report.json`.
- **Q17: What happens when 50 users report the exact same VPN outage at once?**
  - **Answer:** `EmbeddingLRUCache.get_or_compute_single_flight` coalesces concurrent misses behind one leader thread. In Chaos 8 (`50` VUs), all `50` got `200 OK` using **`1` MiniLM encode (`49` avoided: `46` cache + `3` coalesced)** and persisted **`1` deduplicated complaint row**.
  - **Evidence:** `core/pipeline_engine.py`, `results/tables/e8_step82_chaos_races_report.json`.
- **Q18: What if two officers click Approve on the same draft simultaneously?**
  - **Answer:** `POST /drafts/{id}/decision` validates `If-Match` strictly against `draft_etag` (distinct from ticket `ETag`) inside `BEGIN IMMEDIATE`. In our 10-way `asyncio.Barrier` drill: exact **`{200: 1, 409: 9}`** and **`1` approval audit row**.
  - **Evidence:** `api/routers/ops.py`, Race A (`e8_step82_chaos_races_report.json`).
- **Q19: What if a corrupted model artifact is hot-reloaded or the server restarts mid-WAL?**
  - **Answer:** Hot-reloads validate off-lock before swapping pointers—in Chaos 1, corrupted joblib and bad contracts were rejected with `27/27` concurrent readers getting `200`. On uncheckpointed WAL restart (Chaos 7), `10/10` tickets and overrides survived with `integrity=ok`.
  - **Evidence:** `core/pipeline_engine.py`, `results/tables/e8_step82_chaos_races_report.json`.
- **Q20: Did the 120-payload attack slow down real officers?**
  - **Answer:** No—concurrent `acc_officer` traffic fired continuously throughout the entire fuzzer storm completed **`322/322` (`0` errors, `0` RBAC leaks)** at **`p95 = 79.047 ms`** (well below the `250 ms` ceiling).
  - **Evidence:** `results/tables/e8_step83_fuzzer_report.json`.

### E. Closed-Loop MLOps & Governance (`Q21–Q25`)

- **Q21: Why doesn't a temporary VPN outage trigger false model retraining?**
  - **Answer:** Our 7-signal drift monitor cross-checks active spike alerts before recommending retraining—classifying pure volume surges as **`TRANSIENT_OUTAGE_SKEW`** (`MONITOR_OUTAGE_RECOVERY`) while preserving `RETRAIN_RECOMMENDED` for real novelty/semantic drift.
  - **Evidence:** `core/drift_monitor.py`, `results/tables/e6_summary_val.md`.
- **Q22: How do you stop a rogue insider from poisoning the model via overrides?**
  - **Answer:** A 4-layer anti-poisoning guard validates feedback volume, officer monopoly concentration, class balance, and shadow-eval canary gates before promotion—and `allow_live_retrain_promote` defaults to `False`.
  - **Evidence:** `core/retrainer.py`, `api/routers/governance.py`.
- **Q23: How does 1-click atomic rollback protect the database?**
  - **Answer:** Under `governance_mutation_lock` (`409` if busy), `rollback_bundle` takes a WAL-safe hot `.backup()`, restores the previous hash-chained bundle, runs `reload_from_registry()`, and confirms `/ready 200` + registry integrity.
  - **Evidence:** `core/model_registry.py`, `api/routers/governance.py`.
- **Q24: What happens to a permanently malformed ticket in the Dead-Letter Queue?**
  - **Answer:** Replay retries valid tickets and caps failing poison pills at `dlq_max_retries = 3`, marking them `PERMANENT_FAILURE` so Pass 4 inspects `0` poison rows (`Chaos 4`: `replayed=2`, `permanent_failure=1`, `pass4_inspected=0`).
  - **Evidence:** `core/db_ops.py`, `results/tables/e8_step82_chaos_races_report.json`.
- **Q25: How do you know no API route was accidentally left unprotected or drifted from the SPA?**
  - **Answer:** Automated tests sweep all FastAPI routes (`29/29` unauth `401`, `14/14` admin `403`) and regex-verify every React client path against the backend OpenAPI router (`28/28` matched, `0` orphans).
  - **Evidence:** `results/tables/phase7_pentest_report.json`.

### F. Scope, Scale & Future Work (`Q26–Q30`)

- **Q26: How would you scale this from single-node SQLite to 100k+ users?**
  - **Answer:** Keep the stateless `ComplaintPulseEngine` (`0.3758 MB` artifacts!) replicated behind a load balancer, swap `core/db_ops.py` from SQLite WAL to a managed server-grade relational database with a vector index for cluster storage, and share the embedding cache and rate-limit buckets via a central store.
  - **Evidence:** `docs/ARCHITECTURE_AND_SECURITY.md`.
- **Q27: Does it handle Tamil or Tanglish IT complaints today?**
  - **Answer:** Today it preserves Unicode safely (`C08-09` Tamil+Emoji+Zalgo passes cleanly without crashes or corruption), while classification is English-optimized (`all-MiniLM-L6-v2`). Full multilingual routing is documented as v2 work using a multilingual distilled encoder benchmarked under the same zero-leakage protocol.
  - **Evidence:** `results/tables/e8_step83_fuzzer_report.json`.
- **Q28: Why permanently disable automatic outbound SMTP emails?**
  - **Answer:** Enterprise IT liability: one hallucinated or premature security-breach reply can leak incident details or violate SLAs. Enforcing `officer_approved = 0` plus `SECURITY_HOLD_ESCALATION` acknowledgment guarantees accountable human sign-off.
  - **Evidence:** `core/sop_drafter.py`, `AGENTS.md`.
- **Q29: Based on your error taxonomy, what is the single highest-ROI v2 ML upgrade?**
  - **Answer:** Cost-calibrated Gatekeeper thresholding + richer HR/finance hard-negative examples to cut `NON_IT_FALSE_POSITIVE` (`97` of `179` masked errors), followed by ordinal cost-weighted Priority retraining to lift balanced `P1 Recall`.
  - **Evidence:** `results/tables/e9_error_taxonomy_masked.csv`, `docs/THESIS_CHAPTER4_FINAL_RESULTS.md`.
- **Q30: Can I reproduce your exact headline numbers offline in 2 minutes?**
  - **Answer:** Yes—run `scripts/run_complaint_pulse.py --check-only`, `scripts/check_leakage.py` (`6/6 PASS`), `pytest -v tests/test_phase9_locked_eval_integrity.py` (`26/26`), or the full `891`-test suite (`855` Python + `36` Vitest). Every artifact hash is pinned in `PHASE1_TO_5_ARTIFACT_MANIFEST.json` and `data/locked_test/MANIFEST.sha256`.
  - **Evidence:** `README.md`, `results/tables/e9_phase9_master_lock.json`.
