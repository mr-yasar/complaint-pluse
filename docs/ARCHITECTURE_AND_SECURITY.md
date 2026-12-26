# Complaint Pulse — Architecture, Threat Model & Security Reference

Staff-level engineering, mathematical, and AppSec specification aligned verbatim with the sealed Phase 7, Phase 8, and Phase 9 artifacts.

---

## 1. Explicit Trust Boundaries & Threat Model

| Boundary | Transition | Enforced Controls |
|---|---|---|
| `TB-1` | Untrusted External Email → Sanitizer | `max_request_body_bytes` (`100 KB` HTTP `413`), strict `application/json` (`415`), BiDi/control-char/data-URI stripping, UTF-8 byte caps, linear HTML tag stripping (`core/pipeline_engine.py`) |
| `TB-2` | Cleaned Raw Text → PII Firewall | Linear-time regex & heuristic masking (`core/pii_masker.py`) for `AUTH_TOKEN`, `PASSWORD`, `EMAIL`, `IP_ADDR`, `EMP_ID`, `PHONE` before embedding, logging, or SQLite persistence (`0/190` raw leaks on `pii_final_100.csv`) |
| `TB-3` | Authenticated Request → Role/Dept Scope | Strict HS256 JWT (in-memory SPA only), PBKDF2-HMAC-SHA256 (`200,000` iterations) with dummy-hash anti-enumeration, SQLite-backed JTI revocation, brute-force lockout (`423`), and per-endpoint `enforce_department_access` (`403` + immutable `security_audit_logs`) |
| `TB-4` | API Worker → SQLite WAL Persistence | `BEGIN IMMEDIATE` full-jitter retry writer, `PRAGMA query_only=ON` reader pool, `PRAGMA foreign_keys=ON`, append-only `audit_logs` triggers, poison-pill-capped DLQ, and WAL-safe hot `.backup()` |
| `TB-5` | Runtime → Frozen Models & Locked Test | Pre-warmed `HF_HUB_OFFLINE=1` lock, `11/11` SHA-256 manifest verification (`PHASE1_TO_5_ARTIFACT_MANIFEST.json`), hash-chained `ModelRegistry`, and `0o444` read-only `data/locked_test/` (`MANIFEST.sha256` `3/3`) |

**Adversary Assumptions:** (a) Malicious insider officer attempting cross-department IDOR, wildcard `If-Match` bypass, raw PII injection in edited replies, or monopolized feedback poisoning; (b) External/network attacker firing malformed JSON, 80-level nesting, `NaN`/`Infinity`, 20 KB ReDoS bombs, SQLi, double-encoded path traversal, XSS/SSTI/CRLF/BiDi, forged `Host`, `alg: none`/`HS512` JWTs, or duplicate `Authorization` headers; (c) Infrastructure faults including corrupted joblib reloads, concurrent hot backups during write storms, pool saturation, uncheckpointed WAL cold restarts, and 50-VU outage stampedes.

---

## 2. Coupled 5-Engine ML & NLP Pipeline (Exact Equations & Operating Gates)

1. **Linear-Time PII Shield (`core/pii_masker.py`):** Redacts 6 sensitive entity types while preserving diagnostic tokens (`ORA-*`, `ERR-*`, HTTP codes, version strings). Sealed `pii_final_100.csv`: `100.00%` Recall, `99.48%` Precision, `99.74%` F1, `0` diagnostic FPs, `0.110 ms` p50.
2. **Offline Embeddings & Stampede Coalescing (`core/embedder.py`, `core/pipeline_engine.py`):** Frozen `sentence-transformers/all-MiniLM-L6-v2` (`384`-d unit vectors, `HF_HUB_OFFLINE=1`) wrapped by a bounded SHA-256 `EmbeddingLRUCache` (`2048` entries) and single-flight coalescing (`get_or_compute_single_flight`). Under a 50-VU identical VPN storm, **`49 / 50` encodes are avoided** (`1` encode, `46` cache hits, `3` coalesced hits, `1` persisted complaint row).
3. **Stage 1 Gatekeeper (`core/gatekeeper.py`):** Regularized TF-IDF binary classifier separating `IT` from `NON_IT` hard negatives (`98.22%` IT recall, `0.9679` PR-AUC on `test_balanced.csv`; `0.9534` PR-AUC on `test_skewed.csv`).
4. **Stage 2 Semantic Clustering & Composite Routing Score (`core/classifier.py`, `core/clustering.py`, `core/novelty.py`, `core/rules.py`, `core/router.py`):**
   - Platt-calibrated `LinearSVC` probabilities $P(d)$, spherical K-Means++ (`init="k-means++"`, `n_init=20`) centroid support $S(d)$, and deterministic masked-text rule scores $R(d)$ combine via:
     $$\text{CRS}(d) = \alpha \cdot P(d) + \beta \cdot S(d) + \gamma \cdot R(d)$$
   - Production locked weights (`results/models/e4_routing_config.json`): `alpha = 0.75`, `beta = 0.0`, `gamma = 0.25`, `tau_conf = 0.60`, `tau_margin = 0.05`, `tau_nov = 0.41`, `tau_disagree_override_conf = 0.85`.
   - 5-stage gating emits `AUTO_ROUTED` (`94.63%` Bal / `95.38%` Skw accuracy), `HUMAN_REVIEW`, or `EMERGING_CANDIDATE` (`76.19%` total catch rate on zero-day unseen tickets).
5. **Stage 3 Hybrid Priority & 3-Signal Spike Engine (`core/priority.py`, `core/spike_detector.py`):** Asymmetric SLA cost matrix + security/outage hard floors + maintenance-drill de-escalation (`-34.61%` Bal / `-29.95%` Skw expected SLA cost reduction vs majority `P3` baseline). Distinct-sender and cron-storm guards prevent single-sender spam from triggering `spike_alerts`.
6. **Stage 4 Grounded SOP Drafter & Verbatim Summarizer (`core/sop_drafter.py`, `core/summarizer.py`):** Field-weighted BM25F + MiniLM RRF retrieval with strict DAG temporal validity (`0.00%` expired/future/cross-dept leaks), mandatory `SECURITY_HOLD_ESCALATION` acknowledgment, and `officer_approved = 0` (`100.00%` human-approval lock, zero auto-SMTP). Extractive centroid-personalized LexRank + submodular MMR achieves **`1.0000` verbatim faithfulness**.
7. **Stage 5 Closed-Loop Governance (`core/drift_monitor.py`, `core/model_registry.py`, `core/retrainer.py`):** 7-signal drift suite (PSI, JSD, KS, Wasserstein, in-house pure NumPy 5-scale RBF MK-MMD², C2ST, ICLR ATC, Page-Hinkley, officer override rate) with Spike-vs-Drift disambiguation (`TRANSIENT_OUTAGE_SKEW` vs `RETRAIN_RECOMMENDED`) and 4-layer anti-poisoning before shadow evaluation.

---

## 3. HITL `draft_etag` Concurrency & Atomic Rollback Sequence

```mermaid
sequenceDiagram
    participant U as Officer SPA (In-Memory JWT)
    participant A as Hardened FastAPI API
    participant DB as SQLite WAL Pool
    participant R as ModelRegistry & Engine

    U->>A: POST /api/v1/auth/login
    A->>DB: Constant-time PBKDF2 verify + audit log
    A-->>U: HS256 JWT (in-memory only)

    U->>A: GET /api/v1/tickets/{id}
    A->>DB: Query-only read + enforce_department_access
    A-->>U: 200 OK (ETag + distinct draft_etag)

    par 10-Way Concurrent Draft Approval
        U->>A: POST /api/v1/drafts/{draft_id}/decision (If-Match: draft_etag)
        A->>DB: BEGIN IMMEDIATE transition_draft_approval
        A-->>U: 1x 200 OK (new ETag) + invalidateOfficerCache()
    and Competing Stale Requests
        U->>A: POST /api/v1/drafts/{draft_id}/decision (stale If-Match)
        A-->>U: 9x 409 CONFLICT
    end

    U->>A: POST /api/v1/governance/registry/{bundle}/rollback
    A->>R: Acquire governance_mutation_lock (409 if busy)
    A->>DB: WAL-safe hot .backup()
    A->>R: Restore bundle + atomic reload_from_registry()
    A-->>U: 200 OK (engine_ready_post_rollback=true)
```

---

## 4. Persistence, Concurrency & Resource Bounds

- **SQLite WAL Internals (`core/db_ops.py`):** Thread-local reader/writer pool; readers enforce `PRAGMA query_only = ON`, writers execute `BEGIN IMMEDIATE` with full-jitter exponential backoff (`busy_timeout = 10,000 ms`, `wal_autocheckpoint = 1000`, `cache_size = 32 MiB`).
- **Indexes & Keyset Pagination:** Composite covering indexes with cursor/seek pagination (`O(log N)` at 50k-row scale, `400` on tampered cursors).
- **Idempotency & Locks:** Canonical SHA-256 `Idempotency-Key` replay (`409` on payload mismatch), non-blocking `governance_mutation_lock` (`409` on concurrent retrain/rollback), and `AdmissionController` bounded inference queue (`503` + `Retry-After` shedding on saturation).
- **Verified Soak & Reclamation Telemetry ([e8_step81_load_soak_report.json](../results/tables/e8_step81_load_soak_report.json)):** Over 500 emails in 10 waves, GC-normalized heap slope measured **`+0.1234 MB / 100 emails`**, WAL shrank from **`4120.03 KB → 4.05 KB`** via `TRUNCATE` checkpoint, `960` JSONL log lines parsed with **`0` corrupt lines**, **`0` active pool connections** post-shutdown, and **`0` thread delta**.

---

## 5. OWASP API Security Top 10 & Offline SPA Defense Matrix

| OWASP Risk | Enforced Mitigation | Verified Evidence |
|---|---|---|
| `API1` Broken Object Level Auth (BOLA/IDOR) | `enforce_department_access` on ticket, draft, override, resolve, spike, cluster, and activity endpoints + immutable `RBAC_FORBIDDEN_ACCESS` audit | `30×403` under 50-VU load, `0` cross-dept leaks; `C11-03`/`C11-04` `403` |
| `API2` Broken Authentication | PBKDF2 (`200k` iters), dummy-hash anti-enumeration, strict HS256 (`alg: none`/`HS512`/`exp`/`nbf`/`iss`/`aud` rejected), SQLite JTI revocation across restart, lockout `423` | `C06-01..10` all `401`; Chaos 7 revoked JWT `401` after cold restart |
| `API3` Broken Property Level Auth | `ConfigDict(extra="forbid")` + `StrictBool` on all Pydantic v2 input models; zero raw input echoing on `422` | `C02-01..10` all `422`; `C11-02` `"yes"` rejected `422` |
| `API4` Unrestricted Resource Consumption | Streaming `100 KB` cap (`413`), strict `Content-Type` (`415`), sliding-window `429`, bounded `AdmissionController` (`503` + `Retry-After`) | Chaos 3 `{200: 1, 503: 11}` + instant `200` recovery; Chaos 5 `8×429` with `/health 200` |
| `API5` Broken Function Level Auth | `require_triage_admin` guard on intake, governance, retrain, rollback, DLQ, logs, audit, metrics, and demo replay | Programmatic sweep: `29/29` unauth `401`, `14/14` admin `403` |
| `API6` Unrestricted Sensitive Business Flows | Mandatory `acknowledge_security_hold` (`StrictBool`), `confirm_rollback` (`StrictBool`), `If-Match: draft_etag` (`409` on wildcard/stale), no-op override block (`422`) | Race A `{200: 1, 409: 9}`; `C11-01..10` all blocked |
| `API7` Server-Side Request Forgery / Offline | `HF_HUB_OFFLINE=1` + `TRANSFORMERS_OFFLINE=1`, zero outbound HTTP/SMTP clients, zero CDN assets, fail-closed `--hardened` `CP_*_PASSWORD` enforcement | `76.02 KB` gz JS+CSS (`76.48 KB` total incl. HTML), `0` CDN URLs, `0` plaintext dev passwords in `dist/` |
| `API8` Security Misconfiguration | Split API/HTML CSP, `COOP`/`CORP`, `nosniff`, `DENY`, Trusted-Host allowlist (`400`), `Server` banner stripped, traversal/symlink fortress (`404`), `securityLint.ts` pre-flight | [phase7_pentest_report.json](../results/tables/phase7_pentest_report.json): `0` orphans across `28` frontend-backend routes |

---

## 6. Failure-Mode & Graceful Degradation Matrix (Step 8.2 Verified)

| Drill | Injected Fault | Exact System Behavior | Verified Evidence ([e8_step82_chaos_races_report.json](../results/tables/e8_step82_chaos_races_report.json)) |
|---|---|---|---|
| Chaos 1 | Corrupted joblib & mismatched contract hot-reload | Off-lock validation rejects both; live bundle fingerprint preserved | `27/27` concurrent reader `200`s, `0` 5xx |
| Chaos 2 | SQLite hot `.backup()` under active write storm | WAL snapshot completes atomically without blocking writers | `8×200` writes, backup `integrity=ok`, `fk_errors=0`, `4` complaints |
| Chaos 3 | `AdmissionController` queue saturation | Sheds excess traffic cleanly with `503` + `Retry-After`, then recovers | `{200: 1, 503: 11}`, instant recovery `200` |
| Chaos 4 | DLQ poison-pill ticket across 4 replay passes | Healthy tickets heal; poison pill caps permanently (`PERMANENT_FAILURE`) | `replayed=2`, `permanent_failure=1`, `pass4_inspected=0` |
| Chaos 5 | Rate flood (`429`) + attacker brute-force (`423`) | `/health` stays `200`; lockout isolates attacker without blocking peers | `8×429`, `/health 200`, attacker `423`, innocent officer `200` |
| Chaos 6 | Graceful shutdown drain + hardened airplane boot | API and `/ready` shed `503` while `/health` stays `200`; WAL clean | `wal_integrity_ok=true`, `airplane_smoke_ok=true` |
| Chaos 7 | Uncheckpointed WAL cold server restart | Tickets, overrides, and revoked JTIs survive intact with zero PII leak | `10/10` tickets survived, revoked JWT `401`, `raw_pii_leaks=0` |
| Chaos 8 | 50-VU identical VPN outage stampede | LRU + single-flight coalescing prevents GPU/CPU encode storm | `50×200`, **`1` encode / `49` avoided / `1` DB row** |
| Race A/B/C | 10-way `asyncio.Barrier` approval, idempotency, mutex | Atomic `BEGIN IMMEDIATE` & non-blocking mutex serialize mutations | A `{200:1,409:9}`, B `{200:10}` (`1` row), C `{200:6,409:4}` |

---

## 7. Real AppSec Bugs Caught in Step 8.3 & Cryptographic Integrity Chain

### 4 Genuine Bugs Caught & Surgically Patched by the 120-Payload Live-TCP Fuzzer

1. **`C08-03` — 128-bit Integer `OverflowError` (`500 → 404 / 400`):** `GET /api/v1/tickets/99999999999999999999999` overflowed SQLite 64-bit signed integer conversion in [api/app.py](../api/app.py). Patched with explicit 64-bit bounds guard (`404`) plus global `OverflowError` handler (`400`) in [api/middleware.py](../api/middleware.py).
2. **`C11-02` — `SECURITY_HOLD_ESCALATION` Coercion Bypass (`200 → 422`):** Pydantic v2 lax `bool` coerced `"acknowledge_security_hold": "yes"` to `True`. Patched by enforcing `StrictBool` on `acknowledge_security_hold` and `confirm_rollback` in [api/schemas.py](../api/schemas.py).
3. **`C12-05` — Duplicate `Authorization` Header Smuggling (`200 → 400`):** Raw TCP requests with conflicting dual `Authorization` headers accepted the first header. Patched in [api/middleware.py](../api/middleware.py) to reject `> 1` `Authorization` headers with `400 DUPLICATE_AUTH_HEADER`.
4. **`C10-08` — Unknown-Username Email Audit Leak (`1 → 0` disk canary hits):** Failed logins with an unknown email stored the raw string in `security_audit_logs.officer_id`. Patched in [api/app.py](../api/app.py) to hash unknown actors as `unknown:<sha256[:10]>`.

Post-patch Step 8.3 seal ([e8_step83_fuzzer_report.json](../results/tables/e8_step83_fuzzer_report.json)): **`120/120 PASS`**, `0` HTTP `5xx`, `0` tracebacks, `0` raw canary PII bytes, `322/322` concurrent legitimate officer calls OK (`p95 = 79.047 ms`), `385` valid JSONL lines (`0` corrupt), `0` active connections, `0` thread delta.

### Three Cryptographic Integrity Anchors

1. **Frozen Model Manifest (`results/models/PHASE1_TO_5_ARTIFACT_MANIFEST.json`):** `11/11` SHA-256 hashes verified at engine startup, launcher pre-flight, Step 8.3 post-fuzz forensics, and Phase 9 Steps `9.1`, `9.2`, and `9.3` pre/post checks (`0.3758 MB` total).
2. **`ModelRegistry` Hash-Chained Ledger (`core/model_registry.py`):** Every promotion and atomic rollback records SHA-256-chained bundle provenance and takes a WAL-safe `.backup()` before swap.
3. **Read-Only Locked Test Manifest (`data/locked_test/MANIFEST.sha256`):** `3/3` SHA-256 hashes (`pii_final_100.csv`, `test_balanced.csv`, `test_skewed.csv`) plus manifest locked at `0o444`, enforced continuously by `scripts/check_leakage.py` (`6/6 PASS`, `max_observed_cos = 0.702722` vs `0.85` ceiling).

---

## 8. Dual-Engine `v2.1` Deep NLP, Active Clustering & 3-Stage Hybrid SOP-RAG (`v2.0.0`)

Version `v2.0.0` runs BOTH frozen engines side by side via `scripts/run_complaint_pulse.py --engine v1|v2` (and `CP_ENGINE_VERSION=v1|v2`), keeping the `v1.0.0` stack (`11/11` artifacts, `0.3758 MB`) 100% immutable:

| Component | Module / Artifact | Key Technical Design |
|---|---|---|
| Structural & ITIL Preprocessor | `core/v2/preprocess.py` | Linear-time NFKC/BiDi folding, multi-line footer stripping, ITIL axes, diagnostic slots |
| 4-View Manifold Gatekeeper | `core/v2/gatekeeper.py` | 10-cluster holdout OOF multi-k cosine kNN density + IT/Non-IT prototype margin; `[0.215, 0.790]` 3-way selective gating (`100.00%` Total IT Catch on both locked splits) |
| Active Clustering & OOD CRS | `core/v2/cluster_router.py` | `16` trimmed spherical sub-clusters (`4`/`5`/`7`), `alpha=0.60, beta=0.20, gamma=0.20`, Mahalanobis + centroid-gap + entropy OOD (`0.8776` AUROC, `97.62%` unseen catch) |
| 3-Head ITIL Ordinal Priority | `core/v2/priority.py` | Monotone PAV cumulative ordinal + multiclass + ridge blend, active non-negated hard SLA floors (`3.23%` Skw under-triage) |
| 3-Stage Hybrid SOP-RAG | `core/v2/sop_rag.py` + `data/sops/nexora_sop_kb_v2.json` | `30` versioned SOPs (`24` `ACTIVE`, `2` `EXPIRED`, `2` `DRAFT`, `2` `SUPERSEDED`), DAG lifecycle guard, `672/672` (`100.00%`) valid `[CIT: ...]` citations, `0/450` leaks, `officer_approved=0` |
| Dual-Engine Adapter & Persistence | `api/v2_adapter.py` + `core/db_ops.py` | Persists structured v2 outputs in `ticket_v2_intelligence` table; exposes live engine version in `/ready` and `TicketDetailDrawer.tsx` |
| Frozen `v2.1` Manifest | `results/models/v2/V2_ARTIFACT_MANIFEST.json` | `4/4` SHA-256-locked artifacts (`6.3267 MB`), verified pre-flight & by `scripts/verify_release_ready.py` (`14/14` gates, **`977/977`** tests: `935` Python + `42` Vitest) |
