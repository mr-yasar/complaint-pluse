# Phase 7 Contract — Production FastAPI Backend, OWASP AppSec & React Dashboards

## Status & Scope
- **Phase 7, Step 7.1 (Active):** Crash-proof FastAPI core (`api/config.py`, `api/auth.py`, `api/schemas.py`, `api/middleware.py`, `api/state.py`, `api/app.py`), constant-time PBKDF2 + strict HS256 JWT with restart-safe SQLite revocation & brute-force lockout (`423`), 4-role RBAC department firewall (`403` + immutable audit logging), RFC `Idempotency-Key` (`409` conflict guard), fail-fast `503` admission control + graceful shutdown drain, strict `415`/OWASP headers/`100 KB` `413`/`429` middleware, ETag `304` caching, and 44 non-mocked AppSec/concurrency tests.
- **Phase 7, Step 7.2 (Preview — Do NOT implement in 7.1):** Officer mutation & governance APIs (SOP draft approve/edit/reject, officer department/priority override, spike acknowledgement + LexRank incident summary, drift snapshot trigger, shadow retrain/rollback, DLQ manual replay, 1-click live outage burst replay).
- **Phase 7, Step 7.3 (Preview — Do NOT implement in 7.1):** Decoupled React + Vite + Tailwind CSS role-isolated dashboards (IT Access, Network, Application, Triage Admin).
- **Phase 7, Step 7.4 (Preview — Do NOT implement in 7.1):** Full-stack Playwright/E2E verification, accessibility, demo walkthrough, and final thesis packaging.

## Non-Negotiable Security & Integrity Invariants
1. **Locked Test Firewall:** `data/locked_test/` (`0o444`) is NEVER accessed, imported, or exposed by any API route or test.
2. **Offline ML Runtime:** `ComplaintPulseEngine(prewarm=True)` boots strictly under `HF_HUB_OFFLINE=1` & `TRANSFORMERS_OFFLINE=1` with `11/11` manifest SHA-256 verification.
3. **Zero Schema Modifications:** `schema.sql` and Phase 1–6 `core/*.py` modules remain untouched. Runtime API tables (`revoked_tokens`, `api_idempotency_keys`, `security_audit_logs`) are created idempotently via `CREATE TABLE IF NOT EXISTS` inside `api/state.py`.
4. **Zero Raw PII & Zero Traceback Leaks:** All HTTP JSON responses (including 4xx/5xx), SQLite DB (`-wal`/`-shm`), `api_idempotency_keys`, `security_audit_logs`, `audit_logs`, and `logs/app.jsonl` contain `0` raw canary PII bytes and `0` Python tracebacks.
5. **Strict RBAC Matrix (4 Least-Privilege Roles):**
   - `acc_officer` (`ROLE_IT_ACCESS`, `IT_ACCESS`): scoped strictly to `IT_ACCESS`.
   - `net_officer` (`ROLE_NETWORK`, `NETWORK`): scoped strictly to `NETWORK`.
   - `app_officer` (`ROLE_APPLICATION`, `APPLICATION`): scoped strictly to `APPLICATION`.
   - `triage_admin` (`ROLE_TRIAGE_ADMIN`, `ALL`): cross-department triage, intake, and `/metrics`.
   - Any cross-department read/IDOR attempt returns `403 Forbidden` with an opaque message and logs immutable `RBAC_FORBIDDEN_ACCESS`.
6. **Admission Control & Graceful Drain:** Bounded `ThreadPoolExecutor` + semaphore load shedding returns `503 Service Unavailable` (`Retry-After: 2`) when active + queued exceeds configured caps; draining mode returns `503` on non-`/health` routes while finishing active work cleanly.

---

## Step 7.3 Contract — Decoupled React + Vite + Tailwind SOC Dashboards (`frontend/`)
- **Strict Zero-XSS & Token Hygiene:** JWT tokens and officer profiles live strictly in React memory (`AuthContext`), NEVER in `localStorage`, `sessionStorage`, or `document.cookie`. ZERO `dangerouslySetInnerHTML`, `eval(`, `new Function(`, `innerHTML`, or external CDN URLs (`fonts.googleapis.com`, `cdnjs`, `unpkg`, `jsdelivr`).
- **Typed Offline Client (`frontend/src/api/client.ts`):** Auto-attaches `X-Request-ID`, Bearer token, and UUID `Idempotency-Key` on idempotent writes; bounded `(officer_id, url)` ETag `If-None-Match` (`304`) cache wiped cleanly on logout/role-switch/`401`; `AbortSignal` + 30s timeout guard; `If-Match` optimistic concurrency (`409`); typed `ApiError` handling `401/403/409/413/415/422/423/429/503`.
- **Pre-Flight Client-Side Security Linter (`frontend/src/utils/securityLint.ts`):** Linear-time checks mirroring Step 7.2 backend SecOps rules (raw email/phone/IPv4/password/token/EMP-ID, CRLF, XSS, template injection, BiDi overrides) + pure line-by-line diff preview (`computeLineDiff`).
- **5 Role-Isolated Workspaces + Drawer + 3 Pure-SVG Charts:** Login screen (with `/ready` pill & `423` countdown), Department Queue & Keyset Workbench + Visibility-Aware Activity Feed, Explainable Ticket & HITL SOP Drawer (`SECURITY_HOLD_ESCALATION` ack gate, unsaved-edit dirty guard, `409` reload recovery, zero auto-send banner), Spikes & Verbatim LexRank Summaries, Admin Governance (Posture, 7-Signal Drift, Registry/Shadow Retrain/1-Click Atomic Rollback, DLQ, Ring-Buffer Logs, Keyset Audit Trail), and Live Intake + Multi-Run Viva Outage Replay Studio.
- **Verification Commands (inside `frontend/`):** `npm install`, `npx tsc --noEmit`, `npm test` (`vitest run`, 34/34), `npm run build` (`vite build`, offline self-contained `frontend/dist/`).


## Step 7.4 — Final Phase 7 Nuclear Release Seal
- **Single-Origin SPA Serving:** Served strictly after all `/api/*`, `/health`, `/ready`, `/metrics` routes from `frontend/dist/` with iterative URL-decoded traversal rejection, symlink-escape rejection (`is_relative_to(dist_root)`), strict MIME map, `404` on missing asset extensions, and `405` on non-`GET`/`HEAD` SPA verbs.
- **Split Security Headers & Trusted-Host Guard (`api/middleware.py`):** Precomputed constant header profiles (`API_SECURITY_HEADERS`, `SPA_HTML_SECURITY_HEADERS`, `SPA_ASSET_SECURITY_HEADERS`), `COOP: same-origin`, `CORP: same-origin`, `Server` banner stripped, and strict `allowed_hosts` allowlist (`400 INVALID_HOST_HEADER`).
- **One-Command Launcher (`scripts/run_complaint_pulse.py`):**
  - Pre-flight check: `.venv\Scripts\python.exe scripts/run_complaint_pulse.py --check-only`
  - Ephemeral smoke test: `.venv\Scripts\python.exe scripts/run_complaint_pulse.py --smoke-test --hardened`
  - Demo mode (single origin): `.venv\Scripts\python.exe scripts/run_complaint_pulse.py --host 127.0.0.1 --port 8000`
  - Hardened prod mode: `.venv\Scripts\python.exe scripts/run_complaint_pulse.py --hardened --host 127.0.0.1 --port 8000`
- **Audit Reports:** `results/tables/phase7_pentest_report.json` & `results/tables/phase7_seal_summary.md`
- **Test Suite:** `tests/test_fullstack_e2e_and_pentest.py` (34 non-mocked live-Uvicorn TCP E2E & OWASP pentest tests).
- **Verified Seam Note (Follow-Up Polish):** `GET /api/v1/tickets/{complaint_id}` returns the ticket-level ETag, whereas `POST /api/v1/drafts/{draft_id}/decision` validates `If-Match` against `_draft_etag(...)` (or `expected_status="PENDING_APPROVAL"`). Before live officer draft edits in the React UI, align `TicketDetailResponse` to expose `draft_etag` (or pass `expected_status`) so `TicketDetailDrawer.tsx` avoids unnecessary `409` responses on initial approval.
