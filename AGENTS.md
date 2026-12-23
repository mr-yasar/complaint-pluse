# Complaint Pulse — Workspace Rules & Phase 1 Master Outcome Contract

## Project Identity
- **Project**: "Complaint Pulse: An NLP-Based Framework for Semantic Clustering and Composite Routing" (local CPU-first MCA capstone).
- **Primary Reference**: Always reference `docs/BLUEPRINT_v5.1.md` for exact formulas, column names, and constraints.

## Approved Stack
- **Runtime**: Python 3.10+
- **Database**: SQLite (WAL mode + `PRAGMA foreign_keys = ON`)
- **ML / NLP / Scientific**: `scikit-learn`, `sentence-transformers` (`all-MiniLM-L6-v2` ONLY), `numpy`, `pandas`, `scipy`, `matplotlib`, `joblib`
- **Web / UI**: FastAPI backend + React/Vite/Tailwind decoupled SPA (Phase 7 approved; Flask + Jinja2 kept installed for legacy reference)
- **Testing & Config**: `pytest`, `python-dotenv`
- **Runtime Constraint**: 100% offline runtime (internet only for one-time dataset & model download). Zero paid APIs.

## Fixed Classes / Taxonomy
- **Departments (fixed)**: `IT_ACCESS`, `NETWORK`, `APPLICATION`, `NON_IT`.

## Permanently Banned (NEVER install, import, or mention in code)
- DBSCAN
- External / paid Embedding MMD packages (NOTE: in-house pure NumPy/SciPy offline CPU 5-scale RBF MK-MMD² in `core/drift_monitor.py` is approved and verified)
- OpenAI
- Gemini
- Ollama
- Groq
- LangChain
- External LexRank packages (NOTE: in-house pure NumPy offline CPU personalized LexRank in `core/summarizer.py` is approved and verified)
- SetFit
- `bge-small`
- `e5-small`
- Supabase
- PostgreSQL
- Redis
- Kafka
- Celery
- SMTP / IMAP

## Strict Agent Discipline & Anti-Shortcut Rules
1. Implement ONLY the files listed under `ALLOWED FILES TO CREATE` (and execute ONLY the active Sub-Phase) in the current prompt. NEVER jump ahead.
2. NEVER write `TODO`, `pass`, `NotImplementedError`, stub implementations, or fake placeholder datasets pretending to be the 1,700 public emails.
3. NEVER read or touch `data/locked_test/` in any script unless `--allow-locked-test` is explicitly passed.
4. NEVER create `config/rules_v1.json` or Phase 4 routing code during Phases 1–3 (anti-circularity firewall).
5. Always reference `docs/BLUEPRINT_v5.1.md` for exact formulas, column names, and constraints.
6. Always run the `VERIFICATION` command and paste the full terminal output before stopping.

## Phase 1 Master Outcome Contract (End-State for January MCA Review)
By the end of Step 1.10, this repository MUST be a 100% reproducible, audit-ready data & database foundation for the January MCA Review:
1. A verified SQLite database (`data/complaint_pulse.db`) with all 13 tables, WAL mode, FK enforcement, spike-safe composite dedup key, and database-level append-only triggers on `audit_logs`.
2. A zero-leakage data pipeline capable of taking raw public + controlled synthetic emails, validating canonical schema, removing near-duplicates (`cos > 0.92`), exporting blind 20% dual-annotation CSVs, computing Cohen's Kappa (`>= 0.80` Dept, `>= 0.70` Priority), splitting 70/15/15 by `template_id` groups, splitting PII into `100 Dev / 100 Final`, and sealing `data/locked_test/` read-only with a `MANIFEST.sha256`.
3. A hard-fail leakage audit script (`scripts/check_leakage.py`) that exits `0` ONLY when all 6 anti-leakage checks pass and outputs `results/tables/leakage_audit_report.json`.
4. 100% passing `pytest -v` suite covering every constraint, edge case, and failure mode—with zero Phase 2–6 code leaked in.

## PHASE 2 CONTRACT & BOUNDARY RULES
- Always read `docs/PHASE2_CONTRACT.md` before coding any Phase 2 step.
- Execute ONLY the active Step (2.2–2.9) specified in the current prompt. NEVER implement Phase 3+ (calibration, SVM, K-Means++, novelty, `config/rules_v1.json`, CRS router, priority, spikes, SOP, Flask UI).
- ZERO raw PII bytes in SQLite or logs; ZERO raw `str(exc)` stored in DB (`error_class` + `error_hash` only); ALL CSV reads must go through `core/guards.py`.

## PHASE 3 CONTRACT & BOUNDARY RULES
- Always read `docs/PHASE3_CONTRACT.md` before coding Steps 3.2–3.8.
- Execute ONLY the active Step specified in the current prompt; NEVER jump ahead to later Phase 3 steps or Phase 4+ (no `config/rules_v1.json`, CRS router, Risk-Coverage/AURC, priority, spikes, SOP, drift, or Flask UI).
- Pure K-Means++ ONLY (`init="k-means++"`, `n_init=20`); Platt (`sigmoid`) calibration ONLY (no `IsotonicRegression`); headless `Agg` 300-DPI plots ONLY; all CSV I/O MUST go through `core/guards.py`.
