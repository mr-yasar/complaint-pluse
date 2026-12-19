# Complaint Pulse

**Complaint Pulse: An NLP-Based Framework for Semantic Clustering and Composite Routing**

Local CPU-first, 100% offline runtime MCA capstone framework using SQLite (WAL mode + `PRAGMA foreign_keys = ON`), `sentence-transformers` (`all-MiniLM-L6-v2`), `scikit-learn`, and Flask + Jinja2.

## Setup

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and set `CP_HMAC_SECRET` to at least 32 random hex characters.

## Verification

```bash
pytest -v
```
