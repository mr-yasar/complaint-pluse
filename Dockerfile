# ==============================================================================
# Complaint Pulse v4.0.1 — Hardened Multi-Stage Linux Production Dockerfile (:8000)
#   Stage 1: zero-CDN React/Vite SPA build (node:20-alpine)
#   Stage 2: CPU-only Python runtime, MiniLM baked in (offline-safe), non-root UID/GID 10001
# ==============================================================================

FROM node:20-alpine AS frontend-builder
WORKDIR /app/frontend

COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund

COPY frontend/ ./
RUN npx tsc --noEmit && npm run build


FROM python:3.11-slim AS runtime
WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/app/.cache/huggingface \
    SENTENCE_TRANSFORMERS_HOME=/app/.cache/huggingface \
    CP_ENGINE_VERSION=v2

# Minimal OS tooling (curl powers HEALTHCHECK); purge apt lists to keep the layer small
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# 1) CPU-only PyTorch FIRST (strips ~2.5 GB of CUDA wheels that a plain `pip install torch` pulls on Linux).
#    `--index-url` (NOT `--extra-index-url`) guarantees the CPU wheel is selected.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# 2) Remaining deps (torch>=2.2 already satisfied -> not re-resolved to CUDA).
#    scikit-learn/joblib are pinned to the exact versions that serialized the shipped .joblib models.
COPY requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt "scikit-learn==1.8.0" "joblib==1.6.0"

# 3) Bake all-MiniLM-L6-v2 into the image. The engine enforces HF_HUB_OFFLINE=1 / local_files_only=True
#    at boot, so a first-boot download is impossible by design — the weights MUST already be on disk.
RUN mkdir -p /app/.cache/huggingface \
    && python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu')"

# Backend code, SHA-256-manifest-verified engine artifacts, SOP KBs, DB schema
COPY api ./api
COPY core ./core
COPY config ./config
COPY schema.sql ./schema.sql
COPY data/sops ./data/sops
COPY data/sop_kb_v3_6dept.json ./data/sop_kb_v3_6dept.json
COPY results/models ./results/models
COPY scripts/backup_and_verify.py ./scripts/backup_and_verify.py

# React SPA built in stage 1
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist

# Exact numeric UID/GID 10001 (identical in Dockerfile.webmail so the shared /app/data volume + 0600 vault
# file are readable by both containers). Pre-chown writable mounts BEFORE dropping privileges.
RUN groupadd -g 10001 appuser \
    && useradd -u 10001 -g 10001 --create-home --shell /usr/sbin/nologin appuser \
    && mkdir -p /app/data /app/data/.backups /app/logs /app/.cache/huggingface \
    && chown -R 10001:10001 /app/data /app/logs /app/.cache/huggingface /app/results/models/registry

USER appuser

EXPOSE 8000

# start-period >= 120s: first boot loads MiniLM + v1/v2/v3 engines + SQLite migrations
HEALTHCHECK --interval=10s --timeout=5s --start-period=120s --retries=6 \
    CMD curl -fsS http://127.0.0.1:8000/api/health/ready || exit 1

CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000", "--no-server-header"]
