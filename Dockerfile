# ==============================================================================
# Complaint Pulse v3.9 — Hardened Multi-Stage Production Dockerfile (:8000)
# Stage 1 builds zero-CDN React/Vite SPA; Stage 2 runs non-root UID 10001.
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

# Minimal OS tooling (curl for container healthchecks)
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# Maximize Docker layer cache: install Python deps before copying source
COPY requirements.txt ./requirements.txt
RUN pip install --no-cache-dir \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        -r requirements.txt

# Copy backend code, frozen ML models, SOP KBs, and schema
COPY api ./api
COPY core ./core
COPY config ./config
COPY schema.sql ./schema.sql
COPY data/sops ./data/sops
COPY data/sop_kb_v3_6dept.json ./data/sop_kb_v3_6dept.json
COPY results/models ./results/models
COPY scripts/backup_and_verify.py ./scripts/backup_and_verify.py

# Copy freshly built React SPA from Stage 1
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist

# Create dedicated non-root UID 10001 user & pre-chown writable mounts BEFORE USER switch
RUN groupadd --gid 10001 appuser \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin appuser \
    && mkdir -p /app/data /app/data/.backups /app/logs /app/.cache/huggingface \
    && chown -R appuser:appuser /app/data /app/logs /app/.cache/huggingface

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=5 \
    CMD curl -fsS http://127.0.0.1:8000/api/health/ready || exit 1

CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000", "--no-server-header"]
