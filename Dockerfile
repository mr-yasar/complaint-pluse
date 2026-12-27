# ==============================================================================
# Complaint Pulse v5.0 — Hardened Zero-Torch ONNX INT8 Linux Dockerfile (:8000)
#   Stage 1: zero-CDN React/Vite SPA build (node:20-alpine)
#   Stage 2: Zero-Torch Python runtime (onnxruntime + tokenizers + INT8 MiniLM),
#            non-root UID/GID 10001, zero CUDA / zero HuggingFace download required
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
    CP_EMBEDDING_BACKEND=onnx \
    CP_VERIFY_MODEL_HASH=true \
    CP_ENGINE_VERSION=v2

# Minimal OS tooling (curl powers HEALTHCHECK); purge apt lists to keep the layer small
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# Slim zero-torch runtime dependencies (NO torch, NO sentence-transformers, NO transformers)
ARG CP_REQUIREMENTS_FILE=requirements-runtime-onnx.txt
COPY requirements-runtime-onnx.txt requirements-runtime-saas.txt ./
RUN pip install --no-cache-dir -r "${CP_REQUIREMENTS_FILE}" "scikit-learn==1.8.0" "joblib==1.6.0"

# Backend code, SHA-256-manifest-verified ONNX INT8 + engine artifacts, SOP KBs, DB schema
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
    && mkdir -p /app/data /app/data/.backups /app/logs \
    && chown -R 10001:10001 /app/data /app/logs /app/results/models/registry

USER appuser

EXPOSE 8000

# Fast startup with ONNX INT8 (~2-5s model load, generous 60s start-period for SQLite migrations)
HEALTHCHECK --interval=10s --timeout=5s --start-period=60s --retries=6 \
    CMD curl -fsS http://127.0.0.1:8000/api/health/ready || exit 1

CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000", "--no-server-header"]
