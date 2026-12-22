# syntax=docker/dockerfile:1
# LendSense FastAPI Underwriting Service (Render / container deployment)

FROM python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements-api.txt ./
RUN pip install --upgrade pip && pip install -r requirements-api.txt


FROM python:3.11-slim AS runtime

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MODEL_DIR=/tmp/artifacts \
    ARTIFACTS_DIR=/tmp/artifacts \
    DEMO_MODE=true \
    DOCS_ENABLED=false \
    CHECKPOINT_BACKEND=postgres \
    REPOSITORY_BACKEND=postgres \
    UPLOAD_DIR=/tmp/uploads \
    UVICORN_WORKERS=1 \
    PORT=8000

WORKDIR /app

RUN groupadd --gid 10001 appgroup \
    && useradd --uid 10001 --gid appgroup --create-home --shell /usr/sbin/nologin appuser \
    && mkdir -p /tmp/uploads /tmp/artifacts \
    && chown -R appuser:appgroup /tmp/uploads /tmp/artifacts /app

COPY --from=builder /opt/venv /opt/venv

# Copy strictly the API runtime closure (no data/, models/, mlruns/, demo/, or tests/)
COPY --chown=appuser:appgroup api/ ./api/
COPY --chown=appuser:appgroup agent/__init__.py agent/state.py agent/params.py agent/memo.py agent/nodes.py agent/graph.py agent/inference.py ./agent/
COPY --chown=appuser:appgroup src/__init__.py src/extract.py src/features.py src/llm.py src/policy_docs.py src/policy_store.py src/rag.py ./src/
COPY --chown=appuser:appgroup policy/ ./policy/
COPY --chown=appuser:appgroup artifacts/manifest.json artifacts/README.md ./artifacts/

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import os, urllib.request; port = os.environ.get('PORT', '8000'); urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=3).read()"

CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --timeout-graceful-shutdown 30"]
