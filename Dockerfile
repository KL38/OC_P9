# syntax=docker/dockerfile:1
#
# API image — Puls-Events RAG (FastAPI + LangChain + FAISS + Mistral + reranker).
# Multi-stage: a builder resolves the locked dependencies into a venv with uv,
# the slim runtime carries only that venv + the source. torch cu128 is kept as
# pinned in pyproject (the wheel targets Linux x86_64 and runs on CPU here).

# ---- Builder: resolve locked deps into /app/.venv ----
FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1

WORKDIR /app

# Install dependencies in a cached layer: project deps only (no dev group, no
# project install). The bind-mounts keep this layer valid until the lock changes.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --frozen --no-install-project --no-dev

# ---- Runtime: slim image with the venv + application source ----
FROM python:3.12-slim

# libgomp1: required by faiss-cpu / torch. ca-certificates: TLS to Mistral & HF.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=builder /app/.venv /app/.venv
COPY src/ /app/src/

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH=/app \
    PYTHONUNBUFFERED=1

EXPOSE 8000

# /metadata doubles as the healthcheck target (status stays "ok"). The long
# start period covers the lifespan loading the index + reranker (first run also
# downloads ~2.3 GB into the mounted HF cache).
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=5 \
    CMD python -c "import sys,urllib.request; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/metadata').status==200 else 1)"

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
