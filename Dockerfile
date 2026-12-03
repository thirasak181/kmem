# syntax=docker/dockerfile:1

FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    KMEM_IN_CONTAINER=1 \
    KMEM_CONFIG_PATH=/data/config.toml \
    KMEM_DB_PATH=/data/knowledge.db \
    KMEM_MODELS_DIR=/data/models

WORKDIR /app

RUN groupadd --gid 10001 appuser \
    && useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin appuser \
    && mkdir -p /data /data/models \
    && chmod 0777 /data /data/models

FROM base AS core
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir ".[mcp]"
USER 10001:10001
VOLUME ["/data"]
CMD ["kmem", "doctor"]

FROM base AS full-deps
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

FROM full-deps AS full
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir ".[vector,mcp]"
USER 10001:10001
VOLUME ["/data"]
CMD ["kmem", "doctor"]
