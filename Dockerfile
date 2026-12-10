# syntax=docker/dockerfile:1
FROM ghcr.io/astral-sh/uv:0.11.18 AS uv
FROM python:3.12-slim
COPY --from=uv /uv /usr/local/bin/uv

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    HF_HOME=/opt/huggingface \
    PATH="/app/.venv/bin:$PATH"
WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

# Only tokenizer assets are downloaded, never embedding model weights.
ARG TOKENIZER_MODEL=microsoft/harrier-oss-v1-0.6b
RUN .venv/bin/python -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('${TOKENIZER_MODEL}', use_fast=True)"

COPY packages ./packages
COPY frontend ./frontend
COPY chat_ui ./chat_ui
COPY scripts ./scripts
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev \
    && useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/data /app/artifacts \
    && chown -R appuser:appuser /opt/huggingface /app/data /app/artifacts
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=8 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/ready', timeout=4)"
CMD ["uvicorn", "packages.main:app", "--host", "0.0.0.0", "--port", "8000"]
