# syntax=docker/dockerfile:1

# ---- dependencies -----------------------------------------------------------------------
FROM python:3.11-slim AS deps
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
COPY requirements.txt /tmp/requirements.txt
# CPU-only torch first, from PyTorch's CPU index: no CUDA wheels (several GB smaller).
# requirements.txt pins the same version, so the second install sees torch as satisfied.
RUN pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r /tmp/requirements.txt

# ---- model weights baked into the image (no downloads at runtime) -------------------------
FROM deps AS models
ENV HF_HOME=/models
WORKDIR /srv
COPY core ./core
COPY scripts/__init__.py scripts/download_models.py ./scripts/
# HF writes some cache files 0600 as root; the app runs as a non-root user, so open them up.
RUN python -m scripts.download_models && chmod -R a+rX /models

# ---- runtime ---------------------------------------------------------------------------
FROM python:3.11-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PATH=/opt/venv/bin:$PATH \
    HF_HOME=/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
COPY --from=deps /opt/venv /opt/venv
COPY --from=models /models /models
WORKDIR /srv
COPY app ./app
COPY core ./core
COPY ingestion ./ingestion
COPY retrieval ./retrieval
COPY llm ./llm
COPY agents ./agents
COPY scripts ./scripts
COPY eval ./eval
COPY data ./data
RUN useradd --create-home --uid 10001 regwatch && chown -R regwatch /srv
USER regwatch
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=20s --retries=3 \
  CMD python -c "import os,sys,urllib.request; sys.exit(0 if urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"8000\")}/health',timeout=2).status==200 else 1)"
# PORT lets free hosts (Render, Railway, HF Spaces) choose the port.
CMD ["sh", "-c", "exec uvicorn app.main:create_app --factory --host 0.0.0.0 --port ${PORT:-8000}"]

# ---- test image: runtime + dev tools + tests (docker compose --profile test run --rm test) -
FROM runtime AS test
USER root
COPY requirements-dev.txt /tmp/requirements-dev.txt
RUN pip install --no-cache-dir -r /tmp/requirements-dev.txt
COPY tests ./tests
COPY pyproject.toml ./
RUN chown -R regwatch /srv
USER regwatch
CMD ["sh", "-c", "ruff check . && vulture && pytest"]
