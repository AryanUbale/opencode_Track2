# syntax=docker/dockerfile:1.7
FROM python:3.11-slim AS runtime

LABEL org.opencontainers.image.title="P&ID Visual Task Factory" \
      org.opencontainers.image.description="Deterministic synthetic P&ID visual reasoning tasks, mutation validation and VLM benchmarking." \
      org.opencontainers.image.version="1.0.0"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    APP_ENV=production \
    HOST=0.0.0.0 \
    PORT=8000 \
    ARTIFACT_ROOT=/app/outputs \
    STATIC_DIR=/app/static \
    LOG_JSON=true

WORKDIR /app

# DejaVu gives the renderer a reliable fallback font in the slim image.
RUN apt-get update \
    && apt-get install -y --no-install-recommends fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin appuser \
    && mkdir -p /app/outputs /app/static \
    && chown -R appuser:appuser /app

COPY --chown=appuser:appuser pid_factory ./pid_factory
COPY --chown=appuser:appuser static ./static
COPY --chown=appuser:appuser app.py run_pipeline.py ./

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=4).getcode() == 200 else 1)"

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--no-server-header"]
