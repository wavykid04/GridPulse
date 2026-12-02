# syntax=docker/dockerfile:1

FROM python:3.11-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /build
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[postgres,s3]"

FROM python:3.11-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH=/opt/venv/bin:$PATH \
    GRIDPULSE_MODEL_DIR=/data/models \
    GRIDPULSE_BLOB_ROOT=/data/blobs \
    GRIDPULSE_DASHBOARD_DIR=/app/dashboard
# libgomp1: OpenMP runtime needed by the LightGBM wheel
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN groupadd --system --gid 10001 gridpulse \
    && useradd --system --uid 10001 --gid gridpulse --home-dir /app --shell /usr/sbin/nologin gridpulse \
    && mkdir -p /data/models /data/blobs \
    && chown -R gridpulse:gridpulse /data
WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY dashboard ./dashboard
USER gridpulse
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status == 200 else 1)"
CMD ["gridpulse", "serve", "--host", "0.0.0.0", "--port", "8000"]
