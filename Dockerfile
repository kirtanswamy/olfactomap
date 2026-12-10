FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    libxrender1 libxext6 libexpat1 libgomp1 curl ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 1000 --create-home --shell /usr/sbin/nologin appuser

WORKDIR /app
COPY requirements/docker-cpu.txt /app/requirements/docker-cpu.txt
RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir -r /app/requirements/docker-cpu.txt

COPY smell/ /app/smell/
COPY configs/ /app/configs/
COPY artifacts/reports/ /app/artifacts/reports/
COPY scripts/hf_entrypoint.sh /app/scripts/hf_entrypoint.sh
RUN chmod +x /app/scripts/hf_entrypoint.sh && chown -R 1000:1000 /app

ENV OLF_WARMUP_ON_STARTUP=1
EXPOSE 7860
USER 1000
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/health', timeout=4)" || exit 1
ENTRYPOINT ["/app/scripts/hf_entrypoint.sh"]
