FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    QUANT_CACHE_DIR=/tmp/quant_cache \
    QS_DISK_CACHE_DIR=/tmp/qs_ohlcv_cache \
    APP_MODE=mcp \
    PORT=8000

COPY pyproject.toml ./
COPY src ./src
COPY data ./data
COPY .streamlit ./.streamlit

RUN pip install --no-cache-dir -e .

EXPOSE 8000 7860
CMD ["python", "-m", "quant_studio.entrypoint"]
