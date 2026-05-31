# syntax=docker/dockerfile:1
FROM python:3.12-slim AS runtime

# Faster, quieter, no .pyc clutter.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Install deps first to maximize Docker layer caching.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Application code.
COPY . .

# Drop root privileges.
RUN useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 4000

# Single-process container under an orchestrator; the app lives in the `app`
# package (app/main.py). Host/port are fixed here, independent of env defaults.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "4000", "--no-access-log"]
