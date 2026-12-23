# Hugging Face Spaces (Docker SDK) container for SmartMail AI FastAPI API.
# HF Spaces routes traffic to port 7860 and runs as non-root UID 1000.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src

# Create non-root user matching Hugging Face Spaces requirements.
RUN useradd -m -u 1000 user
WORKDIR /app

# Install minimal FastAPI + scikit-learn runtime dependencies first for layer caching.
COPY --chown=user requirements-api.txt /app/requirements-api.txt
RUN pip install --no-cache-dir -r /app/requirements-api.txt

# Copy only runtime source code and lightweight model/metrics artifacts (~1.56 MB).
COPY --chown=user src /app/src
COPY --chown=user api /app/api
COPY --chown=user artifacts/smartmail_model.joblib /app/artifacts/smartmail_model.joblib
COPY --chown=user artifacts/metrics.json /app/artifacts/metrics.json
COPY --chown=user artifacts/audit.json /app/artifacts/audit.json

USER user

EXPOSE 7860

CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
