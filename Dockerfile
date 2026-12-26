# Scoring API image. Build the three model files it copies first: make train && make evaluate && make trust writes
# models/best.joblib and models/ensemble.joblib (the evasion_risk flag), then make monitor writes
# models/monitor_reference.json (GET /monitor) from the validation split. Run make monitor after the last step that
# rewrites models/best.joblib (a retrain, or make release PROMOTE=1): the reference does not record which model it
# describes (ARC-03). docker build fails if one of the three files is missing.
#
# Security defaults (docs/security_audit.md):
# - fails closed: /predict, /predict/batch and /monitor answer 503 until an API key is configured, e.g.
#     docker run -p 127.0.0.1:8000:8000 -e FRAUD_API_KEY=<secret> fraud-api
#   (-e FRAUD_REQUIRE_API_KEY=0 serves without a key; only on a network you trust);
# - optional model pin, so a swapped pickle is refused before it can run (useful when models/ is a mounted volume):
#     -e FRAUD_MODEL_SHA256=$(shasum -a 256 models/best.joblib | cut -d' ' -f1)
#   with it set, models/ensemble.joblib is loaded only if FRAUD_ENSEMBLE_SHA256 is set and matches it; otherwise
#   scoring goes on without the evasion_risk flag;
# - runs as an unprivileged user that cannot rewrite the code or the model files; only /app/runs (the request log)
#   is writable.
FROM python:3.11-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 UV_SYSTEM_PYTHON=1 \
    FRAUD_REQUIRE_API_KEY=1 MPLCONFIGDIR=/tmp/matplotlib NUMBA_CACHE_DIR=/tmp/numba
RUN pip install --no-cache-dir uv==0.13.8 && useradd --create-home --uid 10001 app
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN uv pip install --no-cache -e ".[serve]"
COPY models/best.joblib ./models/best.joblib
COPY models/ensemble.joblib ./models/ensemble.joblib
COPY models/monitor_reference.json ./models/monitor_reference.json
RUN mkdir -p /app/runs && chown app /app/runs
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "fraud_detection.api:app", "--host", "0.0.0.0", "--port", "8000"]
