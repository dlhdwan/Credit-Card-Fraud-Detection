# Real-time scoring API (fraud.service) in a container.
#
#   docker build -t fraud-scoring .
#   docker run --rm -p 8000:8000 -v "$PWD/reports/final:/models:ro" fraud-scoring
#
# The model is mounted at run time (model binaries are not committed or baked in).
# The image installs LightGBM, the selected model; add xgboost if you serve an XGBoost artifact.
FROM python:3.11-slim

# LightGBM needs the OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY docker/constraints.txt ./constraints.txt
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir -c constraints.txt ".[serve]" lightgbm imbalanced-learn

RUN useradd --create-home appuser
USER appuser

ENV FRAUD_ARTIFACT=/models/model.joblib \
    PYTHONUNBUFFERED=1
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "fraud.service:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
