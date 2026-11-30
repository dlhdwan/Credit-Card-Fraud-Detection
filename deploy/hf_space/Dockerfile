# Hugging Face Docker Space for the Streamlit demo.
# Built from a staging folder assembled by scripts/deploy_space.py:
#   README.md, Dockerfile, requirements.txt, app/app.py, src/fraud/, data/sample/fraud_demo_sample.csv
FROM python:3.11-slim

# LightGBM needs the OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Spaces run the container as user id 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONPATH=/home/user/app/src \
    HF_HOME=/home/user/.cache/huggingface \
    PYTHONUNBUFFERED=1 \
    FRAUD_MODEL_REPO=dlhdwan/credit-card-fraud-detection-v2
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt
COPY --chown=user . .

EXPOSE 8501
# XSRF protection is turned off because file uploads otherwise fail behind the Spaces proxy;
# the app has no login or state worth protecting.
CMD ["streamlit", "run", "app/app.py", "--server.port=8501", "--server.address=0.0.0.0", \
     "--server.headless=true", "--server.enableXsrfProtection=false", \
     "--browser.gatherUsageStats=false"]
