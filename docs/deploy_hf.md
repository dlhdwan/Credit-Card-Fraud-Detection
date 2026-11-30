# Deploying the demo to Hugging Face

The public demo has two Hugging Face repos:

| Repo | Type | Content |
|---|---|---|
| [`dlhdwan/credit-card-fraud-detection-v2`](https://huggingface.co/dlhdwan/credit-card-fraud-detection-v2) | model | `model.joblib`, metrics, config, feature importance, model card (`deploy/hf_model/README.md`) |
| [`dlhdwan/credit-card-fraud-detection-demo`](https://huggingface.co/spaces/dlhdwan/credit-card-fraud-detection-demo) | Space (Docker, free CPU) | the Streamlit app, the `fraud` package and the demo sample (`deploy/hf_space/`) |

The model binary is never committed to GitHub; it only lives in the model repo. The Space
downloads it at start-up with `huggingface_hub.hf_hub_download` (repo id from the
`FRAUD_MODEL_REPO` environment variable, cached on disk).

## Prerequisites

* `reports/final/model.joblib` exists (`python -m fraud.train --set output.dir=reports/final`).
* `pip install -e ".[app]"` (installs `huggingface_hub`, which provides the `hf` command).
* Log in once. The token is stored locally and the scripts read it from there:

  ```bash
  hf auth login
  ```

  (`huggingface-cli login` is the older name of the same command.) Use a token with
  **write** access, created at <https://huggingface.co/settings/tokens>.

## 1. Upload the model

```bash
python scripts/upload_model.py --dry-run   # shows the files
python scripts/upload_model.py
```

Creates the public model repo if needed and uploads the model card plus
`model.joblib`, `metrics.json`, `report.md`, `config.yaml`, `feature_importance.csv` and
`pr_curve.png` from `reports/final/`.

## 2. Deploy the Space

```bash
python scripts/deploy_space.py --dry-run   # shows the files
python scripts/deploy_space.py
```

Creates the Docker Space if needed and uploads `README.md`, `Dockerfile`, `requirements.txt`
(from `deploy/hf_space/`), `app/app.py`, `src/fraud/` and `data/sample/fraud_demo_sample.csv`.
Hugging Face then builds the image; the first build takes a few minutes. Re-running the
script deploys a new version and removes files that no longer exist locally.

## Equivalent `hf` commands

```bash
python scripts/deploy_space.py --stage-dir build/space --dry-run    # assemble the Space folder

hf repos create dlhdwan/credit-card-fraud-detection-v2 --repo-type model
hf upload dlhdwan/credit-card-fraud-detection-v2 deploy/hf_model/README.md README.md
hf upload dlhdwan/credit-card-fraud-detection-v2 reports/final . \
    --include "*.joblib" --include "*.json" --include "report.md" --include "*.yaml" --include "*.csv" --include "*.png"

hf repos create dlhdwan/credit-card-fraud-detection-demo --repo-type space --space-sdk docker
hf upload dlhdwan/credit-card-fraud-detection-demo build/space . --repo-type space
```

## Test the Space image locally

```bash
python scripts/deploy_space.py --stage-dir build/space --dry-run
docker build -t fraud-space build/space
docker run --rm -p 8501:8501 -e FRAUD_MODEL_PATH=/models/model.joblib \
    -v "$PWD/reports/final:/models:ro" fraud-space        # http://localhost:8501
```

Without `FRAUD_MODEL_PATH` the container downloads the model from the Hub, exactly like the
Space.

## Notes

* **Pinned versions.** `deploy/hf_space/requirements.txt` pins the library versions the model
  was trained with (pandas 3.1.1, numpy 2.4.6, scikit-learn 1.9.1, LightGBM 4.7.0,
  imbalanced-learn 0.14.2, joblib 1.6.0), so the pickled pipeline loads and scores identically.
  Retraining with other versions means updating this file.
* **Sleeping.** Free CPU Spaces sleep after a period without visitors; the next visit restarts
  the container and takes about a minute.
* **Uploads.** The Dockerfile starts Streamlit with XSRF protection off, because file uploads
  otherwise fail behind the Spaces proxy; the app has no login or user data to protect.
* **Data licence.** The demo sample is a slice of the Kaggle dataset, which is licensed
  CC0 1.0 (public domain). It contains only the columns the model needs.
