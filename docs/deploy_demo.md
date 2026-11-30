# Deploying the live demo

| Piece | Where | Content |
|---|---|---|
| Model | Hugging Face model repo [`dlhdwan/credit-card-fraud-detection-v2`](https://huggingface.co/dlhdwan/credit-card-fraud-detection-v2) | `model.joblib`, metrics, config, feature importance, model card (`deploy/hf_model/README.md`) |
| App | Streamlit Community Cloud, [credit-card-fraud-detection-demo-v2.streamlit.app](https://credit-card-fraud-detection-demo-v2.streamlit.app) | `app/app.py` from this GitHub repo, the `fraud` package from `src/`, the demo sample |

The model binary is never committed to GitHub; it only lives in the model repo. The app
downloads it at start-up with `huggingface_hub.hf_hub_download` (repo id from the
`FRAUD_MODEL_REPO` environment variable, default `dlhdwan/credit-card-fraud-detection-v2`,
cached on disk). The repo is public, so the app needs no token.

## 1. Model on the Hugging Face Hub

Needs `reports/final/model.joblib` (`python -m fraud.train --set output.dir=reports/final`) and
`pip install -e ".[app]"`, which provides the `hf` command. Log in once with a **write** token
from <https://huggingface.co/settings/tokens>; the scripts read the stored token and never ask
for one:

```bash
hf auth login                              # older name: huggingface-cli login
python scripts/upload_model.py --dry-run   # shows the files
python scripts/upload_model.py             # model card + model.joblib + run reports
python scripts/upload_model.py --card-only # only refresh the model card
```

## 2. App on Streamlit Community Cloud (free)

1. Sign in at <https://share.streamlit.io> with GitHub and allow access to the repository.
2. Create an app from the GitHub repo:
   * repository `dlhdwan/Credit-Card-Fraud-Detection`, branch `main`;
   * main file path `app/app.py`;
   * App URL `credit-card-fraud-detection-demo-v2` (6–63 characters; if it is taken, pick
     another and update the links in `README.md` and `deploy/hf_model/README.md`).
3. Open **Advanced settings** and choose **Python 3.11** (the version the model was trained
   with). No secrets are needed.
4. Deploy. The first build takes a few minutes; later pushes to `main` redeploy automatically.

What Community Cloud uses from the repo:

* `app/requirements.txt`: a dependency file next to the entrypoint takes priority over the one
  at the root. It pins the training versions (pandas 3.1.1, numpy 2.4.6, scikit-learn 1.9.1,
  LightGBM 4.7.0, imbalanced-learn 0.14.2, joblib 1.6.0) so the pickled pipeline loads and
  scores identically.
* `packages.txt` at the root: the OpenMP runtime (`libgomp1`) that LightGBM needs.
* `src/fraud/`: the app adds `src/` to `sys.path` when the package is not installed, so the
  features are computed by the same code as in training.

**Sleeping.** Apps without traffic for 12 hours go to sleep. The next visitor sees a page with
the button *"Yes, get this app back up!"*; after clicking it the app takes about a minute to
start.

## 3. Check it locally the way Community Cloud runs it

From a fresh clone (no `artifacts/`, package not installed), so the model comes from the Hub:

```bash
python -m venv .venv-demo
.venv-demo/Scripts/pip install -r app/requirements.txt    # Linux/macOS: .venv-demo/bin/pip
.venv-demo/Scripts/streamlit run app/app.py               # http://localhost:8501
```

## Alternative: Hugging Face Docker Space (requires HF PRO)

`deploy/hf_space/` and `scripts/deploy_space.py` build the same app as a Docker Space. Hugging
Face now requires a PRO subscription to host Docker or Gradio Spaces on free CPU hardware (the
API answers *402 Payment Required*); only static Spaces are free. With PRO:

```bash
python scripts/deploy_space.py --dry-run   # shows the files
python scripts/deploy_space.py             # -> dlhdwan/credit-card-fraud-detection-demo
```

Test the Space image locally:

```bash
python scripts/deploy_space.py --stage-dir build/space --dry-run
docker build -t fraud-space build/space
docker run --rm -p 8501:8501 fraud-space                 # downloads the model from the Hub
```

## Notes

* **Pinned versions** live in `app/requirements.txt` and `deploy/hf_space/requirements.txt`;
  keep them equal to the versions stored in `model.joblib` (`artifact["versions"]`), and update
  both after retraining with other versions.
* **Uploads on Spaces.** The Space Dockerfile starts Streamlit with XSRF protection off,
  because file uploads otherwise fail behind the Spaces proxy.
* **Data licence.** The demo sample is a slice of the Kaggle dataset, which is licensed
  CC0 1.0 (public domain). It contains only the columns the model needs.
