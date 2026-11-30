# Credit Card Fraud Detection

Detecting fraudulent card transactions with **point-in-time behavioural features**, a
**chronological train / validation / test split**, and an evaluation that reports what
matters for a fraud team: precision, recall, false-positive rate and alert volume at a
threshold chosen on validation.

This is **v2** of the project. v1 was a single notebook with several evaluation and
leakage problems; they are documented in [`docs/v1_audit.md`](docs/v1_audit.md) and the
v1 notebook is kept unchanged in [`notebook/`](notebook/v1_Credit_Card_Fraud_Detection.ipynb).

## Live demo

**[Try it on Streamlit Community Cloud](https://credit-card-fraud-detection-demo-v2.streamlit.app)**:
click *Use sample data* (297 cards from the test period) or upload a CSV, move the alert
threshold, and see the alerts with precision, recall and false-positive rate. The model and
its card are on the Hugging Face Hub at
[dlhdwan/credit-card-fraud-detection-v2](https://huggingface.co/dlhdwan/credit-card-fraud-detection-v2).

> The demo runs on free hosting and **sleeps when idle** (after 12 hours without visitors).
> If you see a sleeping page, click *"Yes, get this app back up!"*; it takes about a minute
> to wake up.

## Problem

Given a stream of card transactions, score each one with a fraud probability and raise an
alert above a threshold. Fraud is rare (well under 1% of transactions), so accuracy and
ROC-AUC look excellent even for weak models; the useful questions are *how many frauds do
we catch* (recall), *how many alerts are real* (precision), and *how many legitimate
customers do we bother* (false-positive rate).

## Data

[Kaggle – Credit Card Transactions Fraud Detection Dataset](https://www.kaggle.com/datasets/kartik2112/fraud-detection):
**simulated** transactions generated with the Sparkov tool (1,000 customers, 800 merchants,
2019-01-01 to 2020-12-31), licensed CC0 1.0 (public domain). Details and column descriptions:
[`docs/data.md`](docs/data.md). The only data committed here is the small demo sample
`data/sample/fraud_demo_sample.csv` (built by
[`scripts/make_demo_sample.py`](scripts/make_demo_sample.py)).

| Split | Source | Period | Rows | Fraud |
|---|---|---|---|---|
| Train | `fraudTrain.csv` | 2019-01-01 .. 2020-04-22 | 1,146,194 | 6,558 (0.57%) |
| Validation | last 60 days of `fraudTrain.csv` | 2020-04-22 .. 2020-06-21 | 150,481 | 948 (0.63%) |
| Test | `fraudTest.csv` | 2020-06-21 .. 2020-12-31 | 555,719 | 2,145 (0.39%) |

## Approach

* **Point-in-time features** ([`src/fraud/features.py`](src/fraud/features.py)). Every
  behavioural feature for a transaction at time *t* uses only the same card's transactions
  strictly before *t*, and labels are never read:
  velocity counts over the prior 1h / 24h / 7d, amount relative to the card's prior-7-day
  mean and standard deviation, seconds since the previous transaction, card tenure,
  home-to-merchant distance, distance and implied speed from the previous merchant
  ("impossible travel"), hour / weekday / night / weekend, age, log city population, and
  one-hot merchant category. Identity columns (`merchant`, `city`, `job`, `state`, `zip`)
  and `gender` are deliberately excluded.
* **Train/serve consistency.** Features are computed on the combined chronological stream,
  so test transactions see the card's history from the training period, exactly as a
  production scorer would. Because features only look backwards, this leaks nothing; the
  test suite checks it (adding future rows, changing future amounts/locations or flipping
  labels must not change any earlier row's features).
* **Time-based split.** Train → validation (last 60 days of the train file) → test (the
  separate test file). No random splits.
* **One imbalance strategy per run** (`none`, `class_weight` or `smote`), never stacked.
  SMOTE sits inside an `imblearn` pipeline so only training rows are resampled. Plain
  SMOTE interpolates every column, including one-hot and binary ones (see Limitations).
* **Selection on validation only.** [`fraud.experiments`](src/fraud/experiments.py) compares
  model × imbalance combinations on the validation period. The operating threshold is the
  one that maximises F1 on validation.
* **Test scored last.** [`fraud.train`](src/fraud/train.py) fits the selected configuration,
  freezes the threshold on validation and only then scores the test set. Every run stores
  the model, merged config, metrics, package versions, PR curve and permutation feature
  importance.
* **Data quality in SQL.** [`fraud.quality`](src/fraud/quality.py) runs the checks in
  [`src/fraud/sql/`](src/fraud/sql/) with DuckDB directly on the CSV files (duplicates, nulls,
  unparseable timestamps, invalid amounts/labels/coordinates, impossible dates) and exits
  non-zero if an error-level check fails, so it can gate a training or scoring job.
* **One feature implementation for batch, streaming and API scoring.** Batch scoring
  ([`fraud.predict`](src/fraud/predict.py)), the online scorer
  ([`fraud.online`](src/fraud/online.py), which keeps each card's last 7 days in memory) and
  the FastAPI service ([`fraud.service`](src/fraud/service.py), packaged with Docker) all call
  the same `build_stream_features`. Tests check that online and API scores equal batch scores.
* **Label-free monitoring.** [`fraud.monitor`](src/fraud/monitor.py) compares new data with
  the validation window: population stability index (PSI) of every feature and of the score,
  plus alert volume per month. It never reads labels, which in production arrive weeks late.

## Results

All numbers below were produced on one machine with Python 3.11.9, scikit-learn 1.9.1,
LightGBM 4.7.0, XGBoost 3.2.0, imbalanced-learn 0.14.2 and pandas 3.1.1, and are copied from
[`reports/`](reports/). Test results come from the single run in
[`reports/final/`](reports/final/report.md).

### v1 vs v2 on the test set

Same test file (`fraudTest.csv`, 555,719 transactions, 2,145 frauds); in every row the
threshold was chosen on validation.

| Model | PR-AUC | Precision | Recall | F1 | FPR |
|---|---|---|---|---|---|
| v1 XGBoost | 0.8542 | 0.6258 | 0.8452 | 0.7192 | – |
| v1 LightGBM (called "best" in the v1 README) | 0.8505 | 0.5096 | 0.8648 | 0.6413 | – |
| **v2 LightGBM + SMOTE** | **0.9584** | **0.9579** | **0.8695** | **0.9115** | **0.00015** |

At its threshold v2 raises 3.50 alerts per 1,000 test transactions:
1,865 true frauds caught, 82 false alarms and 280 frauds missed.

### Final model: validation vs test

Model: `lightgbm`, imbalance: `smote`, threshold strategy: `max_f1` (threshold = 0.2389, chosen on validation)

| Metric | Validation | Test |
|---|---|---|
| PR-AUC | 0.9821 | 0.9584 |
| ROC-AUC | 0.9995 | 0.9983 |
| Precision @ threshold | 0.9649 | 0.9579 |
| Recall @ threshold | 0.9272 | 0.8695 |
| F1 @ threshold | 0.9457 | 0.9115 |
| False-positive rate | 0.00021 | 0.00015 |
| Alerts per 1,000 txns | 6.05 | 3.50 |
| Recall @ FPR ≤ 0.1% | 0.9673 | 0.9436 |
| Recall @ FPR ≤ 1% | 0.9937 | 0.9851 |

![Precision-recall curve](reports/final/pr_curve.png)

### Model selection (validation only)

All 12 model × imbalance combinations, ranked by validation PR-AUC
([`reports/experiments.md`](reports/experiments.md)). The test set was not used here.

| Model | Imbalance | PR-AUC | Recall@FPR≤0.1% | Precision | Recall | F1 | FPR |
|---|---|---|---|---|---|---|---|
| lightgbm | smote | 0.9821 | 0.9673 | 0.9649 | 0.9272 | 0.9457 | 0.00021 |
| hgb | smote | 0.9810 | 0.9652 | 0.9709 | 0.9167 | 0.9430 | 0.00017 |
| lightgbm | none | 0.9803 | 0.9610 | 0.9597 | 0.9283 | 0.9437 | 0.00025 |
| xgboost | class_weight | 0.9801 | 0.9620 | 0.9524 | 0.9293 | 0.9407 | 0.00029 |
| hgb | none | 0.9792 | 0.9610 | 0.9531 | 0.9209 | 0.9367 | 0.00029 |
| xgboost | smote | 0.9792 | 0.9631 | 0.9475 | 0.9325 | 0.9399 | 0.00033 |
| xgboost | none | 0.9772 | 0.9568 | 0.9587 | 0.9304 | 0.9443 | 0.00025 |
| hgb | class_weight | 0.9764 | 0.9610 | 0.9289 | 0.9378 | 0.9333 | 0.00045 |
| lightgbm | class_weight | 0.9762 | 0.9568 | 0.9610 | 0.9093 | 0.9344 | 0.00023 |
| logreg | none | 0.5717 | 0.4800 | 0.7327 | 0.4916 | 0.5884 | 0.00114 |
| logreg | smote | 0.5164 | 0.4061 | 0.6531 | 0.4409 | 0.5264 | 0.00148 |
| logreg | class_weight | 0.3016 | 0.2089 | 0.4131 | 0.4641 | 0.4372 | 0.00418 |

`lightgbm` + `smote` was selected because it has the highest validation PR-AUC
(note the SMOTE caveat under Limitations: synthetic rows get fractional one-hot and
binary values; `lightgbm` + `none`, which creates no synthetic rows, is 0.0018 behind). The top
tree-model rows are within about 0.003 PR-AUC of each other from a single run each, so
the ranking among them is not a strong result; the clear finding is that gradient-boosted
trees on these features far outperform logistic regression.

### Most important features

Permutation importance on (a 100k sample of) the validation period, measured as the drop
in PR-AUC when a feature is shuffled
([`reports/final/feature_importance.csv`](reports/final/feature_importance.csv)):

| Rank | Feature | PR-AUC drop |
|---|---|---|
| 1 | `log_amt` | 0.9368 |
| 2 | `cat_gas_transport` | 0.1482 |
| 3 | `is_night` | 0.1173 |
| 4 | `cat_grocery_pos` | 0.0889 |
| 5 | `hour` | 0.0760 |
| 6 | `amt_ratio_prior_7d` | 0.0597 |
| 7 | `age_years` | 0.0416 |
| 8 | `amt_zscore_prior_7d` | 0.0224 |

Amount dominates, followed by merchant category, time of day, and the amount relative to
the card's own previous 7 days.

### Data quality

From [`reports/data_quality.md`](reports/data_quality.md): every error-level check passes on
both files (no duplicate ids, nulls, invalid amounts, labels or coordinates). Two warnings were
investigated:

* `unix_time` disagrees with `trans_date_trans_time` on every row (1,296,675 train and 555,719
  test rows) by 2,556-2,557 days, about 7 years, so the pipeline uses `trans_date_trans_time`
  only.
* Every merchant lies within 1 degree of latitude and longitude of the cardholder's home, a
  property of the simulator, so `home_merchant_km` carries little signal by construction.

### Drift monitoring (test period vs validation, no labels)

From [`reports/monitoring/`](reports/monitoring/monitoring.md):

* The **score distribution is stable**: score PSI stays below 0.1 in every month (highest
  0.0776, October 2020).
* **Alert volume moves** from 1.62 (December) to 5.06 (October) alerts per 1,000 transactions,
  against 6.05 on validation, following the lower test fraud rate and the December volume peak.
* `card_tenure_days` (PSI 8.17) and `card_txn_index` (PSI 1.12) **drift by construction**:
  they only grow with time. Their permutation importance is near zero (ranks 30 and 22 of 33),
  so scores are not affected, but they should be dropped or bounded in the next iteration.

### Online scoring

From [`reports/online_replay.json`](reports/online_replay.json): after warming up per-card
state from the 1,146,194 training rows (3.7 s), 2,000 validation transactions were scored one
at a time. Online scores matched batch scores exactly (max absolute difference 0.0), with
latency p50 31.0 ms, p95 33.9 ms and p99 44.2 ms per transaction. The latency comes mostly
from pandas overhead when reusing the batch feature code on a tiny frame.

### Transparency notes

* **Earlier run on another machine.** An earlier development run (Python 3.13,
  scikit-learn 1.9.1) could only evaluate `hgb` and `logreg` because LightGBM, XGBoost and
  imbalanced-learn were not installed; its `hgb` validation rows match the ones above
  exactly, its `logreg/none` row differs slightly (validation PR-AUC 0.5716), and it
  selected `hgb/none` (test PR-AUC 0.9453), so all of its numbers have been replaced by
  the local results above.
* **The test set has been scored more than once.** Besides the final run above, it was
  scored by that earlier `hgb/none` final run and, before any model selection, by a
  pipeline smoke run of `hgb/class_weight` (test PR-AUC 0.9504, F1 0.8981). None of these
  test results was used to choose the model, the imbalance strategy or the threshold;
  every choice was made on validation.
* **Monitoring re-scores the test period without labels.** `fraud.monitor` computes features
  and scores for the test file to measure drift; it drops `is_fraud` on load and its output
  was not used for any modelling choice.

## What changed from v1 and why

Short version (full table in [`docs/v1_audit.md`](docs/v1_audit.md)):

1. v1 picked models and compared tuning on the **test** set → v2 selects on validation and scores test only after everything is frozen.
2. v1 cross-validated on SMOTE-resampled data with random folds → no CV on resampled data; SMOTE only touches the training split.
3. v1 re-fitted `LabelEncoder` on the test set and saved a broken category mapping for the app → categories are fixed on the training split and stored in the model artifact.
4. v1's rolling-feature merge duplicated 40 rows → features are computed without merges; rows are de-duplicated on `trans_num`.
5. v1 compensated for imbalance twice (SMOTE + doubled `scale_pos_weight`) and interpolated label-encoded categories → exactly one strategy per run and one-hot categories. Partly fixed: SMOTE still blends one-hot and binary columns (see Limitations).
6. v1 computed test features without the card's training history → features run on the full chronological stream.
7. v1's amount z-score included the current amount → prior transactions only.
8. v1 used identity columns and `gender` → excluded.
9. v1's README called LightGBM the best model although XGBoost had higher test F1 → numbers here come straight from `reports/`.
10. v1 was notebook-only with no tests → installable package, CLI, pytest suite, CI, plus SQL data-quality checks, drift monitoring, an online scorer and a Dockerised API.

## How to run

### Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[boosting,tracking,app,dev]"
```

Download `fraudTrain.csv` and `fraudTest.csv` from
[Kaggle](https://www.kaggle.com/datasets/kartik2112/fraud-detection) into `data/raw/`
(git-ignored).

### Tests

```bash
pytest
```

The tests use synthetic Sparkov-schema data
([`scripts/make_synthetic_data.py`](scripts/make_synthetic_data.py)), so they run without
the Kaggle files; CI runs them on every push.

### Experiments (validation only)

```bash
python -m fraud.experiments --models hgb lightgbm xgboost logreg --imbalance none class_weight smote --out reports
```

Writes `reports/experiments.csv` and `reports/experiments.md`. Pick the best row by
validation PR-AUC and set it in [`configs/default.yaml`](configs/default.yaml).

### Train and evaluate (scores the test set)

```bash
python -m fraud.train                                   # -> artifacts/latest/
python -m fraud.train --set output.dir=reports/final    # how reports/final was produced
python -m fraud.train --set model.name=xgboost threshold.strategy=target_recall threshold.target_recall=0.9
```

Outputs: `model.joblib`, `metrics.json`, `config.yaml`, `report.md`, `pr_curve.png`,
`feature_importance.csv`.

### Batch prediction

```bash
python -m fraud.predict --artifact artifacts/latest/model.joblib \
    --input data/raw/fraudTest.csv --output scores.csv --score-from 2020-12-01
```

The input must contain raw transactions including each card's recent history (≥ 7 days);
rows before `--score-from` are used as history and not written to the output.

### Data-quality checks (SQL)

```bash
python -m fraud.quality data/raw/fraudTrain.csv data/raw/fraudTest.csv --out reports/data_quality.md
```

Exits with status 1 if an error-level check fails.

### Drift monitoring

```bash
python -m fraud.monitor --artifact reports/final/model.joblib \
    --reference data/raw/fraudTrain.csv --reference-from "2020-04-22 12:13:38" \
    --current data/raw/fraudTest.csv --out reports/monitoring
```

### Online scoring replay

```bash
python -m fraud.online --artifact reports/final/model.joblib \
    --input data/raw/fraudTrain.csv --start "2020-04-22 12:13:38" --limit 2000 \
    --out reports/online_replay.json
```

Warms up per-card state with the rows before `--start`, scores the next rows one at a time,
and compares them with batch scores.

### Scoring API (FastAPI + Docker)

```bash
pip install -e ".[serve]"
FRAUD_ARTIFACT=reports/final/model.joblib uvicorn fraud.service:app --port 8000

# or in a container (the model is mounted, not baked into the image)
docker build -t fraud-scoring .
docker run --rm -p 8000:8000 -v "$PWD/reports/final:/models:ro" fraud-scoring
```

`GET /health` reports the model, threshold and number of cards in memory. `POST /score` takes
one raw transaction (`trans_num`, `trans_date_trans_time`, `cc_num`, `category`, `amt`, `lat`,
`long`, `city_pop`, `dob`, `merch_lat`, `merch_long`) and returns its score, alert flag and
latency. Invalid input gets 422; a transaction older than the card's latest one gets 409,
because the features assume each card's transactions arrive in time order. Set
`FRAUD_WARMUP_CSV` to warm up card history at start-up. State is in memory, so run one worker.

### Streamlit app

```bash
streamlit run app/app.py
```

The app uses `FRAUD_MODEL_PATH` if set, otherwise `artifacts/latest/model.joblib` (written by
`python -m fraud.train`), otherwise it downloads `model.joblib` from the Hugging Face repo in
`FRAUD_MODEL_REPO` (default `dlhdwan/credit-card-fraud-detection-v2`). Upload a raw Sparkov
CSV or click **Use sample data**. The first 7 days are used as card history only by default.
The app scores with the same code as batch prediction, lets you move the alert threshold
(default: the stored validation threshold), lists the alerts, and shows precision / recall /
FPR when `is_fraud` is present.

### Live demo deployment

The model lives in a Hugging Face model repo and the app runs on Streamlit Community Cloud,
deployed from this repo's `app/app.py` (it installs the pinned `app/requirements.txt` and
`packages.txt`). After `hf auth login`:

```bash
python scripts/upload_model.py     # model.joblib + model card -> dlhdwan/credit-card-fraud-detection-v2
```

Then create the app at share.streamlit.io (repo `dlhdwan/Credit-Card-Fraud-Detection`, branch
`main`, file `app/app.py`, Python 3.11). Step-by-step instructions, a local check that mimics
Community Cloud, and the alternative Hugging Face Docker Space (which now needs HF PRO):
[`docs/deploy_demo.md`](docs/deploy_demo.md).

### Notebook

[`notebook/v2_Credit_Card_Fraud_Detection.ipynb`](notebook/v2_Credit_Card_Fraud_Detection.ipynb)
walks through the whole project with the package's own code: SQL data quality, EDA on the
training period only, point-in-time features on a real compromised card, a live leakage check,
model selection, a reproducibility check of the validation metrics, threshold trade-offs and
error analysis on validation, test results (read from `reports/final/metrics.json`, not
re-scored), feature importance, drift monitoring and online scoring. It needs
`reports/final/model.joblib` (run `fraud.train` and `fraud.monitor` first).

```bash
pip install -e ".[notebook]"    # Jupyter kernel; or open the notebook in VS Code
```

### MLflow

When MLflow is installed and `output.mlflow: true` (the default), every training run logs
its params, validation/test metrics and output files to the local tracking store
(`mlflow.db` plus `mlruns/` with MLflow 3; both git-ignored). Browse them from the
repository root:

```bash
mlflow ui     # http://127.0.0.1:5000, experiment "fraud-detection-v2"
```

## Project structure

```
├── app/
│   ├── app.py                  Streamlit demo (raw CSV -> scores, alerts, metrics)
│   └── requirements.txt        pinned dependencies for the hosted demo
├── configs/default.yaml        experiment configuration (overridable with --set key=value)
├── data/raw/                   Kaggle CSVs (git-ignored)
├── data/sample/                small CC0 demo sample used by the app and the Space
├── deploy/
│   ├── hf_model/README.md      model card for the Hugging Face model repo
│   └── hf_space/               Docker Space alternative (needs HF PRO)
├── docs/
│   ├── data.md                 dataset description
│   ├── deploy_demo.md          deploying the live demo (HF Hub + Streamlit Cloud)
│   └── v1_audit.md             problems in v1 and how v2 fixes them
├── notebook/
│   ├── v1_Credit_Card_Fraud_Detection.ipynb   original v1 notebook (history, unchanged)
│   └── v2_Credit_Card_Fraud_Detection.ipynb   end-to-end v2 walkthrough
├── reports/
│   ├── data_quality.md         SQL data-quality checks and profiles
│   ├── experiments.md|csv      model x imbalance grid, validation only
│   ├── final/                  the final test-set run of the selected configuration
│   ├── monitoring/             label-free drift report (PSI) for the test period
│   └── online_replay.json      online vs batch parity and latency
├── scripts/
│   ├── make_synthetic_data.py  synthetic data for tests and CI
│   ├── make_demo_sample.py     builds the demo sample from fraudTest.csv
│   ├── upload_model.py         pushes the model and its card to the Hub
│   └── deploy_space.py         assembles and pushes the Space
├── src/fraud/
│   ├── data.py                 loading, schema validation, de-duplication, time split
│   ├── features.py             point-in-time feature engineering
│   ├── models.py               estimators + single-source imbalance handling
│   ├── evaluate.py             PR-AUC, precision/recall/FPR, recall@FPR, threshold selection
│   ├── pipeline.py             builds train / validation / test matrices
│   ├── experiments.py          validation-only model selection
│   ├── train.py                final fit, threshold on validation, one test evaluation
│   ├── predict.py              batch scoring of raw transactions
│   ├── quality.py + sql/       SQL data-quality checks and profiles (DuckDB)
│   ├── monitor.py              label-free drift monitoring (PSI, alert volume)
│   ├── online.py               one-at-a-time scoring with per-card state
│   └── service.py              FastAPI scoring service
├── tests/                      leakage, feature, metric, SQL, monitoring, online, API, end-to-end
├── packages.txt                system packages for Streamlit Community Cloud (libgomp1)
├── Dockerfile                  scoring API image (docker/constraints.txt pins library versions)
└── .github/workflows/ci.yml    pytest on Python 3.11, then docker build
```

## Limitations

* **Simulated data.** Sparkov fraud patterns are cleaner than real card fraud, which is why
  ranking metrics are so high; results will not transfer directly to real transactions.
* **Shift between periods.** The test fraud rate (0.39%) is lower than validation (0.63%),
  and the model is weaker on the later test period: PR-AUC 0.9821 → 0.9584, recall
  0.9272 → 0.8695 and precision 0.9649 → 0.9579 from validation to test at the same
  threshold. A real deployment would need monitoring and periodic retraining /
  threshold recalibration.
* **SMOTE on one-hot and binary features.** The selected model uses plain SMOTE, which
  creates synthetic frauds by interpolating between neighbouring frauds in every column.
  One-hot category columns (e.g. `cat_gas_transport`) and binary flags (`is_night`,
  `is_weekend`, `is_first_txn`) therefore get fractional values such as 0.4, so synthetic rows are not realistic
  transactions. This is milder than v1, where interpolated label-encoded integers turned
  into unrelated categories, but it is the same kind of problem. SMOTENC (which keeps
  categorical columns valid) or class weighting would avoid it; SMOTENC is a possible next
  step. The model was deliberately **not** switched after the fact:
  the test set has already been seen, so changing the model now would be choosing it
  after looking at test results. Besides, `lightgbm` + `none` (no resampling) is within
  0.002 validation PR-AUC of `lightgbm` + `smote` (0.9803 vs 0.9821), so the conclusions do not depend
  on SMOTE.
* **Online scoring is a single process.** Per-card state lives in memory, so the API runs
  one worker and loses state on restart; production would keep it in a shared feature store
  and consume a message stream. Latency (about 31 ms p50) is dominated by pandas overhead; a
  latency-critical path would need an incremental feature implementation, guarded by the
  existing online-vs-batch parity tests.
* **Monitoring is an offline report.** Drift is computed on demand; there is no scheduled job,
  dashboard or alerting, and no label-based performance tracking once chargebacks arrive.
* **Non-stationary features.** `card_tenure_days` and `card_txn_index` grow with time and
  drift by construction (see the monitoring results).
* **Single run per configuration.** Hyperparameters are defaults, not tuned, and there are
  no repeated runs or confidence intervals.
