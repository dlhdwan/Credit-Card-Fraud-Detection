# Credit Card Fraud Detection

Detecting fraudulent card transactions with **point-in-time behavioural features**, a
**chronological train / validation / test split**, and an evaluation that reports what
matters for a fraud team: precision, recall, false-positive rate and alert volume at a
threshold chosen on validation.

This is **v2** of the project. v1 was a single notebook with several evaluation and
leakage problems; they are documented in [`docs/v1_audit.md`](docs/v1_audit.md) and the
v1 notebook is kept unchanged in [`notebook/`](notebook/v1_Credit_Card_Fraud_Detection.ipynb).

## Problem

Given a stream of card transactions, score each one with a fraud probability and raise an
alert above a threshold. Fraud is rare (well under 1% of transactions), so accuracy and
ROC-AUC look excellent even for weak models; the useful questions are *how many frauds do
we catch* (recall), *how many alerts are real* (precision), and *how many legitimate
customers do we bother* (false-positive rate).

## Data

[Kaggle – Credit Card Transactions Fraud Detection Dataset](https://www.kaggle.com/datasets/kartik2112/fraud-detection):
**simulated** transactions generated with the Sparkov tool (1,000 customers, 800 merchants,
2019-01-01 to 2020-12-31). Details and column descriptions: [`docs/data.md`](docs/data.md).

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
* **Test scored once.** [`fraud.train`](src/fraud/train.py) fits the selected configuration,
  freezes the threshold on validation and only then scores the test set. Every run stores
  the model, merged config, metrics, package versions, PR curve and permutation feature
  importance.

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

## What changed from v1 and why

Short version (full table in [`docs/v1_audit.md`](docs/v1_audit.md)):

1. v1 picked models and compared tuning on the **test** set → v2 selects on validation and scores test once.
2. v1 cross-validated on SMOTE-resampled data with random folds → no CV on resampled data; SMOTE only touches the training split.
3. v1 re-fitted `LabelEncoder` on the test set and saved a broken category mapping for the app → categories are fixed on the training split and stored in the model artifact.
4. v1's rolling-feature merge duplicated 40 rows → features are computed without merges; rows are de-duplicated on `trans_num`.
5. v1 compensated for imbalance twice (SMOTE + doubled `scale_pos_weight`) and interpolated label-encoded categories → exactly one strategy per run and one-hot categories. Partly fixed: SMOTE still blends one-hot and binary columns (see Limitations).
6. v1 computed test features without the card's training history → features run on the full chronological stream.
7. v1's amount z-score included the current amount → prior transactions only.
8. v1 used identity columns and `gender` → excluded.
9. v1's README called LightGBM the best model although XGBoost had higher test F1 → numbers here come straight from `reports/`.
10. v1 was notebook-only with no tests → installable package, CLI, pytest suite, CI.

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

### Train and evaluate (scores test once)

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

### Streamlit app

```bash
python -m fraud.train          # the app loads artifacts/latest/model.joblib
streamlit run app/app.py
```

Upload a raw Sparkov CSV (for example a slice of `fraudTest.csv`). The app scores it with
the same code as batch prediction, lets you move the alert threshold (default: the stored
validation threshold), lists the alerts, and shows precision / recall / FPR when `is_fraud`
is present.

### Results notebook

[`notebook/v2_results.ipynb`](notebook/v2_results.ipynb) shows the data splits, the
validation-only model selection, validation vs. test metrics, the PR curve and feature
importance. It only reads `reports/`: it trains nothing and does not re-score the test set.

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
├── app/app.py                  Streamlit demo (raw CSV -> scores, alerts, metrics)
├── configs/default.yaml        experiment configuration (overridable with --set key=value)
├── data/raw/                   Kaggle CSVs (git-ignored)
├── docs/
│   ├── data.md                 dataset description
│   └── v1_audit.md             problems in v1 and how v2 fixes them
├── notebook/
│   ├── v1_Credit_Card_Fraud_Detection.ipynb   original v1 notebook (history, unchanged)
│   └── v2_results.ipynb        v2 results, read from reports/ (no training)
├── reports/
│   ├── experiments.md|csv      model x imbalance grid, validation only
│   └── final/                  the single test-set run of the selected configuration
├── scripts/make_synthetic_data.py   synthetic data for tests and CI
├── src/fraud/
│   ├── data.py                 loading, schema validation, de-duplication, time split
│   ├── features.py             point-in-time feature engineering
│   ├── models.py               estimators + single-source imbalance handling
│   ├── evaluate.py             PR-AUC, precision/recall/FPR, recall@FPR, threshold selection
│   ├── pipeline.py             builds train / validation / test matrices
│   ├── experiments.py          validation-only model selection
│   ├── train.py                final fit, threshold on validation, one test evaluation
│   └── predict.py              batch scoring of raw transactions
├── tests/                      leakage, feature, metric and end-to-end tests
└── .github/workflows/ci.yml    pytest on Python 3.11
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
* **Batch only.** Scoring is batch (`fraud.predict`, the app); there is no streaming or
  real-time serving, and the per-card history would need a feature store in production.
* **No drift monitoring yet.** Feature and score distributions are not tracked over time.
* **Single run per configuration.** Hyperparameters are defaults, not tuned, and there are
  no repeated runs or confidence intervals.
