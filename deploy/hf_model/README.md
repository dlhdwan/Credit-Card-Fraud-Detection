---
library_name: sklearn
tags:
  - tabular-classification
  - fraud-detection
  - lightgbm
  - imbalanced-learn
  - credit-card
pipeline_tag: tabular-classification
---

# Credit card fraud detection v2 (LightGBM + SMOTE)

Model artifact for [dlhdwan/Credit-Card-Fraud-Detection](https://github.com/dlhdwan/Credit-Card-Fraud-Detection)
and the [live demo](https://huggingface.co/spaces/dlhdwan/credit-card-fraud-detection-demo).
It scores card transactions with a fraud probability and raises an alert above a threshold
chosen on a validation period.

## Files

| File | Content |
|---|---|
| `model.joblib` | dict with `model` (imblearn pipeline: SMOTE → LightGBM), `categories`, `feature_columns`, `threshold` (0.2389), `config`, `trained_at`, `versions` |
| `metrics.json`, `report.md` | validation and test metrics of the training run |
| `config.yaml` | the exact configuration of the run |
| `feature_importance.csv` | permutation importance on validation |

## How to use

The features are computed by the project's own code, so install the package from GitHub
with the same library versions the model was trained with (Python 3.11, pandas 3.1.1,
numpy 2.4.6, scikit-learn 1.9.1, LightGBM 4.7.0, imbalanced-learn 0.14.2, joblib 1.6.0):

```python
from huggingface_hub import hf_hub_download
from fraud.data import load_transactions
from fraud.predict import load_artifact, score_frame

artifact = load_artifact(hf_hub_download("dlhdwan/credit-card-fraud-detection-v2", "model.joblib"))
raw = load_transactions("transactions.csv", require_label=False)   # raw Kaggle/Sparkov columns
scores = score_frame(artifact, raw, score_from="2020-07-08")         # rows before: card history only
```

`model.joblib` is a pickle: only load it from a source you trust.

## Data

[Kaggle – Credit Card Transactions Fraud Detection Dataset](https://www.kaggle.com/datasets/kartik2112/fraud-detection)
(CC0 1.0): **simulated** transactions generated with the Sparkov tool, 2019-01-01 to 2020-12-31.

| Split | Period | Rows | Fraud |
|---|---|---|---|
| Train | 2019-01-01 .. 2020-04-22 | 1,146,194 | 0.57% |
| Validation | 2020-04-22 .. 2020-06-21 (last 60 days of `fraudTrain.csv`) | 150,481 | 0.63% |
| Test | 2020-06-21 .. 2020-12-31 (`fraudTest.csv`) | 555,719 | 0.39% |

## Features

Point-in-time: every behavioural feature for a transaction at time *t* uses only the same
card's transactions strictly before *t* and never reads labels.

* amount (`log_amt`), hour, weekday, night and weekend flags, age, log city population;
* card history: first transaction flag, transaction index, tenure, seconds since previous;
* velocity: number of the card's transactions in the prior 1h / 24h / 7d;
* amount relative to the card's prior-7-day mean and standard deviation;
* home-to-merchant distance, distance and implied speed from the previous merchant;
* one-hot merchant category.

Identity columns (merchant, city, job, state, zip) and gender are not used.

## Training and selection

12 model × imbalance combinations (HistGradientBoosting, LightGBM, XGBoost, logistic regression ×
none / class weight / SMOTE) were compared on the validation period only. LightGBM + SMOTE had
the highest validation PR-AUC (0.9821); the top tree models are within about 0.006, so the
ranking among them is weak evidence. The threshold maximises F1 on validation.

## Metrics

Threshold 0.2389, chosen on validation; the test period was scored after everything was frozen.

| Metric | Validation | Test |
|---|---|---|
| PR-AUC | 0.9821 | 0.9584 |
| ROC-AUC | 0.9995 | 0.9983 |
| Precision | 0.9649 | 0.9579 |
| Recall | 0.9272 | 0.8695 |
| F1 | 0.9457 | 0.9115 |
| False-positive rate | 0.00021 | 0.00015 |
| Alerts per 1,000 transactions | 6.05 | 3.50 |
| Recall at FPR ≤ 0.1% | 0.9673 | 0.9436 |

On the test period: 1,865 frauds caught, 82 false alarms, 280 frauds missed.

## Limitations

* **Simulated data.** Sparkov fraud is cleaner than real card fraud; do not expect these
  numbers on real transactions.
* **Period shift.** The test period has a lower fraud rate (0.39% vs 0.63%) and lower recall
  than validation; a deployment would need monitoring and threshold recalibration.
* **SMOTE caveat.** SMOTE interpolates one-hot category columns and binary flags (`is_night`,
  `is_weekend`, `is_first_txn`) into fractional values, so synthetic training rows are not
  realistic transactions. SMOTENC or class weighting would avoid this. LightGBM without
  resampling is within 0.002 validation PR-AUC (0.9803).
* **Non-stationary features.** `card_tenure_days` and `card_txn_index` grow with time and drift
  by construction; their importance is near zero.
* **Card history matters.** Scores assume each card's previous 7 days of transactions are in
  the input; with less history, velocity and amount-history features are understated.
* The test set was scored more than once during development; no choice was made from those
  results (see the project README).
