---
title: Credit Card Fraud Detection Demo
emoji: 💳
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 8501
pinned: false
short_description: Leakage-safe credit-card fraud scoring (LightGBM)
models:
  - dlhdwan/credit-card-fraud-detection-v2
---

# Credit card fraud detection demo

Scores raw card transactions with the v2 model from
[dlhdwan/Credit-Card-Fraud-Detection](https://github.com/dlhdwan/Credit-Card-Fraud-Detection):
LightGBM on point-in-time features (velocity, amount vs. the card's own history,
impossible-travel speed), with the threshold chosen on a validation period.

* Click **Use sample data** to score 297 cards from the Kaggle test period (simulated Sparkov
  data, CC0), or upload a CSV with the original Kaggle columns.
* The first 7 days are used as card history only; the rest is scored.
* Move the threshold slider to trade recall against alert volume; precision, recall and
  false-positive rate are shown when the data has labels.

The model is downloaded at start-up from
[dlhdwan/credit-card-fraud-detection-v2](https://huggingface.co/dlhdwan/credit-card-fraud-detection-v2),
which also has the model card, metrics and limitations. This Space runs on free CPU hardware
and sleeps when idle, so the first visit can take about a minute.
