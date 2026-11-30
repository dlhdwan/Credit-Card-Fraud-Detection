# v1 audit

v1 of this project lives in [`notebook/v1_Credit_Card_Fraud_Detection.ipynb`](../notebook/v1_Credit_Card_Fraud_Detection.ipynb)
and is kept unchanged as history. This document lists the problems found when reviewing it
and what v2 (`src/fraud/`) does instead.

## What v1 did right

* **Time-based train/validation split** instead of a random split.
* **Threshold chosen on validation** rather than fixed at 0.5.

## Problems and fixes

| # | v1 problem | Why it matters | v2 |
|---|---|---|---|
| 1 | Model choice and before/after-tuning comparisons were judged on the **test** set. | Test-set leakage into model selection: the reported test score is optimistically biased and no longer an unbiased estimate. | `fraud.experiments` compares models on **validation only**; `fraud.train` scores the test set **once**, after the model, imbalance strategy and threshold are frozen. |
| 2 | `RandomizedSearchCV` used random 3-fold CV on **SMOTE-resampled** data. | Synthetic points interpolated from held-out rows leak across folds, and random folds ignore time order (future → past). | No CV on resampled data. SMOTE, when used, sits inside an `imblearn` pipeline so only the training split passed to `.fit()` is resampled. Selection uses a chronological validation period. |
| 3 | `feature_engineering()` re-fit `LabelEncoder` on the test set; the `category_mappings` saved for the app were built from already-encoded integers. | The same category could get different codes in train and test, and the app's mapping was wrong. | `FeatureBuilder` fixes the category list on the training split and one-hot encodes every split (and the app) with it; categories unseen in training map to all zeros. |
| 4 | Merging rolling counts back on `(cc_num, timestamp)` duplicated rows: 1,296,675 → 1,296,715. | 40 duplicated transactions, some counted twice in training and evaluation. | Features are computed positionally on the sorted stream (no merge); `load_transactions` de-duplicates on `trans_num` and validates the schema. |
| 5 | Imbalance compensated **twice**: SMOTE (ratio 0.1) **and** `scale_pos_weight=(neg/pos)*2` or `is_unbalance`. SMOTE also interpolated label-encoded categorical integers. | Double compensation distorts probabilities and inflates false positives; interpolated category codes (e.g. 4.37) are meaningless categories. | Exactly **one** strategy per run (`none` / `class_weight` / `smote`), compared on validation. Categories are one-hot instead of ordinal integers, so a SMOTE point between two categories no longer lands on an unrelated category code. **Caveat:** SMOTE still interpolates one-hot and binary columns (`cat_*`, `is_night`, `is_weekend`, `is_first_txn`) into fractional values such as 0.4, so synthetic rows are not realistic transactions; SMOTENC or class weighting would avoid this. The selected model uses SMOTE; see Limitations in the README. |
| 6 | Test features were computed **without the card's training-period history** (cold start at the split boundary). | Train/serve inconsistency: a production scorer always knows a card's past activity, so early test rows looked artificially "new". | Features are computed on the combined chronological train+test stream. They only look backwards and never read labels, so test rows get the card's real history without leaking anything (enforced by tests). |
| 7 | The amount z-score window **included the current amount**. | The transaction being scored pulls the mean/std toward itself, dampening exactly the anomaly the feature should detect. | `amt_zscore_prior_7d` and `amt_ratio_prior_7d` use **prior transactions only**. |
| 8 | High-cardinality identity features (`merchant`, `city`, `job`, `state`) and `gender` were model inputs. | Encourages memorising individual customers/merchants instead of transferable behaviour; `gender` is a sensitive attribute. | These columns are excluded. The model uses behaviour (velocity, amount vs. history, travel speed, time) plus coarse profile (age, log city population, category). |
| 9 | README claimed LightGBM was the best model, but XGBoost had higher test F1 (0.719 vs 0.641). | The headline claim contradicted the notebook's own numbers. | Results in the README are copied from files produced by the pipeline (`reports/`). |
| 10 | Notebook-only; no tests; feature scaling for tree models; deprecated `pkg_resources` for version checks; the demo CSV held processed features instead of raw transactions. | Not reproducible or testable; the app could not score real transactions. | Installable package (`pyproject.toml`), config-driven CLI, pytest suite (including leakage tests) in CI, no scaling for tree models, versions recorded via `importlib.metadata` in every artifact, and the app scores **raw** Sparkov CSVs through the same code as training. |

## v1 baseline numbers

For the before/after comparison, the v1 models were evaluated on the same test file
(`fraudTest.csv`) with the threshold picked on validation:

| v1 model | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|
| XGBoost | 0.8542 | 0.6258 | 0.8452 | 0.7192 |
| LightGBM (called "best" in the v1 README) | 0.8505 | 0.5096 | 0.8648 | 0.6413 |

## How the leakage fixes are tested

`tests/test_features.py` checks the point-in-time property directly:

* appending future transactions must not change any earlier row's features;
* changing future amounts or locations, or flipping labels, must not change earlier features;
* velocity counts and amount statistics match hand-computed values;
* the "impossible travel" speed matches a hand-computed example;
* categories come from the training split only.
