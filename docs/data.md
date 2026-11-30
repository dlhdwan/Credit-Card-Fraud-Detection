# Dataset

Source: [Kaggle – Credit Card Transactions Fraud Detection Dataset](https://www.kaggle.com/datasets/kartik2112/fraud-detection)
(licence: [CC0 1.0, public domain](https://creativecommons.org/publicdomain/zero/1.0/))

## 1. Overview

The dataset contains **simulated** credit-card transactions, both legitimate and fraudulent,
from **2019-01-01 to 2020-12-31**.

* **Scale:** transactions of **1,000 customers** at **800 merchants**.
* **Origin:** generated with the **Sparkov Data Generation** tool (Brandon Harris).
* **How it is simulated:** the `Faker` library combined with customer profiles produces
  transaction distributions that depend on age, gender and area (urban/rural).

Because the data is simulated, fraud patterns are cleaner than in real card data;
see the Limitations section of the README.

The Kaggle download has two files, which this project uses as follows:

| File | Period | Used as |
|---|---|---|
| `fraudTrain.csv` | 2019-01-01 .. 2020-06-21 | train (all but the last 60 days) + validation (last 60 days) |
| `fraudTest.csv` | 2020-06-21 .. 2020-12-31 | test, scored once at the end |

Put both files in `data/raw/` (git-ignored; data is never committed).

## 2. Raw columns

### Transaction and target
* **`trans_date_trans_time`**: date and time of the transaction.
* **`amt`**: transaction amount (USD).
* **`trans_num`**: unique transaction id (used to de-duplicate rows).
* **`unix_time`**: transaction time as a UNIX timestamp.
* **`is_fraud`**: **target**, `1` for fraud and `0` for a legitimate transaction.

### Cardholder
* **`cc_num`**: credit-card number (the key for per-card history features).
* **`first` / `last`**: cardholder first and last name.
* **`gender`**: cardholder gender.
* **`dob`**: cardholder date of birth (used to compute age).
* **`job`**: cardholder occupation.

### Location
* **`street` / `city` / `state` / `zip`**: cardholder home address.
* **`lat` / `long`**: cardholder home coordinates.
* **`city_pop`**: population of the cardholder's city (a proxy for urban/rural).
* **`merch_lat` / `merch_long`**: coordinates of the merchant where the transaction happened.

### Merchant
* **`merchant`**: merchant name.
* **`category`**: merchant category (e.g. grocery, shopping, gas/transport).

## 3. Columns used by the v2 model

Only these raw columns are required: `trans_date_trans_time`, `cc_num`, `category`, `amt`,
`lat`, `long`, `city_pop`, `dob`, `trans_num`, `merch_lat`, `merch_long` (plus `is_fraud`
for training/evaluation). See `src/fraud/data.py` for schema validation.

Deliberately **not** used as model inputs:

* Names, street, `merchant`, `city`, `state`, `zip`, `job`: high-cardinality identity
  columns that let a model memorise specific customers or merchants instead of learning
  behaviour that transfers to new ones.
* `gender`: a sensitive attribute.

## 4. Engineered features (v2)

All behavioural features for a transaction at time *t* use only the **same card's earlier
transactions** (strictly before *t*) and never read labels. See `src/fraud/features.py`.

| Group | Features |
|---|---|
| Amount | `log_amt` |
| Time | `hour`, `dayofweek`, `is_night`, `is_weekend` |
| Customer profile | `age_years`, `log_city_pop` |
| Card history | `is_first_txn`, `card_txn_index`, `card_tenure_days`, `secs_since_prev` |
| Velocity | `txn_count_prior_1h`, `txn_count_prior_24h`, `txn_count_prior_7d` |
| Amount vs. the card's prior 7 days | `amt_ratio_prior_7d`, `amt_zscore_prior_7d` |
| Geolocation | `home_merchant_km`, `km_from_prev_merchant`, `speed_kmh_from_prev` ("impossible travel") |
| Category | one-hot `cat_*`, categories fixed from the training split |
