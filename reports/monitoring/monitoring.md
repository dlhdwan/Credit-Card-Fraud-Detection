# Drift monitoring report

Reference: `fraudTrain.csv` from 2020-04-22 12:13:38; current: `fraudTest.csv`. Labels are not read.

PSI: < 0.1 stable, 0.1-0.25 moderate, > 0.25 significant.

## Per period

| period | txns | mean_score | alerts_per_1k | score_psi | max_feature_psi | most_drifted_feature | features_psi_gt_0.25 |
|---|---|---|---|---|---|---|---|
| reference | 150481 | 0.0058 | 6.0539 | 0.0000 | 0.0000 |  | 0 |
| 2020-06 | 30058 | 0.0040 | 4.1254 | 0.0018 | 8.0095 | card_tenure_days | 2 |
| 2020-07 | 85848 | 0.0032 | 3.4596 | 0.0044 | 8.1741 | card_tenure_days | 2 |
| 2020-08 | 88759 | 0.0037 | 4.0785 | 0.0177 | 8.2830 | card_tenure_days | 2 |
| 2020-09 | 69533 | 0.0041 | 4.3289 | 0.0597 | 8.0561 | card_tenure_days | 2 |
| 2020-10 | 69348 | 0.0048 | 5.0614 | 0.0776 | 8.1205 | card_tenure_days | 2 |
| 2020-11 | 72635 | 0.0037 | 3.9375 | 0.0582 | 8.2828 | card_tenure_days | 2 |
| 2020-12 | 139538 | 0.0015 | 1.6196 | 0.0047 | 8.2278 | card_tenure_days | 4 |

## Feature PSI (whole current data vs reference)

| feature | psi | status |
|---|---|---|
| card_tenure_days | 8.1733 | significant |
| card_txn_index | 1.1245 | significant |
| txn_count_prior_7d | 0.1021 | moderate |
| txn_count_prior_24h | 0.0569 | stable |
| secs_since_prev | 0.0139 | stable |
| speed_kmh_from_prev | 0.0112 | stable |
| txn_count_prior_1h | 0.0070 | stable |
| dayofweek | 0.0046 | stable |
| age_years | 0.0014 | stable |
| amt_zscore_prior_7d | 0.0013 | stable |
| is_weekend | 0.0008 | stable |
| amt_ratio_prior_7d | 0.0002 | stable |
| log_amt | 0.0002 | stable |
| home_merchant_km | 0.0001 | stable |
| hour | 0.0001 | stable |
| km_from_prev_merchant | 0.0000 | stable |
| cat_food_dining | 0.0000 | stable |
| cat_personal_care | 0.0000 | stable |
| log_city_pop | 0.0000 | stable |
| cat_grocery_net | 0.0000 | stable |
| cat_shopping_pos | 0.0000 | stable |
| cat_travel | 0.0000 | stable |
| cat_misc_pos | 0.0000 | stable |
| cat_misc_net | 0.0000 | stable |
| is_night | 0.0000 | stable |
| cat_health_fitness | 0.0000 | stable |
| cat_gas_transport | 0.0000 | stable |
| cat_entertainment | 0.0000 | stable |
| cat_grocery_pos | 0.0000 | stable |
| cat_kids_pets | 0.0000 | stable |
| cat_home | 0.0000 | stable |
| cat_shopping_net | 0.0000 | stable |
| is_first_txn | 0.0000 | stable |
