-- Descriptive profiles of a raw transaction file, run with DuckDB over the view `tx`.
-- Used by `python -m fraud.quality` and the v2 notebook to investigate the data.

-- name: overview
-- requires: merchant
SELECT
    COUNT(*)                                   AS rows,
    COUNT(DISTINCT cc_num)                     AS cards,
    COUNT(DISTINCT merchant)                   AS merchants,
    COUNT(DISTINCT category)                   AS categories,
    MIN(TRY_CAST(trans_date_trans_time AS TIMESTAMP)) AS first_txn,
    MAX(TRY_CAST(trans_date_trans_time AS TIMESTAMP)) AS last_txn,
    ROUND(MIN(amt), 2)                         AS min_amt,
    ROUND(MEDIAN(amt), 2)                      AS median_amt,
    ROUND(MAX(amt), 2)                         AS max_amt
FROM tx;

-- name: unix_time_offset_days
-- requires: unix_time
-- unix_time in the Kaggle files is shifted by about 7 years relative to
-- trans_date_trans_time, so the pipeline only uses trans_date_trans_time.
SELECT
    ROUND((unix_time - epoch(TRY_CAST(trans_date_trans_time AS TIMESTAMP))) / 86400.0) AS offset_days,
    COUNT(*) AS rows
FROM tx
GROUP BY 1
ORDER BY rows DESC
LIMIT 5;

-- name: merchant_distance_from_home_deg
-- Sparkov places every merchant within about 1 degree of the cardholder's home.
SELECT
    ROUND(MAX(ABS(merch_lat - lat)), 3)   AS max_abs_dlat,
    ROUND(MAX(ABS(merch_long - long)), 3) AS max_abs_dlong
FROM tx;

-- name: monthly_volume
-- requires: is_fraud
SELECT
    date_trunc('month', TRY_CAST(trans_date_trans_time AS TIMESTAMP)) AS month,
    COUNT(*)                         AS txns,
    SUM(is_fraud)                    AS frauds,
    ROUND(100.0 * AVG(is_fraud), 3)  AS fraud_rate_pct,
    ROUND(AVG(amt), 2)               AS avg_amt
FROM tx
GROUP BY 1
ORDER BY 1;

-- name: by_category
-- requires: is_fraud
SELECT
    category,
    COUNT(*)                         AS txns,
    SUM(is_fraud)                    AS frauds,
    ROUND(100.0 * AVG(is_fraud), 3)  AS fraud_rate_pct,
    ROUND(MEDIAN(amt) FILTER (WHERE is_fraud = 1), 2) AS median_fraud_amt,
    ROUND(MEDIAN(amt) FILTER (WHERE is_fraud = 0), 2) AS median_legit_amt
FROM tx
GROUP BY 1
ORDER BY fraud_rate_pct DESC;

-- name: by_hour
-- requires: is_fraud
SELECT
    hour(TRY_CAST(trans_date_trans_time AS TIMESTAMP)) AS hour,
    COUNT(*)                         AS txns,
    SUM(is_fraud)                    AS frauds,
    ROUND(100.0 * AVG(is_fraud), 3)  AS fraud_rate_pct
FROM tx
GROUP BY 1
ORDER BY 1;

-- name: fraud_bursts_per_card
-- requires: is_fraud
-- How fraud shows up on a card: number of fraudulent transactions per
-- compromised card and the time span they cover.
SELECT
    COUNT(*)                                           AS compromised_cards,
    ROUND(MEDIAN(n), 1)                                AS median_frauds_per_card,
    ROUND(MEDIAN(span_hours), 1)                       AS median_burst_hours
FROM (
    SELECT cc_num,
           COUNT(*) AS n,
           date_diff('minute', MIN(TRY_CAST(trans_date_trans_time AS TIMESTAMP)),
                               MAX(TRY_CAST(trans_date_trans_time AS TIMESTAMP))) / 60.0 AS span_hours
    FROM tx WHERE is_fraud = 1 GROUP BY cc_num
);
