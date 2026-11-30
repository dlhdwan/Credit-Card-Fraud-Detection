-- Data-quality checks for raw Sparkov transaction files, run with DuckDB
-- (`python -m fraud.quality`). Each block is one check over the view `tx`
-- and returns a single number: the count of violating rows (0 = pass).
--
-- severity: error -> the file must not be used for training/scoring
-- severity: warn  -> worth investigating, but not blocking
-- requires: col[, col] -> only run when these columns are present

-- name: duplicate_trans_num
-- severity: error
-- description: transaction ids that appear more than once
SELECT COUNT(*) - COUNT(DISTINCT trans_num) FROM tx;

-- name: null_required_fields
-- severity: error
-- description: rows with a null in any column the pipeline needs
SELECT COUNT(*) FROM tx
WHERE trans_date_trans_time IS NULL OR cc_num IS NULL OR category IS NULL OR amt IS NULL
   OR lat IS NULL OR long IS NULL OR city_pop IS NULL OR dob IS NULL OR trans_num IS NULL
   OR merch_lat IS NULL OR merch_long IS NULL;

-- name: unparseable_timestamp
-- severity: error
-- description: trans_date_trans_time values that are not valid timestamps
SELECT COUNT(*) FROM tx
WHERE trans_date_trans_time IS NOT NULL
  AND TRY_CAST(trans_date_trans_time AS TIMESTAMP) IS NULL;

-- name: non_positive_amount
-- severity: error
-- description: transaction amounts <= 0
SELECT COUNT(*) FROM tx WHERE amt <= 0;

-- name: invalid_label
-- severity: error
-- requires: is_fraud
-- description: is_fraud values other than 0 or 1
SELECT COUNT(*) FROM tx WHERE is_fraud IS NULL OR is_fraud NOT IN (0, 1);

-- name: invalid_coordinates
-- severity: error
-- description: home or merchant coordinates outside the valid lat/long range
SELECT COUNT(*) FROM tx
WHERE lat NOT BETWEEN -90 AND 90 OR merch_lat NOT BETWEEN -90 AND 90
   OR long NOT BETWEEN -180 AND 180 OR merch_long NOT BETWEEN -180 AND 180;

-- name: dob_after_transaction
-- severity: error
-- description: cardholder born after the transaction date
SELECT COUNT(*) FROM tx
WHERE TRY_CAST(dob AS DATE) > TRY_CAST(trans_date_trans_time AS DATE);

-- name: implausible_age
-- severity: warn
-- description: cardholder younger than 14 or older than 100 at transaction time
SELECT COUNT(*) FROM tx
WHERE date_diff('year', TRY_CAST(dob AS DATE), TRY_CAST(trans_date_trans_time AS DATE)) NOT BETWEEN 14 AND 100;

-- name: card_profile_changes
-- severity: warn
-- description: cards whose dob or home location changes between transactions
SELECT COUNT(*) FROM (
    SELECT cc_num FROM tx GROUP BY cc_num
    HAVING COUNT(DISTINCT dob) > 1 OR COUNT(DISTINCT lat) > 1 OR COUNT(DISTINCT long) > 1
);

-- name: unix_time_mismatch
-- severity: warn
-- requires: unix_time
-- description: rows where unix_time is more than 1 day away from trans_date_trans_time
SELECT COUNT(*) FROM tx
WHERE ABS(unix_time - epoch(TRY_CAST(trans_date_trans_time AS TIMESTAMP))) > 86400;
