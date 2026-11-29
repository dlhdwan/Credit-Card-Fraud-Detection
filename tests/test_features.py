"""Leakage tests: features must only depend on the card's *earlier* transactions."""

import numpy as np
import pandas as pd
import pytest

from fraud.data import TIME_COL, prepare_transactions
from fraud.features import NUMERIC_FEATURES, FeatureBuilder, build_stream_features


def test_prefix_features_do_not_change_when_future_rows_are_added(synthetic_frame):
    full = build_stream_features(synthetic_frame)
    cut = synthetic_frame[TIME_COL].quantile(0.6)
    prefix = synthetic_frame[synthetic_frame[TIME_COL] <= cut]
    partial = build_stream_features(prefix)
    pd.testing.assert_frame_equal(full.loc[prefix.index], partial)


def test_features_ignore_future_changes_and_labels(synthetic_frame):
    base = build_stream_features(synthetic_frame)
    tampered = synthetic_frame.copy()
    cut = tampered[TIME_COL].quantile(0.5)
    future = tampered[TIME_COL] > cut
    tampered.loc[future, "amt"] *= 50                      # wild future amounts
    tampered.loc[future, ["merch_lat", "merch_long"]] += 20  # far-away future merchants
    tampered["is_fraud"] = 1 - tampered["is_fraud"]        # flipped labels everywhere
    changed = build_stream_features(tampered)
    past = ~future
    pd.testing.assert_frame_equal(base.loc[past], changed.loc[past])


def _toy():
    rows = [  # card 1: three quick purchases, card 2: one purchase
        ("2020-01-01 10:00:00", 1, 10.0, "a"), ("2020-01-01 10:20:00", 1, 30.0, "b"),
        ("2020-01-01 10:50:00", 1, 500.0, "c"), ("2020-01-03 09:00:00", 1, 20.0, "d"),
        ("2020-01-01 10:30:00", 2, 99.0, "e"),
    ]
    df = pd.DataFrame(rows, columns=["trans_date_trans_time", "cc_num", "amt", "trans_num"])
    df = df.assign(category="misc_net", lat=40.0, long=-75.0, city_pop=1000, dob="1990-01-01",
                   merch_lat=40.0, merch_long=-75.0, is_fraud=0)
    return prepare_transactions(df)


def test_velocity_and_amount_history_match_hand_computation():
    df = _toy()
    f = build_stream_features(df).set_index(df["trans_num"])
    # counts exclude the current transaction
    assert f.loc["a", "txn_count_prior_1h"] == 0
    assert f.loc["b", "txn_count_prior_1h"] == 1
    assert f.loc["c", "txn_count_prior_1h"] == 2
    assert f.loc["d", "txn_count_prior_1h"] == 0
    assert f.loc["d", "txn_count_prior_7d"] == 3
    assert f.loc["e", "txn_count_prior_24h"] == 0  # another card's activity is not counted
    # amount ratio uses the mean of *previous* amounts only: 500 / (mean(10, 30) + 1)
    assert f.loc["c", "amt_ratio_prior_7d"] == pytest.approx(500 / 21, rel=1e-5)
    assert f.loc["a", "is_first_txn"] == 1 and f.loc["b", "is_first_txn"] == 0
    assert f.loc["b", "secs_since_prev"] == 20 * 60


def test_impossible_travel_speed():
    df = _toy()
    df.loc[df["trans_num"] == "b", "merch_lat"] = 41.0  # ~111 km north, 20 minutes later
    f = build_stream_features(df).set_index(df["trans_num"])
    assert f.loc["b", "km_from_prev_merchant"] == pytest.approx(111.2, abs=0.5)
    assert f.loc["b", "speed_kmh_from_prev"] == pytest.approx(111.2 * 3, abs=2)


def test_feature_builder_uses_training_categories(synthetic_frame):
    fb = FeatureBuilder().fit(synthetic_frame)
    other = synthetic_frame.head(50).copy()
    other.loc[other.index[0], "category"] = "never_seen_before"
    X = fb.transform(other)
    assert list(X.columns) == fb.feature_columns
    assert X.loc[other.index[0], [c for c in X.columns if c.startswith("cat_")]].sum() == 0
    assert not X[NUMERIC_FEATURES].isna().any().any()
    assert np.isfinite(X.to_numpy()).all()
