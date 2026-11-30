"""Point-in-time feature engineering.

Every behavioural feature for a transaction at time ``t`` is computed only from
the *same card's earlier transactions* (strictly before ``t``). Labels are never
read here. That makes it safe to compute features on the full chronological
stream (train + test history together), which mirrors production: when a
transaction arrives, the card's past activity is known but its future is not.

The test-suite checks this property directly (``tests/test_features.py``):
appending or changing future rows must not change any earlier row's features.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import TIME_COL

EARTH_RADIUS_KM = 6371.0
MAX_GAP_SECONDS = 30 * 24 * 3600  # cap for "time since previous transaction"

NUMERIC_FEATURES = [
    # amount
    "log_amt",
    # time of day / week
    "hour",
    "dayofweek",
    "is_night",
    "is_weekend",
    # customer profile (non-identifying)
    "age_years",
    "log_city_pop",
    # card history
    "is_first_txn",
    "card_txn_index",
    "card_tenure_days",
    "secs_since_prev",
    # velocity (prior transactions only)
    "txn_count_prior_1h",
    "txn_count_prior_24h",
    "txn_count_prior_7d",
    # amount relative to the card's own recent behaviour
    "amt_ratio_prior_7d",
    "amt_zscore_prior_7d",
    # geolocation
    "home_merchant_km",
    "km_from_prev_merchant",
    "speed_kmh_from_prev",
]


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(x, dtype=float)) for x in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def _prior_rolling(df: pd.DataFrame, window: str, agg: str) -> pd.Series:
    """Rolling aggregate of ``amt`` over the card's transactions in [t - window, t).

    ``closed="left"`` excludes the current transaction (and any other transaction
    at exactly the same timestamp), so the feature only uses information that
    existed before the transaction happened.
    """
    rolled = (
        df.groupby("cc_num", sort=False)
        .rolling(window, on=TIME_COL, closed="left")["amt"]
        .agg(agg)
    )
    # ``df`` is sorted by (cc_num, time), and groupby(sort=False) keeps that
    # order, so the result is row-aligned with ``df``. (The result's index
    # differs between pandas versions, so it is not used for alignment.)
    if len(rolled) != len(df):  # pragma: no cover - defensive
        raise RuntimeError("rolling result is not aligned with the input")
    return pd.Series(rolled.to_numpy(), index=df.index)


def build_stream_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the numeric point-in-time features for a prepared transaction frame.

    ``df`` must come from :func:`fraud.data.prepare_transactions`. The returned
    frame has the same index and row order as ``df``.
    """
    out = pd.DataFrame(index=df.index)
    # stable sort per card so diffs/rolling windows see transactions in time order
    s = df.sort_values(["cc_num", TIME_COL, "trans_num"], kind="stable")

    ts = s[TIME_COL]
    by_card = s.groupby("cc_num", sort=False)

    # --- amount, calendar, profile ------------------------------------------------
    out["log_amt"] = np.log1p(df["amt"])
    out["hour"] = df[TIME_COL].dt.hour
    out["dayofweek"] = df[TIME_COL].dt.day_of_week
    out["is_night"] = ((out["hour"] >= 22) | (out["hour"] <= 5)).astype(int)
    out["is_weekend"] = (out["dayofweek"] >= 5).astype(int)
    out["age_years"] = (df[TIME_COL] - df["dob"]).dt.days / 365.25
    out["log_city_pop"] = np.log1p(df["city_pop"])

    # --- card history ------------------------------------------------------------
    idx = by_card.cumcount()
    out["card_txn_index"] = idx
    out["is_first_txn"] = (idx == 0).astype(int)
    first_seen = by_card[TIME_COL].transform("min")
    out["card_tenure_days"] = (ts - first_seen).dt.total_seconds() / 86400

    gap = by_card[TIME_COL].diff().dt.total_seconds()
    out["secs_since_prev"] = gap.fillna(MAX_GAP_SECONDS).clip(upper=MAX_GAP_SECONDS)

    # --- velocity: number of the card's transactions in the previous window --------
    for window, name in [("1h", "1h"), ("24h", "24h"), ("7D", "7d")]:
        out[f"txn_count_prior_{name}"] = _prior_rolling(s, window, "count").fillna(0)

    # --- amount vs the card's own previous 7 days ------------------------------
    mean7 = _prior_rolling(s, "7D", "mean")
    std7 = _prior_rolling(s, "7D", "std")
    amt = s["amt"]
    out["amt_ratio_prior_7d"] = (amt / (mean7 + 1.0)).fillna(1.0)
    out["amt_zscore_prior_7d"] = ((amt - mean7) / (std7.fillna(0) + 1.0)).fillna(0.0)

    # --- geolocation -------------------------------------------------------------
    out["home_merchant_km"] = haversine_km(df["lat"], df["long"], df["merch_lat"], df["merch_long"])
    prev_lat = by_card["merch_lat"].shift(1)
    prev_lon = by_card["merch_long"].shift(1)
    km_prev = pd.Series(haversine_km(prev_lat, prev_lon, s["merch_lat"], s["merch_long"]), index=s.index)
    out["km_from_prev_merchant"] = km_prev.fillna(0.0)
    # "impossible travel": implied speed between consecutive purchase locations
    hours = (gap / 3600).clip(lower=1 / 60)  # at least one minute
    out["speed_kmh_from_prev"] = (km_prev / hours).fillna(0.0)

    return out[NUMERIC_FEATURES].astype("float32")


class FeatureBuilder:
    """Turns prepared transactions into a model matrix.

    The only fitted state is the list of merchant categories seen in training,
    which is stored in the model artifact so training and serving produce
    identical columns (v1 re-fitted label encoders on the test set instead).
    """

    def __init__(self, categories: list[str] | None = None):
        self.categories = categories

    def fit(self, df: pd.DataFrame) -> "FeatureBuilder":
        self.categories = sorted(df["category"].astype(str).unique())
        return self

    @property
    def feature_columns(self) -> list[str]:
        if self.categories is None:
            raise RuntimeError("FeatureBuilder is not fitted")
        return NUMERIC_FEATURES + [f"cat_{c}" for c in self.categories]

    def transform(self, df: pd.DataFrame, stream_features: pd.DataFrame | None = None) -> pd.DataFrame:
        """Build the matrix for ``df``.

        Pass ``stream_features`` (from :func:`build_stream_features` on a longer
        history) to reuse history that precedes ``df``; otherwise they are
        computed from ``df`` alone.
        """
        if self.categories is None:
            raise RuntimeError("FeatureBuilder is not fitted")
        num = build_stream_features(df) if stream_features is None else stream_features.loc[df.index]
        cat = df["category"].astype(str)
        onehot = pd.DataFrame(
            {f"cat_{c}": (cat == c).astype("float32") for c in self.categories}, index=df.index
        )  # unseen categories -> all zeros
        return pd.concat([num, onehot], axis=1)[self.feature_columns]
