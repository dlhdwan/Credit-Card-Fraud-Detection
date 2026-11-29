"""Loading, validating and splitting the Sparkov credit-card transaction data."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

TARGET = "is_fraud"
TIME_COL = "ts"

# Columns the pipeline actually needs from the raw Sparkov files.
REQUIRED_COLUMNS = [
    "trans_date_trans_time",
    "cc_num",
    "category",
    "amt",
    "lat",
    "long",
    "city_pop",
    "dob",
    "trans_num",
    "merch_lat",
    "merch_long",
]


def load_transactions(path: str | Path, require_label: bool = True) -> pd.DataFrame:
    """Read a raw Sparkov CSV, validate its schema and return it sorted by time.

    * drops the CSV's leftover index column (``Unnamed: 0``)
    * parses timestamps into a single ``ts`` column
    * removes duplicate ``trans_num`` rows (v1 silently created 40 duplicates)
    """
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    return prepare_transactions(df, require_label=require_label, source=str(path))


def prepare_transactions(
    df: pd.DataFrame, require_label: bool = True, source: str = "dataframe"
) -> pd.DataFrame:
    required = REQUIRED_COLUMNS + ([TARGET] if require_label else [])
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{source}: missing required columns {missing}")

    df = df.copy()
    df[TIME_COL] = pd.to_datetime(df["trans_date_trans_time"])
    df["dob"] = pd.to_datetime(df["dob"])

    n_before = len(df)
    df = df.drop_duplicates(subset="trans_num", keep="first")
    if len(df) != n_before:
        log.warning("%s: dropped %d duplicate trans_num rows", source, n_before - len(df))

    if df[REQUIRED_COLUMNS].isna().any().any():
        bad = df[REQUIRED_COLUMNS].isna().sum()
        raise ValueError(f"{source}: null values in required columns:\n{bad[bad > 0]}")
    if (df["amt"] < 0).any():
        raise ValueError(f"{source}: negative transaction amounts found")
    if require_label and not set(df[TARGET].unique()) <= {0, 1}:
        raise ValueError(f"{source}: {TARGET} must be 0/1")

    return df.sort_values([TIME_COL, "trans_num"], kind="stable").reset_index(drop=True)


def time_split(df: pd.DataFrame, valid_days: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by time: the last ``valid_days`` days become validation.

    A random split would leak the future into training (the same card's later
    behaviour would be visible while training), so only time-based splits are used.
    """
    cutoff = df[TIME_COL].max() - pd.Timedelta(days=valid_days)
    train = df[df[TIME_COL] <= cutoff]
    valid = df[df[TIME_COL] > cutoff]
    if train.empty or valid.empty:
        raise ValueError(f"valid_days={valid_days} leaves an empty train or validation set")
    return train, valid


def describe(df: pd.DataFrame) -> dict:
    """Small summary that is stored with every run for traceability."""
    out = {
        "rows": int(len(df)),
        "cards": int(df["cc_num"].nunique()),
        "start": str(df[TIME_COL].min()),
        "end": str(df[TIME_COL].max()),
    }
    if TARGET in df:
        out["fraud_rows"] = int(df[TARGET].sum())
        out["fraud_rate"] = float(df[TARGET].mean())
    return out
