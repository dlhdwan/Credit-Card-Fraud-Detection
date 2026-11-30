"""Builds train / validation / test matrices from the raw files."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd

from .data import TARGET, TIME_COL, describe, load_transactions, time_split
from .features import FeatureBuilder, build_stream_features

log = logging.getLogger(__name__)


@dataclass
class Datasets:
    X_train: pd.DataFrame
    y_train: pd.Series
    X_valid: pd.DataFrame
    y_valid: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    builder: FeatureBuilder
    summary: dict


def build_datasets(cfg: dict) -> Datasets:
    dcfg = cfg["data"]
    train_raw = load_transactions(dcfg["train_path"])
    test_raw = load_transactions(dcfg["test_path"])

    overlap = set(train_raw["trans_num"]) & set(test_raw["trans_num"])
    if overlap:
        raise ValueError(f"{len(overlap)} transactions appear in both train and test files")
    if test_raw[TIME_COL].min() < train_raw[TIME_COL].max():
        log.warning("Test period starts before the train period ends - check the input files")

    # Features are computed over the combined chronological stream so that test
    # transactions can use the card's history from the training period, exactly
    # like a production scorer would. Every feature only looks backwards in time
    # and never reads labels, so this does not leak test information into training.
    stream = (
        pd.concat([train_raw.assign(_part="train"), test_raw.assign(_part="test")])
        .sort_values([TIME_COL, "trans_num"], kind="stable")
        .reset_index(drop=True)
    )
    log.info("Computing point-in-time features for %d transactions", len(stream))
    stream_feats = build_stream_features(stream)

    trainval = stream[stream["_part"] == "train"]
    test = stream[stream["_part"] == "test"]
    train, valid = time_split(trainval, dcfg["valid_days"])

    builder = FeatureBuilder().fit(train)
    summary = {"train": describe(train), "valid": describe(valid), "test": describe(test)}
    for name, part in summary.items():
        log.info("%-5s %s", name, part)

    return Datasets(
        X_train=builder.transform(train, stream_feats), y_train=train[TARGET],
        X_valid=builder.transform(valid, stream_feats), y_valid=valid[TARGET],
        X_test=builder.transform(test, stream_feats), y_test=test[TARGET],
        builder=builder, summary=summary,
    )
