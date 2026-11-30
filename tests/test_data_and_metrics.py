import numpy as np
import pandas as pd
import pytest

from fraud.data import TIME_COL, prepare_transactions, time_split
from fraud.evaluate import metrics_at_threshold, recall_at_fpr, select_threshold


def test_duplicates_are_removed_and_schema_is_checked(synthetic_frame):
    raw = synthetic_frame.drop(columns=[TIME_COL]).head(20)
    doubled = pd.concat([raw, raw.head(3)])
    assert len(prepare_transactions(doubled)) == 20
    with pytest.raises(ValueError, match="missing required columns"):
        prepare_transactions(raw.drop(columns=["amt"]))


def test_time_split_has_no_overlap(synthetic_frame):
    train, valid = time_split(synthetic_frame, valid_days=30)
    assert train[TIME_COL].max() < valid[TIME_COL].min()
    assert len(train) + len(valid) == len(synthetic_frame)


def test_metrics_at_threshold():
    y = np.array([0, 0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.7, 0.3, 0.8, 0.4])
    m = metrics_at_threshold(y, p, 0.5)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 3)
    assert m["precision"] == 0.5 and m["recall"] == 0.5 and m["fpr"] == 0.25


def test_threshold_selection():
    rng = np.random.default_rng(0)
    y = rng.random(5000) < 0.02
    p = np.clip(y * 0.6 + rng.normal(0.2, 0.15, 5000), 0, 1)
    thr = select_threshold(y, p, "target_recall", 0.9)
    assert metrics_at_threshold(y, p, thr)["recall"] >= 0.9
    # the chosen threshold is the strictest one that still meets the target
    assert metrics_at_threshold(y, p, np.nextafter(thr, 1))["recall"] < 0.9
    assert 0 < select_threshold(y, p, "max_f1") < 1
    assert recall_at_fpr(y, p, 1.0) == 1.0
