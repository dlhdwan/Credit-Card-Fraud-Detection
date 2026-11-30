"""Drift monitoring (PSI) and online scoring parity with batch scoring."""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

from fraud.data import TARGET, TIME_COL
from fraud.features import FeatureBuilder, build_stream_features
from fraud.monitor import drift_report, psi, score_periods
from fraud.online import OnlineScorer


@pytest.fixture(scope="module")
def artifact(synthetic_frame):
    builder = FeatureBuilder().fit(synthetic_frame)
    X = builder.transform(synthetic_frame)
    model = HistGradientBoostingClassifier(max_iter=30, random_state=0).fit(X, synthetic_frame[TARGET])
    return {"model": model, "categories": builder.categories, "threshold": 0.5}


# --- PSI / monitoring -------------------------------------------------------------

def test_psi_identical_vs_shifted():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 20_000)
    assert psi(ref, rng.normal(0, 1, 20_000)) < 0.01
    assert psi(ref, rng.normal(1, 1, 20_000)) > 0.25


def test_psi_handles_binary_features():
    ref = np.r_[np.zeros(900), np.ones(100)]
    assert psi(ref, ref) == pytest.approx(0.0)
    assert psi(ref, np.r_[np.zeros(500), np.ones(500)]) > 0.25


def test_monitoring_never_reads_labels(synthetic_files, artifact):
    from fraud.data import load_transactions

    ref, cur = (load_transactions(p) for p in synthetic_files)
    flipped = cur.assign(**{TARGET: 1 - cur[TARGET]})
    a = drift_report(*score_periods(artifact, ref, cur), threshold=0.5)
    b = drift_report(*score_periods(artifact, ref, flipped), threshold=0.5)
    pd.testing.assert_frame_equal(a[0], b[0])
    pd.testing.assert_frame_equal(a[1], b[1])
    periods = a[0]
    assert periods.loc[0, "period"] == "reference"
    assert periods["txns"].iloc[1:].sum() == len(cur)


# --- online scoring ---------------------------------------------------------------

def _two_cards(frame: pd.DataFrame, n: int = 400) -> pd.DataFrame:
    cards = frame["cc_num"].drop_duplicates().head(2)
    return frame[frame["cc_num"].isin(cards)].head(n).reset_index(drop=True)


def _batch(artifact, df):
    X = FeatureBuilder(artifact["categories"]).transform(df, build_stream_features(df))
    return X, artifact["model"].predict_proba(X)[:, 1]


def test_online_features_and_scores_match_batch(synthetic_frame, artifact):
    df = _two_cards(synthetic_frame)
    assert df[TIME_COL].max() - df[TIME_COL].min() > pd.Timedelta("14D")  # exercises window pruning
    X_batch, s_batch = _batch(artifact, df)

    scorer = OnlineScorer(artifact)
    rows, scores = [], []
    for i in range(len(df)):
        X_i, _, _ = scorer.features(df.iloc[[i]])
        rows.append(X_i.iloc[0].to_numpy())
        scores.append(scorer.score(df.iloc[[i]])["fraud_score"])

    np.testing.assert_allclose(np.vstack(rows), X_batch.to_numpy(), rtol=1e-5, atol=1e-4)
    np.testing.assert_allclose(scores, s_batch, atol=1e-6)


def test_online_after_warm_up_matches_batch(synthetic_frame, artifact):
    df = _two_cards(synthetic_frame)
    split = len(df) // 2
    _, s_batch = _batch(artifact, df)

    scorer = OnlineScorer(artifact)
    scorer.warm_up(df.iloc[:split])
    scores = [scorer.score(df.iloc[[i]])["fraud_score"] for i in range(split, len(df))]
    np.testing.assert_allclose(scores, s_batch[split:], atol=1e-6)
