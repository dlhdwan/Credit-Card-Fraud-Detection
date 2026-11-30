"""Streamlit app: sample-data flow, history window, threshold slider, model errors."""

from pathlib import Path

import joblib
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from fraud.data import TARGET  # noqa: E402
from fraud.features import FeatureBuilder  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app" / "app.py")
SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample" / "fraud_demo_sample.csv"


@pytest.fixture(scope="module")
def model_path(synthetic_frame, tmp_path_factory):
    builder = FeatureBuilder().fit(synthetic_frame)
    model = HistGradientBoostingClassifier(max_iter=30, random_state=0).fit(
        builder.transform(synthetic_frame), synthetic_frame[TARGET])
    path = tmp_path_factory.mktemp("app") / "model.joblib"
    joblib.dump({"model": model, "categories": builder.categories, "threshold": 0.5,
                 "config": {"model": {"name": "hgb", "imbalance": "none"}}}, path)
    return path


def _metrics(at) -> dict:
    return {m.label: m.value for m in at.metric}


def test_sample_file_is_small_and_has_frauds_after_history():
    df = pd.read_csv(SAMPLE, parse_dates=["trans_date_trans_time"])
    assert SAMPLE.stat().st_size < 5_000_000
    scored = df[df["trans_date_trans_time"] >= df["trans_date_trans_time"].min() + pd.Timedelta(days=7)]
    assert scored[TARGET].sum() > 0


def test_sample_button_scores_only_after_history_window(model_path, monkeypatch):
    monkeypatch.setenv("FRAUD_MODEL_PATH", str(model_path))
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception
    assert len(at.metric) == 0  # nothing scored before choosing data

    next(b for b in at.button if b.label == "Use sample data").click().run()
    assert not at.exception, at.exception
    metrics = _metrics(at)
    for label in ("Transactions scored", "Alerts", "Precision", "Recall", "False-positive rate"):
        assert label in metrics, metrics

    df = pd.read_csv(SAMPLE, parse_dates=["trans_date_trans_time"])
    first_day = (df["trans_date_trans_time"].min() + pd.Timedelta(days=7)).normalize()
    expected = int((df["trans_date_trans_time"] >= first_day).sum())
    assert metrics["Transactions scored"] == f"{expected:,}"

    alerts_default = metrics["Alerts"]
    at.slider[0].set_value(0.999).run()
    assert int(_metrics(at)["Alerts"].replace(",", "")) <= int(alerts_default.replace(",", ""))


def test_missing_model_shows_error(monkeypatch, tmp_path):
    monkeypatch.setenv("FRAUD_MODEL_PATH", str(tmp_path / "missing.joblib"))
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert at.error and "Could not load a model" in at.error[0].value
