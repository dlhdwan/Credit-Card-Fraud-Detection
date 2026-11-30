"""Scoring API: same scores as the online scorer, input validation, ordering guard."""

import joblib
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from fraud.data import TARGET  # noqa: E402
from fraud.features import FeatureBuilder  # noqa: E402
from fraud.online import OnlineScorer  # noqa: E402
from fraud.service import create_app  # noqa: E402

FIELDS = ["trans_num", "trans_date_trans_time", "cc_num", "category", "amt", "lat", "long",
          "city_pop", "dob", "merch_lat", "merch_long"]


@pytest.fixture(scope="module")
def artifact_path(synthetic_frame, tmp_path_factory):
    builder = FeatureBuilder().fit(synthetic_frame)
    model = HistGradientBoostingClassifier(max_iter=30, random_state=0).fit(
        builder.transform(synthetic_frame), synthetic_frame[TARGET])
    artifact = {"model": model, "categories": builder.categories, "threshold": 0.5,
                "config": {"model": {"name": "hgb", "imbalance": "none"}}}
    path = tmp_path_factory.mktemp("svc") / "model.joblib"
    joblib.dump(artifact, path)
    return path


def _raw_rows(synthetic_files, n=40):
    raw = pd.read_csv(synthetic_files[0])
    card = raw["cc_num"].iloc[0]
    rows = raw[raw["cc_num"] == card].head(n)
    return [{k: (v.item() if hasattr(v, "item") else v) for k, v in r.items()}
            for r in rows[FIELDS].to_dict("records")]


def test_api_scores_match_online_scorer(artifact_path, synthetic_files):
    rows = _raw_rows(synthetic_files)
    reference = OnlineScorer(joblib.load(artifact_path))
    with TestClient(create_app(str(artifact_path))) as client:
        assert client.get("/health").json()["status"] == "ok"
        for row in rows:
            resp = client.post("/score", json=row)
            assert resp.status_code == 200, resp.text
            assert resp.json()["fraud_score"] == pytest.approx(reference.score(dict(row))["fraud_score"], abs=1e-9)
        assert client.get("/health").json()["cards_in_state"] == 1


def test_api_rejects_bad_input_and_out_of_order(artifact_path, synthetic_files):
    rows = _raw_rows(synthetic_files, n=3)
    with TestClient(create_app(str(artifact_path))) as client:
        assert client.post("/score", json={**rows[0], "amt": -1}).status_code == 422
        assert client.post("/score", json={k: v for k, v in rows[0].items() if k != "category"}).status_code == 422
        assert client.post("/score", json=rows[2]).status_code == 200
        assert client.post("/score", json=rows[1]).status_code == 409  # older than the card's latest
