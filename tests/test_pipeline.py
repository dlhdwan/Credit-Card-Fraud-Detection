"""End-to-end smoke test on synthetic data: train -> artifacts -> batch scoring."""

import json

import pandas as pd

from fraud import predict, train
from fraud.config import load_config


def test_train_and_predict_end_to_end(synthetic_files, tmp_path):
    train_p, test_p = synthetic_files
    cfg = load_config("configs/default.yaml", [
        f"data.train_path={train_p}", f"data.test_path={test_p}", "data.valid_days=45",
        # Pin a model that only needs scikit-learn, so the test does not depend on
        # the currently selected default config or on the optional boosting extras.
        "model.name=hgb", "model.imbalance=none", "model.params={max_iter: 50}",
        f"output.dir={tmp_path / 'run'}", "output.mlflow=false", "output.feature_importance=false",
    ])
    metrics = train.run(cfg)

    out = tmp_path / "run"
    for name in ("model.joblib", "metrics.json", "config.yaml", "report.md"):
        assert (out / name).exists(), name
    saved = json.loads((out / "metrics.json").read_text())
    assert saved["threshold"] == metrics["threshold"]
    assert 0 <= saved["test"]["pr_auc"] <= 1

    artifact = predict.load_artifact(out / "model.joblib")
    scored = predict.score_frame(artifact, pd.read_csv(test_p).drop(columns=["Unnamed: 0"]))
    assert len(scored) == len(pd.read_csv(test_p))
    assert scored["fraud_score"].between(0, 1).all()
    assert set(scored["is_alert"].unique()) <= {0, 1}
