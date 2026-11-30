"""Estimator factory with explicit, single-source imbalance handling.

v1 combined SMOTE *and* an extra ``scale_pos_weight * 2``, compensating for the
class imbalance twice. Here exactly one strategy is applied per run:

* ``none``          - train on the natural class ratio
* ``class_weight``  - re-weight the positive class by neg/pos
* ``smote``         - oversample the minority class on the training split only
                      (requires ``imbalanced-learn``)
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MODEL_NAMES = ("lightgbm", "xgboost", "hgb", "logreg")
IMBALANCE_STRATEGIES = ("none", "class_weight", "smote")


def _defaults(name: str, random_state: int) -> dict[str, Any]:
    if name == "lightgbm":
        return dict(
            n_estimators=600, learning_rate=0.05, num_leaves=63, min_child_samples=50,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
            random_state=random_state, n_jobs=-1, verbose=-1,
        )
    if name == "xgboost":
        return dict(
            n_estimators=600, learning_rate=0.05, max_depth=7, min_child_weight=5,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, tree_method="hist",
            eval_metric="aucpr", random_state=random_state, n_jobs=-1,
        )
    if name == "hgb":
        return dict(max_iter=400, learning_rate=0.08, max_leaf_nodes=63, l2_regularization=1.0,
                    random_state=random_state)
    if name == "logreg":
        return dict(C=1.0, max_iter=2000)
    raise ValueError(f"Unknown model {name!r}; choose from {MODEL_NAMES}")


def build_estimator(
    name: str,
    imbalance: str,
    y_train: np.ndarray,
    params: dict[str, Any] | None = None,
    random_state: int = 42,
):
    """Return an unfitted estimator (or pipeline) for the given model/imbalance choice."""
    if imbalance not in IMBALANCE_STRATEGIES:
        raise ValueError(f"Unknown imbalance strategy {imbalance!r}; choose from {IMBALANCE_STRATEGIES}")

    kwargs = _defaults(name, random_state)
    kwargs.update(params or {})

    y = np.asarray(y_train)
    pos_weight = float((y == 0).sum() / max((y == 1).sum(), 1))
    weighted = imbalance == "class_weight"

    if name == "lightgbm":
        from lightgbm import LGBMClassifier

        if weighted:
            kwargs.setdefault("scale_pos_weight", pos_weight)
        est = LGBMClassifier(**kwargs)
    elif name == "xgboost":
        from xgboost import XGBClassifier

        if weighted:
            kwargs.setdefault("scale_pos_weight", pos_weight)
        est = XGBClassifier(**kwargs)
    elif name == "hgb":
        if weighted:
            kwargs.setdefault("class_weight", "balanced")
        est = HistGradientBoostingClassifier(**kwargs)
    elif name == "logreg":
        if weighted:
            kwargs.setdefault("class_weight", "balanced")
        est = make_pipeline(StandardScaler(), LogisticRegression(**kwargs))
    else:  # pragma: no cover - guarded by _defaults
        raise ValueError(name)

    if imbalance == "smote":
        try:
            from imblearn.over_sampling import SMOTE
            from imblearn.pipeline import Pipeline as ImbPipeline
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise ImportError("imbalance=smote needs `pip install imbalanced-learn`") from exc
        # The sampler sits inside the pipeline, so it only ever touches the data
        # passed to .fit() (the training split) - never validation or test rows.
        est = ImbPipeline([("smote", SMOTE(sampling_strategy=0.1, random_state=random_state)),
                           ("model", est)])
    return est
