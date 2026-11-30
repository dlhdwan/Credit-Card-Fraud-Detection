"""Train one configuration, pick the threshold on validation, score test once.

Usage::

    python -m fraud.train --config configs/default.yaml
    python -m fraud.train --config configs/default.yaml --set model.name=xgboost threshold.strategy=target_recall

Model selection (which model / imbalance strategy) belongs in
``python -m fraud.experiments``, which only looks at validation data.
This script is the final step: it is the only place the test set is scored.
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import joblib
import pandas as pd
import yaml

from .config import load_config
from .evaluate import evaluate, select_threshold
from .models import build_estimator
from .pipeline import build_datasets

log = logging.getLogger("fraud.train")


def _versions() -> dict[str, str]:
    out = {"python": platform.python_version()}
    for pkg in ("pandas", "numpy", "scikit-learn", "lightgbm", "xgboost", "imbalanced-learn"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    return out


def _feature_importance(model, X_valid: pd.DataFrame, y_valid: pd.Series, seed: int) -> pd.DataFrame:
    """Permutation importance on (a sample of) the validation period.

    Measured as the drop in PR-AUC when a feature is shuffled, which works the
    same way for every model type and reflects data the model did not train on.
    """
    from sklearn.inspection import permutation_importance

    n = min(len(X_valid), 100_000)
    Xs = X_valid.sample(n, random_state=seed)
    ys = y_valid.loc[Xs.index]
    r = permutation_importance(model, Xs, ys, scoring="average_precision", n_repeats=3,
                               random_state=seed, n_jobs=1)
    return (
        pd.DataFrame({"feature": X_valid.columns, "pr_auc_drop": r.importances_mean,
                      "std": r.importances_std})
        .sort_values("pr_auc_drop", ascending=False)
        .reset_index(drop=True)
    )


def _markdown_report(cfg: dict, metrics: dict) -> str:
    rows = [
        ("PR-AUC", "pr_auc", "{:.4f}"),
        ("ROC-AUC", "roc_auc", "{:.4f}"),
        ("Precision @ threshold", "precision", "{:.4f}"),
        ("Recall @ threshold", "recall", "{:.4f}"),
        ("F1 @ threshold", "f1", "{:.4f}"),
        ("False-positive rate", "fpr", "{:.5f}"),
        ("Alerts per 1,000 txns", "alerts_per_1k", "{:.2f}"),
        ("Recall @ FPR ≤ 0.1%", "recall_at_fpr_0.1pct", "{:.4f}"),
        ("Recall @ FPR ≤ 1%", "recall_at_fpr_1pct", "{:.4f}"),
    ]
    m = cfg["model"]
    lines = [
        f"Model: `{m['name']}`, imbalance: `{m['imbalance']}`, "
        f"threshold strategy: `{cfg['threshold']['strategy']}` "
        f"(threshold = {metrics['threshold']:.4f}, chosen on validation)",
        "",
        "| Metric | Validation | Test |",
        "|---|---|---|",
    ]
    for label, key, fmt in rows:
        lines.append(f"| {label} | {fmt.format(metrics['valid'][key])} | {fmt.format(metrics['test'][key])} |")
    return "\n".join(lines) + "\n"


def _plot_pr(y_valid, p_valid, y_test, p_test, path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import PrecisionRecallDisplay
    except ImportError:  # pragma: no cover
        return
    fig, ax = plt.subplots(figsize=(6, 5))
    PrecisionRecallDisplay.from_predictions(y_valid, p_valid, name="validation", ax=ax)
    PrecisionRecallDisplay.from_predictions(y_test, p_test, name="test", ax=ax)
    ax.set_title("Precision-recall curve")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _log_mlflow(cfg: dict, metrics: dict, out_dir: Path) -> None:
    if not cfg["output"].get("mlflow", False):
        return
    try:
        import mlflow
    except ImportError:
        log.info("mlflow not installed - skipping experiment tracking")
        return
    mlflow.set_experiment(cfg["output"].get("experiment", "fraud-detection-v2"))
    with mlflow.start_run(run_name=f"{cfg['model']['name']}-{cfg['model']['imbalance']}"):
        mlflow.log_params({
            "model": cfg["model"]["name"], "imbalance": cfg["model"]["imbalance"],
            "threshold_strategy": cfg["threshold"]["strategy"], "valid_days": cfg["data"]["valid_days"],
            **{f"param.{k}": v for k, v in (cfg["model"].get("params") or {}).items()},
        })
        for split in ("valid", "test"):
            mlflow.log_metrics({f"{split}_{k}": float(v) for k, v in metrics[split].items()})
        mlflow.log_artifacts(str(out_dir))


def run(cfg: dict) -> dict:
    t0 = time.time()
    ds = build_datasets(cfg)
    mcfg = cfg["model"]

    model = build_estimator(mcfg["name"], mcfg["imbalance"], ds.y_train.values,
                            mcfg.get("params"), mcfg.get("random_state", 42))
    log.info("Fitting %s (imbalance=%s) on %d rows", mcfg["name"], mcfg["imbalance"], len(ds.X_train))
    model.fit(ds.X_train, ds.y_train)

    p_valid = model.predict_proba(ds.X_valid)[:, 1]
    tcfg = cfg["threshold"]
    threshold = select_threshold(ds.y_valid, p_valid, tcfg["strategy"], tcfg.get("target_recall", 0.9))

    # The test set is scored exactly once, with everything already frozen.
    p_test = model.predict_proba(ds.X_test)[:, 1]
    metrics = {
        "threshold": threshold,
        "valid": evaluate(ds.y_valid, p_valid, threshold),
        "test": evaluate(ds.y_test, p_test, threshold),
        "data": ds.summary,
        "train_seconds": round(time.time() - t0, 1),
    }

    out_dir = Path(cfg["output"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "categories": ds.builder.categories,
            "feature_columns": ds.builder.feature_columns,
            "threshold": threshold,
            "config": cfg,
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "versions": _versions(),
        },
        out_dir / "model.joblib",
    )
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    (out_dir / "report.md").write_text(_markdown_report(cfg, metrics), encoding="utf-8")
    if cfg["output"].get("feature_importance", True):
        log.info("Computing permutation importance on validation")
        _feature_importance(model, ds.X_valid, ds.y_valid, mcfg.get("random_state", 42)).to_csv(
            out_dir / "feature_importance.csv", index=False)
    _plot_pr(ds.y_valid, p_valid, ds.y_test, p_test, out_dir / "pr_curve.png")
    _log_mlflow(cfg, metrics, out_dir)

    log.info("Saved artifacts to %s", out_dir)
    print(_markdown_report(cfg, metrics))
    return metrics


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="override config values, e.g. model.name=xgboost")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run(load_config(args.config, args.set))


if __name__ == "__main__":
    main()
