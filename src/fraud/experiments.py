"""Model selection on the validation period only (the test set is never scored here).

Usage::

    python -m fraud.experiments --models lightgbm xgboost logreg --imbalance none class_weight smote

Writes ``reports/experiments.csv`` and ``reports/experiments.md``. Pick the best
row by validation PR-AUC, then run ``python -m fraud.train`` with that setting
to get the single, final test-set result.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import pandas as pd

from .config import load_config
from .evaluate import evaluate, select_threshold
from .models import IMBALANCE_STRATEGIES, MODEL_NAMES, build_estimator
from .pipeline import build_datasets

log = logging.getLogger("fraud.experiments")


def run(cfg: dict, models: list[str], strategies: list[str], out_dir: Path) -> pd.DataFrame:
    ds = build_datasets(cfg)
    tcfg = cfg["threshold"]
    rows = []
    for name in models:
        for imbalance in strategies:
            try:
                est = build_estimator(name, imbalance, ds.y_train.values,
                                      (cfg["model"].get("params") if name == cfg["model"]["name"] else None),
                                      cfg["model"].get("random_state", 42))
            except ImportError as exc:
                log.warning("skip %s/%s: %s", name, imbalance, exc)
                continue
            t0 = time.time()
            est.fit(ds.X_train, ds.y_train)
            p = est.predict_proba(ds.X_valid)[:, 1]
            thr = select_threshold(ds.y_valid, p, tcfg["strategy"], tcfg.get("target_recall", 0.9))
            m = evaluate(ds.y_valid, p, thr)
            rows.append({"model": name, "imbalance": imbalance, "fit_seconds": round(time.time() - t0, 1),
                         **{k: m[k] for k in ("pr_auc", "roc_auc", "recall_at_fpr_0.1pct",
                                              "threshold", "precision", "recall", "f1", "fpr")}})
            log.info("%s/%s  valid PR-AUC=%.4f F1=%.4f", name, imbalance, m["pr_auc"], m["f1"])

    if not rows:
        raise RuntimeError("No experiment could run - are the model libraries installed?")
    table = pd.DataFrame(rows).sort_values("pr_auc", ascending=False).reset_index(drop=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "experiments.csv", index=False)
    md = ["All numbers are on the **validation** period; test is untouched.", "",
          "| Model | Imbalance | PR-AUC | Recall@FPR≤0.1% | Precision | Recall | F1 | FPR |",
          "|---|---|---|---|---|---|---|---|"]
    for r in table.to_dict("records"):
        md.append(f"| {r['model']} | {r['imbalance']} | {r['pr_auc']:.4f} | {r['recall_at_fpr_0.1pct']:.4f} | "
                  f"{r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} | {r['fpr']:.5f} |")
    (out_dir / "experiments.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return table


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    parser.add_argument("--models", nargs="+", default=["lightgbm", "xgboost", "logreg"], choices=MODEL_NAMES)
    parser.add_argument("--imbalance", nargs="+", default=list(IMBALANCE_STRATEGIES), choices=IMBALANCE_STRATEGIES)
    parser.add_argument("--out", default="reports")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run(load_config(args.config, args.set), args.models, args.imbalance, Path(args.out))


if __name__ == "__main__":
    main()
