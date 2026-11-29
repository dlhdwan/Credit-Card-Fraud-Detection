"""Batch scoring with a trained artifact.

Usage::

    python -m fraud.predict --artifact artifacts/latest/model.joblib \\
        --input data/raw/new_transactions.csv --output scores.csv --score-from 2020-12-01

The input should contain each card's recent history as well as the transactions
to score: velocity and amount-history features look back up to 7 days, so rows
before ``--score-from`` are used as history and are not written to the output.
Training and serving share the exact same feature code, so there is no
train/serve skew in preprocessing.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import joblib
import pandas as pd

from .data import TARGET, TIME_COL, load_transactions, prepare_transactions
from .features import FeatureBuilder

log = logging.getLogger("fraud.predict")


def load_artifact(path: str | Path) -> dict:
    return joblib.load(path)


def score_frame(artifact: dict, raw: pd.DataFrame, score_from: str | None = None,
                threshold: float | None = None) -> pd.DataFrame:
    """Score a raw transaction frame (label column optional)."""
    df = raw if TIME_COL in raw else prepare_transactions(raw, require_label=False)
    builder = FeatureBuilder(artifact["categories"])
    X = builder.transform(df)
    thr = artifact["threshold"] if threshold is None else threshold
    out = df[["trans_num", "trans_date_trans_time", "cc_num", "category", "amt"]].copy()
    if TARGET in df:
        out[TARGET] = df[TARGET]
    out["fraud_score"] = artifact["model"].predict_proba(X)[:, 1]
    out["is_alert"] = (out["fraud_score"] >= thr).astype(int)
    if score_from is not None:
        out = out[df[TIME_COL] >= pd.Timestamp(score_from)]
    return out.reset_index(drop=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--artifact", default="artifacts/latest/model.joblib")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--score-from", default=None, help="only output transactions at/after this timestamp")
    parser.add_argument("--threshold", type=float, default=None, help="override the stored threshold")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    artifact = load_artifact(args.artifact)
    raw = load_transactions(args.input, require_label=False)
    scored = score_frame(artifact, raw, args.score_from, args.threshold)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(args.output, index=False)
    log.info("Scored %d transactions, %d alerts -> %s", len(scored), int(scored["is_alert"].sum()), args.output)


if __name__ == "__main__":
    main()
