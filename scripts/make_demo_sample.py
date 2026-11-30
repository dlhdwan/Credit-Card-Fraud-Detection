"""Build the small demo CSV shipped with the app and the Hugging Face Space.

    python scripts/make_demo_sample.py --input data/raw/fraudTest.csv --out data/sample/fraud_demo_sample.csv

Draws 300 cards at random (fixed seed) from the Kaggle test file and keeps their
transactions in a 28-day window (cards with no activity in it drop out): the first 7 days are card history only
(velocity and amount-history features look back 7 days) and the last 21 days are
the period the app scores. The window was picked because it contains frauds on
several cards; no model output was used to choose it.

Only the columns the model needs are kept (plus ``is_fraud``), which drops the
simulated names and addresses and keeps the file small.

Source: Kaggle "Credit Card Transactions Fraud Detection Dataset"
(kartik2112/fraud-detection), simulated with Sparkov, licensed CC0 1.0 (public domain).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fraud.data import REQUIRED_COLUMNS, TARGET

HISTORY_DAYS, SCORED_DAYS = 7, 21


def build(path: str, start: str, cards: int, seed: int) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=REQUIRED_COLUMNS + [TARGET])
    ts = pd.to_datetime(df["trans_date_trans_time"])
    chosen = np.random.default_rng(seed).choice(np.sort(df["cc_num"].unique()), cards, replace=False)
    t0 = pd.Timestamp(start)
    t1 = t0 + pd.Timedelta(days=HISTORY_DAYS + SCORED_DAYS)
    out = df[df["cc_num"].isin(chosen) & (ts >= t0) & (ts < t1)].copy()
    # undo float parsing noise (e.g. 41.422802000000004) so values match the source file
    out[["lat", "long", "merch_lat", "merch_long"]] = out[["lat", "long", "merch_lat", "merch_long"]].round(6)
    out["amt"] = out["amt"].round(2)
    return out.sort_values(["trans_date_trans_time", "trans_num"])[REQUIRED_COLUMNS + [TARGET]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default="data/raw/fraudTest.csv")
    parser.add_argument("--out", default="data/sample/fraud_demo_sample.csv")
    parser.add_argument("--start", default="2020-07-01")
    parser.add_argument("--cards", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    sample = build(args.input, args.start, args.cards, args.seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(args.out, index=False)
    scored = sample[pd.to_datetime(sample["trans_date_trans_time"])
                    >= pd.Timestamp(args.start) + pd.Timedelta(days=HISTORY_DAYS)]
    print(f"wrote {args.out}: {len(sample):,} rows, {sample['cc_num'].nunique()} cards, "
          f"{len(scored):,} scored rows with {int(scored[TARGET].sum())} frauds, "
          f"{Path(args.out).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
