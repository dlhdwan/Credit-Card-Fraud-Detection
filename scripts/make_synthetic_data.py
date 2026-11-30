"""Generate a small SYNTHETIC dataset with the same schema as the Sparkov files.

It exists so the pipeline, tests and CI can run without the 1.8M-row Kaggle
data. The fraud patterns are planted by hand (night-time bursts of large online
purchases far from home), so metrics on this data mean nothing - use the real
dataset for any reported result.

    python scripts/make_synthetic_data.py --out data/sample --cards 80
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CATEGORIES = [
    "gas_transport", "grocery_pos", "home", "shopping_pos", "kids_pets", "shopping_net",
    "entertainment", "food_dining", "personal_care", "health_fitness", "misc_pos",
    "misc_net", "grocery_net", "travel",
]
FRAUD_CATEGORIES = ["shopping_net", "misc_net", "grocery_pos", "shopping_pos"]


def generate(cards: int, start: str, end: str, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t0, t1 = pd.Timestamp(start), pd.Timestamp(end)
    span_s = (t1 - t0).total_seconds()
    rows = []
    for c in range(cards):
        cc_num = int(4_000_000_000_000_000 + c * 7919)
        lat, lon = rng.uniform(30, 45), rng.uniform(-120, -75)
        dob = pd.Timestamp("1950-01-01") + pd.Timedelta(days=int(rng.integers(0, 50 * 365)))
        city_pop = int(rng.lognormal(9, 1.5))
        gender = rng.choice(["F", "M"])
        n = int(rng.poisson(2.5 * span_s / 86400))
        secs = np.sort(rng.uniform(0, span_s, n))
        for s in secs:
            rows.append(_txn(rng, cc_num, t0 + pd.Timedelta(seconds=float(s)), lat, lon, dob, city_pop,
                             gender, fraud=False))
        if rng.random() < 0.35:  # this card gets compromised once: a short burst
            burst_start = t0 + pd.Timedelta(seconds=float(rng.uniform(0, span_s * 0.95)))
            burst_start = burst_start.normalize() + pd.Timedelta(hours=int(rng.choice([22, 23, 0, 1, 2])))
            for k in range(int(rng.integers(3, 9))):
                ts = burst_start + pd.Timedelta(minutes=float(k * rng.uniform(5, 50)))
                rows.append(_txn(rng, cc_num, ts, lat, lon, dob, city_pop, gender, fraud=True))
    df = pd.DataFrame(rows).sort_values("trans_date_trans_time").reset_index(drop=True)
    df["trans_date_trans_time"] = df["trans_date_trans_time"].dt.strftime("%Y-%m-%d %H:%M:%S")
    return df


def _txn(rng, cc_num, ts, lat, lon, dob, city_pop, gender, fraud: bool) -> dict:
    if fraud:
        cat = rng.choice(FRAUD_CATEGORIES)
        amt = round(float(rng.uniform(200, 1200)), 2)
        mlat, mlon = lat + rng.normal(0, 3), lon + rng.normal(0, 3)
    else:
        cat = rng.choice(CATEGORIES)
        amt = round(float(rng.lognormal(3.6, 0.9)), 2)
        mlat, mlon = lat + rng.normal(0, 0.5), lon + rng.normal(0, 0.5)
    return {
        "trans_date_trans_time": ts, "cc_num": cc_num, "merchant": f"fraud_Merchant{rng.integers(0, 300)}",
        "category": cat, "amt": amt, "first": "Synthetic", "last": "User", "gender": gender,
        "street": "1 Example St", "city": "Sample City", "state": "XX", "zip": 10000,
        "lat": lat, "long": lon, "city_pop": city_pop, "job": "Engineer", "dob": dob.strftime("%Y-%m-%d"),
        "trans_num": f"{rng.integers(0, 2**63):016x}", "unix_time": int(ts.timestamp()),
        "merch_lat": mlat, "merch_long": mlon, "is_fraud": int(fraud),
    }


def write_split(out: Path, cards: int, seed: int) -> tuple[Path, Path]:
    out.mkdir(parents=True, exist_ok=True)
    full = generate(cards, "2019-01-01", "2019-10-01", seed)
    ts = pd.to_datetime(full["trans_date_trans_time"])
    cut = pd.Timestamp("2019-08-01")
    train_p, test_p = out / "fraudTrain.csv", out / "fraudTest.csv"
    full[ts < cut].to_csv(train_p, index=True)  # keep the leftover index column like Kaggle's files
    full[ts >= cut].to_csv(test_p, index=True)
    return train_p, test_p


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="data/sample")
    parser.add_argument("--cards", type=int, default=80)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    for p in write_split(Path(args.out), args.cards, args.seed):
        print("wrote", p)


if __name__ == "__main__":
    main()
