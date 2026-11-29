"""Online (one-transaction-at-a-time) scoring with per-card state.

Batch scoring (``fraud.predict``) recomputes features over a whole file. A
streaming consumer instead sees one transaction at a time and has to keep each
card's recent history itself. ``OnlineScorer`` keeps exactly the state the
features need:

* the card's transactions from the last 7 days (the longest feature window) plus
  its most recent transaction (for time/distance since the previous one);
* the card's first-seen time and transaction count (tenure / transaction index).

For each new transaction it calls the **same** ``build_stream_features`` code used
in training on that small history, so there is no second implementation of the
features to drift out of sync. ``tests/test_online.py`` checks that online
features and scores match batch scoring exactly.

Replay a file as a stream and measure latency::

    python -m fraud.online --artifact reports/final/model.joblib \\
        --input data/raw/fraudTrain.csv --start "2020-04-22 12:13:38" --limit 2000 \\
        --out reports/online_replay.json

Rows before ``--start`` only warm up the per-card state; the next ``--limit`` rows
are scored one by one and compared with batch scores for the same rows.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .data import TARGET, TIME_COL, load_transactions, prepare_transactions
from .features import FeatureBuilder, build_stream_features

log = logging.getLogger("fraud.online")

WINDOW = pd.Timedelta("7D")
# columns build_stream_features reads from history rows
STATE_COLS = [TIME_COL, "trans_num", "cc_num", "amt", "dob", "city_pop", "lat", "long",
              "merch_lat", "merch_long"]


class OutOfOrderError(ValueError):
    """A transaction arrived earlier than the card's most recent one."""


@dataclass
class CardState:
    first_seen: pd.Timestamp
    count: int = 0
    rows: list[dict] = field(default_factory=list)  # last 7 days + most recent txn


class OnlineScorer:
    def __init__(self, artifact: dict, threshold: float | None = None):
        self.model = artifact["model"]
        self.builder = FeatureBuilder(artifact["categories"])
        self.threshold = artifact["threshold"] if threshold is None else threshold
        self.cards: dict[int, CardState] = {}

    # -- state ---------------------------------------------------------------
    def warm_up(self, history: pd.DataFrame) -> None:
        """Load per-card state from prepared history (vectorised, no scoring)."""
        h = history.sort_values(["cc_num", TIME_COL, "trans_num"], kind="stable")
        g = h.groupby("cc_num", sort=False)
        last_ts = g[TIME_COL].transform("max")
        is_last = g.cumcount(ascending=False).eq(0)
        keep = h[(h[TIME_COL] >= last_ts - WINDOW) | is_last]
        stats = g.agg(first_seen=(TIME_COL, "min"), count=(TIME_COL, "size"))
        recent = {cc: grp[STATE_COLS].to_dict("records") for cc, grp in keep.groupby("cc_num", sort=False)}
        for cc, row in stats.iterrows():
            self.cards[cc] = CardState(first_seen=row["first_seen"], count=int(row["count"]),
                                       rows=recent.get(cc, []))

    def _update(self, state: CardState, row: dict) -> None:
        state.rows.append({c: row[c] for c in STATE_COLS})
        state.count += 1
        cutoff = row[TIME_COL] - WINDOW
        state.rows = [r for r in state.rows if r[TIME_COL] >= cutoff]  # current row always kept

    # -- scoring -------------------------------------------------------------
    def features(self, txn: pd.DataFrame) -> tuple[pd.DataFrame, CardState, dict]:
        """Feature row for one prepared transaction (1-row frame), without updating state."""
        row = txn.iloc[0].to_dict()
        state = self.cards.get(row["cc_num"]) or CardState(first_seen=row[TIME_COL])
        if state.rows and row[TIME_COL] < state.rows[-1][TIME_COL]:
            # features assume each card's transactions arrive in time order
            raise OutOfOrderError(f"transaction {row['trans_num']} is older than the card's latest one")
        frame = pd.DataFrame.from_records(state.rows + [{c: row[c] for c in STATE_COLS}])
        frame["category"] = row["category"]  # only the current row's category is used
        feats = build_stream_features(frame)
        cur = frame.index[-1]
        # history in `frame` is truncated to 7 days, so take these from the card state
        feats.loc[cur, "card_txn_index"] = state.count
        feats.loc[cur, "is_first_txn"] = float(state.count == 0)
        feats.loc[cur, "card_tenure_days"] = (row[TIME_COL] - state.first_seen).total_seconds() / 86400
        X = self.builder.transform(frame.loc[[cur]], feats)
        return X, state, row

    def score(self, txn: dict | pd.DataFrame, update: bool = True) -> dict:
        """Score one raw transaction (dict or 1-row frame) and, by default, add it to the state."""
        df = txn if isinstance(txn, pd.DataFrame) else pd.DataFrame([txn])
        if TIME_COL not in df:
            df = prepare_transactions(df, require_label=False)
        X, state, row = self.features(df)
        score = float(self.model.predict_proba(X)[0, 1])
        if update:
            self.cards.setdefault(row["cc_num"], state)
            self._update(state, row)
        return {"trans_num": row["trans_num"], "fraud_score": score, "is_alert": int(score >= self.threshold)}


def replay(artifact: dict, raw: pd.DataFrame, start: str, limit: int) -> dict:
    """Warm up on rows before ``start``, score the next ``limit`` rows online,
    and compare with batch scores for the same rows. Labels are not used."""
    df = prepare_transactions(raw.drop(columns=[TARGET], errors="ignore"), require_label=False)
    history = df[df[TIME_COL] < pd.Timestamp(start)]
    stream = df[df[TIME_COL] >= pd.Timestamp(start)].head(limit)

    scorer = OnlineScorer(artifact)
    t0 = time.perf_counter()
    scorer.warm_up(history)
    warmup_s = time.perf_counter() - t0

    latencies, online = [], []
    for i in range(len(stream)):
        t = time.perf_counter()
        online.append(scorer.score(stream.iloc[[i]])["fraud_score"])
        latencies.append(1000 * (time.perf_counter() - t))

    # batch scores for the same rows, computed over history + stream in one go
    both = pd.concat([history, stream])
    X = FeatureBuilder(artifact["categories"]).transform(both, build_stream_features(both))
    batch = artifact["model"].predict_proba(X.loc[stream.index])[:, 1]
    lat = np.array(latencies)
    return {
        "history_rows": len(history), "scored_rows": len(stream), "warmup_seconds": round(warmup_s, 2),
        "latency_ms_p50": float(np.percentile(lat, 50)), "latency_ms_p95": float(np.percentile(lat, 95)),
        "latency_ms_p99": float(np.percentile(lat, 99)),
        "max_abs_score_diff_vs_batch": float(np.max(np.abs(np.array(online) - batch))),
    }


def main(argv: list[str] | None = None) -> None:
    from .predict import load_artifact

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--artifact", default="artifacts/latest/model.joblib")
    parser.add_argument("--input", required=True, help="raw CSV, replayed in time order")
    parser.add_argument("--start", required=True, help="rows before this timestamp only warm up the state")
    parser.add_argument("--limit", type=int, default=5000, help="number of rows to score online")
    parser.add_argument("--out", default=None, help="write the result as JSON here")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    result = replay(load_artifact(args.artifact), load_transactions(args.input, require_label=False),
                    args.start, args.limit)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"input": Path(args.input).name, "start": args.start, **result},
                                             indent=2), encoding="utf-8")
    for k, v in result.items():
        print(f"{k:>28}: {v:.4f}" if isinstance(v, float) else f"{k:>28}: {v}")


if __name__ == "__main__":
    main()
