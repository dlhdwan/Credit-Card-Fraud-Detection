"""Label-free drift monitoring: compare a new period against a reference period.

Usage::

    python -m fraud.monitor --artifact reports/final/model.joblib \\
        --reference data/raw/fraudTrain.csv --reference-from 2020-04-22 \\
        --current data/raw/fraudTest.csv --out reports/monitoring

In production, fraud labels (chargebacks) arrive weeks after a transaction, so the
first signals of trouble are changes in the *inputs* and *outputs* of the model.
This module reports, per period (default: calendar month) of the current data:

* volume, mean fraud score and alerts per 1,000 transactions at the stored threshold;
* the population stability index (PSI) of the score distribution;
* the PSI of every model feature, and which features drift most.

The label column is dropped on load: monitoring never reads ``is_fraud``.
Features are computed on the combined chronological stream (reference history
first), exactly as in training and batch scoring.

PSI rule of thumb: < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 significant shift.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .data import TARGET, TIME_COL, load_transactions
from .features import FeatureBuilder, build_stream_features
from .predict import load_artifact

log = logging.getLogger("fraud.monitor")

PSI_MODERATE, PSI_SIGNIFICANT = 0.1, 0.25


def psi(reference, current, bins: int = 10, eps: float = 1e-4) -> float:
    """Population stability index of ``current`` relative to ``reference``.

    Bins are reference quantiles; features with at most ``bins`` distinct values
    (flags, one-hot columns, hour of day, ...) get one bin per value.
    """
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")
    uniq = np.unique(ref)
    if len(uniq) <= bins:
        inner = (uniq[:-1] + uniq[1:]) / 2
    else:
        inner = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)[1:-1]))
    r = np.bincount(np.searchsorted(inner, ref, side="right"), minlength=len(inner) + 1) / len(ref)
    c = np.bincount(np.searchsorted(inner, cur, side="right"), minlength=len(inner) + 1) / len(cur)
    r, c = np.clip(r, eps, None), np.clip(c, eps, None)
    return float(np.sum((c - r) * np.log(c / r)))


def psi_status(value: float) -> str:
    if value > PSI_SIGNIFICANT:
        return "significant"
    if value > PSI_MODERATE:
        return "moderate"
    return "stable"


def score_periods(artifact: dict, reference: pd.DataFrame, current: pd.DataFrame,
                  reference_from: str | None = None):
    """Compute features and scores for the reference window and the current data.

    Returns ``(X_ref, s_ref, X_cur, s_cur, t_cur)``. Rows of ``reference`` before
    ``reference_from`` are used only as card history.
    """
    reference = reference.drop(columns=[TARGET], errors="ignore")
    current = current.drop(columns=[TARGET], errors="ignore")
    stream = (
        pd.concat([reference.assign(_part="ref"), current.assign(_part="cur")])
        .sort_values([TIME_COL, "trans_num"], kind="stable")
        .reset_index(drop=True)
    )
    feats = build_stream_features(stream)
    builder = FeatureBuilder(artifact["categories"])
    ref_mask = stream["_part"].eq("ref")
    if reference_from is not None:
        ref_mask &= stream[TIME_COL] >= pd.Timestamp(reference_from)
    cur_mask = stream["_part"].eq("cur")
    X_ref = builder.transform(stream[ref_mask], feats)
    X_cur = builder.transform(stream[cur_mask], feats)
    model = artifact["model"]
    return (X_ref, model.predict_proba(X_ref)[:, 1], X_cur, model.predict_proba(X_cur)[:, 1],
            stream.loc[cur_mask, TIME_COL])


def drift_report(X_ref: pd.DataFrame, s_ref, X_cur: pd.DataFrame, s_cur, t_cur: pd.Series,
                 threshold: float, freq: str = "M") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-period summary and per-feature PSI (whole current data vs reference)."""
    s_ref, s_cur = np.asarray(s_ref), np.asarray(s_cur)
    feature_psi = (
        pd.DataFrame({"feature": X_ref.columns,
                      "psi": [psi(X_ref[c], X_cur[c]) for c in X_ref.columns]})
        .sort_values("psi", ascending=False).reset_index(drop=True)
    )
    feature_psi["status"] = feature_psi["psi"].map(psi_status)

    rows = [{
        "period": "reference", "txns": len(s_ref), "mean_score": float(s_ref.mean()),
        "alerts_per_1k": 1000 * float((s_ref >= threshold).mean()), "score_psi": 0.0,
        "max_feature_psi": 0.0, "most_drifted_feature": "", "features_psi_gt_0.25": 0,
    }]
    periods = pd.Series(t_cur.dt.to_period(freq).astype(str).to_numpy(), index=X_cur.index)
    for period, idx in periods.groupby(periods).groups.items():
        pos = X_cur.index.get_indexer(idx)
        Xp, sp = X_cur.iloc[pos], s_cur[pos]
        fpsi = {c: psi(X_ref[c], Xp[c]) for c in X_ref.columns}
        worst = max(fpsi, key=fpsi.get)
        rows.append({
            "period": period, "txns": len(sp), "mean_score": float(sp.mean()),
            "alerts_per_1k": 1000 * float((sp >= threshold).mean()), "score_psi": psi(s_ref, sp),
            "max_feature_psi": fpsi[worst], "most_drifted_feature": worst,
            "features_psi_gt_0.25": int(sum(v > PSI_SIGNIFICANT for v in fpsi.values())),
        })
    return pd.DataFrame(rows), feature_psi


def _markdown(periods: pd.DataFrame, feature_psi: pd.DataFrame, args) -> str:
    def table(df):
        lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
        for r in df.itertuples(index=False):
            lines.append("| " + " | ".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in r) + " |")
        return "\n".join(lines)

    return "\n".join([
        "# Drift monitoring report", "",
        f"Reference: `{Path(args.reference).name}` from {args.reference_from or 'start'}; "
        f"current: `{Path(args.current).name}`. Labels are not read.", "",
        "PSI: < 0.1 stable, 0.1-0.25 moderate, > 0.25 significant.", "",
        "## Per period", "", table(periods), "",
        "## Feature PSI (whole current data vs reference)", "", table(feature_psi), "",
    ])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--artifact", default="artifacts/latest/model.joblib")
    parser.add_argument("--reference", required=True, help="raw CSV with the reference period (and history)")
    parser.add_argument("--reference-from", default=None, help="start of the reference window")
    parser.add_argument("--current", required=True, help="raw CSV with the data to monitor")
    parser.add_argument("--freq", default="M", help="period length: M (month), W (week), D (day)")
    parser.add_argument("--out", default="reports/monitoring")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    artifact = load_artifact(args.artifact)
    ref = load_transactions(args.reference, require_label=False)
    cur = load_transactions(args.current, require_label=False)
    log.info("Scoring %d reference-file rows and %d current rows (labels dropped)", len(ref), len(cur))
    periods, feature_psi = drift_report(*score_periods(artifact, ref, cur, args.reference_from),
                                        threshold=artifact["threshold"], freq=args.freq)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    periods.to_csv(out / "periods.csv", index=False)
    feature_psi.to_csv(out / "feature_psi.csv", index=False)
    (out / "monitoring.md").write_text(_markdown(periods, feature_psi, args), encoding="utf-8")
    log.info("Wrote %s", out)
    print(periods.to_string(index=False))


if __name__ == "__main__":
    main()
