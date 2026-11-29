"""Streamlit demo: batch-score a raw Sparkov transaction CSV with the trained model.

Run from the repository root after training::

    python -m fraud.train            # writes artifacts/latest/model.joblib
    streamlit run app/app.py

The app uses exactly the same code path as ``python -m fraud.predict``
(``fraud.predict.score_frame``), so features are computed identically to training.
Upload *raw* transactions (the original Kaggle columns), not pre-computed features.
Include each card's recent history: velocity and amount-history features look back
up to 7 days, and rows before "Score from" are used as history only.
"""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import streamlit as st

from fraud.data import TARGET, load_transactions
from fraud.evaluate import metrics_at_threshold, ranking_metrics
from fraud.predict import load_artifact, score_frame

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACT = ROOT / "artifacts" / "latest" / "model.joblib"

st.set_page_config(page_title="Fraud Scoring Demo", layout="wide")


@st.cache_resource
def get_artifact(path: str, mtime: float) -> dict:  # mtime busts the cache after retraining
    return load_artifact(path)


@st.cache_data(show_spinner=False)
def score_upload(data: bytes, name: str, artifact_key: str, _artifact: dict) -> pd.DataFrame:
    raw = load_transactions(io.BytesIO(data), require_label=False)
    # Threshold is applied later from the slider, so only scores are cached here.
    return score_frame(_artifact, raw, threshold=1.0).drop(columns="is_alert")


# --- sidebar: model -------------------------------------------------------
st.sidebar.header("Model")
artifact_path = Path(st.sidebar.text_input("Artifact path", str(DEFAULT_ARTIFACT)))

if not artifact_path.exists():
    st.title("Fraud scoring demo")
    st.error(
        f"No trained model found at `{artifact_path}`.\n\n"
        "Train one first from the repository root:\n\n"
        "```bash\npython -m fraud.train\n```\n\n"
        "This writes `artifacts/latest/model.joblib` (see the README for data setup)."
    )
    st.stop()

artifact = get_artifact(str(artifact_path), artifact_path.stat().st_mtime)
cfg = artifact.get("config", {})
stored_thr = float(artifact["threshold"])
st.sidebar.markdown(
    f"- **Model:** `{cfg.get('model', {}).get('name', '?')}` "
    f"(imbalance: `{cfg.get('model', {}).get('imbalance', '?')}`)\n"
    f"- **Trained at:** {artifact.get('trained_at', '?')}\n"
    f"- **Stored threshold:** {stored_thr:.4f} (chosen on validation)"
)

if st.session_state.get("thr_artifact") != str(artifact_path):  # new model -> its own threshold
    st.session_state.update(thr_artifact=str(artifact_path), thr=stored_thr)
threshold = st.sidebar.slider("Alert threshold", 0.0, 1.0, step=0.001, format="%.3f", key="thr")
st.sidebar.button("Reset to stored threshold", on_click=lambda: st.session_state.update(thr=stored_thr))

# --- main -------------------------------------------------------------------
st.title("Fraud scoring demo")
st.caption(
    "Upload raw Sparkov-format transactions (e.g. a slice of `fraudTest.csv`). "
    "Features are computed point-in-time per card, so include enough history (≥ 7 days) "
    "before the period you want scored."
)

upload = st.file_uploader("Raw transaction CSV", type="csv")
if upload is None:
    st.stop()

try:
    with st.spinner("Computing features and scoring..."):
        scored = score_upload(upload.getvalue(), upload.name, f"{artifact_path}:{artifact_path.stat().st_mtime}",
                              artifact)
except ValueError as exc:  # schema validation errors from fraud.data
    st.error(f"Could not score this file: {exc}")
    st.stop()

times = pd.to_datetime(scored["trans_date_trans_time"])
score_from = st.date_input(
    "Score from (earlier rows are used as card history only)",
    value=times.min().date(), min_value=times.min().date(), max_value=times.max().date(),
)
view = scored[times >= pd.Timestamp(score_from)].copy()
view["is_alert"] = (view["fraud_score"] >= threshold).astype(int)

n, n_alerts = len(view), int(view["is_alert"].sum())
c1, c2, c3 = st.columns(3)
c1.metric("Transactions scored", f"{n:,}")
c2.metric("Alerts", f"{n_alerts:,}")
c3.metric("Alerts per 1,000 txns", f"{1000 * n_alerts / max(n, 1):.2f}")

has_label = TARGET in view and view[TARGET].notna().all() and n > 0
if has_label:
    y = view[TARGET].astype(int)
    m = metrics_at_threshold(y, view["fraud_score"], threshold)
    st.subheader("Performance on the uploaded labels")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Precision", f"{m['precision']:.4f}")
    c2.metric("Recall", f"{m['recall']:.4f}")
    c3.metric("False-positive rate", f"{m['fpr']:.5f}")
    c4.metric("F1", f"{m['f1']:.4f}")
    if y.nunique() == 2:
        r = ranking_metrics(y, view["fraud_score"])
        st.caption(f"PR-AUC {r['pr_auc']:.4f} · ROC-AUC {r['roc_auc']:.4f} · "
                   f"TP {m['tp']:,} · FP {m['fp']:,} · FN {m['fn']:,} · TN {m['tn']:,}")
else:
    st.info("No `is_fraud` column in the upload, so only scores and alerts are shown.")

st.subheader(f"Alerts ({n_alerts:,})")
alerts = view[view["is_alert"] == 1].sort_values("fraud_score", ascending=False)
st.dataframe(alerts.drop(columns="is_alert"), hide_index=True,
             column_config={"fraud_score": st.column_config.ProgressColumn(
                 "fraud_score", min_value=0.0, max_value=1.0, format="%.4f")})
st.download_button("Download all scores (CSV)", view.to_csv(index=False).encode("utf-8"),
                   file_name="scores.csv", mime="text/csv")
