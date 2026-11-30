"""Streamlit demo: score raw Sparkov transactions with the trained model.

Run from the repository root::

    streamlit run app/app.py

The model is resolved in this order:

1. ``FRAUD_MODEL_PATH`` (a local ``model.joblib``), if set;
2. ``artifacts/latest/model.joblib``, written by ``python -m fraud.train``;
3. the Hugging Face Hub: ``hf_hub_download(FRAUD_MODEL_REPO, FRAUD_MODEL_FILE)``
   (defaults: ``dlhdwan/credit-card-fraud-detection-v2``, ``model.joblib``), cached on disk.

The app uses exactly the same code path as ``python -m fraud.predict``
(``fraud.predict.score_frame``), so features are computed identically to training.
Upload *raw* transactions (the original Kaggle columns) or use the bundled sample.
Velocity and amount-history features look back 7 days, so by default the first
7 days of the data are used as card history only and are not scored.
"""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
try:
    import fraud  # noqa: F401  installed with `pip install -e .`
except ImportError:  # hosted runs (e.g. Streamlit Community Cloud) only install app/requirements.txt
    sys.path.insert(0, str(ROOT / "src"))

from fraud.data import TARGET, load_transactions  # noqa: E402
from fraud.evaluate import metrics_at_threshold, ranking_metrics  # noqa: E402
from fraud.predict import load_artifact, score_frame  # noqa: E402

LOCAL_ARTIFACT = ROOT / "artifacts" / "latest" / "model.joblib"
SAMPLE_CSV = ROOT / "data" / "sample" / "fraud_demo_sample.csv"
MODEL_REPO = os.environ.get("FRAUD_MODEL_REPO", "dlhdwan/credit-card-fraud-detection-v2")
MODEL_FILE = os.environ.get("FRAUD_MODEL_FILE", "model.joblib")
HISTORY = pd.Timedelta(days=7)

st.set_page_config(page_title="Fraud Scoring Demo", layout="wide")


@st.cache_resource(show_spinner="Loading model...")
def get_artifact(env_path: str | None, local_mtime: float | None, repo: str, filename: str) -> tuple[dict, str]:
    """Return (artifact, human-readable source). The arguments are the cache key."""
    if env_path:
        return load_artifact(env_path), f"`{env_path}`"
    if local_mtime is not None:
        return load_artifact(LOCAL_ARTIFACT), "`artifacts/latest/model.joblib`"
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo_id=repo, filename=filename)  # also cached on disk by huggingface_hub
    return load_artifact(path), f"[{repo}](https://huggingface.co/{repo})"


@st.cache_data(show_spinner=False)
def score_bytes(data: bytes, _artifact: dict) -> pd.DataFrame:
    raw = load_transactions(io.BytesIO(data), require_label=False)
    # The threshold is applied later from the slider, so only scores are cached here.
    return score_frame(_artifact, raw, threshold=1.0).drop(columns="is_alert")


# --- model -------------------------------------------------------------------
try:
    artifact, source = get_artifact(
        os.environ.get("FRAUD_MODEL_PATH"),
        LOCAL_ARTIFACT.stat().st_mtime if LOCAL_ARTIFACT.exists() else None,
        MODEL_REPO, MODEL_FILE,
    )
except Exception as exc:  # missing local file and Hub not reachable / repo missing
    st.title("Fraud scoring demo")
    st.error(
        f"Could not load a model ({type(exc).__name__}: {exc}).\n\n"
        "Train one locally with `python -m fraud.train` (writes `artifacts/latest/model.joblib`), "
        f"set `FRAUD_MODEL_PATH`, or make sure the Hugging Face repo `{MODEL_REPO}` is reachable."
    )
    st.stop()

cfg = artifact.get("config", {})
stored_thr = float(artifact["threshold"])
st.sidebar.header("Model")
st.sidebar.markdown(
    f"- **Model:** `{cfg.get('model', {}).get('name', '?')}` "
    f"(imbalance: `{cfg.get('model', {}).get('imbalance', '?')}`)\n"
    f"- **Source:** {source}\n"
    f"- **Trained at:** {artifact.get('trained_at', '?')}\n"
    f"- **Stored threshold:** {stored_thr:.4f} (chosen on validation)"
)
if "thr" not in st.session_state:
    st.session_state["thr"] = stored_thr
threshold = st.sidebar.slider("Alert threshold", 0.0, 1.0, step=0.001, format="%.3f", key="thr")
st.sidebar.button("Reset to stored threshold", on_click=lambda: st.session_state.update(thr=stored_thr))

# --- data ----------------------------------------------------------------------
st.title("Fraud scoring demo")
st.caption(
    "Scores raw card transactions with the v2 model (LightGBM, point-in-time features). "
    "Code and write-up: [GitHub](https://github.com/dlhdwan/Credit-Card-Fraud-Detection)."
)

col_upload, col_sample = st.columns([4, 1], vertical_alignment="bottom")
upload = col_upload.file_uploader("Raw Sparkov-format transaction CSV", type="csv")
if col_sample.button("Use sample data", width="stretch", disabled=not SAMPLE_CSV.exists()):
    st.session_state["use_sample"] = True

if upload is not None:
    data, data_name = upload.getvalue(), upload.name
elif st.session_state.get("use_sample"):
    data, data_name = SAMPLE_CSV.read_bytes(), "sample"
else:
    st.markdown(
        "Upload transactions with the original Kaggle columns, or click **Use sample data**. "
        "Include at least 7 days of history per card before the period you want scored."
    )
    st.stop()

try:
    with st.spinner("Computing point-in-time features and scoring..."):
        scored = score_bytes(data, artifact)
except ValueError as exc:  # schema validation errors from fraud.data
    st.error(f"Could not score this file: {exc}")
    st.stop()

times = pd.to_datetime(scored["trans_date_trans_time"])
first, last = times.min(), times.max()
if data_name == "sample":
    st.info(
        f"**Sample data:** {scored['cc_num'].nunique()} randomly drawn cards from the Kaggle test period "
        f"(simulated Sparkov data, CC0), {first:%Y-%m-%d} to {last:%Y-%m-%d}. The first 7 days are card "
        "history only. This slice belongs to the held-out test period and is shown for illustration; "
        "card history before the slice is not included, so scores can differ slightly from the full pipeline."
    )
default_from = first + HISTORY if last - first > HISTORY else first
if default_from == first:
    st.warning("The data covers less than 7 days, so early transactions are scored with little card history.")
score_from = st.date_input(
    "Score from (earlier rows are used as card history only)",
    value=default_from.date(), min_value=first.date(), max_value=last.date(),
    key=f"score_from_{data_name}_{len(data)}",
)
view = scored[times >= pd.Timestamp(score_from)].copy()
view["is_alert"] = (view["fraud_score"] >= threshold).astype(int)

# --- results -------------------------------------------------------------------------
n, n_alerts = len(view), int(view["is_alert"].sum())
st.caption(f"{len(scored) - n:,} history rows before {score_from} were used for features only.")
c1, c2, c3 = st.columns(3)
c1.metric("Transactions scored", f"{n:,}")
c2.metric("Alerts", f"{n_alerts:,}")
c3.metric("Alerts per 1,000 txns", f"{1000 * n_alerts / max(n, 1):.2f}")

has_label = TARGET in view and view[TARGET].notna().all() and n > 0
if has_label:
    y = view[TARGET].astype(int)
    m = metrics_at_threshold(y, view["fraud_score"], threshold)
    st.subheader("Performance on the labels in this data")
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
    st.info("No `is_fraud` column in the data, so only scores and alerts are shown.")

st.subheader(f"Alerts ({n_alerts:,})")
alerts = view[view["is_alert"] == 1].sort_values("fraud_score", ascending=False)
st.dataframe(alerts.drop(columns="is_alert"), hide_index=True,
             column_config={"fraud_score": st.column_config.ProgressColumn(
                 "fraud_score", min_value=0.0, max_value=1.0, format="%.4f")})
st.download_button("Download all scores (CSV)", view.to_csv(index=False).encode("utf-8"),
                   file_name="scores.csv", mime="text/csv")
