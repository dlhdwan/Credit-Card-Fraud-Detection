"""Real-time scoring API (FastAPI) on top of :class:`fraud.online.OnlineScorer`.

Run locally::

    FRAUD_ARTIFACT=reports/final/model.joblib uvicorn fraud.service:app --port 8000

or with Docker (see the README). Environment variables:

* ``FRAUD_ARTIFACT``   - path to ``model.joblib`` (default ``artifacts/latest/model.joblib``)
* ``FRAUD_WARMUP_CSV`` - optional raw CSV of recent history used to warm up per-card state

Endpoints: ``GET /health`` and ``POST /score`` (one raw transaction). Per-card
state lives in this process's memory, so run a single worker; a production
deployment would keep it in a shared feature store instead.
"""

from __future__ import annotations

import os
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .data import load_transactions
from .online import OnlineScorer, OutOfOrderError
from .predict import load_artifact


class Transaction(BaseModel):
    """The raw Sparkov fields the model needs (other columns are ignored)."""

    trans_num: str
    trans_date_trans_time: datetime
    cc_num: int
    category: str
    amt: float = Field(gt=0)
    lat: float = Field(ge=-90, le=90)
    long: float = Field(ge=-180, le=180)
    city_pop: int = Field(ge=0)
    dob: str
    merch_lat: float = Field(ge=-90, le=90)
    merch_long: float = Field(ge=-180, le=180)


class Score(BaseModel):
    trans_num: str
    fraud_score: float
    is_alert: int
    threshold: float
    latency_ms: float


def create_app(artifact_path: str | None = None, warmup_csv: str | None = None) -> FastAPI:
    state: dict = {}
    lock = threading.Lock()  # the per-card state is shared mutable memory

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        path = artifact_path or os.environ.get("FRAUD_ARTIFACT", "artifacts/latest/model.joblib")
        artifact = load_artifact(path)
        scorer = OnlineScorer(artifact)
        warm = warmup_csv or os.environ.get("FRAUD_WARMUP_CSV")
        if warm:
            scorer.warm_up(load_transactions(warm, require_label=False))
        mcfg = artifact.get("config", {}).get("model", {})
        state.update(scorer=scorer, model=f"{mcfg.get('name', '?')}/{mcfg.get('imbalance', '?')}")
        yield
        state.clear()

    app = FastAPI(title="Fraud scoring", version="2.0.0", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict:
        scorer: OnlineScorer = state["scorer"]
        return {"status": "ok", "model": state["model"], "threshold": scorer.threshold,
                "cards_in_state": len(scorer.cards)}

    @app.post("/score", response_model=Score)
    def score(txn: Transaction) -> Score:
        scorer: OnlineScorer = state["scorer"]
        payload = txn.model_dump()
        payload["trans_date_trans_time"] = payload["trans_date_trans_time"].strftime("%Y-%m-%d %H:%M:%S")
        t0 = time.perf_counter()
        try:
            with lock:
                result = scorer.score(payload)
        except OutOfOrderError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return Score(**result, threshold=scorer.threshold, latency_ms=1000 * (time.perf_counter() - t0))

    return app


app = create_app()
