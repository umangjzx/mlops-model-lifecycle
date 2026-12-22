"""FastAPI service for the champion model. Every prediction request is logged so drift can be measured later."""
from __future__ import annotations

import json
import math
import os
import threading
import time
import uuid
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import drift, store, train
from .data import FEATURES


class PredictRequest(BaseModel):
    features: dict[str, float] = Field(..., description="All ten measurements, by name")


class PredictResponse(BaseModel):
    request_id: str
    malignant_probability: float
    label: str
    model_version: str


def create_app(store_dir: str | Path | None = None, log_path: str | Path | None = None) -> FastAPI:
    store_dir = Path(store_dir or os.getenv("MLOPS_STORE", "mlruns"))
    log_path = Path(log_path or os.getenv("MLOPS_REQUEST_LOG", store_dir / "requests.jsonl"))
    app = FastAPI(title="Model lifecycle demo", version="1.0")
    lock = threading.Lock()
    state: dict = {"model": None, "version": None, "reference": None}

    def load() -> None:
        client = store.connect(store_dir)
        try:
            model, version = train.champion(client)
        except RuntimeError:
            with lock:
                state.update(model=None, version=None, reference=None)
            return
        reference = train.load_reference(client, version)
        with lock:
            state.update(model=model, version=version, reference=reference)

    load()

    def require_model():
        if state["model"] is None:
            raise HTTPException(503, "no champion model registered yet; train one first")
        return state["model"], state["version"]

    @app.get("/health")
    def health():
        return {"status": "ok" if state["model"] is not None else "no_model", "model_version": state["version"]}

    @app.get("/model")
    def model_info():
        client = store.connect(store_dir)
        return {"serving_version": state["version"], "registry": store.history(client)}

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest):
        model, version = require_model()
        missing = [f for f in FEATURES if f not in req.features]
        if missing:
            raise HTTPException(422, f"missing features: {missing}")
        bad = [f for f in FEATURES if not math.isfinite(req.features[f])]
        if bad:
            raise HTTPException(422, f"non-finite values for: {bad}")
        row = pd.DataFrame([{f: req.features[f] for f in FEATURES}])
        p = float(model.predict_proba(row)[0, 1])
        rid = uuid.uuid4().hex[:12]
        entry = {"ts": time.time(), "request_id": rid, "model_version": version, "features": row.iloc[0].to_dict(), "p": p}
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with lock, log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
        return PredictResponse(request_id=rid, malignant_probability=round(p, 4), label="malignant" if p >= 0.5 else "benign", model_version=version)

    @app.get("/drift")
    def drift_report(window: int = 200):
        """Compare the last `window` logged requests with the data the serving model was trained on."""
        require_model()
        if window < 1 or window > 100000:
            raise HTTPException(422, "window must be between 1 and 100000")
        recent = read_log(log_path, window)
        return drift.check(state["reference"], recent, FEATURES).to_dict() if len(recent) else {"status": "insufficient_data", "n_current": 0}

    @app.post("/reload")
    def reload_model():
        """Pick up a newly promoted champion without restarting."""
        load()
        return health()

    return app


def read_log(path: Path, window: int) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=FEATURES)
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line)["features"])
                except (json.JSONDecodeError, KeyError):
                    continue  # a torn or foreign line must not take monitoring down
    return pd.DataFrame(rows[-window:], columns=FEATURES) if rows else pd.DataFrame(columns=FEATURES)


app = None  # created lazily: `uvicorn mlops.serve:create_app --factory`
