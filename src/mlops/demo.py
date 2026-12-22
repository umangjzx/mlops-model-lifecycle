"""End-to-end demonstration. Writes results.json with every number quoted in the README.

Steps: train v1 -> serve clean traffic -> serve recalibrated ("new scanner") traffic -> detect drift ->
retrain on recent labelled rows -> gate promotes v2 -> reload -> accuracy recovers.
Also shows the gate REFUSING a retrain when nothing has drifted.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.metrics import accuracy_score, roc_auc_score

from . import store, train
from .data import FEATURES, TARGET, load_frame, recalibrate, sample, split
from .retrain import monitor_and_retrain
from .serve import create_app

SEVERITY = 1.0
N_TRAFFIC = 114  # the whole held-out test set, shuffled: every traffic row is a distinct patient


def serve_rows(client: TestClient, rows: pd.DataFrame) -> np.ndarray:
    out = []
    for _, r in rows.iterrows():
        resp = client.post("/predict", json={"features": {f: float(r[f]) for f in FEATURES}})
        resp.raise_for_status()
        out.append(resp.json()["malignant_probability"])
    return np.array(out)


def metrics(y, p) -> dict:
    return {"accuracy": round(float(accuracy_score(y, p >= 0.5)), 4), "auc": round(float(roc_auc_score(y, p)), 4)}


def run(work: Path, seed: int = 0) -> dict:
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    log = work / "requests.jsonl"
    parts = split(load_frame(), seed)
    mlc = store.connect(work / "store")

    # 1. first model
    v1 = train.train_and_register(mlc, parts["train"], parts["val"], seed=seed)
    app = create_app(work / "store", log)
    api = TestClient(app)

    clean = parts["test"].sample(frac=1, random_state=1).reset_index(drop=True)
    p_clean = serve_rows(api, clean)
    drift_clean = api.get("/drift", params={"window": N_TRAFFIC}).json()

    # 2. the world changes: new scanner, size features rescaled
    shifted = recalibrate(parts["test"].sample(frac=1, random_state=2).reset_index(drop=True), SEVERITY, seed=3)
    p_shift_v1 = serve_rows(api, shifted)
    drift_shift = api.get("/drift", params={"window": N_TRAFFIC}).json()

    # 3. labels arrive for recent rows (drawn from train+val patients, rescaled; test patients are never used)
    pool = pd.concat([parts["train"], parts["val"]], ignore_index=True)
    labelled = recalibrate(sample(pool, 250, seed=4), SEVERITY, seed=5)
    loop = monitor_and_retrain(mlc, log, labelled, window=N_TRAFFIC, seed=seed)
    api.post("/reload")
    serving_after = api.get("/health").json()["model_version"]

    # 4. same shifted traffic through the new champion (fresh log so the window holds only post-reload traffic)
    log.unlink()
    p_shift_v2 = serve_rows(api, shifted)
    drift_after = api.get("/drift", params={"window": N_TRAFFIC}).json()

    # 5. nothing changed since the retrain: more traffic from the SAME new regime -> monitor says ok, no retrain
    log.unlink()
    serve_rows(api, recalibrate(parts["test"].sample(frac=1, random_state=6).reset_index(drop=True), SEVERITY, seed=8))
    quiet = monitor_and_retrain(mlc, log, sample(pool, 250, seed=7), window=N_TRAFFIC, seed=seed)

    # 6. the gate on its own: a challenger trained on the original data, judged on the clean validation set
    #    against the current champion, must not replace it unless it is better there
    gate = train.train_and_register(mlc, parts["train"], parts["val"], seed=seed, note="gate-check")

    results = {
        "seed": seed, "severity": SEVERITY, "n_traffic": N_TRAFFIC,
        "v1": {"algorithm": v1.algorithm, "val_auc": round(v1.val_auc, 4)},
        "clean_traffic_v1": metrics(clean[TARGET], p_clean),
        "drift_on_clean_traffic": {"status": drift_clean["status"], "drifted_share": drift_clean["drifted_share"]},
        "shifted_traffic_v1": metrics(shifted[TARGET], p_shift_v1),
        "drift_on_shifted_traffic": {"status": drift_shift["status"], "drifted_share": drift_shift["drifted_share"],
                                     "psi": {f["feature"]: f["psi"] for f in drift_shift["features"]}},
        "retrain": {"retrained": loop.retrained, "promoted": loop.promoted, "detail": loop.detail},
        "serving_after_reload": serving_after,
        "shifted_traffic_v2": metrics(shifted[TARGET], p_shift_v2),
        "drift_after_retrain": {"status": drift_after["status"], "drifted_share": drift_after["drifted_share"]},
        "quiet_period_loop": {"retrained": quiet.retrained, "drift_status": quiet.drift_status, "detail": quiet.detail},
        "gate_check": {"promoted": gate.promoted, "reason": gate.reason},
        "registry": store.history(mlc),
    }
    (work / "results.json").write_text(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    res = run(Path(sys.argv[1] if len(sys.argv) > 1 else "demo_run"))
    print(json.dumps(res, indent=2))
