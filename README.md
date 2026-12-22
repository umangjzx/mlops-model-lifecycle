# Model lifecycle demo: train, register, serve, monitor, retrain

A small, complete loop around one model, built to show the parts that usually sit *around* a notebook:

```
train 3 candidates -> MLflow tracking + registry -> promotion gate -> "champion" alias
        ^                                                                  |
        |                                                         FastAPI serves champion
  retrain on recent                                                        |
  labelled rows  <-- drift detected (PSI + KS) <-- every request is logged ┘
        |
        └-> gate: new model must beat the champion on the *current* validation data, or it is not promoted
```

The model itself is deliberately boring: the Wisconsin breast-cancer data that ships with scikit-learn (569 rows, 10 features), so the project runs offline in seconds. The point is the lifecycle.

## Architecture

```mermaid
flowchart LR
    data["data.py<br/>sklearn breast-cancer data,<br/>split, drift simulator"]
    train["train.py<br/>candidates, validation AUC,<br/>promotion gate"]
    store["store.py<br/>MLflow client, champion alias"]
    subgraph mlflowstore["MLflow store (MLOPS_STORE, default mlruns)"]
        db[("mlflow.db<br/>runs and registry")]
        art[("artifacts<br/>model, train.csv, reference.csv")]
    end
    api["serve.py<br/>FastAPI: /predict /drift /model /reload /health"]
    log[("requests.jsonl<br/>request log")]
    drift["drift.py<br/>PSI + KS, decision rule"]
    retrain["retrain.py<br/>monitor_and_retrain"]
    client["API client"]
    data --> train
    train -->|"log runs, register model"| store
    store --> db
    store --> art
    train -->|"promote if it beats champion"| store
    client -->|"POST /predict"| api
    api -->|"append"| log
    api -->|"load champion and reference"| store
    log --> drift
    art -->|"reference data"| drift
    api -->|"GET /drift"| drift
    log --> retrain
    drift --> retrain
    retrain -->|"retrain on recent labelled rows"| train
    store -.->|"POST /reload"| api
```

- **Data and drift simulation:** `src/mlops/data.py` (`load_frame`, `split`, `recalibrate`).
- **Training, registration and promotion gate:** `src/mlops/train.py` (`train_and_register`), with MLflow access and the `champion` alias in `src/mlops/store.py`.
- **Serving and request log:** `src/mlops/serve.py` (`create_app`, `read_log`), writing `requests.jsonl` inside the store folder.
- **Monitoring and retraining:** `src/mlops/drift.py` (`psi`, `check`) and `src/mlops/retrain.py` (`monitor_and_retrain`); `src/mlops/demo.py` runs the whole loop and `detector_eval.py` evaluates the detector.
- **Packaging and CI:** `Dockerfile` (trains if the volume is empty, then serves on port 8000) and `.github/workflows/ci.yml`.

## What is real and what is simulated

- **Real:** the training, the MLflow experiment and registry, the champion alias, the API, the request log, the drift statistics, the retrain and the promotion gate. Everything below is produced by code in this repo (`results/`).
- **Simulated:** the drift. There is no production traffic, so a "scanner swap" is simulated by rescaling the three size features (radius, perimeter, area) by `1 + 0.6 * severity`. The label relationship does not change, only the measurement scale. Real drift is messier, and a detector tuned on one simulation proves little about another.

## Results (seed 0; `python -m mlops.demo`, saved in `results/demo_results.json`)

| Step | Result |
|---|---|
| v1 champion (logistic regression), clean traffic, 114 held-out patients | accuracy 0.930, AUC 0.988 |
| Drift check on clean traffic | `ok` (0 of 10 features drifted) |
| Same v1, traffic from the "new scanner" (severity 1.0) | **accuracy 0.579**, AUC 0.989 |
| Drift check on that traffic | **`drift`** (size features flagged, PSI 0.88 to 4.3) |
| Retrain on 125 recent labelled rows + old data; gate result | v2 (gradient boosting) promoted: validation AUC 0.988 vs 0.973 for v1 |
| v2 on the same shifted traffic | **accuracy 0.912**, AUC 0.985 |
| More traffic from the new regime afterwards | drift check `ok`, no retrain |
| A challenger that is not better (gate check) | refused: "did not beat champion v2" |

Two things worth noticing:

1. **AUC barely moved (0.989 to 0.989) while accuracy fell from 0.93 to 0.58.** The model still *ranked* patients correctly; its 0.5 threshold was calibrated to the old scale. Monitoring AUC alone would have missed it. This is why the input-drift check matters: labels arrive late in real systems, but inputs are available immediately.
2. The gate compares champion and challenger on the **same validation set drawn from today's data**. Comparing on the old validation set would have kept the stale champion.

### How good is the drift detector? (`results/detector_eval.json`)

200 trials per severity, 100 distinct held-out patients per trial, reference = 341 training rows. A trial is "flagged" when at least 30% of features have PSI >= 0.25 **and** a KS test p < 0.01.

| Severity (size scale) | Flagged | Logistic accuracy at that severity |
|---|---|---|
| 0 (no change) | **0.0%** (false alarms) | 92.9% |
| 0.05 (+3%) | 0.0% | 91.2% |
| 0.1 (+6%) | 0.5% | 91.0% |
| 0.25 (+15%) | **9%** | 87.8% |
| 0.5 (+30%) | 99% | 80.8% |
| 1.0 (+60%) | 100% | 58.4% |

So it does not cry wolf and it catches a +30% shift almost every time, but **at +15% it usually misses a shift that already costs about 5 accuracy points**. Lower the feature share or PSI threshold to catch it earlier and you will pay in false alarms; that trade-off is yours to set for a real system. An earlier version of this detector used PSI alone and raised a false alarm in a quiet period during development, which is why the KS check was added.

## Run it

```bash
pip install -r requirements-dev.txt
export PYTHONPATH=src            # PowerShell: $env:PYTHONPATH="src"

python -m mlops.train --store mlruns         # train + register v1, promote it
uvicorn mlops.serve:create_app --factory --port 8000
# POST /predict {"features": {10 named measurements}}   GET /drift?window=200   GET /model   POST /reload

python -m mlops.retrain --store mlruns        # drift report for logged traffic (exit code 2 = drift)
python -m mlops.demo demo_run                 # the whole story above, written to demo_run/results.json
python -m mlops.detector_eval                 # false-alarm and power table
python -m pytest                              # 19 tests (about 3 minutes: they train real models)
```

Docker: `docker build -t mlops-demo . && docker run -p 8000:8000 -v mlops:/data mlops-demo` trains the first model on first start (if the volume is empty) and serves it.

## Code map

| File | Role |
|---|---|
| `data.py` | dataset, 60/20/20 stratified split, drift simulator |
| `train.py` | candidates, MLflow logging, registration, promotion gate, reference and training-data artifacts |
| `store.py` | MLflow connection (SQLite + local artifacts), champion alias, version history |
| `serve.py` | FastAPI: `/predict` (validated, logged), `/drift`, `/model`, `/reload`, `/health` |
| `drift.py` | PSI, KS test, decision rule |
| `retrain.py` | monitor, decide, retrain, gate |
| `demo.py`, `detector_eval.py` | the experiments behind the tables |

## Limits

- Toy dataset, simulated drift, one seed for the demo table (the detector table averages 200 trials).
- Labels are assumed to arrive; the retrain step needs at least 40 labelled rows with both classes and refuses otherwise.
- The registry is a local SQLite file, fine for a demo, not a multi-user setup. Models are stored with cloudpickle, so only load a registry you created.
- The request log is a JSONL file with no rotation.
- No authentication on the API, and `/reload` is open. Put it behind a gateway before exposing it.
