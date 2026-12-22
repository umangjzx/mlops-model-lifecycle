"""Train candidates, log them to MLflow, register the best one and decide whether it becomes champion.

Promotion rule (the "gate"): a new model replaces the champion only if it beats the champion's validation
AUC, measured on the SAME validation set, by at least `min_gain`. The first model is always promoted.
"""
from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import store
from .data import FEATURES, TARGET


def candidates(seed: int = 0) -> dict[str, object]:
    return {
        "logistic": Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=2000))]),
        "random_forest": RandomForestClassifier(n_estimators=200, random_state=seed),
        "gradient_boosting": GradientBoostingClassifier(random_state=seed),
    }


def score(model, df: pd.DataFrame) -> dict[str, float]:
    p = model.predict_proba(df[FEATURES])[:, 1]
    return {"auc": float(roc_auc_score(df[TARGET], p)), "accuracy": float(accuracy_score(df[TARGET], p >= 0.5))}


@dataclass
class TrainResult:
    version: str
    algorithm: str
    val_auc: float
    champion_val_auc: float | None
    promoted: bool
    reason: str


def _champion_model(client):
    v = store.champion_version(client)
    if v is None:
        return None, None
    return mlflow.sklearn.load_model(f"models:/{store.MODEL_NAME}/{v}"), v


def train_and_register(client, train: pd.DataFrame, val: pd.DataFrame, *, seed: int = 0, min_gain: float = 0.0, note: str = "initial", drift_reference: pd.DataFrame | None = None) -> TrainResult:
    """Fit every candidate on `train`, pick the best by validation AUC, register it, apply the gate.

    `drift_reference` is what future traffic will be compared with. It defaults to the training features; after a
    retrain it should be the recent data that triggered the retrain, because the old regime no longer applies.
    """
    results = {}
    for name, model in candidates(seed).items():
        model.fit(train[FEATURES], train[TARGET])
        results[name] = (model, score(model, val))
    best_name = max(results, key=lambda k: results[k][1]["auc"])
    best, best_scores = results[best_name]

    baseline = DummyClassifier(strategy="most_frequent").fit(train[FEATURES], train[TARGET])
    baseline_acc = float(accuracy_score(val[TARGET], baseline.predict(val[FEATURES])))

    champ_model, champ_version = _champion_model(client)
    champ_auc = score(champ_model, val)["auc"] if champ_model is not None else None
    if champ_auc is None:
        promote, reason = True, "first model: no champion yet"
    elif best_scores["auc"] >= champ_auc + min_gain and best_scores["auc"] > champ_auc:
        promote, reason = True, f"beats champion v{champ_version} on this validation set ({best_scores['auc']:.4f} vs {champ_auc:.4f})"
    else:
        promote, reason = False, f"did not beat champion v{champ_version} ({best_scores['auc']:.4f} vs {champ_auc:.4f}, need +{min_gain})"

    with mlflow.start_run(run_name=f"{best_name}-{note}"):
        mlflow.set_tags({"algorithm": best_name, "note": note, "promotion_reason": reason})
        mlflow.log_params({"algorithm": best_name, "n_train": len(train), "n_val": len(val), "seed": seed, "min_gain": min_gain})
        mlflow.log_metrics({f"val_{k}": v for k, v in best_scores.items()})
        mlflow.log_metric("val_baseline_accuracy", baseline_acc)
        for name, (_, s) in results.items():
            mlflow.log_metric(f"candidate_{name}_val_auc", s["auc"])
        with tempfile.TemporaryDirectory() as d:
            tr, ref = Path(d) / "train.csv", Path(d) / "reference.csv"
            train[FEATURES + [TARGET]].to_csv(tr, index=False)  # the labelled data this model was fitted on
            (drift_reference if drift_reference is not None else train)[FEATURES].to_csv(ref, index=False)
            mlflow.log_artifact(str(tr))
            mlflow.log_artifact(str(ref))
        info = mlflow.sklearn.log_model(best, name="model", registered_model_name=store.MODEL_NAME, input_example=train[FEATURES].head(3), serialization_format="cloudpickle")
        version = str(info.registered_model_version)
    if promote:
        store.promote(client, version)
    return TrainResult(version, best_name, best_scores["auc"], champ_auc, promote, reason)


def _artifact_csv(client, name: str, version: str | None) -> pd.DataFrame:
    version = version or store.champion_version(client)
    if version is None:
        raise RuntimeError("no champion model registered; run training first")
    mv = client.get_model_version(store.MODEL_NAME, version)
    with tempfile.TemporaryDirectory() as d:
        return pd.read_csv(client.download_artifacts(mv.run_id, name, d))


def load_reference(client, version: str | None = None) -> pd.DataFrame:
    """The features that traffic is compared with for drift (default: the champion's)."""
    return _artifact_csv(client, "reference.csv", version)


def load_training(client, version: str | None = None) -> pd.DataFrame:
    """The labelled data a model version was fitted on."""
    return _artifact_csv(client, "train.csv", version)


def champion(client):
    model, version = _champion_model(client)
    if model is None:
        raise RuntimeError("no champion model registered; run training first")
    return model, version


if __name__ == "__main__":
    import argparse

    from .data import load_frame, split

    ap = argparse.ArgumentParser(description="Train and register the first model.")
    ap.add_argument("--store", default="mlruns")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--if-missing", action="store_true", help="do nothing when a champion already exists")
    a = ap.parse_args()
    c = store.connect(Path(a.store))
    if a.if_missing and store.champion_version(c) is not None:
        print("champion already registered; nothing to do")
        raise SystemExit(0)
    parts = split(load_frame(), a.seed)
    r = train_and_register(c, parts["train"], parts["val"], seed=a.seed)
    print(r)
    print(np.round(score(champion(c)[0], parts["test"])["auc"], 4), "test AUC of the champion")
