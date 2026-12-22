"""Where MLflow keeps its data. One folder holds the tracking DB and the model artifacts."""
from __future__ import annotations

from pathlib import Path

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

MODEL_NAME = "cancer-classifier"
EXPERIMENT = "cancer-classifier"
CHAMPION = "champion"


def connect(store: Path) -> MlflowClient:
    store = Path(store).resolve()
    store.mkdir(parents=True, exist_ok=True)
    uri = f"sqlite:///{(store / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    client = MlflowClient(tracking_uri=uri, registry_uri=uri)
    if client.get_experiment_by_name(EXPERIMENT) is None:
        client.create_experiment(EXPERIMENT, artifact_location=(store / "artifacts").as_uri())
    mlflow.set_experiment(EXPERIMENT)
    return client


def champion_version(client: MlflowClient) -> str | None:
    try:
        return str(client.get_model_version_by_alias(MODEL_NAME, CHAMPION).version)
    except MlflowException:  # no such alias (or no such model yet)
        return None


def promote(client: MlflowClient, version: str) -> None:
    client.set_registered_model_alias(MODEL_NAME, CHAMPION, str(version))


def history(client: MlflowClient) -> list[dict]:
    champ = champion_version(client)
    rows = []
    for mv in sorted(client.search_model_versions(f"name='{MODEL_NAME}'"), key=lambda m: int(m.version)):
        run = client.get_run(mv.run_id)
        rows.append({
            "version": str(mv.version),
            "champion": str(mv.version) == champ,
            "algorithm": run.data.tags.get("algorithm"),
            "val_auc": run.data.metrics.get("val_auc"),
            "reason": run.data.tags.get("promotion_reason"),
        })
    return rows
