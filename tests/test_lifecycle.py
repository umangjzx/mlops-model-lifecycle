import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from mlops import store, train
from mlops.data import FEATURES, TARGET, load_frame, recalibrate, split
from mlops.retrain import monitor_and_retrain
from mlops.serve import create_app, read_log

SEED = 0


@pytest.fixture(scope="module")
def parts():
    return split(load_frame(), SEED)


@pytest.fixture(scope="module")
def env(tmp_path_factory, parts):
    root = tmp_path_factory.mktemp("lifecycle")
    client = store.connect(root / "store")
    first = train.train_and_register(client, parts["train"], parts["val"], seed=SEED)
    return {"root": root, "client": client, "first": first}


def payload(row):
    return {"features": {f: float(row[f]) for f in FEATURES}}


def test_first_model_is_registered_and_promoted(env):
    r = env["first"]
    assert r.promoted and r.version == "1" and store.champion_version(env["client"]) == "1"
    assert r.val_auc > 0.95


def test_training_and_reference_artifacts_roundtrip(env, parts):
    c = env["client"]
    tr = train.load_training(c)
    assert len(tr) == len(parts["train"]) and TARGET in tr
    ref = train.load_reference(c)
    assert list(ref.columns) == FEATURES and len(ref) == len(parts["train"])


def test_champion_model_predicts_better_than_the_majority_baseline(env, parts):
    model, _ = train.champion(env["client"])
    acc = train.score(model, parts["test"])["accuracy"]
    assert acc > parts["test"][TARGET].value_counts(normalize=True).max() + 0.1


def test_gate_refuses_a_model_that_is_not_better(env, parts):
    c = env["client"]
    before = store.champion_version(c)
    r = train.train_and_register(c, parts["train"], parts["val"], seed=SEED, note="same-data")
    assert not r.promoted and "did not beat" in r.reason
    assert store.champion_version(c) == before  # the registry still serves the old one
    assert any(not row["champion"] for row in store.history(c))


def test_gate_min_gain_blocks_a_tiny_improvement(tmp_path, parts):
    c = store.connect(tmp_path / "s")
    small = parts["train"].sample(60, random_state=0)
    first = train.train_and_register(c, small, parts["val"], seed=SEED)
    assert first.promoted
    second = train.train_and_register(c, parts["train"], parts["val"], seed=SEED, min_gain=0.5)
    assert not second.promoted  # +0.5 AUC is impossible, however good the new model is


def test_champion_without_a_registered_model_raises(tmp_path):
    c = store.connect(tmp_path / "empty")
    assert store.champion_version(c) is None
    with pytest.raises(RuntimeError):
        train.champion(c)


def test_api_with_no_model_answers_503(tmp_path, parts):
    api = TestClient(create_app(tmp_path / "none", tmp_path / "log.jsonl"))
    assert api.get("/health").json()["status"] == "no_model"
    assert api.post("/predict", json=payload(parts["test"].iloc[0])).status_code == 503
    assert api.get("/drift").status_code == 503


def test_api_predict_validates_logs_and_reports_version(env, parts):
    log = env["root"] / "api.jsonl"
    api = TestClient(create_app(env["root"] / "store", log))
    row = parts["test"].iloc[0]
    r = api.post("/predict", json=payload(row))
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["malignant_probability"] <= 1 and body["model_version"] == "1"
    assert body["label"] == ("malignant" if body["malignant_probability"] >= 0.5 else "benign")
    assert api.post("/predict", json={"features": {"mean area": 1.0}}).status_code == 422
    assert api.post("/predict", json={"features": {**payload(row)["features"], "mean area": "abc"}}).status_code == 422
    assert api.post("/predict", json={}).status_code == 422
    logged = [json.loads(x) for x in log.read_text().splitlines()]
    assert len(logged) == 1 and logged[0]["model_version"] == "1"  # rejected requests are not logged
    assert api.get("/model").json()["serving_version"] == "1"
    assert api.get("/drift", params={"window": 0}).status_code == 422


def test_read_log_survives_torn_lines_and_missing_file(tmp_path):
    assert len(read_log(tmp_path / "nope.jsonl", 10)) == 0
    p = tmp_path / "l.jsonl"
    good = json.dumps({"features": {f: 1.0 for f in FEATURES}})
    p.write_text(good + "\n{not json\n\n" + json.dumps({"other": 1}) + "\n" + good + "\n")
    assert len(read_log(p, 10)) == 2
    assert len(read_log(p, 1)) == 1


def serve_all(api, df):
    for _, r in df.iterrows():
        assert api.post("/predict", json=payload(r)).status_code == 200


def test_closed_loop_retrains_only_when_drift_and_labels_exist(tmp_path, parts):
    c = store.connect(tmp_path / "store")
    train.train_and_register(c, parts["train"], parts["val"], seed=SEED)
    log = tmp_path / "req.jsonl"
    api = TestClient(create_app(tmp_path / "store", log))
    pool = pd.concat([parts["train"], parts["val"]], ignore_index=True)

    # clean traffic: nothing happens
    serve_all(api, parts["test"])
    r = monitor_and_retrain(c, log, recalibrate(pool, 1.0), seed=SEED)
    assert (r.drift_status, r.retrained) == ("ok", False)

    # drifted traffic
    log.unlink()
    serve_all(api, recalibrate(parts["test"], 1.0, seed=3))
    no_labels = monitor_and_retrain(c, log, None, seed=SEED)
    assert no_labels.drift_status == "drift" and not no_labels.retrained and "labelled" in no_labels.detail
    few = monitor_and_retrain(c, log, recalibrate(pool.head(20), 1.0), seed=SEED)
    assert not few.retrained
    one_class = monitor_and_retrain(c, log, recalibrate(pool[pool[TARGET] == 0].head(100), 1.0), seed=SEED)
    assert not one_class.retrained and "one class" in one_class.detail

    labelled = recalibrate(pool.sample(250, random_state=4), 1.0, seed=5)
    before = store.champion_version(c)
    done = monitor_and_retrain(c, log, labelled, seed=SEED)
    assert done.retrained and done.promoted
    assert store.champion_version(c) != before
    assert api.post("/reload").json()["model_version"] == store.champion_version(c)

    # the new champion's drift reference is the recent regime, not the old one
    ref = train.load_reference(c)
    assert len(ref) == len(labelled)
    assert train.load_training(c).shape[0] == len(parts["train"]) + len(labelled) // 2
