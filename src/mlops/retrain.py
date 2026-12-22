"""Monitor -> decide -> retrain -> gate. The closed loop."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from . import drift, store, train
from .data import FEATURES, TARGET
from .serve import read_log


@dataclass
class LoopResult:
    drift_status: str
    retrained: bool
    promoted: bool
    detail: str


def monitor_and_retrain(client, log_path: Path, labelled_recent: pd.DataFrame | None, *, window: int = 200, seed: int = 0, min_gain: float = 0.0) -> LoopResult:
    """Check drift on logged traffic. If drifted and labels have arrived, retrain and let the gate decide.

    `labelled_recent` holds recent rows WITH their true label (in real life labels arrive late; here the caller
    supplies them). Half trains the challenger together with the original training data; the other half is the
    validation set on which champion and challenger are compared, so the comparison reflects today's data.
    """
    reference = train.load_reference(client)
    recent = read_log(log_path, window)
    report = drift.check(reference, recent, FEATURES)
    if report.status != "drift":
        return LoopResult(report.status, False, False, f"no retrain: drift status is {report.status}")
    if labelled_recent is None or len(labelled_recent) < 40:
        return LoopResult("drift", False, False, "drift detected but fewer than 40 labelled recent rows: cannot retrain safely")
    if labelled_recent[TARGET].nunique() < 2:
        return LoopResult("drift", False, False, "drift detected but the labelled rows contain one class only")
    fit, val = train_test_split(labelled_recent, test_size=0.5, stratify=labelled_recent[TARGET], random_state=seed)
    base = train.load_training(client)
    new_train = pd.concat([base[FEATURES + [TARGET]], fit[FEATURES + [TARGET]]], ignore_index=True)
    r = train.train_and_register(client, new_train, val.reset_index(drop=True), seed=seed, min_gain=min_gain, note="retrain-after-drift", drift_reference=labelled_recent)
    return LoopResult("drift", True, r.promoted, r.reason)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Print the drift report for the logged traffic.")
    ap.add_argument("--store", default="mlruns")
    ap.add_argument("--window", type=int, default=200)
    a = ap.parse_args()
    c = store.connect(Path(a.store))
    rep = drift.check(train.load_reference(c), read_log(Path(a.store) / "requests.jsonl", a.window), FEATURES)
    print(rep.status, f"drifted share {rep.drifted_share}", f"n={rep.n_current}")
    for f in rep.features:
        print(f"  {f.feature:<26} psi {f.psi:>7.3f}  {f.status}")
    raise SystemExit(2 if rep.status == "drift" else 0)
