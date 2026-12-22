"""How good is the drift detector? Measured, not assumed.

For each severity, draw `n` distinct rows from the held-out pool (validation + test patients, never used to fit
the reference), rescale their size features, and ask the detector. Severity 0 is the false-alarm rate; the rest is
detection power. Writes detector_eval.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import drift
from .data import FEATURES, TARGET, load_frame, recalibrate, split
from .train import candidates

SEVERITIES = [0.0, 0.05, 0.1, 0.25, 0.5, 1.0]


def run(trials: int = 200, n: int = 100, seed: int = 0) -> dict:
    parts = split(load_frame(), seed)
    ref = parts["train"]
    pool = pd.concat([parts["val"], parts["test"]], ignore_index=True)
    rng = np.random.default_rng(seed)
    model = candidates(seed)["logistic"].fit(ref[FEATURES], ref[TARGET])  # what a v1 champion would be
    out, acc = {}, {}
    for sev in SEVERITIES:
        flagged, correct = 0, 0.0
        for t in range(trials):
            rows = pool.sample(n=n, replace=False, random_state=int(rng.integers(1 << 31)))
            cur = recalibrate(rows, sev, seed=int(rng.integers(1 << 31)))
            flagged += drift.check(ref, cur, FEATURES).status == "drift"
            correct += float((model.predict(cur[FEATURES]) == cur[TARGET]).mean())
        out[str(sev)] = round(flagged / trials, 3)
        acc[str(sev)] = round(correct / trials, 3)
    return {"trials": trials, "n_current": n, "n_reference": len(ref), "share_threshold": 0.3, "flag_rate_by_severity": out, "logistic_accuracy_by_severity": acc}


if __name__ == "__main__":
    res = run()
    Path(sys.argv[1] if len(sys.argv) > 1 else "detector_eval.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
