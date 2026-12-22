"""Drift detection: Population Stability Index and a two-sample KS test, per feature.

PSI rule of thumb (industry convention, not a law): < 0.1 stable, 0.1 to 0.25 moderate, >= 0.25 large shift.
A feature only counts as drifted when PSI is large AND the KS test agrees (p < 0.01). PSI alone is noisy on
small samples; `detector_eval.py` measures the resulting false-alarm rate and detection power.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

PSI_WARN = 0.10
PSI_DRIFT = 0.25
KS_ALPHA = 0.01
MIN_SAMPLES = 50
EPS = 1e-4


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """PSI with bins from the reference's quantiles. Current values outside the reference range fall in the end bins."""
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    if len(reference) == 0 or len(current) == 0:
        raise ValueError("need at least one value in each sample")
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # a constant feature: any change at all is a shift
        return 0.0 if np.allclose(current, reference[0]) else float("inf")
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(reference, edges)[0] / len(reference)
    c = np.histogram(current, edges)[0] / len(current)
    r, c = np.clip(r, EPS, None), np.clip(c, EPS, None)
    return float(np.sum((c - r) * np.log(c / r)))


@dataclass
class FeatureDrift:
    feature: str
    psi: float
    ks_pvalue: float
    status: str  # stable | warn | drift


@dataclass
class DriftReport:
    status: str  # ok | drift | insufficient_data
    n_reference: int
    n_current: int
    drifted_share: float
    features: list[FeatureDrift]

    def to_dict(self) -> dict:
        return {**asdict(self), "features": [asdict(f) for f in self.features]}


def check(reference: pd.DataFrame, current: pd.DataFrame, features: list[str], *, share: float = 0.3) -> DriftReport:
    """`status` is "drift" when at least `share` of the features are drifted (PSI >= 0.25 and KS p < 0.01)."""
    missing = [f for f in features if f not in reference or f not in current]
    if missing:
        raise KeyError(f"missing features: {missing}")
    if len(current) < MIN_SAMPLES:
        return DriftReport("insufficient_data", len(reference), len(current), 0.0, [])
    rows = []
    for f in features:
        p = psi(reference[f].to_numpy(), current[f].to_numpy())
        ks = float(ks_2samp(reference[f], current[f]).pvalue)
        status = "drift" if (p >= PSI_DRIFT and ks < KS_ALPHA) else "warn" if p >= PSI_WARN else "stable"
        rows.append(FeatureDrift(f, round(p, 4), ks, status))
    drifted = sum(r.status == "drift" for r in rows) / len(rows)
    return DriftReport("drift" if drifted >= share else "ok", len(reference), len(current), round(drifted, 4), rows)
