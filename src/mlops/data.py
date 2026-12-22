"""Data loading, splitting and the drift simulator.

The data is the Wisconsin breast-cancer dataset that ships with scikit-learn (569 rows, no download).
It is a toy problem on purpose: the project is about the lifecycle around a model, not the model.

Drift is SIMULATED (see `recalibrate`). No real production traffic exists here, and the README says so.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

FEATURES = [
    "mean radius", "mean texture", "mean perimeter", "mean area", "mean smoothness",
    "mean compactness", "mean concavity", "mean concave points", "mean symmetry", "mean fractal dimension",
]
SIZE_FEATURES = ["mean radius", "mean perimeter", "mean area"]
TARGET = "malignant"  # 1 = malignant (sklearn encodes malignant as 0, so it is flipped here)


def load_frame() -> pd.DataFrame:
    raw = load_breast_cancer(as_frame=True)
    df = raw.data[FEATURES].copy()
    df[TARGET] = (raw.target == 0).astype(int)
    return df.reset_index(drop=True)


def split(df: pd.DataFrame, seed: int = 0) -> dict[str, pd.DataFrame]:
    """60 / 20 / 20 stratified train / validation / test."""
    train, rest = train_test_split(df, test_size=0.4, stratify=df[TARGET], random_state=seed)
    val, test = train_test_split(rest, test_size=0.5, stratify=rest[TARGET], random_state=seed)
    return {"train": train.reset_index(drop=True), "val": val.reset_index(drop=True), "test": test.reset_index(drop=True)}


def recalibrate(df: pd.DataFrame, severity: float, seed: int = 0) -> pd.DataFrame:
    """Simulate a scanner swap: size measurements are rescaled by (1 + 0.6 * severity) with a little noise.

    severity 0 returns the data unchanged. The label relationship is unchanged; only the measurement scale
    moves, which is why a model that learned absolute thresholds degrades.
    """
    if severity < 0:
        raise ValueError("severity must be >= 0")
    out = df.copy()
    if severity == 0:
        return out
    rng = np.random.default_rng(seed)
    for col in SIZE_FEATURES:
        noise = rng.normal(1.0, 0.02, len(out))
        out[col] = out[col] * (1 + 0.6 * severity) * noise
    return out


def sample(df: pd.DataFrame, n: int, seed: int = 0) -> pd.DataFrame:
    return df.sample(n=n, replace=n > len(df), random_state=seed).reset_index(drop=True)
