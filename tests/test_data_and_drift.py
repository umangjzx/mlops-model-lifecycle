import numpy as np
import pandas as pd
import pytest

from mlops import drift
from mlops.data import FEATURES, SIZE_FEATURES, TARGET, load_frame, recalibrate, sample, split


@pytest.fixture(scope="module")
def parts():
    return split(load_frame(), 0)


def test_split_is_disjoint_stratified_and_complete(parts):
    df = load_frame()
    sizes = {k: len(v) for k, v in parts.items()}
    assert sum(sizes.values()) == len(df) == 569
    assert sizes["train"] > sizes["val"] and abs(sizes["val"] - sizes["test"]) <= 1
    rate = df[TARGET].mean()
    for p in parts.values():
        assert abs(p[TARGET].mean() - rate) < 0.03
    keys = [set(map(tuple, p[FEATURES].round(6).to_numpy())) for p in parts.values()]
    assert not (keys[0] & keys[1]) and not (keys[0] & keys[2]) and not (keys[1] & keys[2])


def test_split_is_reproducible(parts):
    again = split(load_frame(), 0)
    pd.testing.assert_frame_equal(parts["test"], again["test"])
    assert not split(load_frame(), 1)["test"].equals(parts["test"])


def test_recalibrate_only_moves_size_features_and_keeps_labels(parts):
    df = parts["test"]
    assert recalibrate(df, 0).equals(df)
    out = recalibrate(df, 1.0, seed=1)
    for col in SIZE_FEATURES:
        assert (out[col] / df[col]).mean() == pytest.approx(1.6, rel=0.02)
    for col in set(FEATURES) - set(SIZE_FEATURES):
        assert out[col].equals(df[col])
    assert out[TARGET].equals(df[TARGET])
    with pytest.raises(ValueError):
        recalibrate(df, -0.1)


def test_sample_can_oversample_small_frames(parts):
    assert len(sample(parts["test"], 500)) == 500
    assert len(sample(parts["test"], 10)) == 10


def test_psi_is_near_zero_for_same_distribution_and_large_for_shift():
    rng = np.random.default_rng(0)
    a, b = rng.normal(0, 1, 5000), rng.normal(0, 1, 5000)
    assert drift.psi(a, b) < 0.05
    assert drift.psi(a, b + 1.5) > 0.25
    assert drift.psi(a, a) == pytest.approx(0.0, abs=1e-9)


def test_psi_handles_values_outside_the_reference_range_and_constant_features():
    ref = np.arange(100.0)
    assert drift.psi(ref, np.full(50, 1e6)) > 0.25  # everything lands in the top bin
    assert drift.psi(np.full(20, 3.0), np.full(20, 3.0)) == 0.0
    assert drift.psi(np.full(20, 3.0), np.full(20, 4.0)) == float("inf")
    with pytest.raises(ValueError):
        drift.psi(np.array([]), ref)


def test_check_reports_insufficient_data_and_missing_features(parts):
    ref = parts["train"]
    assert drift.check(ref, ref.head(10), FEATURES).status == "insufficient_data"
    with pytest.raises(KeyError):
        drift.check(ref, ref.drop(columns=["mean area"]), FEATURES)


def test_check_flags_a_shifted_batch_and_passes_a_clean_one(parts):
    ref, cur = parts["train"], pd.concat([parts["val"], parts["test"]], ignore_index=True)
    assert drift.check(ref, cur, FEATURES).status == "ok"
    rep = drift.check(ref, recalibrate(cur, 1.0), FEATURES)
    assert rep.status == "drift"
    flagged = {f.feature for f in rep.features if f.status == "drift"}
    assert flagged <= set(SIZE_FEATURES) and flagged  # only the features that really changed
    assert rep.to_dict()["features"][0]["feature"] == FEATURES[0]


def test_share_threshold_controls_the_decision(parts):
    ref = parts["train"]
    cur = recalibrate(pd.concat([parts["val"], parts["test"]], ignore_index=True), 1.0)
    assert drift.check(ref, cur, FEATURES, share=0.3).status == "drift"
    assert drift.check(ref, cur, FEATURES, share=0.9).status == "ok"
