import numpy as np
import pandas as pd
import pytest

from src.evaluation import metrics, splits
from src.features import generator_truth as gt
from src.features import process_features


def test_splits_are_reproducible_disjoint_and_sized():
    a = splits.make_splits(1000, seed=42)
    b = splits.make_splits(1000, seed=42)
    assert (a == b).all()
    counts = pd.Series(a).value_counts()
    assert counts["train"] == 700 and counts["val"] == 150 and counts["test"] == 150
    assert splits.split_fingerprint(a, "test") == splits.split_fingerprint(b, "test")
    assert splits.split_fingerprint(a, "test") != splits.split_fingerprint(splits.make_splits(1000, seed=1), "test")


def test_splits_reject_bad_fractions():
    with pytest.raises(ValueError):
        splits.make_splits(10, fractions={"train": 0.5, "test": 0.2})


def test_regression_metrics_and_baseline():
    y = np.array([1.0, 2.0, 3.0])
    m = metrics.regression_metrics(y, metrics.mean_baseline(y, 3))
    assert m["MAE"] == pytest.approx(2 / 3)
    assert m["R2"] == pytest.approx(0.0)
    assert metrics.regression_metrics(y, y)["RMSE"] == 0.0


def _midpoint_cycle(n=1):
    row = {}
    for stage, ranges in gt.STAGE_NOMINAL.items():
        for var in ("time", "temp", "hum"):
            lo, hi = ranges[var]
            row[f"{var}_stage{stage}"] = (lo + hi) / 2
    return pd.DataFrame([row] * n)


def test_penalty_shape():
    assert gt.penalty([115.0], 110, 120)[0] == 0.0
    assert gt.penalty([120.0], 110, 120)[0] == pytest.approx(0.5)
    assert gt.penalty([3.0], 3, 3)[0] == 0.0


def test_deterministic_score_is_perfect_at_nominal_midpoint():
    assert gt.deterministic_score(_midpoint_cycle())[0] == pytest.approx(5.0)
    off = _midpoint_cycle()
    off["temp_stage3"] = 200.0
    assert gt.deterministic_score(off)[0] < 5.0


def test_bayes_expected_score_accounts_for_clipping_and_unknown_stages():
    cycle = _midpoint_cycle(4)
    full = gt.bayes_expected_score(cycle, 3, cycle, n_draws=4000, seed=0)
    assert np.all(full < 5.0) and np.all(full > 4.7)
    pool = _midpoint_cycle(2)
    pool.loc[1, "temp_stage3"] = 200.0
    partial = gt.bayes_expected_score(cycle, 2, pool, n_draws=4000, seed=0)
    assert np.all(partial < full)
    assert 0.03 < gt.irreducible_variance() < 0.05


def test_fixed_subsample_is_reproducible_and_inside_split():
    labels = splits.make_splits(1000, seed=42)
    a = splits.fixed_subsample(labels, "val", 50, seed=42)
    assert (a == splits.fixed_subsample(labels, "val", 50, seed=42)).all()
    assert len(set(a)) == 50 and (labels[a] == "val").all()


def test_nominal_distance_is_zero_at_midpoint_and_one_at_edge():
    frame = pd.DataFrame({"temp_stage1": [115.0, 120.0, 105.0], "hum_stage3": [15.0, 16.0, 14.0]})
    d = process_features.nominal_distance(frame, ["temp_stage1", "hum_stage3"])
    assert list(d.columns) == ["dist_temp_stage1", "dist_hum_stage3"]
    assert d["dist_temp_stage1"].tolist() == [0.0, 1.0, 2.0]
    assert d["dist_hum_stage3"].tolist() == [0.0, 1.0, 1.0]
    with pytest.raises(ValueError):
        process_features.nominal_distance(pd.DataFrame({"time_stage2": [3.0]}), ["time_stage2"])


def test_out_of_spec_flags_any_variable_outside_nominal_range():
    frame = pd.DataFrame({"temp_stage1": [115.0, 121.0, 115.0], "hum_stage3": [15.0, 15.0, 16.0]})
    assert process_features.out_of_spec(frame, ["temp_stage1", "hum_stage3"]).tolist() == [False, True, False]
