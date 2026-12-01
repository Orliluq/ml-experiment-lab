import numpy as np
import pandas as pd
import pytest

from src.evaluation import metrics, splits
from src.features import generator_truth as gt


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
