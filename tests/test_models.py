import numpy as np
import pandas as pd

from src.evaluation import metrics
from src.models import candidates


def _cycles(n=400, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"temp_stage3": rng.uniform(140, 190, n), "hum_stage3": rng.uniform(12, 18, n)})
    y = 5 - ((X.temp_stage3 - 165) / 15) ** 2 + rng.normal(0, 0.05, n)
    return X, y


def test_linear_on_nominal_distance_captures_inverted_u():
    X, y = _cycles()
    raw = candidates.linear_raw().fit(X, y)
    dist = candidates.linear_nominal_distance(list(X.columns)).fit(X, y)
    assert metrics.regression_metrics(y, dist.predict(X))["R2"] > metrics.regression_metrics(y, raw.predict(X))["R2"] + 0.2


def test_tree_models_fit_and_predict():
    X, y = _cycles()
    rf = candidates.random_forest(min_samples_leaf=5, seed=0, n_estimators=20, n_jobs=1).fit(X, y)
    assert rf.predict(X).shape == (len(X),)
    xgb = candidates.xgboost_regressor(max_depth=3, seed=0, n_estimators=50, n_jobs=1)
    xgb.fit(X, y, eval_set=[(X, y)], verbose=False)
    assert metrics.regression_metrics(y, xgb.predict(X))["R2"] > 0.5


def test_paired_bootstrap_detects_better_model():
    rng = np.random.default_rng(0)
    y = rng.normal(size=2000)
    good, bad = y + rng.normal(0, 0.1, 2000), y + rng.normal(0, 0.5, 2000)
    res = metrics.paired_bootstrap_rmse_diff(y, good, bad, n_boot=200)
    assert res["diff"] < 0 and res["ci_high"] < 0
