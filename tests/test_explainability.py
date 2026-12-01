import numpy as np
import pandas as pd

from src.explainability import shap_tools as st
from src.features import generator_truth as gt
from src.models import candidates

FEATURES = ["time_stage1", "temp_stage1", "hum_stage1", "temp_stage2", "hum_stage2", "temp_stage3", "hum_stage3"]
CONSTANTS = {"time_stage2": 3.0, "time_stage3": 33.0}


def _cycles(n=300, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({
        "time_stage1": rng.uniform(1.8, 3.3, n), "temp_stage1": rng.uniform(105, 125, n), "hum_stage1": rng.uniform(65, 90, n),
        "temp_stage2": rng.uniform(235, 255, n), "hum_stage2": rng.uniform(3, 12, n),
        "temp_stage3": rng.uniform(140, 190, n), "hum_stage3": rng.uniform(13, 17, n),
    })
    frame = X.assign(**CONSTANTS)
    return X, gt.deterministic_score(frame[st.PROCESS_COLUMNS]) + rng.normal(0, 0.05, n)


def test_linear_shap_is_additive():
    X, y = _cycles()
    model = candidates.linear_nominal_distance(FEATURES).fit(X, y)
    phi, base = st.linear_pipeline_shap(model, X.iloc[:20], X)
    assert np.allclose(phi.sum(axis=1) + base, model.predict(X.iloc[:20]))


def test_tree_shap_is_additive_for_rf_and_xgboost():
    X, y = _cycles()
    rf = candidates.random_forest(min_samples_leaf=5, seed=0, n_estimators=10, n_jobs=1).fit(X, y)
    xgb = candidates.xgboost_regressor(max_depth=3, seed=0, n_estimators=30, n_jobs=1, early_stopping_rounds=None).fit(X, y)
    for model in (rf, xgb):
        phi, base = st.tree_shap(model, X.iloc[:10])
        assert np.allclose(phi.sum(axis=1) + base, model.predict(X.iloc[:10]), atol=1e-4)


def test_generator_shap_is_additive():
    X, _ = _cycles(60)
    phi, base = st.generator_shap(X.iloc[:5], CONSTANTS, X.iloc[5:], max_samples=55)
    expected = st.generator_function(FEATURES, CONSTANTS)(X.iloc[:5].to_numpy())
    assert np.allclose(phi.sum(axis=1) + base, expected)


def test_generator_weights_and_interactions():
    w = st.generator_weights()
    assert np.isclose(w.sum(), 1 - gt.INTERACTION_SHARE)
    assert w.idxmax() == "temp_stage3" and w["time_stage3"] > 0
    pairs = st.generator_interaction_pairs(FEATURES)
    assert frozenset({"hum_stage1", "temp_stage3"}) in pairs
    assert all("time_stage3" not in p for p in pairs)


def test_error_decomposition_sums_to_residual():
    parts = st.error_decomposition([4.0, 3.0], [4.2, 3.9], [4.1, 3.5], [3.8, 3.4])
    assert np.allclose(parts.drop(columns="residuo").sum(axis=1), parts.residuo)
