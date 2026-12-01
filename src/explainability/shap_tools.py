"""SHAP helpers for the synthetic BAKE-PRO benchmark.

SHAP explains a model's predictions; it does not recover the generator weights. The
generator reference here is the Shapley attribution of the known noise-free generator
function on the same rows, which only exists because the data are simulated.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from src.features import generator_truth as gt

PROCESS_COLUMNS = [f"{v}_stage{s}" for s in (1, 2, 3) for v in ("time", "temp", "hum")]
_KEY_TO_COLUMN = {f"{k}{s}": f"{v}_stage{s}" for s in (1, 2, 3) for k, v in gt._VAR.items()}


def linear_pipeline_shap(pipeline, X: pd.DataFrame, background: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Exact interventional SHAP of ``transform -> LinearRegression`` with one output column per input."""
    transform, linear = pipeline[:-1], pipeline[-1]
    z_mean = np.asarray(transform.transform(background), dtype=float).mean(axis=0)
    z = np.asarray(transform.transform(X), dtype=float)
    return linear.coef_ * (z - z_mean), float(linear.intercept_ + linear.coef_ @ z_mean)


def tree_shap(model, X: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Path-dependent TreeSHAP for XGBoost (native) or scikit-learn forests (``shap``)."""
    if model.__class__.__name__ == "XGBRegressor":
        from xgboost import DMatrix

        contribs = model.get_booster().predict(DMatrix(X), pred_contribs=True)
        return contribs[:, :-1], float(contribs[0, -1])
    import shap

    explainer = shap.TreeExplainer(model)
    return explainer.shap_values(X, check_additivity=False), float(np.ravel(explainer.expected_value)[0])


def xgboost_interactions(model, X: pd.DataFrame) -> np.ndarray:
    """SHAP interaction values (rows × features × features), bias row/column dropped."""
    from xgboost import DMatrix

    return model.get_booster().predict(DMatrix(X), pred_interactions=True)[:, :-1, :-1]


def generator_function(features: list[str], constants: dict[str, float]):
    """Noise-free generator score as a function of ``features``; other columns fixed to ``constants``."""
    missing = [c for c in PROCESS_COLUMNS if c not in features and c not in constants]
    if missing:
        raise ValueError(f"Missing constant values for {missing}.")

    def f(values: np.ndarray) -> np.ndarray:
        frame = pd.DataFrame(np.asarray(values, dtype=float), columns=features)
        for col, value in constants.items():
            frame[col] = value
        return gt.deterministic_score(frame[PROCESS_COLUMNS])

    return f


def generator_shap(
    X: pd.DataFrame, constants: dict[str, float], background: pd.DataFrame, max_samples: int = 100
) -> tuple[np.ndarray, float]:
    """Exact interventional Shapley values of the noise-free generator score on ``X``."""
    import shap

    features = list(X.columns)
    masker = shap.maskers.Independent(background[features].to_numpy(), max_samples=max_samples)
    explanation = shap.explainers.Exact(generator_function(features, constants), masker)(X.to_numpy())
    return explanation.values, float(np.ravel(explanation.base_values)[0])


def generator_weights() -> pd.Series:
    """Average linear weight of each process penalty in the target (interaction share excluded)."""
    total = pd.Series(0.0, index=list(_KEY_TO_COLUMN.values()))
    for spec in gt.CRITERIA_SPEC.values():
        norm = sum(spec["w"].values())
        for key, w in spec["w"].items():
            total[_KEY_TO_COLUMN[key]] += (1 - gt.INTERACTION_SHARE) * w / norm / len(gt.CRITERIA_SPEC)
    return total


def generator_interaction_pairs(features: list[str]) -> set[frozenset[str]]:
    """Pairs of ``features`` that appear together in a generator interaction term."""
    pairs = set()
    for spec in gt.CRITERIA_SPEC.values():
        cols = [_KEY_TO_COLUMN[k] for k in spec["inter"]]
        if all(c in features for c in cols):
            pairs.update(frozenset(p) for p in combinations(cols, 2))
    return pairs


def importance_share(phi: np.ndarray, features: list[str]) -> pd.Series:
    """Mean |SHAP| per feature, normalised to sum to 1."""
    mean_abs = np.abs(phi).mean(axis=0)
    return pd.Series(mean_abs / mean_abs.sum(), index=features)


def attribution_correlation(phi_model: np.ndarray, phi_reference: np.ndarray, features: list[str]) -> pd.Series:
    """Per-feature Pearson correlation, across rows, between model and reference attributions."""
    return pd.Series([np.corrcoef(phi_model[:, j], phi_reference[:, j])[0, 1] for j in range(len(features))], index=features)


def error_decomposition(y, pred, expected_given_known, expected_given_all) -> pd.DataFrame:
    """Split ``pred − y`` into model gap, unobserved stages and irreducible noise (exactly additive)."""
    y, pred, e_known, e_all = (np.asarray(v, dtype=float) for v in (y, pred, expected_given_known, expected_given_all))
    return pd.DataFrame({
        "residuo": pred - y,
        "brecha_del_modelo": pred - e_known,
        "etapas_no_observadas": e_known - e_all,
        "ruido_irreducible": e_all - y,
    })
