"""Candidate regressors compared across prediction scenarios (Notebook 04)."""

from __future__ import annotations

from functools import partial

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

from src.features.process_features import nominal_distance


def linear_raw():
    """Linear baseline on the raw process variables."""
    return LinearRegression()


def linear_nominal_distance(features: list[str]):
    """Linear model on |x − nominal midpoint| / half-width (domain knowledge, no target)."""
    transform = FunctionTransformer(partial(nominal_distance, columns=list(features)))
    return make_pipeline(transform, LinearRegression())


def random_forest(min_samples_leaf: int, seed: int, n_estimators: int = 200, max_samples: float = 0.3, n_jobs: int = -1):
    return RandomForestRegressor(
        n_estimators=n_estimators,
        min_samples_leaf=min_samples_leaf,
        max_samples=max_samples,
        n_jobs=n_jobs,
        random_state=seed,
    )


def xgboost_regressor(
    max_depth: int,
    seed: int,
    learning_rate: float = 0.05,
    n_estimators: int = 2000,
    n_jobs: int = -1,
    early_stopping_rounds: int | None = 50,
):
    """Gradient boosting; with early stopping, ``n_estimators`` is an upper bound (pass ``None`` to fix it)."""
    from xgboost import XGBRegressor

    return XGBRegressor(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        tree_method="hist",
        early_stopping_rounds=early_stopping_rounds,
        n_jobs=n_jobs,
        random_state=seed,
    )


def parse_hyperparameters(text: str) -> dict[str, int]:
    """``"max_depth=4, n_estimators=211"`` -> ``{"max_depth": 4, "n_estimators": 211}``."""
    return {k.strip(): int(v) for k, v in (item.split("=") for item in text.split(",") if item.strip())}
