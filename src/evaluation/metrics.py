"""Regression metrics used for every scenario."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def mean_baseline(y_train, n: int) -> np.ndarray:
    """Predict the training-set mean for every row."""
    return np.full(n, float(np.mean(y_train)))


def paired_bootstrap_rmse_diff(y_true, pred_a, pred_b, n_boot: int = 500, seed: int = 42) -> dict[str, float]:
    """RMSE(a) − RMSE(b) on paired bootstrap resamples; negative means ``a`` is better."""
    y_true, pred_a, pred_b = (np.asarray(v, dtype=float) for v in (y_true, pred_a, pred_b))
    sq_a, sq_b = (y_true - pred_a) ** 2, (y_true - pred_b) ** 2
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        diffs[i] = np.sqrt(sq_a[idx].mean()) - np.sqrt(sq_b[idx].mean())
    return {
        "diff": float(np.sqrt(sq_a.mean()) - np.sqrt(sq_b.mean())),
        "ci_low": float(np.quantile(diffs, 0.025)),
        "ci_high": float(np.quantile(diffs, 0.975)),
    }


def bootstrap_metric_ci(y_true, y_pred, n_boot: int = 500, seed: int = 42) -> dict[str, tuple[float, float]]:
    """95 % percentile bootstrap interval of MAE, RMSE and R²."""
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    rng = np.random.default_rng(seed)
    draws = {"MAE": [], "RMSE": [], "R2": []}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        for name, value in regression_metrics(y_true[idx], y_pred[idx]).items():
            draws[name].append(value)
    return {name: (float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))) for name, v in draws.items()}


def lowest_fraction_overlap(y_true, y_pred, fraction: float = 0.10) -> float:
    """Share of the truly lowest ``fraction`` of rows that the model also ranks in its lowest ``fraction``.

    Ranking-only diagnostic: it does not define a deviation threshold. Random ranking gives ``fraction``.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    k = max(1, int(round(fraction * len(y_true))))
    truly_low = set(np.argsort(y_true, kind="stable")[:k])
    predicted_low = set(np.argsort(y_pred, kind="stable")[:k])
    return len(truly_low & predicted_low) / k
