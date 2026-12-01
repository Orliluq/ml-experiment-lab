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
