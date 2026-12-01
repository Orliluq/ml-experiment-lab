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
