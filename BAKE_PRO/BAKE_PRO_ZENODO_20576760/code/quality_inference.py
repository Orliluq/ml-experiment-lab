"""Inference helpers for the synthetic early-warning quality model."""

from collections.abc import Mapping

import numpy as np
import pandas as pd


EXPECTED_FEATURE_COLUMNS = (
    "time_stage1",
    "temp_stage1",
    "hum_stage1",
    "temp_stage2",
    "hum_stage2",
)


def validate_model_package(model_package):
    if not isinstance(model_package, dict):
        raise ValueError("Model artifact must contain a package dictionary.")

    required_keys = {
        "model",
        "model_name",
        "model_version",
        "feature_columns",
        "target_column",
        "prediction_cutoff",
        "synthetic_data",
    }
    missing_keys = required_keys - model_package.keys()
    if missing_keys:
        raise ValueError(
            f"Model artifact is missing metadata: {sorted(missing_keys)}"
        )

    if tuple(model_package["feature_columns"]) != EXPECTED_FEATURE_COLUMNS:
        raise ValueError(
            "Model feature columns do not match the approved pre-stage-3 "
            f"inputs: {EXPECTED_FEATURE_COLUMNS}"
        )
    if model_package["prediction_cutoff"] != "before_stage_3":
        raise ValueError("Model artifact is not configured for pre-stage-3 use.")
    if model_package["synthetic_data"] is not True:
        raise ValueError("This demo only accepts the documented synthetic model.")
    if not callable(getattr(model_package["model"], "predict", None)):
        raise ValueError("Model artifact does not provide a predict method.")


def predict_quality(model_package, inputs: Mapping[str, float]) -> float:
    """Predict quality using exactly the approved stage 1 and 2 inputs."""
    validate_model_package(model_package)

    if not isinstance(inputs, Mapping):
        raise TypeError("Prediction inputs must be a mapping of feature values.")

    provided_features = set(inputs)
    expected_features = set(EXPECTED_FEATURE_COLUMNS)
    missing_features = expected_features - provided_features
    extra_features = provided_features - expected_features
    if missing_features or extra_features:
        raise ValueError(
            f"Invalid prediction inputs; missing={sorted(missing_features)}, "
            f"unexpected={sorted(extra_features)}"
        )

    values = {
        feature: float(inputs[feature])
        for feature in EXPECTED_FEATURE_COLUMNS
    }
    if not np.isfinite(list(values.values())).all():
        raise ValueError("Prediction inputs must all be finite numbers.")

    model_input = pd.DataFrame([values], columns=EXPECTED_FEATURE_COLUMNS)
    prediction = float(model_package["model"].predict(model_input)[0])
    if not np.isfinite(prediction):
        raise ValueError("Model returned a non-finite quality prediction.")
    return prediction
