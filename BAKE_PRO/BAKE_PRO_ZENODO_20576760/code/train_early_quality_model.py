"""Train and evaluate a synthetic quality model before stage 3 begins."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


RANDOM_STATE = 42
TEST_SIZE = 0.20
TRAIN_SIZE = 20_000
VALIDATION_SIZE = 0.10
IMPORTANCE_SAMPLE_SIZE = 5_000
IMPORTANCE_REPEATS = 5
MODEL_VERSION = "1.0.0"

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = (
    PACKAGE_ROOT / "data" / "synthetic" / "quality_dataset_1009999.csv"
)
RESULTS_DIR = PACKAGE_ROOT / "results" / "early_warning"
MODEL_PATH = PACKAGE_ROOT / "models" / "quality_early_warning_v1.joblib"

FEATURE_COLUMNS = [
    "time_stage1",
    "temp_stage1",
    "hum_stage1",
    "temp_stage2",
    "hum_stage2",
]
TARGET_COLUMN = "integral_quality_score"


def make_models():
    return {
        "Mean baseline": DummyRegressor(strategy="mean"),
        "Linear Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", LinearRegression()),
            ]
        ),
        "MLP (32,16)": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    MLPRegressor(
                        hidden_layer_sizes=(32, 16),
                        activation="relu",
                        solver="adam",
                        learning_rate_init=0.001,
                        max_iter=200,
                        early_stopping=True,
                        validation_fraction=0.10,
                        n_iter_no_change=15,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def regression_metrics(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred),
    }


def main():
    if not DATASET_PATH.is_file():
        raise FileNotFoundError(
            f"Synthetic dataset not found: {DATASET_PATH}. "
            "Run code/generate_quality_dataset.py first."
        )

    df = pd.read_csv(DATASET_PATH)
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_columns = sorted(set(required_columns) - set(df.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing columns: {missing_columns}")

    data = df[required_columns]
    if data.isna().any().any():
        raise ValueError("Dataset contains missing values in model columns.")
    if not np.isfinite(data.to_numpy()).all():
        raise ValueError("Dataset contains non-finite model values.")

    X = data[FEATURE_COLUMNS]
    y = data[TARGET_COLUMN]
    X_train_pool, X_test, y_train_pool, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    if TRAIN_SIZE > len(X_train_pool):
        raise ValueError(
            f"Need {TRAIN_SIZE} training rows; "
            f"only {len(X_train_pool)} are available."
        )

    rng = np.random.default_rng(RANDOM_STATE)
    train_indices = rng.choice(
        len(X_train_pool),
        size=TRAIN_SIZE,
        replace=False,
    )
    X_train = X_train_pool.iloc[train_indices]
    y_train = y_train_pool.iloc[train_indices]

    X_fit, X_validation, y_fit, y_validation = train_test_split(
        X_train,
        y_train,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
    )

    validation_mae = {}
    models = make_models()
    for model_name, model in models.items():
        model.fit(X_fit, y_fit)
        validation_mae[model_name] = mean_absolute_error(
            y_validation,
            model.predict(X_validation),
        )

    selected_model_name = min(validation_mae, key=validation_mae.get)

    results = []
    fitted_models = {}
    for model_name, model in make_models().items():
        model.fit(X_train, y_train)
        fitted_models[model_name] = model
        metrics = regression_metrics(y_test, model.predict(X_test))
        results.append(
            {
                "model": model_name,
                "train_samples": len(X_train),
                "test_samples": len(X_test),
                "validation_MAE": validation_mae[model_name],
                **metrics,
                "selected": model_name == selected_model_name,
            }
        )

    selected_model = fitted_models[selected_model_name]
    predictions = selected_model.predict(X_test)
    residuals = pd.DataFrame(
        {
            "actual_quality": y_test.to_numpy(),
            "predicted_quality": predictions,
        }
    )
    residuals["error"] = (
        residuals["predicted_quality"] - residuals["actual_quality"]
    )
    residuals["absolute_error"] = residuals["error"].abs()
    residuals["quality_quintile"] = pd.qcut(
        residuals["actual_quality"],
        q=5,
        duplicates="drop",
    )
    error_summary = (
        residuals.groupby("quality_quintile", observed=True)
        .agg(
            samples=("error", "size"),
            mean_actual=("actual_quality", "mean"),
            mean_prediction=("predicted_quality", "mean"),
            mean_error=("error", "mean"),
            MAE=("absolute_error", "mean"),
            RMSE=("error", lambda values: np.sqrt(np.mean(values**2))),
        )
        .reset_index()
    )

    importance_size = min(IMPORTANCE_SAMPLE_SIZE, len(X_test))
    importance_indices = rng.choice(
        len(X_test),
        size=importance_size,
        replace=False,
    )
    importance = permutation_importance(
        selected_model,
        X_test.iloc[importance_indices],
        y_test.iloc[importance_indices],
        scoring="neg_mean_absolute_error",
        n_repeats=IMPORTANCE_REPEATS,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    importance_df = pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "MAE_increase_mean": importance.importances_mean,
            "MAE_increase_std": importance.importances_std,
        }
    ).sort_values("MAE_increase_mean", ascending=False)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    metrics_df = pd.DataFrame(results)
    metrics_df.to_csv(RESULTS_DIR / "metrics.csv", index=False)
    error_summary.to_csv(
        RESULTS_DIR / "error_by_quality_quintile.csv",
        index=False,
    )
    residuals.to_csv(
        RESULTS_DIR / "test_predictions.csv.gz",
        index=False,
        compression="gzip",
    )
    importance_df.to_csv(
        RESULTS_DIR / "permutation_importance.csv",
        index=False,
    )

    model_package = {
        "model": selected_model,
        "model_name": selected_model_name,
        "model_version": MODEL_VERSION,
        "feature_columns": FEATURE_COLUMNS,
        "target_column": TARGET_COLUMN,
        "prediction_cutoff": "before_stage_3",
        "synthetic_data": True,
        "random_state": RANDOM_STATE,
    }
    joblib.dump(model_package, MODEL_PATH, compress=3)

    metadata = {
        "experiment": "synthetic_early_quality_prediction",
        "model_version": MODEL_VERSION,
        "synthetic_data": True,
        "dataset": DATASET_PATH.name,
        "dataset_rows": len(df),
        "prediction_cutoff": "before_stage_3",
        "features": FEATURE_COLUMNS,
        "target": TARGET_COLUMN,
        "random_state": RANDOM_STATE,
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "validation_MAE_by_model": validation_mae,
        "selected_model": selected_model_name,
        "selected_model_test_metrics": regression_metrics(y_test, predictions),
        "permutation_importance_sample_size": importance_size,
        "permutation_importance_repeats": IMPORTANCE_REPEATS,
        "scikit_learn_version": sklearn.__version__,
    }
    (RESULTS_DIR / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print(f"Selected model: {selected_model_name}")
    print(f"Prediction cutoff: {metadata['prediction_cutoff']}")
    print(f"Test metrics: {metadata['selected_model_test_metrics']}")
    print(f"Metrics: {RESULTS_DIR / 'metrics.csv'}")
    print(f"Error summary: {RESULTS_DIR / 'error_by_quality_quintile.csv'}")
    print(f"Permutation importance: {RESULTS_DIR / 'permutation_importance.csv'}")
    print(f"Versioned model: {MODEL_PATH}")


if __name__ == "__main__":
    main()
