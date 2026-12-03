"""
compare_algorithms_table6.py

Final reproducible comparison for Table 6.

Two experiments are performed:

1. FAIR BENCHMARK
   All five regression algorithms are trained on exactly the same
   20,000 observations and evaluated on the same held-out test set.

2. SCALABILITY BENCHMARK
   Gradient Boosting and MLP are trained on exactly the same
   200,000 observations and evaluated on the same held-out test set.

Input features:
    time_stage1
    temp_stage1
    hum_stage1
    time_stage2
    temp_stage2
    hum_stage2
    time_stage3
    temp_stage3
    hum_stage3

Target:
    integral_quality_score

The nine organoleptic component scores are explicitly excluded
from model inputs to prevent target leakage.

Random state:
    42
"""

from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

warnings.filterwarnings("ignore")


# ============================================================
# 1. SETTINGS
# ============================================================

RANDOM_STATE = 42
TEST_SIZE = 0.20

FAIR_TRAIN_SIZE = 20_000
SCALABILITY_TRAIN_SIZE = 200_000

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = (
    PACKAGE_ROOT
    / "data"
    / "synthetic"
    / "quality_dataset_1009999.csv"
)

OUTPUT_DIR = PACKAGE_ROOT / "results" / "table6"
FAIR_OUTPUT = OUTPUT_DIR / "table6_fair_results.csv"
SCALABILITY_OUTPUT = OUTPUT_DIR / "table6_scalability_results.csv"
METADATA_OUTPUT = OUTPUT_DIR / "table6_experiment_info.txt"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. FEATURES AND TARGET
# ============================================================

FEATURE_COLUMNS = [
    "time_stage1",
    "temp_stage1",
    "hum_stage1",
    "time_stage2",
    "temp_stage2",
    "hum_stage2",
    "time_stage3",
    "temp_stage3",
    "hum_stage3",
]

TARGET_COLUMN = "integral_quality_score"

QUALITY_COMPONENTS = [
    "appearance",
    "shape",
    "crust_color",
    "crumb_color",
    "crumb_texture",
    "porosity",
    "aroma",
    "taste",
    "crust_thickness",
]


# ============================================================
# 3. LOAD DATASET
# ============================================================

print("=" * 88)
print("TABLE 6 — FINAL FAIR REGRESSION BENCHMARK")
print("=" * 88)

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found:\n{DATASET_PATH.resolve()}"
    )

df = pd.read_csv(DATASET_PATH)

print(f"\nDataset: {DATASET_PATH}")
print(f"Shape: {df.shape}")
print(f"Duplicates: {df.duplicated().sum()}")
print(f"Missing values: {int(df.isna().sum().sum())}")


# ============================================================
# 4. VALIDATE COLUMNS
# ============================================================

required_columns = (
    FEATURE_COLUMNS
    + QUALITY_COMPONENTS
    + [TARGET_COLUMN]
)

missing_columns = [
    c for c in required_columns
    if c not in df.columns
]

if missing_columns:
    raise ValueError(
        "Missing required columns:\n"
        + "\n".join(missing_columns)
    )

print("\nColumn validation: OK")


# ============================================================
# 5. BUILD X AND y
# ============================================================

X = df[FEATURE_COLUMNS].copy()
y = df[TARGET_COLUMN].copy()

print("\nInput features:")
for col in FEATURE_COLUMNS:
    print(f"  {col}")

print(f"\nTarget: {TARGET_COLUMN}")
print(f"X shape: {X.shape}")
print(f"y shape: {y.shape}")


# ============================================================
# 6. TARGET-LEAKAGE CHECK
# ============================================================

leakage = set(QUALITY_COMPONENTS) & set(X.columns)

if leakage:
    raise RuntimeError(
        f"TARGET LEAKAGE DETECTED: {sorted(leakage)}"
    )

if TARGET_COLUMN in X.columns:
    raise RuntimeError(
        "TARGET LEAKAGE DETECTED: target present in X"
    )

print("\nTarget leakage check: PASSED")


# ============================================================
# 7. NUMERICAL VALIDATION
# ============================================================

if X.isna().any().any():
    raise ValueError("NaN values found in X")

if y.isna().any():
    raise ValueError("NaN values found in y")

if not np.isfinite(X.to_numpy()).all():
    raise ValueError("Non-finite values found in X")

if not np.isfinite(y.to_numpy()).all():
    raise ValueError("Non-finite values found in y")

print("Numerical validation: OK")

print("\nTarget statistics:")
print(f"min  = {y.min():.6f}")
print(f"max  = {y.max():.6f}")
print(f"mean = {y.mean():.6f}")
print(f"std  = {y.std():.6f}")


# ============================================================
# 8. TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
)

print("\nTrain/test split:")
print(f"Training pool: {len(X_train):,}")
print(f"Test set:      {len(X_test):,}")


# ============================================================
# 9. REPRODUCIBLE SUBSET
# ============================================================

def fixed_subsample(
    X_data,
    y_data,
    n_samples,
    seed=RANDOM_STATE,
):
    """
    Return a reproducible subset from training data.
    """

    if n_samples > len(X_data):
        raise ValueError(
            f"Requested {n_samples} samples, "
            f"but training pool contains only {len(X_data)}."
        )

    rng = np.random.default_rng(seed)

    idx = rng.choice(
        len(X_data),
        size=n_samples,
        replace=False,
    )

    X_sub = X_data.iloc[idx].copy()
    y_sub = y_data.iloc[idx].copy()

    return X_sub, y_sub


# SAME 20k subset for all five models
X_fair, y_fair = fixed_subsample(
    X_train,
    y_train,
    FAIR_TRAIN_SIZE,
    seed=RANDOM_STATE,
)

# SAME 200k subset for GB and MLP
X_scale, y_scale = fixed_subsample(
    X_train,
    y_train,
    SCALABILITY_TRAIN_SIZE,
    seed=RANDOM_STATE,
)

print("\nPrepared subsets:")
print(f"Fair benchmark subset: {len(X_fair):,}")
print(f"Scalability subset:    {len(X_scale):,}")


# ============================================================
# 10. MODEL EVALUATION
# ============================================================

def evaluate_model(
    model_name,
    model,
    X_fit,
    y_fit,
    X_eval,
    y_eval,
):
    print("\n" + "=" * 88)
    print(model_name)
    print("=" * 88)

    print(f"Training samples: {len(X_fit):,}")
    print(f"Test samples:     {len(X_eval):,}")

    start_train = time.perf_counter()
    model.fit(X_fit, y_fit)
    training_time = time.perf_counter() - start_train

    start_pred = time.perf_counter()
    y_pred = model.predict(X_eval)
    prediction_time = time.perf_counter() - start_pred

    mae = mean_absolute_error(
        y_eval,
        y_pred,
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_eval,
            y_pred,
        )
    )

    r2 = r2_score(
        y_eval,
        y_pred,
    )

    print(f"MAE  = {mae:.6f}")
    print(f"RMSE = {rmse:.6f}")
    print(f"R²   = {r2:.6f}")
    print(f"Training time   = {training_time:.2f} s")
    print(f"Prediction time = {prediction_time:.2f} s")

    return {
        "Model": model_name,
        "Training_samples": len(X_fit),
        "Test_samples": len(X_eval),
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "Training_time_s": training_time,
        "Prediction_time_s": prediction_time,
    }


# ============================================================
# 11. MODEL FACTORIES
# ============================================================

def make_linear():
    return Pipeline(
        [
            (
                "scaler",
                StandardScaler(),
            ),
            (
                "model",
                LinearRegression(),
            ),
        ]
    )


def make_tree():
    return DecisionTreeRegressor(
        max_depth=8,
        min_samples_leaf=5,
        random_state=RANDOM_STATE,
    )


def make_svr():
    return Pipeline(
        [
            (
                "scaler",
                StandardScaler(),
            ),
            (
                "model",
                SVR(
                    kernel="rbf",
                    C=10.0,
                    epsilon=0.05,
                    gamma="scale",
                    cache_size=2000,
                ),
            ),
        ]
    )


def make_gb():
    return GradientBoostingRegressor(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=3,
        min_samples_leaf=5,
        subsample=0.8,
        random_state=RANDOM_STATE,
    )


def make_mlp():
    return Pipeline(
        [
            (
                "scaler",
                StandardScaler(),
            ),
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
                    verbose=False,
                ),
            ),
        ]
    )


# ============================================================
# 12. FAIR BENCHMARK — ALL MODELS, SAME 20k
# ============================================================

print("\n\n")
print("#" * 88)
print("EXPERIMENT A — FAIR BENCHMARK")
print("ALL FIVE MODELS USE THE SAME 20,000 TRAINING OBSERVATIONS")
print("#" * 88)

fair_results = []

fair_results.append(
    evaluate_model(
        "Linear Regression",
        make_linear(),
        X_fair,
        y_fair,
        X_test,
        y_test,
    )
)

fair_results.append(
    evaluate_model(
        "Decision Tree",
        make_tree(),
        X_fair,
        y_fair,
        X_test,
        y_test,
    )
)

fair_results.append(
    evaluate_model(
        "SVR",
        make_svr(),
        X_fair,
        y_fair,
        X_test,
        y_test,
    )
)

fair_results.append(
    evaluate_model(
        "Gradient Boosting",
        make_gb(),
        X_fair,
        y_fair,
        X_test,
        y_test,
    )
)

fair_results.append(
    evaluate_model(
        "MLP (32,16)",
        make_mlp(),
        X_fair,
        y_fair,
        X_test,
        y_test,
    )
)


fair_df = pd.DataFrame(fair_results)

fair_df = fair_df[
    [
        "Model",
        "Training_samples",
        "Test_samples",
        "MAE",
        "RMSE",
        "R2",
        "Training_time_s",
        "Prediction_time_s",
    ]
]

fair_df.to_csv(
    FAIR_OUTPUT,
    index=False,
    encoding="utf-8-sig",
)


# ============================================================
# 13. PRINT FAIR TABLE
# ============================================================

print("\n\n")
print("=" * 88)
print("FINAL TABLE 6 — FAIR BENCHMARK")
print("=" * 88)

fair_print = fair_df.copy()

fair_print["MAE"] = fair_print["MAE"].map(
    lambda x: f"{x:.4f}"
)

fair_print["RMSE"] = fair_print["RMSE"].map(
    lambda x: f"{x:.4f}"
)

fair_print["R2"] = fair_print["R2"].map(
    lambda x: f"{x:.4f}"
)

fair_print["Training_time_s"] = fair_print[
    "Training_time_s"
].map(
    lambda x: f"{x:.2f}"
)

fair_print["Prediction_time_s"] = fair_print[
    "Prediction_time_s"
].map(
    lambda x: f"{x:.2f}"
)

print(
    fair_print.to_string(
        index=False
    )
)


# ============================================================
# 14. BEST FAIR MODEL
# ============================================================

best_fair_idx = fair_df["R2"].idxmax()
best_fair = fair_df.loc[best_fair_idx]

print("\nBEST MODEL — FAIR BENCHMARK")
print("-" * 60)

print(f"Model: {best_fair['Model']}")
print(f"MAE : {best_fair['MAE']:.6f}")
print(f"RMSE: {best_fair['RMSE']:.6f}")
print(f"R²  : {best_fair['R2']:.6f}")


# ============================================================
# 15. SCALABILITY BENCHMARK — GB vs MLP, SAME 200k
# ============================================================

print("\n\n")
print("#" * 88)
print("EXPERIMENT B — SCALABILITY BENCHMARK")
print("GRADIENT BOOSTING AND MLP USE THE SAME 200,000 TRAINING OBSERVATIONS")
print("#" * 88)

scale_results = []

scale_results.append(
    evaluate_model(
        "Gradient Boosting",
        make_gb(),
        X_scale,
        y_scale,
        X_test,
        y_test,
    )
)

scale_results.append(
    evaluate_model(
        "MLP (32,16)",
        make_mlp(),
        X_scale,
        y_scale,
        X_test,
        y_test,
    )
)


scale_df = pd.DataFrame(scale_results)

scale_df = scale_df[
    [
        "Model",
        "Training_samples",
        "Test_samples",
        "MAE",
        "RMSE",
        "R2",
        "Training_time_s",
        "Prediction_time_s",
    ]
]

scale_df.to_csv(
    SCALABILITY_OUTPUT,
    index=False,
    encoding="utf-8-sig",
)


# ============================================================
# 16. PRINT SCALABILITY TABLE
# ============================================================

print("\n\n")
print("=" * 88)
print("SCALABILITY RESULTS")
print("=" * 88)

scale_print = scale_df.copy()

scale_print["MAE"] = scale_print["MAE"].map(
    lambda x: f"{x:.4f}"
)

scale_print["RMSE"] = scale_print["RMSE"].map(
    lambda x: f"{x:.4f}"
)

scale_print["R2"] = scale_print["R2"].map(
    lambda x: f"{x:.4f}"
)

scale_print["Training_time_s"] = scale_print[
    "Training_time_s"
].map(
    lambda x: f"{x:.2f}"
)

scale_print["Prediction_time_s"] = scale_print[
    "Prediction_time_s"
].map(
    lambda x: f"{x:.2f}"
)

print(
    scale_print.to_string(
        index=False
    )
)


# ============================================================
# 17. BEST SCALABILITY MODEL
# ============================================================

best_scale_idx = scale_df["R2"].idxmax()
best_scale = scale_df.loc[best_scale_idx]

print("\nBEST MODEL — SCALABILITY BENCHMARK")
print("-" * 60)

print(f"Model: {best_scale['Model']}")
print(f"MAE : {best_scale['MAE']:.6f}")
print(f"RMSE: {best_scale['RMSE']:.6f}")
print(f"R²  : {best_scale['R2']:.6f}")


# ============================================================
# 18. SAVE METADATA
# ============================================================

with open(
    METADATA_OUTPUT,
    "w",
    encoding="utf-8",
) as f:

    f.write("TABLE 6 — FINAL EXPERIMENT INFORMATION\n")
    f.write("=" * 72 + "\n\n")

    f.write(
        f"Dataset: {DATASET_PATH.name}\n"
    )

    f.write(
        f"Dataset rows: {len(df):,}\n"
    )

    f.write(
        f"Dataset columns: {df.shape[1]}\n\n"
    )

    f.write("Input features:\n")

    for col in FEATURE_COLUMNS:
        f.write(
            f"- {col}\n"
        )

    f.write(
        f"\nTarget: {TARGET_COLUMN}\n"
    )

    f.write(
        "\nExcluded quality-component columns:\n"
    )

    for col in QUALITY_COMPONENTS:
        f.write(
            f"- {col}\n"
        )

    f.write(
        f"\nRandom state: {RANDOM_STATE}\n"
    )

    f.write(
        f"Train/test split: "
        f"{1 - TEST_SIZE:.0%}/{TEST_SIZE:.0%}\n"
    )

    f.write(
        f"Training pool: {len(X_train):,}\n"
    )

    f.write(
        f"Test set: {len(X_test):,}\n"
    )

    f.write("\n")
    f.write("EXPERIMENT A — FAIR BENCHMARK\n")
    f.write("-" * 50 + "\n")

    f.write(
        f"Shared training subset: "
        f"{len(X_fair):,}\n"
    )

    f.write(
        "Models:\n"
        "- Linear Regression\n"
        "- Decision Tree\n"
        "- SVR\n"
        "- Gradient Boosting\n"
        "- MLP (32,16)\n"
    )

    f.write(
        "\nAll five models were trained using "
        "exactly the same observations.\n"
    )

    f.write(
        "All five models were evaluated on "
        "exactly the same held-out test set.\n"
    )

    f.write("\n")
    f.write("EXPERIMENT B — SCALABILITY BENCHMARK\n")
    f.write("-" * 50 + "\n")

    f.write(
        f"Shared training subset: "
        f"{len(X_scale):,}\n"
    )

    f.write(
        "Models:\n"
        "- Gradient Boosting\n"
        "- MLP (32,16)\n"
    )

    f.write(
        "\nBoth models were trained using "
        "exactly the same 200,000 observations.\n"
    )

    f.write(
        "Both models were evaluated on "
        "the same held-out test set.\n"
    )

    f.write(
        "\nTarget leakage check: PASSED\n"
    )

    f.write(
        "No organoleptic component was included "
        "among the model inputs.\n"
    )


# ============================================================
# 19. FINAL CHECK
# ============================================================

assert len(X_fair) == FAIR_TRAIN_SIZE
assert len(X_scale) == SCALABILITY_TRAIN_SIZE

assert set(X_fair.columns) == set(FEATURE_COLUMNS)
assert set(X_scale.columns) == set(FEATURE_COLUMNS)

assert not (
    set(QUALITY_COMPONENTS)
    & set(X_fair.columns)
)

assert TARGET_COLUMN not in X_fair.columns


# ============================================================
# 20. FINISH
# ============================================================

print("\n\n")
print("=" * 88)
print("FILES SAVED")
print("=" * 88)

print(f"1. {FAIR_OUTPUT.resolve()}")
print(f"2. {SCALABILITY_OUTPUT.resolve()}")
print(f"3. {METADATA_OUTPUT.resolve()}")

print("\nTarget leakage check: PASSED")
print("DONE.")