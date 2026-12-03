"""
bakery_control_system.py

Единый воспроизводимый модуль для:
1) Mamdani fuzzy controller с 27 правилами;
2) генерации control_dataset_21600.csv;
3) обучения MLP 4-32-16-2;
4) сохранения модели и scaler;
5) проверки качества классификации.

Запуск:
    python bakery_control_system.py
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
import joblib
import warnings

warnings.filterwarnings("ignore")


# ============================================================
# 1. PROCESS SPECIFICATION
# ============================================================

STAGE_RANGES = {
    1: {
        "T": (110.0, 120.0),
        "H": (70.0, 85.0),
        "time": (2.0, 3.0),
    },
    2: {
        "T": (240.0, 250.0),
        "H": (5.0, 10.0),
        "time": (3.0, 3.0),
    },
    3: {
        "T": (150.0, 180.0),
        "H": (14.0, 16.0),
        "time": (33.0, 33.0),
    },
}


# Абсолютное время полного 39-минутного цикла, мин
STAGE_TIME_WINDOWS = {
    1: (0.0, 3.0),
    2: (3.0, 6.0),
    3: (6.0, 39.0),
}


# ============================================================
# 2. BASIC MEMBERSHIP FUNCTIONS
# ============================================================

def trimf_scalar(x, a, b, c):
    """
    Triangular membership function for scalar input.
    """

    x = float(x)

    if x <= a or x >= c:
        return 0.0

    if x == b:
        return 1.0

    if a < x < b:
        return (x - a) / (b - a)

    if b < x < c:
        return (c - x) / (c - b)

    return 0.0


def zmf_scalar(x, a, b):
    """
    Z-shaped membership function.
    """

    x = float(x)

    if x <= a:
        return 1.0

    if x >= b:
        return 0.0

    midpoint = (a + b) / 2.0

    if x <= midpoint:
        return 1.0 - 2.0 * ((x - a) / (b - a)) ** 2

    return 2.0 * ((x - b) / (b - a)) ** 2


def smf_scalar(x, a, b):
    """
    S-shaped membership function.
    """

    x = float(x)

    if x <= a:
        return 0.0

    if x >= b:
        return 1.0

    midpoint = (a + b) / 2.0

    if x <= midpoint:
        return 2.0 * ((x - a) / (b - a)) ** 2

    return 1.0 - 2.0 * ((x - b) / (b - a)) ** 2


# ============================================================
# 3. INPUT MEMBERSHIP FUNCTIONS
# ============================================================

def _term_temp(value, stage):
    """
    Temperature fuzzy terms:
    low / medium / high.

    Membership functions are stage-dependent.
    """

    lo, hi = STAGE_RANGES[stage]["T"]

    width = hi - lo

    if width <= 0:
        width = 10.0

    mid = (lo + hi) / 2.0

    a = lo - width
    b = lo
    c = mid
    d = hi
    e = hi + width

    low = zmf_scalar(
        value,
        a,
        c,
    )

    medium = trimf_scalar(
        value,
        b,
        c,
        d,
    )

    high = smf_scalar(
        value,
        c,
        e,
    )

    return {
        "low": float(low),
        "medium": float(medium),
        "high": float(high),
    }


def _term_hum(value, stage):
    """
    Humidity fuzzy terms:
    low = ZMF
    medium = triangular
    high = SMF
    """

    lo, hi = STAGE_RANGES[stage]["H"]

    width = hi - lo

    if width <= 0:
        width = 5.0

    mid = (lo + hi) / 2.0

    a = max(0.0, lo - width)
    b = lo
    c = mid
    d = hi
    e = hi + width

    low = zmf_scalar(
        value,
        a,
        c,
    )

    medium = trimf_scalar(
        value,
        b,
        c,
        d,
    )

    high = smf_scalar(
        value,
        c,
        e,
    )

    return {
        "low": float(low),
        "medium": float(medium),
        "high": float(high),
    }


# ============================================================
# 4. OUTPUT MEMBERSHIP FUNCTIONS
# ============================================================

OUTPUT_UNIVERSE = np.linspace(
    0.0,
    1.0,
    1001,
)


def output_off_mf(u):
    """
    OFF output membership function.
    Left shoulder over [0, 0.5].
    """

    u = np.asarray(
        u,
        dtype=float,
    )

    result = np.zeros_like(u)

    result[u <= 0.0] = 1.0

    mask = (
        (u > 0.0)
        & (u < 0.5)
    )

    result[mask] = (
        0.5 - u[mask]
    ) / 0.5

    return np.clip(
        result,
        0.0,
        1.0,
    )


def output_on_mf(u):
    """
    ON output membership function.
    Right shoulder over [0.5, 1].
    """

    u = np.asarray(
        u,
        dtype=float,
    )

    result = np.zeros_like(u)

    mask = (
        (u > 0.5)
        & (u < 1.0)
    )

    result[mask] = (
        u[mask] - 0.5
    ) / 0.5

    result[u >= 1.0] = 1.0

    return np.clip(
        result,
        0.0,
        1.0,
    )


OUTPUT_OFF = output_off_mf(
    OUTPUT_UNIVERSE
)

OUTPUT_ON = output_on_mf(
    OUTPUT_UNIVERSE
)


# ============================================================
# 5. RULE BASE — 27 RULES
# ============================================================

RULE_BASE = {

    # --------------------------------------------------------
    # Stage 1 — Moistening
    # --------------------------------------------------------

    ("low", 1, "low"):       (1, 1),
    ("low", 1, "medium"):    (1, 1),
    ("low", 1, "high"):      (1, 0),

    ("medium", 1, "low"):    (1, 1),
    ("medium", 1, "medium"): (1, 0),
    ("medium", 1, "high"):   (0, 0),

    ("high", 1, "low"):      (0, 0),
    ("high", 1, "medium"):   (0, 0),
    ("high", 1, "high"):     (0, 0),

    # --------------------------------------------------------
    # Stage 2 — Roasting
    # --------------------------------------------------------

    ("low", 2, "low"):       (1, 0),
    ("low", 2, "medium"):    (1, 0),
    ("low", 2, "high"):      (1, 0),

    ("medium", 2, "low"):    (1, 0),
    ("medium", 2, "medium"): (1, 0),
    ("medium", 2, "high"):   (1, 0),

    ("high", 2, "low"):      (0, 0),
    ("high", 2, "medium"):   (0, 0),
    ("high", 2, "high"):     (0, 0),

    # --------------------------------------------------------
    # Stage 3 — Baking
    # --------------------------------------------------------

    ("low", 3, "low"):       (1, 1),
    ("low", 3, "medium"):    (1, 1),
    ("low", 3, "high"):      (1, 1),

    ("medium", 3, "low"):    (1, 1),
    ("medium", 3, "medium"): (0, 0),
    ("medium", 3, "high"):   (0, 0),

    ("high", 3, "low"):      (0, 1),
    ("high", 3, "medium"):   (0, 0),
    ("high", 3, "high"):     (0, 0),
}


# ============================================================
# 6. MAMDANI FUZZY INFERENCE — CONTINUOUS OUTPUT
# ============================================================

def fuzzy_infer_continuous(
    temperature,
    humidity,
    stage,
):
    """
    Classical Mamdani inference.

    Procedure:
      1) fuzzification;
      2) AND = min;
      3) implication = min;
      4) aggregation = max;
      5) centroid defuzzification.

    Returns:
        heater_power      in [0, 1]
        humidifier_power  in [0, 1]
    """

    if stage not in STAGE_RANGES:
        raise ValueError(
            f"Unknown stage: {stage}"
        )

    t_terms = _term_temp(
        temperature,
        stage,
    )

    h_terms = _term_hum(
        humidity,
        stage,
    )

    heater_aggregated = np.zeros_like(
        OUTPUT_UNIVERSE
    )

    humidifier_aggregated = np.zeros_like(
        OUTPUT_UNIVERSE
    )

    for (
        t_term,
        rule_stage,
        h_term,
    ), (
        heater_out,
        humidifier_out,
    ) in RULE_BASE.items():

        if rule_stage != stage:
            continue

        activation = min(
            t_terms[t_term],
            h_terms[h_term],
        )

        if activation <= 0.0:
            continue

        heater_mf = (
            OUTPUT_ON
            if heater_out == 1
            else OUTPUT_OFF
        )

        humidifier_mf = (
            OUTPUT_ON
            if humidifier_out == 1
            else OUTPUT_OFF
        )

        # Mamdani implication
        heater_clipped = np.minimum(
            activation,
            heater_mf,
        )

        humidifier_clipped = np.minimum(
            activation,
            humidifier_mf,
        )

        # Mamdani aggregation
        heater_aggregated = np.maximum(
            heater_aggregated,
            heater_clipped,
        )

        humidifier_aggregated = np.maximum(
            humidifier_aggregated,
            humidifier_clipped,
        )

    heater_denominator = np.trapezoid(
        heater_aggregated,
        OUTPUT_UNIVERSE,
    )

    humidifier_denominator = np.trapezoid(
        humidifier_aggregated,
        OUTPUT_UNIVERSE,
    )

    if heater_denominator > 1e-12:

        heater_power = (
            np.trapezoid(
                OUTPUT_UNIVERSE
                * heater_aggregated,
                OUTPUT_UNIVERSE,
            )
            / heater_denominator
        )

    else:

        heater_power = 0.0

    if humidifier_denominator > 1e-12:

        humidifier_power = (
            np.trapezoid(
                OUTPUT_UNIVERSE
                * humidifier_aggregated,
                OUTPUT_UNIVERSE,
            )
            / humidifier_denominator
        )

    else:

        humidifier_power = 0.0

    heater_power = float(
        np.clip(
            heater_power,
            0.0,
            1.0,
        )
    )

    humidifier_power = float(
        np.clip(
            humidifier_power,
            0.0,
            1.0,
        )
    )

    return (
        heater_power,
        humidifier_power,
    )


# ============================================================
# 7. BINARY FUZZY DECISION
# ============================================================

def fuzzy_infer(
    temperature,
    humidity,
    stage,
    threshold=0.5,
):
    """
    Converts continuous Mamdani outputs into binary actuator labels.

    Binary thresholding is used for generation of labels
    for the classification MLP.
    """

    (
        heater_power,
        humidifier_power,
    ) = fuzzy_infer_continuous(
        temperature=temperature,
        humidity=humidity,
        stage=stage,
    )

    heater_on = int(
        heater_power >= threshold
    )

    humidifier_on = int(
        humidifier_power >= threshold
    )

    return (
        heater_on,
        humidifier_on,
    )


# ============================================================
# 8. CONTROL DATASET — 21 600 UNIQUE STATES
# ============================================================

def generate_control_dataset(
    seed=42,
):
    """
    Generates exactly 21,600 process states.

    Per stage:
        120 temperature values
        x 60 humidity values
        = 7,200 observations

    Total:
        7,200 x 3 = 21,600

    Time represents absolute time within the complete cycle.

    Heater and Humidifier labels are generated only
    by the final Mamdani fuzzy controller.
    """

    rng = np.random.default_rng(
        seed
    )

    rows = []

    for stage in [
        1,
        2,
        3,
    ]:

        (
            t_lo,
            t_hi,
        ) = STAGE_RANGES[
            stage
        ]["T"]

        (
            h_lo,
            h_hi,
        ) = STAGE_RANGES[
            stage
        ]["H"]

        (
            time_lo,
            time_hi,
        ) = STAGE_TIME_WINDOWS[
            stage
        ]

        temp_grid = np.linspace(
            t_lo - 30.0,
            t_hi + 30.0,
            120,
        )

        hum_grid = np.linspace(
            max(
                0.0,
                h_lo - 20.0,
            ),
            min(
                100.0,
                h_hi + 20.0,
            ),
            60,
        )

        for T in temp_grid:

            for H in hum_grid:

                time = rng.uniform(
                    time_lo,
                    time_hi,
                )

                (
                    heater,
                    humidifier,
                ) = fuzzy_infer(
                    temperature=T,
                    humidity=H,
                    stage=stage,
                )

                rows.append(
                    {
                        "Stage": int(stage),
                        "Time": float(time),
                        "T": float(T),
                        "H": float(H),
                        "Heater": int(heater),
                        "Humidifier": int(humidifier),
                    }
                )

    df = pd.DataFrame(
        rows
    )

    # --------------------------------------------------------
    # Internal validation
    # --------------------------------------------------------

    expected_rows = 21_600

    if len(df) != expected_rows:

        raise RuntimeError(
            f"Expected {expected_rows} rows, "
            f"got {len(df)}."
        )

    duplicate_inputs = df.duplicated(
        subset=[
            "Stage",
            "Time",
            "T",
            "H",
        ]
    ).sum()

    if duplicate_inputs != 0:

        raise RuntimeError(
            "Duplicate input states detected: "
            f"{duplicate_inputs}"
        )

    if df.isna().any().any():

        raise RuntimeError(
            "NaN values detected."
        )

    numerical_columns = [
        "Stage",
        "Time",
        "T",
        "H",
        "Heater",
        "Humidifier",
    ]

    if not np.isfinite(
        df[
            numerical_columns
        ].to_numpy()
    ).all():

        raise RuntimeError(
            "Non-finite values detected."
        )

    if not set(
        df["Heater"].unique()
    ).issubset(
        {0, 1}
    ):

        raise RuntimeError(
            "Heater labels are not binary."
        )

    if not set(
        df["Humidifier"].unique()
    ).issubset(
        {0, 1}
    ):

        raise RuntimeError(
            "Humidifier labels are not binary."
        )

    return df


# ============================================================
# 9. FIRST-ORDER OVEN MODEL
# ============================================================

PLANT_PARAMS = {
    "T_ambient": 25.0,
    "T_hot": 280.0,
    "H_dry": 7.0,
    "H_wet": 90.0,
    "tau_heat": 3.0,
    "tau_cool": 4.0,
}


def step_plant(
    temperature,
    humidity,
    heater_on,
    humidifier_on,
    dt=1.0,
    p=PLANT_PARAMS,
):
    """
    First-order process model.

    dt and time constants must use the same time unit.
    """

    heater_command = (
        float(heater_on)
        if np.isscalar(heater_on)
        else float(
            np.asarray(
                heater_on
            ).item()
        )
    )

    humidifier_command = (
        float(humidifier_on)
        if np.isscalar(humidifier_on)
        else float(
            np.asarray(
                humidifier_on
            ).item()
        )
    )

    heater_command = float(
        np.clip(
            heater_command,
            0.0,
            1.0,
        )
    )

    humidifier_command = float(
        np.clip(
            humidifier_command,
            0.0,
            1.0,
        )
    )

    temperature_time_constant = (
        p["tau_cool"]
        + heater_command
        * (
            p["tau_heat"]
            - p["tau_cool"]
        )
    )

    temperature_equilibrium = (
        p["T_ambient"]
        + heater_command
        * (
            p["T_hot"]
            - p["T_ambient"]
        )
    )

    new_temperature = (
        temperature
        + (dt / temperature_time_constant)
        * (
            temperature_equilibrium - temperature
        )
    )

    humidity_time_constant = (
        p["tau_cool"]
        + humidifier_command
        * (
            p["tau_heat"]
            - p["tau_cool"]
        )
    )

    humidity_equilibrium = (
        p["H_dry"]
        + humidifier_command
        * (
            p["H_wet"]
            - p["H_dry"]
        )
    )

    new_humidity = (
        humidity
        + (dt / humidity_time_constant)
        * (
            humidity_equilibrium - humidity
        )
    )

    new_humidity = float(
        np.clip(
            new_humidity,
            0.0,
            100.0,
        )
    )

    return (
        float(new_temperature),
        new_humidity,
    )


# ============================================================
# 10. TRAIN MLP CLASSIFIER — 4-32-16-2
# ============================================================

def train_mlp(
    df,
    seed=42,
):
    """
    Classification MLP.

    Inputs:
        Stage
        Time
        T
        H

    Hidden layers:
        32
        16

    Outputs:
        Heater
        Humidifier
    """

    X = df[
        [
            "Stage",
            "Time",
            "T",
            "H",
        ]
    ].to_numpy(
        dtype=float
    )

    y = df[
        [
            "Heater",
            "Humidifier",
        ]
    ].to_numpy(
        dtype=int
    )

    joint_class = (
        df["Heater"].astype(str)
        + "-"
        + df["Humidifier"].astype(str)
    )

    (
        X_train,
        X_test,
        y_train,
        y_test,
    ) = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=seed,
        stratify=joint_class,
    )

    scaler = StandardScaler()

    x_train_scaled = (
        scaler.fit_transform(
            X_train
        )
    )

    x_test_scaled = (
        scaler.transform(
            X_test
        )
    )

    mlp = MLPClassifier(
        hidden_layer_sizes=(
            32,
            16,
        ),
        activation="relu",
        solver="adam",
        learning_rate_init=0.001,
        max_iter=300,
        early_stopping=True,
        validation_fraction=0.10,
        n_iter_no_change=15,
        random_state=seed,
    )

    mlp.fit(
        x_train_scaled,
        y_train,
    )

    predictions = mlp.predict(
        x_test_scaled
    )

    heater_accuracy = (
        accuracy_score(
            y_test[:, 0],
            predictions[:, 0],
        )
    )

    humidifier_accuracy = (
        accuracy_score(
            y_test[:, 1],
            predictions[:, 1],
        )
    )

    joint_accuracy = float(
        np.mean(
            np.all(
                predictions == y_test,
                axis=1,
            )
        )
    )

    metrics = {
        "heater": float(
            heater_accuracy
        ),
        "humidifier": float(
            humidifier_accuracy
        ),
        "joint": float(
            joint_accuracy
        ),
    }

    joblib.dump(
        mlp,
        "mlp_control_model.joblib",
    )

    joblib.dump(
        scaler,
        "mlp_control_scaler.joblib",
    )

    return (
        mlp,
        scaler,
        metrics,
    )


# ============================================================
# 11. BASIC FUZZY SELF-CHECKS
# ============================================================

def run_fuzzy_self_checks():
    """
    Simple sanity checks before dataset generation.
    """

    if len(RULE_BASE) != 27:
        raise RuntimeError(
            f"RULE_BASE must contain 27 rules; "
            f"found {len(RULE_BASE)}."
        )

    test_cases = [
        (100.0, 60.0, 1),
        (115.0, 77.0, 1),
        (245.0, 7.0, 2),
        (165.0, 15.0, 3),
        (165.0, 10.0, 3),
    ]

    for T, H, stage in test_cases:

        heater_power, hum_power = (
            fuzzy_infer_continuous(
                temperature=T,
                humidity=H,
                stage=stage,
            )
        )

        if not (
            0.0
            <= heater_power
            <= 1.0
        ):
            raise RuntimeError(
                "Invalid heater fuzzy output."
            )

        if not (
            0.0
            <= hum_power
            <= 1.0
        ):
            raise RuntimeError(
                "Invalid humidifier fuzzy output."
            )


# ============================================================
# 12. MAIN
# ============================================================

if __name__ == "__main__":

    print("=" * 70)

    print(
        "FINAL MAMDANI FUZZY + MLP CONTROL PIPELINE"
    )

    print("=" * 70)

    print(
        "\n1. Running fuzzy-controller self-checks..."
    )

    run_fuzzy_self_checks()

    print(
        "Self-checks passed."
    )

    print(
        "\n2. Generating control dataset..."
    )

    df = generate_control_dataset(
        seed=42
    )

    df.to_csv(
        "control_dataset_21600.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print(
        "Saved: control_dataset_21600.csv"
    )

    print(
        f"Rows: {len(df):,}"
    )

    duplicate_inputs = df.duplicated(
        subset=[
            "Stage",
            "Time",
            "T",
            "H",
        ]
    ).sum()

    print(
        f"Duplicate input states: "
        f"{duplicate_inputs}"
    )

    print(
        "\nClass balance:"
    )

    print(
        f"Heater ON:     "
        f"{df['Heater'].mean():.2%}"
    )

    print(
        f"Humidifier ON: "
        f"{df['Humidifier'].mean():.2%}"
    )

    print(
        "\nJoint output classes:"
    )

    joint_counts = (
        df.groupby(
            [
                "Heater",
                "Humidifier",
            ]
        )
        .size()
        .rename("Count")
        .reset_index()
    )

    print(
        joint_counts.to_string(
            index=False
        )
    )

    print(
        "\n3. Training MLP classifier "
        "(4-32-16-2)..."
    )

    (
        mlp,
        scaler,
        metrics,
    ) = train_mlp(
        df,
        seed=42,
    )

    print(
        "\nFinal MLP metrics:"
    )

    print(
        f"Heater accuracy:     "
        f"{metrics['heater']:.4f}"
    )

    print(
        f"Humidifier accuracy: "
        f"{metrics['humidifier']:.4f}"
    )

    print(
        f"Joint accuracy:      "
        f"{metrics['joint']:.4f}"
    )

    print(
        "\nSaved files:"
    )

    print(
        "- control_dataset_21600.csv"
    )

    print(
        "- mlp_control_model.joblib"
    )

    print(
        "- mlp_control_scaler.joblib"
    )

    print(
        "\nPipeline completed successfully."
    )

    print("=" * 70)