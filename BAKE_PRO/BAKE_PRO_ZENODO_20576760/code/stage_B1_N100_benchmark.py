# stage_B1_N100_benchmark.py
# ============================================================
# STAGE B1 — PAIRED N=100 BENCHMARK WITH FROZEN A3 HYBRID
#
# Controllers:
#   1. Fuzzy      — final continuous 27-rule Mamdani
#   2. MLP-only   — trained MLP-Control
#   3. Hybrid     — frozen A3 law, DU_MAX = 1.0
#   4. PI         — IMC-style baseline
#
# Frozen benchmark conditions:
#   - N = 100 paired scenarios
#   - random seed = 42
#   - same T0, H0 and disturbance for all four controllers
#   - cycle = 39 min
#       Stage 1: 0–3 min
#       Stage 2: 3–6 min
#       Stage 3: 6–39 min
#   - control interval = 5 s
#   - disturbance = 3-min forced actuator interruption
#   - success = both T and H remain inside Stage-3 bands
#               continuously until cycle end, with >= 2 min persistence
#   - switch metric = crossings of normalized control through 0.5
#                     (NOT physical relay switching count)
#
# IMPORTANT:
#   This script DOES NOT import hybrid_fixed.py.
#   The frozen A3 Hybrid law is embedded directly here.
#
# Required files in SAME folder:
#   bakery_control_system.py
#   mlp_control_model.joblib
#   mlp_control_scaler.joblib
#
# Run:
#   python stage_B1_N100_benchmark.py
#
# Outputs:
#   table5_B1_scenarios_N100.csv
#   table5_B1_raw_N100.csv
#   table5_B1_summary_N100.csv
#   table5_B1_experiment_info.txt
# ============================================================

from pathlib import Path
import sys
import hashlib
import numpy as np
import pandas as pd
import joblib

ROOT = Path(__file__).resolve().parent

CORE_PATH = ROOT / "bakery_control_system.py"
MODEL_PATH = ROOT / "mlp_control_model.joblib"
SCALER_PATH = ROOT / "mlp_control_scaler.joblib"
PACKAGE_MODELS_DIR = ROOT.parent / "models"
if not MODEL_PATH.is_file():
    MODEL_PATH = PACKAGE_MODELS_DIR / MODEL_PATH.name
if not SCALER_PATH.is_file():
    SCALER_PATH = PACKAGE_MODELS_DIR / SCALER_PATH.name

for p in (CORE_PATH, MODEL_PATH, SCALER_PATH):
    if not p.exists():
        raise FileNotFoundError(
            f"Missing required file: {p.name}\n"
            f"Looked next to the script and in {PACKAGE_MODELS_DIR}."
        )

sys.path.insert(0, str(ROOT))

from bakery_control_system import (  # noqa: E402
    STAGE_RANGES,
    fuzzy_infer_continuous,
    step_plant,
)

MLP = joblib.load(MODEL_PATH)
SCALER = joblib.load(SCALER_PATH)

# ============================================================
# 1. CONFIGURATION
# ============================================================

RANDOM_SEED = 42
N_RUNS = 100

TOTAL_TIME_MIN = 39.0

STAGE1_END = 3.0
STAGE2_END = 6.0
STAGE3_END = 39.0

DT_SEC = 5.0
DT_MIN = DT_SEC / 60.0

DISTURBANCE_DURATION_MIN = 3.0

# Frozen after Stage A2/A3
DU_MAX = 1.0

OUTPUT_SCENARIOS = "table5_B1_scenarios_N100.csv"
OUTPUT_RAW = "table5_B1_raw_N100.csv"
OUTPUT_SUMMARY = "table5_B1_summary_N100.csv"
OUTPUT_INFO = "table5_B1_experiment_info.txt"

# PI baseline retained from the prior benchmark
PI_T_KP = 0.01188
PI_T_KI = 0.00396

PI_H_KP = 0.03651
PI_H_KI = 0.01217


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


# ============================================================
# 3. STAGE FUNCTIONS
# ============================================================

def get_stage(time_min):
    if time_min < STAGE1_END:
        return 1
    if time_min < STAGE2_END:
        return 2
    return 3


def get_setpoints(stage):
    T_lo, T_hi = STAGE_RANGES[stage]["T"]
    H_lo, H_hi = STAGE_RANGES[stage]["H"]

    return (
        0.5 * (T_lo + T_hi),
        0.5 * (H_lo + H_hi),
    )


def get_tolerances(stage):
    T_lo, T_hi = STAGE_RANGES[stage]["T"]
    H_lo, H_hi = STAGE_RANGES[stage]["H"]

    return (
        0.5 * (T_hi - T_lo),
        0.5 * (H_hi - H_lo),
    )


# ============================================================
# 4. PI CONTROLLER
# ============================================================

class PIController:

    def __init__(self):
        self.int_T = 0.0
        self.int_H = 0.0
        self.prev_stage = None

    def step(self, T, H, stage):

        T_sp, H_sp = get_setpoints(stage)

        if self.prev_stage is None or stage != self.prev_stage:
            self.int_T = 0.0
            self.int_H = 0.0

        eT = T_sp - T
        eH = H_sp - H

        self.int_T += eT * DT_MIN
        self.int_H += eH * DT_MIN

        raw_T = (
            PI_T_KP * eT
            + PI_T_KI * self.int_T
        )

        raw_H = (
            PI_H_KP * eH
            + PI_H_KI * self.int_H
        )

        uT = float(np.clip(raw_T, 0.0, 1.0))
        uH = float(np.clip(raw_H, 0.0, 1.0))

        # simple anti-windup
        if raw_T != uT:
            self.int_T -= eT * DT_MIN

        if raw_H != uH:
            self.int_H -= eH * DT_MIN

        self.prev_stage = stage

        return uT, uH


# ============================================================
# 5. FINAL 27-RULE MAMDANI ACTION
# ============================================================

def fuzzy_action(T, H, stage):
    uT, uH = fuzzy_infer_continuous(
        temperature=T,
        humidity=H,
        stage=stage,
    )
    return float(uT), float(uH)


# ============================================================
# 6. MLP ACTION
# ============================================================

def mlp_action(T, H, time_min, stage):
    """
    IMPORTANT:
    Time is the ABSOLUTE cycle time in minutes.
    Input order matches the final training core:
        [Stage, Time, T, H]
    """
    X = np.array(
        [[stage, time_min, T, H]],
        dtype=float,
    )

    pred = np.asarray(
        MLP.predict(
            SCALER.transform(X)
        )
    ).reshape(1, -1)[0]

    if pred.size != 2:
        raise RuntimeError(
            f"MLP-Control must return 2 outputs, got {pred.size}: {pred}"
        )

    return float(pred[0]), float(pred[1])


# ============================================================
# 7. FROZEN FUZZY-PD CORRECTOR
# ============================================================

def _tri(x, a, b, c):
    if x <= a or x >= c:
        return 0.0

    if x == b:
        return 1.0

    if x < b:
        return (x - a) / (b - a)

    return (c - x) / (c - b)


def _terms(x_norm):
    N = _tri(x_norm, -3.0, -1.0, 0.0)
    Z = _tri(x_norm, -1.0, 0.0, 1.0)
    P = _tri(x_norm, 0.0, 1.0, 3.0)

    if x_norm <= -1.0:
        N = 1.0

    if x_norm >= 1.0:
        P = 1.0

    return {
        "N": N,
        "Z": Z,
        "P": P,
    }


FUZZY_PD_RULES = {
    ("N", "N"): -1.0,
    ("N", "Z"): -1.0,
    ("N", "P"):  0.0,

    ("Z", "N"): -1.0,
    ("Z", "Z"):  0.0,
    ("Z", "P"):  1.0,

    ("P", "N"):  0.0,
    ("P", "Z"):  1.0,
    ("P", "P"):  1.0,
}


def fuzzy_pd_corrector(e, de, tol):

    tol = max(float(tol), 1e-12)

    e_n = e / tol
    de_n = de / tol

    e_terms = _terms(e_n)
    de_terms = _terms(de_n)

    num = 0.0
    den = 0.0

    for (e_term, de_term), rule_value in FUZZY_PD_RULES.items():

        activation = min(
            e_terms[e_term],
            de_terms[de_term],
        )

        if activation <= 0.0:
            continue

        num += activation * rule_value
        den += activation

    du_norm = (
        num / den
        if den > 0.0
        else 0.0
    )

    return float(
        DU_MAX * du_norm
    )


# ============================================================
# 8. FROZEN A3 HYBRID
# ============================================================

class HybridController:
    """
    Frozen Stage-A3 controller.

    u_MLP = pi_MLP(Stage, Time, T, H)
    dU_F  = FuzzyPD(e, de, stage)
    u     = clip(u_MLP + dU_F, 0, 1)

    Stage transition:
    derivative memory is reset to the current error
    to avoid an artificial derivative kick.
    """

    def __init__(self):
        self.prev_stage = None
        self.eT_prev = 0.0
        self.eH_prev = 0.0

    def step(self, T, H, time_min, stage):

        T_sp, H_sp = get_setpoints(stage)
        tol_T, tol_H = get_tolerances(stage)

        eT = T_sp - T
        eH = H_sp - H

        if self.prev_stage is None or stage != self.prev_stage:
            self.eT_prev = eT
            self.eH_prev = eH

        deT = eT - self.eT_prev
        deH = eH - self.eH_prev

        uT_mlp, uH_mlp = mlp_action(
            T=T,
            H=H,
            time_min=time_min,
            stage=stage,
        )

        duT = fuzzy_pd_corrector(
            e=eT,
            de=deT,
            tol=tol_T,
        )

        duH = fuzzy_pd_corrector(
            e=eH,
            de=deH,
            tol=tol_H,
        )

        uT = float(
            np.clip(
                uT_mlp + duT,
                0.0,
                1.0,
            )
        )

        uH = float(
            np.clip(
                uH_mlp + duH,
                0.0,
                1.0,
            )
        )

        self.eT_prev = eT
        self.eH_prev = eH
        self.prev_stage = stage

        return {
            "heater": uT,
            "humidifier": uH,
            "uT_mlp": float(uT_mlp),
            "uH_mlp": float(uH_mlp),
            "duT": float(duT),
            "duH": float(duH),
        }


# ============================================================
# 9. SWITCH / THRESHOLD CROSSING METRIC
# ============================================================

def threshold_crossing_count(values, threshold=0.5):

    values = np.asarray(
        values,
        dtype=float,
    )

    if len(values) < 2:
        return 0

    binary = (
        values >= threshold
    )

    return int(
        np.sum(
            binary[1:] != binary[:-1]
        )
    )


# ============================================================
# 10. SUCCESS / SETTLING METRIC
# ============================================================

def persistent_band_success(
    time_arr,
    T_arr,
    H_arr,
):
    """
    Joint Stage-3 success.

    Success requires a time during Stage 3 such that:
      - T is inside Stage-3 T band
      - H is inside Stage-3 H band
      - BOTH stay inside continuously until cycle end
      - at least 2 min remain from that settling point
    """

    time_arr = np.asarray(time_arr)
    T_arr = np.asarray(T_arr)
    H_arr = np.asarray(H_arr)

    mask = (
        time_arr >= STAGE2_END
    )

    t3 = time_arr[mask]
    T3 = T_arr[mask]
    H3 = H_arr[mask]

    if len(t3) == 0:
        return False, np.nan

    T_lo, T_hi = STAGE_RANGES[3]["T"]
    H_lo, H_hi = STAGE_RANGES[3]["H"]

    good = (
        (T3 >= T_lo)
        & (T3 <= T_hi)
        & (H3 >= H_lo)
        & (H3 <= H_hi)
    )

    MIN_PERSISTENCE_MIN = 2.0

    for i in range(len(good)):

        remaining = (
            STAGE3_END - t3[i]
        )

        if remaining < MIN_PERSISTENCE_MIN:
            continue

        if np.all(good[i:]):
            return True, float(t3[i])

    return False, np.nan


# ============================================================
# 11. PEAK BAND VIOLATION
# ============================================================

def peak_band_violation(
    values,
    low,
    high,
):
    values = np.asarray(
        values,
        dtype=float,
    )

    below = np.maximum(
        low - values,
        0.0,
    )

    above = np.maximum(
        values - high,
        0.0,
    )

    violation = np.maximum(
        below,
        above,
    )

    return float(
        np.max(violation)
    )


# ============================================================
# 12. TERMINAL MSE
# ============================================================

def terminal_mse(
    time_arr,
    values,
    setpoint,
):
    """
    Mean squared error over final 20% of Stage 3.
    """

    time_arr = np.asarray(time_arr)
    values = np.asarray(values)

    stage3_duration = (
        STAGE3_END - STAGE2_END
    )

    terminal_start = (
        STAGE3_END
        - 0.20 * stage3_duration
    )

    mask = (
        time_arr >= terminal_start
    )

    if not np.any(mask):
        return np.nan

    err = (
        values[mask] - setpoint
    )

    return float(
        np.mean(
            err ** 2
        )
    )


# ============================================================
# 13. SINGLE SIMULATION
# ============================================================

def simulate_controller(
    controller_name,
    T0,
    H0,
    disturbance_start=None,
):

    times = np.arange(
        0.0,
        TOTAL_TIME_MIN + 1e-12,
        DT_MIN,
    )

    T = float(T0)
    H = float(H0)

    T_hist = []
    H_hist = []

    heater_hist = []
    humidifier_hist = []

    stage_hist = []

    hybrid_controller = (
        HybridController()
        if controller_name == "Hybrid"
        else None
    )

    pi_controller = (
        PIController()
        if controller_name == "PI"
        else None
    )

    # Additional frozen-Hybrid internal logs
    hybrid_uT_mlp_hist = []
    hybrid_uH_mlp_hist = []
    hybrid_duT_hist = []
    hybrid_duH_hist = []

    for time_min in times:

        stage = get_stage(time_min)

        # ----------------------------------------------------
        # Controller calculation
        # ----------------------------------------------------

        if controller_name == "Fuzzy":

            uT, uH = fuzzy_action(
                T=T,
                H=H,
                stage=stage,
            )

            hybrid_uT_mlp_hist.append(np.nan)
            hybrid_uH_mlp_hist.append(np.nan)
            hybrid_duT_hist.append(np.nan)
            hybrid_duH_hist.append(np.nan)

        elif controller_name == "MLP-only":

            uT, uH = mlp_action(
                T=T,
                H=H,
                time_min=time_min,
                stage=stage,
            )

            hybrid_uT_mlp_hist.append(np.nan)
            hybrid_uH_mlp_hist.append(np.nan)
            hybrid_duT_hist.append(np.nan)
            hybrid_duH_hist.append(np.nan)

        elif controller_name == "Hybrid":

            result = hybrid_controller.step(
                T=T,
                H=H,
                time_min=time_min,
                stage=stage,
            )

            uT = result["heater"]
            uH = result["humidifier"]

            hybrid_uT_mlp_hist.append(
                result["uT_mlp"]
            )
            hybrid_uH_mlp_hist.append(
                result["uH_mlp"]
            )
            hybrid_duT_hist.append(
                result["duT"]
            )
            hybrid_duH_hist.append(
                result["duH"]
            )

        elif controller_name == "PI":

            uT, uH = pi_controller.step(
                T=T,
                H=H,
                stage=stage,
            )

            hybrid_uT_mlp_hist.append(np.nan)
            hybrid_uH_mlp_hist.append(np.nan)
            hybrid_duT_hist.append(np.nan)
            hybrid_duH_hist.append(np.nan)

        else:

            raise ValueError(
                f"Unknown controller: {controller_name}"
            )

        # ----------------------------------------------------
        # Forced actuator interruption
        # ----------------------------------------------------

        disturbance_active = False

        if disturbance_start is not None:

            disturbance_end = (
                disturbance_start
                + DISTURBANCE_DURATION_MIN
            )

            disturbance_active = (
                disturbance_start
                <= time_min
                < disturbance_end
            )

        if disturbance_active:

            applied_uT = 0.0
            applied_uH = 0.0

        else:

            applied_uT = float(uT)
            applied_uH = float(uH)

        # ----------------------------------------------------
        # Store state + applied commands
        # ----------------------------------------------------

        T_hist.append(T)
        H_hist.append(H)

        heater_hist.append(
            applied_uT
        )

        humidifier_hist.append(
            applied_uH
        )

        stage_hist.append(
            stage
        )

        # ----------------------------------------------------
        # Plant step
        # ----------------------------------------------------

        T, H = step_plant(
            temperature=T,
            humidity=H,
            heater_on=applied_uT,
            humidifier_on=applied_uH,
            dt=DT_MIN,
        )

    # --------------------------------------------------------
    # Arrays
    # --------------------------------------------------------

    time_arr = np.asarray(times)
    T_arr = np.asarray(T_hist)
    H_arr = np.asarray(H_hist)

    heater_arr = np.asarray(
        heater_hist
    )

    humidifier_arr = np.asarray(
        humidifier_hist
    )

    # --------------------------------------------------------
    # Stage 3 metrics
    # --------------------------------------------------------

    stage3_mask = (
        time_arr >= STAGE2_END
    )

    T3 = T_arr[stage3_mask]
    H3 = H_arr[stage3_mask]

    T3_lo, T3_hi = (
        STAGE_RANGES[3]["T"]
    )

    H3_lo, H3_hi = (
        STAGE_RANGES[3]["H"]
    )

    T_sp, H_sp = (
        get_setpoints(3)
    )

    peak_T = peak_band_violation(
        T3,
        T3_lo,
        T3_hi,
    )

    peak_H = peak_band_violation(
        H3,
        H3_lo,
        H3_hi,
    )

    mse_T = terminal_mse(
        time_arr,
        T_arr,
        T_sp,
    )

    mse_H = terminal_mse(
        time_arr,
        H_arr,
        H_sp,
    )

    success, settling_time = (
        persistent_band_success(
            time_arr,
            T_arr,
            H_arr,
        )
    )

    switches_heater = (
        threshold_crossing_count(
            heater_arr
        )
    )

    switches_humidifier = (
        threshold_crossing_count(
            humidifier_arr
        )
    )

    # --------------------------------------------------------
    # Extra diagnostic: contradictory final commands in Stage 3
    # --------------------------------------------------------

    T_hi_vec = T3_hi
    H_hi_vec = H3_hi

    heater3 = heater_arr[stage3_mask]
    humid3 = humidifier_arr[stage3_mask]

    bad_heat_mask = (
        (T3 > T_hi_vec)
        & (heater3 > 1e-9)
    )

    bad_hum_mask = (
        (H3 > H_hi_vec)
        & (humid3 > 1e-9)
    )

    bad_heat_pct = (
        100.0 * np.mean(bad_heat_mask)
        if len(bad_heat_mask)
        else 0.0
    )

    bad_hum_pct = (
        100.0 * np.mean(bad_hum_mask)
        if len(bad_hum_mask)
        else 0.0
    )

    return {
        "controller": controller_name,

        "peak_violation_T": peak_T,
        "peak_violation_H": peak_H,

        "terminal_mse_T": mse_T,
        "terminal_mse_H": mse_H,

        "success": int(success),
        "settling_time_min": settling_time,

        "switch_count_heater": (
            switches_heater
        ),

        "switch_count_humidifier": (
            switches_humidifier
        ),

        "stage3_bad_heat_command_pct": (
            float(bad_heat_pct)
        ),

        "stage3_bad_humidifier_command_pct": (
            float(bad_hum_pct)
        ),

        "final_T": float(T_arr[-1]),
        "final_H": float(H_arr[-1]),
    }


# ============================================================
# 14. GENERATE PAIRED SCENARIOS
# ============================================================

def generate_scenarios():
    """
    Exact paired-scenario structure retained from final_table5.py.
    """

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    scenarios = []

    for run_id in range(
        1,
        N_RUNS + 1,
    ):

        T0 = rng.uniform(
            20.0,
            30.0,
        )

        H0 = rng.uniform(
            3.0,
            12.0,
        )

        disturbance_present = (
            rng.random() < 0.5
        )

        if disturbance_present:

            disturbance_start = float(
                rng.integers(
                    10,
                    30,
                )
            )

        else:

            disturbance_start = None

        scenarios.append(
            {
                "run_id": run_id,

                "T0": float(T0),
                "H0": float(H0),

                "disturbance_present": int(
                    disturbance_present
                ),

                "disturbance_start_min": (
                    disturbance_start
                    if disturbance_start
                    is not None
                    else np.nan
                ),
            }
        )

    return pd.DataFrame(
        scenarios
    )


# ============================================================
# 15. RUN N=100
# ============================================================

def run_experiment():

    print("=" * 78)
    print("STAGE B1 — PAIRED N=100 BENCHMARK")
    print("=" * 78)

    print(f"Cycle:          {TOTAL_TIME_MIN:.0f} min")
    print("Stages:         0–3 / 3–6 / 6–39 min")
    print(f"DT:             {DT_SEC:.0f} s")
    print(f"N:              {N_RUNS}")
    print(f"Seed:           {RANDOM_SEED}")
    print(f"Hybrid DU_MAX:  {DU_MAX}")
    print("Hybrid Time:    absolute cycle time")
    print("Stage reset:    derivative memory reset")
    print(
        "Disturbance:    3-min forced actuator interruption "
        "in 50% probability scenarios"
    )

    scenarios = generate_scenarios()

    scenarios.to_csv(
        ROOT / OUTPUT_SCENARIOS,
        index=False,
        encoding="utf-8-sig",
    )

    controllers = [
        "Fuzzy",
        "MLP-only",
        "Hybrid",
        "PI",
    ]

    rows = []

    for controller in controllers:

        print(
            f"\nRunning {controller}..."
        )

        for i, scenario in scenarios.iterrows():

            disturbance_start = (
                None
                if pd.isna(
                    scenario[
                        "disturbance_start_min"
                    ]
                )
                else float(
                    scenario[
                        "disturbance_start_min"
                    ]
                )
            )

            result = simulate_controller(
                controller_name=controller,

                T0=float(
                    scenario["T0"]
                ),

                H0=float(
                    scenario["H0"]
                ),

                disturbance_start=(
                    disturbance_start
                ),
            )

            result.update(
                {
                    "run_id": int(
                        scenario["run_id"]
                    ),

                    "T0": float(
                        scenario["T0"]
                    ),

                    "H0": float(
                        scenario["H0"]
                    ),

                    "disturbance_present": int(
                        scenario[
                            "disturbance_present"
                        ]
                    ),

                    "disturbance_start_min": (
                        disturbance_start
                        if disturbance_start
                        is not None
                        else np.nan
                    ),
                }
            )

            rows.append(
                result
            )

            if (i + 1) % 25 == 0:
                print(
                    f"  {i + 1}/{N_RUNS}"
                )

    raw = pd.DataFrame(
        rows
    )

    raw.to_csv(
        ROOT / OUTPUT_RAW,
        index=False,
        encoding="utf-8-sig",
    )

    return raw, scenarios


# ============================================================
# 16. SUMMARY STATISTICS
# ============================================================

def median_iqr(series):

    series = pd.Series(
        series
    ).dropna()

    if len(series) == 0:
        return (
            np.nan,
            np.nan,
            np.nan,
        )

    return (
        float(
            series.median()
        ),
        float(
            series.quantile(0.25)
        ),
        float(
            series.quantile(0.75)
        ),
    )


def create_summary(raw):

    summary_rows = []

    controller_order = [
        "Fuzzy",
        "MLP-only",
        "Hybrid",
        "PI",
    ]

    for controller in controller_order:

        df = raw[
            raw["controller"]
            == controller
        ].copy()

        (
            T_peak_med,
            T_peak_q1,
            T_peak_q3,
        ) = median_iqr(
            df[
                "peak_violation_T"
            ]
        )

        (
            H_peak_med,
            H_peak_q1,
            H_peak_q3,
        ) = median_iqr(
            df[
                "peak_violation_H"
            ]
        )

        (
            T_mse_med,
            T_mse_q1,
            T_mse_q3,
        ) = median_iqr(
            df[
                "terminal_mse_T"
            ]
        )

        (
            H_mse_med,
            H_mse_q1,
            H_mse_q3,
        ) = median_iqr(
            df[
                "terminal_mse_H"
            ]
        )

        success_count = int(
            df["success"].sum()
        )

        success_pct = (
            100.0
            * success_count
            / len(df)
        )

        settling_successful = (
            df.loc[
                df["success"] == 1,
                "settling_time_min",
            ]
        )

        (
            settle_med,
            settle_q1,
            settle_q3,
        ) = median_iqr(
            settling_successful
        )

        summary_rows.append(
            {
                "controller": controller,

                "T_peak_violation_median": T_peak_med,
                "T_peak_violation_Q1": T_peak_q1,
                "T_peak_violation_Q3": T_peak_q3,

                "H_peak_violation_median": H_peak_med,
                "H_peak_violation_Q1": H_peak_q1,
                "H_peak_violation_Q3": H_peak_q3,

                "T_terminal_MSE_median": T_mse_med,
                "T_terminal_MSE_Q1": T_mse_q1,
                "T_terminal_MSE_Q3": T_mse_q3,

                "H_terminal_MSE_median": H_mse_med,
                "H_terminal_MSE_Q1": H_mse_q1,
                "H_terminal_MSE_Q3": H_mse_q3,

                "success_count": success_count,
                "success_pct": success_pct,

                "settling_time_median_min": settle_med,
                "settling_time_Q1_min": settle_q1,
                "settling_time_Q3_min": settle_q3,

                "heater_threshold_crossings_mean": float(
                    df[
                        "switch_count_heater"
                    ].mean()
                ),

                "humidifier_threshold_crossings_mean": float(
                    df[
                        "switch_count_humidifier"
                    ].mean()
                ),

                "stage3_bad_heat_command_pct_mean": float(
                    df[
                        "stage3_bad_heat_command_pct"
                    ].mean()
                ),

                "stage3_bad_humidifier_command_pct_mean": float(
                    df[
                        "stage3_bad_humidifier_command_pct"
                    ].mean()
                ),

                "final_T_median": float(
                    df["final_T"].median()
                ),

                "final_H_median": float(
                    df["final_H"].median()
                ),
            }
        )

    summary = pd.DataFrame(
        summary_rows
    )

    summary.to_csv(
        ROOT / OUTPUT_SUMMARY,
        index=False,
        encoding="utf-8-sig",
    )

    return summary


# ============================================================
# 17. PRINT SUMMARY
# ============================================================

def print_summary(summary):

    print("\n")
    print("=" * 78)
    print("B1 SUMMARY")
    print("=" * 78)

    for _, row in summary.iterrows():

        print(
            f"\n{row['controller']}"
        )

        print(
            "  T terminal MSE: "
            f"{row['T_terminal_MSE_median']:.4f} "
            f"[{row['T_terminal_MSE_Q1']:.4f}; "
            f"{row['T_terminal_MSE_Q3']:.4f}]"
        )

        print(
            "  H terminal MSE: "
            f"{row['H_terminal_MSE_median']:.4f} "
            f"[{row['H_terminal_MSE_Q1']:.4f}; "
            f"{row['H_terminal_MSE_Q3']:.4f}]"
        )

        print(
            "  Success: "
            f"{int(row['success_count'])}/{N_RUNS} "
            f"({row['success_pct']:.1f}%)"
        )

        if not np.isnan(
            row[
                "settling_time_median_min"
            ]
        ):

            print(
                "  Settling time: "
                f"{row['settling_time_median_min']:.2f} "
                f"[{row['settling_time_Q1_min']:.2f}; "
                f"{row['settling_time_Q3_min']:.2f}] min"
            )

        else:

            print(
                "  Settling time: not achieved"
            )

        print(
            "  Heater threshold crossings: "
            f"{row['heater_threshold_crossings_mean']:.1f}"
        )

        print(
            "  Humidifier threshold crossings: "
            f"{row['humidifier_threshold_crossings_mean']:.1f}"
        )

        print(
            "  Bad heat command above T-high: "
            f"{row['stage3_bad_heat_command_pct_mean']:.2f}%"
        )

        print(
            "  Bad humidifier command above H-high: "
            f"{row['stage3_bad_humidifier_command_pct_mean']:.2f}%"
        )


# ============================================================
# 18. EXPERIMENT INFO
# ============================================================

def write_experiment_info(summary):

    lines = [
        "STAGE B1 — PAIRED N=100 BENCHMARK",
        "=" * 78,
        "",
        f"N = {N_RUNS}",
        f"random seed = {RANDOM_SEED}",
        f"cycle = {TOTAL_TIME_MIN:.1f} min",
        "stages = 0–3 / 3–6 / 6–39 min",
        f"control interval = {DT_SEC:.1f} s",
        f"disturbance duration = {DISTURBANCE_DURATION_MIN:.1f} min",
        "disturbance = forced actuator interruption",
        "",
        "Hybrid:",
        f"DU_MAX = {DU_MAX}",
        "fusion = clip(u_MLP + dU_F, 0, 1)",
        "MLP Time feature = absolute cycle time",
        "derivative memory = reset at stage transition",
        "supervisory override = NONE",
        "",
        "Success criterion:",
        "Both T and H must remain inside Stage-3 ranges continuously",
        "until cycle end, with at least 2 min of persistence.",
        "",
        "Switch metric:",
        "Number of crossings of normalized control command through 0.5.",
        "This is not interpreted as physical relay switching count.",
        "",
        "SHA256:",
        f"bakery_control_system.py = {sha256_file(CORE_PATH)}",
        f"mlp_control_model.joblib = {sha256_file(MODEL_PATH)}",
        f"mlp_control_scaler.joblib = {sha256_file(SCALER_PATH)}",
        "",
        "RESULTS:",
    ]

    for _, row in summary.iterrows():

        lines += [
            "",
            f"{row['controller']}:",
            (
                f"  T terminal MSE median = "
                f"{row['T_terminal_MSE_median']:.6f}"
            ),
            (
                f"  H terminal MSE median = "
                f"{row['H_terminal_MSE_median']:.6f}"
            ),
            (
                f"  success = "
                f"{int(row['success_count'])}/{N_RUNS}"
            ),
            (
                f"  heater threshold crossings mean = "
                f"{row['heater_threshold_crossings_mean']:.3f}"
            ),
            (
                f"  humidifier threshold crossings mean = "
                f"{row['humidifier_threshold_crossings_mean']:.3f}"
            ),
        ]

    (ROOT / OUTPUT_INFO).write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


# ============================================================
# 19. MAIN
# ============================================================

if __name__ == "__main__":

    raw, scenarios = (
        run_experiment()
    )

    summary = (
        create_summary(
            raw
        )
    )

    print_summary(
        summary
    )

    write_experiment_info(
        summary
    )

    print("\nSaved files:")
    print(f"- {OUTPUT_SCENARIOS}")
    print(f"- {OUTPUT_RAW}")
    print(f"- {OUTPUT_SUMMARY}")
    print(f"- {OUTPUT_INFO}")

    print(
        "\nB1 benchmark completed successfully."
    )
