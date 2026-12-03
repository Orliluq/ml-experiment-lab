# stage_B3_N100_supervisory.py
# ============================================================
# STAGE B3 — STRUCTURAL CORRECTION + NEW PAIRED N=100 BENCHMARK
#
# Starting point:
#   stage_B1_N100_benchmark.py
#
# Frozen base Hybrid:
#   u_pre = clip(u_MLP + dU_F, 0, 1)
#   DU_MAX = 1.0
#
# Structural correction added AFTER fusion:
#   if T > T_high(stage): final heater command = 0
#   if H > H_high(stage): final humidifier command = 0
#
# This is a deterministic technological constraint layer.
# It is NOT a retuning of MLP, Mamdani, Fuzzy-PD, PI, plant,
# scenarios, disturbance, seed, or metrics.
#
# The benchmark is re-run from scratch because the controller
# architecture has changed.
#
# Required in SAME folder:
#   stage_B1_N100_benchmark.py
#   bakery_control_system.py
#   mlp_control_model.joblib
#   mlp_control_scaler.joblib
#
# Run:
#   python stage_B3_N100_supervisory.py
#
# Outputs:
#   table5_B3_scenarios_N100.csv
#   table5_B3_raw_N100.csv
#   table5_B3_summary_N100.csv
#   table5_B3_experiment_info.txt
# ============================================================

from pathlib import Path
import sys
import hashlib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
B1_PATH = ROOT / "stage_B1_N100_benchmark.py"

if not B1_PATH.exists():
    raise FileNotFoundError(
        "Missing stage_B1_N100_benchmark.py in the same folder."
    )

sys.path.insert(0, str(ROOT))
import stage_B1_N100_benchmark as b1  # noqa: E402


# ============================================================
# 1. FROZEN B3 CONFIGURATION
# ============================================================

OUTPUT_SCENARIOS = "table5_B3_scenarios_N100.csv"
OUTPUT_RAW = "table5_B3_raw_N100.csv"
OUTPUT_SUMMARY = "table5_B3_summary_N100.csv"
OUTPUT_INFO = "table5_B3_experiment_info.txt"

CONTROLLERS = [
    "Fuzzy",
    "MLP-only",
    "Hybrid+Constraint",
    "PI",
]


# ============================================================
# 2. SHA256
# ============================================================

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


# ============================================================
# 3. STRUCTURALLY CORRECTED HYBRID
# ============================================================

class HybridControllerSupervised:
    """
    Frozen MLP-Control + Fuzzy-PD base plus deterministic
    technological constraint layer.

    Base:
        u_pre = clip(u_MLP + dU_F, 0, 1)

    Final:
        if T > T_high(stage): uT = 0
        if H > H_high(stage): uH = 0

    No other logic is changed.
    """

    def __init__(self):
        self.base = b1.HybridController()

    def step(self, T, H, time_min, stage):

        base_result = self.base.step(
            T=T,
            H=H,
            time_min=time_min,
            stage=stage,
        )

        uT_pre = float(base_result["heater"])
        uH_pre = float(base_result["humidifier"])

        T_lo, T_hi = b1.STAGE_RANGES[stage]["T"]
        H_lo, H_hi = b1.STAGE_RANGES[stage]["H"]

        heat_blocked = bool(T > T_hi)
        hum_blocked = bool(H > H_hi)

        uT = 0.0 if heat_blocked else uT_pre
        uH = 0.0 if hum_blocked else uH_pre

        return {
            "heater": float(np.clip(uT, 0.0, 1.0)),
            "humidifier": float(np.clip(uH, 0.0, 1.0)),

            "uT_pre": uT_pre,
            "uH_pre": uH_pre,

            "uT_mlp": float(base_result["uT_mlp"]),
            "uH_mlp": float(base_result["uH_mlp"]),

            "duT": float(base_result["duT"]),
            "duH": float(base_result["duH"]),

            "heat_blocked": int(heat_blocked),
            "hum_blocked": int(hum_blocked),
        }


# ============================================================
# 4. B3 HYBRID SIMULATION
# ============================================================

def simulate_hybrid_b3(
    T0,
    H0,
    disturbance_start=None,
):

    times = np.arange(
        0.0,
        b1.TOTAL_TIME_MIN + 1e-12,
        b1.DT_MIN,
    )

    T = float(T0)
    H = float(H0)

    controller = HybridControllerSupervised()

    T_hist = []
    H_hist = []

    heater_hist = []
    humidifier_hist = []

    pre_heater_hist = []
    pre_hum_hist = []

    heat_blocked_hist = []
    hum_blocked_hist = []

    for time_min in times:

        stage = b1.get_stage(time_min)

        result = controller.step(
            T=T,
            H=H,
            time_min=time_min,
            stage=stage,
        )

        commanded_uT = float(result["heater"])
        commanded_uH = float(result["humidifier"])

        disturbance_active = False

        if disturbance_start is not None:

            disturbance_end = (
                disturbance_start
                + b1.DISTURBANCE_DURATION_MIN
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
            applied_uT = commanded_uT
            applied_uH = commanded_uH

        T_hist.append(T)
        H_hist.append(H)

        heater_hist.append(applied_uT)
        humidifier_hist.append(applied_uH)

        pre_heater_hist.append(result["uT_pre"])
        pre_hum_hist.append(result["uH_pre"])

        heat_blocked_hist.append(result["heat_blocked"])
        hum_blocked_hist.append(result["hum_blocked"])

        T, H = b1.step_plant(
            temperature=T,
            humidity=H,
            heater_on=applied_uT,
            humidifier_on=applied_uH,
            dt=b1.DT_MIN,
        )

    time_arr = np.asarray(times)
    T_arr = np.asarray(T_hist)
    H_arr = np.asarray(H_hist)

    heater_arr = np.asarray(heater_hist)
    humidifier_arr = np.asarray(humidifier_hist)

    pre_heater_arr = np.asarray(pre_heater_hist)
    pre_hum_arr = np.asarray(pre_hum_hist)

    heat_blocked_arr = np.asarray(heat_blocked_hist)
    hum_blocked_arr = np.asarray(hum_blocked_hist)

    # --------------------------------------------------------
    # Stage 3 metrics — identical definitions to B1
    # --------------------------------------------------------

    stage3_mask = (
        time_arr >= b1.STAGE2_END
    )

    T3 = T_arr[stage3_mask]
    H3 = H_arr[stage3_mask]

    T3_lo, T3_hi = b1.STAGE_RANGES[3]["T"]
    H3_lo, H3_hi = b1.STAGE_RANGES[3]["H"]

    T_sp, H_sp = b1.get_setpoints(3)

    peak_T = b1.peak_band_violation(
        T3,
        T3_lo,
        T3_hi,
    )

    peak_H = b1.peak_band_violation(
        H3,
        H3_lo,
        H3_hi,
    )

    mse_T = b1.terminal_mse(
        time_arr,
        T_arr,
        T_sp,
    )

    mse_H = b1.terminal_mse(
        time_arr,
        H_arr,
        H_sp,
    )

    success, settling_time = (
        b1.persistent_band_success(
            time_arr,
            T_arr,
            H_arr,
        )
    )

    switches_heater = (
        b1.threshold_crossing_count(
            heater_arr
        )
    )

    switches_humidifier = (
        b1.threshold_crossing_count(
            humidifier_arr
        )
    )

    heater3 = heater_arr[stage3_mask]
    humid3 = humidifier_arr[stage3_mask]

    bad_heat = (
        (T3 > T3_hi)
        & (heater3 > 1e-9)
    )

    bad_hum = (
        (H3 > H3_hi)
        & (humid3 > 1e-9)
    )

    bad_heat_pct = (
        100.0 * float(np.mean(bad_heat))
        if len(bad_heat)
        else 0.0
    )

    bad_hum_pct = (
        100.0 * float(np.mean(bad_hum))
        if len(bad_hum)
        else 0.0
    )

    # How often the constraint layer intervened in Stage 3
    heat_block_pct = (
        100.0
        * float(
            np.mean(
                heat_blocked_arr[stage3_mask] > 0
            )
        )
    )

    hum_block_pct = (
        100.0
        * float(
            np.mean(
                hum_blocked_arr[stage3_mask] > 0
            )
        )
    )

    # How large the pre-constraint commands were at blocked samples
    blocked_h_mask = (
        hum_blocked_arr[stage3_mask] > 0
    )

    if np.any(blocked_h_mask):
        max_pre_h_when_blocked = float(
            np.max(
                pre_hum_arr[stage3_mask][blocked_h_mask]
            )
        )
    else:
        max_pre_h_when_blocked = 0.0

    return {
        "controller": "Hybrid+Constraint",

        "peak_violation_T": float(peak_T),
        "peak_violation_H": float(peak_H),

        "terminal_mse_T": float(mse_T),
        "terminal_mse_H": float(mse_H),

        "success": int(success),
        "settling_time_min": settling_time,

        "switch_count_heater": int(switches_heater),
        "switch_count_humidifier": int(switches_humidifier),

        "stage3_bad_heat_command_pct": float(
            bad_heat_pct
        ),

        "stage3_bad_humidifier_command_pct": float(
            bad_hum_pct
        ),

        "stage3_heat_constraint_active_pct": float(
            heat_block_pct
        ),

        "stage3_humidity_constraint_active_pct": float(
            hum_block_pct
        ),

        "max_pre_constraint_humidifier_when_blocked": float(
            max_pre_h_when_blocked
        ),

        "final_T": float(T_arr[-1]),
        "final_H": float(H_arr[-1]),
    }


# ============================================================
# 5. UNIFIED SIMULATION ROUTER
# ============================================================

def simulate_controller_b3(
    controller_name,
    T0,
    H0,
    disturbance_start=None,
):

    if controller_name == "Hybrid+Constraint":

        return simulate_hybrid_b3(
            T0=T0,
            H0=H0,
            disturbance_start=disturbance_start,
        )

    # All baselines remain exactly B1.
    b1_name = controller_name

    result = b1.simulate_controller(
        controller_name=b1_name,
        T0=T0,
        H0=H0,
        disturbance_start=disturbance_start,
    )

    # Add B3-only diagnostic fields for column consistency.
    result[
        "stage3_heat_constraint_active_pct"
    ] = 0.0

    result[
        "stage3_humidity_constraint_active_pct"
    ] = 0.0

    result[
        "max_pre_constraint_humidifier_when_blocked"
    ] = 0.0

    return result


# ============================================================
# 6. EXACT SAME PAIRED SCENARIOS
# ============================================================

def load_or_generate_scenarios():

    b1_scenario_path = (
        ROOT / b1.OUTPUT_SCENARIOS
    )

    if b1_scenario_path.exists():

        scenarios = pd.read_csv(
            b1_scenario_path
        )

        source = (
            f"reused exact B1 file: "
            f"{b1_scenario_path.name}"
        )

    else:

        scenarios = (
            b1.generate_scenarios()
        )

        source = (
            "regenerated from frozen B1 "
            "seed=42"
        )

    # Integrity checks
    if len(scenarios) != b1.N_RUNS:
        raise RuntimeError(
            f"Expected {b1.N_RUNS} scenarios, got {len(scenarios)}"
        )

    if scenarios["run_id"].nunique() != b1.N_RUNS:
        raise RuntimeError(
            "Scenario run_id values are not unique."
        )

    return scenarios, source


# ============================================================
# 7. RUN NEW PAIRED N=100
# ============================================================

def run_experiment():

    print("=" * 84)
    print("STAGE B3 — STRUCTURAL CORRECTION + PAIRED N=100")
    print("=" * 84)

    print(f"N:             {b1.N_RUNS}")
    print(f"Seed:          {b1.RANDOM_SEED}")
    print(f"Cycle:         {b1.TOTAL_TIME_MIN:.0f} min")
    print(
        "Stages:        0–3 / 3–6 / 6–39 min"
    )
    print(f"dt:            {b1.DT_SEC:.0f} s")
    print(f"DU_MAX:        {b1.DU_MAX}")
    print(
        "Correction:    deterministic technological constraint layer"
    )
    print(
        "Rule:          T>T_high => heater=0; H>H_high => humidifier=0"
    )

    scenarios, scenario_source = (
        load_or_generate_scenarios()
    )

    print(
        f"Scenarios:     {scenario_source}"
    )

    scenarios.to_csv(
        ROOT / OUTPUT_SCENARIOS,
        index=False,
        encoding="utf-8-sig",
    )

    rows = []

    for controller in CONTROLLERS:

        print(
            f"\nRunning {controller}..."
        )

        for idx, scenario in scenarios.iterrows():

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

            result = simulate_controller_b3(
                controller_name=controller,
                T0=float(scenario["T0"]),
                H0=float(scenario["H0"]),
                disturbance_start=disturbance_start,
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
                        if disturbance_start is not None
                        else np.nan
                    ),
                }
            )

            rows.append(result)

            if (idx + 1) % 25 == 0:
                print(
                    f"  {idx + 1}/{b1.N_RUNS}"
                )

    raw = pd.DataFrame(rows)

    raw.to_csv(
        ROOT / OUTPUT_RAW,
        index=False,
        encoding="utf-8-sig",
    )

    return raw, scenarios, scenario_source


# ============================================================
# 8. SUMMARY
# ============================================================

def median_iqr(series):

    series = pd.Series(
        series
    ).dropna()

    if len(series) == 0:
        return np.nan, np.nan, np.nan

    return (
        float(series.median()),
        float(series.quantile(0.25)),
        float(series.quantile(0.75)),
    )


def create_summary(raw):

    summary_rows = []

    for controller in CONTROLLERS:

        df = raw[
            raw["controller"]
            == controller
        ].copy()

        (
            T_peak_med,
            T_peak_q1,
            T_peak_q3,
        ) = median_iqr(
            df["peak_violation_T"]
        )

        (
            H_peak_med,
            H_peak_q1,
            H_peak_q3,
        ) = median_iqr(
            df["peak_violation_H"]
        )

        (
            T_mse_med,
            T_mse_q1,
            T_mse_q3,
        ) = median_iqr(
            df["terminal_mse_T"]
        )

        (
            H_mse_med,
            H_mse_q1,
            H_mse_q3,
        ) = median_iqr(
            df["terminal_mse_H"]
        )

        success_count = int(
            df["success"].sum()
        )

        success_pct = (
            100.0
            * success_count
            / len(df)
        )

        (
            settle_med,
            settle_q1,
            settle_q3,
        ) = median_iqr(
            df.loc[
                df["success"] == 1,
                "settling_time_min",
            ]
        )

        summary_rows.append(
            {
                "controller": controller,

                "T_peak_violation_median":
                    T_peak_med,
                "T_peak_violation_Q1":
                    T_peak_q1,
                "T_peak_violation_Q3":
                    T_peak_q3,

                "H_peak_violation_median":
                    H_peak_med,
                "H_peak_violation_Q1":
                    H_peak_q1,
                "H_peak_violation_Q3":
                    H_peak_q3,

                "T_terminal_MSE_median":
                    T_mse_med,
                "T_terminal_MSE_Q1":
                    T_mse_q1,
                "T_terminal_MSE_Q3":
                    T_mse_q3,

                "H_terminal_MSE_median":
                    H_mse_med,
                "H_terminal_MSE_Q1":
                    H_mse_q1,
                "H_terminal_MSE_Q3":
                    H_mse_q3,

                "success_count":
                    success_count,
                "success_pct":
                    success_pct,

                "settling_time_median_min":
                    settle_med,
                "settling_time_Q1_min":
                    settle_q1,
                "settling_time_Q3_min":
                    settle_q3,

                "heater_threshold_crossings_mean":
                    float(
                        df[
                            "switch_count_heater"
                        ].mean()
                    ),

                "humidifier_threshold_crossings_mean":
                    float(
                        df[
                            "switch_count_humidifier"
                        ].mean()
                    ),

                "stage3_bad_heat_command_pct_mean":
                    float(
                        df[
                            "stage3_bad_heat_command_pct"
                        ].mean()
                    ),

                "stage3_bad_humidifier_command_pct_mean":
                    float(
                        df[
                            "stage3_bad_humidifier_command_pct"
                        ].mean()
                    ),

                "stage3_heat_constraint_active_pct_mean":
                    float(
                        df[
                            "stage3_heat_constraint_active_pct"
                        ].mean()
                    ),

                "stage3_humidity_constraint_active_pct_mean":
                    float(
                        df[
                            "stage3_humidity_constraint_active_pct"
                        ].mean()
                    ),

                "max_pre_constraint_humidifier_when_blocked":
                    float(
                        df[
                            "max_pre_constraint_humidifier_when_blocked"
                        ].max()
                    ),

                "final_T_median":
                    float(
                        df["final_T"].median()
                    ),

                "final_H_median":
                    float(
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
# 9. PRINT
# ============================================================

def print_summary(summary):

    print("\n")
    print("=" * 84)
    print("B3 SUMMARY")
    print("=" * 84)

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
            f"{int(row['success_count'])}/{b1.N_RUNS} "
            f"({row['success_pct']:.1f}%)"
        )

        if np.isnan(
            row[
                "settling_time_median_min"
            ]
        ):
            print(
                "  Settling time: not achieved"
            )
        else:
            print(
                "  Settling time: "
                f"{row['settling_time_median_min']:.2f} "
                f"[{row['settling_time_Q1_min']:.2f}; "
                f"{row['settling_time_Q3_min']:.2f}] min"
            )

        print(
            "  Heater threshold crossings: "
            f"{row['heater_threshold_crossings_mean']:.2f}"
        )

        print(
            "  Humidifier threshold crossings: "
            f"{row['humidifier_threshold_crossings_mean']:.2f}"
        )

        print(
            "  Bad heat command above T-high: "
            f"{row['stage3_bad_heat_command_pct_mean']:.4f}%"
        )

        print(
            "  Bad humidifier command above H-high: "
            f"{row['stage3_bad_humidifier_command_pct_mean']:.4f}%"
        )

        if row["controller"] == "Hybrid+Constraint":

            print(
                "  Heat constraint active: "
                f"{row['stage3_heat_constraint_active_pct_mean']:.4f}%"
            )

            print(
                "  Humidity constraint active: "
                f"{row['stage3_humidity_constraint_active_pct_mean']:.4f}%"
            )

            print(
                "  Max pre-constraint humidifier command "
                "when blocked: "
                f"{row['max_pre_constraint_humidifier_when_blocked']:.6f}"
            )


# ============================================================
# 10. REPORT
# ============================================================

def write_report(
    summary,
    scenario_source,
):

    hybrid = summary[
        summary["controller"]
        == "Hybrid+Constraint"
    ].iloc[0]

    lines = [
        "STAGE B3 — STRUCTURAL CORRECTION + PAIRED N=100",
        "=" * 84,
        "",
        f"N = {b1.N_RUNS}",
        f"seed = {b1.RANDOM_SEED}",
        f"cycle = {b1.TOTAL_TIME_MIN:.1f} min",
        f"dt = {b1.DT_SEC:.1f} s",
        f"DU_MAX = {b1.DU_MAX}",
        f"scenario source = {scenario_source}",
        "",
        "STRUCTURAL CORRECTION:",
        "Base Hybrid: clip(u_MLP + dU_F, 0, 1)",
        "Constraint layer:",
        "  T > T_high(stage) => heater = 0",
        "  H > H_high(stage) => humidifier = 0",
        "",
        "No changes were made to:",
        "  MLP model/scaler",
        "  27-rule Mamdani baseline",
        "  Fuzzy-PD rule table",
        "  PI parameters",
        "  plant model",
        "  paired scenarios",
        "  disturbance model",
        "  seed",
        "  success criterion",
        "  terminal MSE definition",
        "  threshold-crossing definition",
        "",
        "HYBRID+CONSTRAINT RESULT:",
        (
            f"success = "
            f"{int(hybrid['success_count'])}/{b1.N_RUNS}"
        ),
        (
            f"T terminal MSE median = "
            f"{hybrid['T_terminal_MSE_median']:.6f}"
        ),
        (
            f"H terminal MSE median = "
            f"{hybrid['H_terminal_MSE_median']:.6f}"
        ),
        (
            f"bad heat command above T-high = "
            f"{hybrid['stage3_bad_heat_command_pct_mean']:.6f}%"
        ),
        (
            f"bad humidifier command above H-high = "
            f"{hybrid['stage3_bad_humidifier_command_pct_mean']:.6f}%"
        ),
        (
            f"humidity constraint active = "
            f"{hybrid['stage3_humidity_constraint_active_pct_mean']:.6f}%"
        ),
        "",
        "REPRODUCIBILITY:",
        f"B1 script SHA256 = {sha256_file(B1_PATH)}",
        f"core SHA256 = {sha256_file(b1.CORE_PATH)}",
        f"model SHA256 = {sha256_file(b1.MODEL_PATH)}",
        f"scaler SHA256 = {sha256_file(b1.SCALER_PATH)}",
        "",
        "DECISION RULE:",
        "The corrected Hybrid can be frozen for publication only if:",
        "  1) joint success remains acceptable in the new N=100 run;",
        "  2) bad heat command above T-high = 0%;",
        "  3) bad humidifier command above H-high = 0%;",
        "  4) no new methodological inconsistency is introduced.",
    ]

    (ROOT / OUTPUT_INFO).write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


# ============================================================
# 11. MAIN
# ============================================================

if __name__ == "__main__":

    raw, scenarios, scenario_source = (
        run_experiment()
    )

    summary = create_summary(
        raw
    )

    print_summary(
        summary
    )

    write_report(
        summary,
        scenario_source,
    )

    print("\nSaved files:")
    print(f"- {OUTPUT_SCENARIOS}")
    print(f"- {OUTPUT_RAW}")
    print(f"- {OUTPUT_SUMMARY}")
    print(f"- {OUTPUT_INFO}")

    print(
        "\nB3 benchmark completed successfully."
    )
