# BAKE_PRO_FINAL_ONE_VERSION.py
# ============================================================
# BAKE-PRO — SINGLE FINAL APPLICATION
#
# This is the only UI version that should be used for:
#   1) Digital Twin single-cycle verification;
#   2) automatic 4-controller comparison;
#   3) exact B3 N=100 benchmark launch;
#   4) fuzzy-rule / membership-function inspection;
#   5) reviewer-compliance audit.
#
# IMPORTANT SCIENTIFIC FREEZE
# ---------------------------
# Cycle:                 39 min
# Stages:                0–3 / 3–6 / 6–39 min
# Control interval:      5 s
# MLP:                   4–32–16–2
# MLP feature order:     [Stage, ABSOLUTE cycle Time, T, H]
# Fuzzy-PD:              N/Z/P, 3×3 = 9 rules
# DU_MAX:                1.0
# Hybrid law:
#       u_pre = clip(u_MLP + delta_u_F, 0, 1)
# Supervisory layer:
#       if T > T_high(stage): Heater = 0
#       if H > H_high(stage): Humidifier = 0
# Stage transition:
#       derivative memory reset to current error
# Baseline comparator:   PI (NOT PID)
#
# Base Table 5/B3 plant has NO explicit fan / exhaust / damper
# state. tau_cool is an effective aggregate heat-loss parameter.
#
# REQUIRED IN THE SAME FOLDER
# ---------------------------
#   bakery_control_system.py
#   stage_B1_N100_benchmark.py
#   stage_B3_N100_supervisory.py
#   mlp_control_model.joblib
#   mlp_control_scaler.joblib
#
# RUN
# ---
#   python -m streamlit run BAKE_PRO_FINAL_ONE_VERSION.py --server.port 8503
# ============================================================

from __future__ import annotations

from datetime import date
from html import escape
from pathlib import Path
import hashlib
import subprocess
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from simulation_recommendations import build_simulation_recommendations

st.set_page_config(
    page_title="BAKE-PRO — Gemelo digital final",
    page_icon=":material/bakery_dining:",
    layout="wide",
)

ROOT = Path(__file__).resolve().parent
PACKAGE_MODELS_DIR = ROOT.parent / "models"

APP_BUILD = "BAKE-PRO · VERSIÓN CIENTÍFICA B3 / 2026-09-14"
APP_FILE = Path(__file__).name

CORE_PATH = ROOT / "bakery_control_system.py"
B1_PATH = ROOT / "stage_B1_N100_benchmark.py"
B3_PATH = ROOT / "stage_B3_N100_supervisory.py"
MODEL_PATH = ROOT / "mlp_control_model.joblib"
SCALER_PATH = ROOT / "mlp_control_scaler.joblib"
if not MODEL_PATH.is_file():
    MODEL_PATH = PACKAGE_MODELS_DIR / MODEL_PATH.name
if not SCALER_PATH.is_file():
    SCALER_PATH = PACKAGE_MODELS_DIR / SCALER_PATH.name

REQUIRED = [
    CORE_PATH,
    B1_PATH,
    B3_PATH,
    MODEL_PATH,
    SCALER_PATH,
]


# ============================================================
# 1. STYLE / COLOR CONVENTION
# ============================================================

TEMP_RED = "#d62728"
TEMP_LIGHT = "#ff9896"
TEMP_DARK = "#8b0000"

HUM_BLUE = "#1f77b4"
HUM_LIGHT = "#9ecae1"
HUM_DARK = "#08306b"

NEUTRAL = "#7f7f7f"

st.markdown(
    """
    <style>
    .block-container {padding: 1rem clamp(1rem, 3vw, 2.5rem) 2rem;}
    div.stButton > button {width:100%; font-weight:700;}
    [data-testid="stMetricValue"] {font-size:1.45rem;}
    .sim-guidance {
        --guidance-accent: #65e2ca;
        position: relative;
        isolation: isolate;
        overflow: hidden;
        margin: 1.8rem 0 1rem;
        padding: 1.35rem;
        border: 1px solid rgba(101, 226, 202, .32);
        border-radius: 22px;
        background: linear-gradient(125deg, #142d3d, #17243b 58%, #202c47);
        box-shadow: 0 18px 48px rgba(0, 0, 0, .2);
        animation: guidance-enter .55s cubic-bezier(.2, .8, .2, 1) both;
    }
    .sim-guidance[data-tone="explore"] {
        --guidance-accent: #ffc66d;
        border-color: rgba(255, 198, 109, .34);
    }
    .sim-guidance::before {
        content: "";
        position: absolute;
        z-index: -1;
        inset: -70% -35%;
        background: linear-gradient(110deg, transparent 40%, rgba(255,255,255,.09) 50%, transparent 60%);
        transform: translateX(-45%);
        animation: guidance-shimmer 8s ease-in-out infinite;
        pointer-events: none;
    }
    .sim-guidance-head {
        display: flex;
        align-items: flex-start;
        justify-content: space-between;
        gap: 1rem;
    }
    .sim-guidance-kicker {
        margin: 0 0 .35rem;
        color: var(--guidance-accent);
        font-size: .68rem;
        font-weight: 850;
        letter-spacing: .14em;
        text-transform: uppercase;
    }
    .sim-guidance-title {
        margin: 0;
        color: #f2f8fc;
        font-size: 1.3rem;
        font-weight: 800;
        letter-spacing: -.025em;
    }
    .sim-guidance-summary {
        margin: .45rem 0 0;
        color: #c1d0dd;
        line-height: 1.55;
    }
    .sim-guidance-orbit {
        display: grid;
        flex: 0 0 3.2rem;
        width: 3.2rem;
        height: 3.2rem;
        place-items: center;
        border: 1px solid color-mix(in srgb, var(--guidance-accent) 48%, transparent);
        border-radius: 50%;
        background: color-mix(in srgb, var(--guidance-accent) 12%, transparent);
        font-size: 1.45rem;
        animation: guidance-float 3s ease-in-out infinite;
    }
    .sim-guidance-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(205px, 1fr));
        gap: .75rem;
        margin-top: 1.15rem;
    }
    .sim-tip {
        min-height: 7rem;
        padding: .9rem;
        border: 1px solid rgba(174, 197, 216, .16);
        border-radius: 15px;
        background: rgba(255,255,255,.045);
        animation: guidance-enter .45s ease both;
        animation-delay: var(--tip-delay, 0ms);
        transition: transform .18s ease, border-color .18s ease, background .18s ease;
    }
    .sim-tip:hover {
        transform: translateY(-4px);
        border-color: color-mix(in srgb, var(--guidance-accent) 55%, transparent);
        background: rgba(255,255,255,.075);
    }
    .sim-tip-heading {
        display: flex;
        align-items: center;
        gap: .55rem;
        margin-bottom: .45rem;
        color: #edf5fb;
        font-size: .9rem;
        font-weight: 760;
    }
    .sim-tip-icon {width:1.15rem; height:1.15rem; flex:none;}
    .sim-guidance-orbit-icon {width:1.55rem; height:1.55rem;}
    .sim-tip-body {
        margin: 0;
        color: #b6c6d4;
        font-size: .82rem;
        line-height: 1.5;
    }
    .sim-guidance-note {
        margin: 1rem 0 0;
        color: #9db1c1;
        font-size: .73rem;
        line-height: 1.5;
    }
    .app-footer {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        gap: .5rem 1rem;
        margin-top: 2.5rem;
        padding: 1rem 0 .25rem;
        border-top: 1px solid rgba(174, 197, 216, .2);
        color: #9db1c1;
        font-size: .8rem;
    }
    @keyframes guidance-enter {
        from {opacity: 0; transform: translateY(14px);}
        to {opacity: 1; transform: translateY(0);}
    }
    @keyframes guidance-shimmer {
        0%, 65%, 100% {transform: translateX(-45%);}
        82% {transform: translateX(45%);}
    }
    @keyframes guidance-float {
        0%, 100% {transform: translateY(0) rotate(-5deg);}
        50% {transform: translateY(-5px) rotate(5deg);}
    }
    @media (prefers-reduced-motion: reduce) {
        .sim-guidance, .sim-guidance::before, .sim-guidance-orbit, .sim-tip {
            animation: none !important;
            transition: none !important;
        }
    }
    @media (max-width: 700px) {
        .block-container {padding: .75rem .85rem 1.5rem;}
        .sim-guidance {padding: 1rem; border-radius: 16px;}
        .sim-guidance-head {gap: .65rem;}
        .sim-guidance-title {font-size: 1.1rem;}
        .sim-guidance-grid {grid-template-columns: minmax(0, 1fr);}
        .sim-tip {min-height: 0;}
        .app-footer {flex-direction: column; align-items: center; text-align: center;}
        [data-testid="stDataFrame"] {max-width: 100%; overflow-x: auto;}
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 2. FILE / MODEL LOADING
# ============================================================

def sha12(path: Path) -> str:
    if not path.exists():
        return "—"
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


missing = [p.name for p in REQUIRED if not p.exists()]

IMPORT_OK = False
IMPORT_ERROR = ""

if not missing:
    try:
        sys.path.insert(0, str(ROOT))
        import bakery_control_system as core
        import stage_B1_N100_benchmark as b1
        import stage_B3_N100_supervisory as b3

        # Hard scientific freeze checks.
        if not abs(float(b1.TOTAL_TIME_MIN) - 39.0) < 1e-12:
            raise RuntimeError("Cycle must be 39 min")
        if not abs(float(b1.DU_MAX) - 1.0) < 1e-12:
            raise RuntimeError("DU_MAX must be 1.0")
        if not abs(float(b1.DT_SEC) - 5.0) < 1e-12:
            raise RuntimeError("Control interval must be 5 s")
        if not hasattr(b3, "HybridControllerSupervised"):
            raise RuntimeError("Final Hybrid+Constraint class missing")

        IMPORT_OK = True
    except Exception as exc:
        IMPORT_ERROR = repr(exc)


# ============================================================
# 3. FIXED LABELS / HELPERS
# ============================================================

CONTROLLERS = [
    "27-rule Mamdani",
    "MLP-only",
    "Hybrid+Constraint (FINAL B3)",
    "PI baseline",
]

CONTROLLER_LABELS = {
    "27-rule Mamdani": "Mamdani (27 reglas)",
    "MLP-only": "Solo MLP",
    "Hybrid+Constraint (FINAL B3)": "Híbrido con restricciones (B3 final)",
    "PI baseline": "Referencia PI",
}

CONTROLLER_TO_ENGINE = {
    "27-rule Mamdani": "Fuzzy",
    "MLP-only": "MLP-only",
    "Hybrid+Constraint (FINAL B3)": "Hybrid+Constraint",
    "PI baseline": "PI",
}

STAGE_NAMES = {
    1: "Humidificación",
    2: "Tostado",
    3: "Horneado",
}

ACCURACY = {
    "Heater": 98.73,
    "Humidifier": 99.10,
    "Joint": 98.01,
}


def stage_name(stage: int) -> str:
    return STAGE_NAMES[int(stage)]


def exact_times():
    return np.arange(
        0.0,
        b1.TOTAL_TIME_MIN + 1e-12,
        b1.DT_MIN,
    )


def target_for_stage(stage: int):
    return b1.get_setpoints(stage)


def is_disturbance_active(t: float, disturbance_start):
    if disturbance_start is None:
        return False
    return (
        float(disturbance_start)
        <= t
        < float(disturbance_start) + b1.DISTURBANCE_DURATION_MIN
    )


# ============================================================
# 4. SINGLE EXACT SIMULATION ENGINE
# ============================================================

def simulate_exact(
    controller_label: str,
    T0: float,
    H0: float,
    disturbance_start=None,
):
    """
    ONE simulation path used everywhere in this application.

    It calls the exact frozen B1/B3 controller implementations and
    the exact frozen B1 plant. Therefore the UI does not carry a
    second, divergent controller implementation.
    """
    if not IMPORT_OK:
        raise RuntimeError(IMPORT_ERROR or "Required scientific modules are unavailable.")

    engine_name = CONTROLLER_TO_ENGINE[controller_label]

    times = exact_times()
    T = float(T0)
    H = float(H0)

    pi = b1.PIController() if engine_name == "PI" else None
    hybrid = (
        b3.HybridControllerSupervised()
        if engine_name == "Hybrid+Constraint"
        else None
    )

    rows = []

    for t in times:
        stage = b1.get_stage(t)
        T_sp, H_sp = b1.get_setpoints(stage)
        T_lo, T_hi = b1.STAGE_RANGES[stage]["T"]
        H_lo, H_hi = b1.STAGE_RANGES[stage]["H"]

        # defaults for diagnostics
        uT_mlp = np.nan
        uH_mlp = np.nan
        duT = np.nan
        duH = np.nan
        uT_pre = np.nan
        uH_pre = np.nan
        heat_blocked = 0
        hum_blocked = 0

        if engine_name == "Fuzzy":
            commanded_uT, commanded_uH = b1.fuzzy_action(T, H, stage)

        elif engine_name == "MLP-only":
            commanded_uT, commanded_uH = b1.mlp_action(
                T=T,
                H=H,
                time_min=t,       # ABSOLUTE cycle time
                stage=stage,
            )
            uT_mlp = commanded_uT
            uH_mlp = commanded_uH

        elif engine_name == "PI":
            commanded_uT, commanded_uH = pi.step(
                T=T,
                H=H,
                stage=stage,
            )

        elif engine_name == "Hybrid+Constraint":
            r = hybrid.step(
                T=T,
                H=H,
                time_min=t,       # ABSOLUTE cycle time
                stage=stage,
            )
            commanded_uT = r["heater"]
            commanded_uH = r["humidifier"]

            uT_mlp = r["uT_mlp"]
            uH_mlp = r["uH_mlp"]
            duT = r["duT"]
            duH = r["duH"]
            uT_pre = r["uT_pre"]
            uH_pre = r["uH_pre"]
            heat_blocked = r["heat_blocked"]
            hum_blocked = r["hum_blocked"]

        else:
            raise ValueError(engine_name)

        disturbance = is_disturbance_active(t, disturbance_start)

        if disturbance:
            applied_uT = 0.0
            applied_uH = 0.0
        else:
            applied_uT = float(commanded_uT)
            applied_uH = float(commanded_uH)

        rows.append(
            {
                "Time_min": float(t),
                "Stage": int(stage),
                "Stage_name": stage_name(stage),
                "T_C": float(T),
                "H_pct": float(H),
                "Target_T": float(T_sp),
                "Target_H": float(H_sp),
                "T_low": float(T_lo),
                "T_high": float(T_hi),
                "H_low": float(H_lo),
                "H_high": float(H_hi),
                "Heater": applied_uT,
                "Humidifier": applied_uH,
                "uT_mlp": uT_mlp,
                "uH_mlp": uH_mlp,
                "duT": duT,
                "duH": duH,
                "uT_pre": uT_pre,
                "uH_pre": uH_pre,
                "Heat_constraint": int(heat_blocked),
                "Humidity_constraint": int(hum_blocked),
                "Disturbance": int(disturbance),
            }
        )

        T, H = b1.step_plant(
            temperature=T,
            humidity=H,
            heater_on=applied_uT,
            humidifier_on=applied_uH,
            dt=b1.DT_MIN,
        )

    return pd.DataFrame(rows)


# ============================================================
# 5. METRICS — EXACT B1 DEFINITIONS
# ============================================================

def metrics_exact(df: pd.DataFrame) -> dict:
    time_arr = df["Time_min"].to_numpy(float)
    T_arr = df["T_C"].to_numpy(float)
    H_arr = df["H_pct"].to_numpy(float)
    heater = df["Heater"].to_numpy(float)
    humid = df["Humidifier"].to_numpy(float)

    mask3 = time_arr >= b1.STAGE2_END
    T3 = T_arr[mask3]
    H3 = H_arr[mask3]

    T_lo, T_hi = b1.STAGE_RANGES[3]["T"]
    H_lo, H_hi = b1.STAGE_RANGES[3]["H"]
    T_sp, H_sp = b1.get_setpoints(3)

    success, settling = b1.persistent_band_success(
        time_arr,
        T_arr,
        H_arr,
    )

    bad_heat = (
        (T3 > T_hi)
        & (heater[mask3] > 1e-9)
    )
    bad_hum = (
        (H3 > H_hi)
        & (humid[mask3] > 1e-9)
    )

    result = {
        "Final T, °C": float(T_arr[-1]),
        "Final H, %RH": float(H_arr[-1]),
        "Peak violation T": b1.peak_band_violation(T3, T_lo, T_hi),
        "Peak violation H": b1.peak_band_violation(H3, H_lo, H_hi),
        "T terminal MSE": b1.terminal_mse(time_arr, T_arr, T_sp),
        "H terminal MSE": b1.terminal_mse(time_arr, H_arr, H_sp),
        "Successful run": "Yes" if success else "No",
        "Settling time, min": float(settling) if np.isfinite(settling) else np.nan,
        "Heater threshold crossings": b1.threshold_crossing_count(heater),
        "Humidifier threshold crossings": b1.threshold_crossing_count(humid),
        "Bad heat command, %": 100.0 * float(np.mean(bad_heat)) if len(bad_heat) else 0.0,
        "Bad humidity command, %": 100.0 * float(np.mean(bad_hum)) if len(bad_hum) else 0.0,
    }

    if "Heat_constraint" in df.columns:
        result["Heat constraint active, Stage 3, %"] = (
            100.0 * float(df.loc[mask3, "Heat_constraint"].mean())
        )
        result["Humidity constraint active, Stage 3, %"] = (
            100.0 * float(df.loc[mask3, "Humidity_constraint"].mean())
        )

    return result


# ============================================================
# 6. PLOTS
# ============================================================

def add_stage_lines(ax):
    ax.axvline(3.0, color=NEUTRAL, linestyle=":", linewidth=1)
    ax.axvline(6.0, color=NEUTRAL, linestyle=":", linewidth=1)


def plot_single_temperature(df, inspection_min=None):
    fig, ax = plt.subplots(figsize=(10, 4.0))
    ax.plot(df["Time_min"], df["T_C"], color=TEMP_RED, lw=1.8, label="Temperatura")
    ax.plot(df["Time_min"], df["Target_T"], color=TEMP_LIGHT, ls="--", lw=1.4, label="Objetivo")
    ax.fill_between(
        df["Time_min"],
        df["T_low"],
        df["T_high"],
        color=TEMP_RED,
        alpha=0.10,
        label="Banda simulada",
    )
    add_stage_lines(ax)
    if inspection_min is not None:
        ax.axvline(
            inspection_min,
            color=NEUTRAL,
            ls="--",
            lw=1.1,
            label=f"Inspección: {inspection_min} min",
        )
    ax.set_xlim(0, 39)
    ax.set_xlabel("Tiempo (min)")
    ax.set_ylabel("Temperatura (°C)")
    ax.set_title("Canal de temperatura")
    ax.grid(alpha=0.2)
    ax.legend(ncol=2)
    fig.tight_layout()
    return fig


def plot_single_humidity(df, inspection_min=None):
    fig, ax = plt.subplots(figsize=(10, 4.0))
    ax.plot(df["Time_min"], df["H_pct"], color=HUM_BLUE, lw=1.8, label="Humedad")
    ax.plot(df["Time_min"], df["Target_H"], color=HUM_LIGHT, ls="--", lw=1.4, label="Objetivo")
    ax.fill_between(
        df["Time_min"],
        df["H_low"],
        df["H_high"],
        color=HUM_BLUE,
        alpha=0.10,
        label="Banda simulada",
    )
    add_stage_lines(ax)
    if inspection_min is not None:
        ax.axvline(
            inspection_min,
            color=NEUTRAL,
            ls="--",
            lw=1.1,
            label=f"Inspección: {inspection_min} min",
        )
    ax.set_xlim(0, 39)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Tiempo (min)")
    ax.set_ylabel("Humedad relativa (%HR)")
    ax.set_title("Canal de humedad")
    ax.grid(alpha=0.2)
    ax.legend(ncol=2)
    fig.tight_layout()
    return fig


def plot_control(df):
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.plot(df["Time_min"], df["Heater"], color=TEMP_RED, lw=1.3, label="Calentador")
    ax.plot(df["Time_min"], df["Humidifier"], color=HUM_BLUE, lw=1.3, label="Humidificador")
    ax.axhline(0.5, color=NEUTRAL, ls=":", lw=1, label="Umbral 0,5")
    add_stage_lines(ax)
    ax.set_xlim(0, 39)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("Tiempo (min)")
    ax.set_ylabel("Comando normalizado")
    ax.set_title("Acciones finales de control")
    ax.grid(alpha=0.2)
    ax.legend(ncol=3)
    fig.tight_layout()
    return fig


def plot_hybrid_internals(df):
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(df["Time_min"], df["uT_mlp"], color=TEMP_LIGHT, label="Base MLP del calentador")
    ax.plot(df["Time_min"], df["duT"], color=TEMP_DARK, label="Δu Fuzzy-PD del calentador")
    ax.plot(df["Time_min"], df["uT_pre"], color="#e6550d", label="Calentador antes de restricciones")
    ax.plot(df["Time_min"], df["Heater"], color=TEMP_RED, lw=1.6, label="Calentador final")
    add_stage_lines(ax)
    ax.set_xlim(0, 39)
    ax.set_xlabel("Tiempo (min)")
    ax.set_ylabel("Control del canal de temperatura")
    ax.set_title("Descomposición híbrida — temperatura / calentador")
    ax.grid(alpha=0.2)
    ax.legend(ncol=2)
    fig.tight_layout()
    return fig


def plot_hybrid_internals_h(df):
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(df["Time_min"], df["uH_mlp"], color=HUM_LIGHT, label="Base MLP del humidificador")
    ax.plot(df["Time_min"], df["duH"], color=HUM_DARK, label="Δu Fuzzy-PD de humedad")
    ax.plot(df["Time_min"], df["uH_pre"], color="#4292c6", label="Humidificador antes de restricciones")
    ax.plot(df["Time_min"], df["Humidifier"], color=HUM_BLUE, lw=1.6, label="Humidificador final")
    add_stage_lines(ax)
    ax.set_xlim(0, 39)
    ax.set_xlabel("Tiempo (min)")
    ax.set_ylabel("Control del canal de humedad")
    ax.set_title("Descomposición híbrida — humedad / humidificador")
    ax.grid(alpha=0.2)
    ax.legend(ncol=2)
    fig.tight_layout()
    return fig


def plot_comparison(results: dict[str, pd.DataFrame], variable: str):
    fig, ax = plt.subplots(figsize=(10, 4.1))

    if variable == "T":
        styles = {
            "27-rule Mamdani": (TEMP_DARK, "-"),
            "MLP-only": ("#fb6a4a", "--"),
            "Hybrid+Constraint (FINAL B3)": (TEMP_RED, "-"),
            "PI baseline": ("#a50f15", ":"),
        }
        col = "T_C"
        target = "Target_T"
        ylabel = "Temperatura (°C)"
        target_color = TEMP_LIGHT
        title = "Comparación automática de controladores — temperatura"
    else:
        styles = {
            "27-rule Mamdani": (HUM_DARK, "-"),
            "MLP-only": ("#6baed6", "--"),
            "Hybrid+Constraint (FINAL B3)": (HUM_BLUE, "-"),
            "PI baseline": ("#2171b5", ":"),
        }
        col = "H_pct"
        target = "Target_H"
        ylabel = "Humedad relativa (%HR)"
        target_color = HUM_LIGHT
        title = "Comparación automática de controladores — humedad"

    for name, df in results.items():
        color, ls = styles[name]
        ax.plot(
            df["Time_min"],
            df[col],
            color=color,
            linestyle=ls,
            lw=1.5,
            label=CONTROLLER_LABELS[name],
        )

    ref = next(iter(results.values()))
    ax.plot(
        ref["Time_min"],
        ref[target],
        color=target_color,
        ls="--",
        lw=1.3,
        label=f"Objetivo de {'temperatura' if variable == 'T' else 'humedad'}",
    )

    add_stage_lines(ax)
    ax.set_xlim(0, 39)
    if variable == "H":
        ax.set_ylim(0, 100)
    ax.set_xlabel("Tiempo (min)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


ICON_PATHS = {
    "air": "M4 13h2a2 2 0 1 0-2-2H2a4 4 0 1 1 4 4H4v-2zm7 5h7a2 2 0 1 0-2-2h-2a4 4 0 1 1 4 4h-7v-2zm-2-9h9a2 2 0 1 0-2-2h-2a4 4 0 1 1 4 4H9V9z",
    "auto_awesome": "M19 3l.87 2.13L22 6l-2.13.87L19 9l-.87-2.13L16 6l2.13-.87L19 3zM12 7l1.5 3.5L17 12l-3.5 1.5L12 17l-1.5-3.5L7 12l3.5-1.5L12 7zM5 16l.87 2.13L8 19l-2.13.87L5 22l-.87-2.13L2 19l2.13-.87L5 16z",
    "device_thermostat": "M15 13V5a3 3 0 0 0-6 0v8a5 5 0 1 0 6 0zm-3-9a1 1 0 0 1 1 1v9.1l.5.29a3 3 0 1 1-3 0l.5-.29V5a1 1 0 0 1 1-1z",
    "explore": "M12 2a10 10 0 1 0 0 20 10 10 0 0 0 0-20zm4.4 14.4L8 16l-.4-8.4L16 8l.4 8.4z",
    "extension": "M20 11h-2V7a2 2 0 0 0-2-2h-4V3a2 2 0 1 0-4 0v2H4a2 2 0 0 0-2 2v4h2a2 2 0 1 1 0 4H2v4a2 2 0 0 0 2 2h4v-2a2 2 0 1 1 4 0v2h4a2 2 0 0 0 2-2v-4h2a2 2 0 1 0 0-4z",
    "monitoring": "M3 3h2v16h16v2H3V3zm4 15-1.41-1.41 4.5-4.5 3 3L19.59 10 21 11.41l-6.5 6.5-3-3L7 19z",
    "science": "M9 3v2h1v5.59l-5.7 8.16A2 2 0 0 0 6 22h12a2 2 0 0 0 1.7-3.25L14 10.59V5h1V3H9zm3 8.63L16.1 18H7.9l4.1-6.37z",
    "search": "M15.5 14h-.79l-.28-.27A6.47 6.47 0 1 0 14 15.5l.27.28v.79l5 4.99L20.49 19l-4.99-5zm-6 0A4.5 4.5 0 1 1 9.5 5a4.5 4.5 0 0 1 0 9z",
    "shield": "M12 1 3 5v6c0 5.55 3.84 10.74 9 12 5.16-1.26 9-6.45 9-12V5l-9-4zm-1 16-4-4 1.41-1.41L11 14.17l5.59-5.58L18 10l-7 7z",
    "tune": "M3 17h6v-2H3v2zm0-5h10v-2H3v2zm0-7v2h18V5H3zm12 14h6v-2h-6v2zm-2-9h8V8h-8v2zm2 3h-2v2h-4v2h4v2h2v-2h4v-2h-4v-2z",
    "water_drop": "M12 2.69 5.5 9.5A9.2 9.2 0 0 0 3 15.5a9 9 0 0 0 18 0 9.2 9.2 0 0 0-2.5-6L12 2.69z",
}


def svg_icon(icon_name: str, class_name: str) -> str:
    path = ICON_PATHS[icon_name]
    return (
        f'<svg class="{class_name}" viewBox="0 0 24 24" '
        'xmlns="http://www.w3.org/2000/svg" aria-hidden="true" focusable="false">'
        f'<path fill="currentColor" d="{path}"></path>'
        "</svg>"
    )


def render_simulation_guidance(metrics: dict) -> None:
    guidance = build_simulation_recommendations(metrics)
    tips_html = "".join(
        (
            f'<article class="sim-tip" style="--tip-delay:{index * 75}ms">'
            '<div class="sim-tip-heading">'
            f'{svg_icon(tip["icon"], "sim-tip-icon")}'
            f'<span>{escape(tip["title"])}</span>'
            "</div>"
            f'<p class="sim-tip-body">{escape(tip["body"])}</p>'
            "</article>"
        )
        for index, tip in enumerate(guidance["tips"])
    )
    tone_icon = {"success": "auto_awesome", "explore": "extension"}[
        guidance["tone"]
    ]

    st.markdown(
        (
            f'<section class="sim-guidance" data-tone="{guidance["tone"]}" aria-live="polite">'
            '<div class="sim-guidance-head"><div>'
            '<p class="sim-guidance-kicker">RESUMEN · RECOMENDACIONES DEL SIMULADOR</p>'
            f'<h3 class="sim-guidance-title">{escape(guidance["title"])}</h3>'
            f'<p class="sim-guidance-summary">{escape(guidance["summary"])}</p>'
            "</div>"
            '<div class="sim-guidance-orbit" aria-hidden="true">'
            f'{svg_icon(tone_icon, "sim-guidance-orbit-icon")}</div></div>'
            f'<div class="sim-guidance-grid">{tips_html}</div>'
            '<p class="sim-guidance-note">Ideas para explorar este experimento sintético; '
            "no son instrucciones para operar un horno real.</p>"
            "</section>"
        ),
        unsafe_allow_html=True,
    )


# ============================================================
# 7. SIDEBAR
# ============================================================

st.sidebar.title(":material/bakery_dining: BAKE-PRO")
st.sidebar.caption("VERSIÓN FINAL")
st.sidebar.success(APP_BUILD)
st.sidebar.code(APP_FILE, language=None)

initial_T = st.sidebar.number_input(
    "Temperatura inicial (°C)",
    min_value=0.0,
    max_value=300.0,
    value=25.0,
    step=1.0,
)

initial_H = st.sidebar.number_input(
    "Humedad inicial (%HR)",
    min_value=0.0,
    max_value=100.0,
    value=7.0,
    step=1.0,
)

controller = st.sidebar.radio(
    "Controlador",
    CONTROLLERS,
    index=2,
    format_func=CONTROLLER_LABELS.__getitem__,
)

inspection_min = st.sidebar.slider(
    "Minuto de inspección",
    min_value=1,
    max_value=39,
    value=20,
)

st.sidebar.metric("Duración del ciclo", "39:00 / 39:00")
st.sidebar.caption("Intervalo de control: 5 s")

st.sidebar.divider()
disturbance_enabled = st.sidebar.checkbox(
    "Interrupción simulada de actuadores durante 3 min",
    value=False,
)
disturbance_start = st.sidebar.slider(
    "Inicio de la perturbación (min)",
    min_value=10,
    max_value=29,
    value=20,
    disabled=not disturbance_enabled,
)

st.sidebar.divider()
st.sidebar.write("**Configuración científica congelada**")
st.sidebar.write("DU_MAX = **1,0**")
st.sidebar.write("Tiempo del MLP = **tiempo absoluto del ciclo**")
st.sidebar.write("Comparador = **PI**")
st.sidebar.write("Ventilador explícito en B3 base = **No**")


# ============================================================
# 8. HEADER
# ============================================================

st.title("BAKE-PRO — Verificación final del gemelo digital")
st.success(
    f"VERSIÓN FINAL ACTIVA: {APP_BUILD} · archivo: {APP_FILE} · "
    "Híbrido con restricciones / DU_MAX=1,0 / tiempo absoluto del ciclo / 39 min"
)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Arquitectura MLP", "4–32–16–2")
m2.metric("Concordancia del calentador", f"{ACCURACY['Heater']:.2f}%")
m3.metric("Concordancia del humidificador", f"{ACCURACY['Humidifier']:.2f}%")
m4.metric("Concordancia conjunta", f"{ACCURACY['Joint']:.2f}%")

st.info(
    "La concordancia de clasificación mide cuánto reproduce el modelo las etiquetas "
    "Mamdani de entrenamiento. NO es una métrica de calidad del control en lazo cerrado."
)
st.warning(
    "Si aparece «Híbrido MLP + Fuzzy-PD» sin «+ restricciones», DU_MAX=0,3, tiempo "
    "relativo a la etapa, un control de velocidad o una corrida menor de 39 min, "
    "no estás usando esta versión final."
)

st.markdown(
    f"<b style='color:{TEMP_RED}'>● Temperatura / Calentador</b>"
    "&nbsp;&nbsp;&nbsp;&nbsp;"
    f"<b style='color:{HUM_BLUE}'>● Humedad / Humidificador</b>",
    unsafe_allow_html=True,
)

if missing:
    st.error("Faltan archivos requeridos: " + ", ".join(missing))
elif not IMPORT_OK:
    st.error("No se pudo cargar el núcleo científico: " + IMPORT_ERROR)
else:
    st.success(
        "Núcleo científico cargado. "
        f"núcleo={sha12(CORE_PATH)} · B1={sha12(B1_PATH)} · B3={sha12(B3_PATH)} · "
        f"modelo={sha12(MODEL_PATH)} · escalador={sha12(SCALER_PATH)}"
    )


tabs = st.tabs(
    [
        ":material/bakery_dining: Prueba de horneado",
        ":material/analytics: Comparación automática",
        ":material/science: B3 N=100",
        ":material/psychology: 27 reglas difusas",
        ":material/functions: Funciones de pertenencia",
        ":material/settings: Configuración del controlador",
        ":material/verified: Revisión científica",
    ]
)


# ============================================================
# 9. SINGLE BAKING TEST
# ============================================================

with tabs[0]:
    st.subheader("Simulación completa de 39 minutos")

    st.write(
        "El minuto de inspección es solo una referencia. "
        "La simulación siempre ejecuta el ciclo completo de 39 minutos."
    )

    run_single = st.button(
        "EJECUTAR SIMULACIÓN COMPLETA (39 MIN)",
        type="primary",
        icon=":material/play_arrow:",
    )

    if run_single and IMPORT_OK:
        disturbance = (
            float(disturbance_start)
            if disturbance_enabled
            else None
        )

        with st.spinner("Ejecutando el controlador y la planta congelados..."):
            df = simulate_exact(
                controller,
                initial_T,
                initial_H,
                disturbance,
            )

        st.session_state["single_df"] = df
        st.session_state["single_controller"] = controller

    df = st.session_state.get("single_df")

    if df is not None:
        used_controller = st.session_state.get("single_controller", controller)
        met = metrics_exact(df)

        idx = (df["Time_min"] - float(inspection_min)).abs().idxmin()
        p = df.loc[idx]

        st.success(
            f"Simulación completada: 0–39 min · controlador: "
            f"{CONTROLLER_LABELS[used_controller]} · {len(df):,} muestras"
        )

        st.info(
            f"Inspección {inspection_min:02d}:00 → "
            f"temperatura={p['T_C']:.2f} °C, humedad={p['H_pct']:.2f} %HR, "
            f"etapa={int(p['Stage'])} ({p['Stage_name']}), "
            f"calentador={p['Heater']:.3f}, humidificador={p['Humidifier']:.3f}."
        )

        cols = st.columns(6)
        cols[0].metric("Temperatura final", f"{met['Final T, °C']:.2f} °C")
        cols[1].metric("Humedad final", f"{met['Final H, %RH']:.2f} %")
        cols[2].metric("ECM terminal de T", f"{met['T terminal MSE']:.4f}")
        cols[3].metric("ECM terminal de H", f"{met['H terminal MSE']:.4f}")
        cols[4].metric(
            "Simulación exitosa",
            "Sí" if met["Successful run"] == "Yes" else "No",
        )
        settle = met["Settling time, min"]
        cols[5].metric(
            "Estabilización",
            "—" if not np.isfinite(settle) else f"{settle:.2f} min",
        )

        st.pyplot(plot_single_temperature(df, inspection_min), use_container_width=True)
        plt.close("all")

        st.pyplot(plot_single_humidity(df, inspection_min), use_container_width=True)
        plt.close("all")

        st.pyplot(plot_control(df), use_container_width=True)
        plt.close("all")

        if used_controller == "Hybrid+Constraint (FINAL B3)":
            c1, c2 = st.columns(2)
            with c1:
                st.pyplot(plot_hybrid_internals(df), use_container_width=True)
            with c2:
                st.pyplot(plot_hybrid_internals_h(df), use_container_width=True)
            plt.close("all")

            s3 = df["Stage"] == 3
            hca = 100 * df.loc[s3, "Heat_constraint"].mean()
            huca = 100 * df.loc[s3, "Humidity_constraint"].mean()
            x1, x2, x3, x4 = st.columns(4)
            x1.metric("Restricción de calor activa", f"{hca:.2f}%")
            x2.metric("Restricción de humedad activa", f"{huca:.2f}%")
            x3.metric("Comando de calor no permitido", f"{met['Bad heat command, %']:.4f}%")
            x4.metric("Comando de humedad no permitido", f"{met['Bad humidity command, %']:.4f}%")

        st.caption(
            "Los cruces de umbral cuentan cuándo los comandos normalizados atraviesan 0,5; "
            "no representan conmutaciones físicas de relés SSR/PWM."
        )

        st.download_button(
            "Descargar datos de la corrida (CSV)",
            df.to_csv(index=False).encode("utf-8-sig"),
            file_name="BAKE_PRO_FINAL_single_run.csv",
            mime="text/csv",
            icon=":material/download:",
        )

        render_simulation_guidance(met)


# ============================================================
# 10. AUTOMATIC COMPARISON
# ============================================================

with tabs[1]:
    st.subheader("Comparación automática — mismo ciclo completo de 39 min")

    st.warning(
        "Esta pestaña es una demostración de software con un único escenario. "
        "La evidencia de la Tabla 5 del manuscrito corresponde al benchmark B3 "
        "pareado de N=100, que es independiente."
    )

    run_compare = st.button(
        "COMPARAR CUATRO CONTROLADORES",
        type="primary",
        icon=":material/play_arrow:",
    )

    if run_compare and IMPORT_OK:
        disturbance = (
            float(disturbance_start)
            if disturbance_enabled
            else None
        )

        results = {}
        summary_rows = []

        with st.spinner("Ejecutando cuatro controladores en las mismas condiciones..."):
            for name in CONTROLLERS:
                d = simulate_exact(
                    name,
                    initial_T,
                    initial_H,
                    disturbance,
                )
                results[name] = d

                m = metrics_exact(d)
                m["Controller"] = name
                summary_rows.append(m)

        st.session_state["compare_results"] = results
        st.session_state["compare_summary"] = pd.DataFrame(summary_rows)

    results = st.session_state.get("compare_results")
    summary = st.session_state.get("compare_summary")

    if results is not None and summary is not None:
        display_cols = [
            "Controller",
            "Final T, °C",
            "Final H, %RH",
            "T terminal MSE",
            "H terminal MSE",
            "Successful run",
            "Settling time, min",
            "Heater threshold crossings",
            "Humidifier threshold crossings",
            "Bad heat command, %",
            "Bad humidity command, %",
        ]

        summary_display = summary[display_cols].rename(
            columns={
                "Controller": "Controlador",
                "Final T, °C": "Temperatura final (°C)",
                "Final H, %RH": "Humedad final (%HR)",
                "T terminal MSE": "ECM terminal de T",
                "H terminal MSE": "ECM terminal de H",
                "Successful run": "Simulación exitosa",
                "Settling time, min": "Estabilización (min)",
                "Heater threshold crossings": "Cruces de umbral del calentador",
                "Humidifier threshold crossings": "Cruces de umbral del humidificador",
                "Bad heat command, %": "Comando de calor no permitido (%)",
                "Bad humidity command, %": "Comando de humedad no permitido (%)",
            }
        )
        summary_display["Controlador"] = summary_display["Controlador"].map(
            CONTROLLER_LABELS
        )
        summary_display["Simulación exitosa"] = summary_display[
            "Simulación exitosa"
        ].map({"Yes": "Sí", "No": "No"})

        st.dataframe(
            summary_display.round(4),
            use_container_width=True,
            hide_index=True,
        )

        st.pyplot(plot_comparison(results, "T"), use_container_width=True)
        plt.close("all")

        st.pyplot(plot_comparison(results, "H"), use_container_width=True)
        plt.close("all")

        cross = summary.set_index("Controller")[
            ["Heater threshold crossings", "Humidifier threshold crossings"]
        ]

        fig, ax = plt.subplots(figsize=(10, 3.8))
        cross.plot(
            kind="bar",
            ax=ax,
            rot=0,
            color=[TEMP_RED, HUM_BLUE],
        )
        ax.set_title("Actividad normalizada de control")
        ax.set_ylabel("Cruces de umbral")
        ax.grid(axis="y", alpha=0.2)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)


# ============================================================
# 11. EXACT B3 N=100
# ============================================================

with tabs[2]:
    st.subheader("Prueba de referencia B3 pareada (N=100)")

    st.write(
        "Protocolo congelado: N=100, semilla=42, 39 min, intervalo=5 s, "
        "mismos escenarios pareados e interrupciones simuladas de actuadores "
        "de tres minutos en el 50 % de los casos."
    )

    if B3_PATH.exists():
        if st.button(
            "EJECUTAR PRUEBA B3 (N=100)",
            icon=":material/science:",
        ):
            with st.spinner("Ejecutando el benchmark supervisado B3 N=100..."):
                # The executable and script path are fixed by the app, not user input.
                proc = subprocess.run(  # noqa: S603
                    [sys.executable, str(B3_PATH)],
                    cwd=str(ROOT),
                    capture_output=True,
                    text=True,
                )
            if proc.returncode == 0:
                st.success("El benchmark B3 N=100 finalizó correctamente.")
                st.code(proc.stdout[-12000:], language=None)
            else:
                st.error("Falló el benchmark B3.")
                st.code((proc.stdout + "\n" + proc.stderr)[-12000:], language=None)

    summary_path = ROOT / "table5_B3_summary_N100.csv"
    if summary_path.exists():
        b3_summary = pd.read_csv(summary_path)
        st.dataframe(b3_summary, use_container_width=True)

    st.caption(
        "Interpretación final del manuscrito: el controlador híbrido con restricciones "
        "puede alcanzar una mayor tasa de éxito bajo el criterio de permanencia definido, "
        "mientras PI presenta menor error terminal y menor actividad de comandos. "
        "No se debe afirmar una superioridad universal."
    )


# ============================================================
# 12. 27 RULES
# ============================================================

with tabs[3]:
    st.subheader("Base Mamdani final de 27 reglas")

    if IMPORT_OK:
        rows = []
        n = 0
        term_labels = {"low": "Bajo", "medium": "Medio", "high": "Alto"}
        for stage in (1, 2, 3):
            for t_term in ("low", "medium", "high"):
                for h_term in ("low", "medium", "high"):
                    n += 1
                    heater, humidifier = core.RULE_BASE[(t_term, stage, h_term)]
                    rows.append(
                        {
                            "N.º": n,
                            "Temperatura": term_labels[t_term],
                            "Etapa": f"{stage} — {STAGE_NAMES[stage]}",
                            "Humedad": term_labels[h_term],
                            "Calentador": "ENCENDIDO" if heater else "APAGADO",
                            "Humidificador": "ENCENDIDO" if humidifier else "APAGADO",
                        }
                    )
        st.dataframe(
            pd.DataFrame(rows),
            use_container_width=True,
            hide_index=True,
        )

        st.info(
            "Reglas finales importantes de la etapa 3 con humedad baja: "
            "temperatura media + humedad baja → calentador y humidificador encendidos; "
            "temperatura alta + humedad baja → calentador apagado y humidificador encendido."
        )


# ============================================================
# 13. MEMBERSHIP FUNCTIONS
# ============================================================

with tabs[4]:
    st.subheader("Funciones de pertenencia Mamdani por etapa")

    if IMPORT_OK:
        selected_stage = st.selectbox(
            "Etapa",
            [1, 2, 3],
            format_func=lambda s: f"{s} — {STAGE_NAMES[s]}",
        )

        T_lo, T_hi = core.STAGE_RANGES[selected_stage]["T"]
        H_lo, H_hi = core.STAGE_RANGES[selected_stage]["H"]

        T_width = T_hi - T_lo
        H_width = H_hi - H_lo

        T_x = np.linspace(max(0, T_lo - 1.5*T_width), T_hi + 1.5*T_width, 500)
        H_x = np.linspace(max(0, H_lo - 1.5*H_width), H_hi + 1.5*H_width, 500)

        T_m = {
            term: np.array([core._term_temp(x, selected_stage)[term] for x in T_x])
            for term in ("low", "medium", "high")
        }
        H_m = {
            term: np.array([core._term_hum(x, selected_stage)[term] for x in H_x])
            for term in ("low", "medium", "high")
        }

        c1, c2 = st.columns(2)

        with c1:
            fig, ax = plt.subplots(figsize=(6, 3.4))
            ax.plot(T_x, T_m["low"], color="#fcae91", label="Baja (ZMF)")
            ax.plot(T_x, T_m["medium"], color=TEMP_RED, label="Media (triangular)")
            ax.plot(T_x, T_m["high"], color=TEMP_DARK, label="Alta (SMF)")
            ax.set_title(f"Pertenencia de temperatura — etapa {selected_stage}")
            ax.set_xlabel("Temperatura (°C)")
            ax.set_ylabel("Grado de pertenencia")
            ax.set_ylim(-0.02, 1.05)
            ax.grid(alpha=0.2)
            ax.legend()
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        with c2:
            fig, ax = plt.subplots(figsize=(6, 3.4))
            ax.plot(H_x, H_m["low"], color="#9ecae1", label="Baja (ZMF)")
            ax.plot(H_x, H_m["medium"], color=HUM_BLUE, label="Media (triangular)")
            ax.plot(H_x, H_m["high"], color=HUM_DARK, label="Alta (SMF)")
            ax.set_title(f"Pertenencia de humedad — etapa {selected_stage}")
            ax.set_xlabel("Humedad relativa (%HR)")
            ax.set_ylabel("Grado de pertenencia")
            ax.set_ylim(-0.02, 1.05)
            ax.grid(alpha=0.2)
            ax.legend()
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)


# ============================================================
# 14. CONTROLLER SETTINGS
# ============================================================

with tabs[5]:
    st.subheader("Configuración congelada del controlador final")

    cfg = pd.DataFrame(
        [
            ["Ciclo", "39 min"],
            ["Etapas", "0–3 / 3–6 / 6–39 min"],
            ["Intervalo de control", "5 s"],
            ["MLP", "4–32–16–2"],
            ["Entrada del MLP", "[etapa, tiempo absoluto del ciclo, temperatura, humedad]"],
            ["Mamdani", "27 reglas; min/min/max; centroide"],
            ["Entrada Fuzzy-PD", "error normalizado y Δerror"],
            ["Términos Fuzzy-PD", "N / Z / P"],
            ["Reglas Fuzzy-PD", "3×3 = 9"],
            ["DU_MAX", "1.0"],
            ["Fusión", "recorte(u_MLP + Δu_F, 0, 1)"],
            ["Supervisión de temperatura", "T > T_alta(etapa) ⇒ calentador = 0"],
            ["Supervisión de humedad", "H > H_alta(etapa) ⇒ humidificador = 0"],
            ["PI de temperatura", "Kp=0,01188; Ki=0,00396"],
            ["PI de humedad", "Kp=0,03651; Ki=0,01217"],
            ["Salida PI", "[0,1], anti-windup y reinicio del integrador al cambiar de etapa"],
            ["Ventilador explícito en B3 base", "No"],
        ],
        columns=["Parámetro", "Valor final"],
    )

    st.dataframe(cfg, use_container_width=True, hide_index=True)

    st.subheader("Tabla de reglas Fuzzy-PD 3×3")
    fuzzy_pd_rows = [
        [e, de, v]
        for (e, de), v in b1.FUZZY_PD_RULES.items()
    ] if IMPORT_OK else []
    st.dataframe(
        pd.DataFrame(
            fuzzy_pd_rows,
            columns=["e", "Δe", "Δu normalizado"],
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.warning(
        "Limitación del modelo físico: tau_heat=3,0 min y tau_cool=4,0 min son parámetros "
        "efectivos de simulación en lazo cerrado. El modelo B3 base no identifica por separado "
        "estados de pared, producto, ventilador, extracción o compuerta. Si se estudia un "
        "ventilador de enfriamiento activo, debe hacerse en un modelo diagnóstico ampliado "
        "y separado, sin mezclarlo con la Tabla 5."
    )


# ============================================================
# 15. REVIEWER COMPLIANCE
# ============================================================

with tabs[6]:
    st.subheader("Revisión científica final — cumplimiento de observaciones")

    audit = pd.DataFrame(
        [
            ["Afirmaciones bibliográficas [23]/[25]", "Resuelto en el texto", "Usar solo afirmaciones respaldadas; la reducción de conmutaciones debe basarse en datos propios."],
            ["Reproducibilidad de evolución diferencial", "Retirar o reformular", "El núcleo final de control en Python no usa evolución diferencial. No atribuirle un optimizador ausente del código reproducible."],
            ["Imitación conductual", "Resuelto", "La concordancia del MLP no demuestra mejor control; Solo MLP se informa por separado."],
            ["Término «predictor»", "Resuelto", "Para la red de control, usar «política de control entrenada» o «controlador MLP»."],
            ["Ley híbrida exacta", "Resuelto en esta interfaz", "u_pre=recorte(u_MLP+Δu_F); después se aplican las restricciones tecnológicas supervisoras."],
            ["Identificación de planta de primer orden", "Resuelto como limitación", "Los valores tau son efectivos/empíricos; no se identificaron formalmente a partir de la respuesta al escalón de un horno industrial concreto."],
            ["Física de ventilador/extracción/compuerta", "Resuelto como limitación", "No hay ventilador explícito en B3 base/Tabla 5. El enfriamiento activo debe permanecer en un modelo diagnóstico ampliado y separado."],
            ["Afirmación de estabilidad formal", "Resuelto", "No afirmar estabilidad formal del sistema híbrido conmutado completo."],
            ["Reproducibilidad de PI/PID", "Resuelto en el código final", "El comparador es PI, no PID: ganancias exactas, intervalo de 5 s, límites, anti-windup y reinicio por etapa están explícitos."],
            ["Interpretación de ejecuciones repetidas", "Resuelto por B3", "Usar N=100 pareado y semilla=42; no afirmar superioridad universal."],
            ["Métrica de sobreimpulso/pico", "Resuelto en la definición final de Tabla 5", "Usar la infracción máxima de banda y el ECM terminal definidos; no mezclar tablas antiguas."],
            ["Ejecución única frente a ejecuciones repetidas", "Resuelto", "La interfaz de ciclo único es demostrativa; la evidencia corresponde a B3 pareado N=100."],
            ["Definiciones de Tabla 5", "Resuelto", "Todas las métricas están definidas; los cruces de umbral no son conteos de relés físicos."],
            ["Precisión de clasificación y calidad de control", "Resuelto", "98,73/99,10/98,01 % representan concordancia con etiquetas difusas, no calidad de control."],
            ["Reproducibilidad de Tabla 6", "Tarea separada", "El benchmark de predicción de calidad debe permanecer separado del control MLP."],
            ["Desajuste del modelo de Figura 6", "Criterio final", "La interfaz debe mostrar el modelo de control 4–32–16–2 y el conjunto de entrenamiento de 21.600 estados; las métricas de regresión de calidad son independientes."],
            ["Idioma de figuras/Tabla 5 de publicación", "Objetivo resuelto", "Las figuras de publicación y la Tabla 5 deben permanecer en inglés."],
            ["TRL/validación industrial", "Resuelto", "El controlador híbrido permanece en nivel TRL 4–5 de simulación; la infraestructura industrial no demuestra control híbrido directo."],
            ["Ahorro energético del 3 %", "Resuelto", "No presentarlo como evidencia del algoritmo híbrido."],
        ],
        columns=["Observación", "Estado", "Tratamiento final"],
    )

    st.dataframe(audit, use_container_width=True, hide_index=True)

    st.error(
        "Importante: algunos documentos antiguos de la segunda ronda aún contienen "
        "descripciones incompatibles entre sí (ejecución MLP/difusa paralela, N=30, PID, "
        "Δu_max=0,3, tiempo relativo a la etapa y valores de concordancia anteriores). "
        "Esos pasajes deben sincronizarse con esta configuración B3 congelada antes de "
        "cualquier envío."
    )


# ============================================================
# END
# ============================================================

st.markdown(
    (
        '<footer class="app-footer">'
        '<span>Desarrollado por <strong>Orli Dun</strong></span>'
        f'<span>© {date.today().year} Code with heart — Create with soul · Licencia MIT</span>'
        "</footer>"
    ),
    unsafe_allow_html=True,
)
