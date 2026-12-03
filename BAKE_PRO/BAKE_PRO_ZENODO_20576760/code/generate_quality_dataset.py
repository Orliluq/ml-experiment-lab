"""
generate_quality_dataset.py

Reproducible synthetic quality dataset for bakery-process modelling.

Dataset:
    1,009,999 observations
    9 technological process variables
    9 quality criteria
    1 integral quality score

IMPORTANT:
The dataset is synthetic and intended for simulation/model-comparison
experiments. It must not be described as 1,009,999 independent
industrial measurements.

The quality criteria are generated from DIFFERENT combinations of
process variables. No criterion is simply copied from one common
base-quality function.

Random seed:
    42
"""

import numpy as np
import pandas as pd
from pathlib import Path

from bakery_control_system import STAGE_RANGES


# ============================================================
# 1. SETTINGS
# ============================================================

SEED = 42
N = 1_009_999
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_FILE = (
    PACKAGE_ROOT
    / "data"
    / "synthetic"
    / "quality_dataset_1009999.csv"
)

rng = np.random.default_rng(SEED)

CRITERIA = [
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
# 2. HELPER FUNCTIONS
# ============================================================

def extended_uniform(
    low,
    high,
    size,
    extension=0.30,
    lower_bound=None,
    upper_bound=None,
):
    """
    Uniform values from a range extended beyond the nominal interval.
    """

    width = high - low

    lo_ext = low - extension * width
    hi_ext = high + extension * width

    if lower_bound is not None:
        lo_ext = max(lo_ext, lower_bound)

    if upper_bound is not None:
        hi_ext = min(hi_ext, upper_bound)

    return rng.uniform(lo_ext, hi_ext, size)


def sample_parameter(
    low,
    high,
    size,
    out_of_spec_probability=0.20,
    extension=0.30,
    lower_bound=None,
    upper_bound=None,
):
    """
    80% of observations are sampled inside the nominal range.
    20% are sampled from an extended range.

    The extended range overlaps the nominal interval intentionally;
    therefore "20%" means candidate disturbed observations rather
    than exactly 20% final out-of-spec values.
    """

    nominal = rng.uniform(low, high, size)

    disturbed = extended_uniform(
        low,
        high,
        size,
        extension=extension,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
    )

    mask = rng.random(size) < out_of_spec_probability

    return np.where(mask, disturbed, nominal)


def normalized_penalty(values, low, high):
    """
    Smooth normalized quadratic deviation from the midpoint.

    penalty = 0 at the nominal midpoint.
    penalty approaches 1 for large deviations.

    Values remain continuous rather than being converted to
    a binary in-spec/out-of-spec indicator.
    """

    midpoint = (low + high) / 2.0
    half_width = max((high - low) / 2.0, 1e-9)

    z = (values - midpoint) / half_width

    # Smooth saturation avoids an unlimited quadratic penalty.
    penalty = (z ** 2) / (1.0 + z ** 2)

    return np.clip(penalty, 0.0, 1.0)


def criterion_score(
    penalties,
    weights,
    batch_effect,
    criterion_noise_sd,
    interaction=None,
):
    """
    Convert weighted process penalties into a quality score [1, 5].

    penalties:
        dictionary of normalized process penalties

    weights:
        dictionary {penalty_name: weight}

    batch_effect:
        unobserved common production variability

    interaction:
        optional extra nonlinear process penalty
    """

    total_weight = sum(weights.values())

    if total_weight <= 0:
        raise ValueError("Sum of weights must be positive.")

    process_penalty = np.zeros(N, dtype=np.float64)

    for name, weight in weights.items():
        process_penalty += weight * penalties[name]

    process_penalty /= total_weight

    if interaction is not None:
        process_penalty = (
            0.88 * process_penalty
            + 0.12 * np.clip(interaction, 0.0, 1.0)
        )

    # 5 = best quality; increasing deviation lowers the score.
    deterministic_score = 5.0 - 4.0 * process_penalty

    criterion_noise = rng.normal(
        loc=0.0,
        scale=criterion_noise_sd,
        size=N,
    )

    score = (
        deterministic_score
        + batch_effect
        + criterion_noise
    )

    return np.clip(score, 1.0, 5.0)


# ============================================================
# 3. GENERATE PROCESS PARAMETERS
# ============================================================

rows = {}

for stage in (1, 2, 3):

    Tlo, Thi = STAGE_RANGES[stage]["T"]
    Hlo, Hhi = STAGE_RANGES[stage]["H"]
    tlo, thi = STAGE_RANGES[stage]["time"]

    # Temperature
    T = sample_parameter(
        Tlo,
        Thi,
        N,
        out_of_spec_probability=0.20,
        extension=1.0,
        lower_bound=0.0,
    )

    # Humidity
    H = sample_parameter(
        Hlo,
        Hhi,
        N,
        out_of_spec_probability=0.20,
        extension=1.0,
        lower_bound=0.0,
        upper_bound=100.0,
    )

    # Stage timing
    t = sample_parameter(
        tlo,
        thi,
        N,
        out_of_spec_probability=0.15,
        extension=0.35,
        lower_bound=0.0,
    )

    rows[f"time_stage{stage}"] = t
    rows[f"temp_stage{stage}"] = T
    rows[f"hum_stage{stage}"] = H


df = pd.DataFrame(rows)

print("=" * 72)
print("QUALITY DATASET GENERATOR")
print("=" * 72)

print(f"\nInitial process-data shape: {df.shape}")


# ============================================================
# 4. PROCESS PENALTIES
# ============================================================

penalties = {}

for stage in (1, 2, 3):

    Tlo, Thi = STAGE_RANGES[stage]["T"]
    Hlo, Hhi = STAGE_RANGES[stage]["H"]
    tlo, thi = STAGE_RANGES[stage]["time"]

    penalties[f"T{stage}"] = normalized_penalty(
        df[f"temp_stage{stage}"].to_numpy(),
        Tlo,
        Thi,
    )

    penalties[f"H{stage}"] = normalized_penalty(
        df[f"hum_stage{stage}"].to_numpy(),
        Hlo,
        Hhi,
    )

    penalties[f"t{stage}"] = normalized_penalty(
        df[f"time_stage{stage}"].to_numpy(),
        tlo,
        thi,
    )


# ============================================================
# 5. UNOBSERVED PRODUCTION VARIABILITY
# ============================================================

# Common batch-to-batch variability.
#
# This variable is intentionally NOT included in model inputs.
# It represents unmeasured influences such as raw-material
# variability and other uncontrolled production factors.
#
# Because the same batch effect influences several quality
# criteria, averaging nine criteria will NOT remove it completely.

batch_effect = rng.normal(
    loc=0.0,
    scale=0.18,
    size=N,
)


# ============================================================
# 6. QUALITY CRITERIA
# ============================================================

# Each criterion has a different process dependence.
#
# The weights are simulation assumptions and must be described
# as such in the manuscript; they are NOT experimentally
# identified coefficients.


# ------------------------------------------------------------
# 6.1 Appearance
# Mainly affected by moistening, roasting and final baking.
# ------------------------------------------------------------

interaction_appearance = np.sqrt(
    penalties["H1"] * penalties["T3"]
)

df["appearance"] = criterion_score(
    penalties,
    weights={
        "T1": 0.10,
        "H1": 0.25,
        "t1": 0.05,
        "T2": 0.15,
        "H2": 0.05,
        "t2": 0.05,
        "T3": 0.20,
        "H3": 0.10,
        "t3": 0.05,
    },
    batch_effect=batch_effect,
    criterion_noise_sd=0.24,
    interaction=interaction_appearance,
)


# ------------------------------------------------------------
# 6.2 Shape
# Moisture during the first stage and final baking are weighted
# more strongly.
# ------------------------------------------------------------

interaction_shape = np.sqrt(
    penalties["H1"] * penalties["t3"]
)

df["shape"] = criterion_score(
    penalties,
    weights={
        "T1": 0.10,
        "H1": 0.30,
        "t1": 0.10,
        "T2": 0.05,
        "H2": 0.05,
        "t2": 0.05,
        "T3": 0.15,
        "H3": 0.10,
        "t3": 0.10,
    },
    batch_effect=batch_effect,
    criterion_noise_sd=0.27,
    interaction=interaction_shape,
)


# ------------------------------------------------------------
# 6.3 Crust colour
# Roasting temperature and final-stage temperature have
# the strongest contribution in this simulation.
# ------------------------------------------------------------

interaction_crust_color = np.sqrt(
    penalties["T2"] * penalties["T3"]
)

df["crust_color"] = criterion_score(
    penalties,
    weights={
        "T1": 0.05,
        "H1": 0.05,
        "t1": 0.05,
        "T2": 0.30,
        "H2": 0.05,
        "t2": 0.15,
        "T3": 0.25,
        "H3": 0.05,
        "t3": 0.05,
    },
    batch_effect=batch_effect,
    criterion_noise_sd=0.23,
    interaction=interaction_crust_color,
)


# ------------------------------------------------------------
# 6.4 Crumb colour
# ------------------------------------------------------------

interaction_crumb_color = np.sqrt(
    penalties["T3"] * penalties["t3"]
)

df["crumb_color"] = criterion_score(
    penalties,
    weights={
        "T1": 0.05,
        "H1": 0.10,
        "t1": 0.05,
        "T2": 0.10,
        "H2": 0.05,
        "t2": 0.05,
        "T3": 0.30,
        "H3": 0.15,
        "t3": 0.15,
    },
    batch_effect=batch_effect,
    criterion_noise_sd=0.25,
    interaction=interaction_crumb_color,
)


# ------------------------------------------------------------
# 6.5 Crumb texture
# Final-stage T/H and baking time receive the largest weights.
# ------------------------------------------------------------

interaction_texture = np.sqrt(
    penalties["H3"] * penalties["t3"]
)

df["crumb_texture"] = criterion_score(
    penalties,
    weights={
        "T1": 0.05,
        "H1": 0.10,
        "t1": 0.05,
        "T2": 0.05,
        "H2": 0.05,
        "t2": 0.05,
        "T3": 0.20,
        "H3": 0.25,
        "t3": 0.20,
    },
    batch_effect=batch_effect,
    criterion_noise_sd=0.28,
    interaction=interaction_texture,
)


# ------------------------------------------------------------
# 6.6 Porosity
# Influenced by the early moisture regime and final baking.
# ------------------------------------------------------------

interaction_porosity = np.sqrt(
    penalties["H1"] * penalties["H3"]
)

df["porosity"] = criterion_score(
    penalties,
    weights={
        "T1": 0.10,
        "H1": 0.25,
        "t1": 0.10,
        "T2": 0.05,
        "H2": 0.05,
        "t2": 0.05,
        "T3": 0.15,
        "H3": 0.15,
        "t3": 0.10,
    },
    batch_effect=batch_effect,
    criterion_noise_sd=0.30,
    interaction=interaction_porosity,
)


# ------------------------------------------------------------
# 6.7 Aroma
# Roasting and baking temperatures have stronger weights.
# ------------------------------------------------------------

interaction_aroma = np.sqrt(
    penalties["T2"] * penalties["t3"]
)

df["aroma"] = criterion_score(
    penalties,
    weights={
        "T1": 0.05,
        "H1": 0.05,
        "t1": 0.05,
        "T2": 0.30,
        "H2": 0.05,
        "t2": 0.15,
        "T3": 0.20,
        "H3": 0.05,
        "t3": 0.10,
    },
    batch_effect=batch_effect,
    criterion_noise_sd=0.30,
    interaction=interaction_aroma,
)


# ------------------------------------------------------------
# 6.8 Taste
# More integrative criterion: all three stages contribute.
# ------------------------------------------------------------

interaction_taste = (
    penalties["T1"]
    * penalties["T2"]
    * penalties["T3"]
) ** (1.0 / 3.0)

df["taste"] = criterion_score(
    penalties,
    weights={
        "T1": 0.10,
        "H1": 0.10,
        "t1": 0.08,
        "T2": 0.12,
        "H2": 0.08,
        "t2": 0.10,
        "T3": 0.17,
        "H3": 0.12,
        "t3": 0.13,
    },
    batch_effect=batch_effect,
    criterion_noise_sd=0.32,
    interaction=interaction_taste,
)


# ------------------------------------------------------------
# 6.9 Crust thickness
# Final T/H/time and roasting conditions dominate.
# ------------------------------------------------------------

interaction_crust_thickness = np.sqrt(
    penalties["T3"] * penalties["H3"]
)

df["crust_thickness"] = criterion_score(
    penalties,
    weights={
        "T1": 0.05,
        "H1": 0.05,
        "t1": 0.05,
        "T2": 0.15,
        "H2": 0.05,
        "t2": 0.10,
        "T3": 0.25,
        "H3": 0.15,
        "t3": 0.15,
    },
    batch_effect=batch_effect,
    criterion_noise_sd=0.27,
    interaction=interaction_crust_thickness,
)


# ============================================================
# 7. INTEGRAL QUALITY SCORE
# ============================================================

# Equal-weight integral organoleptic score.
#
# IMPORTANT:
# These component scores must NOT subsequently be used as
# predictors of integral_quality_score in Table 6.

df["integral_quality_score"] = df[CRITERIA].mean(axis=1)


# ============================================================
# 8. SANITY CHECKS
# ============================================================

expected_columns = 19

if df.shape != (N, expected_columns):
    raise RuntimeError(
        f"Unexpected dataset shape: {df.shape}; "
        f"expected {(N, expected_columns)}"
    )

if df.isna().any().any():
    raise RuntimeError("Dataset contains NaN values.")

if not np.isfinite(
    df.select_dtypes(include=[np.number]).to_numpy()
).all():
    raise RuntimeError("Dataset contains non-finite values.")

quality_min = df[CRITERIA + ["integral_quality_score"]].min().min()
quality_max = df[CRITERIA + ["integral_quality_score"]].max().max()

if quality_min < 1.0 or quality_max > 5.0:
    raise RuntimeError(
        "Quality values are outside the expected [1, 5] interval."
    )


# ============================================================
# 9. SAVE
# ============================================================

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(
    OUTPUT_FILE,
    index=False,
)

print("\nSaved:")
print(OUTPUT_FILE.resolve())

print(f"\nFinal shape: {df.shape}")
print(f"Duplicates: {df.duplicated().sum()}")
print(f"Missing values: {int(df.isna().sum().sum())}")


# ============================================================
# 10. DESCRIPTIVE STATISTICS
# ============================================================

print("\nDescriptive statistics:")
print(
    df.describe().T[
        ["mean", "std", "min", "max"]
    ].round(4)
)


# ============================================================
# 11. CORRELATION OF PROCESS INPUTS WITH TARGET
# ============================================================

PROCESS_COLUMNS = [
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

print("\nCorrelation with integral_quality_score:")

correlations = (
    df[PROCESS_COLUMNS + ["integral_quality_score"]]
    .corr()["integral_quality_score"]
    .drop("integral_quality_score")
    .sort_values(key=np.abs, ascending=False)
)

print(correlations.round(4))


# ============================================================
# 12. QUALITY-COMPONENT CORRELATIONS
# ============================================================

print("\nQuality-component correlations with integral score:")

criterion_corr = (
    df[CRITERIA + ["integral_quality_score"]]
    .corr()["integral_quality_score"]
    .drop("integral_quality_score")
    .sort_values(ascending=False)
)

print(criterion_corr.round(4))

print("\nGenerator completed successfully.")