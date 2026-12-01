"""Known data-generating process of the synthetic BAKE-PRO quality dataset.

Re-implements ``generate_quality_dataset.py`` (Zenodo 10.5281/zenodo.22826528) so the
synthetic benchmark has a known ceiling: the best possible prediction at each
prediction moment. This is only possible because the data are simulated; it is
never available for a real oven.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.bakepro import STAGE_NOMINAL

BATCH_SD = 0.18
INTERACTION_SHARE = 0.12

# Weights, noise and interaction terms copied from generate_quality_dataset.py (section 6).
CRITERIA_SPEC = {
    "appearance": {"w": {"T1": .10, "H1": .25, "t1": .05, "T2": .15, "H2": .05, "t2": .05, "T3": .20, "H3": .10, "t3": .05}, "noise": .24, "inter": ("H1", "T3")},
    "shape": {"w": {"T1": .10, "H1": .30, "t1": .10, "T2": .05, "H2": .05, "t2": .05, "T3": .15, "H3": .10, "t3": .10}, "noise": .27, "inter": ("H1", "t3")},
    "crust_color": {"w": {"T1": .05, "H1": .05, "t1": .05, "T2": .30, "H2": .05, "t2": .15, "T3": .25, "H3": .05, "t3": .05}, "noise": .23, "inter": ("T2", "T3")},
    "crumb_color": {"w": {"T1": .05, "H1": .10, "t1": .05, "T2": .10, "H2": .05, "t2": .05, "T3": .30, "H3": .15, "t3": .15}, "noise": .25, "inter": ("T3", "t3")},
    "crumb_texture": {"w": {"T1": .05, "H1": .10, "t1": .05, "T2": .05, "H2": .05, "t2": .05, "T3": .20, "H3": .25, "t3": .20}, "noise": .28, "inter": ("H3", "t3")},
    "porosity": {"w": {"T1": .10, "H1": .25, "t1": .10, "T2": .05, "H2": .05, "t2": .05, "T3": .15, "H3": .15, "t3": .10}, "noise": .30, "inter": ("H1", "H3")},
    "aroma": {"w": {"T1": .05, "H1": .05, "t1": .05, "T2": .30, "H2": .05, "t2": .15, "T3": .20, "H3": .05, "t3": .10}, "noise": .30, "inter": ("T2", "t3")},
    "taste": {"w": {"T1": .10, "H1": .10, "t1": .08, "T2": .12, "H2": .08, "t2": .10, "T3": .17, "H3": .12, "t3": .13}, "noise": .32, "inter": ("T1", "T2", "T3")},
    "crust_thickness": {"w": {"T1": .05, "H1": .05, "t1": .05, "T2": .15, "H2": .05, "t2": .10, "T3": .25, "H3": .15, "t3": .15}, "noise": .27, "inter": ("T3", "H3")},
}

_VAR = {"T": "temp", "H": "hum", "t": "time"}


def penalty(values, low: float, high: float) -> np.ndarray:
    """Saturating quadratic deviation from the nominal midpoint (0 at midpoint, 0.5 at the edge)."""
    midpoint = (low + high) / 2.0
    half_width = max((high - low) / 2.0, 1e-9)
    z = (np.asarray(values, dtype=float) - midpoint) / half_width
    return np.clip(z**2 / (1.0 + z**2), 0.0, 1.0)


def process_penalties(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    out = {}
    for stage, ranges in STAGE_NOMINAL.items():
        for key, var in _VAR.items():
            lo, hi = ranges[var]
            out[f"{key}{stage}"] = penalty(frame[f"{var}_stage{stage}"].to_numpy(), lo, hi)
    return out


def deterministic_criteria(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """Noise-free score of each criterion (before batch effect, noise and clipping)."""
    pen = process_penalties(frame)
    scores = {}
    for name, spec in CRITERIA_SPEC.items():
        weighted = sum(w * pen[k] for k, w in spec["w"].items()) / sum(spec["w"].values())
        inter = np.clip(np.prod([pen[k] for k in spec["inter"]], axis=0) ** (1.0 / len(spec["inter"])), 0.0, 1.0)
        process_penalty = (1 - INTERACTION_SHARE) * weighted + INTERACTION_SHARE * inter
        scores[name] = 5.0 - 4.0 * process_penalty
    return scores


def deterministic_score(frame: pd.DataFrame) -> np.ndarray:
    return np.mean(list(deterministic_criteria(frame).values()), axis=0)


def irreducible_variance() -> float:
    """Variance of batch effect + averaged criterion noise (ignores clipping)."""
    n = len(CRITERIA_SPEC)
    return BATCH_SD**2 + sum(spec["noise"] ** 2 for spec in CRITERIA_SPEC.values()) / n**2


def bayes_expected_score(
    known: pd.DataFrame,
    completed_stages: int,
    pool: pd.DataFrame,
    n_draws: int = 256,
    seed: int = 0,
    chunk: int = 2000,
) -> np.ndarray:
    """Monte Carlo estimate of E[integral_quality_score | stages already completed].

    Unfinished stages are resampled from ``pool`` (stages are independent by
    construction); batch effect, criterion noise and clipping follow the generator.
    """
    rng = np.random.default_rng(seed)
    cols = [f"{v}_stage{s}" for s in (1, 2, 3) for v in ("time", "temp", "hum")]
    known_cols = [c for c in cols if int(c[-1]) <= completed_stages]
    unknown_cols = [c for c in cols if int(c[-1]) > completed_stages]
    pool_values = pool[unknown_cols].to_numpy() if unknown_cols else None
    result = np.empty(len(known))
    for start in range(0, len(known), chunk):
        block = known.iloc[start:start + chunk]
        m = len(block)
        sim = pd.DataFrame(np.repeat(block[known_cols].to_numpy(), n_draws, axis=0), columns=known_cols)
        if unknown_cols:
            draws = pool_values[rng.integers(0, len(pool_values), m * n_draws)]
            sim[unknown_cols] = draws
        det = deterministic_criteria(sim[cols])
        batch = rng.normal(0.0, BATCH_SD, m * n_draws)
        total = np.zeros(m * n_draws)
        for name, spec in CRITERIA_SPEC.items():
            total += np.clip(det[name] + batch + rng.normal(0.0, spec["noise"], m * n_draws), 1.0, 5.0)
        result[start:start + m] = (total / len(CRITERIA_SPEC)).reshape(m, n_draws).mean(axis=1)
    return result
