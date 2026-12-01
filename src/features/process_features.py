"""Feature transforms that use only prior domain knowledge (nominal stage ranges)."""

from __future__ import annotations

import pandas as pd

from src.data.bakepro import STAGE_NOMINAL


def nominal_distance(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """|x − nominal midpoint| / nominal half-width for each process column (0 = centre, 1 = edge)."""
    out = {}
    for col in columns:
        var, stage = col.split("_stage")
        lo, hi = STAGE_NOMINAL[int(stage)][var]
        if hi <= lo:
            raise ValueError(f"{col} has a zero-width nominal range; drop it before transforming.")
        out[f"dist_{col}"] = (frame[col] - (lo + hi) / 2).abs() / ((hi - lo) / 2)
    return pd.DataFrame(out, index=frame.index)


def out_of_spec(frame: pd.DataFrame, columns: list[str]) -> pd.Series:
    """True when at least one process column falls outside its nominal stage range."""
    flags = nominal_distance(frame, columns) > 1.0 + 1e-9
    return flags.any(axis=1)
