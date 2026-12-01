"""Reproducible train/validation/test assignment shared by every prediction scenario."""

from __future__ import annotations

import hashlib

import numpy as np

DEFAULT_FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}


def make_splits(n_rows: int, seed: int = 42, fractions: dict[str, float] = DEFAULT_FRACTIONS) -> np.ndarray:
    """Return one label per row (``train``/``val``/``test``) from a seeded permutation."""
    if not np.isclose(sum(fractions.values()), 1.0):
        raise ValueError("Split fractions must sum to 1.")
    order = np.random.default_rng(seed).permutation(n_rows)
    labels = np.empty(n_rows, dtype=object)
    start = 0
    names = list(fractions)
    for i, name in enumerate(names):
        stop = n_rows if i == len(names) - 1 else start + int(round(fractions[name] * n_rows))
        labels[order[start:stop]] = name
        start = stop
    return labels


def split_fingerprint(labels: np.ndarray, name: str) -> str:
    """SHA-256 of the sorted row indices of one split, to check later notebooks reuse it."""
    idx = np.flatnonzero(labels == name).astype(np.int64)
    return hashlib.sha256(idx.tobytes()).hexdigest()


def fixed_subsample(labels: np.ndarray, name: str, n: int, seed: int = 42) -> np.ndarray:
    """Sorted, reproducible subset of the row indices of one split."""
    idx = np.flatnonzero(labels == name)
    return np.sort(np.random.default_rng(seed).choice(idx, n, replace=False))
