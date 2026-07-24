"""Scalar time-history diagnostics."""

from __future__ import annotations

import numpy as np


def finite_min_max(data: np.ndarray) -> tuple[float, float]:
    finite = data[np.isfinite(data)]
    if finite.size == 0:
        return float("nan"), float("nan")
    return float(np.min(finite)), float(np.max(finite))


def first_nonfinite_location(data: np.ndarray) -> tuple[int, ...] | None:
    mask = ~np.isfinite(data)
    if not np.any(mask):
        return None
    return tuple(int(i) for i in np.argwhere(mask)[0])


def normalized_growth_ratio(history: np.ndarray, eps: float = 1.0e-30) -> float:
    finite = history[np.isfinite(history)]
    if finite.size < 2:
        return float("nan")
    baseline = max(float(abs(finite[0])), eps)
    return float(np.max(np.abs(finite)) / baseline)


def final_to_initial_ratio(history: np.ndarray, eps: float = 1.0e-30) -> float:
    finite = history[np.isfinite(history)]
    if finite.size < 2:
        return float("nan")
    return float(abs(finite[-1]) / max(abs(float(finite[0])), eps))
