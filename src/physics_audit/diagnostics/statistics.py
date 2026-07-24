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


def distribution_moments(
    data: np.ndarray,
    quantiles: tuple[float, ...] = (0.01, 0.05, 0.5, 0.95, 0.99),
) -> dict[str, float]:
    """Return finite-sample moments without assuming a distribution family."""

    finite = np.asarray(data, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return {
            "count": 0.0,
            "mean": float("nan"),
            "variance": float("nan"),
            "std": float("nan"),
            "skewness": float("nan"),
            "kurtosis": float("nan"),
            **{f"q{int(q * 100):02d}": float("nan") for q in quantiles},
        }

    mean = float(np.mean(finite))
    variance = float(np.var(finite))
    std = float(np.sqrt(variance))
    centered = finite - mean
    if std > 0.0:
        skewness = float(np.mean((centered / std) ** 3))
        kurtosis = float(np.mean((centered / std) ** 4))
    else:
        skewness = 0.0
        kurtosis = 0.0
    result = {
        "count": float(finite.size),
        "mean": mean,
        "variance": variance,
        "std": std,
        "skewness": skewness,
        "kurtosis": kurtosis,
    }
    result.update({f"q{int(q * 100):02d}": float(np.quantile(finite, q)) for q in quantiles})
    return result


def histogram_density(
    data: np.ndarray,
    bins: int = 64,
    value_range: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return histogram centers and density values for finite samples."""

    finite = np.asarray(data, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return np.array([], dtype=float), np.array([], dtype=float)
    density, edges = np.histogram(finite, bins=bins, range=value_range, density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return centers.astype(float), density.astype(float)
