"""Statistical checks."""

from __future__ import annotations

import numpy as np

from physics_audit.checks.base import result
from physics_audit.results import CheckResult


def stationarity(
    history_name: str,
    history: np.ndarray,
    time: np.ndarray,
    window_count: int,
    relative_mean_tolerance: float,
    trend_tolerance: float,
) -> CheckResult:
    """Check stationarity with explicit tail-window means and a linear trend."""

    values = np.asarray(history, dtype=float)
    times = np.asarray(time, dtype=float)
    if values.size < max(6, window_count * 2) or times.size != values.size:
        return result(
            "statistics.stationarity",
            "Statistical stationarity",
            "skip",
            f"{history_name} history is too short for stationarity detection",
        )
    tail = values[values.size // 2 :]
    tail_time = times[times.size // 2 :]
    means = np.array([np.mean(window) for window in np.array_split(tail, window_count)])
    mean_scale = max(abs(float(np.mean(tail))), float(np.std(tail)), np.finfo(float).eps)
    relative_span = float((np.max(means) - np.min(means)) / mean_scale)
    if tail_time[-1] == tail_time[0]:
        normalized_trend = 0.0
    else:
        slope = float(np.polyfit(tail_time, tail, deg=1)[0])
        normalized_trend = abs(slope) * float(tail_time[-1] - tail_time[0]) / mean_scale
    status = "pass"
    summary = f"{history_name} is stationary by window-mean test"
    if relative_span > relative_mean_tolerance or normalized_trend > trend_tolerance:
        status = "warn"
        summary = f"{history_name} is not clearly stationary"
    return result(
        "statistics.stationarity",
        "Statistical stationarity",
        status,  # type: ignore[arg-type]
        summary,
        metrics={
            "relative_window_mean_span": relative_span,
            "normalized_trend": normalized_trend,
            "transient_end_time": float(tail_time[0]),
        },
        threshold={
            "relative_mean_tolerance": relative_mean_tolerance,
            "trend_tolerance": trend_tolerance,
            "window_count": window_count,
        },
        evidence={"history": history_name},
    )
