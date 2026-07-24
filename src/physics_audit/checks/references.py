"""Reference comparison checks."""

from __future__ import annotations

import numpy as np

from physics_audit.checks.base import result
from physics_audit.results import CheckResult


def scalar_history_comparison(
    metric_name: str,
    candidate: np.ndarray,
    reference: np.ndarray,
    warn_relative_error: float,
    fail_relative_error: float,
) -> CheckResult:
    """Compare aligned scalar histories by relative RMS error."""

    cand = np.asarray(candidate, dtype=float)
    ref = np.asarray(reference, dtype=float)
    if cand.size == 0 or ref.size == 0:
        return result(
            "reference.scalar_history",
            "Reference comparison",
            "skip",
            f"{metric_name} is unavailable in candidate or reference",
        )
    n = min(cand.size, ref.size)
    cand = cand[:n]
    ref = ref[:n]
    denom = max(float(np.sqrt(np.mean(ref**2))), np.finfo(float).eps)
    relative_rmse = float(np.sqrt(np.mean((cand - ref) ** 2)) / denom)
    status = "pass"
    summary = f"{metric_name} relative RMSE is {relative_rmse:.3g}"
    if relative_rmse >= fail_relative_error:
        status = "fail"
    elif relative_rmse >= warn_relative_error:
        status = "warn"
    return result(
        "reference.scalar_history",
        "Reference comparison",
        status,  # type: ignore[arg-type]
        summary,
        metrics={"relative_rmse": relative_rmse, "aligned_samples": n},
        threshold={
            "warn_relative_error": warn_relative_error,
            "fail_relative_error": fail_relative_error,
        },
        evidence={"metric": metric_name},
    )
