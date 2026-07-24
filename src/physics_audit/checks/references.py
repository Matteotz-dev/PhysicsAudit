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


def scalar_statistical_comparison(
    metric_name: str,
    candidate: np.ndarray,
    reference: np.ndarray,
    warn_relative_error: float,
    fail_relative_error: float,
) -> CheckResult:
    """Compare scalar histories by distribution-level mean and variance statistics."""

    cand = np.asarray(candidate, dtype=float)
    ref = np.asarray(reference, dtype=float)
    cand = cand[np.isfinite(cand)]
    ref = ref[np.isfinite(ref)]
    if cand.size == 0 or ref.size == 0:
        return result(
            "reference.scalar_statistics",
            "Statistical reference comparison",
            "skip",
            f"{metric_name} is unavailable in candidate or reference",
        )

    ref_mean = float(np.mean(ref))
    cand_mean = float(np.mean(cand))
    ref_std = float(np.std(ref))
    cand_std = float(np.std(cand))
    mean_error = abs(cand_mean - ref_mean) / max(abs(ref_mean), np.finfo(float).eps)
    std_error = abs(cand_std - ref_std) / max(abs(ref_std), np.finfo(float).eps)
    max_error = float(max(mean_error, std_error))

    status = "pass"
    summary = f"{metric_name} statistical relative error is {max_error:.3g}"
    if max_error >= fail_relative_error:
        status = "fail"
    elif max_error >= warn_relative_error:
        status = "warn"
    return result(
        "reference.scalar_statistics",
        "Statistical reference comparison",
        status,  # type: ignore[arg-type]
        summary,
        metrics={
            "relative_mean_error": float(mean_error),
            "relative_std_error": float(std_error),
            "candidate_mean": cand_mean,
            "reference_mean": ref_mean,
            "candidate_std": cand_std,
            "reference_std": ref_std,
        },
        threshold={
            "warn_relative_error": warn_relative_error,
            "fail_relative_error": fail_relative_error,
        },
        evidence={"metric": metric_name},
    )
