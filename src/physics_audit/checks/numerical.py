"""Generic numerical-failure checks."""

from __future__ import annotations

import numpy as np

from physics_audit.checks.base import result
from physics_audit.diagnostics.statistics import final_to_initial_ratio, normalized_growth_ratio
from physics_audit.results import CheckResult


def blowup(
    history_name: str, history: np.ndarray, warn_ratio: float, fail_ratio: float
) -> CheckResult:
    ratio = normalized_growth_ratio(np.asarray(history))
    if not np.isfinite(ratio):
        return result(
            "numerical.blowup",
            "Magnitude blow-up",
            "skip",
            f"{history_name} history is unavailable or nonfinite",
        )
    status = "pass"
    summary = f"{history_name} remains bounded"
    if ratio >= fail_ratio:
        status = "fail"
        summary = f"{history_name} grew by {ratio:.3g}x"
    elif ratio >= warn_ratio:
        status = "warn"
        summary = f"{history_name} grew by {ratio:.3g}x"
    return result(
        "numerical.blowup",
        "Magnitude blow-up",
        status,  # type: ignore[arg-type]
        summary,
        metrics={"max_to_initial_ratio": ratio},
        threshold={"warn_ratio": warn_ratio, "fail_ratio": fail_ratio},
    )


def collapse(
    history_name: str, history: np.ndarray, warn_ratio: float, fail_ratio: float
) -> CheckResult:
    ratio = final_to_initial_ratio(np.asarray(history))
    if not np.isfinite(ratio):
        return result(
            "numerical.collapse",
            "Collapse or die-down",
            "skip",
            f"{history_name} history is unavailable or nonfinite",
        )
    status = "pass"
    summary = f"{history_name} does not collapse"
    if ratio <= fail_ratio:
        status = "fail"
        summary = f"{history_name} collapsed to {ratio:.3g} of its initial value"
    elif ratio <= warn_ratio:
        status = "warn"
        summary = f"{history_name} dropped to {ratio:.3g} of its initial value"
    return result(
        "numerical.collapse",
        "Collapse or die-down",
        status,  # type: ignore[arg-type]
        summary,
        metrics={"final_to_initial_ratio": ratio},
        threshold={"warn_ratio": warn_ratio, "fail_ratio": fail_ratio},
    )
