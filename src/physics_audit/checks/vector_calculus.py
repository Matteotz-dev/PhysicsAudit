"""Vector-calculus physics checks."""

from __future__ import annotations

import numpy as np

from physics_audit.checks.base import result
from physics_audit.diagnostics.derivatives import spectral_divergence
from physics_audit.models import Trajectory
from physics_audit.results import CheckResult


def incompressibility(traj: Trajectory, rms_warn: float, rms_fail: float) -> CheckResult:
    velocity = traj.get_field("velocity")
    if velocity is None:
        return result(
            "physics.incompressibility",
            "Incompressibility",
            "skip",
            "No velocity field is available",
        )
    if not all(dim in velocity.dimensions for dim in traj.grid.spatial_dimensions):
        return result(
            "physics.incompressibility",
            "Incompressibility",
            "skip",
            "Velocity field does not contain all grid spatial dimensions",
        )
    if velocity.data.shape[-1] != traj.grid.ndim:
        return result(
            "physics.incompressibility",
            "Incompressibility",
            "skip",
            "Velocity component axis does not match grid dimension",
        )
    spatial_axes = tuple(velocity.axis(dim) for dim in traj.grid.spatial_dimensions)
    div = spectral_divergence(velocity.data, spatial_axes, traj.grid.domain_lengths)
    rms = float(np.sqrt(np.mean(div**2)))
    max_abs = float(np.max(np.abs(div)))
    status = "pass"
    summary = f"Incompressibility error RMS is {rms:.3e}"
    if rms >= rms_fail:
        status = "fail"
    elif rms >= rms_warn:
        status = "warn"
    return result(
        "physics.incompressibility",
        "Incompressibility",
        status,  # type: ignore[arg-type]
        summary,
        metrics={"rms_divergence": rms, "max_abs_divergence": max_abs},
        threshold={"rms_warn": rms_warn, "rms_fail": rms_fail},
    )
