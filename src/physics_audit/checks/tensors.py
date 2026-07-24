"""Tensor structure checks."""

from __future__ import annotations

import numpy as np

from physics_audit.checks.base import result
from physics_audit.diagnostics.tensors import reduced_2d_trace_free_tensor
from physics_audit.models import Trajectory
from physics_audit.results import CheckResult


def trace_free_2d_reduced(traj: Trajectory, field_name: str, warn_tolerance: float, fail_tolerance: float) -> CheckResult:
    field = traj.get_field(field_name)
    if field is None:
        return result("tensor.trace_free", "Trace-free tensor", "skip", f"Field {field_name} is unavailable")
    if field.data.shape[-1] not in (2, 3):
        return result(
            "tensor.trace_free",
            "Trace-free tensor",
            "skip",
            "Only reduced 2D tensor fields with 2 or 3 components are supported",
        )
    tensor = reduced_2d_trace_free_tensor(field.data)
    trace = np.trace(tensor, axis1=-2, axis2=-1)
    max_abs = float(np.max(np.abs(trace)))
    status = "pass"
    if max_abs >= fail_tolerance:
        status = "fail"
    elif max_abs >= warn_tolerance:
        status = "warn"
    return result(
        "tensor.trace_free",
        "Trace-free tensor",
        status,  # type: ignore[arg-type]
        f"Maximum absolute trace is {max_abs:.3e}",
        metrics={"max_abs_trace": max_abs},
        threshold={"warn_tolerance": warn_tolerance, "fail_tolerance": fail_tolerance},
        evidence={"field": field_name},
    )
