"""Tensor structure checks."""

from __future__ import annotations

import numpy as np

from physics_audit.checks.base import result
from physics_audit.diagnostics.tensors import reduced_2d_trace_free_tensor
from physics_audit.models import Trajectory
from physics_audit.results import CheckResult


def trace_free_2d_reduced(
    traj: Trajectory, field_name: str, warn_tolerance: float, fail_tolerance: float
) -> CheckResult:
    field = traj.get_field(field_name)
    if field is None:
        return result(
            "tensor.trace_free", "Trace-free tensor", "skip", f"Field {field_name} is unavailable"
        )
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


def tensor_trace(
    traj: Trajectory,
    field_name: str,
    warn_tolerance: float,
    fail_tolerance: float,
) -> CheckResult:
    """Check trace-free structure for explicit or reduced 2D/3D tensors."""

    field = traj.get_field(field_name)
    if field is None:
        return result(
            "tensor.trace_free", "Trace-free tensor", "skip", f"Field {field_name} is unavailable"
        )
    tensor = _as_tensor(field.data, traj.grid.ndim)
    if tensor is None:
        return result(
            "tensor.trace_free",
            "Trace-free tensor",
            "skip",
            f"Field {field_name} cannot be interpreted as a {traj.grid.ndim}D tensor",
        )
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
        evidence={"field": field_name, "tensor_shape": tensor.shape[-2:]},
    )


def tensor_symmetry(
    traj: Trajectory,
    field_name: str,
    warn_tolerance: float,
    fail_tolerance: float,
) -> CheckResult:
    """Check tensor symmetry for explicit or reduced component storage."""

    field = traj.get_field(field_name)
    if field is None:
        return result(
            "tensor.symmetry", "Tensor symmetry", "skip", f"Field {field_name} is unavailable"
        )
    tensor = _as_tensor(field.data, traj.grid.ndim)
    if tensor is None:
        return result(
            "tensor.symmetry",
            "Tensor symmetry",
            "skip",
            f"Field {field_name} cannot be interpreted as a {traj.grid.ndim}D tensor",
        )
    residual = tensor - np.swapaxes(tensor, -1, -2)
    max_abs = float(np.max(np.abs(residual)))
    status = "pass"
    if max_abs >= fail_tolerance:
        status = "fail"
    elif max_abs >= warn_tolerance:
        status = "warn"
    return result(
        "tensor.symmetry",
        "Tensor symmetry",
        status,  # type: ignore[arg-type]
        f"Maximum antisymmetric residual is {max_abs:.3e}",
        metrics={"max_abs_antisymmetric_residual": max_abs},
        threshold={"warn_tolerance": warn_tolerance, "fail_tolerance": fail_tolerance},
        evidence={"field": field_name, "tensor_shape": tensor.shape[-2:]},
    )


def representation_consistency(
    traj: Trajectory,
    field_name: str,
    warn_tolerance: float,
    fail_tolerance: float,
) -> CheckResult:
    """Audit reduced latent tensor storage after reconstruction to physical tensor form."""

    field = traj.get_field(field_name)
    if field is None:
        return result(
            "tensor.representation_consistency",
            "Tensor representation consistency",
            "skip",
            f"Field {field_name} is unavailable",
        )
    tensor = _as_tensor(field.data, traj.grid.ndim)
    if tensor is None:
        return result(
            "tensor.representation_consistency",
            "Tensor representation consistency",
            "skip",
            f"Field {field_name} cannot be reconstructed as a {traj.grid.ndim}D tensor",
            evidence={"field": field_name, "shape": field.data.shape},
        )
    trace = np.trace(tensor, axis1=-2, axis2=-1)
    antisymmetric = tensor - np.swapaxes(tensor, -1, -2)
    max_abs_trace = float(np.max(np.abs(trace)))
    max_abs_antisymmetric = float(np.max(np.abs(antisymmetric)))
    residual = max(max_abs_trace, max_abs_antisymmetric)
    status = "pass"
    if residual >= fail_tolerance:
        status = "fail"
    elif residual >= warn_tolerance:
        status = "warn"
    return result(
        "tensor.representation_consistency",
        "Tensor representation consistency",
        status,  # type: ignore[arg-type]
        f"{field_name} reconstructs with residual {residual:.3e}",
        metrics={
            "max_abs_trace": max_abs_trace,
            "max_abs_antisymmetric_residual": max_abs_antisymmetric,
        },
        threshold={"warn_tolerance": warn_tolerance, "fail_tolerance": fail_tolerance},
        evidence={"field": field_name, "tensor_shape": tensor.shape[-2:]},
    )


def _as_tensor(data: np.ndarray, ndim: int) -> np.ndarray | None:
    values = np.asarray(data)
    if values.ndim >= 2 and values.shape[-2:] == (ndim, ndim):
        return values
    if ndim == 2 and values.shape[-1] in (2, 3):
        return reduced_2d_trace_free_tensor(values)
    if ndim == 3 and values.shape[-1] == 6:
        xx, yy, zz, xy, xz, yz = np.moveaxis(values, -1, 0)
        return np.stack(
            [
                np.stack([xx, xy, xz], axis=-1),
                np.stack([xy, yy, yz], axis=-1),
                np.stack([xz, yz, zz], axis=-1),
            ],
            axis=-2,
        )
    if ndim == 3 and values.shape[-1] == 5:
        xx, yy, xy, xz, yz = np.moveaxis(values, -1, 0)
        zz = -(xx + yy)
        return np.stack(
            [
                np.stack([xx, xy, xz], axis=-1),
                np.stack([xy, yy, yz], axis=-1),
                np.stack([xz, yz, zz], axis=-1),
            ],
            axis=-2,
        )
    return None
