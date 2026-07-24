"""Data-integrity checks."""

from __future__ import annotations

import numpy as np

from physics_audit.checks.base import result
from physics_audit.diagnostics.statistics import first_nonfinite_location
from physics_audit.models import Trajectory
from physics_audit.results import CheckResult


def required_fields(traj: Trajectory, required: list[str]) -> CheckResult:
    missing = [name for name in required if name not in traj.fields]
    if missing:
        return result(
            "integrity.required_fields",
            "Required fields",
            "fail",
            f"Missing required fields: {', '.join(missing)}",
            evidence={"missing": missing, "available": sorted(traj.fields)},
            remediation="Check the preset field mapping or simulation output variables.",
        )
    return result(
        "integrity.required_fields",
        "Required fields",
        "pass",
        "All required fields are present",
        metrics={"field_count": len(required)},
    )


def finite_values(traj: Trajectory) -> CheckResult:
    for field in traj.fields.values():
        loc = first_nonfinite_location(field.data)
        if loc is not None:
            return result(
                "integrity.finite_values",
                "Finite values",
                "fail",
                f"Field {field.name} contains a nonfinite value",
                evidence={
                    "field": field.name,
                    "first_location": loc,
                    "dimensions": field.dimensions,
                },
                remediation="Inspect the first failing time and upstream solver logs.",
            )
    return result("integrity.finite_values", "Finite values", "pass", "No NaN or infinite values")


def time_coordinates(traj: Trajectory, expected_final_time: float | None = None) -> CheckResult:
    time = np.asarray(traj.time, dtype=float)
    if time.size == 0:
        return result(
            "integrity.time", "Time coordinates", "fail", "No time coordinates are available"
        )
    if np.any(~np.isfinite(time)):
        return result(
            "integrity.time", "Time coordinates", "fail", "Time contains nonfinite values"
        )
    if time.size > 1 and np.any(np.diff(time) <= 0):
        return result(
            "integrity.time",
            "Time coordinates",
            "fail",
            "Time coordinates are not strictly increasing",
            evidence={"time": time.tolist()},
        )
    if expected_final_time is not None and float(time[-1]) < expected_final_time:
        return result(
            "integrity.time",
            "Time coordinates",
            "warn",
            "Final time is earlier than configured target",
            metrics={"final_time": float(time[-1])},
            threshold={"expected_final_time": float(expected_final_time)},
        )
    return result(
        "integrity.time",
        "Time coordinates",
        "pass",
        "Time coordinates are monotonic",
        metrics={"frames": int(time.size), "final_time": float(time[-1])},
    )


def shape_consistency(traj: Trajectory) -> CheckResult:
    spatial = set(traj.grid.spatial_dimensions)
    issues = []
    for field in traj.fields.values():
        for dim in field.dimensions:
            if dim in spatial and dim in field.coordinates:
                axis = field.axis(dim)
                if len(field.coordinates[dim]) != field.data.shape[axis]:
                    issues.append(
                        {
                            "field": field.name,
                            "dimension": dim,
                            "axis_length": field.data.shape[axis],
                            "coordinate_length": len(field.coordinates[dim]),
                        }
                    )
    if issues:
        return result(
            "integrity.shape_consistency",
            "Shape consistency",
            "fail",
            "At least one coordinate length does not match its array axis",
            evidence={"issues": issues},
        )
    return result(
        "integrity.shape_consistency",
        "Shape consistency",
        "pass",
        "Grid coordinate lengths match field axes",
        metrics={"spatial_dimensions": traj.grid.ndim},
    )


def metadata_required(traj: Trajectory, required: list[str]) -> CheckResult:
    """Warn when configured provenance or physical metadata are absent."""

    if not required:
        return result(
            "integrity.metadata",
            "Metadata",
            "skip",
            "No required metadata keys are configured",
        )
    missing = [key for key in required if key not in traj.metadata]
    if missing:
        return result(
            "integrity.metadata",
            "Metadata",
            "warn",
            f"Missing metadata keys: {', '.join(missing)}",
            evidence={"missing": missing, "available": sorted(traj.metadata)},
            remediation="Preserve simulation config and provenance when writing trajectories.",
        )
    return result(
        "integrity.metadata",
        "Metadata",
        "pass",
        "Required metadata keys are present",
        metrics={"metadata_key_count": len(required)},
    )
