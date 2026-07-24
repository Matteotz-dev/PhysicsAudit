"""Turbulence scalar diagnostics."""

from __future__ import annotations

import numpy as np

from physics_audit.checks.base import result
from physics_audit.diagnostics.spectra import (
    enstrophy_2d,
    kinetic_energy_from_velocity,
    velocity_from_vorticity_2d,
)
from physics_audit.models import Field, Trajectory
from physics_audit.results import CheckResult


def energy_enstrophy(traj: Trajectory) -> tuple[CheckResult, dict[str, np.ndarray]]:
    vorticity = traj.get_field("vorticity")
    velocity = traj.get_field("velocity")
    metrics: dict[str, np.ndarray] = {}

    if vorticity is not None and traj.grid.ndim == 2:
        spatial_axes = tuple(vorticity.axis(dim) for dim in traj.grid.spatial_dimensions)
        if len(spatial_axes) != 2:
            return _skip_energy(), metrics
        omega = np.asarray(vorticity.data)
        velocity_data = velocity_from_vorticity_2d(
            np.moveaxis(omega, spatial_axes, (-2, -1)),
            (traj.grid.domain_lengths[0], traj.grid.domain_lengths[1]),
        )
        energy = kinetic_energy_from_velocity(velocity_data, spatial_axes=(-3, -2))
        enstrophy = enstrophy_2d(omega, spatial_axes=spatial_axes)  # type: ignore[arg-type]
        metrics["energy"] = np.atleast_1d(energy)
        metrics["enstrophy"] = np.atleast_1d(enstrophy)
        return (
            result(
                "turbulence.energy_enstrophy",
                "Energy and enstrophy",
                "pass",
                "Computed 2D energy and enstrophy from vorticity",
                metrics={
                    "energy_initial": float(np.ravel(energy)[0]),
                    "energy_final": float(np.ravel(energy)[-1]),
                    "enstrophy_initial": float(np.ravel(enstrophy)[0]),
                    "enstrophy_final": float(np.ravel(enstrophy)[-1]),
                },
                evidence={"definition": "E=0.5*mean(|u|^2), Z=0.5*mean(w^2)"},
            ),
            metrics,
        )

    if velocity is not None:
        maybe = _velocity_energy(traj, velocity)
        if maybe is not None:
            energy = maybe
            metrics["energy"] = np.atleast_1d(energy)
            return (
                result(
                    "turbulence.energy_enstrophy",
                    "Energy and enstrophy",
                    "pass",
                    f"Computed {traj.grid.ndim}D kinetic energy from velocity; "
                    "enstrophy unavailable",
                    metrics={
                        "energy_initial": float(np.ravel(energy)[0]),
                        "energy_final": float(np.ravel(energy)[-1]),
                    },
                    evidence={"definition": "E=0.5*mean(|u|^2)"},
                ),
                metrics,
            )
    return _skip_energy(), metrics


def _skip_energy() -> CheckResult:
    return result(
        "turbulence.energy_enstrophy",
        "Energy and enstrophy",
        "skip",
        "No supported velocity or 2D vorticity field is available",
    )


def _velocity_energy(traj: Trajectory, velocity: Field) -> np.ndarray | None:
    if not all(dim in velocity.dimensions for dim in traj.grid.spatial_dimensions):
        return None
    spatial_axes = tuple(velocity.axis(dim) for dim in traj.grid.spatial_dimensions)
    component_axis = velocity.data.ndim - 1
    if velocity.data.shape[component_axis] != traj.grid.ndim:
        return None
    return kinetic_energy_from_velocity(velocity.data, spatial_axes, component_axis)
