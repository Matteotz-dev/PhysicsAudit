"""Spectral diagnostic checks."""

from __future__ import annotations

import numpy as np

from physics_audit.checks.base import result
from physics_audit.diagnostics.spectra import (
    isotropic_velocity_energy_spectrum,
    velocity_from_vorticity_2d,
)
from physics_audit.models import Trajectory
from physics_audit.results import CheckResult


def energy_spectrum(traj: Trajectory) -> tuple[CheckResult, dict[str, np.ndarray]]:
    """Compute a dimension-aware isotropically binned spectrum."""

    vorticity = traj.get_field("vorticity")
    velocity = traj.get_field("velocity")
    if vorticity is None and velocity is None:
        return (
            result(
                "spectral.energy_spectrum",
                "Energy spectrum",
                "skip",
                "No spectral field is available",
            ),
            {},
        )

    if vorticity is not None and traj.grid.ndim == 2:
        spatial_axes = tuple(vorticity.axis(dim) for dim in traj.grid.spatial_dimensions)
        omega = np.asarray(vorticity.data, dtype=float)
        velocity_data = velocity_from_vorticity_2d(
            np.moveaxis(omega, spatial_axes, (-2, -1)),
            (traj.grid.domain_lengths[0], traj.grid.domain_lengths[1]),
        )
        wave_numbers, spectrum = isotropic_velocity_energy_spectrum(
            velocity_data,
            spatial_axes=(-3, -2),
            domain_lengths=traj.grid.domain_lengths,
            component_axis=-1,
        )
        return _spectrum_result(traj, "vorticity", wave_numbers, spectrum)

    field_name = "velocity"
    field = velocity
    if field is None:
        return (
            result(
                "spectral.energy_spectrum",
                "Energy spectrum",
                "skip",
                "No velocity field is available for an energy spectrum",
            ),
            {},
        )
    if not all(dim in field.dimensions for dim in traj.grid.spatial_dimensions):
        return (
            result(
                "spectral.energy_spectrum",
                "Energy spectrum",
                "skip",
                f"Field {field_name} does not contain all spatial dimensions",
            ),
            {},
        )

    spatial_axes = tuple(field.axis(dim) for dim in traj.grid.spatial_dimensions)
    data = np.asarray(field.data, dtype=float)
    if data.shape[-1] != traj.grid.ndim:
        return (
            result(
                "spectral.energy_spectrum",
                "Energy spectrum",
                "skip",
                "Velocity component axis does not match grid dimension",
            ),
            {},
        )
    wave_numbers, spectrum = isotropic_velocity_energy_spectrum(
        data,
        spatial_axes=spatial_axes,
        domain_lengths=traj.grid.domain_lengths,
        component_axis=-1,
    )
    return _spectrum_result(traj, field_name, wave_numbers, spectrum)


def _spectrum_result(
    traj: Trajectory,
    field_name: str,
    wave_numbers: np.ndarray,
    spectrum: np.ndarray,
) -> tuple[CheckResult, dict[str, np.ndarray]]:
    if spectrum.size == 0:
        return (
            result(
                "spectral.energy_spectrum",
                "Energy spectrum",
                "skip",
                "Spectrum has no populated bins",
            ),
            {},
        )
    total_power = float(np.sum(spectrum))
    status = "pass"
    summary = f"Computed {traj.grid.ndim}D isotropic kinetic-energy spectrum"
    if np.any(spectrum < -1.0e-12) or not np.isfinite(total_power):
        status = "fail"
        summary = "Spectrum contains invalid power values"
    return (
        result(
            "spectral.energy_spectrum",
            "Energy spectrum",
            status,  # type: ignore[arg-type]
            summary,
            metrics={"bins": int(spectrum.size), "total_energy_from_spectrum": total_power},
            evidence={
                "field": field_name,
                "normalization": "0.5 * summed component FFT power, binned by |k|",
            },
        ),
        {"spectrum_k": wave_numbers, "spectrum_power": spectrum},
    )


def spectral_pileup(
    spectrum: np.ndarray,
    upper_k_fraction: float,
    warn_ratio: float,
    fail_ratio: float,
) -> CheckResult:
    """Flag excess power in the highest configured fraction of spectral bins."""

    values = np.asarray(spectrum, dtype=float)
    if values.size < 4 or not np.all(np.isfinite(values)):
        return result(
            "spectral.pileup",
            "High-wavenumber pile-up",
            "skip",
            "Spectrum is unavailable or too small for pile-up detection",
        )
    count = max(1, int(np.ceil(values.size * upper_k_fraction)))
    high = float(np.sum(values[-count:]))
    low_mid = float(np.sum(values[:-count]))
    fraction = high / max(high + low_mid, np.finfo(float).eps)
    expected_high = low_mid / max(values.size - count, 1) * count
    ratio = high / max(expected_high, np.finfo(float).eps)
    status = "pass"
    summary = f"High-k power fraction is {fraction:.3g}"
    if ratio >= fail_ratio:
        status = "fail"
        summary = f"High-k pile-up ratio is {ratio:.3g}"
    elif ratio >= warn_ratio:
        status = "warn"
        summary = f"High-k pile-up ratio is {ratio:.3g}"
    return result(
        "spectral.pileup",
        "High-wavenumber pile-up",
        status,  # type: ignore[arg-type]
        summary,
        metrics={"high_k_fraction": fraction, "high_k_ratio": ratio, "high_k_bins": count},
        threshold={
            "upper_k_fraction": upper_k_fraction,
            "warn_ratio": warn_ratio,
            "fail_ratio": fail_ratio,
        },
    )
