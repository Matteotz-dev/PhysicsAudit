"""Spectral diagnostics for periodic turbulence fields."""

from __future__ import annotations

import numpy as np


def velocity_from_vorticity_2d(vorticity: np.ndarray, domain_lengths: tuple[float, float]) -> np.ndarray:
    """Reconstruct incompressible 2D velocity from scalar vorticity.

    Uses omega = d_x v - d_y u and u = d_y psi, v = -d_x psi with
    laplacian(psi) = -omega. The input may include leading non-spatial axes;
    the last two axes are interpreted as x and y.
    """

    omega = np.asarray(vorticity)
    nx, ny = omega.shape[-2:]
    lx, ly = domain_lengths
    kx = 2.0 * np.pi * np.fft.fftfreq(nx, d=lx / nx)
    ky = 2.0 * np.pi * np.fft.fftfreq(ny, d=ly / ny)
    kx_grid, ky_grid = np.meshgrid(kx, ky, indexing="ij")
    laplace = -(kx_grid**2 + ky_grid**2)
    omega_hat = np.fft.fftn(omega, axes=(-2, -1))
    psi_hat = np.zeros_like(omega_hat, dtype=np.complex128)
    nonzero = laplace != 0.0
    psi_hat[..., nonzero] = omega_hat[..., nonzero] / laplace[nonzero]
    u_hat = 1j * ky_grid * psi_hat
    v_hat = -1j * kx_grid * psi_hat
    u = np.real(np.fft.ifftn(u_hat, axes=(-2, -1)))
    v = np.real(np.fft.ifftn(v_hat, axes=(-2, -1)))
    return np.stack([u, v], axis=-1)


def kinetic_energy_from_velocity(velocity: np.ndarray, spatial_axes: tuple[int, ...], component_axis: int = -1) -> np.ndarray:
    """Compute 0.5 * spatial mean of squared velocity magnitude."""

    data = np.asarray(velocity)
    component_axis = component_axis if component_axis >= 0 else data.ndim + component_axis
    normalized_spatial_axes = tuple(axis if axis >= 0 else data.ndim + axis for axis in spatial_axes)
    squared = np.sum(data**2, axis=component_axis)
    adjusted_axes = tuple(
        axis if axis < component_axis else axis - 1 for axis in normalized_spatial_axes
    )
    return 0.5 * np.mean(squared, axis=adjusted_axes)


def enstrophy_2d(vorticity: np.ndarray, spatial_axes: tuple[int, int]) -> np.ndarray:
    """Compute 0.5 * spatial mean of squared 2D scalar vorticity."""

    return 0.5 * np.mean(np.asarray(vorticity) ** 2, axis=spatial_axes)
