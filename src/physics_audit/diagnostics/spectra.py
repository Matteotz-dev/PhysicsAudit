"""Spectral diagnostics for periodic turbulence fields."""

from __future__ import annotations

import numpy as np


def velocity_from_vorticity_2d(
    vorticity: np.ndarray, domain_lengths: tuple[float, float]
) -> np.ndarray:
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


def kinetic_energy_from_velocity(
    velocity: np.ndarray, spatial_axes: tuple[int, ...], component_axis: int = -1
) -> np.ndarray:
    """Compute 0.5 * spatial mean of squared velocity magnitude."""

    data = np.asarray(velocity)
    component_axis = component_axis if component_axis >= 0 else data.ndim + component_axis
    normalized_spatial_axes = tuple(
        axis if axis >= 0 else data.ndim + axis for axis in spatial_axes
    )
    squared = np.sum(data**2, axis=component_axis)
    adjusted_axes = tuple(
        axis if axis < component_axis else axis - 1 for axis in normalized_spatial_axes
    )
    return 0.5 * np.mean(squared, axis=adjusted_axes)


def enstrophy_2d(vorticity: np.ndarray, spatial_axes: tuple[int, int]) -> np.ndarray:
    """Compute 0.5 * spatial mean of squared 2D scalar vorticity."""

    return 0.5 * np.mean(np.asarray(vorticity) ** 2, axis=spatial_axes)


def isotropic_power_spectrum(
    data: np.ndarray,
    spatial_axes: tuple[int, ...],
    domain_lengths: tuple[float, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Return an isotropically binned mean FFT-power spectrum in 2D or 3D.

    Leading non-spatial axes are averaged before binning. Bins are rounded
    integer wavenumber magnitudes using the physical domain lengths.
    """

    values = np.asarray(data, dtype=float)
    moved = np.moveaxis(values, spatial_axes, tuple(range(-len(spatial_axes), 0)))
    spatial_shape = moved.shape[-len(spatial_axes) :]
    flat = moved.reshape((-1, *spatial_shape))

    power = np.zeros(spatial_shape, dtype=float)
    for sample in flat:
        coeff = np.fft.fftn(sample, axes=tuple(range(sample.ndim)))
        power += np.abs(coeff) ** 2 / float(np.prod(spatial_shape) ** 2)
    power /= float(flat.shape[0])

    grids = [
        np.fft.fftfreq(n, d=length / (2.0 * np.pi * n))
        for n, length in zip(spatial_shape, domain_lengths, strict=True)
    ]
    mesh = np.meshgrid(*grids, indexing="ij")
    radius = np.sqrt(sum(k**2 for k in mesh))
    bins = np.rint(radius).astype(int)
    max_bin = int(bins.max())
    spectrum = np.bincount(bins.ravel(), weights=power.ravel(), minlength=max_bin + 1)
    counts = np.bincount(bins.ravel(), minlength=max_bin + 1)
    populated = counts > 0
    return np.arange(max_bin + 1, dtype=float)[populated], spectrum[populated]


def isotropic_velocity_energy_spectrum(
    velocity: np.ndarray,
    spatial_axes: tuple[int, ...],
    domain_lengths: tuple[float, ...],
    component_axis: int = -1,
) -> tuple[np.ndarray, np.ndarray]:
    """Return an isotropically binned kinetic-energy spectrum.

    Fourier power is computed per velocity component, summed, multiplied by
    `0.5`, and binned by rounded integer wavenumber magnitude. The spectrum sum
    reconstructs `0.5 * mean(|u|^2)` up to floating-point precision.
    """

    values = np.asarray(velocity, dtype=float)
    component_axis = component_axis if component_axis >= 0 else values.ndim + component_axis
    spatial_axes = tuple(axis if axis >= 0 else values.ndim + axis for axis in spatial_axes)
    moved = np.moveaxis(
        values,
        (*spatial_axes, component_axis),
        (*range(-(len(spatial_axes) + 1), -1), -1),
    )
    spatial_shape = moved.shape[-(len(spatial_axes) + 1) : -1]
    component_count = moved.shape[-1]
    flat = moved.reshape((-1, *spatial_shape, component_count))

    power = np.zeros(spatial_shape, dtype=float)
    for sample in flat:
        for component in range(component_count):
            coeff = np.fft.fftn(sample[..., component], axes=tuple(range(len(spatial_shape))))
            power += 0.5 * np.abs(coeff) ** 2 / float(np.prod(spatial_shape) ** 2)
    power /= float(flat.shape[0])

    grids = [
        np.fft.fftfreq(n, d=length / (2.0 * np.pi * n))
        for n, length in zip(spatial_shape, domain_lengths, strict=True)
    ]
    mesh = np.meshgrid(*grids, indexing="ij")
    radius = np.sqrt(sum(k**2 for k in mesh))
    bins = np.rint(radius).astype(int)
    max_bin = int(bins.max())
    spectrum = np.bincount(bins.ravel(), weights=power.ravel(), minlength=max_bin + 1)
    counts = np.bincount(bins.ravel(), minlength=max_bin + 1)
    populated = counts > 0
    return np.arange(max_bin + 1, dtype=float)[populated], spectrum[populated]
