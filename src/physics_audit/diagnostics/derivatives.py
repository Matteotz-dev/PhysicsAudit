"""Periodic spectral derivative diagnostics."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def periodic_wavenumbers(
    shape: tuple[int, ...], domain_lengths: tuple[float, ...]
) -> list[np.ndarray]:
    """Return angular wavenumber vectors for a periodic Cartesian grid."""

    return [
        2.0 * np.pi * np.fft.fftfreq(n, d=length / n)
        for n, length in zip(shape, domain_lengths, strict=True)
    ]


def spectral_divergence(
    velocity: ArrayLike, spatial_axes: tuple[int, ...], domain_lengths: tuple[float, ...]
) -> np.ndarray:
    """Compute divergence of a real periodic velocity field.

    The velocity component axis is expected to be the last axis. The derivative
    convention is angular-wavenumber Fourier differentiation on the supplied
    periodic domain lengths.
    """

    data = np.asarray(velocity)
    ndim = len(spatial_axes)
    if data.shape[-1] != ndim:
        raise ValueError(f"velocity component count {data.shape[-1]} does not match ndim {ndim}")

    moved = np.moveaxis(data, spatial_axes, tuple(range(ndim)))
    leading_shape = moved.shape[ndim:-1]
    flat = moved.reshape((*moved.shape[:ndim], -1, ndim))
    wave_vectors = periodic_wavenumbers(tuple(moved.shape[:ndim]), domain_lengths)
    mesh = np.meshgrid(*wave_vectors, indexing="ij")
    divergence = np.zeros(flat.shape[:-1], dtype=np.complex128)
    for component in range(ndim):
        field_hat = np.fft.fftn(flat[..., component], axes=tuple(range(ndim)))
        divergence += np.fft.ifftn(
            1j * mesh[component][(...,) + (None,)] * field_hat, axes=tuple(range(ndim))
        )
    real = np.real(divergence).reshape((*moved.shape[:ndim], *leading_shape))
    if leading_shape:
        return np.moveaxis(real, tuple(range(ndim)), spatial_axes)
    return real
