import numpy as np

from physics_audit.diagnostics.spectra import (
    enstrophy_2d,
    kinetic_energy_from_velocity,
    velocity_from_vorticity_2d,
)


def test_energy_matches_known_fourier_mode():
    n = 32
    x = np.arange(n) * 2.0 * np.pi / n
    y = np.arange(n) * 2.0 * np.pi / n
    xx, yy = np.meshgrid(x, y, indexing="ij")
    psi = np.sin(xx) * np.sin(yy)
    omega = 2.0 * psi

    velocity = velocity_from_vorticity_2d(omega, (2.0 * np.pi, 2.0 * np.pi))
    energy = kinetic_energy_from_velocity(velocity, spatial_axes=(0, 1))

    assert np.isclose(float(energy), 0.25, atol=1.0e-12)


def test_enstrophy_uses_half_spatial_mean_vorticity_squared():
    omega = np.array([[1.0, 2.0], [3.0, 4.0]])

    assert np.isclose(float(enstrophy_2d(omega, spatial_axes=(0, 1))), 3.75)
