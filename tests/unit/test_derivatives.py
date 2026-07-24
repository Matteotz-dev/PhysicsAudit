import numpy as np

from physics_audit.diagnostics.derivatives import spectral_divergence


def test_spectral_divergence_detects_incompressible_3d_field():
    n = 16
    x = np.arange(n) * 2.0 * np.pi / n
    y = np.arange(n) * 2.0 * np.pi / n
    z = np.arange(n) * 2.0 * np.pi / n
    xx, yy, zz = np.meshgrid(x, y, z, indexing="ij")
    del zz
    u = np.stack([np.sin(yy), np.sin(xx), np.zeros_like(xx)], axis=-1)

    divergence = spectral_divergence(u, spatial_axes=(0, 1, 2), domain_lengths=(2.0 * np.pi,) * 3)

    assert np.max(np.abs(divergence)) < 1.0e-12
