from pathlib import Path

import numpy as np
from scipy.io import netcdf_file

from physics_audit.api import audit


def test_audit_distinguishes_good_blowup_collapse_and_nan(tmp_path: Path):
    good = tmp_path / "good.nc"
    blowup = tmp_path / "blowup.nc"
    collapse = tmp_path / "collapse.nc"
    corrupted = tmp_path / "nan.nc"

    _write_vorticity_fixture(good, amplitudes=[1.0, 0.9, 0.8])
    _write_vorticity_fixture(blowup, amplitudes=[1.0, 10.0, 30.0])
    _write_vorticity_fixture(collapse, amplitudes=[1.0, 0.1, 0.01])
    _write_vorticity_fixture(corrupted, amplitudes=[1.0, np.nan, 1.0])

    good_report = audit(good)
    blowup_report = audit(blowup)
    collapse_report = audit(collapse)
    corrupted_report = audit(corrupted)

    assert good_report.status == "pass"
    assert blowup_report.status == "fail"
    assert collapse_report.status == "fail"
    assert corrupted_report.status == "fail"
    assert "energy" in good_report.metrics
    assert "enstrophy" in good_report.metrics


def test_3d_velocity_preset_computes_energy_and_incompressibility(tmp_path: Path):
    path = tmp_path / "velocity3d.nc"
    _write_velocity_3d_fixture(path)

    report = audit(path, preset="lab-3d-unforced")

    assert report.status == "pass"
    assert "energy" in report.metrics
    assert any(check.check_id == "physics.incompressibility" and check.status == "pass" for check in report.checks)


def _write_vorticity_fixture(path: Path, amplitudes: list[float]) -> None:
    n = 16
    x = np.arange(n, dtype=np.float64) * 2.0 * np.pi / n
    xx, yy = np.meshgrid(x, x, indexing="ij")
    base = np.sin(xx) * np.sin(yy)
    with netcdf_file(path, "w") as ds:
        ds.createDimension("t", len(amplitudes))
        ds.createDimension("x", n)
        ds.createDimension("y", n)
        t_var = ds.createVariable("t", "f8", ("t",))
        x_var = ds.createVariable("x", "f8", ("x",))
        y_var = ds.createVariable("y", "f8", ("y",))
        w_var = ds.createVariable("w", "f8", ("t", "x", "y"))
        t_var[:] = np.arange(len(amplitudes), dtype=np.float64)
        x_var[:] = x
        y_var[:] = x
        w_var[:] = np.stack([amp * base for amp in amplitudes])


def _write_velocity_3d_fixture(path: Path) -> None:
    n = 8
    x = np.arange(n, dtype=np.float64) * 2.0 * np.pi / n
    xx, yy, zz = np.meshgrid(x, x, x, indexing="ij")
    del zz
    u = np.stack([np.sin(yy), np.sin(xx), np.zeros_like(xx)], axis=-1)
    with netcdf_file(path, "w") as ds:
        ds.createDimension("x", n)
        ds.createDimension("y", n)
        ds.createDimension("z", n)
        ds.createDimension("i", 3)
        for dim in ("x", "y", "z"):
            var = ds.createVariable(dim, "f8", (dim,))
            var[:] = x
        i_var = ds.createVariable("i", "i4", ("i",))
        i_var[:] = np.arange(3)
        u_var = ds.createVariable("u", "f8", ("x", "y", "z", "i"))
        u_var[:] = u
