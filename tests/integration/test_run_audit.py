from pathlib import Path

import numpy as np
from click.testing import CliRunner
from scipy.io import netcdf_file

from physics_audit.api import audit, compare
from physics_audit.cli import main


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
    assert "spectrum_power" in good_report.metrics
    assert "vorticity_histogram_density" in good_report.metrics


def test_3d_velocity_preset_computes_energy_and_incompressibility(tmp_path: Path):
    path = tmp_path / "velocity3d.nc"
    _write_velocity_3d_fixture(path)

    report = audit(path, preset="lab-3d-unforced")

    assert report.status == "pass"
    assert "energy" in report.metrics
    assert any(
        check.check_id == "physics.incompressibility" and check.status == "pass"
        for check in report.checks
    )


def test_compare_and_batch_commands_write_reports(tmp_path: Path):
    candidate = tmp_path / "candidate.nc"
    reference = tmp_path / "reference.nc"
    _write_vorticity_fixture(candidate, amplitudes=[1.0, 0.9, 0.8])
    _write_vorticity_fixture(reference, amplitudes=[1.0, 0.9, 0.8])

    comparison = compare(candidate, reference)
    assert comparison.status == "pass"
    assert any(check.check_id == "reference.scalar_history" for check in comparison.checks)

    runner = CliRunner()
    result = runner.invoke(
        main,
        [
            "batch",
            str(tmp_path / "*.nc"),
            "--output",
            str(tmp_path / "batch_report"),
        ],
    )

    assert result.exit_code == 0
    assert (tmp_path / "batch_report" / "summary.md").exists()
    assert (tmp_path / "batch_report" / "summary.json").exists()
    assert (tmp_path / "batch_report" / "summary.csv").exists()


def test_statistical_compare_mode_uses_distribution_statistics(tmp_path: Path):
    candidate = tmp_path / "candidate.nc"
    reference = tmp_path / "reference.nc"
    _write_vorticity_fixture(candidate, amplitudes=[0.9, 1.0, 1.1])
    _write_vorticity_fixture(reference, amplitudes=[1.1, 0.9, 1.0])

    runner = CliRunner()
    result = runner.invoke(
        main,
        [
            "compare",
            str(candidate),
            str(reference),
            "--mode",
            "statistical",
            "--output",
            str(tmp_path / "comparison_report"),
        ],
    )

    assert result.exit_code == 0
    assert "statistical relative error" in result.output


def test_run_command_writes_json_markdown_html_metrics_and_figures(tmp_path: Path):
    dataset = tmp_path / "good.nc"
    output = tmp_path / "audit_report"
    _write_vorticity_fixture(dataset, amplitudes=[1.0, 0.9, 0.8])

    runner = CliRunner()
    result = runner.invoke(
        main,
        [
            "run",
            str(dataset),
            "--output",
            str(output),
        ],
    )

    assert result.exit_code == 0
    assert (output / "summary.json").exists()
    assert (output / "report.md").exists()
    assert (output / "report.html").exists()
    assert (output / "metrics.csv").exists()
    assert (output / "provenance.json").exists()
    assert (output / "figures" / "energy.png").exists()


def test_numpy_npz_adapter_audits_2d_vorticity(tmp_path: Path):
    dataset = tmp_path / "good.npz"
    config = tmp_path / "npz.yaml"
    n = 16
    x = np.arange(n, dtype=np.float64) * 2.0 * np.pi / n
    xx, yy = np.meshgrid(x, x, indexing="ij")
    base = np.sin(xx) * np.sin(yy)
    np.savez(
        dataset,
        time=np.arange(3, dtype=np.float64),
        x=x,
        y=x,
        w=np.stack([amp * base for amp in [1.0, 0.9, 0.8]]),
        attr_nu=np.array(1.0e-4),
        attr_dt=np.array(1.0),
    )
    config.write_text(
        """
name: npz_2d_decaying
adapter:
  type: numpy
fields:
  vorticity: w
metadata:
  domain_length: 6.283185307179586
  spatial_dimensions: 2
  periodic: true
checks:
  required_fields:
    fields: [vorticity]
  metadata:
    required: [nu, dt]
  blowup:
    relative_growth_warn: 5.0
    relative_growth_fail: 20.0
  collapse:
    final_relative_warn: 0.2
    final_relative_fail: 0.05
  spectral_pileup:
    upper_k_fraction: 0.15
    warn_ratio: 3.0
    fail_ratio: 8.0
"""
    )

    report = audit(dataset, preset=config)

    assert report.status == "pass"
    assert report.provenance["metadata"]["source_format"] == "npz"
    assert "energy" in report.metrics


def _write_vorticity_fixture(path: Path, amplitudes: list[float]) -> None:
    n = 16
    x = np.arange(n, dtype=np.float64) * 2.0 * np.pi / n
    xx, yy = np.meshgrid(x, x, indexing="ij")
    base = np.sin(xx) * np.sin(yy)
    with netcdf_file(path, "w") as ds:
        ds.nu = 1.0e-4
        ds.dt = 1.0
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
        ds.nu = 1.0e-4
        ds.dt = 1.0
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
