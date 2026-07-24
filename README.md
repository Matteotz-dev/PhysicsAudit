# PhysicsAudit

PhysicsAudit is a deterministic validation framework for numerical simulation
trajectories. The first vertical slice targets Grigoriev lab JAX-CFD NetCDF
outputs while keeping the canonical interface dimension-aware for 2D, 3D, and
later solver adapters.

```bash
physics-audit run DATASET --preset lab-2d-decaying --output audit_report/
```

The current implementation reports:

- required fields and coordinates;
- finite values;
- monotonic time coordinates and expected final time when configured;
- vorticity-based kinetic energy and enstrophy;
- velocity-based kinetic energy in any configured spatial dimension;
- spectral incompressibility for 2D/3D velocity fields;
- 2D/3D isotropic spectrum summaries and high-wavenumber pile-up checks;
- magnitude blow-up;
- unexpected collapse or die-down;
- transparent stationarity checks for forced-run presets;
- finite-sample moments and histogram summaries for configured fields;
- metadata/provenance warnings;
- reduced and explicit 2D/3D tensor trace and symmetry checks for `R`;
- structural `q` representation checks for reduced trace-free tensor storage;
- aligned and statistical scalar-history reference comparisons;
- batch auditing for sweep directories;
- NetCDF/Xarray, optional Zarr, and labelled NumPy `.npz` inputs;
- structured JSON output.

The package is laid out as a GitHub-ready Python project using `src/`,
`pytest`, and `ruff`. Tests are split so individual files or individual test
cases can be run directly:

```bash
pytest tests/unit/test_spectral_2d.py::test_energy_matches_known_fourier_mode
```

The 3D preset is available as:

```bash
physics-audit run data_000.nc --preset lab-3d-unforced
```

Reference comparison is available as:

```bash
physics-audit compare candidate.nc reference.nc --preset lab-2d-decaying
```

For chaotic trajectories that should match statistically rather than
pointwise:

```bash
physics-audit compare candidate.nc reference.nc \
    --preset lab-2d-forced \
    --mode statistical
```

Batch screening is available as:

```bash
physics-audit batch "runs/**/*.nc" --preset lab-2d-forced --output batch_report/
```

Batch reports include `summary.md`, `summary.json`, and `summary.csv`.

## Reports

`physics-audit run` writes:

```text
audit_report/
├── summary.json
├── report.html
├── report.md
├── metrics.csv
├── figures/
├── figures.json
└── provenance.json
```

Metric history plots are written under `figures/` and linked from the Markdown
and HTML reports.

## NumPy Archives

For synthetic tests or custom solver exports, use a labelled `.npz` archive:

```python
np.savez(
    "trajectory.npz",
    time=time,
    x=x,
    y=y,
    w=vorticity,
    attr_nu=np.array(1.0e-4),
    attr_dt=np.array(1.0),
)
```

Then use a YAML config with:

```yaml
adapter:
  type: numpy
fields:
  vorticity: w
```

## Zarr Stores

Zarr loading is optional:

```bash
pip install "physics-audit[zarr]"
physics-audit run trajectory.zarr --config audit.yaml
```

Use `adapter.type: zarr` in the YAML config.

## Lab Data Contract

See `docs/lab_data_contract.md` for the observed initial trajectory contract.

## Current Calibration Status

The built-in thresholds are conservative first-pass values. They are suitable
for catching NaNs, obvious blow-up, obvious collapse, tensor-constraint
violations, and high-k pile-up in small fixtures. Production thresholds should
be recalibrated with labelled good, failed, died-down, and under-resolved lab
runs before being treated as final scientific criteria.
