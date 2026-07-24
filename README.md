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
- magnitude blow-up;
- unexpected collapse or die-down;
- reduced 2D tensor trace checks for `R`;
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

## Reports

`physics-audit run` writes:

```text
audit_report/
├── summary.json
├── report.html
├── report.md
├── metrics.csv
├── figures/
└── provenance.json
```

## Lab Data Contract

See `docs/lab_data_contract.md` for the observed initial trajectory contract.
