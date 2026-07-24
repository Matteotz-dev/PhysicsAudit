# Threshold Calibration

The thresholds in the built-in lab presets are conservative first-pass values.
They are intended to distinguish synthetic fixtures and obvious failure modes:

- nonfinite values;
- orders-of-magnitude enstrophy or energy growth;
- collapse of enstrophy toward zero.
- tensor trace or symmetry violations;
- excessive high-wavenumber power concentration.
- large scalar-history discrepancies in aligned or statistical reference
  comparison modes.

Field moments and histograms are currently descriptive diagnostics only. They
are intentionally not assigned universal pass/fail thresholds until labelled lab
runs establish useful distributional bounds.

## Real-Data Smoke Result

The current code was smoke-tested against:

```text
/home/mugliotti3/Research/Data Generation/decay_256_new_1.0.nc
```

The file loaded through Xarray with the `h5netcdf`/`h5py` backend and produced:

- `PASS`: required vorticity field, coordinate shapes, finite values, monotonic time;
- `PASS`: 2D energy/enstrophy computation;
- `PASS`: isotropic kinetic-energy spectrum and high-k pile-up check;
- `WARN`: missing configured `nu` and `dt` metadata;
- `WARN`: enstrophy grew by about `8.2x` under the current placeholder threshold;
- high-k kinetic-energy fraction was about `1.39e-12`;
- `SKIP`: optional `R` trace/symmetry checks because `R` is unavailable.

This should not yet be interpreted as a calibrated physics judgment. The next
calibration step is to collect labelled examples of known-good, blow-up,
die-down, under-resolved, corrupted, and tensor-broken runs, then plot each
diagnostic across those classes and set warning/failure thresholds from that
evidence.
