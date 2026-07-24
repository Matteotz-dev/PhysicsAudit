# Lab Data Contract

This document records the first observed trajectory formats inspected before
the initial PhysicsAudit implementation.

## Sources Inspected

- `/home/mugliotti3/repos/my-work/jax-cfd-sgs/Papers/Ugliotti_JFM_2026/Generate_Data/Batch_Runs/Batch_DNS.py`
- `/home/mugliotti3/repos/my-work/jax-cfd-sgs/Papers/Ugliotti_JFM_2026/Generate_Data/Batch_Runs/Batch_NGMR.py`
- `/home/mugliotti3/repos/my-work/jax-cfd-sgs/jax_cfd/analysis/util.py`
- `/home/mugliotti3/repos/my-work/jax-cfd-LES-3D/scripts/simulate/run_kolmogorov_3d.py`
- `/home/mugliotti3/Research/Data Generation/decay_256_new_1.0.nc` via HDF5 string inspection

## Accepted Initial Formats

The first adapter accepts NetCDF datasets readable by Xarray, with a SciPy
NetCDF3 fallback for small fixtures. A secondary NumPy adapter accepts labelled
`.npz` archives for synthetic fixtures and non-NetCDF exports. A Zarr adapter is
available when the optional `zarr` dependency is installed.

Observed 2D fields:

- `w(x, y)`: real-space scalar vorticity saved per snapshot.
- `w(t, x, y)`: real-space scalar vorticity trajectory.
- `vorticity(time, x, y)` or equivalent: standalone trajectory variant.
- `R(t, x, y, a)`: optional reduced tensor state from LCR/NGMR-style runs.
- `q(..., a)`: optional latent tensor representation. Current checks cover
  structural reconstruction for known reduced symmetric trace-free conventions;
  exact model-specific `q -> R` maps still need to be calibrated against lab code.

Observed 3D fields:

- `u(x, y, z, i)`: real-space velocity components with `i = ["u", "v", "w"]`.
- `p(x, y, z)`: pressure.

The current implementation audits 2D vorticity trajectories and 2D/3D velocity
trajectories. The 3D path currently covers integrity, kinetic energy,
spectral incompressibility, isotropic kinetic-energy spectra, high-wavenumber
pile-up, blow-up/collapse, and explicit or reduced tensor trace/symmetry hooks.
Configured presets also compute finite-sample moments and histogram summaries
for fields such as vorticity, velocity, and `R` when present.

## Coordinates and Dimensions

Preferred coordinate names:

- Time: `t` or `time`.
- Space: `x`, `y`, optionally `z`.
- Vector component: `i`.
- Reduced tensor component: `a`.

For `.npz` archives, arrays should use the same names. Metadata may be stored
as scalar arrays prefixed with `attr_`, for example `attr_nu`, or as a JSON
string scalar named `metadata_json`.

The 2D JAX-CFD spectral scripts use a periodic square domain
`[0, 2*pi) x [0, 2*pi)`. Coordinates are generated as
`arange(n) * 2*pi / n`.

Single-snapshot files may omit a time coordinate. PhysicsAudit treats those as
a one-frame trajectory with `time = [0]` unless a configured time is supplied
later.

## Metadata

Observed attributes include:

- `nu`: viscosity.
- `drag`: linear drag.
- `dt`: saved output interval, not necessarily the solver time step.
- `node_id`: ensemble member.
- `delta`: LES filter width.
- IC files may include `amp`, `nu`, `drag`, `kf`.

Missing provenance currently warns only when a preset requires it.

## Physical Conventions Used in the First Slice

For 2D vorticity trajectories, diagnostics use the same spectral convention as
the lab JAX-CFD scripts:

- The domain is periodic.
- The default domain length is `2*pi`.
- Vorticity is transformed with `rfft2`.
- Velocity is reconstructed in Fourier space from
  `omega = d_x v - d_y u` using streamfunction inversion.
- Kinetic energy is `0.5 * mean(u**2 + v**2)`.
- Enstrophy is `0.5 * mean(omega**2)`.

The package records these transformations in result evidence.
