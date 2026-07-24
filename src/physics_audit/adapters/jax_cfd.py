"""JAX-CFD lab adapter entry point.

The first implementation delegates storage handling to the Xarray-style NetCDF
adapter and keeps JAX-CFD-specific conventions in presets and diagnostics.
"""

from physics_audit.adapters.xarray import XarrayNetCDFAdapter

JaxCfdAdapter = XarrayNetCDFAdapter
