"""Adapter registry."""

from __future__ import annotations

from physics_audit.adapters.jax_cfd import JaxCfdAdapter
from physics_audit.adapters.numpy import NumpyAdapter
from physics_audit.adapters.xarray import XarrayNetCDFAdapter, XarrayZarrAdapter


def make_adapter(adapter_type: str):
    adapters = {
        "jax_cfd_xarray": JaxCfdAdapter,
        "xarray": XarrayNetCDFAdapter,
        "netcdf": XarrayNetCDFAdapter,
        "zarr": XarrayZarrAdapter,
        "numpy": NumpyAdapter,
    }
    try:
        return adapters[adapter_type]()
    except KeyError as exc:
        raise ValueError(f"Unknown adapter type: {adapter_type}") from exc
