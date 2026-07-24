"""Xarray-style NetCDF adapter with a lightweight SciPy fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import netcdf_file

from physics_audit.config import AuditConfig
from physics_audit.models import Field, Grid, Trajectory

TIME_DIMS = ("time", "t")
SPACE_DIMS = ("x", "y", "z")
COMPONENT_DIMS = ("component", "components", "i", "a", "tensor_component")


class XarrayNetCDFAdapter:
    """Load NetCDF trajectories into canonical labelled fields."""

    def load(self, path: Path, config: AuditConfig) -> Trajectory:
        try:
            return self._load_xarray(path, config)
        except ModuleNotFoundError as exc:
            if exc.name != "xarray":
                raise
            return self._load_scipy_netcdf3(path, config)
        except ValueError as exc:
            if "NetCDF 3" not in str(exc):
                raise
            return self._load_scipy_netcdf3(path, config)

    def _load_xarray(self, path: Path, config: AuditConfig) -> Trajectory:
        import xarray as xr

        ds = xr.open_dataset(path)
        return _dataset_to_trajectory(ds, path, config, source_format="netcdf")

    def _load_scipy_netcdf3(self, path: Path, config: AuditConfig) -> Trajectory:
        with netcdf_file(path, "r", mmap=False) as ds:
            dims = {name: int(size) for name, size in ds.dimensions.items()}
            coords = {
                name: np.array(var.data).copy()
                for name, var in ds.variables.items()
                if name in dims and tuple(var.dimensions) == (name,)
            }
            fields = {}
            available = set(ds.variables) - set(coords)
            for canonical, source_name in config.fields.items():
                resolved_name = _resolve_variable_name(str(source_name), canonical, available)
                if resolved_name is not None:
                    var = ds.variables[resolved_name]
                    fields[canonical] = Field(
                        name=canonical,
                        data=np.array(var.data).copy(),
                        dimensions=tuple(str(dim) for dim in var.dimensions),
                        coordinates={
                            str(dim): coords[str(dim)]
                            for dim in var.dimensions
                            if str(dim) in coords
                        },
                        component_labels=(),
                        attributes=dict(getattr(var, "_attributes", {})),
                    )
            attrs: dict[str, Any] = dict(getattr(ds, "_attributes", {}))
        metadata = attrs | {"source_format": "netcdf3", "backend": "scipy"}
        return Trajectory(
            time=_extract_time_from_mapping(coords, dims),
            grid=_grid_from_mapping(coords, dims, config.metadata),
            fields=fields,
            metadata=metadata,
            source=path,
        )


class XarrayZarrAdapter:
    """Load Zarr trajectories through Xarray when the optional Zarr stack is installed."""

    def load(self, path: Path, config: AuditConfig) -> Trajectory:
        try:
            import xarray as xr
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError("Zarr loading requires xarray") from exc
        try:
            ds = xr.open_zarr(path)
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "Zarr loading requires the optional zarr dependency. Install physics-audit[zarr]."
            ) from exc
        return _dataset_to_trajectory(ds, path, config, source_format="zarr")


def _dataset_to_trajectory(
    ds: Any, path: Path, config: AuditConfig, source_format: str
) -> Trajectory:
    fields = {}
    for canonical, source_name in config.fields.items():
        resolved_name = _resolve_variable_name(str(source_name), canonical, set(ds.data_vars))
        if resolved_name is not None:
            var = ds[resolved_name]
            fields[canonical] = Field(
                name=canonical,
                data=np.asarray(var.values),
                dimensions=tuple(str(dim) for dim in var.dims),
                coordinates={
                    str(dim): np.asarray(ds.coords[dim].values)
                    for dim in var.dims
                    if dim in ds.coords
                },
                component_labels=_component_labels(var.dims, ds.coords),
                attributes=dict(var.attrs),
            )

    time = _extract_time_from_mapping(ds.coords, ds.sizes)
    grid = _grid_from_mapping(ds.coords, ds.sizes, config.metadata)
    metadata = dict(ds.attrs)
    metadata.update({"source_format": source_format, "backend": "xarray"})
    return Trajectory(time=time, grid=grid, fields=fields, metadata=metadata, source=path)


def _component_labels(dims: tuple[str, ...], coords: Any) -> tuple[str, ...]:
    for dim in dims:
        if dim in COMPONENT_DIMS and dim in coords:
            return tuple(str(item) for item in np.asarray(coords[dim].values))
    return ()


def _resolve_variable_name(configured: str, canonical: str, available: set[str]) -> str | None:
    aliases = {
        "vorticity": ("w", "vorticity", "omega"),
        "velocity": ("u", "velocity"),
        "pressure": ("p", "pressure"),
        "R": ("R", "auxiliary_tensor"),
        "q": ("q", "latent_tensor"),
    }
    candidates = (configured, canonical, *aliases.get(canonical, ()))
    for candidate in candidates:
        if candidate in available:
            return candidate
    return None


def _extract_time_from_mapping(coords: Any, sizes: dict[str, int]) -> np.ndarray:
    for name in TIME_DIMS:
        if name in coords:
            coord = coords[name]
            values = getattr(coord, "values", coord)
            return np.asarray(values, dtype=float)
    for name in TIME_DIMS:
        if name in sizes:
            return np.arange(sizes[name], dtype=float)
    return np.array([0.0])


def _grid_from_mapping(coords: Any, sizes: dict[str, int], metadata: dict[str, Any]) -> Grid:
    spatial = tuple(dim for dim in SPACE_DIMS if dim in sizes)
    shape = tuple(int(sizes[dim]) for dim in spatial)
    coord_values = {}
    lengths = []
    for dim, _n in zip(spatial, shape, strict=True):
        if dim in coords:
            values = np.asarray(getattr(coords[dim], "values", coords[dim]), dtype=float)
            coord_values[dim] = values
            if values.size > 1:
                lengths.append(float((values[1] - values[0]) * values.size))
            else:
                lengths.append(float(metadata.get("domain_length", 1.0)))
        else:
            lengths.append(float(metadata.get("domain_length", 2.0 * np.pi)))
    if "domain_length" in metadata:
        lengths = [float(metadata["domain_length"])] * len(spatial)
    if "domain_lengths" in metadata:
        lengths = [float(item) for item in metadata["domain_lengths"]]
    periodic = tuple(bool(metadata.get("periodic", True)) for _ in spatial)
    return Grid(
        spatial_dimensions=spatial,
        shape=shape,
        domain_lengths=tuple(lengths),
        periodic=periodic,
        coordinates=coord_values,
    )
