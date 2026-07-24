"""NumPy ``.npz`` trajectory adapter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from physics_audit.config import AuditConfig
from physics_audit.models import Field, Grid, Trajectory

TIME_NAMES = ("time", "t")
SPACE_NAMES = ("x", "y", "z")
COMPONENT_NAMES = ("i", "component", "components", "a", "tensor_component")


class NumpyAdapter:
    """Load labelled trajectory data from a NumPy ``.npz`` archive.

    The adapter expects arrays named with the configured field names or common
    aliases such as ``w``/``vorticity`` and ``u``/``velocity``. Coordinate
    arrays may be provided as ``time`` or ``t`` and ``x``, ``y``, ``z``. Dataset
    metadata can be supplied as a JSON string array named ``metadata_json`` or
    as scalar arrays prefixed with ``attr_``.
    """

    def load(self, path: Path, config: AuditConfig) -> Trajectory:
        with np.load(path, allow_pickle=False) as archive:
            arrays = {name: np.asarray(archive[name]) for name in archive.files}

        metadata = _metadata_from_arrays(arrays) | {"source_format": "npz", "backend": "numpy"}
        time = _time_from_arrays(arrays)
        grid = _grid_from_arrays(arrays, metadata, config)

        available = set(arrays)
        fields: dict[str, Field] = {}
        for canonical, source_name in config.fields.items():
            resolved_name = _resolve_array_name(str(source_name), canonical, available)
            if resolved_name is None:
                continue
            data = np.asarray(arrays[resolved_name])
            dimensions = _infer_dimensions(canonical, data, time, grid)
            fields[canonical] = Field(
                name=canonical,
                data=data,
                dimensions=dimensions,
                coordinates={
                    dim: _coordinate_for(dim, arrays, time, grid, data) for dim in dimensions
                },
                component_labels=_component_labels(dimensions, arrays),
                attributes={"source_name": resolved_name},
            )

        return Trajectory(time=time, grid=grid, fields=fields, metadata=metadata, source=path)


def _metadata_from_arrays(arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    if "metadata_json" in arrays:
        raw = arrays["metadata_json"]
        text = str(raw.item() if raw.shape == () else raw.tolist())
        try:
            loaded = json.loads(text)
        except json.JSONDecodeError:
            loaded = {}
        if isinstance(loaded, dict):
            metadata.update(loaded)
    for name, value in arrays.items():
        if name.startswith("attr_") and value.shape == ():
            metadata[name.removeprefix("attr_")] = value.item()
    return metadata


def _time_from_arrays(arrays: dict[str, np.ndarray]) -> np.ndarray:
    for name in TIME_NAMES:
        if name in arrays:
            return np.asarray(arrays[name], dtype=float)
    return np.array([0.0])


def _grid_from_arrays(
    arrays: dict[str, np.ndarray], metadata: dict[str, Any], config: AuditConfig
) -> Grid:
    configured_ndim = int(
        config.metadata.get("spatial_dimensions", metadata.get("spatial_dimensions", 0))
    )
    spatial = tuple(name for name in SPACE_NAMES if name in arrays)
    if not spatial and configured_ndim:
        spatial = SPACE_NAMES[:configured_ndim]

    shape = tuple(int(np.asarray(arrays[name]).size) for name in spatial if name in arrays)
    coordinates = {
        name: np.asarray(arrays[name], dtype=float)
        for name in spatial
        if name in arrays and np.asarray(arrays[name]).ndim == 1
    }

    if not shape and spatial:
        shape = tuple(int(config.metadata.get(f"n_{name}", 1)) for name in spatial)

    domain_lengths = _domain_lengths(spatial, coordinates, metadata, config)
    periodic = tuple(
        bool(config.metadata.get("periodic", metadata.get("periodic", True))) for _ in spatial
    )
    return Grid(
        spatial_dimensions=spatial,
        shape=shape,
        domain_lengths=domain_lengths,
        periodic=periodic,
        coordinates=coordinates,
    )


def _domain_lengths(
    spatial: tuple[str, ...],
    coordinates: dict[str, np.ndarray],
    metadata: dict[str, Any],
    config: AuditConfig,
) -> tuple[float, ...]:
    if "domain_lengths" in config.metadata:
        return tuple(float(item) for item in config.metadata["domain_lengths"])
    if "domain_lengths" in metadata:
        return tuple(float(item) for item in metadata["domain_lengths"])
    if "domain_length" in config.metadata:
        return tuple(float(config.metadata["domain_length"]) for _ in spatial)
    if "domain_length" in metadata:
        return tuple(float(metadata["domain_length"]) for _ in spatial)
    lengths = []
    for dim in spatial:
        values = coordinates.get(dim)
        if values is not None and values.size > 1:
            lengths.append(float((values[1] - values[0]) * values.size))
        else:
            lengths.append(float(2.0 * np.pi))
    return tuple(lengths)


def _resolve_array_name(configured: str, canonical: str, available: set[str]) -> str | None:
    aliases = {
        "vorticity": ("w", "vorticity", "omega"),
        "velocity": ("u", "velocity"),
        "pressure": ("p", "pressure"),
        "R": ("R", "auxiliary_tensor"),
        "q": ("q", "latent_tensor"),
    }
    for candidate in (configured, canonical, *aliases.get(canonical, ())):
        if candidate in available:
            return candidate
    return None


def _infer_dimensions(
    canonical: str, data: np.ndarray, time: np.ndarray, grid: Grid
) -> tuple[str, ...]:
    spatial = grid.spatial_dimensions
    remaining_ndim = data.ndim
    has_component = _has_component_axis(canonical, data, grid.ndim)
    component_dims: tuple[str, ...] = ("i",) if has_component else ()
    if has_component:
        remaining_ndim -= 1

    has_time = remaining_ndim == len(spatial) + 1 and data.shape[0] == time.size
    time_dims: tuple[str, ...] = ("time",) if has_time else ()
    if has_time:
        remaining_ndim -= 1

    if remaining_ndim == len(spatial):
        return time_dims + spatial + component_dims
    generic = tuple(f"dim_{index}" for index in range(data.ndim - len(component_dims)))
    return generic + component_dims


def _has_component_axis(canonical: str, data: np.ndarray, ndim: int) -> bool:
    if data.ndim == 0:
        return False
    last = int(data.shape[-1])
    if canonical == "velocity":
        return last == ndim
    if canonical in {"R", "q"}:
        return last in {2, 3, 5, 6, ndim * ndim}
    return False


def _coordinate_for(
    dim: str,
    arrays: dict[str, np.ndarray],
    time: np.ndarray,
    grid: Grid,
    data: np.ndarray,
) -> np.ndarray:
    if dim == "time":
        return time
    if dim in grid.coordinates:
        return grid.coordinates[dim]
    if dim in arrays:
        return np.asarray(arrays[dim])
    if dim in COMPONENT_NAMES:
        return np.arange(data.shape[-1], dtype=int)
    return np.arange(0, dtype=float)


def _component_labels(
    dimensions: tuple[str, ...], arrays: dict[str, np.ndarray]
) -> tuple[str, ...]:
    for dim in dimensions:
        if dim in COMPONENT_NAMES and dim in arrays:
            return tuple(str(item) for item in np.asarray(arrays[dim]).tolist())
    return ()
