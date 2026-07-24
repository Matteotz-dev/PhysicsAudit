"""Canonical trajectory and field models."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Field:
    """A labelled simulation field without requiring one storage backend."""

    name: str
    data: np.ndarray
    dimensions: tuple[str, ...]
    coordinates: dict[str, np.ndarray] = field(default_factory=dict)
    component_labels: tuple[str, ...] = ()
    attributes: dict[str, Any] = field(default_factory=dict)

    def axis(self, dimension: str) -> int:
        return self.dimensions.index(dimension)

    def has_dimension(self, dimension: str) -> bool:
        return dimension in self.dimensions


@dataclass(frozen=True)
class Grid:
    """Structured Cartesian grid metadata."""

    spatial_dimensions: tuple[str, ...]
    shape: tuple[int, ...]
    domain_lengths: tuple[float, ...]
    periodic: tuple[bool, ...]
    coordinates: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def ndim(self) -> int:
        return len(self.spatial_dimensions)


@dataclass(frozen=True)
class Trajectory:
    """Solver-independent view of a stored trajectory."""

    time: np.ndarray
    grid: Grid
    fields: dict[str, Field]
    metadata: dict[str, Any]
    source: Path

    def get_field(self, name: str) -> Field | None:
        return self.fields.get(name)
