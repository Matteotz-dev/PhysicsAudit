"""Adapter protocol."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from physics_audit.config import AuditConfig
from physics_audit.models import Trajectory


class TrajectoryAdapter(Protocol):
    def load(self, path: Path, config: AuditConfig) -> Trajectory:
        """Load a trajectory from a source path."""
