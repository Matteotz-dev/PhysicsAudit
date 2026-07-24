"""NumPy archive adapter placeholder."""

from __future__ import annotations

from pathlib import Path

from physics_audit.config import AuditConfig
from physics_audit.models import Trajectory


class NumpyAdapter:
    def load(self, path: Path, config: AuditConfig) -> Trajectory:
        raise NotImplementedError(f"NumPy archive loading is not implemented yet: {path}")
