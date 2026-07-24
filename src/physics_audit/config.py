"""YAML configuration loading for audit presets."""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class AuditConfig:
    name: str
    adapter: dict[str, Any]
    fields: dict[str, str]
    metadata: dict[str, Any] = field(default_factory=dict)
    checks: dict[str, dict[str, Any]] = field(default_factory=dict)


def load_config(preset: str | Path) -> AuditConfig:
    path = Path(preset)
    if path.exists():
        raw = yaml.safe_load(path.read_text()) or {}
    else:
        filename = preset if str(preset).endswith(".yaml") else f"{preset}.yaml"
        filename = filename.replace("-", "_")
        with resources.files("physics_audit.presets").joinpath(filename).open() as stream:
            raw = yaml.safe_load(stream) or {}
    return AuditConfig(
        name=str(raw["name"]),
        adapter=dict(raw.get("adapter", {})),
        fields=dict(raw.get("fields", {})),
        metadata=dict(raw.get("metadata", {})),
        checks=dict(raw.get("checks", {})),
    )
