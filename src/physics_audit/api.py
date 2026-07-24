"""Programmatic API."""

from __future__ import annotations

from pathlib import Path

from physics_audit.config import load_config
from physics_audit.results import AuditReport
from physics_audit.runner import compare_audits, run_audit


def audit(dataset: str | Path, preset: str | Path = "lab-2d-decaying") -> AuditReport:
    """Run an audit for one trajectory."""

    return run_audit(Path(dataset), load_config(preset))


def compare(
    candidate: str | Path,
    reference: str | Path,
    preset: str | Path = "lab-2d-decaying",
) -> AuditReport:
    """Compare candidate and reference trajectories."""

    return compare_audits(Path(candidate), Path(reference), load_config(preset))
