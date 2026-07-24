"""Structured audit result models and status aggregation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

Status = Literal["pass", "warn", "fail", "skip", "error"]

STATUS_ORDER: dict[Status, int] = {
    "pass": 0,
    "skip": 0,
    "warn": 1,
    "fail": 2,
    "error": 3,
}


@dataclass(frozen=True)
class CheckResult:
    check_id: str
    title: str
    status: Status
    summary: str
    metrics: dict[str, float | int | str] = field(default_factory=dict)
    threshold: dict[str, float | int | str] = field(default_factory=dict)
    evidence: dict[str, Any] = field(default_factory=dict)
    figures: list[str] = field(default_factory=list)
    remediation: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AuditReport:
    run_name: str
    source: str
    preset: str
    status: Status
    checks: list[CheckResult]
    metrics: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["checks"] = [check.to_dict() for check in self.checks]
        return data


def aggregate_status(results: list[CheckResult]) -> Status:
    if not results:
        return "skip"
    return max((result.status for result in results), key=lambda status: STATUS_ORDER[status])
