"""Check helpers."""

from __future__ import annotations

from typing import Any

from physics_audit.results import CheckResult, Status


def result(
    check_id: str,
    title: str,
    status: Status,
    summary: str,
    metrics: dict[str, float | int | str] | None = None,
    threshold: dict[str, float | int | str] | None = None,
    evidence: dict[str, Any] | None = None,
    remediation: str | None = None,
) -> CheckResult:
    return CheckResult(
        check_id=check_id,
        title=title,
        status=status,
        summary=summary,
        metrics=metrics or {},
        threshold=threshold or {},
        evidence=evidence or {},
        remediation=remediation,
    )
