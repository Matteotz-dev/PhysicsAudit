"""Markdown and terminal report formatting."""

from __future__ import annotations

from pathlib import Path

from physics_audit.results import AuditReport, CheckResult


def terminal_report(report: AuditReport) -> str:
    lines = [f"PhysicsAudit - {report.run_name}", ""]
    for check in report.checks:
        lines.append(f"{check.status.upper():5} {check.summary}")
    lines.append("")
    lines.append(f"Overall result: {report.status.upper()}")
    return "\n".join(lines)


def markdown_report(report: AuditReport) -> str:
    lines = [
        f"# PhysicsAudit - {report.run_name}",
        "",
        f"Overall result: **{report.status.upper()}**",
        "",
        "## Checks",
        "",
    ]
    ordered = sorted(report.checks, key=_check_sort_key)
    for check in ordered:
        lines.extend(_check_markdown(check))
    return "\n".join(lines)


def write_markdown(report: AuditReport, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "report.md"
    text = markdown_report(report)
    figures = _figure_paths(output_dir)
    if figures:
        lines = [text, "", "## Figures", ""]
        for figure in figures:
            lines.append(f"![{figure.stem}]({figure.as_posix()})")
        text = "\n".join(lines) + "\n"
    path.write_text(text)
    return path


def _check_sort_key(check: CheckResult) -> int:
    order = {"fail": 0, "error": 1, "warn": 2, "pass": 3, "skip": 4}
    return order[check.status]


def _check_markdown(check: CheckResult) -> list[str]:
    lines = [f"### {check.status.upper()} - {check.title}", "", check.summary, ""]
    if check.metrics:
        lines.append("Metrics:")
        for key, value in check.metrics.items():
            lines.append(f"- `{key}`: `{value}`")
        lines.append("")
    if check.threshold:
        lines.append("Thresholds:")
        for key, value in check.threshold.items():
            lines.append(f"- `{key}`: `{value}`")
        lines.append("")
    if check.remediation:
        lines.extend(["Remediation:", check.remediation, ""])
    return lines


def _figure_paths(output_dir: Path) -> list[Path]:
    figures_dir = output_dir / "figures"
    if not figures_dir.exists():
        return []
    return [Path("figures") / path.name for path in sorted(figures_dir.glob("*.png"))]
