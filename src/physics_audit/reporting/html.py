"""Minimal HTML report writer."""

from __future__ import annotations

import html
from pathlib import Path

from physics_audit.reporting.markdown import markdown_report
from physics_audit.results import AuditReport


def write_html(report: AuditReport, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    body = html.escape(markdown_report(report)).replace("\n", "<br>\n")
    path = output_dir / "report.html"
    path.write_text(
        f"<!doctype html><meta charset='utf-8'><title>PhysicsAudit</title><body>{body}</body>"
    )
    return path
