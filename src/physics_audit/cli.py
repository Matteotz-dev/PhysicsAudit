"""Command-line interface."""

from __future__ import annotations

from pathlib import Path

import click

from physics_audit.config import load_config
from physics_audit.reporting.html import write_html
from physics_audit.reporting.json import write_json
from physics_audit.reporting.markdown import terminal_report, write_markdown
from physics_audit.results import STATUS_ORDER
from physics_audit.runner import run_audit


@click.group()
def main() -> None:
    """Validate numerical simulation trajectories."""


@main.command()
@click.argument("dataset", type=click.Path(exists=True, path_type=Path))
@click.option("--preset", default="lab-2d-decaying", show_default=True)
@click.option("--config", "config_path", type=click.Path(path_type=Path), default=None)
@click.option("--output", type=click.Path(path_type=Path), default=Path("audit_report"), show_default=True)
@click.option("--fail-on", type=click.Choice(["warn", "fail", "error"]), default="fail", show_default=True)
def run(dataset: Path, preset: str, config_path: Path | None, output: Path, fail_on: str) -> None:
    """Run an audit on DATASET."""

    config = load_config(config_path or preset)
    report = run_audit(dataset, config)
    write_json(report, output)
    write_markdown(report, output)
    write_html(report, output)
    click.echo(terminal_report(report))
    threshold = {"warn": 1, "fail": 2, "error": 3}[fail_on]
    raise SystemExit(1 if STATUS_ORDER[report.status] >= threshold else 0)


if __name__ == "__main__":
    main()
