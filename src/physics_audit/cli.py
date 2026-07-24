"""Command-line interface."""

from __future__ import annotations

import csv
import json
from glob import glob
from pathlib import Path
from typing import Any

import click

from physics_audit.config import load_config
from physics_audit.reporting.html import write_html
from physics_audit.reporting.json import write_json
from physics_audit.reporting.markdown import terminal_report, write_markdown
from physics_audit.results import STATUS_ORDER
from physics_audit.runner import compare_audits, run_audit


@click.group()
def main() -> None:
    """Validate numerical simulation trajectories."""


@main.command()
@click.argument("dataset", type=click.Path(exists=True, path_type=Path))
@click.option("--preset", default="lab-2d-decaying", show_default=True)
@click.option("--config", "config_path", type=click.Path(path_type=Path), default=None)
@click.option(
    "--output", type=click.Path(path_type=Path), default=Path("audit_report"), show_default=True
)
@click.option(
    "--fail-on", type=click.Choice(["warn", "fail", "error"]), default="fail", show_default=True
)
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


@main.command()
@click.argument("candidate", type=click.Path(exists=True, path_type=Path))
@click.argument("reference", type=click.Path(exists=True, path_type=Path))
@click.option("--preset", default="lab-2d-decaying", show_default=True)
@click.option("--config", "config_path", type=click.Path(path_type=Path), default=None)
@click.option(
    "--output",
    type=click.Path(path_type=Path),
    default=Path("comparison_report"),
    show_default=True,
)
@click.option("--warn-relative-error", type=float, default=0.1, show_default=True)
@click.option("--fail-relative-error", type=float, default=0.25, show_default=True)
@click.option(
    "--mode",
    type=click.Choice(["aligned", "statistical"]),
    default="aligned",
    show_default=True,
)
@click.option(
    "--fail-on", type=click.Choice(["warn", "fail", "error"]), default="fail", show_default=True
)
def compare(
    candidate: Path,
    reference: Path,
    preset: str,
    config_path: Path | None,
    output: Path,
    warn_relative_error: float,
    fail_relative_error: float,
    mode: str,
    fail_on: str,
) -> None:
    """Compare CANDIDATE against REFERENCE."""

    config = load_config(config_path or preset)
    report = compare_audits(
        candidate,
        reference,
        config,
        mode=mode,
        warn_relative_error=warn_relative_error,
        fail_relative_error=fail_relative_error,
    )
    write_json(report, output)
    write_markdown(report, output)
    write_html(report, output)
    click.echo(terminal_report(report))
    threshold = {"warn": 1, "fail": 2, "error": 3}[fail_on]
    raise SystemExit(1 if STATUS_ORDER[report.status] >= threshold else 0)


@main.command()
@click.argument("pattern")
@click.option("--preset", default="lab-2d-decaying", show_default=True)
@click.option("--config", "config_path", type=click.Path(path_type=Path), default=None)
@click.option(
    "--output", type=click.Path(path_type=Path), default=Path("batch_report"), show_default=True
)
@click.option(
    "--fail-on", type=click.Choice(["warn", "fail", "error"]), default="fail", show_default=True
)
def batch(pattern: str, preset: str, config_path: Path | None, output: Path, fail_on: str) -> None:
    """Audit every dataset matching PATTERN."""

    config = load_config(config_path or preset)
    paths = [Path(path) for path in sorted(glob(pattern, recursive=True))]
    output.mkdir(parents=True, exist_ok=True)
    reports = []
    for path in paths:
        report = run_audit(path, config)
        reports.append(report)
        run_output = output / path.stem
        write_json(report, run_output)
        write_markdown(report, run_output)
        write_html(report, run_output)
    table = _batch_table(reports)
    (output / "summary.md").write_text(table)
    (output / "summary.json").write_text(json.dumps(_batch_json(reports), indent=2, sort_keys=True))
    _write_batch_csv(reports, output / "summary.csv")
    click.echo(table)
    worst = max(
        (report.status for report in reports),
        key=lambda status: STATUS_ORDER[status],
        default="skip",
    )
    threshold = {"warn": 1, "fail": 2, "error": 3}[fail_on]
    raise SystemExit(1 if STATUS_ORDER[worst] >= threshold else 0)


def _batch_table(reports: list[Any]) -> str:
    lines = ["Run                  Status  Notes", "-------------------  ------  -----"]
    for report in reports:
        notes = "; ".join(
            check.summary for check in report.checks if check.status in {"warn", "fail", "error"}
        )
        lines.append(f"{report.run_name[:19]:19}  {report.status.upper():6}  {notes or '-'}")
    if not reports:
        lines.append("(no matches)          SKIP    Pattern matched no datasets")
    return "\n".join(lines) + "\n"


def _batch_json(reports: list[Any]) -> dict[str, Any]:
    return {
        "runs": [
            {
                "run_name": report.run_name,
                "source": report.source,
                "preset": report.preset,
                "status": report.status,
                "notes": [
                    check.summary
                    for check in report.checks
                    if check.status in {"warn", "fail", "error"}
                ],
            }
            for report in reports
        ],
        "counts": {
            status: sum(1 for report in reports if report.status == status)
            for status in ("pass", "warn", "fail", "skip", "error")
        },
    }


def _write_batch_csv(reports: list[Any], path: Path) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["run_name", "source", "preset", "status", "failed", "warned", "notes"],
        )
        writer.writeheader()
        for report in reports:
            failed = [check.check_id for check in report.checks if check.status == "fail"]
            warned = [check.check_id for check in report.checks if check.status == "warn"]
            notes = [
                check.summary
                for check in report.checks
                if check.status in {"warn", "fail", "error"}
            ]
            writer.writerow(
                {
                    "run_name": report.run_name,
                    "source": report.source,
                    "preset": report.preset,
                    "status": report.status,
                    "failed": ";".join(failed),
                    "warned": ";".join(warned),
                    "notes": " | ".join(notes),
                }
            )


if __name__ == "__main__":
    main()
