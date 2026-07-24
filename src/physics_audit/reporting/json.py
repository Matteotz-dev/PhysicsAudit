"""JSON report writer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from physics_audit.results import AuditReport


def write_json(report: AuditReport, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "figures").mkdir(exist_ok=True)
    path = output_dir / "summary.json"
    path.write_text(json.dumps(_json_safe(report.to_dict()), indent=2, sort_keys=True))
    (output_dir / "provenance.json").write_text(
        json.dumps(_json_safe(report.provenance), indent=2, sort_keys=True)
    )
    _write_metrics_csv(report, output_dir / "metrics.csv")
    return path


def _write_metrics_csv(report: AuditReport, path: Path) -> None:
    rows = ["metric,index,value"]
    for name, values in report.metrics.items():
        if isinstance(values, list):
            for index, value in enumerate(values):
                rows.append(f"{name},{index},{value}")
        else:
            rows.append(f"{name},0,{values}")
    path.write_text("\n".join(rows) + "\n")


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value
