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
    _write_metric_figures(report, output_dir / "figures")
    return path


def _write_metrics_csv(report: AuditReport, path: Path) -> None:
    rows = ["metric,index,value"]
    for name, values in _flatten_metrics(report.metrics).items():
        if isinstance(values, list):
            for index, value in enumerate(values):
                rows.append(f"{name},{index},{value}")
        else:
            rows.append(f"{name},0,{values}")
    path.write_text("\n".join(rows) + "\n")


def _flatten_metrics(metrics: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    flattened: dict[str, Any] = {}
    for name, values in metrics.items():
        key = f"{prefix}.{name}" if prefix else str(name)
        if isinstance(values, dict):
            flattened.update(_flatten_metrics(values, key))
        else:
            flattened[key] = _json_safe(values)
    return flattened


def _write_metric_figures(report: AuditReport, figures_dir: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        return

    manifest = []
    for name, values in _flatten_metrics(report.metrics).items():
        series = _numeric_series(values)
        if series is None or series.size < 2:
            continue
        filename = f"{_safe_filename(name)}.png"
        path = figures_dir / filename
        fig, ax = plt.subplots(figsize=(6.0, 3.0), constrained_layout=True)
        ax.plot(np.arange(series.size), series, linewidth=1.5)
        ax.set_title(name)
        ax.set_xlabel("sample")
        ax.set_ylabel("value")
        ax.grid(True, alpha=0.25)
        fig.savefig(path, dpi=140)
        plt.close(fig)
        manifest.append({"metric": name, "path": f"figures/{filename}"})
    if manifest:
        (figures_dir.parent / "figures.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True)
        )


def _numeric_series(values: Any) -> np.ndarray | None:
    try:
        series = np.asarray(values, dtype=float).ravel()
    except (TypeError, ValueError):
        return None
    if not np.all(np.isfinite(series)):
        return None
    return series


def _safe_filename(name: str) -> str:
    return "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in name)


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
