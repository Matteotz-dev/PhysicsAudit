"""Audit orchestration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from physics_audit.checks import integrity, numerical, tensors, turbulence, vector_calculus
from physics_audit.config import AuditConfig
from physics_audit.registry import make_adapter
from physics_audit.results import AuditReport, CheckResult, aggregate_status


def run_audit(dataset: Path, config: AuditConfig) -> AuditReport:
    adapter = make_adapter(str(config.adapter.get("type", "jax_cfd_xarray")))
    traj = adapter.load(dataset, config)
    results: list[CheckResult] = []
    histories: dict[str, Any] = {}

    integrity_config = config.checks.get("required_fields", {})
    required = list(integrity_config.get("fields", config.fields.keys()))
    results.append(integrity.required_fields(traj, required))
    results.append(integrity.shape_consistency(traj))
    results.append(integrity.finite_values(traj))
    results.append(
        integrity.time_coordinates(
            traj,
            expected_final_time=config.checks.get("time", {}).get("expected_final_time"),
        )
    )

    energy_result, scalar_histories = turbulence.energy_enstrophy(traj)
    results.append(energy_result)
    histories.update(scalar_histories)

    primary_history_name = "enstrophy" if "enstrophy" in histories else "energy"
    if primary_history_name in histories:
        blowup_cfg = config.checks.get("blowup", {})
        results.append(
            numerical.blowup(
                primary_history_name,
                histories[primary_history_name],
                warn_ratio=float(blowup_cfg.get("relative_growth_warn", 10.0)),
                fail_ratio=float(blowup_cfg.get("relative_growth_fail", 100.0)),
            )
        )
        collapse_cfg = config.checks.get("collapse", {})
        results.append(
            numerical.collapse(
                primary_history_name,
                histories[primary_history_name],
                warn_ratio=float(collapse_cfg.get("final_relative_warn", 0.1)),
                fail_ratio=float(collapse_cfg.get("final_relative_fail", 0.01)),
            )
        )

    if "incompressibility" in config.checks:
        div_cfg = config.checks["incompressibility"]
        results.append(
            vector_calculus.incompressibility(
                traj,
                rms_warn=float(div_cfg.get("rms_warn", 1.0e-8)),
                rms_fail=float(div_cfg.get("rms_fail", 1.0e-6)),
            )
        )

    if "trace_free" in config.checks:
        trace_cfg = config.checks["trace_free"]
        results.append(
            tensors.trace_free_2d_reduced(
                traj,
                field_name=str(trace_cfg.get("field", "R")),
                warn_tolerance=float(trace_cfg.get("warn_tolerance", 1.0e-10)),
                fail_tolerance=float(trace_cfg.get("fail_tolerance", 1.0e-7)),
            )
        )

    metrics = {name: [float(x) for x in values] for name, values in histories.items()}
    provenance = {
        "source": str(dataset),
        "adapter": config.adapter,
        "metadata": traj.metadata,
        "grid": {
            "spatial_dimensions": traj.grid.spatial_dimensions,
            "shape": traj.grid.shape,
            "domain_lengths": traj.grid.domain_lengths,
            "periodic": traj.grid.periodic,
        },
        "fields": {
            name: {"dimensions": field.dimensions, "shape": field.data.shape}
            for name, field in traj.fields.items()
        },
    }
    return AuditReport(
        run_name=dataset.stem,
        source=str(dataset),
        preset=config.name,
        status=aggregate_status(results),
        checks=results,
        metrics=metrics,
        provenance=provenance,
    )
