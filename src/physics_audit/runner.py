"""Audit orchestration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from physics_audit.checks import (
    integrity,
    numerical,
    references,
    spectral,
    statistics,
    tensors,
    turbulence,
    vector_calculus,
)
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
    if "metadata" in config.checks:
        results.append(
            integrity.metadata_required(
                traj,
                list(config.checks["metadata"].get("required", [])),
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
        if "stationarity" in config.checks:
            stat_cfg = config.checks["stationarity"]
            results.append(
                statistics.stationarity(
                    primary_history_name,
                    histories[primary_history_name],
                    traj.time,
                    window_count=int(stat_cfg.get("window_count", 4)),
                    relative_mean_tolerance=float(stat_cfg.get("relative_mean_tolerance", 0.1)),
                    trend_tolerance=float(stat_cfg.get("trend_tolerance", 0.2)),
                )
            )

    if "spectral_pileup" in config.checks:
        spectrum_result, spectrum_histories = spectral.energy_spectrum(traj)
        results.append(spectrum_result)
        histories.update(spectrum_histories)
        if "spectrum_power" in spectrum_histories:
            spectral_cfg = config.checks["spectral_pileup"]
            results.append(
                spectral.spectral_pileup(
                    spectrum_histories["spectrum_power"],
                    upper_k_fraction=float(spectral_cfg.get("upper_k_fraction", 0.15)),
                    warn_ratio=float(spectral_cfg.get("warn_ratio", 2.0)),
                    fail_ratio=float(spectral_cfg.get("fail_ratio", 5.0)),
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

    if "moments" in config.checks:
        moments_cfg = config.checks["moments"]
        moments_results, moment_histories = statistics.field_moments(
            traj,
            field_names=[str(name) for name in moments_cfg.get("fields", [])],
            bins=int(moments_cfg.get("bins", 64)),
        )
        results.extend(moments_results)
        histories.update(moment_histories)

    if "trace_free" in config.checks:
        trace_cfg = config.checks["trace_free"]
        results.append(
            tensors.tensor_trace(
                traj,
                field_name=str(trace_cfg.get("field", "R")),
                warn_tolerance=float(trace_cfg.get("warn_tolerance", 1.0e-10)),
                fail_tolerance=float(trace_cfg.get("fail_tolerance", 1.0e-7)),
            )
        )

    if "tensor_symmetry" in config.checks:
        tensor_cfg = config.checks["tensor_symmetry"]
        results.append(
            tensors.tensor_symmetry(
                traj,
                field_name=str(tensor_cfg.get("field", "R")),
                warn_tolerance=float(tensor_cfg.get("warn_tolerance", 1.0e-10)),
                fail_tolerance=float(tensor_cfg.get("fail_tolerance", 1.0e-7)),
            )
        )

    if "representation_consistency" in config.checks:
        rep_cfg = config.checks["representation_consistency"]
        results.append(
            tensors.representation_consistency(
                traj,
                field_name=str(rep_cfg.get("field", "q")),
                warn_tolerance=float(rep_cfg.get("warn_tolerance", 1.0e-10)),
                fail_tolerance=float(rep_cfg.get("fail_tolerance", 1.0e-7)),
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


def compare_audits(
    candidate: Path,
    reference: Path,
    config: AuditConfig,
    mode: str = "aligned",
    warn_relative_error: float = 0.1,
    fail_relative_error: float = 0.25,
) -> AuditReport:
    """Compare candidate and reference runs using available scalar metrics."""

    candidate_report = run_audit(candidate, config)
    reference_report = run_audit(reference, config)
    results: list[CheckResult] = []
    for metric_name in ("energy", "enstrophy", "spectrum_power"):
        if metric_name in candidate_report.metrics or metric_name in reference_report.metrics:
            if mode == "statistical":
                results.append(
                    references.scalar_statistical_comparison(
                        metric_name,
                        candidate_report.metrics.get(metric_name, []),
                        reference_report.metrics.get(metric_name, []),
                        warn_relative_error=warn_relative_error,
                        fail_relative_error=fail_relative_error,
                    )
                )
            elif mode == "aligned":
                results.append(
                    references.scalar_history_comparison(
                        metric_name,
                        candidate_report.metrics.get(metric_name, []),
                        reference_report.metrics.get(metric_name, []),
                        warn_relative_error=warn_relative_error,
                        fail_relative_error=fail_relative_error,
                    )
                )
            else:
                raise ValueError(f"Unknown comparison mode: {mode}")
    if not results:
        results.append(
            CheckResult(
                check_id="reference.scalar_history",
                title="Reference comparison",
                status="skip",
                summary="No shared scalar metrics are available for comparison",
            )
        )
    return AuditReport(
        run_name=f"{candidate.stem}_vs_{reference.stem}",
        source=str(candidate),
        preset=config.name,
        status=aggregate_status(results),
        checks=results,
        metrics={
            "candidate": candidate_report.metrics,
            "reference": reference_report.metrics,
        },
        provenance={
            "candidate": candidate_report.provenance,
            "reference": reference_report.provenance,
            "comparison": {
                "mode": mode,
                "warn_relative_error": warn_relative_error,
                "fail_relative_error": fail_relative_error,
            },
        },
    )
