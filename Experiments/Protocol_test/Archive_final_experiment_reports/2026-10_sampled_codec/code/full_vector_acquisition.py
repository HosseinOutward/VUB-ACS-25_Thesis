"""Rebuild the frozen starting artifacts before running a sampled plane sweep."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict

from . import frozen_starting_model, sampled_plane_sweep
from Experiments.Protocol_test.live_plot import watch
from Experiments.Protocol_test import rd_metrics


class AcquisitionPaths(BaseModel):
    """Small path-only plan naming the frozen reference and sampled sweep plans."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str
    reference_plan: Path
    sweep_plan: Path


class FullVectorAcquisitionPlan(BaseModel):
    """Resolved plans consumed by the detached supervisor and sequential experiment runner."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str
    reference: frozen_starting_model.FrozenStartingPlan
    sweep: sampled_plane_sweep.PlaneSweepPlan

    @property
    def output_root(self) -> Path:
        """Expose the sampled sweep output directory to the detached supervisor."""
        return self.sweep.output_root

    @property
    def cases(self) -> tuple[str, ...]:
        """Expose sampled sweep cases for supervisor health reporting."""
        return self.sweep.cases


def load_plan(path: Path) -> FullVectorAcquisitionPlan:
    """Resolve the two existing experiment plans relative to this orchestration plan."""
    paths = AcquisitionPaths.model_validate_json(path.read_text())
    reference_path = (path.parent / paths.reference_plan).resolve()
    sweep_path = (path.parent / paths.sweep_plan).resolve()
    reference = frozen_starting_model.load_plan(reference_path)
    sweep = sampled_plane_sweep.load_plan(sweep_path)
    assert sweep.reference_root == reference.output_root, (
        f"Sweep reference_root {sweep.reference_root} differs from frozen output_root {reference.output_root}.")
    return FullVectorAcquisitionPlan(name=paths.name, reference=reference, sweep=sweep)


def run(plan: FullVectorAcquisitionPlan) -> None:
    """Regenerate the frozen reference artifacts, then run the sampled plane sweep."""
    frozen_starting_model.run(plan.reference)
    sampled_plane_sweep.run(plan.sweep)
    publish_report(plan.output_root, plan.output_root / "final_analysis")


def _cumulative(record: dict[str, Any], field: str) -> list[float] | None:
    """Return measured per-stage rates as cumulative bits per full-vector float."""
    rates = record.get(field)
    return None if rates is None else np.cumsum(rates).tolist()


def _point(record: dict[str, Any], *, final_only: bool = False) -> dict[str, Any]:
    """Build an actual full-vector final-codec RD point set from one completed record."""
    wmape = record["stage_wmapes"]
    server_rates = _cumulative(record, "server_si_rans_stage_rates")
    native_rates = _cumulative(record, "coder_stage_rates")
    assert server_rates is not None and native_rates is not None
    selection = slice(-1, None) if final_only else slice(None)
    return {"server_si_rans_stage_rates": server_rates[selection], "coder_stage_rates": native_rates[selection],
            "stage_wmapes": wmape[selection],
            "wmape_db": rd_metrics.wmape_to_db(np.asarray(wmape[selection], dtype=np.float64)).tolist()}


def _stage_rows(label: str, record: dict[str, Any], *, final_only: bool = False) -> list[list[object]]:
    """Build the shared stage schema, leaving unmeasured values blank."""
    fields = ("quantizer_prior_stage_rates", "temporal_si_prior_stage_rates", "server_si_prior_stage_rates",
              "coder_stage_rates", "temporal_si_rans_stage_rates", "server_si_rans_stage_rates")
    stages = [_cumulative(record, field) for field in fields]
    indices = [len(record["stage_wmapes"]) - 1] if final_only else list(range(len(record["stage_wmapes"])))
    rows = []
    for stage in indices:
        rows.append([label, stage + 1,
                     record.get("marginal_rate") if stage == len(record["stage_wmapes"]) - 1 else None,
                     values[stage] if (values := stages[0]) is not None else None,
                     stages[1][stage] if stages[1] is not None else None,
                     (stages[2][stage] if stages[2] is not None else
                      record.get("server_si_prior_rate") if stage == len(record["stage_wmapes"]) - 1 else None),
                     *(values[stage] if values is not None and stage < len(values) else None for values in stages[3:]),
                     f"{rd_metrics.wmape_to_db(np.asarray([record['stage_wmapes'][stage]], dtype=np.float64))[0]:.6f} ({record['stage_wmapes'][stage]:.6f}%)"])
    return rows


def publish_report(output_root: Path, destination: Path) -> None:
    """Publish the seed-43 full-vector and acquisition-prefix RD comparison."""
    manifest = json.loads((output_root / "test_config.json").read_text())
    runs = [json.loads(path.read_text()) for path in sorted((output_root / "cases").glob("*/*/complete.json"))]
    runs = [run for run in runs if run["fit_seed"] == 43]
    assert runs, f"No completed seed-43 cases in {output_root}."
    assert all(run["identity"] == manifest["identity"] for run in runs), "Sweep completion identity mismatch."
    assert all(run["record"]["symbol_error_rate"] == 0 for run in runs)
    by_method = {run["method"]: run for run in runs}
    assert len(by_method) == len(runs), "Expected one completed seed-43 record per method."
    target_sizes = {run["record"]["model_size"] for run in runs}
    assert len(target_sizes) == 1, f"Mismatched target sizes across seed-43 cases: {target_sizes}."
    target_size, = target_sizes
    assert manifest["plan"]["seeds"] == [43] or manifest["plan"]["seeds"] == (43,), (
        "Supplemental report scope is one seed-43 fit.")
    reference_plan = manifest["reference_manifest"]["plan"]
    assert reference_plan["target_round"] == 5 and reference_plan["target_client"] == 0, (
        "Supplemental report scope is round 5, target client 0.")

    curves: dict[str, dict[str, Any]] = {}
    records: dict[str, dict[str, Any]] = {}
    methods: dict[str, str] = {}
    for method, run in by_method.items():
        record = run["record"]
        if method == "O":
            label = "O"
            curves[label], records[label] = _point(record), record
        else:
            sample_count = record.get("sample_count")
            assert sample_count is not None, f"S method {method} lacks sample_count."
            if sample_count == target_size:
                label, acquisition = "S full final", "S full acquisition"
                final = _point(record)
                assert np.allclose(final["stage_wmapes"], final["stage_wmapes"][-1])
                assert np.allclose(final["server_si_rans_stage_rates"], final["server_si_rans_stage_rates"][-1])
                assert np.allclose(final["coder_stage_rates"], final["coder_stage_rates"][-1])
                curves[label], records[label] = _point(record, final_only=True), record
                methods[label] = methods[acquisition] = method
                acquisition_rates = record.get("sample_stage_cumulative_coder_rates")
                acquisition_wmapes = record.get("sample_stage_wmape")
                assert acquisition_rates is not None and acquisition_wmapes is not None, (
                    f"Full-vector S {method} lacks measured acquisition-prefix rates or distortions.")
                assert len(acquisition_rates) == len(acquisition_wmapes)
                assert np.isclose(final["stage_wmapes"][-1], acquisition_wmapes[-1])
                assert np.isclose(final["server_si_rans_stage_rates"][-1], acquisition_rates[-1])
                assert np.isclose(final["coder_stage_rates"][-1], acquisition_rates[-1])
                curves[acquisition] = {"server_si_rans_stage_rates": acquisition_rates,
                                       "coder_stage_rates": acquisition_rates,
                                       "stage_wmapes": acquisition_wmapes,
                                       "wmape_db": rd_metrics.wmape_to_db(np.asarray(acquisition_wmapes)).tolist()}
                records[acquisition] = record
            else:
                assert 0 < sample_count < target_size, f"Invalid sample_count for {method}: {sample_count}."
                label = f"S n={sample_count / 1_000_000:g}M"
                curves[label], records[label] = _point(record), record
                methods[label] = method
        if method == "O":
            methods[label] = method

    labels = tuple(curves)
    matrices = {source: {row: {column: (gap if min(len(curves[row][source]), len(curves[column][source])) > 1
        and np.isfinite(gap := sampled_plane_sweep.curve_gap(curves[row], curves[column], source)) else None)
        for column in labels} for row in labels}
        for source in ("server_si_rans_stage_rates", "coder_stage_rates")}
    destination.mkdir(parents=True, exist_ok=True)
    metadata = {label: {"sample_metadata_mib": record.get("sample_metadata_size"),
                        "sample_metadata_bits_per_float": (8 * record["sample_metadata_size"] * 1024**2 / target_size
                                                            if record.get("sample_metadata_size") is not None else None),
                        "sample_packet_bytes": record.get("sample_packet_bytes"),
                        "sample_packet_bits_per_float": (8 * record["sample_packet_bytes"] / target_size
                                                          if record.get("sample_packet_bytes") is not None else None)}
                for label, record in records.items() if record.get("sample_count") is not None}
    (destination / "full_vector_rd.json").write_text(json.dumps(
        {"scope": "round 5, client 0, fit seed 43; no frozen rounds or client exclusions",
         "methods": methods, "curves": curves, "directed_rate_gaps_percent": matrices,
         "sample_metadata": metadata}, indent=2))

    rows: list[list[object]] = []
    for label, record in records.items():
        if label == "S full acquisition":
            sample = record
            prior = sample.get("sample_stage_prior_rate")
            rates = sample.get("sample_stage_cumulative_coder_rates")
            distortions = sample.get("sample_stage_wmape")
            assert prior is not None and rates is not None and distortions is not None
            for stage, (prior_rate, rate, wmape) in enumerate(zip(np.cumsum(prior), rates, distortions, strict=True), start=1):
                rows.append([label, stage, None, float(prior_rate), None, None,
                             rate, None, rate,
                             f"{rd_metrics.wmape_to_db(np.asarray([wmape]))[0]:.6f} ({wmape:.6f}%)"])
        else:
            rows.extend(_stage_rows(label, record, final_only=label == "S full final"))

    lines = ["# Seed-43 full-vector RD comparison", "",
             "Round 5, client 0, fit seed 43; one trained target and no frozen rounds. With and without symmetric client exclusions is identical: no exclusions, 1/1 retained.",
             "O assumes the decoder has its retained starting model. O and final S priors are fine-tuned on the full target by the measured sweep. A full-vector acquisition-prefix prior uses the model trained on baseline client 1 and stays frozen for current client 0; it is reported as joint/frozen, with no prior refit.",
             "Full-SI rANS is primary. Measured coder rates include stream framing; sample metadata size is listed separately and is not distributed across stages. Model weights are excluded.", "",
             "## Equal-distortion rate changes (%)", "",
             "Complete directed matrices; row versus column, negative favors the row. Each reverse entry is recomputed. A one-point full-vector S final output has no RD gap."]
    for title, source in (("Full-SI rANS", "server_si_rans_stage_rates"), ("Native transport", "coder_stage_rates")):
        lines += ["", f"### {title}", ""]
        lines.extend(["", "```text", sampled_plane_sweep.matrix_text(curves, source), "```"])
    lines += ["", "## Stage RD measurements", "",
              "Rates are cumulative bits per full-gradient float. Scalar marginal and full-SI prior totals appear only at the final measured stage when stage rates are unavailable. Acquisition uses its frozen prior in the joint/pre-fit column; other prior-fit columns are unavailable.", "",
              "| Method | Stage | Marginal | Joint/pre-fit or frozen prior | Temporal prior | Full-SI prior | Native rANS | Temporal rANS | Full-SI rANS | WMAPE dB (raw %) |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for row in rows:
        lines.append("| " + " | ".join("—" if value is None else (f"{value:.6f}" if isinstance(value, (float, np.floating)) else str(value))
                                        for value in row) + " |")
    lines += ["", "## Acquisition packet and metadata", "",
              "The complete serialized sample packet is measured directly and kept separate from the symbol-stream rates. Metadata-only size is also shown; no per-stage allocation is inferred.", "",
              "| Method | Sample packet bytes | Packet bits/full float | Metadata MiB | Metadata bits/full float |", "|---|---:|---:|---:|---:|"]
    for label, values in metadata.items():
        cells = (values["sample_packet_bytes"], values["sample_packet_bits_per_float"],
                 values["sample_metadata_mib"], values["sample_metadata_bits_per_float"])
        lines.append(f"| {label} | " + " | ".join("—" if value is None else f"{value:.6f}" for value in cells) + " |")
    (destination / "full_vector_rd.md").write_text("\n".join(lines) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7.5, 5))
    for label, point in curves.items():
        axis.plot(point["server_si_rans_stage_rates"], point["wmape_db"], "o-" if len(point["wmape_db"]) > 1 else "o",
                  label=label)
    axis.set(xlabel="Full-SI rANS (bits/float)", ylabel="WMAPE (dB)", title="Full-vector final and acquisition-prefix RD")
    axis.grid(alpha=0.2)
    axis.legend()
    figure.tight_layout()
    figure.savefig(destination / "full_vector_rd.png", dpi=180)
    plt.close(figure)


def main() -> None:
    """Run the composed plan or serve live plot refreshes for the detached supervisor."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--runner-pid", type=int)
    parser.add_argument("--control-dir", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.runner_pid is not None:
        assert args.control_dir is not None
        watch(args.path, args.runner_pid, args.control_dir, plot_module=__spec__.name,
              source_paths=(Path(__file__), Path(frozen_starting_model.__file__),
                            Path(sampled_plane_sweep.__file__),
                            Path(__file__).with_name("starting_model_tables.py"),
                            Path(rd_metrics.__file__)))
    elif args.out is not None:
        sampled_plane_sweep.publish(args.path, args.out)
        publish_report(args.path, args.out)
    else:
        run(load_plan(args.path))


if __name__ == "__main__":
    main()
