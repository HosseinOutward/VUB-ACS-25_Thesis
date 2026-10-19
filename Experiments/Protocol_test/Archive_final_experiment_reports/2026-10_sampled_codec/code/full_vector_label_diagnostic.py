"""Replay full-vector S weights on the raw target and report label-acquisition charges."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import select
from time import perf_counter
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict
import torch

from . import full_vector_acquisition
from Experiments.Protocol_test.live_plot import watch
from .starting_model_comparison import _MeasuredOracleCodec
from .starting_model_tables import curve_gap, matrix_text
from FL_code.FL_core.explicit_cache import PickleCodec, TorchCodec, content_hash
from FL_code.FL_core.utils import payload_size_mib
from FL_code.FL_core.codec import record_reconstruction_metrics
from FL_code.cancer_protocol.wz_quantizer import WZcfgQuant


class LabelDiagnosticPlan(BaseModel):
    """Name the completed acquisition sweep, its source problem and diagnostic output."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str
    source_root: Path
    output_root: Path
    fit_device: str = "cuda:0"

    @property
    def cases(self) -> tuple[str, ...]:
        """Expose the one replay case to the detached supervisor."""
        return ("labels_only",)


def load_plan(path: Path) -> LabelDiagnosticPlan:
    """Resolve source, reference and output paths relative to the diagnostic plan."""
    plan = LabelDiagnosticPlan.model_validate_json(path.read_text())
    return plan.model_copy(update={key: (path.parent / getattr(plan, key)).resolve()
                                   for key in ("source_root", "output_root")})


def _await_source(source_root: Path) -> None:
    """Wait for the specific source runner to exit when its O/full-S cases are incomplete."""
    completed = [json.loads(path.read_text()) for path in source_root.glob("cases/*/target/complete.json")]
    has_o = any(item.get("method") == "O" for item in completed)
    has_full_s = any(item["record"].get("sample_count") is not None
                     and item["record"]["sample_count"] == item["record"]["model_size"]
                     for item in completed)
    if has_o and has_full_s:
        return
    control = source_root.parent / f"{source_root.name}_control" / "supervisor.json"
    supervisor = json.loads(control.read_text())
    runner_pid = supervisor["runner_pid"]
    print(f"Waiting for source runner {runner_pid}: {source_root}", flush=True)
    try:
        fd = os.pidfd_open(runner_pid)
    except ProcessLookupError:
        return
    try:
        select.select([fd], [], [])
    finally:
        os.close(fd)


def _charged(record: dict[str, Any], *, prior_rate: float, coder_rate: float,
             marginal_rate: float | None = None) -> dict[str, Any]:
    """Return a copy with acquisition prior and transport costs charged at stage one."""
    result = json.loads(json.dumps(record))
    for field in ("quantizer_prior_stage_rates", "server_si_prior_stage_rates"):
        if result.get(field):
            result[field][0] += prior_rate
    for field in ("coder_stage_rates", "server_si_rans_stage_rates"):
        if result.get(field):
            result[field][0] += coder_rate
    for stages, total in (("quantizer_prior_stage_rates", "quantizer_prior_rate"),
                          ("server_si_prior_stage_rates", "server_si_prior_rate"),
                          ("coder_stage_rates", "coder_rate"),
                          ("server_si_rans_stage_rates", "server_si_rans_rate")):
        if result.get(stages):
            result[total] = sum(result[stages])
    if marginal_rate is not None:
        result["marginal_rate"] = marginal_rate
    return result


def evaluate(plan: LabelDiagnosticPlan) -> dict[str, Any]:
    """Encode and decode the raw target with retained full-S weights and frozen priors."""
    _await_source(plan.source_root)
    manifest = json.loads((plan.source_root / "test_config.json").read_text())
    reference = manifest["reference_manifest"]
    completion_paths = sorted((plan.source_root / "cases").glob("*/*/complete.json"))
    completions = [(path, json.loads(path.read_text())) for path in completion_paths]
    assert all(item["identity"] == manifest["identity"] for _, item in completions), "Source completion identity mismatch."
    full = [(path, item) for path, item in completions
            if item["record"].get("sample_count") is not None
            and item["record"]["sample_count"] == item["record"]["model_size"]]
    assert len(full) == 1, f"Expected one completed full-vector S source case, found {len(full)}."
    source_path, source = full[0]
    assert source["record"]["symbol_error_rate"] == 0
    reference_root = Path(reference["plan"]["output_root"])
    reference_manifest = json.loads((reference_root / "test_config.json").read_text())
    assert reference_manifest == reference, f"Source reference manifest changed: {reference_root}"
    problem_path, = (reference_root / "problem").glob("*.pkl")
    problem = PickleCodec().load(problem_path)
    assert content_hash(problem["target"]) == reference_manifest["target_hash"]
    assert content_hash(tuple(content_hash(value.materialize()) for value in problem["si"])) == reference["si_hash"]
    weights_path = source_path.with_name("weights.pt")
    weights = TorchCodec().load(weights_path)
    config = WZcfgQuant.model_validate(reference["plan"]["quantizer"]).model_copy(
        update={"num_planes": 3, "warm_training": True})
    torch.cuda.set_device(torch.device(plan.fit_device))
    codec = _MeasuredOracleCodec(config.model_dump(exclude={"norm_slices"}) | {
        "sd_slices": problem["slices"], "rans_lanes": 2048}, "OR")
    codec.build_quantizer(None, list(problem["si"]))
    quantizer_state = codec.quantizer.coding_model.state_dict()
    native = {key: weights["native"][key] for key in quantizer_state}
    joint = {key: weights["joint"][key] for key in quantizer_state}
    assert all(torch.equal(native[key], joint[key]) for key in quantizer_state if not key.startswith("conditional")), (
        "Full-S native and joint weights disagree outside the separately fitted conditional prior.")
    codec.quantizer.coding_model.load_state_dict(native)
    codec.quantizer.side_info_list_used = list(problem["si"])
    codec.quantizer.vector_size = problem["target"].numel()
    codec.quantizer.quantizer_prior_stage_rates = tuple(source["record"]["normal_quantizer_prior_stage_rates"])
    codec.quantizer.training_provenance = source["record"].get("quantizer_training_provenance")
    codec._quantizer_prior_model = codec.quantizer.coding_model.copy_for_prior_retraining()
    codec._quantizer_prior_model.load_state_dict(joint)
    codec.round_name_full = "F"
    before = content_hash(codec.quantizer.coding_model.state_dict())
    record = codec.create_r_record(reference["plan"]["target_round"], reference["plan"]["target_client"])
    record.model_size = problem["target"].numel()
    codec.pre_encode_training_steps(problem["target"])
    record.pre_encode_training_seconds = 0.0
    started = perf_counter()
    payload = codec.encode(problem["target"], record)
    record.encode_seconds = perf_counter() - started
    started = perf_counter()
    reconstruction = codec.decode(payload, record)
    record.decode_seconds = perf_counter() - started
    record.total_seconds = record.encode_seconds + record.decode_seconds
    record.final_bytes = payload_size_mib(payload)
    record.update_record_fields(**record_reconstruction_metrics(problem["target"], reconstruction))
    assert record.symbol_error_rate == 0
    assert np.allclose(record.quantizer_prior_stage_rates,
                       source["record"]["normal_quantizer_prior_stage_rates"], rtol=2e-5), (
        "Replayed joint prior rates differ from the full-S source record.")
    assert before == content_hash(codec.quantizer.coding_model.state_dict()), "Frozen S weights changed during diagnostic replay."
    raw = record.to_dict()
    n = record.model_size
    sample_prior_rate = source["record"]["sample_prior_rate"]
    sample_coder_rate = source["record"]["sample_coder_rate"]
    assert sample_prior_rate is not None and sample_coder_rate is not None
    packet_rate = 8 * source["record"]["sample_packet_bytes"] / n
    result = {"source_identity": manifest["identity"], "source_method": source["method"],
              "source_case": source["record"].get("sample_count"), "target_hash": reference_manifest["target_hash"],
              "weights_hash": content_hash(weights), "frozen_state_hash": before, "weights_unchanged": True,
              "symbol_errors": raw["symbol_error_rate"], "record_symbols_only": raw,
              "record_acquisition_charged_rans": _charged(raw, prior_rate=sample_prior_rate,
                                                             coder_rate=sample_coder_rate,
                                                             marginal_rate=raw["marginal_rate"] + source["record"]["marginal_rate"]),
              "record_acquisition_charged_packet": _charged(raw, prior_rate=sample_prior_rate,
                                                               coder_rate=packet_rate,
                                                               marginal_rate=raw["marginal_rate"] + source["record"]["marginal_rate"]),
              "sample_packet_bytes": source["record"]["sample_packet_bytes"],
              "sample_metadata_mib": source["record"]["sample_metadata_size"],
              "sample_prior_bits_per_float": sample_prior_rate,
              "sample_coder_bits_per_float": sample_coder_rate,
              "sample_packet_bits_per_float": packet_rate,
              "source_fit_mode": source["record"]["sample_fit_mode"],
              "source_quantizer_training_provenance": source["record"].get("quantizer_training_provenance"),
              "acquisition_cost_basis": "complete source sample packet once per full-vector float",
              "_payload": payload, "_record": record}
    return result


def publish_report(plan: LabelDiagnosticPlan, diagnostic: dict[str, Any], destination: Path | None = None) -> None:
    """Publish the source curves and same-distortion full-vector label diagnostic views."""
    destination = destination or plan.output_root
    source_manifest = json.loads((plan.source_root / "test_config.json").read_text())
    assert source_manifest["identity"] == diagnostic["source_identity"], "Diagnostic source identity changed."
    source_runs = [json.loads(path.read_text()) for path in sorted((plan.source_root / "cases").glob("*/*/complete.json"))]
    assert all(run["identity"] == diagnostic["source_identity"] for run in source_runs)
    reference_plan = source_manifest["reference_manifest"]["plan"]
    curves: dict[str, dict[str, Any]] = {}
    records: dict[str, dict[str, Any]] = {}
    for run in source_runs:
        record = run["record"]
        label = ("O" if run["method"] == "O" else
                 "S n=3.6M" if record.get("sample_count") == 3_600_000 else "S full final")
        if label == "S full final":
            curves[label], records[label] = full_vector_acquisition._point(record, final_only=True), record
        else:
            curves[label], records[label] = full_vector_acquisition._point(record), record
    for label, key in (("trained S labels: symbols only", "record_symbols_only"),
                       ("trained S labels + acquisition, rANS", "record_acquisition_charged_rans"),
                       ("trained S labels + acquisition, packet", "record_acquisition_charged_packet")):
        record = diagnostic[key]
        curves[label] = full_vector_acquisition._point(record)
        records[label] = record
    labels = tuple(curves)
    gaps = {source: {row: {column: (gap if np.isfinite(gap := curve_gap(curves[row], curves[column], source)) else None)
                if min(len(curves[row][source]), len(curves[column][source])) > 1 else None
                for column in labels} for row in labels} for source in ("server_si_rans_stage_rates", "coder_stage_rates")}
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "diagnostic.json").write_text(json.dumps({"scope": reference_plan,
        "source_identity": diagnostic["source_identity"], "curves": curves,
        "directed_rate_gaps_percent": gaps, "weights_unchanged": diagnostic["weights_unchanged"],
        "source_quantizer_training_provenance": diagnostic["source_quantizer_training_provenance"],
        "acquisition_cost_basis": diagnostic["acquisition_cost_basis"]}, indent=2))
    lines = ["# Full-vector S training-label diagnostic", "",
             "The full-vector S model was trained on decoded quantized labels with its encoder frozen during the final S fit. This diagnostic reuses those fitted weights without another fit, then evaluates on the original raw target and transmits all three fitted-model symbol planes. The symbols-only curve excludes acquisition costs deliberately. Stream-paid rates add measured sample prior/coder rates; packet-paid transport uses the complete serialized packet instead of its bare acquisition stream. The packet-paid prior columns retain the stream-paid cross-entropies; packet bytes are not treated as entropy estimates. Model-weight availability retains the source O/S assumption.",
             "", "Scope: round 5, client 0, fit seed 43; one trained target, no frozen rounds. With/without symmetric client exclusions is identical: no exclusions, 1/1 retained. The source native prior was fitted on the full target; the replay performs no new fit.",
             "", "## Equal-distortion rate changes (%)", "", "Directed matrices; row versus column, negative favors the row. One-point full-vector final records have no curve gap."]
    for title, field in (("Full-SI rANS", "server_si_rans_stage_rates"), ("Native transport", "coder_stage_rates")):
        lines.extend(["", f"### {title}", "", "```text", matrix_text(curves, field), "```"])
    lines.extend(["", "## Measurements", "", "Rates are cumulative bits per full-gradient float. All three trained-label views have the same WMAPE at each stage; only acquisition charges differ.", "",
                  "| Method | Stage | Marginal | Joint/pre-fit prior | Temporal prior | Full-SI prior | Native rANS | Temporal rANS | Full-SI rANS | WMAPE dB (raw %) |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"])
    for label, record in records.items():
        lines.extend("| " + " | ".join("—" if value is None else (f"{value:.6f}" if isinstance(value, (float, np.floating)) else str(value)) for value in row) + " |"
                     for row in full_vector_acquisition._stage_rows(label, record, final_only=label == "S full final"))
    lines.extend(["", "## Acquisition accounting", "",
                  "| Sample packet bytes | Packet bits/float | Sample prior bits/float | Sample coder bits/float | Sample metadata MiB | Source fit mode |",
                  "|---:|---:|---:|---:|---:|---|"])
    lines.append("| " + " | ".join((str(diagnostic["sample_packet_bytes"]),
        f"{diagnostic['sample_packet_bits_per_float']:.6f}",
        f"{diagnostic['sample_prior_bits_per_float']:.6f}",
        f"{diagnostic['sample_coder_bits_per_float']:.6f}",
        f"{diagnostic['sample_metadata_mib']:.6f}",
        str(diagnostic["source_fit_mode"]))) + " |")
    (destination / "diagnostic.md").write_text("\n".join(lines) + "\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(9, 6))
    for label, point in curves.items():
        axis.plot(point["server_si_rans_stage_rates"], point["wmape_db"], "o-", label=label)
    axis.set(xlabel="Full-SI rANS / packet-adjusted rate (bits/float)", ylabel="WMAPE (dB)",
             title="Received full-vector labels: fitted model versus O")
    axis.grid(alpha=.2)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(destination / "diagnostic.png", dpi=160)
    plt.close(figure)


def run(plan: LabelDiagnosticPlan) -> None:
    """Evaluate saved S weights after the source runner finishes, then publish the report."""
    assert not plan.output_root.exists(), f"Diagnostic output already exists: {plan.output_root}"
    result = evaluate(plan)
    plan.output_root.mkdir(parents=True, exist_ok=True)
    payload = result.pop("_payload")
    measured_record = result.pop("_record")
    match = {"plan": plan.model_dump(mode="json"), "source_identity": result["source_identity"]}
    identity = content_hash(match)
    (plan.output_root / "test_config.json").write_text(json.dumps({"identity": identity, **match}, indent=2))
    (plan.output_root / "diagnostic_payload.json").write_text(json.dumps(result, indent=2))
    case = plan.output_root / "cases/labels_only/target"
    case.mkdir(parents=True, exist_ok=True)
    (case / "payload.bin").write_bytes(payload)
    record = result["record_symbols_only"]
    measured_record.append_record_to_csv(case)
    completion = {"identity": identity, "method": "labels_only", "fit_seed": 43,
                  "record": record, "diagnostic": result}
    (case / "complete.json").write_text(json.dumps(completion, indent=2))
    publish_report(plan, result)


def main() -> None:
    """Run the queued diagnostic or service detached live-plot refreshes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--runner-pid", type=int)
    parser.add_argument("--control-dir", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.runner_pid is not None:
        assert args.control_dir is not None
        watch(args.path, args.runner_pid, args.control_dir, plot_module=__spec__.name,
              source_paths=(Path(__file__), Path(__file__).with_name("full_vector_acquisition.py"),
                            Path(__file__).with_name("starting_model_comparison.py")))
    elif args.out is not None:
        manifest = json.loads((args.path / "test_config.json").read_text())
        plan = LabelDiagnosticPlan.model_validate(manifest["plan"])
        diagnostic = json.loads((args.path / "diagnostic_payload.json").read_text())
        publish_report(plan, diagnostic, args.out)
    else:
        run(load_plan(args.path))


if __name__ == "__main__":
    main()
