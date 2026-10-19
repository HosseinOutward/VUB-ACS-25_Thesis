"""Aggregate verified spatial-blend scores with matched five-seed S and O records."""

from __future__ import annotations

from importlib import import_module

import copy
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from importlib import import_module

_seed_tables = import_module("Experiments.Protocol_test.Archive_final_experiment_reports.2026-10_sampled_codec.code.five_seed_tables")
mean_points, mean_rate = _seed_tables.mean_points, _seed_tables.mean_rate
_comparison_tables = import_module("Experiments.Protocol_test.Archive_final_experiment_reports.2026-10_sampled_codec.code.starting_model_tables")
curve_gap, matrix_text = _comparison_tables.curve_gap, _comparison_tables.matrix_text

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENTS = ROOT / "_" / "experiments"
OUTPUT = EXPERIMENTS / "s_setup_spatial_refiner_20261014"
S_ROOT = EXPERIMENTS / "s_received_mae_five_seed_20261012"
O_ROOT = EXPERIMENTS / "s_dedicated_refiner_coldfit_five_seed_20261011"


def report() -> Path:
    """Validate all five exact packet scores and report pooled and selected matched RD curves."""
    runs: dict[int, dict[str, Any]] = {}
    for seed in range(43, 48):
        directory = OUTPUT if seed == 43 else OUTPUT / f"seed{seed}"
        scores = list(csv.DictReader((directory / "whole_vector_beta_score.csv").open()))
        assert len(scores) == 3 and [int(row["stage"]) for row in scores] == [1, 2, 3]
        probe_report = (directory / "sample_fitted_beta_report.md").read_text()
        marker = "Artifact provenance:\n```json\n"
        assert marker in probe_report, f"Spatial provenance missing for seed {seed}."
        provenance = json.loads(probe_report.split(marker, 1)[1].split("\n```", 1)[0])
        s_case = S_ROOT / "cases" / f"current_e1_mae_received_prefix_bins_seed{seed}/target/complete.json"
        o_case = O_ROOT / "cases" / f"O_seed{seed}/target/complete.json"
        s_run, o_run = json.loads(s_case.read_text()), json.loads(o_case.read_text())
        assert s_run["fit_seed"] == o_run["fit_seed"] == seed
        assert all(row["sample_coordinates_unchanged"] == "True" for row in scores)
        assert all(float(row["full_si_rans_bits_per_float_unchanged"]) ==
                   float(s_run["record"]["server_si_rans_rate"]) for row in scores)
        assert provenance["sample_indices_hash"] == s_run["sample_indices_hash"]
        assert provenance["saved_s_weights_hash"]
        assert all(row["received_symbol_digest"].split()[0].split("=")[1]
                   == row["received_symbol_digest"].split()[1].split("=")[1] for row in scores)
        assert all(abs(float(row["original_wmape_percent"]) - expected) < 0.02
                   for row, expected in zip(scores, s_run["record"]["stage_wmapes"], strict=True))
        spatial_record = copy.deepcopy(s_run["record"])
        spatial_record["stage_wmapes"] = [float(row["spatial_blend_wmape_percent"]) for row in scores]
        runs[seed] = {"O": o_run["record"], "S_original": s_run["record"], "S_spatial": spatial_record,
                      "scores": scores, "provenance": provenance}

    individual = {(method, seed): mean_points([runs[seed][method]])
                  for method in ("O", "S_original", "S_spatial") for seed in runs}
    valid = [point for point in individual.values()
             if np.all(np.diff(point["wmape_db"]) < 0)
             and np.all(np.diff(point["server_si_rans_stage_rates"]) > 0)]
    low = max(min(point["wmape_db"]) for point in valid)
    high = min(max(point["wmape_db"]) for point in valid)
    assert low < high
    ranked = {method: sorted(runs, key=lambda seed: (mean_rate(individual[method, seed], low, high), seed))
              for method in ("O", "S_original", "S_spatial")}
    cohorts: dict[str, dict[str, dict[str, Any]]] = {}
    for label, population in (("all_five", {method: list(range(43, 48)) for method in ranked}),
                              ("best_three", {method: ranked[method][:3] for method in ranked})):
        cohorts[label] = {method: mean_points([runs[seed][method] for seed in seeds])
                          for method, seeds in population.items()}

    lines = ["# Five-seed spatial S setup audit", "",
             "The radius-1 3×3 spatial blend is fitted on received sample labels only, excludes each center label, and modifies only unsampled ordinary coefficients with at least one received neighbor. All sample coordinates, symbols, prior rates, sample cost, and ordinary rANS rates are held fixed. Each seed passed exact sample packet and ordinary symbol-digest checks before raw-target scoring.", "",
             f"Seeds 43–47. Ranking span for independent best-three selection: [{low:.6f}, {high:.6f}] WMAPE dB, common to all individual O/S curves. Each method selects its three lowest mean full-SI rANS rates over this span; all-five means are untrimmed. Cumulative stage rates and raw WMAPE are averaged before dB conversion and RD comparison.", "",
             "## Per-seed stages", "",
             "| Seed | Stage | O WMAPE % | S original % | S spatial % | Gain (points) | Full-SI rANS b/float | Modified ordinary coordinates | Digest |", "|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for seed in runs:
        for stage, score in enumerate(runs[seed]["scores"]):
            lines.append(f"| {seed} | {stage + 1} | {runs[seed]['O']['stage_wmapes'][stage]:.6f} | "
                         f"{runs[seed]['S_original']['stage_wmapes'][stage]:.6f} | "
                         f"{runs[seed]['S_spatial']['stage_wmapes'][stage]:.6f} | "
                         f"{float(score['whole_vector_gain_points']):+.6f} | "
                         f"{float(score['full_si_rans_bits_per_float_unchanged']):.9f} | "
                         f"{int(score['modified_unsampled_coordinate_count']):,} | `{score['received_symbol_digest']}` |")
    lines += ["", "## Mean stage RD", "", "Rates are cumulative bits per full-vector float; all stage rates remain unchanged under blending.", ""]
    for label, methods in cohorts.items():
        lines += [f"### {label.replace('_', ' ').title()}", "",
                  "| Method | Stage | Full-SI rANS b/float | WMAPE dB (raw %) |", "|---|---:|---:|---:|"]
        for method, point in methods.items():
            for stage in range(3):
                lines.append(f"| {method} | {stage + 1} | {point['server_si_rans_stage_rates'][stage]:.9f} | "
                             f"{point['wmape_db'][stage]:.6f} ({point['stage_wmapes'][stage]:.6f}%) |")
        lines += ["", "Full directed equal-distortion full-SI rANS rate changes (%), row versus column; negative favors the row. Reverse entries are recomputed.", "", "```text",
                  matrix_text(methods, "server_si_rans_stage_rates"), "```", "",
                  "Native transport matrix (these S/O cases use full-SI rANS):", "", "```text",
                  matrix_text(methods, "coder_stage_rates"), "```", ""]
    lines += ["## Stage-gain variability", "", "Per-seed WMAPE gain is original minus spatial (positive means lower distortion after blending). Mean and population standard deviation are in percentage points.", "",
              "| Stage | Mean gain (pp) | Population SD (pp) | Min | Max |", "|---:|---:|---:|---:|---:|"]
    for stage in range(3):
        gains = np.array([float(data["scores"][stage]["whole_vector_gain_points"]) for data in runs.values()])
        lines.append(f"| {stage + 1} | {gains.mean():.6f} | {gains.std():.6f} | {gains.min():.6f} | {gains.max():.6f} |")
    lines += ["## Seed selection", "", "| Method | Ranked seeds, best first | Retained best three |", "|---|---|---|"]
    for method, seeds in ranked.items():
        lines.append(f"| {method} | {', '.join(map(str, seeds))} | {', '.join(map(str, seeds[:3]))} |")
    lines += ["", "## Paired per-seed full-SI gaps", "", "Negative favors the row; each direction is recomputed over its own shared distortion interval, so reverse percentages need not be exact negatives.", "",
              "| Seed | S original vs O (%) | S spatial vs O (%) | S spatial vs S original (%) | S original vs S spatial (%) |", "|---:|---:|---:|---:|---:|"]
    for seed in runs:
        paired = [curve_gap(individual[(row, seed)], individual[(column, seed)], "server_si_rans_stage_rates")
                  for row, column in (("S_original", "O"), ("S_spatial", "O"), ("S_spatial", "S_original"),
                                      ("S_original", "S_spatial"))]
        lines.append(f"| {seed} | " + " | ".join(f"{value:+.6f}" for value in paired) + " |")

    metadata_proxy: dict[tuple[str, int], float] = {}
    metadata_records: dict[tuple[str, int], dict[str, Any]] = {}
    for seed, data in runs.items():
        for method in ("O", "S_original", "S_spatial"):
            record = copy.deepcopy(data[method])
            metadata_proxy[(method, seed)] = 8 * 2**20 * (
                float(record.get("meta_data_size") or 0.0) + float(record.get("sample_metadata_size") or 0.0)
            ) / float(record["model_size"])
            for rate_field in ("server_si_rans_stage_rates", "coder_stage_rates"):
                record[rate_field][0] += metadata_proxy[(method, seed)]
            metadata_records[(method, seed)] = record
    lines += ["", "## Metadata-size adjusted estimate", "",
              "This separate proxy adds `8 * 2^20 * (meta_data_size + sample_metadata_size) / model_size` once to stage 1. It estimates standalone compressed metadata size and is not an exact additive wire-fragment measurement. Spatial S reuses the original S metadata cost.", ""]
    metadata_cohorts: dict[str, dict[str, dict[str, Any]]] = {}
    for label, population in (("all_five", {method: list(range(43, 48)) for method in ranked}),
                              ("best_three", {method: ranked[method][:3] for method in ranked})):
        methods = {method: mean_points([metadata_records[(method, seed)] for seed in seeds])
                   for method, seeds in population.items()}
        metadata_cohorts[label] = methods
        lines += [f"### {label.replace('_', ' ').title()}", "",
                  "| Method | Stage | Full-SI plus metadata proxy (b/float) | WMAPE dB (raw %) |", "|---|---:|---:|---:|"]
        for method, point in methods.items():
            for stage in range(3):
                lines.append(f"| {method} | {stage + 1} | {point['server_si_rans_stage_rates'][stage]:.9f} | "
                             f"{point['wmape_db'][stage]:.6f} ({point['stage_wmapes'][stage]:.6f}%) |")
        lines += ["", "Full directed equal-distortion rate changes (%), row versus column; negative favors the row.", "", "```text",
                  matrix_text(methods, "server_si_rans_stage_rates"), "```", "",
                  "Native transport matrix with the same metadata proxy:", "", "```text",
                  matrix_text(methods, "coder_stage_rates"), "```", ""]
        gaps = {method: curve_gap(methods[method], methods["O"], "server_si_rans_stage_rates")
                for method in ("S_original", "S_spatial")}
        lines.append(f"S_original versus O: {gaps['S_original']:+.6f}%; S_spatial versus O: {gaps['S_spatial']:+.6f}%.\n")
    lines += ["Metadata proxy added by method and seed (b/float):", "", "| Seed | O | S original | S spatial |", "|---:|---:|---:|---:|"]
    for seed in runs:
        lines.append(f"| {seed} | " + " | ".join(
            f"{metadata_proxy[(method, seed)]:.9f}" for method in ("O", "S_original", "S_spatial")) + " |")
    lines += ["", "For these single-client cases, native transport is the same full-SI rANS stream; the two matrices should match within numerical precision.", ""]
    lines += ["", "## Sample and beta provenance", "", "| Seed | Sample indices hash | Sample bins hash | Beta artifact hash | Ordinary digest hash |", "|---:|---|---|---|---|"]
    for seed, data in runs.items():
        lines.append(f"| {seed} | `{data['provenance']['sample_indices_hash']}` | "
                     f"`{data['provenance']['sample_bins_hash']}` | `{data['provenance']['beta_artifact_hash']}` | "
                     f"`{data['scores'][0]['received_symbol_digest']}` |")

    destination = OUTPUT / "five_seed_spatial_rd_report.md"
    destination.write_text("\n".join(lines))
    (OUTPUT / "five_seed_spatial_rd_points.json").write_text(json.dumps(
        {"common_distortion_db": [low, high], "ranked_seeds": ranked, "cohorts": cohorts,
         "metadata_adjusted_cohorts": metadata_cohorts,
         "metadata_proxy_bpf": {f"{method}:{seed}": value for (method, seed), value in metadata_proxy.items()}}, indent=2))
    return destination


if __name__ == "__main__":
    print(report())
