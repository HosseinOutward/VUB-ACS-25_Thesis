"""Audit sample-fitted post-decode spatial blends on seed-43 convolution weights."""

from __future__ import annotations

from importlib import import_module

import argparse
import csv
import json
import pickle
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from importlib import import_module

_vector_audit = import_module("Experiments.Protocol_test.Archive_final_experiment_reports.2026-10_sampled_codec.code.analyze_vector_distortion")
ROOT, S_ROOT, SOURCE, _decode, _quantizer = (_vector_audit.ROOT, _vector_audit.S_ROOT, _vector_audit.SOURCE, _vector_audit._decode, _vector_audit._quantizer)
from FL_code.cancer_protocol.sampled_codec import SamplePayload
from FL_code.FL_core.explicit_cache import content_hash
from FL_code.FL_core.utils import decompress_data_list
from FL_code.run_fl import FLConfig
from FL_code.FL_core.models import initialize_model
from FL_code.FL_core.utils import StateDictManager
from FL_code.cancer_protocol.wz_quantizer import WZcfgQuant

OUTPUT = ROOT / "_" / "experiments" / "s_setup_spatial_refiner_20261014"
SOURCE_VECTORS = OUTPUT.parent / "s_distortion_audit_20261014/vector/source_vectors.pt"
SAMPLE_BINS = ROOT / "_" / "experiments" / "s_setup_conditional_calibration_20261014" / "seed43" / \
    "verified_sample_bins_uint8.npz"
SAMPLE_MANIFEST = SAMPLE_BINS.with_name("verified_sample_bins_manifest.json")


def _weighted_median(values: torch.Tensor, weights: torch.Tensor) -> float:
    """Return the weighted median used by scalar L1 regression."""
    order = values.argsort(stable=True)
    sorted_values, sorted_weights = values[order], weights[order]
    position = torch.searchsorted(sorted_weights.cumsum(0), sorted_weights.sum() / 2).clamp_max(values.numel() - 1)
    return float(sorted_values[position].clamp(0, 1))


def _metrics(target: torch.Tensor, prediction: torch.Tensor) -> dict[str, float]:
    """Return WMAPE and relative L1 change for a held-out parameter slice."""
    target, prediction = target.double(), prediction.double()
    target_l1 = target.abs().sum()
    error = (prediction - target).abs().sum()
    return {"wmape_percent": float(100 * error / target_l1), "target_l1": float(target_l1),
            "prediction_l1": float(prediction.abs().sum())}


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write compact tabular diagnostics."""
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _run(device: torch.device, score_raw: bool, seed: int = 43, output: Path | None = None,
         received_bins_override: torch.Tensor | None = None,
         manifest_override: dict[str, Any] | None = None) -> None:
    """Fit spatial blend weights from received sample labels and score verified full-vector outputs."""
    output = output or (OUTPUT if seed == 43 else OUTPUT / f"seed{seed}")
    output.mkdir(parents=True, exist_ok=True)
    torch.serialization.add_safe_globals([slice])
    vector = torch.load(SOURCE_VECTORS,
                        map_location="cpu", weights_only=True)
    slices: tuple[slice, ...] = vector["slices"]
    vector_size = slices[-1].stop
    del vector
    s_case = S_ROOT / "cases" / f"current_e1_mae_received_prefix_bins_seed{seed}/target"
    s_weights = torch.load(s_case / "weights.pt", map_location="cpu", weights_only=True)
    indices: torch.Tensor = s_weights["sample_indices"].long().cpu()
    teacher: torch.Tensor = s_weights["sample_reconstruction"].float().cpu()
    if received_bins_override is not None:
        received_bins = received_bins_override.cpu().long()
        assert manifest_override is not None
        manifest = manifest_override
    elif seed == 43:
        with np.load(SAMPLE_BINS) as archive:
            received_bins = torch.from_numpy(archive["bins"].copy()).long()
        manifest = json.loads(SAMPLE_MANIFEST.read_text())
    else:
        raise ValueError("Seeds other than 43 must supply bins decoded from their exact sample packet.")
    assert content_hash(indices) == manifest["sample_indices_hash"]
    assert content_hash(received_bins.to(torch.uint8)) == manifest["sample_bins_content_hash"]
    assert torch.equal(indices, indices.sort().values)
    assert indices.numel() == manifest.get("shape", [0, indices.numel()])[1]
    assert indices.numel() == teacher.numel() == received_bins.shape[1]
    sample_rank = torch.full((vector_size,), -1, dtype=torch.int32)
    sample_rank[indices] = torch.arange(indices.numel(), dtype=torch.int32)

    with SOURCE.open("rb") as stream:
        problem = pickle.load(stream)
    si = tuple(problem["si"])
    config = json.loads((ROOT / "_" / "experiments" / "frozen_starting_svhn_seed43_rtx3090_20261007" /
                         "test_config.json").read_text())["plan"]["quantizer"]
    fl_config = FLConfig.model_validate_json((ROOT / "Experiments/Protocol_test/plans/svhn_30c_fl_config.json").read_text())
    manager = StateDictManager(initialize_model(fl_config, torch.device("cpu")))
    assert len(manager.keys) == len(manager.shapes) == len(slices)
    assert tuple((part.start, part.stop) for part in slices) == tuple(
        (part.start, part.stop) for part in manager.get_slices())
    assert all(part.stop - part.start == int(np.prod(shape))
               for part, shape in zip(slices, manager.shapes, strict=True))
    del problem

    full_payload = decompress_data_list((s_case / "payload.bin").read_bytes())
    _, metadata = full_payload["payload_content"]
    sample_scales = torch.empty(vector_size, dtype=torch.float32)
    sample_centers = torch.empty_like(sample_scales)
    for part, (scale, center) in zip(slices, metadata.norm_factors, strict=True):
        sample_scales[part] = scale
        sample_centers[part] = center
    quantizer = _quantizer(config, slices, si, s_weights, "S", indices, teacher)
    quantizer.coding_model.to(device)
    quantizer.coding_model.eval()
    side_info = quantizer.side_info_tensor(metadata)

    # Split a bounded, deterministic sample subset per tensor for beta fit and held-out validation.
    selected_ranks: list[torch.Tensor] = []
    tensor_indices: list[tuple[str, torch.Size, slice, torch.Tensor, torch.Tensor]] = []
    for name, shape, part in zip(manager.keys, manager.shapes, slices, strict=True):
        if len(shape) != 4 or tuple(shape[-2:]) != (3, 3):
            continue
        local_ranks = sample_rank[part]
        ranks = local_ranks[local_ranks >= 0].to(torch.long)
        generator = torch.Generator().manual_seed(20261014 + len(tensor_indices))
        if ranks.numel() > 8192:
            ranks = ranks[torch.randperm(ranks.numel(), generator=generator)[:8192]]
        fit_ranks_for_tensor, validation_ranks = ranks[:4096], ranks[4096:]
        tensor_indices.append((name, shape, part, fit_ranks_for_tensor, validation_ranks))
        selected_ranks.extend((fit_ranks_for_tensor, validation_ranks))
    fit_ranks = torch.cat(selected_ranks).sort().values
    fit_indices = indices[fit_ranks]

    old_sample_stages = torch.empty((3, fit_ranks.numel()), dtype=torch.float32)
    with torch.inference_mode():
        for start in range(0, fit_ranks.numel(), 8192):
            stop = min(start + 8192, fit_ranks.numel())
            rank_batch = fit_ranks[start:stop]
            coordinate_batch = fit_indices[start:stop]
            codes = [F.one_hot(received_bins[stage, rank_batch].to(device), quantizer.bins_per_plane).float()
                     for stage in range(3)]
            decoded = quantizer.coding_model.decode(codes, side_info[coordinate_batch.to(device)])
            old_normalized = torch.stack([value.flatten().cpu() for value in decoded])
            old_sample_stages[:, start:stop] = (
                old_normalized * sample_scales[coordinate_batch] + sample_centers[coordinate_batch])

    metric_rows: list[dict[str, Any]] = []
    overall: dict[int, dict[str, list[torch.Tensor]]] = {
        stage: {key: [] for key in ("target", "old", "neighbor", "blended")}
        for stage in range(1, 4)
    }
    fitted_betas: dict[tuple[str, int], float] = {}
    sample_context_count = 0
    sample_context_max_count = 0
    fit_lookup = torch.full((indices.numel(),), -1, dtype=torch.long)
    fit_lookup[fit_ranks] = torch.arange(fit_ranks.numel())
    for name, shape, part, train_ranks, validation_ranks in tensor_indices:
        layer_sample_mask = sample_rank[part].reshape(shape) >= 0
        layer_rank_grid = sample_rank[part].reshape(shape)
        layer_teacher = torch.zeros(shape, dtype=torch.float32)
        layer_teacher[layer_sample_mask] = teacher[layer_rank_grid[layer_sample_mask].long()]
        channels = shape[0] * shape[1]
        spatial = layer_teacher.reshape(1, channels, 3, 3)
        present = layer_sample_mask.reshape(1, channels, 3, 3).float()
        kernel = torch.ones((channels, 1, 3, 3), dtype=torch.float32)
        kernel[:, :, 1, 1] = 0
        neighbor_sum = F.conv2d(spatial, kernel, padding=1, groups=channels).reshape(shape)
        neighbor_count = F.conv2d(present, kernel, padding=1, groups=channels).reshape(shape)
        potential_count = F.conv2d(torch.ones_like(present), kernel, padding=1, groups=channels).reshape(shape)
        sample_context_count += int(neighbor_count[layer_sample_mask].sum())
        sample_context_max_count += int(potential_count[layer_sample_mask].sum())
        neighbor = neighbor_sum / neighbor_count.clamp_min(1)
        train_positions = fit_lookup[train_ranks]
        validation_positions = fit_lookup[validation_ranks]
        train_local = torch.zeros(part.stop - part.start, dtype=torch.bool)
        train_local[indices[train_ranks] - part.start] = True
        validation_local = torch.zeros(part.stop - part.start, dtype=torch.bool)
        validation_local[indices[validation_ranks] - part.start] = True
        train_local = train_local.reshape(shape)
        validation_local = validation_local.reshape(shape)
        fit_target = teacher[train_ranks]
        fit_neighbor = neighbor[train_local]
        fit_count = neighbor_count[train_local]
        valid_fit = fit_count > 0
        fit_target, fit_neighbor = fit_target[valid_fit], fit_neighbor[valid_fit]
        fit_old = old_sample_stages[:, train_positions][:, valid_fit]
        validation_target = teacher[validation_ranks]
        validation_neighbor = neighbor[validation_local]
        validation_count = neighbor_count[validation_local]
        validation_old = old_sample_stages[:, validation_positions]
        validation_covered = validation_count > 0
        assert fit_target.numel() == fit_neighbor.numel() == fit_old.shape[1]
        assert validation_target.numel() == validation_neighbor.numel() == validation_old.shape[1]

        for stage in range(3):
            delta_fit = fit_neighbor - fit_old[stage]
            ratio = torch.where(delta_fit != 0, (fit_target - fit_old[stage]) / delta_fit, torch.zeros_like(delta_fit))
            beta = _weighted_median(ratio, delta_fit.abs()) if bool((delta_fit.abs() > 0).any()) else 0.0
            fitted_betas[name, stage + 1] = beta
            old_validation = validation_old[stage]
            blended = old_validation + beta * (validation_neighbor - old_validation)
            blended[~validation_covered] = old_validation[~validation_covered]
            stage_row = {"stage": stage + 1, "beta": beta, "train_count": fit_target.numel(),
                         "validation_count": validation_target.numel(),
                         "validation_no_neighbor_fraction": float((~validation_covered).float().mean()),
                         "old": _metrics(validation_target, old_validation),
                         "blend": _metrics(validation_target, blended)}
            overall[stage + 1]["target"].append(validation_target)
            overall[stage + 1]["old"].append(old_validation)
            overall[stage + 1]["neighbor"].append(validation_neighbor)
            overall[stage + 1]["blended"].append(blended)
            metric_rows.append({"parameter": name, "shape": "x".join(map(str, shape)), **stage_row})
    _write(output / "sample_fitted_beta_by_tensor.csv", metric_rows)
    overall_rows = []
    for stage, values in overall.items():
        overall_target = torch.cat(values["target"])
        for name in ("old", "neighbor", "blended"):
            overall_rows.append({"stage": stage, "predictor": name, "coordinates": overall_target.numel(),
                                 **_metrics(overall_target, torch.cat(values[name]))})
    _write(output / "sample_fitted_beta_overall.csv", overall_rows)
    beta_hash = content_hash(sorted((name, stage, beta) for (name, stage), beta in fitted_betas.items()))
    provenance = {
        "sample_manifest_hash": content_hash(manifest),
        "sample_indices_hash": manifest["sample_indices_hash"],
        "sample_bins_hash": manifest["sample_bins_content_hash"],
        "saved_s_weights_hash": content_hash(s_weights["native"]),
        "beta_artifact_hash": beta_hash,
        "probe_source_hash": content_hash(Path(__file__).read_text()),
        "sample_context_count": sample_context_count,
        "sample_context_max_count": sample_context_max_count,
        "sample_context_coverage_fraction": sample_context_count / sample_context_max_count,
    }
    raw_rows: list[dict[str, Any]] = []
    if score_raw:
        # Raw target values enter only after all coefficients have been frozen.
        vector = torch.load(SOURCE_VECTORS,
                            map_location="cpu", weights_only=True)
        target: torch.Tensor = vector["target"].float()
        del vector
        assert target.numel() == vector_size
        provenance["source_vector_hash"] = content_hash(target)
        with torch.inference_mode():
            full_quantizer = _quantizer(config, slices, si, s_weights, "S", indices, teacher)
            full_quantizer.coding_model.to(device)
            full_quantizer.coding_model.eval()
            full_stages, _, digest_check, decoded_metadata = _decode(
                s_case / "payload.bin", full_quantizer, target, "S", indices)
        assert digest_check.split("regenerated=")[1].split()[0] == digest_check.split("header=")[1].split()[0]
        assert decoded_metadata.norm_factors.equal(metadata.norm_factors)
        record = next(csv.DictReader((s_case / "compression_records.csv").open()))
        expected_wmapes = json.loads(record["stage_wmapes"])
        server_rans_stages = json.loads(record["server_si_rans_stage_rates"])
        sample_rans_stages = json.loads(record["sample_stage_prior_rate"])
        target_denominator = target.abs().mean()
        ordinary = torch.ones(target.numel(), dtype=torch.bool)
        ordinary[indices] = False
        blended_stages = full_stages.clone()
        modified_counts = [0, 0, 0]
        for name, shape, part, _, _ in tensor_indices:
            layer_mask = sample_rank[part].reshape(shape) >= 0
            layer_rank_grid = sample_rank[part].reshape(shape)
            layer_teacher = torch.zeros(shape, dtype=torch.float32)
            layer_teacher[layer_mask] = teacher[layer_rank_grid[layer_mask].long()]
            channels = shape[0] * shape[1]
            spatial = layer_teacher.reshape(1, channels, 3, 3)
            present = layer_mask.reshape(1, channels, 3, 3).float()
            kernel = torch.ones((channels, 1, 3, 3), dtype=torch.float32)
            kernel[:, :, 1, 1] = 0
            neighbor_sum = F.conv2d(spatial, kernel, padding=1, groups=channels).reshape(shape)
            neighbor_count = F.conv2d(present, kernel, padding=1, groups=channels).reshape(shape)
            neighbor = neighbor_sum / neighbor_count.clamp_min(1)
            apply_mask = (~layer_mask) & (neighbor_count > 0)
            for stage in range(1, 4):
                if fitted_betas[name, stage] != 0:
                    modified_counts[stage - 1] += int(apply_mask.sum())
                old = full_stages[stage - 1, part].reshape(shape)
                candidate = old + fitted_betas[name, stage] * (neighbor - old)
                blended_stages[stage - 1, part].reshape(shape)[apply_mask] = candidate[apply_mask]
        for stage in range(3):
            before = (full_stages[stage] - target).abs().mean() / target_denominator * 100
            after = (blended_stages[stage] - target).abs().mean() / target_denominator * 100
            sample_before = (full_stages[stage, indices] - target[indices]).abs().mean() / target_denominator * 100
            sample_after = (blended_stages[stage, indices] - target[indices]).abs().mean() / target_denominator * 100
            ordinary_before = (full_stages[stage, ordinary] - target[ordinary]).abs().mean() / target_denominator * 100
            ordinary_after = (blended_stages[stage, ordinary] - target[ordinary]).abs().mean() / target_denominator * 100
            assert abs(float(before) - float(expected_wmapes[stage])) < 0.02, (
                f"Verified stage-{stage + 1} WMAPE differs from the saved record.")
            raw_rows.append({
                "stage": stage + 1, "original_wmape_percent": float(before),
                "spatial_blend_wmape_percent": float(after),
                "whole_vector_gain_points": float(before - after),
                "ordinary_original_wmape_percent": float(ordinary_before),
                "ordinary_blend_wmape_percent": float(ordinary_after),
                "sample_original_wmape_percent": float(sample_before),
                "sample_blend_wmape_percent": float(sample_after),
                "sample_coordinates_unchanged": bool(torch.equal(blended_stages[stage, indices], full_stages[stage, indices])),
                "received_symbol_digest": digest_check,
                "full_si_rans_bits_per_float_unchanged": record["server_si_rans_rate"],
                "full_si_rans_stage_rates_bits_per_float_unchanged": server_rans_stages,
                "sample_rans_stage_rates_bits_per_float_unchanged": sample_rans_stages,
                "sample_coder_rate_bits_per_float_unchanged": record["sample_coder_rate"],
                "sample_prior_rate_bits_per_float_unchanged": record["sample_prior_rate"],
                "sample_coder_overhead_rate_bits_per_float_unchanged": record["sample_coder_overhead_rate"],
                "modified_unsampled_coordinate_count": modified_counts[stage],
                "beta_artifact_hash": beta_hash,
            })
        _write(output / "whole_vector_beta_score.csv", raw_rows)
    report = [
        "# Sample-fitted spatial blend probe",
        "",
        "The radius-1 predictor averages decoded sample labels at other positions in the same finite 3×3 kernel. Interior, edge, and corner positions have 8, 5, or 3 possible neighbors. A separate beta per parameter tensor and decoded stage is fitted by L1 on 4,096 received sample labels against the old S decoder output at those sample coordinates. It is validated on a separate 4,096 sample labels per tensor. The raw target is not used in this beta fit or sample validation.",
        "The sample-neighbor context always contains all received labels, but each prediction excludes the label at its own coordinate. No coordinates without a received spatial neighbor are modified. Raw-target scoring follows exact full-vector re-encoding and requires its rANS symbol digest to match the saved payload. The post-decoder blend changes no symbol, prior or payload; sample coordinates remain unchanged.",
        "",
        "Artifact provenance:",
        "```json",
        json.dumps(provenance, indent=2),
        "```",
        "",
        "```",
        json.dumps(overall_rows, indent=2),
        "```",
        "",
        *( ["Verified raw-target whole-vector scores:", "", "```", json.dumps(raw_rows, indent=2), "```", ""] if score_raw
           else ["Whole-vector raw-target scoring was not requested.", ""] ),
    ]
    (output / "sample_fitted_beta_report.md").write_text("\n".join(report))
    print("\n".join(report))


def run() -> None:
    """Run the read-only probe on its selected device; exact payload verification requires CUDA."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--sample-only", action="store_true",
                         help="Fit and validate beta on received labels, without reading raw target for scoring.")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        _run(device, not args.sample_only)
    else:
        with patch("torch.cuda.is_available", return_value=False):
            _run(device, not args.sample_only)


if __name__ == "__main__":
    run()
