"""CPU-only audit of a zero-wire spatial neighbor predictor for convolution kernels."""

from __future__ import annotations

from importlib import import_module

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from importlib import import_module

_vector_audit = import_module("Experiments.Protocol_test.Archive_final_experiment_reports.2026-10_sampled_codec.code.analyze_vector_distortion")
ROOT, SOURCE = _vector_audit.ROOT, _vector_audit.SOURCE
from FL_code.FL_core.explicit_cache import content_hash
from FL_code.FL_core.models import initialize_model
from FL_code.FL_core.utils import StateDictManager
from FL_code.run_fl import FLConfig

OUTPUT = ROOT / "_" / "experiments" / "s_setup_spatial_refiner_20261014"
AUDIT_VECTOR = ROOT / "_" / "experiments" / "s_distortion_audit_20261014" / "vector" / "source_vectors.pt"
S_WEIGHTS = ROOT / "_" / "experiments" / "s_received_mae_five_seed_20261012" / "cases" / \
    "current_e1_mae_received_prefix_bins_seed43" / "target" / "weights.pt"
S_PAYLOAD = S_WEIGHTS.parent / "payload.bin"
SAMPLE_BINS = ROOT / "_" / "experiments" / "s_setup_conditional_calibration_20261014" / "seed43" / \
    "verified_sample_bins_uint8.npz"
MANIFEST = SAMPLE_BINS.with_name("verified_sample_bins_manifest.json")


def _metrics(target: torch.Tensor, prediction: torch.Tensor) -> dict[str, float]:
    """Compare one predictor with raw targets using correlation, R², MAE and WMAPE."""
    target = target.double()
    prediction = prediction.double()
    centered = target - target.mean()
    residual = prediction - target
    target_ss = centered.square().sum()
    target_abs = target.abs().sum()
    correlation = torch.corrcoef(torch.stack((target, prediction)))[0, 1]
    return {
        "correlation": float(correlation),
        "r2": float(1 - residual.square().sum() / target_ss),
        "mae": float(residual.abs().mean()),
        "wmape_percent": float(100 * residual.abs().sum() / target_abs),
        "mean_abs_target": float(target.abs().mean()),
    }


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write audit rows as CSV with explicit headers."""
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run() -> None:
    """Score sample-neighbor predictions on the held-out raw vector without fitting a model."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    torch.serialization.add_safe_globals([slice])
    vector = torch.load(AUDIT_VECTOR, map_location="cpu", weights_only=True)
    target: torch.Tensor = vector["target"].float()
    slices: tuple[slice, ...] = vector["slices"]
    weights = torch.load(S_WEIGHTS, map_location="cpu", weights_only=True)
    indices: torch.Tensor = weights["sample_indices"].long().cpu()
    sample_teacher: torch.Tensor = weights["sample_reconstruction"].float().cpu()
    with np.load(SAMPLE_BINS) as archive:
        bins = torch.from_numpy(archive["bins"].copy())
    manifest = json.loads(MANIFEST.read_text())
    assert tuple(bins.shape) == tuple(manifest["shape"])
    assert content_hash(indices) == manifest["sample_indices_hash"]
    assert content_hash(bins) == manifest["sample_bins_content_hash"]
    assert bins.shape[1] == indices.numel() == sample_teacher.numel()

    fl_config = FLConfig.model_validate_json((ROOT / "Experiments/Protocol_test/plans/svhn_30c_fl_config.json").read_text())
    manager = StateDictManager(initialize_model(fl_config, torch.device("cpu")))
    assert len(manager.keys) == len(slices)
    sample_mask = torch.zeros(target.numel(), dtype=torch.bool)
    sample_mask[indices] = True
    teacher_vector = torch.zeros_like(target)
    teacher_vector[indices] = sample_teacher
    rows: list[dict[str, Any]] = []
    pooled: dict[str, list[torch.Tensor]] = {name: [] for name in ("target", "neighbor", "neighbor_zero_fallback", "zero", "sample_layer_mean")}
    pooled_neighbor_counts: list[torch.Tensor] = []
    kernel_count = 0
    included_coordinates = 0
    no_neighbor_coordinates = 0

    for layer, (name, shape, part) in enumerate(zip(manager.keys, manager.shapes, slices, strict=True)):
        if len(shape) != 4 or tuple(shape[-2:]) != (3, 3):
            continue
        layer_target = target[part].reshape(shape)
        layer_mask = sample_mask[part].reshape(shape)
        layer_teacher = teacher_vector[part].reshape(shape)
        channels = shape[0] * shape[1]
        values = layer_teacher.reshape(1, channels, 3, 3)
        present = layer_mask.reshape(1, channels, 3, 3).to(torch.float32)
        kernel = torch.ones((channels, 1, 3, 3), dtype=torch.float32)
        kernel[:, :, 1, 1] = 0
        neighbor_sum = F.conv2d(values, kernel, padding=1, groups=channels).reshape(shape)
        neighbor_count = F.conv2d(present, kernel, padding=1, groups=channels).reshape(shape)
        neighbor_prediction = neighbor_sum / neighbor_count.clamp_min(1)
        eval_mask = ~layer_mask
        observed_target = layer_target[eval_mask]
        observed_neighbor = neighbor_prediction[eval_mask]
        observed_count = neighbor_count[eval_mask]
        has_neighbor = observed_count > 0
        sample_layer_mean = float(layer_teacher[layer_mask].mean())
        neighbor_zero_fallback = torch.where(has_neighbor, observed_neighbor, torch.zeros_like(observed_neighbor))
        layer_mean_prediction = torch.full_like(observed_target, sample_layer_mean)
        candidates = {
            "neighbor": observed_neighbor[has_neighbor],
            "neighbor_zero_fallback": neighbor_zero_fallback,
            "zero": torch.zeros_like(observed_target),
            "sample_layer_mean": layer_mean_prediction,
        }
        for baseline, prediction in candidates.items():
            measured_target = observed_target[has_neighbor] if baseline == "neighbor" else observed_target
            row = {
                "parameter": name,
                "shape": "x".join(map(str, shape)),
                "coordinates": observed_target.numel(),
                "sampled_fraction": float(layer_mask.float().mean()),
                "neighbor_coverage": float(has_neighbor.float().mean()),
                "no_neighbor_fraction": float((~has_neighbor).float().mean()),
                "mean_neighbor_count": float(observed_count.float().mean()),
                "mean_neighbor_count_when_present": float(observed_count[has_neighbor].float().mean()) if has_neighbor.any() else 0.0,
                "predictor": baseline,
                **_metrics(measured_target, prediction),
            }
            rows.append(row)
            if baseline in pooled:
                pooled[baseline].append(prediction)
                if baseline == "neighbor":
                    pooled["target"].append(measured_target)
        pooled_neighbor_counts.append(observed_count)
        kernel_count += channels
        included_coordinates += observed_target.numel()
        no_neighbor_coordinates += int((~has_neighbor).sum())

    _write(OUTPUT / "layer_neighbor_metrics.csv", rows)
    overall_rows = []
    for predictor in ("neighbor", "neighbor_zero_fallback", "zero", "sample_layer_mean"):
        prediction = torch.cat(pooled[predictor])
        target_for_predictor = torch.cat(pooled["target"]) if predictor == "neighbor" else torch.cat([
            target[part][~sample_mask[part]] for shape, part in zip(manager.shapes, slices, strict=True)
            if len(shape) == 4 and tuple(shape[-2:]) == (3, 3)
        ])
        overall_rows.append({
            "predictor": predictor,
            "coordinates": target_for_predictor.numel(),
            "sampled_kernel_count": kernel_count,
            "no_neighbor_coordinates": no_neighbor_coordinates,
            "no_neighbor_fraction": no_neighbor_coordinates / included_coordinates,
            "mean_neighbor_count": float(torch.cat(pooled_neighbor_counts).float().mean()),
            **_metrics(target_for_predictor, prediction),
        })
    _write(OUTPUT / "overall_neighbor_metrics.csv", overall_rows)
    report = [
        "# Spatial sample-neighbor prediction audit",
        "",
        "Uses seed-43 raw current target only for held-out scoring. The neighbor predictor sees only the actual received sample reconstruction at sampled coordinates; it averages sampled values among the other eight positions in each independent 3×3 convolution kernel. Sample coordinates are never used as their own neighbors.",
        "",
        f"Included {kernel_count:,} independent 3×3 kernels across {len(rows) // 4} convolution tensors; held-out unsampled positions: {included_coordinates:,}.",
        "",
        "The neighbor-only row scores positions with at least one sampled neighbor. `neighbor_zero_fallback` scores every held-out position, assigning zero where the kernel has no received neighbor. `sample_layer_mean` uses the received sample's mean within each tensor.",
        "",
        "```",
        json.dumps(overall_rows, indent=2),
        "```",
        "",
    ]
    (OUTPUT / "report.md").write_text("\n".join(report))
    print("\n".join(report))


if __name__ == "__main__":
    run()
