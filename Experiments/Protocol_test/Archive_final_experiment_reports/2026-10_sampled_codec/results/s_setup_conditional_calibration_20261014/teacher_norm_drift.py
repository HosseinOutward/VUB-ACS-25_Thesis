"""Compare actual-target and received-teacher normalization statistics by model slice."""

from __future__ import annotations

from importlib import import_module

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from importlib import import_module

_sample_audit = import_module("Experiments.Protocol_test.Archive_final_experiment_reports.2026-10_sampled_codec.code.analyze_sample_distortion")
DEFAULT_VECTORS, read_vectors = _sample_audit.DEFAULT_VECTORS, _sample_audit.read_vectors
from FL_code.FL_core.utils import decompress_data_list, normalization_params

ROOT = Path(__file__).resolve().parents[3]
CASE = ROOT / "_" / "experiments" / "s_received_mae_five_seed_20261012" / "cases" / "current_e1_mae_received_prefix_bins_seed43" / "target"
OUTPUT = Path(__file__).resolve().parent


def run() -> None:
    """Measure sample teacher scale and center drift against transmitted raw-target factors."""
    torch.set_num_threads(4)
    target, _, slices, provenance = read_vectors(DEFAULT_VECTORS)
    weights: dict[str, Any] = torch.load(CASE / "weights.pt", map_location="cpu", weights_only=True)
    outer = decompress_data_list((CASE / "payload.bin").read_bytes())
    packet = decompress_data_list(outer["sample_payload"])
    indices = weights["sample_indices"].long()
    assert torch.equal(indices, packet.indices())
    sample_target = target[indices]
    teacher = weights["sample_reconstruction"].float()
    bounds = np.array([part.stop for part in slices], dtype=np.int64)
    group_ids = np.searchsorted(bounds, indices.numpy(), side="right")
    factors = packet.metadata.norm_factors.numpy().astype(np.float64)
    assert factors.shape == (len(slices), 2)
    rows: list[dict[str, float | int]] = []
    for group, (part, (scale, center)) in enumerate(zip(slices, factors, strict=True)):
        selected = torch.from_numpy(group_ids == group)
        raw = sample_target[selected]
        decoded = teacher[selected]
        if raw.numel() < 100:
            rows.append(dict(group=group, points=int(raw.numel()), full_raw_scale=float(scale),
                             full_raw_center=float(center), sampled_raw_scale=float("nan"),
                             sampled_raw_center=float("nan"), teacher_scale=float("nan"), teacher_center=float("nan"),
                             sampled_raw_scale_over_full=float("nan"), teacher_scale_over_full=float("nan"),
                             teacher_over_sampled_raw_scale=float("nan"),
                             sampled_raw_center_shift_in_full_sigma=float("nan"),
                             teacher_center_shift_in_full_sigma=float("nan"),
                             teacher_minus_raw_sample_center_in_full_sigma=float("nan")))
            continue
        raw_sample_scale, raw_sample_center = normalization_params(raw)
        teacher_scale, teacher_center = normalization_params(decoded)
        rows.append(dict(
            group=group, points=int(selected.sum()),
            full_raw_scale=float(scale), full_raw_center=float(center),
            sampled_raw_scale=raw_sample_scale, sampled_raw_center=raw_sample_center,
            teacher_scale=teacher_scale, teacher_center=teacher_center,
            sampled_raw_scale_over_full=float(raw_sample_scale / scale),
            teacher_scale_over_full=float(teacher_scale / scale),
            teacher_over_sampled_raw_scale=float(teacher_scale / raw_sample_scale),
            sampled_raw_center_shift_in_full_sigma=float((raw_sample_center - center) / scale),
            teacher_center_shift_in_full_sigma=float((teacher_center - center) / scale),
            teacher_minus_raw_sample_center_in_full_sigma=float((teacher_center - raw_sample_center) / scale),
        ))
    with (OUTPUT / "teacher_norm_drift_seed43.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    valid_rows = [row for row in rows if np.isfinite(row["teacher_over_sampled_raw_scale"])]
    weights_by_group = np.array([row["points"] for row in valid_rows], dtype=np.float64)
    scale_ratios = np.array([row["teacher_over_sampled_raw_scale"] for row in valid_rows], dtype=np.float64)
    center_shifts = np.array([row["teacher_minus_raw_sample_center_in_full_sigma"] for row in valid_rows], dtype=np.float64)
    summary = dict(
        seed=43, target_hash=provenance["target_content_hash"], sample_index_count=int(indices.numel()),
        sample_fraction=float(indices.numel() / target.numel()),
        weighted_median_teacher_to_raw_sample_robust_scale=float(np.median(scale_ratios)),
        point_weighted_mean_teacher_to_raw_sample_robust_scale=float(np.average(scale_ratios, weights=weights_by_group)),
        min_teacher_to_raw_sample_scale=float(scale_ratios.min()), max_teacher_to_raw_sample_scale=float(scale_ratios.max()),
        median_teacher_center_shift_in_full_sigma=float(np.median(center_shifts)),
        point_weighted_mean_teacher_center_shift_in_full_sigma=float(np.average(center_shifts, weights=weights_by_group)),
        max_abs_teacher_center_shift_in_full_sigma=float(np.abs(center_shifts).max()),
        groups_with_teacher_scale_below_90pct=int(np.sum(scale_ratios < 0.9)),
        groups_with_teacher_scale_above_110pct=int(np.sum(scale_ratios > 1.1)),
        largest_scale_contraction_groups=[valid_rows[index]["group"] for index in np.argsort(scale_ratios)[:10]],
        largest_center_shift_groups=[valid_rows[index]["group"] for index in np.argsort(np.abs(center_shifts))[-10:][::-1]],
        note="The current fit explicitly reuses transmitted raw-target normalization factors; teacher_scale/center are counterfactual robust stats computed only to quantify xhat distribution drift.",
    )
    (OUTPUT / "teacher_norm_drift_seed43.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run()
