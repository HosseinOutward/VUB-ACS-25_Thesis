"""Sample-only L1 spatial correction for decoder-side 3×3 convolution kernels."""

from __future__ import annotations

from collections.abc import Sequence
from math import prod

import torch
import torch.nn.functional as F


def refine_received_spatial_stages(
    stages: torch.Tensor,
    sample_indices: torch.Tensor,
    sample_teacher: torch.Tensor,
    sample_model_stages: torch.Tensor,
    parameter_shapes: Sequence[torch.Size],
    parameter_slices: Sequence[slice],
) -> tuple[torch.Tensor, dict[tuple[int, int], float]]:
    """Blend each decoded stage toward a received-sample neighbor mean using sample-only L1 betas."""
    assert stages.ndim == 2
    vector_size = stages.shape[1]
    indices = sample_indices.to(device="cpu", dtype=torch.long)
    teacher = sample_teacher.detach().to(device="cpu", dtype=torch.float32).flatten()
    old_samples = sample_model_stages.detach().to(device="cpu", dtype=torch.float32)
    assert indices.numel() > 0 and old_samples.shape == (stages.shape[0], indices.numel())
    assert teacher.numel() == indices.numel() and torch.equal(indices, indices.sort().values)
    assert indices.unique().numel() == indices.numel() and int(indices.min()) >= 0 and int(indices.max()) < vector_size
    assert parameter_shapes and len(parameter_shapes) == len(parameter_slices)
    assert all(part.start is not None and part.stop is not None and part.step in (None, 1)
               and part.stop - part.start == prod(shape)
               for shape, part in zip(parameter_shapes, parameter_slices, strict=True))
    assert parameter_slices[0].start == 0 and parameter_slices[-1].stop == vector_size
    assert all(left.stop == right.start
               for left, right in zip(parameter_slices, parameter_slices[1:]))

    output = stages.detach().to(device="cpu", dtype=torch.float32).clone()
    output[:, indices] = teacher
    sample_rank = torch.full((vector_size,), -1, dtype=torch.long)
    sample_rank[indices] = torch.arange(indices.numel())
    betas: dict[tuple[int, int], float] = {}

    for parameter, (shape, part) in enumerate(zip(parameter_shapes, parameter_slices, strict=True)):
        if len(shape) != 4 or tuple(shape[-2:]) != (3, 3):
            continue
        local_rank = sample_rank[part].reshape(shape)
        sample_mask = local_rank >= 0
        rank_grid = local_rank.clamp_min(0)
        context = torch.zeros(shape, dtype=torch.float32)
        context[sample_mask] = teacher[rank_grid[sample_mask]]
        channels = shape[0] * shape[1]
        context = context.reshape(1, channels, 3, 3)
        present = sample_mask.reshape(1, channels, 3, 3).float()
        kernel = torch.ones((channels, 1, 3, 3), dtype=torch.float32)
        kernel[:, :, 1, 1] = 0
        neighbor_sum = F.conv2d(context, kernel, padding=1, groups=channels).reshape(shape)
        neighbor_count = F.conv2d(present, kernel, padding=1, groups=channels).reshape(shape)
        neighbor = neighbor_sum / neighbor_count.clamp_min(1)
        fit_neighbor = neighbor[sample_mask]
        fit_count = neighbor_count[sample_mask]
        fit_old = old_samples[:, local_rank[sample_mask]]

        for stage in range(stages.shape[0]):
            delta = fit_neighbor - fit_old[stage]
            valid = (fit_count > 0) & (delta != 0)
            if valid.any():
                ratios = ((teacher[rank_grid[sample_mask]] - fit_old[stage])[valid] / delta[valid]).clamp(0, 1)
                weights = delta[valid].abs()
                order = ratios.argsort(stable=True)
                beta = float(ratios[order][torch.searchsorted(weights[order].cumsum(0), weights.sum() / 2)
                                             .clamp_max(ratios.numel() - 1)])
            else:
                beta = 0.0
            betas[parameter, stage] = beta
            layer_output = output[stage, part].reshape(shape)
            apply = (~sample_mask) & (neighbor_count > 0)
            layer_output[apply] += beta * (neighbor[apply] - layer_output[apply])
            output[stage, part] = layer_output.flatten()

    return output, betas
