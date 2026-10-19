"""Run matched spatial-blend audits from each seed's actually received sample packet."""

from __future__ import annotations

from importlib import import_module

import argparse
import importlib.util
import json
import pickle
from pathlib import Path

import torch

from importlib import import_module

_vector_audit = import_module("Experiments.Protocol_test.Archive_final_experiment_reports.2026-10_sampled_codec.code.analyze_vector_distortion")
ROOT, S_ROOT, SOURCE, _quantizer = (_vector_audit.ROOT, _vector_audit.S_ROOT, _vector_audit.SOURCE, _vector_audit._quantizer)
from FL_code.cancer_protocol.sampled_codec import SamplePayload, SampledRansRoundCodec
from FL_code.FL_core.explicit_cache import content_hash
from FL_code.FL_core.utils import decompress_data_list
from FL_code.cancer_protocol.history import HistoryVector
from FL_code.cancer_protocol.bin_coder.rans_coder import decode

_PROBE_SPEC = importlib.util.spec_from_file_location("sample_beta_probe", Path(__file__).with_name("sample_beta_probe.py"))
assert _PROBE_SPEC is not None and _PROBE_SPEC.loader is not None
probe = importlib.util.module_from_spec(_PROBE_SPEC)
_PROBE_SPEC.loader.exec_module(probe)


def _decode_seed_sample(seed: int, device: torch.device) -> tuple[torch.Tensor, dict[str, str]]:
    """Decode a seed's transmitted sample symbols with its saved acquisition state and metadata."""
    case = S_ROOT / "cases" / f"current_e1_mae_received_prefix_bins_seed{seed}/target"
    weights = torch.load(case / "weights.pt", map_location="cpu", weights_only=True)
    payload = decompress_data_list((case / "payload.bin").read_bytes())
    packet: SamplePayload = decompress_data_list(payload["sample_payload"])
    indices = packet.indices()
    assert packet.format == "lwzq" and indices.equal(weights["sample_indices"].long())
    config = json.loads((ROOT / "_" / "experiments" / "frozen_starting_svhn_seed43_rtx3090_20261007" /
                         "test_config.json").read_text())["plan"]["quantizer"]
    source = json.loads((case / "complete.json").read_text())
    assert source["method"] == f"current_e1_mae_received_prefix_bins"
    assert source["fit_seed"] == seed
    assert source["record"]["sample_count"] == 3_600_000 == packet.sample_size
    assert source["sample_coordinate_seed"] == packet.seed
    assert source["acquisition_state_hash"] == content_hash(weights["acquisition"])
    assert source["sample_indices_hash"] == content_hash(indices)
    assert packet.vector_size == 11_181_642
    with SOURCE.open("rb") as stream:
        problem = pickle.load(stream)
    si, slices = tuple(problem["si"]), tuple(problem["slices"])
    _, metadata = payload["payload_content"]
    full_quantizer = _quantizer(config, slices, si, weights, "S", indices, weights["sample_reconstruction"])
    pilot = full_quantizer
    pilot.coding_model.load_state_dict(weights["acquisition"], strict=True)
    pilot.coding_model.to(device).eval()
    pilot.c_cfg = pilot.c_cfg.model_copy(update={"num_planes": 4, "warm_training": False})
    pilot.coding_model.num_planes = 4
    pilot.trained_num_planes = 4
    full_side_info = pilot.side_info_tensor(metadata)[indices].cpu()
    sizes = [int(((indices >= part.start) & (indices < part.stop)).sum()) for part in slices]
    occupied = [index for index, size in enumerate(sizes) if size]
    counts = [sizes[index] for index in occupied]
    factors = metadata.norm_factors[occupied]
    row_factors = torch.repeat_interleave(factors, torch.tensor(counts), dim=0)
    sample_side_info = full_side_info * row_factors[:, :1] + row_factors[:, 1:]
    sampled_history = [HistoryVector(column) for column in sample_side_info.unbind(dim=1)]
    sample_boundaries = torch.tensor([0, *counts]).cumsum(0).tolist()
    sample_slices = tuple(slice(start, stop) for start, stop in zip(sample_boundaries, sample_boundaries[1:]))
    pilot.c_cfg = pilot.c_cfg.model_copy(update={"norm_slices": sample_slices})
    pilot.vector_size = indices.numel()
    pilot.normalization_factors = factors
    pilot.side_info_list_used = sampled_history
    assert torch.equal(factors, packet.metadata.norm_factors)
    prior = SampledRansRoundCodec._pilot_prior(pilot, packet.metadata)
    with torch.inference_mode():
        bins = decode(packet.symbols, prior).cpu().long()
    assert bins.shape == (4, indices.numel())
    manifest = {
        "shape": list(bins.shape),
        "sample_indices_hash": content_hash(indices),
        "sample_bins_content_hash": content_hash(bins.to(torch.uint8)),
        "sample_packet_hash": content_hash(payload["sample_payload"]),
        "acquisition_state_hash": content_hash(weights["acquisition"]),
        "sample_coordinate_seed": str(packet.seed),
        "sample_count": indices.numel(),
        "vector_size": packet.vector_size,
        "target_hash": str(source.get("target_hash", "not-present-in-completion")),
    }
    del problem, full_quantizer, pilot
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return bins, manifest


def run() -> None:
    """Score seeds sequentially, requiring exact per-seed sample and ordinary symbol digests."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seeds", nargs="+", type=int, default=[44, 45, 46, 47])
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    for seed in args.seeds:
        bins, manifest = _decode_seed_sample(seed, device)
        probe._run(device, True, seed, received_bins_override=bins, manifest_override=manifest)
        del bins
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    run()
