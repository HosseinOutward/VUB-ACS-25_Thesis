"""Measure exact raw-sample packet rate and sample distortion at small budgets."""

from __future__ import annotations

import csv
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import torch

from FL_code.cancer_protocol.sampled_codec import SamplePayload
from FL_code.FL_core.explicit_cache import content_hash
from FL_code.FL_core.utils import decompress_data_list, compress_data_list

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "_" / "experiments" / "s_setup_small_high_quality_sample_20261014"
VECTORS = ROOT / "_" / "experiments" / "s_distortion_audit_20261014" / "vector" / "source_vectors.pt"
S_CASE = ROOT / "_" / "experiments" / "s_received_mae_five_seed_20261012" / "cases" / \
    "current_e1_mae_received_prefix_bins_seed43" / "target"
SIZES = (100_000, 300_000, 600_000)
SEED = 494_155_588


def _pack_codes(codes: np.ndarray, width: int) -> bytes:
    """Pack fixed-width integer codes most-significant-bit first."""
    shifts = np.arange(width - 1, -1, -1, dtype=np.uint8)
    bits = ((codes.astype(np.uint16)[:, None] >> shifts) & 1).astype(np.uint8).reshape(-1)
    return np.packbits(bits, bitorder="big").tobytes()


def _wmape(target: torch.Tensor, decoded: torch.Tensor) -> float:
    """Return raw-domain WMAPE for one received sample pool."""
    return float(100 * (decoded - target).abs().sum() / target.abs().sum())


def main() -> None:
    """Serialize real candidate packets and report their complete measured byte cost."""
    OUT.mkdir(parents=True, exist_ok=True)
    torch.serialization.add_safe_globals([slice])
    vectors = torch.load(VECTORS, map_location="cpu", weights_only=True)
    target: torch.Tensor = vectors["target"].flatten().float()
    slices: tuple[slice, ...] = tuple(vectors["slices"])
    full_packet = decompress_data_list((S_CASE / "payload.bin").read_bytes())
    _, metadata = full_packet["payload_content"]
    old_sample_packet: SamplePayload = decompress_data_list(full_packet["sample_payload"])
    original = json.loads((S_CASE / "complete.json").read_text())
    original_wmape = float(original["record"]["sample_wmape"])
    n_total = target.numel()
    starts = torch.tensor([part.start for part in slices], dtype=torch.long)
    slice_ids = torch.bucketize(torch.arange(n_total), starts, right=True) - 1
    full_factors = metadata.norm_factors.float()
    assert full_factors.shape[0] == len(slices)
    rows: list[dict[str, Any]] = []
    for count in SIZES:
        indices = torch.from_numpy(np.sort(np.random.default_rng(SEED).choice(n_total, count, replace=False)))
        labels = target[indices]
        layer = slice_ids[indices]
        scale, center = full_factors[layer].unbind(dim=1)
        normalized = (labels - center) / scale
        occupied = torch.unique(layer, sorted=True)
        sample_metadata = metadata._replace(norm_factors=full_factors[occupied].clone())
        fp16_values = normalized.half()
        fp16_bytes = compress_data_list(fp16_values)
        fp16_packet = SamplePayload(n_total, count, SEED, fp16_bytes, sample_metadata, "fp16")
        fp16_wire = compress_data_list(fp16_packet)
        fp16_decoded = fp16_values.float() * scale + center
        rows.append({
            "sample_count": count, "format": "fp16", "wire_bytes": len(fp16_wire),
            "wire_bits_per_full_vector_coordinate": 8 * len(fp16_wire) / n_total,
            "raw_label_wmape_percent": _wmape(labels, fp16_decoded),
            "normalized_saturation_fraction": 0.0,
            "sample_fraction": count / n_total,
            "metadata_factor_rows": int(sample_metadata.norm_factors.shape[0]),
            "wire_sha256": __import__("hashlib").sha256(fp16_wire).hexdigest(),
        })
        nonzero = labels != 0
        dynamic_range = float(torch.quantile(normalized[nonzero].abs(), .9999))
        for width in (4, 6, 8):
            level_count = (1 << width) - 1
            levels = torch.linspace(-dynamic_range, dynamic_range, level_count)
            clipped = normalized.clamp(-dynamic_range, dynamic_range)
            level_ids = ((clipped + dynamic_range) / (2 * dynamic_range) * (level_count - 1)).round().long()
            codes = (level_ids + 1).to(torch.int64)
            codes[~nonzero] = 0
            quantized_normalized = torch.zeros_like(normalized)
            quantized_normalized[nonzero] = levels[level_ids[nonzero]]
            decoded = quantized_normalized * scale + center
            decoded[~nonzero] = 0
            packed = _pack_codes(codes.numpy(), width)
            packet = {
                "vector_size": n_total, "sample_size": count, "seed": SEED,
                "format": f"uniform_{width}bit_zero_atom", "clip_abs_normalized": dynamic_range,
                "metadata": sample_metadata, "symbols": packed,
            }
            wire = compress_data_list(packet)
            rows.append({
                "sample_count": count, "format": f"uniform_{width}bit_zero_atom", "wire_bytes": len(wire),
                "wire_bits_per_full_vector_coordinate": 8 * len(wire) / n_total,
                "raw_label_wmape_percent": _wmape(labels, decoded),
                "normalized_saturation_fraction": float((normalized.abs() > dynamic_range).float().mean()),
                "sample_fraction": count / n_total,
                "metadata_factor_rows": int(sample_metadata.norm_factors.shape[0]),
                "wire_sha256": __import__("hashlib").sha256(wire).hexdigest(),
            })
    with (OUT / "small_sample_packet_rd.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "source_target_hash": content_hash(target),
        "full_sample_seed": old_sample_packet.seed,
        "small_sample_seed": SEED,
        "current_s_sample_wmape_percent": original_wmape,
        "current_s_sample_count": old_sample_packet.sample_size,
        "current_s_full_si_rans_bits_per_float": original["record"]["server_si_rans_rate"],
        "sample_count_candidates": SIZES,
        "zero_fraction_by_candidate": {
            str(count): float((target[torch.from_numpy(np.random.default_rng(SEED).choice(
                n_total, count, replace=False))] == 0).float().mean()) for count in SIZES
        },
        "rows": rows,
    }
    (OUT / "small_sample_packet_rd.json").write_text(json.dumps(report, indent=2))
    (OUT / "small_sample_packet_rd.md").write_text(
        "# Small high-quality sample packet rate-distortion\n\n"
        "Each row includes a complete gzip-pickle packet with coordinate seed, sample size, selected "
        "normalization metadata, and encoded values. FP16 follows the current sample wrapper. Scalar "
        "candidates use a diagnostic-only fixed-width zero-atom symbol packet and include its learned "
        "per-packet clip scalar; these are not deployable formats yet.\n\n"
        f"Current 3.6M LWZQ sample WMAPE is {original_wmape:.4f}% at "
        f"{original['record']['server_si_rans_rate']:.6f} full-SI rANS b/weight.\n\n"
        "```csv\n" + (OUT / "small_sample_packet_rd.csv").read_text() + "```\n")
    print((OUT / "small_sample_packet_rd.md").read_text())


if __name__ == "__main__":
    main()
