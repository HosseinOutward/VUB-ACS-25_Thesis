"""Regenerate the transmitted sample tuple using only the acquired model's encoder path."""

from __future__ import annotations

from importlib import import_module

import csv
import gzip
import hashlib
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import torch

from importlib import import_module

_sample_audit = import_module("Experiments.Protocol_test.Archive_final_experiment_reports.2026-10_sampled_codec.code.analyze_sample_distortion")
DEFAULT_VECTORS, read_vectors = _sample_audit.DEFAULT_VECTORS, _sample_audit.read_vectors
from FL_code.cancer_protocol.sampled_codec import SamplePayload, _SampleQuantizer
from FL_code.FL_core.explicit_cache import content_hash
from FL_code.FL_core.utils import decompress_data_list
from FL_code.cancer_protocol.bin_coder.rans_coder import HEADER
from FL_code.cancer_protocol.wz_quantizer import WZcfgQuant


ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = ROOT / "_" / "experiments" / "s_received_mae_five_seed_20261012"
OUTPUT = Path(__file__).resolve().parent
SEED = 43
SPLIT_SEED = 20261014 + SEED
MIN_CELL_COUNT = 128


def digest(symbols: torch.Tensor) -> bytes:
    """Return the rANS header's BLAKE2b digest over int64 staged symbols."""
    return hashlib.blake2b(symbols.long().cpu().numpy().tobytes(), digest_size=8).digest()


def table_for(target: np.ndarray, decoded: np.ndarray, scales: np.ndarray, groups: np.ndarray,
              keys: np.ndarray, group_count: int, key_count: int, statistic: str
              ) -> tuple[np.ndarray, np.ndarray]:
    """Fit one normalized residual per parameter-symbol cell, with explicit zero fallback."""
    table = np.zeros((group_count, key_count), dtype=np.float32)
    counts = np.zeros((group_count, key_count), dtype=np.int64)
    residual = (target - decoded) / scales
    for group in range(group_count):
        for key in range(key_count):
            selected = (groups == group) & (keys == key)
            counts[group, key] = int(selected.sum())
            if counts[group, key] >= MIN_CELL_COUNT:
                values = residual[selected]
                table[group, key] = np.median(values) if statistic == "median" else np.mean(values)
    return table, counts


def wmape(target: np.ndarray, prediction: np.ndarray) -> float:
    """Return raw-domain weighted absolute error as a percentage."""
    return 100 * float(np.abs(target - prediction).sum()) / float(np.abs(target).sum())


def run() -> None:
    """Validate symbols against the rANS header before measuring held-out table gains."""
    torch.set_num_threads(4)
    case = EXPERIMENT / "cases" / "current_e1_mae_received_prefix_bins_seed43" / "target"
    complete: dict[str, Any] = json.loads((case / "complete.json").read_text())
    saved_weights: dict[str, Any] = torch.load(case / "weights.pt", map_location="cpu", weights_only=True)
    payload = decompress_data_list((case / "payload.bin").read_bytes())
    packet: SamplePayload = decompress_data_list(payload["sample_payload"])
    indices = saved_weights["sample_indices"].long()
    assert torch.equal(indices, packet.indices()), "Saved sample coordinates differ from the received packet."
    assert content_hash(indices) == complete["sample_indices_hash"]
    positions, stages, alphabet, lanes, precision, expected_digest = HEADER.unpack_from(packet.symbols)
    assert positions == packet.sample_size and stages == 4 and alphabet == 2

    target_vector, _, slices, provenance = read_vectors(DEFAULT_VECTORS)
    target_t = target_vector[indices]
    target = target_t.numpy().astype(np.float64)
    decoded = saved_weights["sample_reconstruction"].numpy().astype(np.float64)
    norms = packet.metadata.norm_factors
    assert norms.shape == (len(slices), 2) and not packet.metadata.outliers.positions
    bounds = np.array([part.stop for part in slices], dtype=np.int64)
    groups = np.searchsorted(bounds, indices.numpy(), side="right")
    counts_by_group = np.bincount(groups, minlength=len(slices))
    assert np.all(counts_by_group > 0), "Sample packet omits a normalization group needed to reconstruct packed slices."
    sample_slices: tuple[slice, ...] = tuple(
        slice(int(start), int(stop)) for start, stop in zip(np.cumsum([0, *counts_by_group[:-1]]),
                                                            np.cumsum(counts_by_group), strict=True))

    manifest = json.loads((EXPERIMENT / "test_config.json").read_text())
    source_config = WZcfgQuant.model_validate(manifest["reference_manifest"]["plan"]["quantizer"])
    config = source_config.model_copy(update={"num_planes": stages, "norm_slices": sample_slices,
                                               "warm_training": False})
    acquisition = _SampleQuantizer(c_cfg=config, si_size=150, refinement_planes=1)
    acquisition.coding_model.load_state_dict(saved_weights["acquisition"])
    acquisition.coding_model.eval()
    acquisition.vector_size = packet.sample_size
    x_prep, regenerated_metadata = acquisition.preprocess_x(
        target_t, skip_outliers=True, normalization_factors=norms)
    assert torch.equal(regenerated_metadata.norm_factors, packet.metadata.norm_factors)

    # Encoder calls require x only; no decoder SI tensor or side-information history is built.
    bin_batches: list[torch.Tensor] = []
    with torch.inference_mode():
        for start in range(0, packet.sample_size, 8192):
            batch_bins, _ = acquisition.coding_model.encode(x_prep[start:start + 8192], force_softmax=True)
            bin_batches.append(torch.stack(batch_bins).to(torch.uint8).cpu())
    regenerated = torch.cat(bin_batches, dim=1)
    regenerated_digest = digest(regenerated)
    digest_matches = regenerated_digest == expected_digest
    header_info = dict(positions=positions, stages=stages, alphabet=alphabet, lanes=lanes,
                       precision=precision, expected_digest=expected_digest.hex(),
                       regenerated_digest=regenerated_digest.hex(), digest_matches=digest_matches,
                       acquisition_state_hash=complete["acquisition_state_hash"],
                       source_target_hash=provenance["target_content_hash"],
                       sample_indices_hash=content_hash(indices),
                       sample_model_device=str(acquisition.coding_model.binner.weight.device))
    (OUTPUT / "symbol_tuple_verification.json").write_text(json.dumps(header_info, indent=2))
    if not digest_matches:
        (OUTPUT / "symbol_tuple_report.md").write_text(
            "# Received symbol tuple verification\n\n"
            "CPU regeneration failed the sample rANS header digest. No tuple-keyed correction results were computed. "
            "A different device/numerical path or additional missing acquisition state must be resolved first.\n\n"
            f"Expected `{expected_digest.hex()}`, regenerated `{regenerated_digest.hex()}`.\n")
        print((OUTPUT / "symbol_tuple_report.md").read_text())
        return

    bins = regenerated.numpy().astype(np.uint8, copy=False)
    keys = np.zeros(packet.sample_size, dtype=np.uint8)
    for stage in range(stages):
        keys |= bins[stage] << stage
    unique, tuple_counts = np.unique(keys, return_counts=True)
    assert np.array_equal(unique, np.arange(1 << stages)), f"Unexpected tuple alphabet: {unique.tolist()}"

    factors = norms.numpy().astype(np.float64)
    scales = factors[groups, 0]
    split = np.random.default_rng(SPLIT_SEED).permutation(packet.sample_size)
    train, evaluate = split[:packet.sample_size // 2], split[packet.sample_size // 2:]
    baseline = decoded[evaluate]
    rows: list[dict[str, Any]] = []
    for statistic in ("mean", "median"):
        table, counts = table_for(target[train], decoded[train], scales[train], groups[train], keys[train],
                                  len(slices), 1 << stages, statistic)
        prediction = decoded[evaluate] + scales[evaluate] * table[groups[evaluate], keys[evaluate]]
        contract = dict(version=1, key="norm_slice+received_stage_tuple_lsb_first", stages=stages,
                        alphabet=alphabet, norm_groups=len(slices), min_count=MIN_CELL_COUNT,
                        fallback="zero", table=table.astype("<f4"))
        raw_contract = pickle.dumps(contract, protocol=5)
        wire = gzip.compress(raw_contract, mtime=0)
        before = wmape(target[evaluate], baseline)
        after = wmape(target[evaluate], prediction)
        rows.append(dict(statistic=statistic, table_shape="x".join(map(str, table.shape)),
                         cells=int(table.size), active_cells=int(np.count_nonzero(counts >= MIN_CELL_COUNT)),
                         min_train_cell=int(counts[counts > 0].min()), raw_contract_bytes=len(raw_contract),
                         gzip_bytes=len(wire), added_bpf=8 * len(wire) / packet.vector_size,
                         train_wmape_pct=wmape(target[train], decoded[train] + scales[train] *
                                              table[groups[train], keys[train]]),
                         heldout_wmape_before_pct=before, heldout_wmape_after_pct=after,
                         heldout_change_pp=after - before))
        (OUTPUT / f"symbol_tuple_{statistic}.bin").write_bytes(wire)

    with (OUTPUT / "symbol_tuple_results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = [
        "# Received symbol tuple correction diagnostic",
        "",
        "The exact four-stage symbols were regenerated from the sampled raw worker values, received normalization factors, and the stored acquisition model's encoder weights. The encoder accepts normalized x only; no side-information matrix was constructed or consumed. The regenerated symbol digest exactly matches the rANS sample header before any tuple-keyed results are accepted.",
        "",
        f"rANS header: {positions:,} positions, {stages} stages, alphabet {alphabet}, {lanes} lanes, precision {precision}; symbol digest `{expected_digest.hex()}`.",
        f"Target hash: `{provenance['target_content_hash']}`; sample-index hash: `{content_hash(indices)}`; acquisition state hash: `{complete['acquisition_state_hash']}`.",
        "",
        f"The four binary stages produce {len(unique)} observed tuples (counts {tuple_counts.tolist()}). The 50/50 sample split uses seed {SPLIT_SEED}; correction cells are indexed by the coordinate's normalization group and received four-symbol tuple. Each populated cell transmits a normalized residual statistic; cells with fewer than {MIN_CELL_COUNT} training examples use explicit zero correction. Table values are float32 and scales come from the received normalization metadata.",
        "",
        "| Statistic | Table | Active cells | Contract bytes | Gzip bytes | Added bits/full-vector float | Train WMAPE % | Held-out before % | Held-out after % | Change (pp) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        report.append(f"| {row['statistic']} | {row['table_shape']} | {row['active_cells']} | {row['raw_contract_bytes']} | {row['gzip_bytes']} | {row['added_bpf']:.8f} | {row['train_wmape_pct']:.5f} | {row['heldout_wmape_before_pct']:.5f} | {row['heldout_wmape_after_pct']:.5f} | {row['heldout_change_pp']:+.5f} |")
    report.extend(["", "The sample coder rate was already charged in S; add the correction payload shown above to it. This diagnostic does not decode the transmitted sample rANS stream and makes no claim about whole-vector RD until a real decoder path applies the table and an end-to-end replay measures it.", ""])
    (OUTPUT / "symbol_tuple_report.md").write_text("\n".join(report))
    print((OUTPUT / "symbol_tuple_report.md").read_text())


if __name__ == "__main__":
    run()
