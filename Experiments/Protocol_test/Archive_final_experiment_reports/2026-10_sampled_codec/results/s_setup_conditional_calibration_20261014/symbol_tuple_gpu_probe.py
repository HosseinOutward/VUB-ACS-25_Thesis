"""Regenerate the transmitted sample tuple with the acquisition's CUDA inference path."""

from __future__ import annotations

from importlib import import_module

import csv
import gzip
import hashlib
import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

from importlib import import_module

_sample_audit = import_module("Experiments.Protocol_test.Archive_final_experiment_reports.2026-10_sampled_codec.code.analyze_sample_distortion")
DEFAULT_VECTORS, read_vectors = _sample_audit.DEFAULT_VECTORS, _sample_audit.read_vectors
from FL_code.cancer_protocol.sampled_codec import PreprocessMetadata, SamplePayload, _SampleQuantizer
from FL_code.FL_core.explicit_cache import content_hash
from FL_code.FL_core.utils import compress_data_list, decompress_data_list
from FL_code.cancer_protocol.bin_coder.rans_coder import HEADER
from FL_code.cancer_protocol.prior_code import INFERENCE_BATCH
from FL_code.cancer_protocol.wz_quantizer import WZcfgQuant


ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = ROOT / "_" / "experiments" / "s_received_mae_five_seed_20261012"
OUTPUT_ROOT = Path(__file__).resolve().parent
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
    """Regenerate exact acquisition bins, accepting them only if the rANS digest agrees."""
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 43
    assert seed in (43, 44, 45, 46, 47), f"No saved acquisition packet for seed {seed}."
    output = OUTPUT_ROOT / f"seed{seed}"
    output.mkdir(parents=True, exist_ok=True)
    split_seed = 20261014 + seed
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    case = EXPERIMENT / "cases" / f"current_e1_mae_received_prefix_bins_seed{seed}" / "target"
    complete: dict[str, Any] = json.loads((case / "complete.json").read_text())
    saved_weights: dict[str, Any] = torch.load(case / "weights.pt", map_location="cpu", weights_only=True)
    assert content_hash(saved_weights["acquisition"]) == complete["acquisition_state_hash"], (
        "The regenerated encoder checkpoint differs from the one recorded for sample acquisition.")
    payload = decompress_data_list((case / "payload.bin").read_bytes())
    packet: SamplePayload = decompress_data_list(payload["sample_payload"])
    indices = saved_weights["sample_indices"].long()
    assert torch.equal(indices, packet.indices()), "Saved sample coordinates differ from the received packet."
    assert content_hash(indices) == complete["sample_indices_hash"]
    positions, stages, alphabet, lanes, precision, expected_digest = HEADER.unpack_from(packet.symbols)
    assert positions == packet.sample_size and stages == 4 and alphabet == 2

    target_vector, _, slices, provenance = read_vectors(DEFAULT_VECTORS)
    full_target_abs_sum = float(target_vector.abs().sum())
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
    acquisition.vector_size = packet.sample_size
    acquisition.normalization_factors = norms
    acquisition.side_info_list_used = None
    x_prep, regenerated_metadata = acquisition.preprocess_x(target_t, skip_outliers=True)
    assert torch.equal(regenerated_metadata.norm_factors, packet.metadata.norm_factors)
    assert x_prep.device.type == "cuda", f"Expected exact acquisition inference on CUDA, got {x_prep.device}."
    # This is the same inference wrapper and default batch size used by pre_encode_training_steps.
    regenerated, _ = acquisition.encode_prepared(x_prep, batch_size=INFERENCE_BATCH)
    regenerated_digest = digest(regenerated)
    digest_matches = regenerated_digest == expected_digest
    main_model = _SampleQuantizer(
        c_cfg=source_config.model_copy(update={"num_planes": stages, "norm_slices": slices,
                                                "warm_training": False}),
        si_size=150, refinement_planes=1)
    main_model.coding_model.load_state_dict(saved_weights["native"])
    main_model.coding_model.num_planes = stages - 1
    main_model.vector_size = target_vector.numel()
    main_metadata: PreprocessMetadata = payload["payload_content"][1]
    assert torch.equal(main_metadata.norm_factors, norms), (
        "Final S payload normalization factors differ from the transmitted sample's source factors.")
    main_model.normalization_factors = main_metadata.norm_factors
    main_x_prep, recomputed_main_metadata = main_model.preprocess_x(target_vector)
    assert torch.equal(recomputed_main_metadata.norm_factors, main_metadata.norm_factors)
    main_bins, _ = main_model.encode_prepared(main_x_prep, batch_size=INFERENCE_BATCH)
    ordinary_symbols = payload["payload_content"][0]
    ordinary_positions, ordinary_stages, ordinary_alphabet, ordinary_lanes, ordinary_precision, ordinary_digest = (
        HEADER.unpack_from(ordinary_symbols))
    ordinary_mask = torch.ones(target_vector.numel(), dtype=torch.bool)
    ordinary_mask[indices] = False
    actual_main_ordinary_digest = digest(main_bins[:, ordinary_mask])
    main_ordinary_digest_matches = actual_main_ordinary_digest == ordinary_digest
    assert ordinary_positions == int(ordinary_mask.sum()) and ordinary_stages == stages - 1 and ordinary_alphabet == 2
    main_sample_x = main_x_prep[indices].cpu()
    sample_source_x = x_prep.cpu()
    normalized_sample_equal = torch.equal(main_sample_x, sample_source_x)
    main_sample_prefix = main_bins[:, indices]
    prefix_mismatch_by_plane = (main_sample_prefix != regenerated[:stages - 1]).sum(dim=1).tolist()
    acquisition_state = saved_weights["acquisition"]
    final_state = saved_weights["native"]
    prefix_encoder_keys = [key for key in acquisition_state if key.startswith(("encoder.", "binner.")) or
                           (key.startswith("binners.") and int(key.split(".")[1]) < stages - 1)]
    assert prefix_encoder_keys and all(torch.equal(acquisition_state[key], final_state[key])
                                       for key in prefix_encoder_keys), (
        "Final S prefix encoder weights differ from the received sample acquisition encoder.")
    equal_prefix_encoder = True
    header_info = dict(positions=positions, stages=stages, alphabet=alphabet, lanes=lanes,
                       precision=precision, expected_digest=expected_digest.hex(),
                       regenerated_digest=regenerated_digest.hex(), digest_matches=digest_matches,
                       acquisition_state_hash=complete["acquisition_state_hash"],
                       source_target_hash=provenance["target_content_hash"],
                       sample_indices_hash=content_hash(indices),
                       sample_model_device=str(acquisition.coding_model.binner.weight.device),
                       numerical_runtime=complete["record"]["quantizer_training_provenance"],
                       actual_wrapper="_SampleQuantizer.encode_prepared + batch_loop",
                       batch_size=INFERENCE_BATCH,
                       execution_device=str(x_prep.device),
                       frozen_prefix=acquisition.coding_model.frozen_prefix,
                       full_target_norm_factors_equal_sample=torch.equal(main_metadata.norm_factors, norms),
                       normalized_sample_inputs_equal=normalized_sample_equal,
                       full_s_prefix_encoder_equal_acquisition_prefix=equal_prefix_encoder,
                       main_ordinary_header_digest=ordinary_digest.hex(),
                       regenerated_main_ordinary_digest=actual_main_ordinary_digest.hex(),
                       main_ordinary_header_digest_matches=main_ordinary_digest_matches,
                       prefix_bin_mismatch_count_by_stage=prefix_mismatch_by_plane,
                       main_final_state_hash=content_hash(final_state))
    (output / "symbol_tuple_verification.json").write_text(json.dumps(header_info, indent=2))
    if not digest_matches:
        (output / "symbol_tuple_report.md").write_text(
            "# Received symbol tuple verification\n\n"
            "Exact CUDA regeneration failed the sample rANS header digest. No tuple-keyed correction results were computed. "
            "A remaining acquisition-pipeline mismatch must be resolved first.\n\n"
            f"Expected `{expected_digest.hex()}`, regenerated `{regenerated_digest.hex()}`.\n")
        print((output / "symbol_tuple_report.md").read_text())
        return

    bins = regenerated.numpy().astype(np.uint8, copy=False)
    bins_path = output / "verified_sample_bins_uint8.npz"
    np.savez_compressed(bins_path, bins=bins)
    bins_manifest = dict(
        path=bins_path.name, compressed_bytes=bins_path.stat().st_size,
        shape=list(bins.shape), dtype=str(bins.dtype),
        sample_bins_content_hash=content_hash(torch.from_numpy(bins.copy())),
        prefix_bins_content_hash=content_hash(torch.from_numpy(bins[:stages - 1].copy())),
        sample_indices_hash=content_hash(indices), sample_rans_header_digest=expected_digest.hex(),
        acquisition_state_hash=complete["acquisition_state_hash"],
        main_final_state_hash=content_hash(final_state),
        normalization_factors_equal_sample=torch.equal(main_metadata.norm_factors, norms),
        normalized_sample_inputs_equal=normalized_sample_equal,
        prefix_encoder_weights_equal=equal_prefix_encoder,
        main_ordinary_header_digest=ordinary_digest.hex(),
        regenerated_main_ordinary_digest=actual_main_ordinary_digest.hex(),
        main_ordinary_header_digest_matches=main_ordinary_digest_matches,
        prefix_bin_mismatch_count_by_stage=prefix_mismatch_by_plane)
    (output / "verified_sample_bins_manifest.json").write_text(json.dumps(bins_manifest, indent=2))
    keys_by_prefix = [np.sum(bins[:key_stages].astype(np.uint8) << np.arange(key_stages, dtype=np.uint8)[:, None], axis=0)
                      .astype(np.uint8) for key_stages in range(1, stages + 1)]
    unique, tuple_counts = np.unique(keys_by_prefix[-1], return_counts=True)

    factors = norms.numpy().astype(np.float64)
    scales = factors[groups, 0]
    split = np.random.default_rng(split_seed).permutation(packet.sample_size)
    train, evaluate = split[:packet.sample_size // 2], split[packet.sample_size // 2:]
    baseline = decoded[evaluate]
    rows: list[dict[str, Any]] = []
    base_payload_bytes = len((case / "payload.bin").read_bytes())
    key_specs = [(f"prefix_{key_stages}", 1, key_stages) for key_stages in range(1, stages + 1)]
    key_specs.append((f"slice_prefix_{stages}", len(slices), stages))
    for key_spec, group_count, key_stages in key_specs:
        table_groups = groups if group_count > 1 else np.zeros_like(groups)
        keys = keys_by_prefix[key_stages - 1]
        for statistic in ("mean", "median"):
            table, counts = table_for(target[train], decoded[train], scales[train], table_groups[train], keys[train],
                                      group_count, 1 << key_stages, statistic)
            prediction = decoded[evaluate] + scales[evaluate] * table[table_groups[evaluate], keys[evaluate]]
            contract = dict(version=1, key=f"{key_spec}_lsb_first", stages=key_stages,
                            alphabet=alphabet, norm_groups=group_count, min_count=MIN_CELL_COUNT,
                            fallback="zero", table=table.astype("<f4"))
            fixed_table = table.astype("<f2")
            fixed_prediction = decoded[evaluate] + scales[evaluate] * fixed_table[table_groups[evaluate], keys[evaluate]]
            raw_contract = pickle.dumps(contract, protocol=5)
            wire = gzip.compress(raw_contract, mtime=0)
            updated_payload = payload | {"sample_residual_table": contract}
            added_wrapper_bytes = len(compress_data_list(updated_payload)) - base_payload_bytes
            fixed_payload = payload | {"sample_residual_table_version": 1,
                                       "sample_residual_table": fixed_table.tobytes()}
            fixed_wrapper_added_bytes = len(compress_data_list(fixed_payload)) - base_payload_bytes
            before = wmape(target[evaluate], baseline)
            after = wmape(target[evaluate], prediction)
            float16_after = wmape(target[evaluate], fixed_prediction)
            whole_vector_change = 100 * float(
                np.abs(target[evaluate] - prediction).sum() - np.abs(target[evaluate] - baseline).sum()
            ) / full_target_abs_sum
            float16_whole_vector_change = 100 * float(
                np.abs(target[evaluate] - fixed_prediction).sum() - np.abs(target[evaluate] - baseline).sum()
            ) / full_target_abs_sum
            rows.append(dict(key_spec=key_spec, statistic=statistic, table_shape="x".join(map(str, table.shape)),
                             cells=int(table.size), active_cells=int(np.count_nonzero(counts >= MIN_CELL_COUNT)),
                             min_train_cell=int(counts[counts > 0].min()), raw_contract_bytes=len(raw_contract),
                             gzip_bytes=len(wire), full_wrapper_added_bytes=added_wrapper_bytes,
                             float16_fixed_wrapper_added_bytes=fixed_wrapper_added_bytes,
                             added_bpf=8 * added_wrapper_bytes / packet.vector_size,
                             float16_added_bpf=8 * fixed_wrapper_added_bytes / packet.vector_size,
                             train_wmape_pct=wmape(target[train], decoded[train] + scales[train] *
                                                  table[table_groups[train], keys[train]]),
                             heldout_wmape_before_pct=before, heldout_wmape_after_pct=after,
                             heldout_change_pp=after - before,
                             heldout_whole_vector_change_pp=whole_vector_change,
                             float16_heldout_wmape_after_pct=float16_after,
                             float16_heldout_change_pp=float16_after - before,
                             float16_heldout_whole_vector_change_pp=float16_whole_vector_change))
            (output / f"symbol_tuple_{key_spec}_{statistic}.bin").write_bytes(wire)

    with (output / "symbol_tuple_results.csv").open("w", newline="") as stream:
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
        f"Final S base-prefix weights equal the acquisition encoder; main full-target normalization factors match sample metadata; normalized sample inputs equal={normalized_sample_equal}; the regenerated ordinary-S symbol digest matches its payload={main_ordinary_digest_matches}; main-S/sample-prefix symbol mismatches per stage={prefix_mismatch_by_plane}.",
        f"Verified symbol artifact: `{bins_path.name}` ({bins_path.stat().st_size:,} compressed bytes); manifest `{(output / 'verified_sample_bins_manifest.json').name}`.",
        "",
        f"The four binary stages produce {len(unique)} observed full tuples (counts {tuple_counts.tolist()}); shorter prefix keys are also compared. The 50/50 sample split uses seed {split_seed}; each correction cell stores a normalized residual statistic. Cells with fewer than {MIN_CELL_COUNT} training examples use explicit zero correction. Tables are float32 and scales come from received normalization metadata.",
        "",
        "| Key | Statistic | Table | Active cells | Contract bytes | Gzip bytes | Full contract bytes | Float16 fixed wrapper bytes | Float16 added bits/float | Train WMAPE % | Held-out before % | Held-out float32 after % | Sample change (pp) | Whole-vector change (pp) | Float16 after % | Float16 sample change (pp) | Float16 whole-vector change (pp) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        report.append(f"| {row['key_spec']} | {row['statistic']} | {row['table_shape']} | {row['active_cells']} | {row['raw_contract_bytes']} | {row['gzip_bytes']} | {row['full_wrapper_added_bytes']} | {row['float16_fixed_wrapper_added_bytes']} | {row['float16_added_bpf']:.8f} | {row['train_wmape_pct']:.5f} | {row['heldout_wmape_before_pct']:.5f} | {row['heldout_wmape_after_pct']:.5f} | {row['heldout_change_pp']:+.5f} | {row['heldout_whole_vector_change_pp']:+.5f} | {row['float16_heldout_wmape_after_pct']:.5f} | {row['float16_heldout_change_pp']:+.5f} | {row['float16_heldout_whole_vector_change_pp']:+.5f} |")
    report.extend(["", "The symbol header digest was matched first. Tables are worker-fit from raw sample values and decoder-applicable using only received sample symbols, packet normalization metadata, and coordinate-to-slice group. Full contract cost uses the added bytes from recompressing the payload with a self-describing table contract. The fixed-version path sends a float16 byte array plus a version field; its predefined lookup key, shape, clipping, and scaling semantics are part of the codec version. This diagnostic does not retrain final S or establish an end-to-end RD gain.", ""])
    (output / "symbol_tuple_report.md").write_text("\n".join(report))
    print((output / "symbol_tuple_report.md").read_text())


if __name__ == "__main__":
    run()
