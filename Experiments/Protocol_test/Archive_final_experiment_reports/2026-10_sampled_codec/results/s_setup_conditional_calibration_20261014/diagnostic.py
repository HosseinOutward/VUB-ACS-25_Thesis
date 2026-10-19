"""Evaluate compact decoder-known sample correction tables on held-out coordinates."""

from __future__ import annotations

from importlib import import_module

import csv
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import torch

from importlib import import_module

_sample_audit = import_module("Experiments.Protocol_test.Archive_final_experiment_reports.2026-10_sampled_codec.code.analyze_sample_distortion")
DEFAULT_VECTORS, read_vectors = _sample_audit.DEFAULT_VECTORS, _sample_audit.read_vectors
from FL_code.FL_core.explicit_cache import content_hash
from FL_code.FL_core.utils import compress_data_list, decompress_data_list


ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = ROOT / "_" / "experiments" / "s_received_mae_five_seed_20261012"
OUTPUT = Path(__file__).resolve().parent
SEED = 43
SPLIT_SEED = 20261014 + SEED
MIN_CELL_COUNT = 128


def wmape(target: np.ndarray, prediction: np.ndarray) -> float:
    """Return raw-domain weighted absolute error as a percentage."""
    return 100 * float(np.abs(target - prediction).sum()) / float(np.abs(target).sum())


def residual_table(target: np.ndarray, decoded: np.ndarray, scales: np.ndarray, groups: np.ndarray,
                   value_bin: np.ndarray, group_count: int, bin_count: int,
                   per_group: bool) -> tuple[np.ndarray, np.ndarray]:
    """Fit median normalized residuals, leaving under-supported cells at zero."""
    table = np.zeros((group_count if per_group else 1, bin_count), dtype=np.float32)
    counts = np.zeros_like(table, dtype=np.int64)
    cell_groups = groups if per_group else np.zeros_like(groups)
    normalized_residual = (target - decoded) / scales
    for group in range(table.shape[0]):
        for bin_id in range(bin_count):
            selected = (cell_groups == group) & (value_bin == bin_id)
            count = int(selected.sum())
            counts[group, bin_id] = count
            if count >= MIN_CELL_COUNT:
                table[group, bin_id] = np.median(normalized_residual[selected])
    return table, counts


def positive_l1_gain(target: np.ndarray, decoded: np.ndarray, centers: np.ndarray) -> float:
    """Fit the nonnegative L1-optimal scalar around decoder-known centers."""
    centered_target, centered_decoded = target - centers, decoded - centers
    active = centered_decoded != 0
    if not active.any():
        return 1.0
    ratios = centered_target[active] / centered_decoded[active]
    weights = np.abs(centered_decoded[active])
    order = np.argsort(ratios)
    index = np.searchsorted(np.cumsum(weights[order]), weights.sum() / 2, side="left")
    return max(0.0, float(ratios[order[min(index, len(order) - 1)]]))


def run() -> None:
    """Fit on half the received sample and evaluate held-out WMAPE and wire cost."""
    case = EXPERIMENT / "cases" / "current_e1_mae_received_prefix_bins_seed43" / "target"
    complete: dict[str, Any] = json.loads((case / "complete.json").read_text())
    weights: dict[str, torch.Tensor] = torch.load(case / "weights.pt", map_location="cpu", weights_only=True)
    payload = decompress_data_list((case / "payload.bin").read_bytes())
    baseline_wire_size = (case / "payload.bin").stat().st_size
    packet = decompress_data_list(payload["sample_payload"])
    indices = weights["sample_indices"].long()
    assert torch.equal(indices, packet.indices()), "Saved sample coordinates differ from the received packet."
    assert content_hash(indices) == complete["sample_indices_hash"]
    assert packet.sample_size == 3_600_000 and packet.format == "lwzq"

    target_vector, _, slices, provenance = read_vectors(DEFAULT_VECTORS)
    vector_l1 = float(target_vector.abs().sum())
    target = target_vector[indices].numpy().astype(np.float64)
    decoded = weights["sample_reconstruction"].numpy().astype(np.float64)
    assert decoded.shape == target.shape
    norms = packet.metadata.norm_factors.numpy().astype(np.float64)
    assert norms.shape == (len(slices), 2) and not packet.metadata.outliers.positions
    bounds = np.array([part.stop for part in slices], dtype=np.int64)
    groups = np.searchsorted(bounds, indices.numpy(), side="right")
    scales, centers = norms[groups, 0], norms[groups, 1]
    normalized_decoded = (decoded - centers) / scales

    # A fixed range makes table lookup identical at worker and decoder; tails clip explicitly.
    edges = np.linspace(-4.0, 4.0, 257, dtype=np.float64)
    value_bin = np.clip(np.searchsorted(edges, normalized_decoded, side="right") - 1, 0, 255)
    split = np.random.default_rng(SPLIT_SEED).permutation(len(indices))
    train, evaluate = split[:len(split) // 2], split[len(split) // 2:]

    rows: list[dict[str, Any]] = []
    tables: dict[str, np.ndarray] = {}
    baseline = decoded[evaluate]
    rows.append(dict(method="uncorrected", entries=0, raw_bytes=0, gzip_bytes=0, bpf=0.0,
                     train_wmape_pct=wmape(target[train], decoded[train]),
                     eval_wmape_pct=wmape(target[evaluate], baseline),
                     eval_change_pp=0.0, active_cells=0, table_shape="0"))

    # Positive center-relative L1 gain is the compact calibration baseline.
    gain = positive_l1_gain(target[train], decoded[train], centers[train])
    gain_prediction = centers[evaluate] + gain * (decoded[evaluate] - centers[evaluate])
    gain_contract = dict(version=1, method="center_gain_l1", gain=np.float32(gain))
    gain_wire = compress_data_list({"sample_packet": packet, "correction": gain_contract})
    gain_payload = payload | {"sample_payload": gain_wire}
    gain_full_wire_size = len(compress_data_list(gain_payload))
    rows.append(dict(method="global_center_gain_l1", entries=1,
        raw_bytes=len(pickle.dumps({"sample_packet": packet, "correction": gain_contract}, protocol=5)),
        gzip_bytes=len(gain_wire), bpf=8 * (gain_full_wire_size - baseline_wire_size) / packet.vector_size,
        full_wrapper_added_bytes=gain_full_wire_size - baseline_wire_size,
        train_wmape_pct=wmape(target[train], centers[train] + gain * (decoded[train] - centers[train])),
        eval_wmape_pct=wmape(target[evaluate], gain_prediction),
        eval_change_pp=wmape(target[evaluate], gain_prediction) - wmape(target[evaluate], baseline),
        eval_whole_vector_change_pp=100 * (float(np.abs(target[evaluate] - gain_prediction).sum()) -
                                           float(np.abs(target[evaluate] - baseline).sum())) / vector_l1,
        active_cells=1, table_shape="1"))

    variants = (("global_residual_128", 128, False), ("global_residual_256", 256, False),
                ("slice_residual_4", 4, True), ("slice_residual_8", 8, True))
    for name, bin_count, per_group in variants:
        variant_bin = np.clip(value_bin * bin_count // 256, 0, bin_count - 1)
        table, counts = residual_table(target[train], decoded[train], scales[train], groups[train],
                                       variant_bin[train], len(slices), bin_count, per_group)
        table_groups = groups[evaluate] if per_group else np.zeros_like(groups[evaluate])
        prediction = decoded[evaluate] + scales[evaluate] * table[table_groups, variant_bin[evaluate]]
        train_groups = groups[train] if per_group else np.zeros_like(groups[train])
        train_prediction = decoded[train] + scales[train] * table[train_groups, variant_bin[train]]
        contract = dict(version=1, norm_groups=len(slices), bins=bin_count, range=(-4.0, 4.0),
                        min_count=MIN_CELL_COUNT, fallback="zero", table=table.astype("<f4"))
        wrapped_contract = {"sample_packet": packet, "correction": contract}
        raw = pickle.dumps(wrapped_contract, protocol=5)
        wire = compress_data_list(wrapped_contract)
        augmented_payload = payload | {"sample_payload": wire}
        full_wire_size = len(compress_data_list(augmented_payload))
        tables[name] = table
        before = wmape(target[evaluate], baseline)
        after = wmape(target[evaluate], prediction)
        rows.append(dict(method=name, entries=int(table.size), raw_bytes=len(raw), gzip_bytes=len(wire),
                         bpf=8 * (full_wire_size - baseline_wire_size) / packet.vector_size,
                         full_wrapper_added_bytes=full_wire_size - baseline_wire_size,
                         train_wmape_pct=wmape(target[train], train_prediction), eval_wmape_pct=after,
                         eval_change_pp=after - before, active_cells=int(np.count_nonzero(counts >= MIN_CELL_COUNT)),
                         eval_whole_vector_change_pp=100 * (float(np.abs(target[evaluate] - prediction).sum()) -
                                                            float(np.abs(target[evaluate] - baseline).sum())) / vector_l1,
                         table_shape="x".join(map(str, table.shape))))
        (OUTPUT / f"{name}.bin").write_bytes(wire)

    with (OUTPUT / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)
    report = [
        "# Conditional sample residual calibration diagnostic",
        "",
        "Seed-43 current S sample, CPU-only postprocessing. The worker-side fit uses original current-target values only at the 3.6M transmitted sample coordinates. The decoder-side inputs are the received sample reconstruction, packet normalization scales/centers, and coordinate-to-parameter groups; no raw target value is supplied to the decoder. The sample was split deterministically 50/50 before fitting. WMAPE is measured on held-out sample coordinates.",
        "",
        f"Source target hash: `{provenance['target_content_hash']}`; sample-index hash: `{content_hash(indices)}`; train/evaluation counts: {len(train):,}/{len(evaluate):,}.",
        "",
        "Table lookup uses fixed equal-width bins over normalized decoded value [-4, 4], with out-of-range values clipped to edge cells. Corrections are median normalized residuals `(target - decoded) / norm_scale`. Cells with fewer than 128 training samples transmit zero correction. The parameter group is known from coordinate order and packet normalization metadata. Each serialized table includes its version and lookup contract; gzip bytes are listed as a lower-level correction payload estimate, separate from existing sample and metadata costs.",
        "",
        "| Method | Table shape | Active cells | Inner wrapper bytes | Full payload added bytes | Added bits/full-vector float | Train WMAPE % | Held-out WMAPE % | Held-out change (pp) | Held-out whole-vector change (pp) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        report.append(f"| {row['method']} | {row['table_shape']} | {row['active_cells']} | {row['gzip_bytes']} | {row.get('full_wrapper_added_bytes', 0)} | {row['bpf']:.8f} | {row['train_wmape_pct']:.5f} | {row['eval_wmape_pct']:.5f} | {row['eval_change_pp']:+.5f} | {row.get('eval_whole_vector_change_pp', 0.0):+.5f} |")
    report.extend(["", "The correction costs must be added to S's charged acquisition stream for any whole-vector RD comparison. This experiment measures only received-sample reconstruction; it does not retrain final S or claim an end-to-end RD gain.", ""])
    (OUTPUT / "report.md").write_text("\n".join(report))
    print((OUTPUT / "report.md").read_text())


if __name__ == "__main__":
    run()
