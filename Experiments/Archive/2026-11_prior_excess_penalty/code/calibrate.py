"""Measure per-element prior code lengths of the round-5 setup O models to calibrate the excess penalty.

Rebuilds each client's exact round-5 training problem (raw rounds 0–4 as server SI, the client's
raw round-5 delta, its own raw encoder history), loads the saved deployed model without fitting, and
saves per-client summaries of the quantizer-prior and soft-posterior code lengths.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from Experiments.Protocol_test.sparse_replay import load_fl_config
from Experiments.S_codec.checkpoints import load_codec
from Experiments.S_codec.config import SetupPlan
from Experiments.S_codec.load import _ContinuationCodec
from FL_code.FL_core.codec import Access, CompressionRecord, create_protocol
from FL_code.FL_core.explicit_cache import CacheEntry
from FL_code.FL_core.models import initialize_model
from FL_code.FL_core.trace import Trace
from FL_code.FL_core.utils import StateDictManager
from FL_code.cancer_protocol.cancer_protocol import WZCancerProtocol
from FL_code.cancer_protocol.prior_code import PriorCalculator


def main() -> None:
    """Replay round 5 once and write one row of code-length statistics per client."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("setup", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fit-device", default="cuda:1")
    args = parser.parse_args()
    manifest = json.loads((args.setup / "manifest.json").read_text())
    plan = SetupPlan.model_validate(manifest["plan"])
    trace = Trace(load_fl_config(plan.fl_config), dataset_revision=plan.dataset_revision,
                  device=torch.device(plan.trace_device))
    assert trace.identity() == manifest["trace"]
    manager = StateDictManager(initialize_model(trace.cfg, torch.device("cpu")))
    protocol = create_protocol("wz_cancer", manager.get_slices())
    assert isinstance(protocol, WZCancerProtocol)
    checkpoint = CacheEntry(args.setup / "server", trace.identity(), _ContinuationCodec())
    state = torch.load(checkpoint.path, map_location="cpu", weights_only=True, mmap=True)
    for round_id, deltas in enumerate(state["initial_history"]):
        for client_id, delta in enumerate(deltas):
            for history in protocol.histories:
                history.commit(delta, CompressionRecord(round_id, client_id, "I"), Access.SERVER_ONLY)
            protocol.raw_history.commit(client_id, delta)
    del state
    (_, deltas), = trace.stream(5, 5, checkpoint)
    torch.cuda.set_device(torch.device(args.fit_device))

    rows = []
    for client_id, delta in enumerate(deltas):
        codec = load_codec(args.setup / manifest["client_checkpoints"][client_id], manager.get_slices())
        _, side_information = codec.get_training_data(protocol._recons_history, client_id)
        codec.quantizer.side_info_list_used = side_information
        protocol.attach_encoder_history(codec, client_id)
        bins, soft_codes, metadata = codec.quantizer.encoding_process(delta)
        prior = PriorCalculator.compute_prior_from_network(
            codec._quantizer_prior_model, bins, codec.quantizer.side_info_tensor(metadata))
        bits = PriorCalculator.compute_code_lengths(prior, bins, codec.c_cfg.num_planes)
        posterior_bits = PriorCalculator.compute_code_lengths(soft_codes.float(), bins, codec.c_cfg.num_planes)
        excess = (bits - 1).clamp(min=0)
        rows.append({
            "client_id": client_id,
            "saved_stage_rates": list(codec.quantizer.quantizer_prior_stage_rates),
            "stage_rates": bits.mean(dim=1).tolist(),
            "posterior_stage_bits": posterior_bits.mean(dim=1).tolist(),
            "marginal_stage_rates": PriorCalculator.compute_plane_rates(
                PriorCalculator.compute_marginal_prior(bins, 2, codec.c_cfg.num_planes), bins, codec.c_cfg.num_planes),
            "excess_fraction": (bits > 1).float().mean(dim=1).tolist(),
            "excess_mean_bits": excess.mean(dim=1).tolist(),
            # The exponential penalty exp(excess nats) - 1 equals 2**excess_bits - 1 = 1/(K p) - 1.
            "penalty_mean": (2 ** excess.double() - 1).mean(dim=1).tolist(),
            "penalty_mean_clamped_20bits": (2 ** excess.double().clamp(max=20) - 1).mean(dim=1).tolist(),
            "bits_quantiles": torch.quantile(
                bits[:, torch.randperm(bits.shape[1])[:1_000_000]],
                torch.tensor([.5, .9, .99, .999, 1.0]), dim=1).T.tolist(),
        })
        print(json.dumps(rows[-1]), flush=True)
        codec.release_round_resources()
        del codec, bins, soft_codes, prior, bits, posterior_bits, excess
        torch.cuda.empty_cache()
    args.output.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
