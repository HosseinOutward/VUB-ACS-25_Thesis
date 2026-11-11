"""Reconstruct the common decoded round-five-to-nine history without fitting models."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

import torch

from Experiments.Protocol_test.sparse_replay import load_fl_config
from Experiments.S_codec.checkpoints import load_codec
from Experiments.S_codec.config import SetupPlan, codec_seed
from FL_code.FL_core.codec import Access, CompressionRecord, create_protocol
from FL_code.FL_core.explicit_cache import CacheEntry, TorchCodec
from FL_code.FL_core.models import initialize_model
from FL_code.FL_core.trace import Trace
from FL_code.FL_core.utils import StateDictManager, set_global_seed
from FL_code.cancer_protocol.cancer_protocol import _WZProtocol
from FL_code.cancer_protocol.round_codecs import Oracle_RoundCodec, _WZRoundCodec
from Experiments.S_codec.encoder_history import RawEncoderHistory


@dataclass
class LoadedSetup:
    """Fresh decoder state returned by loading and consumed by one independent run case."""

    trace: Trace
    protocol: _WZProtocol
    manager: StateDictManager
    checkpoint: CacheEntry[dict[str, Any]]
    manifest: dict[str, Any]
    parents: dict[int, _WZRoundCodec] = field(default_factory=dict)
    raw_history: RawEncoderHistory | None = None


class _ContinuationCodec(TorchCodec[dict[str, Any]]):
    """Load the FL continuation without retaining the checkpoint's large bootstrap prefix."""

    def load(self, path: Path) -> dict[str, Any]:
        """Map the checkpoint and drop history before Trace retains its continuation state."""
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        del state["initial_history"]
        return state


def decode_frozen_o(codec: _WZRoundCodec, delta: torch.Tensor) -> torch.Tensor:
    """Decode frozen plain-O symbols without computing unconsumed rate diagnostics."""
    assert type(codec) is Oracle_RoundCodec and codec.round_name_full == "F", (
        f"Frozen reconstruction shortcut requires plain O/F, got {type(codec).__name__}/{codec.round_name_full}."
    )
    assert not codec.refit_priors_on_frozen and not codec.c_cfg.encoder_history
    assert codec.quantizer.vector_size == delta.numel()
    bins, _, metadata = codec.quantizer.encoding_process(delta)
    return codec.quantizer.decoding_stages_process((bins, metadata))[-1]


def load_setup(root: Path, fit_device: str, raw_history: RawEncoderHistory | None = None) -> LoadedSetup:
    """Load thirty O models and replay F rounds 5–9 on the saved reference FL state.

    Bootstrap reconstructions are explicitly fed back to their owning workers, outside the
    measured window, so both server and temporal decoders begin with the same five rounds.
    """
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["version"] == 1 and manifest["num_clients"] == 30, f"Invalid setup: {root / 'manifest.json'}."
    plan = SetupPlan.model_validate(manifest["plan"])
    if torch.device(fit_device).type == "cuda":
        torch.cuda.set_device(torch.device(fit_device))
    trace = Trace(load_fl_config(plan.fl_config), dataset_revision=plan.dataset_revision,
                  device=torch.device(plan.trace_device))
    assert trace.identity() == manifest["trace"], f"Trace identity differs from {root / 'manifest.json'}."
    manager = StateDictManager(initialize_model(trace.cfg, torch.device("cpu")))
    protocol = create_protocol("wz_cancer", manager.get_slices())
    assert isinstance(protocol, _WZProtocol)
    protocol.set_schedule(5, (plan.o_codec, "F"))
    checkpoint: CacheEntry[dict[str, Any]] = CacheEntry(root / "server", trace.identity(), _ContinuationCodec())
    assert checkpoint.path == root / manifest["server_checkpoint"]
    state = torch.load(checkpoint.path, map_location="cpu", weights_only=True, mmap=True)
    assert state["round"] == 5 and len(state["initial_history"]) == 5
    for round_id, deltas in enumerate(state["initial_history"]):
        assert len(deltas) == 30
        for client_id, delta in enumerate(deltas):
            protocol._recons_history.commit(delta, CompressionRecord(round_id, client_id, "raw_bootstrap"), Access.TEMPORAL_TOO)
    del state
    assert len(manifest["client_checkpoints"]) == 30
    protocol.last_trained_codec = {
        client_id: load_codec(root / path, manager.get_slices())
        for client_id, path in enumerate(manifest["client_checkpoints"])
    }
    for round_id, deltas in trace.stream(5, 9, checkpoint):
        print(f"LOAD F round={round_id}", flush=True)
        for client_id, delta in enumerate(deltas):
            if torch.device(fit_device).type == "cuda":
                torch.cuda.set_device(torch.device(fit_device))
            set_global_seed(codec_seed(plan.seed, round_id, client_id))
            codec = protocol._reuse_trained_codec("F", protocol.last_trained_codec[client_id], client_id)
            record = codec.create_r_record(round_id, client_id)
            codec.pre_encode_training_steps(delta)
            reconstruction = decode_frozen_o(codec, delta)
            if raw_history is not None and client_id in raw_history.client_ids:
                raw_history.commit(client_id, delta)
            # This is a setup feedback grant, not a change to O's measured access policy.
            protocol._recons_history.commit(reconstruction.detach().cpu(), record, Access.TEMPORAL_TOO)
            codec.release_round_resources()
    if torch.device(fit_device).type == "cuda":
        torch.cuda.set_device(torch.device(fit_device))
    return LoadedSetup(trace, protocol, manager, checkpoint, manifest, dict(protocol.last_trained_codec), raw_history)


def main() -> None:
    """Validate a generated setup and reconstruct its round-ten decoder objects."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("setup", type=Path)
    parser.add_argument("--fit-device", default="cuda:1")
    args = parser.parse_args()
    loaded = load_setup(args.setup.resolve(), args.fit_device)
    print(f"READY round=10 clients={len(loaded.protocol.last_trained_codec)} history_rounds=5", flush=True)


if __name__ == "__main__":
    main()
