"""Equivalence checks for the frozen plain-O reconstruction shortcut."""

from __future__ import annotations

import copy
from typing import TypeAlias
from unittest.mock import patch

import torch

from Experiments.S_codec.load import decode_frozen_o
from FL_code.cancer_protocol.cancer_protocol import _WZProtocol
from FL_code.cancer_protocol.history import HistoryEntry, HistoryVector
from FL_code.cancer_protocol.prior_code import PriorCalculator
from FL_code.cancer_protocol.round_codecs import Oracle_RoundCodec
from FL_code.cancer_protocol.wz_quantizer import DedupedWZQuantizerCancer
from FL_code.FL_core.codec import Access, CompressionRecord, create_protocol

_HistorySnapshot: TypeAlias = tuple[tuple[int, str, torch.Tensor], ...]


def _frozen_protocol() -> _WZProtocol:
    """Build two tiny frozen O codecs with the five decoded bootstrap rounds 5–9."""
    slices = (slice(0, 128),)
    protocol = create_protocol("wz_cancer", slices)
    assert isinstance(protocol, _WZProtocol)
    protocol.set_schedule(5, ("O|bins_per_plane=2|num_planes=3", "F"))
    codecs: dict[int, Oracle_RoundCodec] = {}
    bootstrap = {
        client_id: [torch.randn(128) for _ in range(5)]
        for client_id in range(2)
    }
    side_information = [
        HistoryVector(value)
        for client_id in range(2)
        for value in bootstrap[client_id]
    ]
    for client_id in range(2):
        codec = Oracle_RoundCodec({
            "bins_per_plane": 2, "num_planes": 3, "sd_slices": slices,
            "hidden_dim": 8, "layers": 1, "mixed_precision": False,
        }, "O|bins_per_plane=2|num_planes=3")
        quantizer = codec.quantizer_class(
            c_cfg=codec.c_cfg, si_size=10,
            side_info_columns_cache=codec._side_info_columns_cache,
        )
        quantizer.vector_size = 128
        quantizer.side_info_list_used = side_information
        quantizer.quantizer_prior_stage_rates = (1.0, 1.0, 1.0)
        codec.quantizer = quantizer
        codec._quantizer_prior_model = quantizer.coding_model.copy_for_prior_retraining()
        codec.round_name_full = "F"
        codec._send_quantizer_state = False
        codec.si = []
        codecs[client_id] = codec
        for offset, value in enumerate(bootstrap[client_id]):
            protocol._recons_history.commit(
                value, CompressionRecord(offset + 5, client_id, "F"), Access.SERVER_ONLY,
            )
            protocol.raw_history.commit(client_id, value)
    protocol.last_trained_codec = codecs
    return protocol


def _history_snapshot(entries: tuple[HistoryEntry, ...]) -> _HistorySnapshot:
    """Copy retained history values and their round/access metadata."""
    return tuple(
        (entry.round_id, entry.access.value, entry.value.materialize().clone())
        for entry in entries
    )


def _all_access_history(protocol: _WZProtocol) -> dict[Access, dict[int, _HistorySnapshot]]:
    """Snapshot every server-visible and client-temporal ledger, including empty ledgers."""
    history = protocol._recons_history
    server = history.view(Access.SERVER_ONLY, 0)
    temporal = getattr(history, "_temporal")
    return {
        Access.SERVER_ONLY: {
            client_id: _history_snapshot(entries) for client_id, entries in server.items()
        },
        Access.TEMPORAL_TOO: {
            client_id: _history_snapshot(temporal.get(client_id, ())) for client_id in range(2)
        },
    }


def _run_round(protocol: _WZProtocol, round_id: int, *, direct: bool) -> dict[Access, dict[int, _HistorySnapshot]]:
    """Advance both clients using either full serialization or the reconstruction shortcut."""
    for client_id in range(2):
        codec = protocol.create_round_codec(round_id, client_id)
        delta = torch.randn(128)
        record = codec.create_r_record(round_id, client_id)
        codec.pre_encode_training_steps(delta)
        if direct:
            reconstruction = decode_frozen_o(codec, delta)
        else:
            reconstruction = codec.decode(codec.encode(delta, record), record)
        protocol.after_decode(reconstruction.detach().cpu(), record, codec)
        protocol.after_encode(delta, record, codec)
        codec.release_round_resources()
    return _all_access_history(protocol)


def test_frozen_o_shortcut_matches_full_codec_for_clients_and_rounds() -> None:
    """Preserve bootstrap and serial round histories plus CPU RNG across both decode paths."""
    torch.manual_seed(714)
    with patch.object(torch.cuda, "is_available", return_value=False):
        full_protocol = _frozen_protocol()
        fast_protocol = copy.deepcopy(full_protocol)
        initial_rng = torch.random.get_rng_state()

        with (patch.object(DedupedWZQuantizerCancer, "train_model", side_effect=AssertionError("unexpected fit")),
              patch.object(PriorCalculator, "fit_prior_model", side_effect=AssertionError("unexpected prior fit"))):
            torch.random.set_rng_state(initial_rng)
            full_round_ten = _run_round(full_protocol, 10, direct=False)
            full_round_eleven = _run_round(full_protocol, 11, direct=False)
            full_rng = torch.random.get_rng_state()

            torch.random.set_rng_state(initial_rng)
            fast_round_ten = _run_round(fast_protocol, 10, direct=True)
            fast_round_eleven = _run_round(fast_protocol, 11, direct=True)
            fast_rng = torch.random.get_rng_state()

    assert torch.equal(full_rng, fast_rng)
    for full_step, fast_step in (
        (full_round_ten, fast_round_ten), (full_round_eleven, fast_round_eleven),
    ):
        assert full_step.keys() == fast_step.keys()
        for access in full_step:
            assert full_step[access].keys() == fast_step[access].keys()
            for client_id in full_step[access]:
                full_entries, fast_entries = full_step[access][client_id], fast_step[access][client_id]
                assert len(full_entries) == len(fast_entries)
                for full_entry, fast_entry in zip(full_entries, fast_entries, strict=True):
                    assert full_entry[:2] == fast_entry[:2]
                    assert torch.equal(full_entry[2], fast_entry[2])
