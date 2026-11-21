"""Check causal SI, common retention and frozen transport for the isolated history study."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch

from Experiments.Protocol_test.history_value.protocol import HistoryValueProtocol
from FL_code.FL_core.codec import Access, CompressionRecord
from FL_code.cancer_protocol.prior_code import PriorCalculator, _new_prior_model
from FL_code.cancer_protocol.round_codecs import ServerSIPriorMixin, _WZRoundCodec


@pytest.mark.parametrize("token", ("OR", "Ttemporalrans"))
def test_current_clients_cannot_evict_or_leak_into_past_si(token: str) -> None:
    """An earlier client's current update must neither enter SI nor evict the fifth past round."""
    protocol = HistoryValueProtocol(sd_slices=(slice(0, 32),))
    protocol.set_schedule(5, (f"{token}|bins_per_plane=2|num_planes=2|hidden_dim=4|layers=1|encoder_history=0", "F"))
    target = torch.linspace(-2, 3, 32)
    for round_id in range(5):
        for client_id in range(2):
            protocol._recons_history.commit(target + round_id + client_id,
                CompressionRecord(round_id, client_id, "I"), Access.TEMPORAL_TOO)
    earlier = protocol.create_round_codec(5, 0)
    protocol.after_decode(target + 999, CompressionRecord(5, 0, token), earlier)
    later = protocol.create_round_codec(5, 1)
    full = protocol._recons_history.view(Access.SERVER_ONLY, 1)
    own = protocol._recons_history.view(Access.TEMPORAL_TOO, 1)
    assert [[entry.round_id for entry in full[c]] for c in (0, 1)] == [list(range(5))] * 2
    assert own[1] == full[1] and set(own) == {1}
    assert len(later.si) == (10 if token == "OR" else 5)
    protocol.after_decode(target + 1000, CompressionRecord(5, 1, token), later)
    protocol._recons_history.active_round = 6
    assert [[entry.round_id for entry in entries]
            for entries in protocol._recons_history.view(Access.SERVER_ONLY, 0).values()] == [list(range(1, 6))] * 2


@pytest.mark.parametrize("token", ("OR", "Ttemporalrans"))
def test_frozen_codec_decodes_without_refitting_and_keeps_dual_prior_rates(
    token: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The experiment retains real rANS decoding and fixed native/oracle weights after SI refresh."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    protocol = HistoryValueProtocol(sd_slices=(slice(0, 32),))
    protocol.set_schedule(5, (f"{token}|bins_per_plane=2|num_planes=2|hidden_dim=4|layers=1|encoder_history=0|rans_lanes=2", "F"))
    target = torch.linspace(-2, 3, 32)
    for round_id in range(5):
        for client_id in range(2):
            protocol._recons_history.commit(target + round_id + client_id,
                CompressionRecord(round_id, client_id, "I"), Access.TEMPORAL_TOO)
    codec = protocol.create_round_codec(5, 0)
    assert isinstance(codec, _WZRoundCodec)
    codec.quantizer.set_side_information(codec.si)
    codec.quantizer.vector_size = target.numel()
    codec.quantizer.quantizer_prior_stage_rates = (.5, .5)
    codec._quantizer_prior_model = codec.quantizer.coding_model.copy_for_prior_retraining()
    if isinstance(codec, ServerSIPriorMixin):
        codec._server_si_prior_model = _new_prior_model(codec.c_cfg, 10)
    codec.release_round_resources()
    for client_id in range(2):
        protocol.after_decode(target + client_id + 5, CompressionRecord(5, client_id, token), codec)
    refreshed = protocol.create_round_codec(6, 0)
    assert refreshed is codec
    with patch.object(PriorCalculator, "fit_prior_model", side_effect=AssertionError("Frozen prior refit")):
        record = codec.create_r_record(6, 0)
        payload = codec.encode(target, record)
        reconstructed = codec.decode(payload, record)
    assert torch.isfinite(reconstructed).all()
    assert record.symbol_error_rate == 0
    assert record.oracle_full_si_rans_rate == pytest.approx(sum(record.oracle_full_si_rans_stage_rates))
    if token == "Ttemporalrans":
        assert record.temporal_si_rans_rate == pytest.approx(sum(record.temporal_si_rans_stage_rates))
    assert not protocol.refit_priors_on_frozen
