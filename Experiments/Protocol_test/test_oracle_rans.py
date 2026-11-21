"""Check oracle transport selection against actual staged rANS payloads and decoded symbols."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch

from FL_code.FL_core.codec import Access, CompressionRecord, create_protocol
from FL_code.FL_core.utils import decompress_data_list
from FL_code.cancer_protocol.bin_coder.rans_coder import decode
from FL_code.cancer_protocol.prior_code import PriorCalculator, _new_prior_model
from FL_code.cancer_protocol.round_codecs import ServerSIPriorMixin


@pytest.mark.parametrize("token", ("T", "Ttemporalrans", "OR"))
def test_rans_uses_the_declared_prior_and_records_the_oracle_comparison(
    token: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only Ttemporalrans selects temporal probabilities; all streams recover identical symbols."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    target = torch.linspace(-2, 3, 32)
    protocol = create_protocol("wz_cancer", (slice(0, target.numel()),))
    protocol.set_schedule(5, (f"{token}|bins_per_plane=2|num_planes=2|layers=1|hidden_dim=4|rans_lanes=2", "F"))
    for round_id in range(5):
        for client_id in range(2):
            protocol._recons_history.commit(target + round_id + client_id,
                CompressionRecord(round_id, client_id, "I"), Access.TEMPORAL_TOO)
            protocol.raw_history.commit(client_id, target + round_id + client_id)
    codec = protocol.create_round_codec(5, 0)
    codec.quantizer.set_side_information(codec.si)
    codec.quantizer.vector_size = target.numel()
    codec.quantizer.quantizer_prior_stage_rates = (.5, .5)
    codec._quantizer_prior_model = codec.quantizer.coding_model.copy_for_prior_retraining()
    if isinstance(codec, ServerSIPriorMixin):
        codec._server_si_prior_model = _new_prior_model(codec.c_cfg, 10)
        with torch.no_grad():
            for model, bias in ((codec.quantizer.coding_model, (0., 0.)),
                                (codec._server_si_prior_model, (2., -2.))):
                for head in model.conditionalPriors:
                    head.weight.zero_()
                    head.bias.copy_(torch.tensor(bias))
    codec.round_name_full = "F"
    bins, _, metadata = codec.quantizer.encoding_process(target)
    with patch.object(PriorCalculator, "fit_prior_model", side_effect=AssertionError("Frozen rANS refitted its prior")):
        record = codec.create_r_record(6, 0)
        payload = codec.encode(target, record)
    transmitted, _ = decompress_data_list(payload)["payload_content"]
    expected_access = Access.TEMPORAL_TOO if token == "Ttemporalrans" else Access.SERVER_ONLY
    assert transmitted == codec._rans_payloads[expected_access]
    assert torch.equal(decode(transmitted, codec._rans_prior(metadata)), bins)
    assert record.oracle_full_si_rans_rate == pytest.approx(sum(record.oracle_full_si_rans_stage_rates))
    assert record.oracle_full_si_prior_rate == pytest.approx(sum(record.oracle_full_si_prior_stage_rates))
    capped = record.oracle_full_si_capped_prior_stage_rates
    assert all(c <= min(p, 1.0) + 1e-6 for c, p in zip(capped, record.oracle_full_si_prior_stage_rates, strict=True))
    assert sum(capped) <= record.marginal_rate + 1e-6
    assert record.coder_rate == pytest.approx(
        record.temporal_si_rans_rate if token == "Ttemporalrans" else record.oracle_full_si_rans_rate)
    assert not hasattr(record, "server_si_rans_rate")
    if token == "Ttemporalrans":
        assert record.temporal_si_rans_rate != record.oracle_full_si_rans_rate
    else:
        assert record.temporal_si_rans_rate is None
    expected = codec.quantizer.decoding_stages_process((bins, metadata))[-1]
    assert torch.equal(codec.decode(payload, record), expected)
    facts = type(codec).codec_provenance()
    assert facts["rans_prior_policy"] == ("native_temporal" if token == "Ttemporalrans" else "oracle_full_si")


def test_old_tr_name_is_rejected() -> None:
    """An old token must fail visibly rather than silently changing its transport semantics."""
    protocol = create_protocol("wz_cancer")
    with pytest.raises(AssertionError, match="round_name='TR'"):
        protocol.set_schedule(5, ("TR|bins_per_plane=2|num_planes=2", "F"))
