"""Exercise paid sample replacement through real priors, transport and stage distortion."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch

from FL_code.FL_core.codec import record_reconstruction_metrics
from FL_code.FL_core.utils import decompress_data_list
from FL_code.cancer_protocol.bin_coder.rans_coder import HEADER
from FL_code.cancer_protocol.history import HistoryVector
from FL_code.cancer_protocol.prior_code import PriorCalculator
from FL_code.cancer_protocol.brent_wz_models import EncoderDecoderLayeredRNN
from FL_code.cancer_protocol.wz_quantizer import WZcfgQuant, SideInfoMatrix, _SideInfoRows
from FL_code.cancer_protocol.sampled_codec import (
    SamplePayload, SampledOracleRoundCodec, SampledOracleRansRoundCodec,
    SampledRansRoundCodec, _SampleQuantizer, _SampledOracleQuantizer,
)


@pytest.mark.parametrize("codec_class", (SampledOracleRoundCodec, SampledOracleRansRoundCodec))
@pytest.mark.parametrize("sample_size", (4, 12, 20))
def test_raw_acquisition_replaces_samples_in_rates_and_distortion_then_expires(
    codec_class: type[SampledOracleRoundCodec], sample_size: int, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only unsampled symbols cross the wire; the following F round sends the full vector."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    target = torch.linspace(-2, 3, 12)
    history = [HistoryVector(target + offset) for offset in (-.2, .4)]
    options = dict(bins_per_plane=2, num_planes=2, sd_slices=(slice(0, 12),),
                   sample_size=sample_size, hidden_dim=4, layers=1, shared_heads=False, encoder_history=0,
                   dump_element_metrics=True)
    if codec_class is SampledOracleRansRoundCodec:
        options["rans_lanes"] = 2
    codec = codec_class(options, codec_class.round_name)
    codec.build_quantizer(None, list(history))
    codec._fine_tune_native_prior = False

    def fit(self: _SampledOracleQuantizer, values: torch.Tensor, si: list[HistoryVector], *args: object) -> None:
        self.vector_size = values.numel()
        self.side_info_list_used = list(si)
        self.quantizer_prior_stage_rates = (.5, .5)
        self.training_sample_seed = 17
        _, metadata = self.preprocess_x(values)
        self.training_sample_indices = SamplePayload(
            values.numel(), min(sample_size, values.numel()), 17, b"", metadata).indices()

    with patch.object(_SampledOracleQuantizer, "train_model", fit):
        codec.pre_encode_training_steps(target)
    sampled = codec.quantizer.sample_indices.clone()
    ordinary = codec._ordinary_mask.clone()
    full_bins, _, metadata = codec.quantizer.encoding_process(target)
    with patch.object(PriorCalculator, "fit_prior_model") as oracle_fit:
        record = codec.create_r_record(10, 0)
        encoded = codec.encode(target, record)
        outer = decompress_data_list(encoded)
        transmitted = outer["payload_content"][0]
        if codec_class is SampledOracleRansRoundCodec:
            assert HEADER.unpack_from(transmitted)[0] == int(ordinary.sum()) if ordinary.any() else transmitted == b""
            actual_rate = 8 * (len(transmitted) + len(outer["sample_payload"])) / target.numel()
            assert record.coder_rate == pytest.approx(actual_rate)
            assert record.oracle_full_si_rans_rate == pytest.approx(actual_rate)
            assert sum(record.oracle_full_si_rans_stage_rates) == pytest.approx(actual_rate)
        else:
            assert torch.equal(transmitted, full_bins[:, ordinary])
        reconstruction = codec.decode(encoded, record)

    assert oracle_fit.call_count == 1
    assert oracle_fit.call_args.args[0].shape == (2, target.numel())
    assert oracle_fit.call_args.args[4] is codec._oracle_full_si_prior_model
    assert codec._oracle_full_si_prior_model is not codec.quantizer.coding_model
    assert record.oracle_full_si_prior_rate == pytest.approx(sum(record.oracle_full_si_prior_stage_rates))

    assert torch.equal(reconstruction[sampled], target[sampled])
    acquisition = 32 * sampled.numel() / target.numel()
    assert record.quantizer_prior_stage_rates == pytest.approx([
        normal - replaced + (acquisition if stage == 0 else 0)
        for stage, (normal, replaced) in enumerate(zip(
            record.normal_quantizer_prior_stage_rates, record.replaced_sample_prior_stage_rates, strict=True))
    ])
    assert record.server_si_prior_rate == pytest.approx(record.quantizer_prior_rate)
    if ordinary.any():
        marginal = PriorCalculator.compute_marginal_prior(full_bins[:, ordinary], 2, 2)
        expected_marginal = float(PriorCalculator.compute_code_lengths(
            marginal, full_bins[:, ordinary], 2).sum()) / target.numel()
        assert record.marginal_rate == pytest.approx(acquisition + expected_marginal)
    else:
        assert torch.equal(reconstruction, target)
        assert record.stage_wmapes == [0., 0.]
        assert record.quantizer_prior_stage_rates == [32., 0.]
        assert record.marginal_rate == 32.
    artifact = record.element_metrics
    assert torch.equal(artifact.bits[:, sampled], torch.stack((
        torch.full((sampled.numel(),), 32.), torch.zeros(sampled.numel()))))
    codec.quantizer.sample_indices = None
    baseline = codec.quantizer.decoding_stages_process((full_bins, metadata))
    assert torch.equal(reconstruction[ordinary], baseline[-1, ordinary])
    baseline[:, sampled] = target[sampled]
    assert record.stage_wmapes == pytest.approx([
        record_reconstruction_metrics(target, stage)["wmape"] for stage in baseline])

    codec.release_round_resources()
    assert codec._ordinary_mask is None and codec.quantizer.sample_reconstruction is None
    codec.round_name_full = "F"
    codec.refresh_side_information(history)
    with (patch.object(_SampledOracleQuantizer, "train_model", side_effect=AssertionError("F refitted")),
          patch.object(PriorCalculator, "fit_prior_model", side_effect=AssertionError("F refitted prior"))):
        codec.pre_encode_training_steps(target)
        frozen = codec.create_r_record(11, 0)
        frozen_encoded = codec.encode(target, frozen)
        frozen_outer = decompress_data_list(frozen_encoded)
        assert "sample_payload" not in frozen_outer
        if codec_class is SampledOracleRansRoundCodec:
            assert HEADER.unpack_from(frozen_outer["payload_content"][0])[0] == target.numel()
        else:
            assert frozen_outer["payload_content"][0].shape == (2, target.numel())
        frozen_reconstruction = codec.decode(frozen_encoded, frozen)
    assert frozen.sample_count == 0 and frozen.sample_payload_rate == 0
    expected = codec.quantizer.decoding_stages_process((full_bins, metadata))
    assert torch.equal(frozen_reconstruction, expected[-1])


def test_quantized_sample_keeps_ordinary_only_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    """Quantized acquisition retains its real packet cost and mixed reconstruction."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    target = torch.linspace(-2, 3, 12)
    history = [HistoryVector(target + offset) for offset in (-.2, .4)]
    codec = SampledRansRoundCodec(dict(
        bins_per_plane=2, num_planes=2, sample_extra_planes=1, sd_slices=(slice(0, 12),),
        sample_size=4, hidden_dim=4, layers=1, shared_heads=False, rans_lanes=2,
        sample_rans_lanes=2), "SR")
    codec.build_quantizer(None, list(history))
    codec.set_previous_codec(codec)
    codec._fine_tune_native_prior = False

    def fit(self: _SampleQuantizer, values: torch.Tensor, si: list[HistoryVector], *args: object) -> None:
        self.vector_size = values.numel()
        self.side_info_list_used = list(si)
        self.quantizer_prior_stage_rates = (.5,) * self.num_planes

    with patch.object(_SampleQuantizer, "train_model", fit):
        codec.pre_encode_training_steps(target)
    sampled = codec.quantizer.sample_indices.clone()
    acquired = codec.quantizer.sample_reconstruction.clone()
    native_state = {name: value.clone() for name, value in codec.quantizer.coding_model.state_dict().items()}

    def fit_oracle(
        bins: torch.Tensor, soft_codes: torch.Tensor, side_info: SideInfoMatrix | _SideInfoRows | torch.Tensor,
        config: WZcfgQuant, target_model: EncoderDecoderLayeredRNN, *args: object,
    ) -> None:
        assert bins.shape == (2, target.numel()) and side_info.shape == (target.numel(), 2)
        assert target_model is not codec.quantizer.coding_model
        with torch.no_grad():
            for head in target_model.conditionalPriors:
                head.weight.zero_()
                head.bias.copy_(torch.tensor([2., -2.]))

    record = codec.create_r_record(10, 0)
    with patch.object(PriorCalculator, "fit_prior_model", side_effect=fit_oracle) as oracle_fit:
        encoded = codec.encode(target, record)
    assert oracle_fit.call_count == 1
    assert oracle_fit.call_args.args[0].shape == (2, target.numel())
    outer = decompress_data_list(encoded)
    transmitted = outer["payload_content"][0]
    assert HEADER.unpack_from(transmitted)[0] == 8
    assert record.oracle_full_si_rans_rate == pytest.approx(
        8 * (len(transmitted) + len(outer["sample_payload"])) / target.numel())
    assert all(torch.equal(value, codec.quantizer.coding_model.state_dict()[name]) for name, value in native_state.items())
    bins, _, metadata = codec.quantizer.encoding_process(target)
    prior = PriorCalculator.compute_prior_from_network(
        codec._oracle_full_si_prior_model, bins, codec.quantizer.side_info_tensor(metadata))
    expected_prior = (PriorCalculator.compute_code_lengths(prior, bins, 2)[:, codec._ordinary_mask].sum(dim=1)
                      / target.numel()).tolist()
    expected_prior[0] += record.sample_payload_rate
    assert record.oracle_full_si_prior_stage_rates == pytest.approx(expected_prior)
    marginal = PriorCalculator.compute_marginal_prior(bins, 2, 2)
    expected_capped = (PriorCalculator.compute_capped_code_lengths(prior, marginal, bins, 2)[:, codec._ordinary_mask]
                       .sum(dim=1) / target.numel()).tolist()
    expected_capped[0] += record.sample_payload_rate
    assert record.oracle_full_si_capped_prior_stage_rates == pytest.approx(expected_capped)
    reconstruction = codec.decode(encoded, record)
    assert torch.equal(reconstruction[sampled], acquired)
    oracle_state = {name: value.clone() for name, value in codec._oracle_full_si_prior_model.state_dict().items()}
    codec.release_round_resources()
    assert codec.quantizer.sample_indices is None and codec._ordinary_mask is None
    codec.round_name_full = "F"
    codec.refresh_side_information(history)
    with patch.object(PriorCalculator, "fit_prior_model", side_effect=AssertionError("Frozen S refitted its prior")):
        frozen_record = codec.create_r_record(11, 0)
        codec.encode(target, frozen_record)
    assert frozen_record.sample_payload_rate == 0
    assert all(torch.equal(value, codec._oracle_full_si_prior_model.state_dict()[name]) for name, value in oracle_state.items())
