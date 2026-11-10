"""Check that wider S fits acquire from the preceding checkpoint architecture."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from Experiments.S_codec.config import load_run_plan
from FL_code.FL_core.utils import decompress_data_list
from FL_code.cancer_protocol.brent_wz_models import EncoderDecoderLayeredRNN
from FL_code.cancer_protocol.history import HistoryVector
from FL_code.cancer_protocol.sampled_codec import SamplePayload, SampledRoundCodec, _SampleQuantizer


def test_tailored_plan_uses_one_sample_coordinate_grid() -> None:
    """The three S labels share coordinates while each fit seed remains a separate case."""
    plan = load_run_plan(Path(__file__).with_name("plans") / "tailored_transfer_svhn_20261110.json")
    assert tuple(plan.codecs) == (
        "O", "O_tailored_scalar", "O_tailored_history", "S", "S_tailored_scalar",
        "S_tailored_history", "T", "T_tailored_scalar", "T_tailored_history",
    )
    assert all("sample_coordinate_seed=43" in plan.codecs[label]
               for label in ("S", "S_tailored_scalar", "S_tailored_history"))
    assert len(plan.cases) == 36
    assert plan.cases[:9] == tuple((label, 43) for label in plan.codecs)


def test_tailored_s_acquires_with_previous_width_then_fits_new_width() -> None:
    """A 4-wide deployed model supplies symbols to an 8-wide S fit and its frozen round."""
    torch.manual_seed(37)
    target = torch.linspace(-2, 3, 64)
    history = [HistoryVector(target * .7 + .1), HistoryVector(target * -.2 + .3)]
    previous_model = EncoderDecoderLayeredRNN(
        input_dim=1, side_info_size=2, bins_per_plane=2, num_planes=3,
        layers=1, hidden_dim=4, shared_encoder=False, shared_decoder=False,
        encoder_input_dim=1,
    )
    with torch.no_grad():
        for parameter in previous_model.parameters():
            parameter.uniform_(-.2, .2)

    def sample(seed: int, *, target_hidden_dim: int) -> tuple[SampledRoundCodec, SamplePayload, torch.Tensor, int]:
        torch.manual_seed(seed)
        codec = SampledRoundCodec(dict(
            bins_per_plane=2, num_planes=2, sample_extra_planes=1, sd_slices=(slice(0, 64),),
            sample_size=16, sample_coordinate_seed=11, sample_fit_epochs=1, hidden_dim=target_hidden_dim,
            layers=1, shared_heads=False, train_epochs=1, train_sample_size=64,
            train_batch_size=16, quantizer_train_repeats=1, max_training_attempts=2,
            prior_train_repeats=1, prior_retrain_epochs=1, mixed_precision=False,
            deduplicate_training=False,
        ), "S")
        codec.build_quantizer(None, history)
        codec._send_quantizer_state = False
        codec.set_previous_codec(SimpleNamespace(quantizer=SimpleNamespace(
            num_planes=3, trained_num_planes=3, coding_model=previous_model,
        )))
        fitted_widths: list[int] = []
        fitted_planes: list[int] = []

        def fit(self: _SampleQuantizer, values: torch.Tensor, si: list[HistoryVector], *args: object) -> None:
            fitted_widths.append(self.c_cfg.hidden_dim)
            fitted_planes.append(self.num_planes)
            self.vector_size = values.numel()
            self.side_info_list_used = list(si)
            self.quantizer_prior_stage_rates = (.5,) * self.num_planes
            self.training_sample_seed = 3
            self.training_sample_indices = torch.arange(min(16, values.numel()))

        with patch.object(_SampleQuantizer, "train_model", fit):
            codec.pre_encode_training_steps(target)
        packet: SamplePayload = decompress_data_list(codec._sample_payload)
        assert fitted_widths == [target_hidden_dim]
        assert fitted_planes == [3]
        return codec, packet, codec.quantizer.sample_reconstruction.clone(), codec.quantizer.c_cfg.hidden_dim

    tailored, packet, reconstruction, fit_width = sample(123, target_hidden_dim=8)
    control, control_packet, control_reconstruction, control_width = sample(123, target_hidden_dim=4)
    assert fit_width == 8 and control_width == 4
    assert tailored.quantizer.coding_model.encoder.input_layers[0].weight.shape[0] == 8
    assert tailored.quantizer.coding_model.num_planes == 2
    assert tailored.quantizer.heldout_rd_num_planes == 2
    assert (packet.vector_size, packet.sample_size, packet.seed, packet.format) == (
        control_packet.vector_size, control_packet.sample_size, control_packet.seed, control_packet.format)
    assert torch.equal(packet.symbols, control_packet.symbols)
    assert torch.equal(packet.indices(), control_packet.indices())
    assert torch.equal(packet.metadata.norm_factors, control_packet.metadata.norm_factors)
    assert torch.equal(reconstruction, control_reconstruction)
    assert tailored._previous_hidden_dim is None

    tailored.release_round_resources()
    tailored._send_quantizer_state = False
    tailored.round_name_full = "F"
    with patch.object(_SampleQuantizer, "train_model", side_effect=AssertionError("Frozen S acquired a sample")):
        tailored.pre_encode_training_steps(target)
    assert tailored._sample_payload is None
    assert tailored.quantizer.sample_reconstruction is None
