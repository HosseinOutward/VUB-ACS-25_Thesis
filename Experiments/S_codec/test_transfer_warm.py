"""Function-preserving widening for checkpoint-parented S_codec rounds."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from FL_code.FL_core.codec import Access, CompressionRecord
from FL_code.cancer_protocol.brent_wz_models import EncoderDecoderLayeredRNN
from FL_code.cancer_protocol.cancer_protocol import WZCancerProtocol
from FL_code.cancer_protocol.history import HistoryVector
from FL_code.cancer_protocol.round_codecs import Oracle_RoundCodec, T_RoundCodec, _WZRoundCodec
from FL_code.cancer_protocol.sampled_codec import SampledRoundCodec
from FL_code.cancer_protocol.wz_quantizer import new_rnn_model
from Experiments.S_codec.warm_protocol import _CheckpointProtocol, _widen_model_state


def _model(
    hidden: int, si_size: int, planes: int = 4, *, encoder_input_dim: int = 1,
    shared_heads: bool = False,
) -> EncoderDecoderLayeredRNN:
    return new_rnn_model(
        planes, 2, si_size, False, hidden, 2, shared_heads, encoder_input_dim=encoder_input_dim,
    )


def _codec(codec_class: type[_WZRoundCodec], *, planes: int, hidden: int, warm: bool = True,
           encoder_history: int = 0) -> _WZRoundCodec:
    return codec_class({
        "bins_per_plane": 2, "num_planes": planes, "hidden_dim": hidden, "layers": 2,
        "warm_training": warm, "shared_heads": False, "sd_slices": (slice(0, 4),),
        "encoder_history": encoder_history,
    }, "test")


def test_widening_preserves_hard_outputs_and_keeps_new_units_trainable() -> None:
    torch.manual_seed(41)
    source = _model(128, 5, encoder_input_dim=1)
    target = _model(256, 5, encoder_input_dim=5)
    fresh_encoder_rows = target.encoder.input_layers[0].weight[128:].clone()
    target.load_state_dict(_widen_model_state(source, target))
    torch.testing.assert_close(target.encoder.input_layers[0].weight[128:], fresh_encoder_rows)
    source.eval()
    target.eval()
    x = torch.randn(32, 5)
    si = torch.randn(32, 5)
    old_bins, _ = source.encode(x[:, :1], force_softmax=True)
    new_bins, _ = target.encode(x, force_softmax=True)
    assert all(torch.equal(left, right) for left, right in zip(old_bins, new_bins, strict=True))
    old_codes = [F.one_hot(value, 2).float() for value in old_bins]
    new_codes = [F.one_hot(value, 2).float() for value in new_bins]
    for old, new in zip(source.decode(old_codes, si), target.decode(new_codes, si), strict=True):
        torch.testing.assert_close(old, new, rtol=0, atol=1e-7)
    for old, new in zip(source.get_priors(old_codes, si, force_softmax=True),
                        target.get_priors(new_codes, si, force_softmax=True), strict=True):
        torch.testing.assert_close(old, new, rtol=0, atol=1e-7)

    assert torch.count_nonzero(target.encoder.input_layers[0].weight[:128, 1:]) == 0
    assert torch.count_nonzero(target.encoder.input_layers[0].weight[128:]) > 0
    for name, value in target.state_dict().items():
        if name.startswith(("binners.", "reconstructors.", "conditionalPriors.")) and name.endswith(".weight"):
            assert torch.count_nonzero(value[:, 128:]) == 0

    target.train()
    optimizer = torch.optim.SGD(target.parameters(), lr=1e-3)
    _, soft_codes = target.encode(x)
    reconstruction = target.decode(soft_codes, si)[-1]
    reconstruction.square().mean().backward()
    assert target.reconstructors[-1].weight.grad is not None
    assert torch.count_nonzero(target.reconstructors[-1].weight.grad[:, 128:]) > 0
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    _, soft_codes = target.encode(x)
    target.decode(soft_codes, si)[-1].square().mean().backward()
    assert target.encoder.input_layers[0].weight.grad is not None
    assert torch.count_nonzero(target.encoder.input_layers[0].weight.grad[128:]) > 0


@pytest.mark.parametrize("shared_heads", (False, True))
def test_widening_preserves_shared_and_per_plane_head_architectures(shared_heads: bool) -> None:
    source = _model(4, 3, planes=2, shared_heads=shared_heads)
    target = _model(8, 3, planes=2, shared_heads=shared_heads)
    target.load_state_dict(_widen_model_state(source, target))
    assert source.shared_encoder is target.shared_encoder is shared_heads
    assert source.shared_decoder is target.shared_decoder is shared_heads


def test_widening_rejects_shrink_and_architecture_changes() -> None:
    source = _model(128, 3)
    with pytest.raises(ValueError, match="requires growth"):
        _widen_model_state(source, _model(64, 3))
    with pytest.raises(ValueError, match="shared_encoder"):
        _widen_model_state(source, _model(256, 3, shared_heads=True))
    fewer_layers = EncoderDecoderLayeredRNN(
        input_dim=1, side_info_size=3, bins_per_plane=2, num_planes=4,
        layers=1, hidden_dim=256,
    )
    with pytest.raises(ValueError, match="layer count"):
        _widen_model_state(source, fewer_layers)


def test_s_round_widens_parent_and_keeps_fourth_plane() -> None:
    protocol = _CheckpointProtocol()
    parent = _codec(Oracle_RoundCodec, planes=4, hidden=128)
    parent.quantizer = SimpleNamespace(side_info_size=4, coding_model=_model(128, 4))
    protocol.parents = {3: parent}
    codec = SampledRoundCodec({
        "bins_per_plane": 2, "num_planes": 3, "hidden_dim": 256, "layers": 2,
        "warm_training": True, "shared_heads": False, "sd_slices": (slice(0, 4),),
        "encoder_history": 4, "sample_extra_planes": 1,
    }, "S")

    (state,) = protocol.quantizer_initial_states(codec, 3, 4)
    assert "binners.3.weight" in state
    assert state["encoder.input_layers.0.weight"].shape == (256, 5)
    torch.testing.assert_close(state["encoder.input_layers.0.weight"][:128, :1],
                               parent.quantizer.coding_model.encoder.input_layers[0].weight)
    assert torch.count_nonzero(state["encoder.input_layers.0.weight"][:128, 1:]) == 0
    assert torch.count_nonzero(state["encoder.input_layers.0.weight"][128:]) > 0
    assert torch.count_nonzero(state["binners.3.weight"][:, 128:]) == 0

    codec.build_quantizer(None, [HistoryVector(torch.zeros(4)) for _ in range(4)], (state,))
    assert codec.quantizer.coding_model.num_planes == 4
    assert codec.quantizer.coding_model.encoder.input_layers[0].weight.shape == (256, 5)


def test_t_server_prior_widens_and_frozen_round_keeps_widened_codec() -> None:
    protocol = _CheckpointProtocol(sd_slices=(slice(0, 4),))
    schedule = ("T|bins_per_plane=2|num_planes=3|hidden_dim=256|layers=2|shared_heads=False|warm_training=True", "F")
    protocol.set_schedule(10, schedule)
    for round_id in range(5, 10):
        for client in range(30):
            protocol._recons_history.commit(
                torch.arange(4).float() + round_id + client,
                CompressionRecord(round_id, client, "F"), Access.TEMPORAL_TOO,
            )
    parent = _codec(T_RoundCodec, planes=4, hidden=128)
    parent.quantizer = SimpleNamespace(side_info_size=5, coding_model=_model(128, 5))
    parent._server_si_prior_model = _model(128, 150).copy_for_prior_retraining()
    protocol.parents = {7: parent}

    codec = protocol.create_round_codec(10, 7)
    assert codec.quantizer.coding_model.encoder.input_layers[0].weight.shape == (256, 1)
    plan = codec._server_si_prior_training_plan
    assert plan is not None and plan.parent_slots == (7,)
    prior = _model(256, 150, planes=3).copy_for_prior_retraining()
    prior.load_state_dict(plan.initial_states[0])
    assert prior.conditionalRNN.input_layers[0].weight.shape == (256, 152)
    assert torch.count_nonzero(plan.initial_states[0]["conditionalPriors.0.weight"][:, 128:]) == 0
    assert torch.count_nonzero(prior.conditionalRNN.input_layers[0].weight[128:]) > 0

    codec.quantizer.vector_size = 4
    codec.quantizer.side_info_list_used = list(codec.si)
    codec.quantizer.quantizer_prior_stage_rates = (.1, .2, .3)
    codec._send_quantizer_state = False
    with patch.object(protocol, "quantizer_initial_states", side_effect=AssertionError("F reloaded parent")):
        frozen = protocol.create_round_codec(11, 7)
    assert frozen is codec
    assert frozen.quantizer.coding_model.encoder.input_layers[0].weight.shape == (256, 1)


def test_equal_width_warm_start_does_not_advance_rng_or_change_parent_state() -> None:
    protocol = _CheckpointProtocol()
    parent = _codec(Oracle_RoundCodec, planes=4, hidden=128)
    parent_state = _model(128, 4).state_dict()
    parent.quantizer = SimpleNamespace(side_info_size=4, coding_model=_model(128, 4))
    parent.quantizer.coding_model.load_state_dict(parent_state)
    protocol.parents = {1: parent}
    codec = _codec(Oracle_RoundCodec, planes=4, hidden=128)
    before = torch.random.get_rng_state().clone()
    (state,) = protocol.quantizer_initial_states(codec, 1, 4)
    assert torch.equal(before, torch.random.get_rng_state())
    assert all(torch.equal(state[name], value) for name, value in parent.quantizer.coding_model.state_dict().items())
