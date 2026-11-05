from __future__ import annotations

from types import SimpleNamespace
import subprocess
import sys
from unittest.mock import patch

import torch

from FL_code.cancer_protocol.brent_wz_models import EncoderDecoderLayeredRNN
from FL_code.cancer_protocol.cancer_protocol import WZCancerProtocol
from FL_code.cancer_protocol.round_codecs import Oracle_RoundCodec, T_RoundCodec, _WZRoundCodec
from FL_code.cancer_protocol.sampled_codec import SampledRoundCodec

from Experiments.S_codec.warm_protocol import _CheckpointProtocol


def _model(si_size: int, planes: int = 4) -> EncoderDecoderLayeredRNN:
    model = EncoderDecoderLayeredRNN(
        input_dim=1, side_info_size=si_size, bins_per_plane=2, num_planes=planes,
        layers=1, hidden_dim=4,
    )
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(0.25)
    return model


def _codec(codec_class: type[_WZRoundCodec], *, planes: int, warm: bool = False, encoder_history: int = 0) -> _WZRoundCodec:
    return codec_class({
        "bins_per_plane": 2, "num_planes": planes, "hidden_dim": 4, "layers": 1,
        "warm_training": warm, "shared_heads": False, "sd_slices": None,
        "encoder_history": encoder_history,
    }, "test")


def _parent(
    codec_class: type[_WZRoundCodec], *, si_size: int, value: float
) -> tuple[_WZRoundCodec, EncoderDecoderLayeredRNN]:
    parent = _codec(codec_class, planes=4)
    model = _model(si_size)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(value)
    parent.quantizer = SimpleNamespace(side_info_size=si_size, coding_model=model)
    return parent, model


def test_warm_quantizer_starts_from_own_client_checkpoint_and_trims_only_three_plane_heads() -> None:
    protocol = _CheckpointProtocol()
    parent0, model0 = _parent(Oracle_RoundCodec, si_size=5, value=0.2)
    parent1, model1 = _parent(Oracle_RoundCodec, si_size=5, value=0.8)
    protocol.parents = {0: parent0, 1: parent1}
    codec = _codec(Oracle_RoundCodec, planes=3, warm=True)

    state0, = protocol.quantizer_initial_states(codec, 0, 5)
    state1, = protocol.quantizer_initial_states(codec, 1, 5)

    assert codec.warm_parent_slots == (1,)
    assert state0.keys() == state1.keys()
    assert all(torch.equal(state0[name], tensor.cpu()) for name, tensor in model0.state_dict().items()
               if not (name.startswith(("binners.", "reconstructors.", "conditionalPriors."))
                       and int(name.split(".")[1]) >= 3))
    assert all(torch.equal(state1[name], tensor.cpu()) for name, tensor in model1.state_dict().items()
               if not (name.startswith(("binners.", "reconstructors.", "conditionalPriors."))
                       and int(name.split(".")[1]) >= 3))
    assert not any(name.startswith(("binners.3.", "reconstructors.3.", "conditionalPriors.3."))
                   for name in state0)


def test_sampled_codec_retains_four_plane_parent_state() -> None:
    protocol = _CheckpointProtocol()
    parent, model = _parent(Oracle_RoundCodec, si_size=5, value=0.4)
    protocol.parents = {3: parent}
    codec = _codec(SampledRoundCodec, planes=3, warm=True)

    (state,) = protocol.quantizer_initial_states(codec, 3, 5)

    assert len(state) == len(model.state_dict())
    assert all(torch.equal(state[name], tensor.cpu()) for name, tensor in model.state_dict().items())
    assert codec.warm_parent_slots == (3,)


def test_history_warm_start_zero_pads_only_added_encoder_columns() -> None:
    protocol = _CheckpointProtocol()
    parent, model = _parent(Oracle_RoundCodec, si_size=5, value=0.4)
    protocol.parents = {3: parent}
    codec = _codec(Oracle_RoundCodec, planes=4, warm=True, encoder_history=5)

    (state,) = protocol.quantizer_initial_states(codec, 3, 5)

    weight_name = "encoder.input_layers.0.weight"
    assert torch.equal(state[weight_name][:, :1], model.state_dict()[weight_name].cpu())
    assert torch.count_nonzero(state[weight_name][:, 1:]) == 0


def test_t_round_reuses_its_saved_full_server_si_prior_without_cold_fallback() -> None:
    protocol = _CheckpointProtocol()
    parent, _ = _parent(T_RoundCodec, si_size=5, value=0.6)
    parent._server_si_prior_model = _model(150).copy_for_prior_retraining()
    with torch.no_grad():
        for parameter in parent._server_si_prior_model.parameters():
            parameter.fill_(0.9)
    protocol.parents = {4: parent}
    codec = _codec(T_RoundCodec, planes=3, warm=True)
    protocol.set_schedule(0, ("T|bins_per_plane=2|num_planes=3|warm_training=True", "F"))

    with patch.object(WZCancerProtocol, "create_round_codec", return_value=codec):
        created = protocol.create_round_codec(0, 4)

    assert created is codec
    plan = codec._server_si_prior_training_plan
    assert plan is not None
    assert plan.parent_slots == (4,)
    assert plan.attempts_per_parent == codec.c_cfg.warm_retrain_repeats == 2
    assert all(torch.equal(plan.initial_states[0][name], value.cpu())
               for name, value in parent._server_si_prior_model.state_dict().items()
               if not (name.startswith("conditionalPriors.") and int(name.split(".")[1]) >= 3))
    assert not any(name.startswith("conditionalPriors.3.") for name in plan.initial_states[0])
    assert all(value.numel() for value in plan.initial_states[0].values())


def test_snapshot_records_effective_warm_candidate_budget() -> None:
    snapshot = _CheckpointProtocol().config_snapshot()
    policy = snapshot["checkpoint_warm_policy"]
    assert policy["warm_train_epochs"] == 35
    assert policy["warm_candidates"] == 2


def test_warm_protocol_registers_rans_codecs_in_a_fresh_process() -> None:
    """The command-line worker must resolve transports without another test importing them."""
    subprocess.run((sys.executable, "-c", "from Experiments.S_codec.warm_protocol import _CheckpointProtocol; "
                    "p = _CheckpointProtocol(); p.set_schedule(10, ('OR|bins_per_plane=2|num_planes=3|warm_training', 'F'))"), check=True)


def test_frozen_round_reuses_the_finetuned_codec_and_does_not_reload_the_parent() -> None:
    """The measured client's round-ten result, rather than its old bootstrap, must back F."""
    from FL_code.FL_core.codec import Access, CompressionRecord

    protocol = _CheckpointProtocol(sd_slices=(slice(0, 4),))
    protocol.set_schedule(10, ("O|bins_per_plane=2|num_planes=3|hidden_dim=4|layers=1|shared_heads=False|warm_training", "F"))
    for round_id in range(5, 10):
        for client in range(2):
            protocol._recons_history.commit(torch.arange(4).float() + round_id + client,
                                            CompressionRecord(round_id, client, "F"), Access.TEMPORAL_TOO)
    parent, _ = _parent(Oracle_RoundCodec, si_size=10, value=0.7)
    protocol.parents = {0: parent}
    protocol.last_trained_codec = {0: parent}
    codec = protocol.create_round_codec(10, 0)
    assert protocol.last_trained_codec[0] is codec and codec is not parent
    assert codec.quantizer._warm_start_states
    assert all(torch.equal(value, codec.quantizer._warm_start_states[0][name])
               for name, value in codec.quantizer.coding_model.state_dict().items())
    codec.quantizer.vector_size = 4
    codec.quantizer.side_info_list_used = list(codec.si)
    codec.quantizer.quantizer_prior_stage_rates = (.1, .2, .3)
    codec._send_quantizer_state = False
    with patch.object(protocol, "quantizer_initial_states", side_effect=AssertionError("F reloaded the parent")):
        frozen = protocol.create_round_codec(11, 0)
    assert frozen is codec


def test_t_build_loads_native_temporal_weights_and_a_separate_full_si_prior() -> None:
    """Actual protocol construction loads both T checkpoint architectures without training."""
    from FL_code.FL_core.codec import Access, CompressionRecord

    protocol = _CheckpointProtocol(sd_slices=(slice(0, 4),))
    protocol.set_schedule(10, ("T|bins_per_plane=2|num_planes=3|hidden_dim=4|layers=1|shared_heads=False|warm_training", "F"))
    for round_id in range(5, 10):
        for client in range(30):
            protocol._recons_history.commit(torch.arange(4).float() + round_id + client,
                                            CompressionRecord(round_id, client, "F"), Access.TEMPORAL_TOO)
    parent, _ = _parent(T_RoundCodec, si_size=5, value=0.8)
    parent._server_si_prior_model = _model(150).copy_for_prior_retraining()
    protocol.parents = {7: parent}
    codec = protocol.create_round_codec(10, 7)
    assert codec.quantizer.side_info_size == 5
    assert codec.quantizer._warm_start_states and codec.quantizer.training_config().train_epochs == 35
    assert all(torch.equal(value, codec.quantizer._warm_start_states[0][name])
               for name, value in codec.quantizer.coding_model.state_dict().items())
    plan = codec._server_si_prior_training_plan
    assert plan.parent_slots == (7,) and len(codec._server_si_prior_side_information) == 150
    prior = _model(150, planes=3).copy_for_prior_retraining()
    prior.load_state_dict(plan.initial_states[0])
