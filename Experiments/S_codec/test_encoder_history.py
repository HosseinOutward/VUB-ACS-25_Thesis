from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from Experiments.S_codec.encoder_history import RawEncoderHistory
from Experiments.S_codec.run import _simulate_client
from Experiments.S_codec.warm_protocol import _CheckpointProtocol
from FL_code.cancer_protocol.brent_wz_models import EncoderDecoderLayeredRNN
from FL_code.cancer_protocol.cancer_protocol import WZCancerProtocol
from FL_code.FL_core.codec import Access, CompressionRecord
from FL_code.cancer_protocol.round_codecs import Oracle_RoundCodec, T_RoundCodec
from FL_code.cancer_protocol.sampled_codec import SampledRoundCodec


def test_raw_history_ring_is_lossless_bounded_and_client_local(tmp_path: Path) -> None:
    history = RawEncoderHistory(tmp_path, capacity=3, vector_size=2, client_ids=(2, 7))
    vectors = [torch.tensor([index / 7, -index / 11], dtype=torch.float32) for index in range(5)]
    for vector in vectors[:2]:
        history.commit(2, vector)
    history.commit(7, torch.tensor([19.25, -0.125], dtype=torch.float32))

    assert all(torch.equal(actual, expected) for actual, expected in zip(history.latest(2, 2), vectors[:2], strict=True))
    assert torch.equal(history.latest(7, 1)[0], torch.tensor([19.25, -0.125], dtype=torch.float32))
    for vector in vectors[2:]:
        history.commit(2, vector)
    assert all(torch.equal(actual, expected) for actual, expected in zip(history.latest(2, 3), vectors[2:], strict=True))
    assert torch.equal(torch.from_file(str(tmp_path / "client2.f32"), shared=True, size=6),
                       torch.stack((vectors[3], vectors[4], vectors[2])).reshape(-1))
    with pytest.raises(AssertionError):
        history.commit(2, torch.ones(2, dtype=torch.float64))


def test_runner_clears_mapped_history_before_successful_ring_commit(tmp_path: Path) -> None:
    history = RawEncoderHistory(tmp_path, capacity=2, vector_size=1, client_ids=(0,))
    history.commit(0, torch.tensor([1.0]))
    history.commit(0, torch.tensor([2.0]))
    quantizer = SimpleNamespace(encoder_history_values=history.latest(0, 2))
    codec = Oracle_RoundCodec({"bins_per_plane": 2, "num_planes": 1, "hidden_dim": 4, "layers": 1,
                               "sd_slices": None}, "test")
    codec.quantizer = quantizer
    protocol = SimpleNamespace(last_trained_codec={0: codec})
    store = SimpleNamespace(
        manager=None, raw_history=history,
    )

    def simulate(*args: object) -> None:
        assert quantizer.encoder_history_values

    original_commit = history.commit

    def commit(client_id: int, delta: torch.Tensor) -> None:
        assert quantizer.encoder_history_values == ()
        original_commit(client_id, delta)

    with patch("Experiments.S_codec.run.simulate_compression", simulate), patch.object(history, "commit", commit):
        _simulate_client(protocol, torch.tensor([3.0]), 0, 12, store, tmp_path, measured=True)

    assert torch.equal(history.latest(0, 2)[0], torch.tensor([2.0]))
    assert torch.equal(history.latest(0, 2)[1], torch.tensor([3.0]))


def test_runner_clears_history_and_does_not_commit_failed_round(tmp_path: Path) -> None:
    history = RawEncoderHistory(tmp_path, capacity=2, vector_size=1, client_ids=(0,))
    history.commit(0, torch.tensor([1.0]))
    quantizer = SimpleNamespace(encoder_history_values=history.latest(0, 1))
    codec = Oracle_RoundCodec({"bins_per_plane": 2, "num_planes": 1, "hidden_dim": 4, "layers": 1,
                               "sd_slices": None}, "test")
    codec.quantizer = quantizer
    protocol = SimpleNamespace(last_trained_codec={0: codec})
    store = SimpleNamespace(manager=None, raw_history=history)

    with patch("Experiments.S_codec.run.simulate_compression", side_effect=RuntimeError("encode failed")):
        with pytest.raises(RuntimeError, match="encode failed"):
            _simulate_client(protocol, torch.tensor([2.0]), 0, 12, store, tmp_path, measured=True)

    assert quantizer.encoder_history_values == ()
    assert torch.equal(history.latest(0, 1)[0], torch.tensor([1.0]))


def test_t_round_ten_history_refreshes_on_frozen_eleven_without_prior_refit(tmp_path: Path) -> None:
    token = "T|bins_per_plane=2|num_planes=3|hidden_dim=4|layers=1|encoder_history=5"
    protocol = _CheckpointProtocol(sd_slices=(slice(0, 4),))
    protocol.set_schedule(10, (token, "F"))
    for round_id in range(5, 10):
        for client_id in range(2):
            protocol._recons_history.commit(
                torch.full((4,), float(round_id * 10 + client_id)),
                CompressionRecord(round_id, client_id, "F"), Access.TEMPORAL_TOO,
            )

    def model(side_info_size: int) -> EncoderDecoderLayeredRNN:
        return EncoderDecoderLayeredRNN(
            input_dim=1, side_info_size=side_info_size, bins_per_plane=2, num_planes=3,
            layers=1, hidden_dim=4,
        )

    parent = T_RoundCodec({
        "bins_per_plane": 2, "num_planes": 3, "hidden_dim": 4, "layers": 1, "sd_slices": None,
    }, "T")
    parent.quantizer = SimpleNamespace(side_info_size=5, coding_model=model(5))
    parent._server_si_prior_model = model(150).copy_for_prior_retraining()
    protocol.parents = {0: parent}
    codec10 = T_RoundCodec({
        "bins_per_plane": 2, "num_planes": 3, "hidden_dim": 4, "layers": 1,
        "sd_slices": None, "encoder_history": 5,
    }, token)
    codec10.quantizer = SimpleNamespace(
        encoder_history=5, encoder_history_values=(), vector_size=4, side_info_list_used=[],
        quantizer_prior_stage_rates=(1.0,), no_side_info=True, side_info_size=5,
    )

    with patch.object(WZCancerProtocol, "create_round_codec", return_value=codec10):
        created = protocol.create_round_codec(10, 0)
    assert created is codec10
    assert all(torch.equal(value, torch.full((4,), float(round_id)))
               for value, round_id in zip(codec10.quantizer.encoder_history_values, (50, 60, 70, 80, 90), strict=True))
    protocol.last_trained_codec[0] = codec10
    setup = SimpleNamespace(manager=None, raw_history=None)
    with patch("Experiments.S_codec.run.simulate_compression", side_effect=lambda *_args: protocol._recons_history.commit(
        torch.full((4,), 100.0), CompressionRecord(10, 0, "T"), Access.TEMPORAL_TOO)):
        _simulate_client(protocol, torch.full((4,), 10.0), 0, 10, setup, tmp_path, measured=True)

    frozen = protocol.create_round_codec(11, 0)

    assert frozen is codec10
    assert frozen._server_si_prior_training_plan is None
    assert all(torch.equal(value, torch.full((4,), float(round_id)))
               for value, round_id in zip(frozen.quantizer.encoder_history_values, (60, 70, 80, 90, 100), strict=True))


def test_s_training_uses_own_reconstructions_but_inference_uses_raw_history(tmp_path: Path) -> None:
    raw_history = RawEncoderHistory(tmp_path, capacity=5, vector_size=4, client_ids=(0,))
    for round_id in range(5, 10):
        raw_history.commit(0, torch.full((4,), float(round_id)))
    token = "S|bins_per_plane=2|num_planes=3|hidden_dim=4|layers=1|encoder_history=5"
    protocol = _CheckpointProtocol(sd_slices=(slice(0, 4),))
    protocol.set_schedule(10, (token, "F"))
    protocol.raw_history = raw_history
    for round_id in range(5, 10):
        protocol._recons_history.commit(
            torch.full((4,), float(round_id * 10)),
            CompressionRecord(round_id, 0, "F"), Access.SERVER_ONLY,
        )
        protocol._recons_history.commit(
            torch.full((4,), float(round_id * 100)),
            CompressionRecord(round_id, 1, "F"), Access.SERVER_ONLY,
        )
    parent = Oracle_RoundCodec({"bins_per_plane": 2, "num_planes": 3, "hidden_dim": 4, "layers": 1,
                                "sd_slices": None}, "O")
    parent.quantizer = SimpleNamespace(side_info_size=5, coding_model=EncoderDecoderLayeredRNN(
        input_dim=1, side_info_size=5, bins_per_plane=2, num_planes=3, layers=1, hidden_dim=4))
    protocol.parents = {0: parent}
    codec = SampledRoundCodec({"bins_per_plane": 2, "num_planes": 3, "hidden_dim": 4, "layers": 1,
                               "sd_slices": None, "encoder_history": 5}, token)
    codec.quantizer = SimpleNamespace(encoder_history_values=(), vector_size=4, side_info_list_used=[],
                                      quantizer_prior_stage_rates=(1.0,), no_side_info=True, side_info_size=5)

    with patch.object(WZCancerProtocol, "create_round_codec", return_value=codec):
        protocol.create_round_codec(10, 0)

    own_reconstructions = protocol._recons_history.view(Access.SERVER_ONLY, 0)[0]
    assert codec.encoder_training_history_values == tuple(entry.value for entry in own_reconstructions)
    assert [value.materialize()[0].item() for value in codec.encoder_training_history_values] == [50, 60, 70, 80, 90]
    assert all(torch.equal(value, torch.full((4,), float(round_id)))
               for value, round_id in zip(codec.quantizer.encoder_history_values, range(5, 10), strict=True))
