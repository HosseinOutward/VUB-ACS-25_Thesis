"""Check which history the protocol hands each codec's encoder and when the raw ring advances."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from FL_code.FL_core.codec import Access, CompressionRecord, create_protocol, simulate_compression
from FL_code.cancer_protocol.brent_wz_models import EncoderDecoderLayeredRNN
from FL_code.cancer_protocol.cancer_protocol import _WZProtocol
from FL_code.cancer_protocol.history import HistoryVector
from FL_code.cancer_protocol.sampled_codec import SamplePayload, SampledRansRoundCodec
from FL_code.FL_core.utils import decompress_data_list

SIZE = 128
SLICES = (slice(0, SIZE),)
SMALL = "bins_per_plane=2|num_planes=2|layers=1|hidden_dim=8"


def _protocol(token: str, rounds: int, *, seed_raw: bool = True) -> tuple[_WZProtocol, dict[int, list[torch.Tensor]]]:
    """Seed `rounds` decoded rounds for two clients; the ledger holds reconstructions, the ring raw updates."""
    protocol = create_protocol("wz_cancer", SLICES)
    protocol.set_schedule(rounds, (f"{token}|{SMALL}", "F"))
    raw: dict[int, list[torch.Tensor]] = {client: [] for client in range(2)}
    for round_id in range(rounds):
        for client in range(2):
            raw[client].append(torch.randn(SIZE))
            protocol._recons_history.commit(
                raw[client][-1] + 0.5, CompressionRecord(round_id, client, "I"), Access.TEMPORAL_TOO)
            if seed_raw:
                protocol.raw_history.commit(client, raw[client][-1])
    return protocol, raw


def _ledger(protocol: _WZProtocol, access: Access, client: int, count: int) -> list[torch.Tensor]:
    return [entry.value.materialize() for entry in protocol._recons_history.view(access, client)[client][-count:]]


@pytest.fixture(autouse=True)
def _cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def test_ring_advances_through_simulate_compression_and_is_strictly_prior(tmp_path: Path) -> None:
    """Identity rounds commit raw deltas too; a later codec sees only vectors from before its round."""
    protocol = create_protocol("wz_cancer", SLICES)
    protocol.set_schedule(5, (f"O|{SMALL}", "F"))
    manager = SimpleNamespace(param_count=SIZE)
    deltas = [torch.randn(SIZE) for _ in range(5)]
    for round_id, delta in enumerate(deltas):
        assert protocol.raw_history.count(0) == round_id
        simulate_compression(protocol, delta, 0, round_id, manager, tmp_path, {}, (), ())
    assert protocol.raw_history.count(0) == 5
    codec = protocol.create_round_codec(5, 0)
    assert all(torch.equal(got, want) for got, want in zip(codec.quantizer.encoder_history_values, deltas, strict=True))
    assert len(codec.quantizer.encoder_history_values) == 5


def test_o_and_frozen_f_get_raw_history_and_refresh_after_each_round() -> None:
    """The F round re-reads the ring after the O round's raw update is committed and its views released."""
    protocol, raw = _protocol("O", 5)
    codec = protocol.create_round_codec(5, 0)
    history = codec.quantizer.encoder_history_values
    assert all(torch.equal(got, want) for got, want in zip(history, raw[0], strict=True))

    delta = torch.randn(SIZE)
    codec.quantizer.vector_size = SIZE
    codec.quantizer.quantizer_prior_stage_rates = (.5, .5)
    codec.quantizer.side_info_list_used = codec.si
    record = codec.create_r_record(5, 0)
    protocol.after_encode(delta, record, codec)
    assert codec.quantizer.encoder_history_values == ()
    protocol.after_decode(delta + 0.5, record, codec)
    frozen = protocol.create_round_codec(6, 0)
    assert frozen is codec
    assert all(torch.equal(got, want) for got, want in zip(frozen.quantizer.encoder_history_values, [*raw[0][1:], delta], strict=True))


@pytest.mark.parametrize("rounds", [3, 5])
def test_t_gets_reconstructed_own_history_with_fewer_than_k_early(rounds: int) -> None:
    """T never reads the raw ring; early clients simply have fewer vectors."""
    protocol, raw = _protocol("T", rounds, seed_raw=False)
    codec = protocol.create_round_codec(rounds, 0)
    expected = _ledger(protocol, Access.TEMPORAL_TOO, 0, 5)
    assert len(expected) == rounds
    assert all(torch.equal(got, want) for got, want in zip(codec.quantizer.encoder_history_values, expected, strict=True))
    assert not torch.equal(codec.quantizer.encoder_history_values[0], raw[0][0])


def test_early_o_has_fewer_than_k_raw_vectors() -> None:
    protocol, raw = _protocol("O", 3)
    codec = protocol.create_round_codec(3, 1)
    assert len(codec.quantizer.encoder_history_values) == 3
    assert all(torch.equal(got, want) for got, want in zip(codec.quantizer.encoder_history_values, raw[1], strict=True))


@pytest.mark.parametrize("token", ["O", "S|sample_size=64|sample_extra_planes=0"])
def test_ledger_seeded_without_raw_ring_fails_loudly(token: str) -> None:
    protocol, _ = _protocol(token, 5, seed_raw=False)
    with pytest.raises(AssertionError, match="seed the raw ring"):
        protocol.create_round_codec(5, 0)


def test_s_trained_round_gets_reconstructed_training_history_and_raw_encoding_history() -> None:
    protocol, raw = _protocol("S|sample_size=64|sample_extra_planes=0", 5)
    codec = protocol.create_round_codec(5, 0)
    assert all(torch.equal(got, want) for got, want in zip(codec.quantizer.encoder_history_values, raw[0], strict=True))
    training = [history.materialize() for history in codec.encoder_training_history_values]
    assert all(torch.equal(got, want) for got, want in zip(training, _ledger(protocol, Access.SERVER_ONLY, 0, 5), strict=True))
    record = codec.create_r_record(5, 0)
    protocol.after_encode(raw[0][0], record, codec)
    assert codec.quantizer.encoder_history_values == () and codec.encoder_training_history_values == ()


def test_s_rejects_unsupported_history_combinations() -> None:
    with pytest.raises(ValueError, match="encoder_history"):
        SampledRansRoundCodec.validate_cfg(bins_per_plane=2, num_planes=1, sample_refiner=True)
    SampledRansRoundCodec.validate_cfg(bins_per_plane=2, num_planes=1, sample_refiner=True, encoder_history=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="The quantizer training loop requires CUDA.")
def test_s_final_fit_sees_sampled_reconstructed_history_and_encoding_sees_raw(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(314)
    monkeypatch.undo()
    target = torch.randn(2048)
    raw_history = target * 0.8 + 0.1 * torch.randn(2048)
    reconstructed = target + 0.05 * torch.randn(2048)
    codec = SampledRansRoundCodec(dict(
        bins_per_plane=2, num_planes=1, encoder_history=1, sd_slices=(slice(0, 2048),),
        sample_size=512, sample_extra_planes=0, sample_rans_lanes=8, rans_lanes=8,
        hidden_dim=8, layers=1, shared_heads=False, train_epochs=1, train_sample_size=2048,
        train_batch_size=512, quantizer_train_repeats=1, max_training_attempts=8,
        prior_train_repeats=1, prior_retrain_epochs=1, sample_fit_epochs=1,
        sample_fit_batch_size=512, mixed_precision=False, deduplicate_training=False,
    ), "SR")
    codec.build_quantizer(None, [HistoryVector(reconstructed)])
    codec.quantizer.encoder_history_values = (raw_history,)
    codec.encoder_training_history_values = (HistoryVector(reconstructed + 0.3),)
    parent = EncoderDecoderLayeredRNN(
        input_dim=1, encoder_input_dim=2, side_info_size=1, bins_per_plane=2, num_planes=1,
        layers=1, hidden_dim=8, shared_encoder=False, shared_decoder=False)
    codec.set_previous_codec(SimpleNamespace(quantizer=SimpleNamespace(
        num_planes=1, coding_model=parent, trained_num_planes=1)))

    seen: list[tuple[torch.Tensor, ...]] = []
    train_model = codec.quantizer.train_model

    def capture(*args: object, **kwargs: object) -> None:
        seen.append(codec.quantizer.encoder_history_values)
        train_model(*args, **kwargs)

    monkeypatch.setattr(codec.quantizer, "train_model", capture)
    codec.pre_encode_training_steps(target)
    packet: SamplePayload = decompress_data_list(codec._sample_payload)
    indices = packet.indices()
    assert len(seen) == 1 and torch.equal(seen[0][0], (reconstructed + 0.3)[indices])
    assert torch.equal(codec.quantizer.encoder_history_values[0], raw_history)
