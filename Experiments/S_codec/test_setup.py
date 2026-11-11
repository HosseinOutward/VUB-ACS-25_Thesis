"""Check persistence and causal bootstrap replay without expensive fitting."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch

from Experiments.S_codec.checkpoints import load_codec, save_codec
from Experiments.S_codec.config import SetupPlan, load_run_plan
from FL_code.FL_core.codec import Access, CompressionRecord
from FL_code.FL_core.explicit_cache import CacheEntry, TorchCodec, content_hash
from FL_code.cancer_protocol.history import HistoryVector
from FL_code.cancer_protocol.prior_code import PriorCalculator
from FL_code.cancer_protocol.round_codecs import Oracle_RoundCodec, T_RoundCodec
from FL_code.cancer_protocol.wz_quantizer import DedupedWZQuantizerCancer


def test_codec_checkpoint_preserves_frozen_symbols_and_priors(tmp_path: Path) -> None:
    """An inference checkpoint preserves both prior states and reproduces decoded values."""
    slices = (slice(0, 64),)
    codec = Oracle_RoundCodec({"bins_per_plane": 2, "num_planes": 2, "sd_slices": slices,
                              "hidden_dim": 8, "layers": 1, "mixed_precision": False}, "O|bins_per_plane=2|num_planes=2")
    si = [HistoryVector(torch.randn(64)) for _ in range(2)]
    codec.build_quantizer(None, si)
    codec.quantizer.side_info_list_used = si
    codec.quantizer.vector_size = 64
    codec.quantizer.quantizer_prior_stage_rates = (0.7, 0.6)
    codec._quantizer_prior_model = codec.quantizer.coding_model.copy_for_prior_retraining()
    with torch.no_grad():
        next(codec.quantizer.coding_model.parameters()).add_(0.1)
    save_codec(codec, tmp_path / "client.pt")
    restored = load_codec(tmp_path / "client.pt", slices)
    assert content_hash(restored.quantizer.coding_model.state_dict()) == content_hash(codec.quantizer.coding_model.state_dict())
    assert content_hash(restored._quantizer_prior_model.state_dict()) == content_hash(codec._quantizer_prior_model.state_dict())
    restored.refresh_side_information(si)
    codec.round_name_full = "F"
    target = torch.randn(64)
    with (patch.object(DedupedWZQuantizerCancer, "train_model", side_effect=AssertionError("unexpected fit")),
          patch.object(PriorCalculator, "fit_prior_model", side_effect=AssertionError("unexpected prior fit"))):
        first = codec.create_r_record(5, 0)
        second = restored.create_r_record(5, 0)
        encoded = codec.encode(target, first)
        reencoded = restored.encode(target, second)
        assert torch.equal(codec.decode(encoded, first), restored.decode(reencoded, second))
    assert first.quantizer_prior_stage_rates == second.quantizer_prior_stage_rates
    assert first.server_si_prior_rate == second.server_si_prior_rate


def test_load_replays_all_clients_with_current_decoded_history(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Bootstrap uses all thirty frozen codecs and exposes preceding decoded rounds only."""
    from Experiments.S_codec import load
    from Experiments.S_codec.encoder_history import RawEncoderHistory

    plan = SetupPlan(name="test", output_root=tmp_path, fl_config=tmp_path / "fl.json", dataset_revision="test", trace_device="cpu", fit_device="cpu")
    trace_identity = {"test": "raw-trajectory"}
    checkpoint = CacheEntry(tmp_path / "server", trace_identity, TorchCodec())
    checkpoint.save({"round": 5, "initial_history": tuple(tuple(torch.tensor([float(round_id)]) for _ in range(30)) for round_id in range(5))})
    (tmp_path / "manifest.json").write_text(json.dumps({"version": 1, "num_clients": 30, "plan": plan.model_dump(mode="json"),
        "trace": trace_identity, "server_checkpoint": str(checkpoint.path.relative_to(tmp_path)),
        "client_checkpoints": [f"client{client}.pt" for client in range(30)]}))
    calls: list[tuple[int, int]] = []

    class FakeTrace:
        """A reference trace whose raw updates are distinct from reconstructed updates."""

        cfg: Any = None

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def identity(self) -> dict[str, str]:
            return trace_identity

        def stream(self, first: int, last: int, checkpoint: Any) -> Any:
            for round_id in range(first, last + 1):
                yield round_id, tuple(torch.tensor([round_id + client * 100.0]) for client in range(30))

    class FakeCodec:
        """A frozen codec checking the ledger supplied by protocol reuse."""

        history_access: Access = Access.SERVER_ONLY

        def __init__(self) -> None:
            self.quantizer = SimpleNamespace(vector_size=1, side_info_list_used=[], quantizer_prior_stage_rates=(1.0,), no_side_info=False, side_info_size=150)

        def refresh_side_information(self, si: Any) -> None:
            self.quantizer.side_info_list_used = si

        def create_r_record(self, round_id: int, client_id: int) -> CompressionRecord:
            calls.append((round_id, client_id))
            own = self.quantizer.side_info_list_used[client_id * 5:(client_id + 1) * 5]
            assert own[-1].materialize().item() == (
                4.0 if round_id == 5 else round_id - 1 + 100.0 + client_id * 100.0
            )
            return CompressionRecord(round_id, client_id, "F")

        def pre_encode_training_steps(self, delta: torch.Tensor) -> None:
            pass

        def encode(self, delta: torch.Tensor, record: CompressionRecord) -> torch.Tensor:
            return delta

        def decode(self, payload: torch.Tensor, record: CompressionRecord) -> torch.Tensor:
            return payload + 100.0

        def release_round_resources(self) -> None:
            self.quantizer.side_info_list_used.clear()

    monkeypatch.setattr(load, "Trace", FakeTrace)
    monkeypatch.setattr(load, "load_fl_config", lambda path: None)
    monkeypatch.setattr(load, "initialize_model", lambda cfg, device: None)
    monkeypatch.setattr(load, "StateDictManager", lambda model: SimpleNamespace(get_slices=lambda: (slice(0, 1),)))
    monkeypatch.setattr(load, "load_codec", lambda path, slices: FakeCodec())
    monkeypatch.setattr(load, "decode_frozen_o", lambda codec, delta: codec.decode(codec.encode(delta, CompressionRecord(0, 0, "F")), CompressionRecord(0, 0, "F")))
    raw_history = RawEncoderHistory(tmp_path, capacity=5, vector_size=1, client_ids=(0, 1))
    loaded = load.load_setup(tmp_path, "cpu", raw_history=raw_history)
    assert calls == [(round_id, client) for round_id in range(5, 10) for client in range(30)]
    assert loaded.checkpoint.load()["round"] == 5
    assert "initial_history" not in loaded.checkpoint.load()
    for client in range(30):
        entries = loaded.protocol._recons_history.view(Access.TEMPORAL_TOO, client)[client]
        assert [entry.round_id for entry in entries] == list(range(5, 10))
        assert [entry.value.materialize().item() for entry in entries] == [
            round_id + client * 100.0 + 100.0 for round_id in range(5, 10)
        ]
    for client in (0, 1):
        assert [value.item() for value in loaded.raw_history.latest(client, 5)] == [
            round_id + client * 100.0 for round_id in range(5, 10)
        ]
    assert loaded.raw_history.client_ids == frozenset((0, 1))


def test_baseline_plan_has_four_seeds_and_thirty_client_population() -> None:
    """The supplied measured subset keeps the fixed thirty-client setup separate from codec seeds."""
    plan = load_run_plan(Path(__file__).with_name("plans") / "o_warm_svhn_20261019.json")
    assert plan.seeds == (43, 44, 45, 46) and plan.client_ids == tuple(range(10))
    assert len(plan.cases) == 4 and set(plan.codecs) == {"O"}


def test_runner_trains_only_selected_clients_and_keeps_raw_trace_independent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every client advances decoded history, while only the selected ten use the trained token."""
    from Experiments.S_codec import run
    from FL_code.FL_core.codec import create_protocol

    plan = load_run_plan(Path(__file__).with_name("plans") / "o_warm_svhn_20261019.json").model_copy(update={"output_root": tmp_path})
    protocol = create_protocol("wz_cancer", (slice(0, 4),))
    class FakeFrozenCodec:
        """Minimal protocol-compatible O codec for unmeasured replay routing."""

        history_access = Access.SERVER_ONLY
        round_name_full = "F"
        refit_priors_on_frozen = False
        c_cfg = SimpleNamespace(encoder_history=0)

        def __init__(self) -> None:
            self.quantizer = SimpleNamespace(vector_size=4, side_info_list_used=[],
                quantizer_prior_stage_rates=(1.0,), no_side_info=True, side_info_size=0)
            self._send_quantizer_state = False

        def refresh_side_information(self, side_information: Any) -> None:
            self.quantizer.side_info_list_used = list(side_information)

        def create_r_record(self, round_id: int, client_id: int) -> CompressionRecord:
            return CompressionRecord(round_id, client_id, "F")

        def pre_encode_training_steps(self, delta: torch.Tensor) -> None:
            pass

        def release_round_resources(self) -> None:
            pass

    protocol.last_trained_codec = {client: FakeFrozenCodec() for client in range(30)}
    seen: list[tuple[int, int, str]] = []

    class FakeTrace:
        """Uncompressed targets whose contents must survive simulated reconstruction."""

        cfg: Any = SimpleNamespace(num_clients=30)

        def stream(self, first: int, last: int, checkpoint: Any) -> Any:
            for round_id in range(first, last + 1):
                deltas = tuple(torch.full((4,), float(round_id * 30 + client)) for client in range(30))
                yield round_id, deltas
                assert all(torch.equal(delta, torch.full((4,), float(round_id * 30 + client))) for client, delta in enumerate(deltas))

    def simulate(protocol: Any, delta: torch.Tensor, client: int, round_id: int, manager: Any, save_dir: Path, *args: Any) -> torch.Tensor:
        token = protocol._get_curr_round_codec_name(round_id)[2]
        seen.append((round_id, client, token))
        record = CompressionRecord(round_id, client, token)
        reconstruction = delta + 10000
        protocol._recons_history.commit(reconstruction, record, Access.SERVER_ONLY)
        record.append_record_to_csv(save_dir)
        return reconstruction

    monkeypatch.setattr(run, "simulate_compression", simulate)
    monkeypatch.setattr(run, "decode_frozen_o", lambda codec, delta: delta + 10000)
    setup = SimpleNamespace(trace=FakeTrace(), protocol=protocol, checkpoint=None,
                            manager=SimpleNamespace(get_slices=lambda: (slice(0, 4),)),
                            parents=protocol.last_trained_codec, raw_history=None)
    identity = run._experiment_identity(plan, {"test": "raw-trajectory"}, {})
    run._run_case(plan, "O", 43, identity, setup)
    assert len(seen) == 100
    assert [(round_id, client) for round_id, client, token in seen if token != "F"] == [(10, client) for client in range(10)]
    measured = tmp_path / "cases/O/seed43/compression_records.csv"
    assert len(measured.read_text().splitlines()) == 101
    assert len((measured.parent / "unmeasured/compression_records.csv").read_text().splitlines()) == 201
    for client, entries in protocol._recons_history.view(Access.SERVER_ONLY, 0).items():
        assert [entry.round_id for entry in entries] == list(range(15, 20))
        assert entries[-1].value.materialize()[0].item() == 10570 + client


def test_t_checkpoint_preserves_native_and_full_si_prior_architectures(tmp_path: Path) -> None:
    """T's full-server prior must retain its own SI width when the temporal model is restored."""
    from FL_code.cancer_protocol.prior_code import _new_prior_model

    codec = T_RoundCodec({"bins_per_plane": 2, "num_planes": 3, "hidden_dim": 4, "layers": 1,
                          "sd_slices": (slice(0, 4),)}, "T|bins_per_plane=2|num_planes=3")
    codec.build_quantizer(None, [HistoryVector(torch.arange(4).float()) for _ in range(5)])
    codec.quantizer.vector_size = 4
    codec.quantizer.quantizer_prior_stage_rates = (.1, .2, .3)
    codec._quantizer_prior_model = codec.quantizer.coding_model.copy_for_prior_retraining()
    codec._server_si_prior_model = _new_prior_model(codec.c_cfg, 150)
    save_codec(codec, tmp_path / "T.pt")
    restored = load_codec(tmp_path / "T.pt", (slice(0, 4),))
    assert restored.quantizer.side_info_size == 5
    assert restored._server_si_prior_model.conditionalRNN.input_dim == 152
    assert content_hash(restored._server_si_prior_model.state_dict()) == content_hash(codec._server_si_prior_model.state_dict())
