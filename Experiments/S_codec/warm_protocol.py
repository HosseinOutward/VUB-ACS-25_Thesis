"""Checkpoint-parented warm protocol used by the S_codec comparison."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from FL_code.FL_core.codec import BaseRoundCodec
from FL_code.cancer_protocol.bin_coder import coded_rounds as _coded_rounds
from FL_code.cancer_protocol.cancer_protocol import WZCancerProtocol
from FL_code.cancer_protocol.round_codecs import (
    Oracle_RoundCodec,
    ServerSIPriorMixin,
    ServerSIPriorTrainingPlan,
    T_RoundCodec,
    _WZRoundCodec,
)
from FL_code.cancer_protocol.sampled_codec import SampledRoundCodec
from FL_code.cancer_protocol.wz_quantizer import WZcfgQuant
from Experiments.S_codec.encoder_history import RawEncoderHistory


class _CheckpointProtocol(WZCancerProtocol):
    """Warm-start each measured token from its same-client O or separately trained T checkpoint."""

    parents: dict[int, _WZRoundCodec]
    raw_history: RawEncoderHistory | None = None

    def quantizer_initial_states(
        self, codec: _WZRoundCodec, client_id: int, si_size: int
    ) -> tuple[Mapping[str, torch.Tensor], ...]:
        """Return a CPU copy of the client's compatible checkpoint model state."""
        assert codec.c_cfg.warm_training, f"{codec.round_name} checkpoint rounds require warm_training=True."
        expected_t = isinstance(codec, T_RoundCodec)
        parent = self.parents.get(client_id)
        expected_parent = T_RoundCodec if expected_t else Oracle_RoundCodec
        assert isinstance(parent, expected_parent), (
            f"Client {client_id} has the wrong checkpoint type for {codec.round_name}."
        )
        assert parent.history_access is codec.history_access, (
            f"Client {client_id} checkpoint history access does not match {codec.round_name}."
        )
        assert parent.quantizer.side_info_size == si_size, (
            f"Client {client_id} checkpoint SI width {parent.quantizer.side_info_size} does not match {si_size}."
        )
        state = parent.quantizer.coding_model.state_dict()
        encoder_weight = "encoder.input_layers.0.weight"
        if codec.c_cfg.encoder_history and state[encoder_weight].shape[1] == 1:
            state = dict(state)
            state[encoder_weight] = torch.nn.functional.pad(
                state[encoder_weight], (0, codec.c_cfg.encoder_history))
        # S adds its extra plane after this hook; preserving the fourth head is required for that build.
        if not isinstance(codec, SampledRoundCodec) and codec.c_cfg.num_planes < parent.c_cfg.num_planes:
            planes = codec.c_cfg.num_planes
            state = {
                name: value for name, value in state.items()
                if not any(
                    name.startswith(f"{head}.")
                    and int(name.split(".", maxsplit=2)[1]) >= planes
                    for head in ("binners", "reconstructors", "conditionalPriors")
                )
            }
        codec.warm_parent_slots = (client_id,)
        return ({name: value.detach().cpu().clone() for name, value in state.items()},)

    def create_round_codec(self, round_id: int, client_id: int) -> BaseRoundCodec:
        """Build a round and replace T's default cold prior plan with its saved parent prior."""
        round_codec_class, _, _ = self._get_curr_round_codec_name(round_id)
        trained_round = issubclass(round_codec_class, _WZRoundCodec)
        parent = self.parents.get(client_id)
        if trained_round:
            assert isinstance(parent, _WZRoundCodec), f"Client {client_id} has no warm checkpoint."
        codec = super().create_round_codec(round_id, client_id)
        if trained_round:
            assert isinstance(codec, _WZRoundCodec)
        if isinstance(codec, _WZRoundCodec) and codec.c_cfg.encoder_history:
            own_entries = self._recons_history.view(codec.history_access, client_id)[client_id]
            own_history = own_entries[-codec.c_cfg.encoder_history:]
            if isinstance(codec, T_RoundCodec):
                codec.quantizer.encoder_history_values = tuple(entry.value.materialize() for entry in own_history)
            else:
                assert self.raw_history is not None, (
                    f"{codec.round_name} requires a per-case raw encoder history store.")
                codec.quantizer.encoder_history_values = self.raw_history.latest(
                    client_id, codec.c_cfg.encoder_history)
                if trained_round and isinstance(codec, SampledRoundCodec):
                    codec.encoder_training_history_values = tuple(entry.value for entry in own_history)
        if trained_round and isinstance(codec, ServerSIPriorMixin):
            prior_model = getattr(parent, "_server_si_prior_model", None)
            assert isinstance(parent, T_RoundCodec) and prior_model is not None, (
                f"Client {client_id} T checkpoint has no trained server-SI prior."
            )
            prior_state = prior_model.state_dict()
            if codec.c_cfg.num_planes < parent.c_cfg.num_planes:
                planes = codec.c_cfg.num_planes
                prior_state = {
                    name: value for name, value in prior_state.items()
                    if not (name.startswith("conditionalPriors.")
                            and int(name.split(".", maxsplit=2)[1]) >= planes)
                }
            codec.set_server_si_prior_training(self._recons_history, client_id, ServerSIPriorTrainingPlan(
                initial_states=({name: value.detach().cpu().clone()
                                 for name, value in prior_state.items()},),
                parent_slots=(client_id,), attempts_per_parent=codec.c_cfg.warm_retrain_repeats,
            ))
        return codec

    def config_snapshot(self) -> dict[str, Any]:
        """Record the checkpoint lineage policy and effective warm candidate budget."""
        snapshot = super().config_snapshot()
        snapshot["checkpoint_warm_policy"] = {
            "parent": "same_client_O_for_O_and_S_separate_T_checkpoint_for_T",
            "round10": "fine_tune_own_previous_checkpoint",
            "server_si_prior": "same_client_T_checkpoint_full_server_history",
            "warm_train_epochs": WZcfgQuant(
                bins_per_plane=1, num_planes=1,
            ).warm_retraining_config().train_epochs,
            "warm_candidates": WZcfgQuant(bins_per_plane=1, num_planes=1).warm_retrain_repeats,
        }
        return snapshot


__all__ = ["_CheckpointProtocol"]
