"""Checkpoint-parented warm protocol used by the S_codec comparison."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from FL_code.FL_core.codec import BaseRoundCodec
from FL_code.cancer_protocol.bin_coder import coded_rounds as _coded_rounds
from FL_code.cancer_protocol.cancer_protocol import WZCancerProtocol
from FL_code.cancer_protocol.brent_wz_models import EncoderDecoderLayeredRNN
from FL_code.cancer_protocol.round_codecs import (
    Oracle_RoundCodec,
    ServerSIPriorMixin,
    ServerSIPriorTrainingPlan,
    T_RoundCodec,
    _WZRoundCodec,
)
from FL_code.cancer_protocol.sampled_codec import SampledRoundCodec
from FL_code.cancer_protocol.wz_quantizer import WZcfgQuant, new_rnn_model
from Experiments.S_codec.encoder_history import RawEncoderHistory


def _indexed_plane(name: str) -> tuple[str, int] | None:
    """Identify per-plane state keys so only deliberately trimmed heads may be absent."""
    parts = name.split(".")
    if len(parts) >= 3 and parts[-2].isdecimal() and parts[-3] in (
        "binners", "reconstructors", "conditionalPriors",
    ):
        return parts[-3], int(parts[-2])
    return None


def _widen_model_state(
    source: EncoderDecoderLayeredRNN, target: EncoderDecoderLayeredRNN,
) -> dict[str, torch.Tensor]:
    """Copy a narrower checkpoint into a fresh wider model while preserving its function."""
    for attribute in ("shared_encoder", "shared_decoder", "shared_priors", "marginal", "bins_per_plane"):
        if getattr(source, attribute) != getattr(target, attribute):
            raise ValueError(f"Warm width transfer cannot change model {attribute}.")
    source_hidden = source.conditionalRNN.input_layers[0].weight.shape[0]
    target_hidden = target.conditionalRNN.input_layers[0].weight.shape[0]
    if source_hidden >= target_hidden:
        raise ValueError(f"Warm width transfer requires growth, got {source_hidden} -> {target_hidden}.")
    if source.num_planes < target.num_planes:
        raise ValueError(f"Warm width transfer cannot add coding planes ({source.num_planes} -> {target.num_planes}).")
    for name in ("encoder", "decoder", "conditionalRNN"):
        source_rnn, target_rnn = getattr(source, name), getattr(target, name)
        if (source_rnn is None) != (target_rnn is None):
            raise ValueError(f"Warm width transfer cannot change the {name} architecture.")
        if source_rnn is None:
            continue
        if (len(source_rnn.input_layers) != len(target_rnn.input_layers)
                or len(source_rnn.transition_layers) != len(target_rnn.transition_layers)):
            raise ValueError(f"Warm width transfer cannot change {name} layer count.")
        source_input = source_rnn.input_layers[0].in_features
        target_input = target_rnn.input_layers[0].in_features
        if target_input < source_input or (name != "encoder" and target_input != source_input):
            raise ValueError(f"Warm width transfer cannot change {name} input width {source_input} -> {target_input}.")

    source_state, widened = source.state_dict(), target.state_dict()
    for name, value in source_state.items():
        if name in widened:
            continue
        head = _indexed_plane(name)
        if head is None or head[1] < target.num_planes:
            raise ValueError(f"Warm width transfer target is missing source state {name}.")
    for name, fresh in widened.items():
        source_value = source_state.get(name)
        if source_value is None:
            head = _indexed_plane(name)
            if head is None or head[1] < source.num_planes:
                raise ValueError(f"Warm width transfer source is missing target state {name}.")
            continue
        source_value = source_value.to(device=fresh.device, dtype=fresh.dtype)
        if source_value.shape == fresh.shape:
            widened[name] = source_value.detach().clone()
        elif name.endswith(".weight") and source_value.ndim == fresh.ndim == 2 and all(
            old <= new for old, new in zip(source_value.shape, fresh.shape, strict=True)
        ):
            copied = fresh.clone()
            copied[:source_value.shape[0], :source_value.shape[1]] = source_value
            copied[:source_value.shape[0], source_value.shape[1]:] = 0
            widened[name] = copied
        elif name.endswith(".bias") and source_value.ndim == fresh.ndim == 1 and len(source_value) <= len(fresh):
            copied = fresh.clone()
            copied[:len(source_value)] = source_value
            widened[name] = copied
        else:
            raise ValueError(f"Warm width transfer has unsupported shape change for {name}: "
                             f"{tuple(source_value.shape)} -> {tuple(fresh.shape)}.")
    return widened


def _fresh_quantizer_model(codec: _WZRoundCodec, si_size: int) -> EncoderDecoderLayeredRNN:
    """Create the exact target quantizer architecture without advancing the protocol RNG."""
    config = codec.c_cfg
    extra = codec.sampling.sample_extra_planes if isinstance(codec, SampledRoundCodec) else 0
    config = config.model_copy(update={"num_planes": config.num_planes + extra})
    kwargs: dict[str, Any] = {}
    if isinstance(codec, SampledRoundCodec) and codec.sampling.sample_refiner:
        kwargs = dict(
            refinement_planes=extra,
            residual_anchor=codec.sampling.sample_refiner_residual_anchor,
        )
    with torch.random.fork_rng(devices=[]):
        return codec.quantizer_class(
            c_cfg=config, si_size=si_size, side_info_columns_cache=codec._side_info_columns_cache, **kwargs,
        ).coding_model


def _fresh_server_prior_model(codec: _WZRoundCodec, si_size: int) -> EncoderDecoderLayeredRNN:
    """Create T's target full-SI prior architecture without advancing the protocol RNG."""
    config = codec.c_cfg.model_copy(update={"marginal_loss": False})
    with torch.random.fork_rng(devices=[]):
        return new_rnn_model(
            config.num_planes, config.bins_per_plane, si_size, False,
            config.hidden_dim, config.layers, config.shared_heads,
            numerical_policy=config.numerical_policy,
        ).copy_for_prior_retraining()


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
        parent_config = parent.c_cfg
        if (parent_config.layers != codec.c_cfg.layers
                or parent_config.bins_per_plane != codec.c_cfg.bins_per_plane
                or parent_config.shared_heads != codec.c_cfg.shared_heads
                or parent_config.marginal_loss != codec.c_cfg.marginal_loss):
            raise ValueError("Warm width transfer requires matching layers, bin count, head sharing, and prior mode.")
        source_hidden = parent.quantizer.coding_model.conditionalRNN.input_layers[0].weight.shape[0]
        if source_hidden > codec.c_cfg.hidden_dim:
            raise ValueError(f"Warm checkpoint width {source_hidden} exceeds target width {codec.c_cfg.hidden_dim}.")
        if source_hidden < codec.c_cfg.hidden_dim:
            target_model = _fresh_quantizer_model(codec, si_size)
            state = _widen_model_state(parent.quantizer.coding_model, target_model)
        elif codec.c_cfg.encoder_history and state[encoder_weight].shape[1] == 1:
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
            source_hidden = prior_model.conditionalRNN.input_layers[0].weight.shape[0]
            if source_hidden > codec.c_cfg.hidden_dim:
                raise ValueError(
                    f"T server-prior width {source_hidden} exceeds target width {codec.c_cfg.hidden_dim}.")
            if source_hidden < codec.c_cfg.hidden_dim:
                prior_si_size = prior_model.conditionalRNN.input_layers[0].in_features - codec.c_cfg.bins_per_plane
                target_prior = _fresh_server_prior_model(codec, prior_si_size)
                prior_state = _widen_model_state(prior_model, target_prior)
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
            "width_transfer": "widen_only_when_target_hidden_dim_exceeds_parent",
            "warm_train_epochs": WZcfgQuant(
                bins_per_plane=1, num_planes=1,
            ).warm_retraining_config().train_epochs,
            "warm_candidates": WZcfgQuant(bins_per_plane=1, num_planes=1).warm_retrain_repeats,
        }
        return snapshot


__all__ = ["_CheckpointProtocol"]
