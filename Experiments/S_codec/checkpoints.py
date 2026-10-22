"""Compact trained O/T checkpoints, including both native and comparison priors."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from FL_code.FL_core.codec import create_protocol
from FL_code.FL_core.explicit_cache import atomic_output
from FL_code.cancer_protocol.prior_code import _new_prior_model
from FL_code.cancer_protocol.round_codecs import Oracle_RoundCodec, T_RoundCodec, _WZRoundCodec


_FORMAT_VERSION = 1


def _cpu_state_dict(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Copy a model state to CPU so a compact checkpoint does not retain accelerator tensors."""
    return {name: value.detach().cpu().clone() for name, value in state.items()}


def save_codec(codec: _WZRoundCodec, path: Path) -> None:
    """Atomically save deployed quantizer weights, preserved joint prior, and fitted priors."""
    assert isinstance(codec, (Oracle_RoundCodec, T_RoundCodec)), f"Checkpoint requires O or T, got {type(codec).__name__}."
    assert hasattr(codec, "quantizer"), "Cannot checkpoint a codec before its quantizer is initialized."
    assert codec.quantizer.vector_size is not None, "Cannot checkpoint a codec before vector_size is known."
    assert codec.quantizer.quantizer_prior_stage_rates is not None, (
        "Cannot checkpoint a codec before quantizer prior rates are available."
    )
    prior_model = codec._quantizer_prior_model
    assert prior_model is not None, "Cannot checkpoint a codec without its pre-finetuning prior model."

    deployed_model = codec.quantizer.coding_model
    payload: dict[str, Any] = {
        "format_version": _FORMAT_VERSION,
        "round_name_full": codec.round_name_full,
        "round_codec_class": f"{type(codec).__module__}.{type(codec).__qualname__}",
        "c_cfg": codec.c_cfg.model_dump(mode="json", exclude={"norm_slices"}),
        "side_info_size": codec.quantizer.side_info_size,
        "vector_size": codec.quantizer.vector_size,
        "quantizer_prior_stage_rates": tuple(codec.quantizer.quantizer_prior_stage_rates),
        "coding_model_state": _cpu_state_dict(deployed_model.state_dict()),
        "quantizer_prior_model_state": _cpu_state_dict(prior_model.state_dict()),
        "training_provenance": codec.quantizer.training_provenance,
        "model_provenance": {
            "coding_model": deployed_model.training_provenance,
            "quantizer_prior_model": prior_model.training_provenance,
        },
    }
    if isinstance(codec, T_RoundCodec):
        server_prior = codec._server_si_prior_model
        assert server_prior is not None, f"T checkpoint lacks its fitted server prior: {path}."
        payload["server_si_prior"] = {
            "state": _cpu_state_dict(server_prior.state_dict()),
            "si_size": server_prior.conditionalRNN.input_dim - codec.c_cfg.bins_per_plane,
            "provenance": server_prior.training_provenance,
        }
    with atomic_output(path) as temporary:
        torch.save(payload, temporary)


def _fresh_codec(payload: dict[str, Any], sd_slices: Sequence[slice]) -> _WZRoundCodec:
    """Instantiate the saved round class through the validated WZ Cancer protocol factory."""
    token = payload["round_name_full"]
    assert isinstance(token, str) and token != "F", f"Saved trained codec has invalid token {token!r}."
    protocol = create_protocol("wz_cancer", sd_slices)
    protocol.set_schedule(0, (token, "F"))
    round_codec_class, parsed, _ = protocol._get_curr_round_codec_name(0)
    assert issubclass(round_codec_class, _WZRoundCodec), (
        f"Saved token {token!r} resolved to {round_codec_class.__name__}, not a WZ codec."
    )
    options = dict(parsed.options or {})
    options.update(payload["c_cfg"])
    options["sd_slices"] = sd_slices
    codec = round_codec_class(options, token)
    assert isinstance(codec, _WZRoundCodec)
    assert f"{round_codec_class.__module__}.{round_codec_class.__qualname__}" == payload["round_codec_class"], (
        f"Saved codec class {payload['round_codec_class']!r} does not match token {token!r}."
    )
    return codec


def load_codec(path: Path, sd_slices: Sequence[slice]) -> _WZRoundCodec:
    """Load a deployed codec without fitting and return it ready for frozen-round reuse."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    assert isinstance(payload, dict), f"Codec checkpoint {path} does not contain a mapping payload."
    assert payload.get("format_version") == _FORMAT_VERSION, (
        f"Codec checkpoint {path} has unsupported format {payload.get('format_version')!r}."
    )
    codec = _fresh_codec(payload, sd_slices)
    quantizer = codec.quantizer_class(
        c_cfg=codec.c_cfg,
        si_size=payload["side_info_size"],
        side_info_columns_cache=codec._side_info_columns_cache,
    )
    quantizer.coding_model.load_state_dict(payload["coding_model_state"])
    quantizer.vector_size = payload["vector_size"]
    quantizer.quantizer_prior_stage_rates = tuple(payload["quantizer_prior_stage_rates"])
    quantizer.training_provenance = payload["training_provenance"]
    quantizer.side_info_list_used = []
    codec.quantizer = quantizer

    codec._quantizer_prior_model = quantizer.coding_model.copy_for_prior_retraining()
    codec._quantizer_prior_model.load_state_dict(payload["quantizer_prior_model_state"])
    model_provenance = payload["model_provenance"]
    quantizer.coding_model.training_provenance = model_provenance["coding_model"]
    codec._quantizer_prior_model.training_provenance = model_provenance["quantizer_prior_model"]
    if isinstance(codec, T_RoundCodec):
        server_prior = payload["server_si_prior"]
        codec._server_si_prior_model = _new_prior_model(codec.c_cfg, server_prior["si_size"])
        codec._server_si_prior_model.load_state_dict(server_prior["state"])
        codec._server_si_prior_model.training_provenance = server_prior["provenance"]
        codec._server_si_prior_side_information = []

    codec._send_quantizer_state = False
    codec.round_name_full = "F"
    codec._original_delta_vec = None
    codec.joint_quantizer_state = None
    codec.warm_parent_slots = ()
    codec.si = []
    return codec
