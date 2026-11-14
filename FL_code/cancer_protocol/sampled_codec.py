"""Sampled current-target WZ rounds; schedules and weight transmission remain protocol-owned."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from pydantic import BaseModel, ConfigDict, Field, model_validator

from FL_code.FL_core.codec import Access, record_reconstruction_metrics
from FL_code.FL_core.numerical_policy import NumericalPolicy
from FL_code.FL_core.utils import compress_data_list, decompress_data_list
from FL_code.cancer_protocol.bin_coder.rans_coder import HEADER, ConditionalPrior, RansConfig, decode, encode
from FL_code.cancer_protocol.bin_coder.rans_mixin import RansRoundMixin
from FL_code.cancer_protocol.history import HistoryVector
from FL_code.cancer_protocol.prior_code import INFERENCE_BATCH, PriorCalculator
from FL_code.cancer_protocol.round_codecs import CancerRecord, Oracle_RoundCodec, PriorEvaluation, _WZRoundCodec, compressed_size
from FL_code.cancer_protocol.brent_wz_models import CustomRNN, EncoderDecoderLayeredRNN
from FL_code.cancer_protocol.wz_quantizer import DedupedWZQuantizerCancer, PreprocessMetadata, WZcfgQuant, SideInfoMatrix, _SideInfoRows, _sample_mean, select_si_rows


class RefinedEncoderDecoderLayeredRNN(EncoderDecoderLayeredRNN):
    """An ordinary WZ prefix followed by an independent, prefix-conditioned sample refiner.

    The worker encodes the raw value and the first phase's symbols; the decoder and
    refiner prior condition on those already transmitted symbols. Sampling callers
    enable ``use_refiner`` to append stages, while ordinary callers retain the prefix.
    """

    def __init__(
        self, input_dim: int, side_info_size: int, bins_per_plane: int, num_planes: int,
        layers: int, hidden_dim: int, shared_encoder: bool = False, shared_decoder: bool = False,
        shared_priors: bool = False, marginal: bool = False,
        output_activation: Callable[[torch.Tensor], torch.Tensor] | None = None,
        encoder_input_dim: int | None = None, numerical_policy: NumericalPolicy | None = None,
        *, refinement_planes: int, use_refiner: bool = False, residual_anchor: bool = False,
    ) -> None:
        assert num_planes > 0 and refinement_planes > 0, "Both coding phases require at least one plane."
        super().__init__(
            input_dim, side_info_size, bins_per_plane, num_planes, layers, hidden_dim,
            shared_encoder, shared_decoder, shared_priors, marginal,
            None if residual_anchor else output_activation, encoder_input_dim, numerical_policy,
        )
        self.residual_anchor: bool = residual_anchor
        self._requested_output_activation: Callable[[torch.Tensor], torch.Tensor] | None = output_activation
        self.base_num_planes: int = num_planes
        self.refinement_planes: int = refinement_planes
        self.frozen_prefix: bool = False
        context_width = num_planes * bins_per_plane
        self.refiner: EncoderDecoderLayeredRNN = EncoderDecoderLayeredRNN(
            input_dim=input_dim, side_info_size=side_info_size + context_width,
            bins_per_plane=bins_per_plane, num_planes=refinement_planes,
            layers=layers, hidden_dim=hidden_dim,
            shared_encoder=shared_encoder, shared_decoder=shared_decoder, shared_priors=shared_priors,
            marginal=False, output_activation=None if residual_anchor else output_activation,
            encoder_input_dim=(input_dim if encoder_input_dim is None else encoder_input_dim) + context_width,
            numerical_policy=self.numerical_policy,
        )
        if marginal:
            # A marginal first phase still supplies legitimate decoded context to the refiner prior.
            self.refiner.conditionalRNN = CustomRNN(context_width + bins_per_plane, hidden_dim, layers)
        self.use_refiner = use_refiner
        if residual_anchor:
            heads = (self.refiner.reconstructor,) if self.refiner.shared_decoder else self.refiner.reconstructors
            for head in heads:
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)

    @property
    def use_refiner(self) -> bool:
        """Whether the active stage count includes any secondary-network planes."""
        return self.num_planes > self.base_num_planes

    @use_refiner.setter
    def use_refiner(self, enabled: bool) -> None:
        """Select the full two-phase model or its ordinary prefix without discarding weights."""
        self.num_planes = self.base_num_planes + (self.refinement_planes if enabled else 0)

    @contextmanager
    def _ordinary_planes(self) -> Iterator[None]:
        """Run inherited operations at the ordinary phase's active stage count."""
        active_planes = self.num_planes
        training = self.training
        assert 0 < active_planes <= self.base_num_planes + self.refinement_planes, (
            "num_planes exceeds the retained two-phase coding model capacity."
        )
        self.num_planes = min(active_planes, self.base_num_planes)
        if self.frozen_prefix:
            self.training = False
        try:
            yield
        finally:
            self.num_planes = active_planes
            self.training = training

    def encode(
        self, x: torch.Tensor, tau: float = 1.0, force_softmax: bool = False,
        deterministic_encoder: bool = False,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Encode the ordinary prefix, then optionally encode raw values with prefix-symbol context."""
        with self._ordinary_planes():
            bins, codes = (super().encode(x, tau, force_softmax, deterministic_encoder=True)
                           if deterministic_encoder else super().encode(x, tau, force_softmax))
        if not self.use_refiner:
            return bins, codes
        context = codes
        if not self.training or self.hard_decoder_inputs:
            hard = [F.one_hot(symbols, self.bins_per_plane).to(code.dtype)
                    for symbols, code in zip(bins, codes, strict=True)]
            context = ([code + (symbols - code).detach() for code, symbols in zip(codes, hard, strict=True)]
                       if self.training else hard)
        self.refiner.num_planes = self.num_planes - self.base_num_planes
        refiner_input = torch.cat([x, *context], dim=-1)
        extra_bins, extra_codes = (
            self.refiner.encode(refiner_input, tau, force_softmax, deterministic_encoder=True)
            if deterministic_encoder else self.refiner.encode(refiner_input, tau, force_softmax)
        )
        return bins + extra_bins, codes + extra_codes

    def decode(self, codes: Sequence[torch.Tensor], y: torch.Tensor | None) -> list[torch.Tensor]:
        """Append full-value refiner reconstructions using decoded prefix symbols and decoder SI."""
        with self._ordinary_planes():
            reconstructed = super().decode(codes[:self.num_planes], y)
        if self.residual_anchor:
            if not self.use_refiner:
                return ([self._requested_output_activation(value) for value in reconstructed]
                        if self._requested_output_activation is not None else reconstructed)
            assert y is not None, "The residual refiner decoder requires its formatted side-information tensor."
            self.refiner.num_planes = self.num_planes - self.base_num_planes
            residuals = self.refiner.decode(
                codes[self.base_num_planes:], torch.cat([y, *codes[:self.base_num_planes]], dim=-1))
            anchor = reconstructed[-1]
            reconstructed = reconstructed + [anchor + residual for residual in residuals]
            if self._requested_output_activation is not None:
                reconstructed = [self._requested_output_activation(value) for value in reconstructed]
            return reconstructed
        if not self.use_refiner:
            return reconstructed
        assert y is not None, "The refiner decoder requires its formatted side-information tensor."
        self.refiner.num_planes = self.num_planes - self.base_num_planes
        return reconstructed + self.refiner.decode(
            codes[self.base_num_planes:], torch.cat([y, *codes[:self.base_num_planes]], dim=-1))

    def get_priors(
        self, codes: Sequence[torch.Tensor], y: torch.Tensor | None = None,
        tau: float = 1.0, force_softmax: bool = False,
    ) -> list[torch.Tensor]:
        """Condition secondary symbol probabilities on the entire decoded prefix and earlier extra symbols."""
        with self._ordinary_planes():
            priors = super().get_priors(codes[:self.num_planes], y, tau, force_softmax)
        if not self.use_refiner:
            return priors
        context = torch.cat([code.detach() for code in codes[:self.base_num_planes]], dim=-1)
        if not self.marginal:
            assert y is not None, "The refiner conditional prior requires decoder side information."
            context = torch.cat([y, context], dim=-1)
        self.refiner.num_planes = self.num_planes - self.base_num_planes
        return priors + self.refiner.get_priors(codes[self.base_num_planes:], context, tau, force_softmax)

    def encoder_state_dict(self) -> dict[str, torch.Tensor]:
        """Return parameters for the active encoder phases, retaining ordinary prefix wire costs."""
        state = super().encoder_state_dict()
        if self.use_refiner:
            state.update({f"refiner.{key}": value for key, value in self.refiner.encoder_state_dict().items()})
        return state

    def decoder_state_dict(self, include_prior: bool = False) -> dict[str, torch.Tensor]:
        """Return parameters for the active decoder phases and, when requested, both priors."""
        state = super().decoder_state_dict(include_prior)
        if self.use_refiner:
            state.update({f"refiner.{key}": value
                          for key, value in self.refiner.decoder_state_dict(include_prior).items()})
        return state

    def copy_for_prior_retraining(self) -> RefinedEncoderDecoderLayeredRNN:
        """Keep both independent priors while removing both phases' encoding and reconstruction networks."""
        prior_model = super().copy_for_prior_retraining()
        prior_model.refiner = self.refiner.copy_for_prior_retraining()
        return prior_model

    def prior_parameters(self) -> Iterator[nn.Parameter]:
        """Yield both phases' prior parameters when sample refinement is active."""
        yield from super().prior_parameters()
        if self.use_refiner:
            yield from self.refiner.prior_parameters()


class SampleTrainingConfig(BaseModel):
    """Sample-fit settings shared by SO raw labels and S decoded labels; the configuration is produced by the plan and consumed by the sample fitter."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    sample_size: int = Field(default=3_600_000, ge=1, strict=True)
    sample_fit_epochs: int | None = Field(default=28, ge=1, strict=True)
    sample_fit_lr: float | None = Field(default=0.0006807383623518464, gt=0)
    sample_fit_tau: float | None = Field(default=0.30, gt=0)
    sample_fit_batch_size: int | None = Field(default=7_500, ge=1, strict=True)
    sample_train_encoder: bool = True
    sample_train_prior: bool = True
    sample_train_backbones: bool = True
    sample_hard_inputs: bool = False


class SamplingConfig(SampleTrainingConfig):
    """S/SR acquisition and fit settings extending the shared sample configuration; the plan produces these values and the sampled codecs consume them."""

    sample_extra_planes: int = Field(default=1, ge=0, strict=True)
    sample_refiner: bool = False
    sample_refiner_residual_anchor: bool = False
    sample_acquisition_distortion: Literal["mse", "mae", "raw_mae"] = "mse"
    sample_fit_mode: Literal["reencode_teacher", "received_prefix_bins"] = "reencode_teacher"
    sample_final_distortion: Literal["mse", "mae", "raw_mae"] = "mse"
    sample_coordinate_seed: int | None = Field(default=None, ge=0, lt=2**31, strict=True)
    sample_rans_lanes: int = Field(default=16, ge=1, le=2**20, strict=True)
    sample_training: Literal["all", "prefix"] = "all"
    sample_format: Literal["lwzq", "fp16"] = "lwzq"
    sample_noise_multiplier: float = Field(default=0.0, ge=0)

    @model_validator(mode="after")
    def residual_anchor_requires_refiner(self) -> SamplingConfig:
        """Validate residual anchoring and the fixed received-prefix training contract."""
        if self.sample_refiner_residual_anchor and not self.sample_refiner:
            raise ValueError("sample_refiner_residual_anchor requires sample_refiner=True.")
        if self.sample_acquisition_distortion == "raw_mae" and (
            not self.sample_refiner or self.sample_extra_planes == 0
        ):
            raise ValueError("raw_mae acquisition requires a sample refiner and at least one extra plane.")
        if self.sample_fit_mode == "received_prefix_bins":
            if self.sample_training != "prefix":
                raise ValueError("received-prefix fitting requires sample_training='prefix'.")
            if self.sample_format != "lwzq":
                raise ValueError("received-prefix fitting requires sample_format='lwzq'.")
            if self.sample_extra_planes == 0:
                raise ValueError("received-prefix fitting needs an extra-plane teacher stage.")
            if self.sample_train_encoder:
                raise ValueError("received-prefix fitting requires sample_train_encoder=False.")
            if not self.sample_train_prior or not self.sample_train_backbones:
                raise ValueError("received-prefix fitting requires trainable decoder and prior networks.")
        if self.sample_final_distortion in ("mae", "raw_mae") and self.sample_fit_mode != "received_prefix_bins":
            raise ValueError("MAE final fitting requires received_prefix_bins mode.")
        return self


@dataclass(frozen=True)
class SamplePayload:
    """Sample values or symbols and coordinates delivered before sample-based fitting."""

    vector_size: int
    sample_size: int
    seed: int
    symbols: torch.Tensor | bytes
    metadata: PreprocessMetadata
    format: Literal["raw", "lwzq", "fp16"] = "lwzq"

    def indices(self) -> torch.Tensor:
        """Regenerate distinct coordinates in layer order without transmitting an index array."""
        if self.sample_size == self.vector_size:
            return torch.arange(self.vector_size)
        return torch.from_numpy(np.sort(np.random.default_rng(self.seed).choice(
            self.vector_size, self.sample_size, replace=False)))


class SampledRecord(CancerRecord):
    """SO/SOR and S/SR metrics, with sample acquisition rates normalized by full gradient size."""

    sample_count: int | None = None
    sample_num_planes: int | None = None
    sample_bootstrap: bool | None = None
    sample_wmape: float | None = None
    sample_mape: float | None = None
    sample_prior_rate: float | None = None
    sample_extra_prior_rate: float | None = None
    sample_coder_rate: float | None = None
    sample_extra_coder_rate: float | None = None
    sample_stage_wmape: list[float] | None = None
    sample_stage_occupied_bins: list[int] | None = None
    sample_stage_marginal_entropy_bps: list[float] | None = None
    sample_stage_prior_rate: list[float] | None = None
    sample_extra_permuted_wmape: float | None = None
    sample_extra_prefix_conditional_entropy_bps: list[float] | None = None
    sample_extra_final_prefix_shuffle_wmape: float | None = None
    sample_extra_final_prior_mode_wmape: float | None = None
    sample_coder_overhead_rate: float | None = None
    sample_metadata_size: float | None = None
    sample_payload_size: float | None = None
    sample_payload_rate: float | None = None
    sample_format: str | None = None
    sample_training_planes: int | None = None
    sample_fit_epochs: int | None = None
    sample_fit_lr: float | None = None
    sample_fit_tau: float | None = None
    sample_training_batch_size: int | None = None
    sample_training_encoder: bool | None = None
    sample_training_prior: bool | None = None
    sample_training_backbones: bool | None = None
    sample_training_hard_inputs: bool | None = None
    sample_fit_mode: str | None = None
    sample_acquisition_distortion: str | None = None
    sample_acquisition_weight_source: str | None = None
    sample_final_distortion: str | None = None
    sample_final_distortion_weight_source: str | None = None
    sample_noise_std: float | None = None
    normal_quantizer_prior_stage_rates: list[float] | None = None
    replaced_sample_prior_stage_rates: list[float] | None = None
    retrained_sample_prior_stage_rates: list[float] | None = None


class _SampleQuantizer(DedupedWZQuantizerCancer):
    """Ordinary WZ fitting with supplied normalization and decoder-side sample replacement."""

    normalization_factors: torch.Tensor | None = None
    sample_indices: torch.Tensor | None = None
    sample_reconstruction: torch.Tensor | None = None
    trained_num_planes: int
    fit_planes: int | None = None
    fit_epochs: int | None = None
    fit_lr: float | None = None
    fit_tau: float | None = None
    fit_batch_size: int | None = None
    fit_encoder: bool = True
    fit_prior: bool = True
    fit_backbones: bool = True
    fit_hard_inputs: bool = False
    fit_force_prior_softmax: bool = False
    fit_hard_transport_nll: bool = False
    fit_noise_std: float = 0.0
    fit_distortion: Literal["mse", "mae", "raw_mae"] = "mse"
    fit_mode: Literal["reencode_teacher", "received_prefix_bins"] = "reencode_teacher"
    fit_received_prefix_bins: torch.Tensor | None = None
    _fit_mae_denominator: float | None = None
    _fit_raw_row_scales: torch.Tensor | None = None
    _capture_raw_fit_target: bool = False
    fit_final_distortion: Literal["mse", "mae", "raw_mae"] = "mse"
    _fit_final_row_scales: torch.Tensor | None = None
    _fit_final_mae_denominator: float | None = None
    _fit_machine_planes: int | None = None
    refinement_planes: int
    residual_anchor: bool
    fit_refiner_only: bool = False

    def __init__(
        self, *args: Any, refinement_planes: int = 0, residual_anchor: bool = False, **kwargs: Any,
    ) -> None:
        self.refinement_planes = refinement_planes
        self.residual_anchor = residual_anchor
        super().__init__(*args, **kwargs)
        self.trained_num_planes = self.num_planes

    def _new_coding_model(self, si_size: int) -> EncoderDecoderLayeredRNN:
        config = self.c_cfg
        if self._fit_machine_planes is not None:
            self.c_cfg = config.model_copy(update={"num_planes": self._fit_machine_planes})
        try:
            if self.refinement_planes:
                model = RefinedEncoderDecoderLayeredRNN(
                    input_dim=1, side_info_size=si_size, bins_per_plane=self.bins_per_plane,
                    num_planes=self.num_planes - self.refinement_planes,
                    refinement_planes=self.refinement_planes, use_refiner=True,
                    residual_anchor=self.residual_anchor,
                    layers=self.layers, hidden_dim=self.hidden_dim, marginal=self.marginal_loss,
                    shared_encoder=self.shared_heads, shared_decoder=self.shared_heads,
                    numerical_policy=self.c_cfg.numerical_policy,
                )
            else:
                model = super()._new_coding_model(si_size)
        finally:
            self.c_cfg = config
        model.num_planes = config.num_planes
        self._set_training_parameters(model)
        return model

    def _set_training_parameters(self, model: EncoderDecoderLayeredRNN) -> None:
        if isinstance(model, RefinedEncoderDecoderLayeredRNN):
            model.frozen_prefix = self.fit_refiner_only
        for name, parameter in model.named_parameters():
            is_refiner = name.startswith("refiner.")
            name = name.removeprefix("refiner.")
            parameter.requires_grad_((not self.fit_refiner_only or is_refiner)
                                     and (self.fit_encoder or not name.startswith(("encoder.", "binner")))
                                     and (self.fit_prior or not name.startswith(("conditionalRNN.", "conditionalPrior")))
                                     and (self.fit_backbones or not name.startswith(("encoder.", "decoder.", "conditionalRNN."))))

    def _fit_prepared(self, x_prep: torch.Tensor, side_info: SideInfoMatrix | _SideInfoRows | torch.Tensor) -> None:
        config = self.c_cfg
        self._set_training_parameters(self.coding_model)
        self.c_cfg = config.model_copy(update={"train_batch_size": self.fit_batch_size or config.train_batch_size})
        if self.fit_planes is not None:
            # Retain all heads for strict warm-state loading; train and validate only the deployed prefix.
            self._fit_machine_planes = config.num_planes
            self.c_cfg = self.c_cfg.model_copy(update={"num_planes": self.fit_planes})
            self.coding_model.num_planes = self.fit_planes
        try:
            if self.fit_distortion in ("mae", "raw_mae"):
                # x_prep still contains full row multiplicities before training deduplication.
                if self.fit_distortion == "raw_mae":
                    assert self._fit_raw_row_scales is not None and self._fit_raw_row_scales.shape == x_prep.shape
                    assert self._fit_mae_denominator is not None
                else:
                    self._fit_mae_denominator = float(x_prep.float().abs().mean()) + 1e-8
            if self.fit_final_distortion == "mae":
                self._fit_final_mae_denominator = float(x_prep.float().abs().mean()) + 1e-8
            elif self.fit_final_distortion == "raw_mae":
                assert self.fit_mode == "received_prefix_bins"
                assert self._fit_final_row_scales is not None and self._fit_final_row_scales.shape == x_prep.shape
                assert self._fit_final_mae_denominator is not None
            super()._fit_prepared(x_prep, side_info)
        finally:
            self.c_cfg = config
            self.coding_model.num_planes = config.num_planes
            self._fit_machine_planes = None
            self._fit_mae_denominator = None
            self._fit_raw_row_scales = None
            self._fit_final_row_scales = None
            self._fit_final_mae_denominator = None
            self.fit_received_prefix_bins = None

    def train_model(
        self, x_raw: torch.Tensor, si_raw_list: Sequence[HistoryVector] | None,
        extra_pairs: Sequence[tuple[torch.Tensor, Sequence[HistoryVector]]] = (),
        problem_weights: tuple[float, ...] | None = None,
    ) -> None:
        """Capture raw-domain weights from the acquisition target before fit rows are deduplicated."""
        if self.fit_distortion != "raw_mae":
            return super().train_model(x_raw, si_raw_list, extra_pairs, problem_weights)
        assert not extra_pairs, "raw_mae acquisition currently requires one baseline training target."
        assert self.fit_mode == "reencode_teacher", "raw_mae is restricted to acquisition refiner fitting."
        self._capture_raw_fit_target = True
        try:
            super().train_model(x_raw, si_raw_list, extra_pairs, problem_weights)
        finally:
            self._capture_raw_fit_target = False
            self._fit_raw_row_scales = None
            self._fit_mae_denominator = None

    def _fit_training_inputs(self, x_prep: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Append fit symbols or raw scales so deduplication preserves row alignment."""
        if self.fit_mode == "reencode_teacher":
            inputs = super()._fit_training_inputs(x_prep)
        else:
            bins = self.fit_received_prefix_bins
            assert bins is not None and bins.shape == (x_prep.shape[0], self.fit_planes or self.num_planes), (
                "Received prefix bins must align one-to-one with normalized teacher rows and deployed planes.")
            inputs = x_prep, bins
        if self.fit_final_distortion == "raw_mae":
            scales = self._fit_final_row_scales
            assert scales is not None and scales.shape == x_prep.shape
            assert self.fit_mode == "received_prefix_bins"
            inputs = *inputs, scales
        if self.fit_distortion == "raw_mae":
            scales = self._fit_raw_row_scales
            assert scales is not None and scales.shape == x_prep.shape
            assert self.fit_mode == "reencode_teacher", "raw_mae is restricted to acquisition refiner fitting."
            return *inputs, scales
        return inputs

    @contextmanager
    def _fit_active_prefix(self, model: EncoderDecoderLayeredRNN) -> Iterator[None]:
        """Scope fixed-symbol work to deployed ordinary planes, disabling any retained refiner stages."""
        active_planes = model.num_planes
        model.num_planes = self.fit_planes or active_planes
        try:
            yield
        finally:
            model.num_planes = active_planes

    def _fit_candidate_data(
        self,
        model: EncoderDecoderLayeredRNN,
        x_prep: torch.Tensor,
        side_info: SideInfoMatrix | _SideInfoRows | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Validate fixed-bin candidates by decoding the actual received symbols."""
        if self.fit_mode == "reencode_teacher":
            return super()._fit_candidate_data(model, x_prep, side_info)
        bins = self.fit_received_prefix_bins
        assert bins is not None and bins.shape[0] >= x_prep.shape[0]
        bins = bins[:x_prep.shape[0]].T.to(torch.long).contiguous()
        self.coding_model = model
        with self._fit_active_prefix(model):
            return bins, self.decode_prepared(bins, side_info, INFERENCE_BATCH)

    def _fit_prior_for_bins(
        self,
        model: EncoderDecoderLayeredRNN,
        bins: torch.Tensor,
        side_info: SideInfoMatrix | _SideInfoRows | torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate the final prefix prior on the actual fit symbols."""
        if self.fit_mode == "reencode_teacher":
            return super()._fit_prior_for_bins(model, bins, side_info)
        with self._fit_active_prefix(model):
            return super()._fit_prior_for_bins(model, bins, side_info)

    def _fit_candidate_rates(
        self,
        model: EncoderDecoderLayeredRNN,
        bins: torch.Tensor,
        side_info: SideInfoMatrix | _SideInfoRows | torch.Tensor,
    ) -> tuple[float, float]:
        """Gate fixed-symbol candidates against the prefix's marginal rate."""
        if self.fit_mode == "reencode_teacher":
            return super()._fit_candidate_rates(model, bins, side_info)
        with self._fit_active_prefix(model):
            return super()._fit_candidate_rates(model, bins, side_info)

    def training_config(self) -> WZcfgQuant:
        """Apply sample-only overrides after the ordinary warm optimizer configuration."""
        config = super().training_config()
        return config.model_copy(update={key: value for key, value in (
            ("train_epochs", self.fit_epochs), ("lr", self.fit_lr), ("tau", self.fit_tau)) if value is not None})

    def training_metrics(
        self,
        model: EncoderDecoderLayeredRNN,
        training_inputs: tuple[torch.Tensor, ...],
        side_info: SideInfoMatrix | _SideInfoRows | torch.Tensor,
    ) -> str:
        """Evaluate fixed-bin fits on the exact transmitted symbols and decoder-side information."""
        if self.fit_mode == "reencode_teacher":
            return super().training_metrics(model, training_inputs, side_info)
        x, row_bins = training_inputs[:2]
        count = min(10_000, x.shape[0])
        bins = row_bins[:count].to(torch.long)
        was_training = model.training
        model.eval()
        try:
            with self._fit_active_prefix(model):
                codes = [F.one_hot(bins[:, plane], model.bins_per_plane).to(x.dtype)
                         for plane in range(model.num_planes)]
                y = side_info[:count]
                reconstructions = model.decode(codes, y)
                priors = model.get_priors(codes, y, force_softmax=True)
        finally:
            model.train(was_training)
        sample_indices = torch.arange(count, device=x.device)
        plane_rates = [
            -torch.log2(prior[sample_indices, bins[:, plane]] + 1e-12).mean().item()
            for plane, prior in enumerate(priors)
        ]
        return (
            f"hard_mse={[round(F.mse_loss(reconstruction, x[:count]).item(), 6) for reconstruction in reconstructions]}, "
            f"cumulative_rate={[round(float(rate), 4) for rate in np.cumsum(plane_rates)]}"
        )

    def compute_loss(
        self, model: EncoderDecoderLayeredRNN, training_input: tuple[torch.Tensor, ...],
        si_batch: torch.Tensor, epoch: int, c_cfg: WZcfgQuant,
        sample_weights: torch.Tensor | None, wmspe_denom: float, perturb_generator: torch.Generator,
    ) -> torch.Tensor:
        """Use the ordinary loss on the deployed prefix, optionally smoothing decoder-visible sample values."""
        if self.fit_mode == "received_prefix_bins":
            assert len(training_input) in (2, 3), "Received-prefix fitting requires teacher rows and fixed bins."
            x_batch, row_bins = training_input[:2]
            row_scales = training_input[2] if len(training_input) == 3 else None
            if self.fit_final_distortion in ("mae", "raw_mae"):
                assert self._fit_final_mae_denominator is not None
            if self.fit_final_distortion == "raw_mae":
                assert row_scales is not None and row_scales.shape == x_batch.shape
            else:
                assert row_scales is None and len(training_input) == 2
            bins = row_bins.to(torch.long)
            if self.fit_noise_std:
                x_batch = x_batch + self.fit_noise_std * torch.randn(
                    x_batch.shape, device=x_batch.device, dtype=x_batch.dtype, generator=perturb_generator)
            if c_cfg.source_perturbation != "none":
                perturbation = torch.randn(
                    x_batch.shape, device=x_batch.device, dtype=x_batch.dtype, generator=perturb_generator
                ) * (1e-5 * x_batch.abs().mean())
                if c_cfg.source_perturbation == "add":
                    x_batch = x_batch + perturbation
            was_training = model.training
            model.eval()
            try:
                with self._fit_active_prefix(model):
                    assert bins.shape == (x_batch.shape[0], model.num_planes)
                    codes = [F.one_hot(bins[:, plane], model.bins_per_plane).to(x_batch.dtype)
                             for plane in range(model.num_planes)]
                    reconstructions = model.decode(codes, si_batch)
                    priors = model.get_priors(codes, si_batch, force_softmax=True)
                    sample_indices = torch.arange(x_batch.shape[0], device=x_batch.device)
                    loss = torch.zeros((), device=x_batch.device)
                    for plane in range(model.num_planes):
                        if self.fit_final_distortion in ("mae", "raw_mae"):
                            distortion = F.l1_loss(reconstructions[plane], x_batch, reduction="none")
                            if self.fit_final_distortion == "raw_mae":
                                assert row_scales is not None
                                distortion = distortion * row_scales
                            distortion = _sample_mean(
                                distortion.flatten(start_dim=1).mean(dim=1), sample_weights)
                            distortion *= 2 * c_cfg.reconst_ld / self._fit_final_mae_denominator
                        else:
                            distortion = _sample_mean(
                                F.mse_loss(reconstructions[plane], x_batch, reduction="none")
                                .flatten(start_dim=1).mean(dim=1), sample_weights)
                            distortion *= c_cfg.reconst_ld / wmspe_denom
                        rate = _sample_mean(
                            -torch.log(priors[plane][sample_indices, bins[:, plane]] + 1e-12), sample_weights)
                        loss += distortion + rate
                    return loss / model.num_planes
            finally:
                model.train(was_training)
        if self.fit_noise_std:
            x, *row_inputs = training_input
            training_input = (x + self.fit_noise_std * torch.randn(
                x.shape, device=x.device, dtype=x.dtype, generator=perturb_generator), *row_inputs)
        planes = model.num_planes
        hard_inputs = model.hard_decoder_inputs
        model.hard_decoder_inputs = self.fit_hard_inputs
        model.num_planes = self.fit_planes or planes
        try:
            if self.fit_distortion == "mse":
                if self.fit_hard_transport_nll:
                    x_batch, = training_input
                    if c_cfg.source_perturbation != "none":
                        perturbation = torch.randn(
                            x_batch.shape, device=x_batch.device, dtype=x_batch.dtype, generator=perturb_generator
                        ) * (1e-5 * x_batch.abs().mean())
                        if c_cfg.source_perturbation == "add":
                            x_batch = x_batch + perturbation
                    progress = epoch / c_cfg.train_epochs
                    tau = c_cfg.tau * np.exp(progress * np.log(0.1 / c_cfg.tau))
                    reconstructions, bins, soft_codes, priors = model(
                        x_batch, si_batch, tau=tau, force_prior_softmax=True, deterministic_encoder=True)
                    loss = torch.zeros((), device=x_batch.device)
                    sample_indices = torch.arange(x_batch.shape[0], device=x_batch.device)
                    for plane in range(model.num_planes):
                        distortion = _sample_mean(
                            F.mse_loss(reconstructions[plane], x_batch, reduction="none")
                            .flatten(start_dim=1).mean(dim=1), sample_weights)
                        distortion *= c_cfg.reconst_ld / wmspe_denom
                        prior = priors[plane]
                        symbols = bins[plane].long()
                        hard_nll = -torch.log(prior[sample_indices, symbols] + 1e-12)
                        soft_cross_entropy = -(
                            soft_codes[plane] * torch.log(prior.detach() + 1e-12)
                        ).sum(dim=-1)
                        rate = hard_nll + (soft_cross_entropy - soft_cross_entropy.detach())
                        loss += distortion + _sample_mean(rate, sample_weights)
                    return loss / model.num_planes
                if self.fit_force_prior_softmax:
                    return super().compute_loss(model, training_input, si_batch, epoch, c_cfg,
                                                sample_weights, wmspe_denom, perturb_generator,
                                                force_prior_softmax=True)
                return super().compute_loss(model, training_input, si_batch, epoch, c_cfg,
                                            sample_weights, wmspe_denom, perturb_generator)

            assert self._fit_mae_denominator is not None
            if self.fit_distortion == "raw_mae":
                assert len(training_input) == 2, "raw_mae fitting requires aligned normalized rows and raw scales."
                x_batch, row_scales = training_input
            else:
                x_batch, = training_input
            if c_cfg.source_perturbation != "none":
                perturbation = torch.randn(
                    x_batch.shape, device=x_batch.device, dtype=x_batch.dtype, generator=perturb_generator
                ) * (1e-5 * x_batch.abs().mean())
                if c_cfg.source_perturbation == "add":
                    x_batch = x_batch + perturbation
            progress = epoch / c_cfg.train_epochs
            tau = c_cfg.tau * np.exp(progress * np.log(0.1 / c_cfg.tau))
            if self.fit_force_prior_softmax:
                reconstructions, bins, soft_codes, priors = model(
                    x_batch, si_batch, tau=tau, force_prior_softmax=True)
            else:
                reconstructions, bins, soft_codes, priors = model(x_batch, si_batch, tau=tau)
            loss = torch.zeros((), device=x_batch.device)
            sample_indices = torch.arange(x_batch.shape[0], device=x_batch.device)
            for plane in range(model.num_planes):
                distortion = F.l1_loss(reconstructions[plane], x_batch, reduction="none").flatten(start_dim=1).mean(dim=1)
                if self.fit_distortion == "raw_mae":
                    distortion = distortion * row_scales.flatten()
                distortion = (distortion.mean() if sample_weights is None else
                              (distortion * sample_weights).sum() / sample_weights.sum())
                posterior_prob = soft_codes[plane][sample_indices, bins[plane]]
                prior_prob = priors[plane][sample_indices, bins[plane]]
                rate = torch.log((posterior_prob + 1e-12) / (prior_prob + 1e-12))
                rate = rate.mean() if sample_weights is None else (rate * sample_weights).sum() / sample_weights.sum()
                loss += (2 * c_cfg.reconst_ld / self._fit_mae_denominator) * distortion + rate
            return loss / model.num_planes
        finally:
            model.num_planes = planes
            model.hard_decoder_inputs = hard_inputs

    def preprocess_x(
        self, x_raw: torch.Tensor, skip_outliers: bool = False,
        normalization_factors: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, PreprocessMetadata]:
        """Use full-target normalization during the sample fit instead of estimating it again."""
        x_prep, metadata = super().preprocess_x(x_raw, skip_outliers, (
            self.normalization_factors if normalization_factors is None else normalization_factors))
        if self.fit_distortion == "raw_mae" and self._capture_raw_fit_target:
            assert self.c_cfg.outlier_threshold is None, "raw_mae requires affine-only target preprocessing."
            scales = torch.empty_like(x_prep)
            for vector_slice, (scale, _) in zip(self.norm_slices, metadata.norm_factors, strict=True):
                scales[vector_slice] = scale
            self._fit_raw_row_scales = scales
            self._fit_mae_denominator = max(
                float(x_raw.float().abs().mean()), torch.finfo(torch.float32).tiny)
        return x_prep, metadata

    def decoding_stages_process(
        self, payload_content: tuple[torch.Tensor, PreprocessMetadata], batch_size: int = INFERENCE_BATCH,
    ) -> torch.Tensor:
        """Replace sampled coordinates before stage distortion and history are recorded."""
        stages = super().decoding_stages_process(payload_content, batch_size)
        if self.sample_indices is not None:
            assert self.sample_reconstruction is not None
            stages[:, self.sample_indices] = self.sample_reconstruction
        return stages


class _SampledOracleQuantizer(_SampleQuantizer):
    """SO's raw-label training pool with full-target normalization."""

    training_sample_size: int
    training_sample_seed: int | None = None
    training_sample_indices: torch.Tensor | None = None

    def _fit_prepared(self, x_prep: torch.Tensor, side_info: SideInfoMatrix | _SideInfoRows | torch.Tensor) -> None:
        count = min(self.training_sample_size, x_prep.shape[0])
        if count == x_prep.shape[0]:
            self.training_sample_seed = 0
            self.training_sample_indices = torch.arange(count)
        else:
            self.training_sample_seed = int(torch.randint(0, 2**31, ()).item())
            self.training_sample_indices = torch.from_numpy(np.sort(np.random.default_rng(
                self.training_sample_seed).choice(x_prep.shape[0], count, replace=False)))
        # Match the raw-sample diagnostic's draw budget when the fixed pool is smaller than an epoch.
        rows = self.training_sample_indices.repeat((self.c_cfg.train_sample_size + count - 1) // count)
        super()._fit_prepared(x_prep[rows.to(x_prep.device)], select_si_rows(side_info, rows))


class _SampleFitRoundCodec(Oracle_RoundCodec):
    """Shared SO/S training configuration; each concrete codec owns sample availability and transport."""

    record_class: ClassVar[type[SampledRecord]] = SampledRecord
    quantizer: _SampleQuantizer
    sampling: SampleTrainingConfig
    _sample_payload: bytes | None
    _sample_fields: dict[str, Any]
    _sample_acquisition_bits: torch.Tensor | None
    _ordinary_mask: torch.Tensor | None
    uses_rans: ClassVar[bool] = False
    _fine_tune_native_prior: ClassVar[bool] = False
    _oracle_full_si_prior_model: EncoderDecoderLayeredRNN | None = None

    def options_to_config(
        self, sample_size: int = 3_600_000, sample_fit_epochs: int | None = 28,
        sample_fit_lr: float | None = 0.0006807383623518464, sample_fit_tau: float | None = 0.30,
        sample_fit_batch_size: int | None = 7_500, sample_train_encoder: bool = True,
        sample_train_prior: bool = True, sample_hard_inputs: bool = False, sample_train_backbones: bool = True, **options: Any,
    ) -> None:
        """Configure sample fitting separately from ordinary quantizer and entropy-prior settings."""
        self.sampling = SampleTrainingConfig(sample_size=sample_size, sample_fit_epochs=sample_fit_epochs,
            sample_fit_lr=sample_fit_lr, sample_fit_tau=sample_fit_tau, sample_fit_batch_size=sample_fit_batch_size,
            sample_train_encoder=sample_train_encoder, sample_train_prior=sample_train_prior,
            sample_hard_inputs=sample_hard_inputs, sample_train_backbones=sample_train_backbones)
        self._sample_payload = None
        self._sample_fields = {}
        self._sample_acquisition_bits = None
        self._ordinary_mask = None
        super().options_to_config(**options)

    @classmethod
    def validate_cfg(cls, **options: Any) -> None:
        """Validate the shared sample-fit contract and ordinary WZ options independently."""
        SampleTrainingConfig(**{key: value for key, value in options.items() if key in SampleTrainingConfig.model_fields})
        super().validate_cfg(**{key: value for key, value in options.items() if key not in SampleTrainingConfig.model_fields})

    def _configure_sample_fit(self) -> None:
        for field, option in (("fit_epochs", "sample_fit_epochs"), ("fit_lr", "sample_fit_lr"),
            ("fit_tau", "sample_fit_tau"), ("fit_batch_size", "sample_fit_batch_size"),
            ("fit_encoder", "sample_train_encoder"), ("fit_prior", "sample_train_prior"),
            ("fit_backbones", "sample_train_backbones"), ("fit_hard_inputs", "sample_hard_inputs")):
            setattr(self.quantizer, field, getattr(self.sampling, option))
        self.quantizer.fit_mode = getattr(self.sampling, "sample_fit_mode", "reencode_teacher")
        self.quantizer.fit_final_distortion = getattr(self.sampling, "sample_final_distortion", "mse")

    def fit_additional_priors(
        self, bins: torch.Tensor, soft_codes: torch.Tensor, metadata: PreprocessMetadata, record: CancerRecord,
    ) -> None:
        """Fit an independent oracle full-SI prior without changing the sample-trained machine."""
        super().fit_additional_priors(bins, soft_codes, metadata, record)
        if self.round_name_full != "F":
            self._oracle_full_si_prior_model = self.quantizer.coding_model.copy_for_prior_retraining()
        assert self._oracle_full_si_prior_model is not None, "Frozen sampled coding requires its trained oracle full-SI prior."
        if self.round_name_full != "F" or self.refit_priors_on_frozen:
            PriorCalculator.fit_prior_model(
                bins.long(), soft_codes, self.quantizer.side_info_tensor(metadata),
                self.c_cfg.model_copy(update={"marginal_loss": False}),
                self._oracle_full_si_prior_model, (None,), self.c_cfg.prior_train_repeats,
            )

    def prior_evaluations(self, metadata: PreprocessMetadata) -> dict[Access, PriorEvaluation]:
        """Use the independent oracle prior for full-SI transport and oracle rate records."""
        assert self._oracle_full_si_prior_model is not None
        return {Access.SERVER_ONLY: PriorEvaluation(
            self._oracle_full_si_prior_model, self.quantizer.side_info_tensor(metadata))}

    def _sample_payload_rate(self, vector_size: int) -> float:
        """Return the actual serialized acquisition packet rate over the complete vector."""
        return 0.0 if self._sample_payload is None else 8.0 * len(self._sample_payload) / vector_size

    def _empty_sample_fields(self) -> dict[str, Any]:
        """Return the concrete codec's zero acquisition measurements for a frozen round."""
        raise NotImplementedError

    def _retrained_sample_prior_rates(
        self, payload: dict[str, Any], indices: torch.Tensor, vector_size: int,
    ) -> list[float]:
        """Evaluate the full post-finetuning native prior, then select sample coordinates."""
        bins, metadata = payload["payload_content"]
        prior = PriorCalculator.compute_prior_from_network(
            self.quantizer.coding_model, bins, self.quantizer.side_info_tensor(metadata))
        return (PriorCalculator.compute_code_lengths(
            prior, bins, self.c_cfg.num_planes)[:, indices].sum(dim=1) / vector_size).tolist()

    @staticmethod
    def _update_element_prior_bits(
        record: SampledRecord, indices: torch.Tensor, acquisition_bits: torch.Tensor,
        *, replace_sampled: bool,
    ) -> None:
        """Make optional per-coordinate prior bits follow the aggregate acquisition accounting."""
        artifact = record.element_metrics
        if artifact is None or not artifact.include_arrays:
            return
        assert artifact.bits is not None
        if replace_sampled:
            artifact.bits[:, indices] = 0
        artifact.bits[0, indices] += acquisition_bits.to(artifact.bits)

    def _account_sample_priors(
        self, delta_vec: torch.Tensor, payload: dict[str, Any], record: SampledRecord,
    ) -> None:
        """Apply the concrete codec's acquisition semantics to analytical rate fields."""
        raise NotImplementedError

    def get_encod_payload(self, delta_vec: torch.Tensor, record: SampledRecord) -> dict[str, Any]:
        """Attach the child-produced acquisition packet and account for it once."""
        payload = super().get_encod_payload(delta_vec, record)
        if self._sample_payload is not None:
            bins, metadata = payload["payload_content"]
            indices = self.quantizer.sample_indices
            assert indices is not None and self._ordinary_mask is not None
            assert record.oracle_full_si_prior_stage_rates is not None
            assert record.oracle_full_si_capped_prior_stage_rates is not None
            rates, capped = [0.0] * self.c_cfg.num_planes, [0.0] * self.c_cfg.num_planes
            if self._ordinary_mask.any():
                oracle = self.prior_evaluations(metadata)[Access.SERVER_ONLY]
                sampled = bins[:, indices]
                prior = PriorCalculator.compute_prior_from_network(
                    oracle.model, sampled, select_si_rows(oracle.side_information, indices))
                marginal = PriorCalculator.compute_marginal_prior(bins, self.c_cfg.bins_per_plane, self.c_cfg.num_planes)
                removed = PriorCalculator.compute_code_lengths(prior, sampled, self.c_cfg.num_planes).sum(dim=1)
                removed_capped = PriorCalculator.compute_capped_code_lengths(
                    prior, marginal[:, :sampled.shape[1]], sampled, self.c_cfg.num_planes).sum(dim=1)
                rates = [rate - float(bits) / delta_vec.numel()
                         for rate, bits in zip(record.oracle_full_si_prior_stage_rates, removed, strict=True)]
                capped = [rate - float(bits) / delta_vec.numel()
                          for rate, bits in zip(record.oracle_full_si_capped_prior_stage_rates, removed_capped, strict=True)]
            rates[0] += self._sample_payload_rate(delta_vec.numel())
            capped[0] += self._sample_payload_rate(delta_vec.numel())
            record.oracle_full_si_prior_rate = sum(rates)
            record.oracle_full_si_prior_stage_rates = rates
            record.oracle_full_si_capped_prior_stage_rates = capped
        self._account_sample_priors(delta_vec, payload, record)
        fields = self._sample_fields or self._empty_sample_fields()
        if self._sample_payload is not None:
            payload["sample_payload"] = self._sample_payload
        record.update_record_fields(
            **fields,
            sample_payload_size=0.0 if self._sample_payload is None else len(self._sample_payload) / 2**20,
            sample_payload_rate=self._sample_payload_rate(delta_vec.numel()),
        )
        return payload

    def collect_element_rates(self, code_lengths: torch.Tensor, bins: torch.Tensor, record: CancerRecord) -> None:
        """Save the separate oracle prior beside the native sample-trained model artifacts."""
        super().collect_element_rates(code_lengths, bins, record)
        if record.element_metrics is not None:
            assert record.element_metrics.models is not None and self._oracle_full_si_prior_model is not None
            record.element_metrics.models["oracle_full_si_prior_model"] = self._oracle_full_si_prior_model.state_dict()

    def decode(self, payload: bytes, record: SampledRecord) -> torch.Tensor:
        """Restore ordinary positions before inserting the already received sample values."""
        bins, metadata = decompress_data_list(payload)["payload_content"]
        if self._ordinary_mask is not None:
            restored = torch.zeros((bins.shape[0], self.quantizer.vector_size), dtype=bins.dtype)
            restored[:, self._ordinary_mask] = bins
            bins = restored
        return self.decoded_reconstruction(bins, metadata, record)

    def release_round_resources(self) -> None:
        """Release the concrete codec's common sample packet and diagnostic state."""
        super().release_round_resources()
        self._sample_payload = None
        self._sample_fields.clear()
        self._sample_acquisition_bits = None
        self.quantizer.sample_indices = None
        self.quantizer.sample_reconstruction = None
        self._ordinary_mask = None


class _SampleReplacementRansMixin(RansRoundMixin):
    """Transmit only unsampled coordinates and charge the acquisition packet once over N."""

    uses_rans: ClassVar[bool] = True

    def _rans_prior(self, metadata: PreprocessMetadata, access: Access | None = None) -> ConditionalPrior:
        """Evaluate the transport prior on full SI/context, then return transmitted rows."""
        if self._ordinary_mask is None:
            return super()._rans_prior(metadata, access)
        evaluation = self.prior_evaluations(metadata)[access or self.transport_prior_access]
        assert self.quantizer.vector_size is not None

        def prior(decoded: torch.Tensor, stage: int) -> torch.Tensor:
            context = torch.zeros(
                (self.quantizer.num_planes, self.quantizer.vector_size), dtype=decoded.dtype)
            context[:decoded.shape[0], self._ordinary_mask] = decoded.cpu()
            probabilities = self.quantizer.prior_calculator.compute_prior_from_network(
                evaluation.model, context, evaluation.side_information)[stage]
            return probabilities[self._ordinary_mask]

        return prior

    def encode_staged_indices(self, bins: torch.Tensor, metadata: PreprocessMetadata) -> bytes:
        """Transmit the new prefix and charge the complete acquisition packet once over N."""
        if self._ordinary_mask is None:
            payload = super().encode_staged_indices(bins, metadata)
            sample_rate = self._sample_payload_rate(bins.shape[1])
            if sample_rate:
                for access, (rate, stages, overhead) in self._rans_metrics.items():
                    stages = list(stages)
                    stages[0] += sample_rate
                    self._rans_metrics[access] = (rate + sample_rate, stages, overhead)
            return payload
        ordinary = bins[:, self._ordinary_mask]
        if ordinary.shape[1]:
            payload = super().encode_staged_indices(ordinary, metadata)
        else:
            payload = b""
            self._rans_metrics = {self.transport_prior_access: (0.0, [0.0] * bins.shape[0], 0.0)}
        size, count = bins.shape[1], ordinary.shape[1]
        for access, (_, rates, overhead) in self._rans_metrics.items():
            weighted = [rate * count / size for rate in rates]
            weighted[0] += self._sample_payload_rate(size)
            self._rans_metrics[access] = (sum(weighted), weighted, overhead * count / size)
        return payload

    def decode_staged_indices(self, payload: bytes, metadata: PreprocessMetadata) -> torch.Tensor:
        """Expand recovered ordinary symbols; sample reconstructions replace the unused positions."""
        if self._ordinary_mask is None:
            return super().decode_staged_indices(payload, metadata)
        bins = torch.zeros((self.quantizer.num_planes, self.quantizer.vector_size), dtype=torch.long)
        if self._ordinary_mask.any():
            bins[:, self._ordinary_mask] = super().decode_staged_indices(payload, metadata)
        return bins


class SampledOracleRoundCodec(_SampleFitRoundCodec):
    """SO fits a transmitted raw sample and encodes only the remaining coordinates."""

    round_name: ClassVar[str] = "SO"
    quantizer_class: ClassVar[type[_SampledOracleQuantizer]] = _SampledOracleQuantizer
    quantizer: _SampledOracleQuantizer

    @classmethod
    def validate_cfg(cls, **options: Any) -> None:
        """Reject encoder history, which SO's raw-sample fitting has no path for."""
        if options.get("encoder_history", WZcfgQuant.model_fields["encoder_history"].default):
            raise ValueError("SO/SOR require encoder_history=0.")
        super().validate_cfg(**options)

    @classmethod
    def codec_provenance(cls, **options: Any) -> dict[str, Any]:
        """Declare raw-label acquisition used for fitting and sampled-coordinate reconstruction."""
        sampling = SampleTrainingConfig(**{key: value for key, value in options.items() if key in SampleTrainingConfig.model_fields})
        return super().codec_provenance(**{key: value for key, value in options.items() if key not in SampleTrainingConfig.model_fields}) | dict(
            sampling=sampling.model_dump(), sample_training_target="raw_sample_oracle",
            sample_availability="transmitted_raw_current_target_sample", sample_acquisition="raw_float32_packet",
            sample_rate_accounting="raw_sample_packet_plus_new_unsampled_symbols; acquisition_at_stage_0",
            sample_replacement=True)

    def pre_encode_training_steps(self, delta_vec: torch.Tensor) -> None:
        """Fit on sampled raw labels and retain the exact acquisition packet for transmission."""
        if self.round_name_full == "F":
            super().pre_encode_training_steps(delta_vec)
            return
        self._configure_sample_fit()
        self.quantizer.training_sample_size = self.sampling.sample_size
        super().pre_encode_training_steps(delta_vec)
        indices = self.quantizer.training_sample_indices
        seed = self.quantizer.training_sample_seed
        assert indices is not None and seed is not None
        _, metadata = self.quantizer.preprocess_x(delta_vec)
        values = delta_vec[indices].clone()
        symbols = compress_data_list(values)
        packet = SamplePayload(delta_vec.numel(), indices.numel(), seed, symbols, metadata, "raw")
        self._sample_payload = compress_data_list(packet)
        received = decompress_data_list(self._sample_payload)
        self.quantizer.sample_indices = received.indices()
        self.quantizer.sample_reconstruction = decompress_data_list(received.symbols)
        self._ordinary_mask = torch.ones(delta_vec.numel(), dtype=torch.bool)
        self._ordinary_mask[self.quantizer.sample_indices] = False
        self._sample_fields = dict(
            sample_count=indices.numel(), sample_format="raw", sample_wmape=0.0,
            sample_prior_rate=32.0 * indices.numel() / delta_vec.numel(),
            sample_coder_rate=8.0 * len(symbols) / delta_vec.numel(),
            sample_metadata_size=compressed_size((packet.vector_size, packet.sample_size, packet.seed, metadata)),
        )

    def _empty_sample_fields(self) -> dict[str, Any]:
        """Return zero acquisition measurements for a frozen SO round."""
        return dict(sample_count=0, sample_format="raw", sample_prior_rate=0.0, sample_coder_rate=0.0)

    def _account_sample_priors(
        self, delta_vec: torch.Tensor, payload: dict[str, Any], record: SampledRecord,
    ) -> None:
        """Charge the raw sample once and retain symbol rates only for unsampled positions."""
        if self._sample_payload is None:
            return
        bins, metadata = payload["payload_content"]
        indices = self.quantizer.sample_indices
        assert indices is not None and self._ordinary_mask is not None
        assert self._quantizer_prior_model is not None
        side_info = self.quantizer.side_info_tensor(metadata)
        prior = PriorCalculator.compute_prior_from_network(self._quantizer_prior_model, bins, side_info)
        lengths = PriorCalculator.compute_code_lengths(prior, bins, self.c_cfg.num_planes)
        normal = lengths.mean(dim=1).tolist()
        replaced = (lengths[:, indices].sum(dim=1) / delta_vec.numel()).tolist()
        retrained = self._retrained_sample_prior_rates(payload, indices, delta_vec.numel())
        rate = float(self._sample_fields["sample_prior_rate"])
        stages = (lengths[:, self._ordinary_mask].sum(dim=1) / delta_vec.numel()).tolist()
        stages[0] += rate
        record.quantizer_prior_stage_rates = stages
        record.quantizer_prior_rate = sum(stages)
        assert record.server_si_prior_rate is not None
        record.server_si_prior_rate += rate - sum(retrained)
        ordinary_bins = bins[:, self._ordinary_mask]
        record.marginal_rate = rate
        if ordinary_bins.shape[1]:
            marginal = PriorCalculator.compute_marginal_prior(
                ordinary_bins, self.c_cfg.bins_per_plane, self.c_cfg.num_planes)
            record.marginal_rate += float(PriorCalculator.compute_code_lengths(
                marginal, ordinary_bins, self.c_cfg.num_planes).sum() / delta_vec.numel())
        artifact = record.element_metrics
        if artifact is not None and artifact.include_arrays:
            self._update_element_prior_bits(
                record, indices, torch.full((indices.numel(),), 32.0), replace_sampled=True,
            )
        record.update_record_fields(
            normal_quantizer_prior_stage_rates=normal, replaced_sample_prior_stage_rates=replaced,
            retrained_sample_prior_stage_rates=retrained)
        if not self.uses_rans:
            payload["payload_content"] = (ordinary_bins, metadata)

    def release_round_resources(self) -> None:
        """Drop training coordinates after the round; frozen rounds reuse only fitted weights."""
        super().release_round_resources()
        self.quantizer.training_sample_seed = None
        self.quantizer.training_sample_indices = None


class SampledOracleRansRoundCodec(_SampleReplacementRansMixin, SampledOracleRoundCodec):
    """SOR transmits a raw sample and rANS symbols only for unsampled coordinates."""

    round_name: ClassVar[str] = "SOR"
    transport_prior_access: ClassVar[Access] = Access.SERVER_ONLY


class SampledRoundCodec(_SampleFitRoundCodec):
    """Practical sampled codec: fits on acquired decoded labels, charges their packet, and uses the preceding deployed model to acquire them."""

    round_name: ClassVar[str] = "S"
    record_class: ClassVar[type[SampledRecord]] = SampledRecord
    quantizer_class: ClassVar[type[_SampleQuantizer]] = _SampleQuantizer
    quantizer: _SampleQuantizer
    uses_rans: ClassVar[bool] = False
    sampling: SamplingConfig
    normal_planes: int
    _previous_state: dict[str, torch.Tensor] | None
    _previous_planes: int | None
    _sample_rates: list[float]
    _sample_marginal_rate: float
    # Reconstructed own-client vectors the server holds where the final S model fits; raw history stays on the quantizer.
    encoder_training_history_values: tuple[HistoryVector, ...]

    def options_to_config(
        self, sample_size: int = 3_600_000, sample_extra_planes: int = 1,
        sample_refiner: bool = False, sample_refiner_residual_anchor: bool = False,
        sample_acquisition_distortion: Literal["mse", "mae", "raw_mae"] = "mse",
        sample_fit_mode: Literal["reencode_teacher", "received_prefix_bins"] = "reencode_teacher",
        sample_final_distortion: Literal["mse", "mae", "raw_mae"] = "mse",
        sample_coordinate_seed: int | None = None,
        sample_rans_lanes: int = 16, sample_training: Literal["all", "prefix"] = "all",
        sample_format: Literal["lwzq", "fp16"] = "lwzq", sample_fit_epochs: int | None = 28,
        sample_fit_lr: float | None = 0.0006807383623518464, sample_fit_tau: float | None = 0.30,
        sample_noise_multiplier: float = 0.0, sample_fit_batch_size: int | None = 7_500,
        sample_train_encoder: bool = True, sample_train_prior: bool = True,
        sample_hard_inputs: bool = False, sample_train_backbones: bool = True, **options: Any,
    ) -> None:
        """Keep sampling options at the experimental codec, then configure ordinary WZ fitting."""
        sampling = SamplingConfig(sample_size=sample_size, sample_extra_planes=sample_extra_planes,
                                       sample_refiner=sample_refiner,
                                       sample_refiner_residual_anchor=sample_refiner_residual_anchor,
                                       sample_acquisition_distortion=sample_acquisition_distortion,
                                       sample_fit_mode=sample_fit_mode,
                                       sample_final_distortion=sample_final_distortion,
                                       sample_coordinate_seed=sample_coordinate_seed,
                                       sample_rans_lanes=sample_rans_lanes, sample_training=sample_training,
                                       sample_format=sample_format, sample_fit_epochs=sample_fit_epochs,
                                       sample_fit_lr=sample_fit_lr, sample_fit_tau=sample_fit_tau,
                                       sample_noise_multiplier=sample_noise_multiplier,
                                       sample_fit_batch_size=sample_fit_batch_size, sample_train_encoder=sample_train_encoder,
                                       sample_train_prior=sample_train_prior, sample_hard_inputs=sample_hard_inputs,
                                       sample_train_backbones=sample_train_backbones)
        if options.get("encoder_history", WZcfgQuant.model_fields["encoder_history"].default) and (
            sampling.sample_refiner or sampling.sample_fit_mode != "reencode_teacher"
            or sampling.sample_acquisition_distortion != "mse" or sampling.sample_final_distortion != "mse"
        ):
            raise ValueError(
                "encoder_history currently supports S/SR with reencode_teacher, MSE fitting, and no refiner.")
        if sampling.sample_fit_mode == "received_prefix_bins" and options.get("outlier_threshold") is not None:
            raise ValueError("received-prefix fitting requires outlier_threshold=None so sample and full-vector bins match.")
        if sampling.sample_acquisition_distortion == "raw_mae" and options.get("outlier_threshold") is not None:
            raise ValueError("raw_mae acquisition requires outlier_threshold=None for affine raw-error weighting.")
        super().options_to_config(**{key: getattr(sampling, key) for key in SampleTrainingConfig.model_fields}, **options)
        self.sampling = sampling
        self.normal_planes = self.c_cfg.num_planes
        self._previous_state = None
        self._previous_planes = None
        self._sample_rates = []
        self._sample_marginal_rate = 0.0
        self.encoder_training_history_values = ()

    @classmethod
    def validate_cfg(
        cls, sample_size: int = 3_600_000, sample_extra_planes: int = 1,
        sample_refiner: bool = False, sample_refiner_residual_anchor: bool = False,
        sample_acquisition_distortion: Literal["mse", "mae", "raw_mae"] = "mse",
        sample_fit_mode: Literal["reencode_teacher", "received_prefix_bins"] = "reencode_teacher",
        sample_final_distortion: Literal["mse", "mae", "raw_mae"] = "mse",
        sample_coordinate_seed: int | None = None,
        sample_rans_lanes: int = 16, sample_training: Literal["all", "prefix"] = "all",
        sample_format: Literal["lwzq", "fp16"] = "lwzq", sample_fit_epochs: int | None = 28,
        sample_fit_lr: float | None = 0.0006807383623518464, sample_fit_tau: float | None = 0.30,
        sample_noise_multiplier: float = 0.0, sample_fit_batch_size: int | None = 7_500,
        sample_train_encoder: bool = True, sample_train_prior: bool = True,
        sample_hard_inputs: bool = False, sample_train_backbones: bool = True, **options: Any,
    ) -> None:
        """Validate sample settings alongside the ordinary WZ quantizer configuration."""
        SamplingConfig(sample_size=sample_size, sample_extra_planes=sample_extra_planes,
                       sample_refiner=sample_refiner,
                       sample_refiner_residual_anchor=sample_refiner_residual_anchor,
                       sample_acquisition_distortion=sample_acquisition_distortion,
                       sample_fit_mode=sample_fit_mode,
                       sample_final_distortion=sample_final_distortion,
                       sample_coordinate_seed=sample_coordinate_seed,
                       sample_rans_lanes=sample_rans_lanes, sample_training=sample_training,
                       sample_format=sample_format, sample_fit_epochs=sample_fit_epochs,
                       sample_fit_lr=sample_fit_lr, sample_fit_tau=sample_fit_tau,
                       sample_noise_multiplier=sample_noise_multiplier,
                       sample_fit_batch_size=sample_fit_batch_size, sample_train_encoder=sample_train_encoder,
                       sample_train_prior=sample_train_prior, sample_hard_inputs=sample_hard_inputs,
                       sample_train_backbones=sample_train_backbones)
        if options.get("encoder_history", WZcfgQuant.model_fields["encoder_history"].default) and (
            sample_refiner or sample_fit_mode != "reencode_teacher"
            or sample_acquisition_distortion != "mse" or sample_final_distortion != "mse"
        ):
            raise ValueError(
                "encoder_history currently supports S/SR with reencode_teacher, MSE fitting, and no refiner.")
        if sample_fit_mode == "received_prefix_bins" and options.get("outlier_threshold") is not None:
            raise ValueError("received-prefix fitting requires outlier_threshold=None so sample and full-vector bins match.")
        if sample_acquisition_distortion == "raw_mae" and options.get("outlier_threshold") is not None:
            raise ValueError("raw_mae acquisition requires outlier_threshold=None for affine raw-error weighting.")
        super().validate_cfg(**options)

    @classmethod
    def codec_provenance(cls, **options: Any) -> dict[str, Any]:
        """Declare causal sample acquisition, cold bootstrap, and the mixed-model rate contract."""
        sampling = SamplingConfig(**{key: value for key, value in options.items()
                                     if key in SamplingConfig.model_fields})
        facts = super().codec_provenance(**options)
        facts.update(
            sampling=sampling.model_dump(), sample_coordinate_policy="numpy_pcg64_sorted_choice_v1",
            sample_model="preceding_deployed_weights_or_decoder_history_bootstrap",
            sample_training_target="decoded_sample_only", sample_normalization="current_target_metadata",
            sample_availability="transmitted_simulated_current_target_sample",
            sample_acquisition="preceding_model_sample_packet",
            sample_weight_transmission="same_assumption_as_O",
            sample_rate_accounting="old_sample_all_planes_plus_new_unsampled_prefix; acquisition_at_stage_0",
            sample_replacement=True,
        )
        return facts

    def build_quantizer(
        self, x: torch.Tensor | None, si: list[HistoryVector] | None,
        initial_states: Sequence[Mapping[str, torch.Tensor]] = (),
    ) -> _SampleQuantizer:
        """Build one machine with ordinary and refinement planes; O owns its warm initialization."""
        self.c_cfg = self.c_cfg.model_copy(update={
            "num_planes": self.normal_planes + self.sampling.sample_extra_planes})
        if not self.sampling.sample_refiner:
            return super().build_quantizer(x, si, initial_states)
        assert x is None and si is not None
        self.si = si
        self.quantizer = self.quantizer_class(
            c_cfg=self.c_cfg, si_size=len(si), side_info_columns_cache=self._side_info_columns_cache,
            refinement_planes=self.sampling.sample_extra_planes,
            residual_anchor=self.sampling.sample_refiner_residual_anchor)
        if initial_states:
            self.quantizer.load_warm_start_states(initial_states)
        self._send_quantizer_state = False
        return self.quantizer

    def set_previous_codec(self, previous: _WZRoundCodec | None) -> None:
        """Retain only preceding weights; the sample will use this round's decoder-visible SI."""
        if previous is None:
            return
        available = getattr(previous.quantizer, "trained_num_planes", previous.quantizer.num_planes)
        assert available >= self.c_cfg.num_planes, (
            f"S needs {self.c_cfg.num_planes} sample planes; preceding codec trained only {available}.")
        self._previous_state = {
            name: value.detach().cpu().clone() for name, value in previous.quantizer.coding_model.state_dict().items()}
        self._previous_planes = available

    def create_r_record(self, round_id: int, client_id: int) -> SampledRecord:
        """Report the ordinary stage count even though the machine retains refinement weights."""
        record = super().create_r_record(round_id, client_id)
        record.num_planes = self.normal_planes
        return record

    def _empty_sample_fields(self) -> dict[str, Any]:
        """Return zero acquisition measurements while frozen S reuses only fitted weights."""
        return dict(
            sample_count=0, sample_num_planes=self.quantizer.trained_num_planes,
            sample_bootstrap=False, sample_format=self.sampling.sample_format,
            sample_prior_rate=0.0, sample_extra_prior_rate=0.0, sample_coder_rate=0.0,
        )

    def encode_sample_indices(
        self, bins: torch.Tensor, pilot: _SampleQuantizer, metadata: PreprocessMetadata,
    ) -> torch.Tensor | bytes:
        """Transport sample symbols directly for S; SR overrides this with rANS."""
        return bins

    def decode_sample_indices(
        self, symbols: torch.Tensor | bytes, pilot: _SampleQuantizer, metadata: PreprocessMetadata,
    ) -> torch.Tensor:
        """Recover plain sample symbols before S trains its replacement model."""
        assert isinstance(symbols, torch.Tensor)
        return symbols

    def pre_encode_training_steps(self, delta_vec: torch.Tensor) -> None:
        """Acquire a causal sample, fit its reconstruction, then restore full-vector use."""
        if self.round_name_full == "F":
            super().pre_encode_training_steps(delta_vec)
            return

        full_config, full_si = self.c_cfg, self.si
        full_encoder_history = self.quantizer.encoder_history_values
        assert len(self.encoder_training_history_values) == len(full_encoder_history), (
            "S requires aligned raw encoding and reconstructed training histories.")
        if (self.sampling.sample_fit_mode == "received_prefix_bins"
                and full_config.outlier_threshold is not None):
            raise ValueError("received-prefix fitting requires outlier_threshold=None so sample and full-vector bins match.")
        bootstrap = self._previous_state is None
        # The cold pilot trains on a decoded target with no matching client history, so it gets none; a warm pilot shares the final architecture.
        pilot_history = 0 if bootstrap else full_config.encoder_history
        assert bootstrap or self._previous_state["encoder.input_layers.0.weight"].shape[1] == 1 + pilot_history, (
            f"S preceding deployed encoder input width must be 1 + encoder_history = {1 + pilot_history}.")
        pilot = self.quantizer_class(full_config.model_copy(update={
            "warm_training": False, "num_planes": self._previous_planes or full_config.num_planes,
            "encoder_history": pilot_history}), len(full_si),
            refinement_planes=self.sampling.sample_extra_planes if self.sampling.sample_refiner else 0,
            residual_anchor=self.sampling.sample_refiner_residual_anchor)
        # Acquisition is held fixed across final-S fitting variants; only its distortion is tunable.
        pilot.fit_mode = "reencode_teacher"
        pilot.fit_encoder = True
        pilot.fit_distortion = self.sampling.sample_acquisition_distortion
        pilot.fit_final_distortion = "mse"
        if bootstrap:
            # This target is already at the decoder; no current raw target enters the bootstrap fit.
            pilot.train_model(full_si[-1].materialize(), full_si)
        else:
            pilot.coding_model.load_state_dict(self._previous_state)
            pilot.c_cfg = full_config.model_copy(update={"warm_training": False, "encoder_history": pilot_history})
            pilot.coding_model.num_planes = full_config.num_planes
            pilot.vector_size = delta_vec.numel()
            pilot.side_info_list_used = list(full_si)
            pilot.encoder_history_values = full_encoder_history
        self._previous_state = None
        self._previous_planes = None

        _, full_metadata = pilot.preprocess_x(delta_vec, skip_outliers=True)
        count = min(self.sampling.sample_size, delta_vec.numel())
        seed = (int(torch.randint(0, 2**31, ()).item()) if self.sampling.sample_coordinate_seed is None
                else self.sampling.sample_coordinate_seed)
        indices = SamplePayload(delta_vec.numel(), count, seed, b"", full_metadata).indices()
        pilot.encoder_history_values = tuple(history[indices].contiguous() for history in pilot.encoder_history_values)
        counts = [int(((indices >= part.start) & (indices < part.stop)).sum())
                  for part in full_config.norm_slices]
        occupied = [index for index, size in enumerate(counts) if size]
        factors = full_metadata.norm_factors[occupied]
        sizes = [counts[index] for index in occupied]
        boundaries = np.cumsum([0, *sizes]).tolist()
        sample_slices = tuple(slice(start, stop) for start, stop in zip(boundaries, boundaries[1:]))
        row_factors = torch.repeat_interleave(factors, torch.tensor(sizes), dim=0)
        sample_si = pilot.side_info_tensor(full_metadata)[indices].cpu()
        sample_si = sample_si * row_factors[:, :1] + row_factors[:, 1:]
        sampled_history = [HistoryVector(column) for column in sample_si.unbind(dim=1)]

        pilot.c_cfg = full_config.model_copy(update={
            "norm_slices": sample_slices, "warm_training": False, "encoder_history": pilot_history})
        pilot.vector_size = count
        pilot.normalization_factors = factors
        pilot.side_info_list_used = sampled_history
        if self.sampling.sample_format == "fp16":
            normalized, metadata = pilot.preprocess_x(delta_vec[indices])
            values = normalized.cpu().half()
            assert torch.isfinite(values).all(), "Normalized FP16 sample overflowed."
            symbols = compress_data_list(values)
            self._sample_bits = 8 * len(symbols)
            self._sample_rates = [self._sample_bits / delta_vec.numel()]
            self._sample_marginal_rate = sum(self._sample_rates)
        else:
            bins, _, metadata = pilot.encoding_process(delta_vec[indices])
            prior = PriorCalculator.compute_prior_from_network(pilot.coding_model, bins, pilot.side_info_tensor(metadata))
            code_lengths = PriorCalculator.compute_code_lengths(prior, bins, pilot.num_planes)
            self._sample_rates = (code_lengths.sum(dim=1) / delta_vec.numel()).tolist()
            if self.dump_element_metrics:
                self._sample_acquisition_bits = code_lengths.sum(dim=0).cpu()
            marginal = PriorCalculator.compute_marginal_prior(bins, pilot.bins_per_plane, pilot.num_planes)
            self._sample_marginal_rate = float(PriorCalculator.compute_code_lengths(
                marginal, bins, pilot.num_planes).sum() / delta_vec.numel())
            symbols = self.encode_sample_indices(bins, pilot, metadata)
        packet = SamplePayload(delta_vec.numel(), count, seed, symbols, metadata, self.sampling.sample_format)
        self._sample_payload = compress_data_list(packet)
        received: SamplePayload = decompress_data_list(self._sample_payload)
        noise_std = 0.0
        received_bins: torch.Tensor | None = None
        if received.format == "fp16":
            reconstruction = pilot.postprocess(decompress_data_list(received.symbols).float().flatten(), received.metadata)
            assert self.sampling.sample_noise_multiplier == 0, "Refinement-derived smoothing requires LWZQ samples."
        else:
            received_bins = self.decode_sample_indices(received.symbols, pilot, received.metadata)
            source_stages = pilot.decoding_stages_process((received_bins, received.metadata))
            reconstruction = source_stages[-1]
            stage_metrics = [record_reconstruction_metrics(delta_vec[indices], stage) for stage in source_stages]
            stage_occupied_bins = [int(torch.unique(stage_bins).numel()) for stage_bins in received_bins]
            stage_entropy = []
            for stage_bins in received_bins:
                counts = torch.bincount(stage_bins.long(), minlength=pilot.bins_per_plane).float()
                probabilities = counts[counts > 0] / counts.sum()
                stage_entropy.append(float(-(probabilities * probabilities.log2()).sum()))
            if self.sampling.sample_noise_multiplier:
                assert len(source_stages) > 1
                # Refinement RMS is decoder-visible; true sample reconstruction error is not.
                noise_std = self.sampling.sample_noise_multiplier * float(
                    ((source_stages[-1] - source_stages[-2]) / row_factors[:, 0]).square().mean().sqrt())
        if self.sampling.sample_fit_mode == "received_prefix_bins":
            assert received_bins is not None
            pilot_state = pilot.coding_model.state_dict()
            base_encoder_state = {
                name: value for name, value in pilot_state.items()
                if name.startswith(("encoder.", "binner."))
                or (name.startswith("binners.") and int(name.split(".")[1]) < self.normal_planes)
            }
            final_state = self.quantizer.coding_model.state_dict()
            assert base_encoder_state and base_encoder_state.keys() <= final_state.keys(), (
                "Acquisition and final S base encoders must have matching state keys.")
            final_state.update(base_encoder_state)
            self.quantizer.coding_model.load_state_dict(final_state)
        metrics = record_reconstruction_metrics(delta_vec[indices], reconstruction)
        if self.sampling.sample_fit_mode == "received_prefix_bins":
            assert received_bins is not None, "Received-prefix fitting requires decoded LWZQ symbols."
            self.quantizer.fit_received_prefix_bins = received_bins[:self.normal_planes].T.contiguous()
        self._sample_fields = dict(
            sample_count=count, sample_bootstrap=bootstrap, sample_format=received.format,
            sample_acquisition_distortion=self.sampling.sample_acquisition_distortion,
            sample_wmape=metrics["wmape"], sample_mape=metrics["mape"],
            sample_prior_rate=sum(self._sample_rates),
            sample_coder_rate=8.0 * (len(received.symbols) if isinstance(received.symbols, bytes)
                                     else len(compress_data_list(received.symbols))) / delta_vec.numel(),
            sample_metadata_size=compressed_size((received.vector_size, received.sample_size, received.seed, metadata)),
            sample_training_planes=self.normal_planes if self.sampling.sample_training == "prefix" else pilot.num_planes,
            sample_fit_epochs=self.sampling.sample_fit_epochs or self.quantizer.training_config().train_epochs,
            sample_training_batch_size=self.sampling.sample_fit_batch_size or self.c_cfg.train_batch_size,
            sample_training_encoder=self.sampling.sample_train_encoder,
            sample_training_prior=self.sampling.sample_train_prior,
            sample_training_backbones=self.sampling.sample_train_backbones,
            sample_training_hard_inputs=self.sampling.sample_hard_inputs,
            sample_fit_mode=self.sampling.sample_fit_mode,
            sample_final_distortion=self.sampling.sample_final_distortion,
            sample_noise_std=noise_std,
        )
        if self.sampling.sample_acquisition_distortion == "raw_mae":
            self._sample_fields["sample_acquisition_weight_source"] = (
                "baseline_fit_target_norm_factors_and_raw_mean_abs")
        if self.sampling.sample_final_distortion == "raw_mae":
            self._sample_fields["sample_final_distortion_weight_source"] = (
                "received_norm_factors_and_decoded_teacher_raw_mean_abs")
        elif self.sampling.sample_final_distortion == "mae":
            self._sample_fields["sample_final_distortion_weight_source"] = "decoded_teacher_normalized_mean_abs"
        if received.format == "lwzq":
            self._sample_fields |= dict(
                sample_num_planes=pilot.num_planes,
                sample_stage_wmape=[metric["wmape"] for metric in stage_metrics],
                sample_stage_occupied_bins=stage_occupied_bins,
                sample_stage_marginal_entropy_bps=stage_entropy,
                sample_stage_prior_rate=list(self._sample_rates),
                sample_extra_prior_rate=sum(self._sample_rates[self.normal_planes:]),
            )

        self.c_cfg = full_config.model_copy(update={"norm_slices": sample_slices})
        self.quantizer.c_cfg = self.c_cfg
        self.quantizer.normalization_factors = factors
        self.quantizer.fit_planes = self.normal_planes if self.sampling.sample_training == "prefix" else None
        self._configure_sample_fit()
        if self.sampling.sample_final_distortion == "raw_mae":
            assert received.format == "lwzq" and received_bins is not None
            final_scales = torch.repeat_interleave(
                received.metadata.norm_factors[:, :1], torch.tensor(sizes), dim=0)
            assert final_scales.shape == reconstruction.reshape(-1, 1).shape
            self.quantizer._fit_final_row_scales = final_scales
            self.quantizer._fit_final_mae_denominator = max(
                float(reconstruction.float().abs().mean()), torch.finfo(torch.float32).tiny)
        fit_config = self.quantizer.training_config()
        self._sample_fields |= dict(sample_fit_lr=fit_config.lr, sample_fit_tau=fit_config.tau)
        self.quantizer.fit_noise_std = noise_std
        self.si = sampled_history
        self.quantizer.encoder_history_values = tuple(
            history.materialize()[indices].contiguous().to(torch.float32)
            for history in self.encoder_training_history_values)
        try:
            super().pre_encode_training_steps(reconstruction)
        finally:
            self.quantizer.encoder_history_values = full_encoder_history

        self.si = full_si
        self.c_cfg = full_config.model_copy(update={"num_planes": self.normal_planes})
        self.quantizer.c_cfg = self.c_cfg
        self.quantizer.coding_model.num_planes = self.normal_planes
        self.quantizer.vector_size = delta_vec.numel()
        self.quantizer.side_info_list_used = list(full_si)
        self.quantizer.normalization_factors = None
        self.quantizer.quantizer_prior_stage_rates = self.quantizer.quantizer_prior_stage_rates[:self.normal_planes]
        self.quantizer.sample_indices = received.indices()
        self.quantizer.sample_reconstruction = reconstruction
        self._ordinary_mask = torch.ones(delta_vec.numel(), dtype=torch.bool)
        self._ordinary_mask[self.quantizer.sample_indices] = False
        self._side_info_columns_cache.clear()

    def _account_sample_priors(
        self, delta_vec: torch.Tensor, payload: dict[str, Any], record: SampledRecord,
    ) -> None:
        """Evaluate full-vector priors, then replace sampled coordinates with acquisition costs."""
        if self._sample_payload is None:
            return
        bins, metadata = payload["payload_content"]
        indices = (self.quantizer.sample_indices if self._ordinary_mask is not None
                   else decompress_data_list(self._sample_payload).indices())
        assert indices is not None and self._quantizer_prior_model is not None
        side_info = self.quantizer.side_info_tensor(metadata)
        prior = PriorCalculator.compute_prior_from_network(self._quantizer_prior_model, bins, side_info)
        code_lengths = PriorCalculator.compute_code_lengths(prior, bins, self.normal_planes)
        normal_rates = code_lengths.mean(dim=1).tolist()
        replaced = ((code_lengths[:, indices].sum(dim=1) / delta_vec.numel()).tolist()
                    if self._ordinary_mask is not None else [0.0] * self.normal_planes)

        adjusted = code_lengths.clone()
        if self._ordinary_mask is not None:
            adjusted[:, indices] = 0
        acquisition_bits = self._sample_acquisition_bits
        adjusted[0, indices] += (
            sum(self._sample_rates) * delta_vec.numel() / indices.numel()
            if acquisition_bits is None else acquisition_bits.to(adjusted))
        rates = adjusted.mean(dim=1).tolist()
        record.quantizer_prior_stage_rates = rates
        record.quantizer_prior_rate = sum(rates)

        native_prior = PriorCalculator.compute_prior_from_network(self.quantizer.coding_model, bins, side_info)
        native_lengths = PriorCalculator.compute_code_lengths(native_prior, bins, self.normal_planes)
        retrained = (native_lengths[:, indices].sum(dim=1) / delta_vec.numel()).tolist()
        if self._ordinary_mask is not None:
            native_lengths[:, indices] = 0
        native_lengths[0, indices] += (
            sum(self._sample_rates) * delta_vec.numel() / indices.numel()
            if acquisition_bits is None else acquisition_bits.to(native_lengths))
        record.server_si_prior_rate = float(native_lengths.mean(dim=1).sum())

        if self._ordinary_mask is not None:
            ordinary_bins = bins[:, self._ordinary_mask]
            marginal_rate = 0.0
            if ordinary_bins.shape[1]:
                marginal = PriorCalculator.compute_marginal_prior(
                    ordinary_bins, self.c_cfg.bins_per_plane, self.normal_planes)
                marginal_rate = float(PriorCalculator.compute_code_lengths(
                    marginal, ordinary_bins, self.normal_planes).sum() / delta_vec.numel())
            record.marginal_rate = marginal_rate + self._sample_marginal_rate
            if not self.uses_rans:
                payload["payload_content"] = (ordinary_bins, metadata)
        else:
            assert record.marginal_rate is not None
            record.marginal_rate += self._sample_marginal_rate
        artifact = record.element_metrics
        if artifact is not None and artifact.include_arrays:
            artifact.bits = adjusted.cpu()
        record.update_record_fields(
            normal_quantizer_prior_stage_rates=normal_rates, replaced_sample_prior_stage_rates=replaced,
            retrained_sample_prior_stage_rates=retrained,
        )

    def get_encod_payload(self, delta_vec: torch.Tensor, record: SampledRecord) -> dict[str, Any]:
        """Use shared packet integration with S's simulated acquisition and sample replacement."""
        payload = super().get_encod_payload(delta_vec, record)
        if record.normal_quantizer_prior_stage_rates is None:
            record.update_record_fields(
                normal_quantizer_prior_stage_rates=list(record.quantizer_prior_stage_rates or ()),
                replaced_sample_prior_stage_rates=[0.0] * self.normal_planes,
                retrained_sample_prior_stage_rates=[0.0] * self.normal_planes,
            )
        return payload

    def release_round_resources(self) -> None:
        """Drop the acquired sample at this round boundary; F reuses only the deployed machine."""
        super().release_round_resources()
        self._sample_rates.clear()
        self._sample_marginal_rate = 0.0
        self.encoder_training_history_values = ()


class SampledRansRoundCodec(_SampleReplacementRansMixin, SampledRoundCodec):
    """Practical sampled codec with conditional rANS: acquisition uses the preceding deployed model and ordinary symbols use the newly fitted model."""

    round_name: ClassVar[str] = "SR"
    transport_prior_access: ClassVar[Access] = Access.SERVER_ONLY
    uses_rans: ClassVar[bool] = True
    _sample_bits: int = 0
    _sample_extra_bits: int = 0
    _sample_overhead_bits: int = 0

    @staticmethod
    def _pilot_prior(pilot: _SampleQuantizer, metadata: PreprocessMetadata) -> ConditionalPrior:
        side_info = pilot.side_info_tensor(metadata)

        def prior(decoded: torch.Tensor, stage: int) -> torch.Tensor:
            context = torch.zeros((pilot.num_planes, decoded.shape[1]), dtype=decoded.dtype)
            context[:decoded.shape[0]] = decoded.cpu()
            return PriorCalculator.compute_prior_from_network(pilot.coding_model, context, side_info)[stage]

        return prior

    def encode_sample_indices(
        self, bins: torch.Tensor, pilot: _SampleQuantizer, metadata: PreprocessMetadata,
    ) -> bytes:
        """Code all sample planes; measure the refinement's stream growth separately."""
        config = RansConfig(lanes=min(self.sampling.sample_rans_lanes, bins.shape[1]),
                            precision=self.rans_config.precision)
        prior = self._pilot_prior(pilot, metadata)
        payload = encode(bins, prior, config)
        prefix = encode(bins[:self.normal_planes], prior, config)
        self._sample_bits = 8 * len(payload)
        self._sample_extra_bits = 8 * (len(payload) - len(prefix))
        self._sample_overhead_bits = 8 * (HEADER.size + 4 * config.lanes)
        return payload

    def decode_sample_indices(
        self, symbols: torch.Tensor | bytes, pilot: _SampleQuantizer, metadata: PreprocessMetadata,
    ) -> torch.Tensor:
        """Recover sample symbols using the preceding machine before it is retired."""
        assert isinstance(symbols, bytes)
        return decode(symbols, self._pilot_prior(pilot, metadata))

    def get_encod_payload(self, delta_vec: torch.Tensor, record: SampledRecord) -> dict[str, Any]:
        """Expose the inner sample rANS refinement and header costs separately."""
        payload = super().get_encod_payload(delta_vec, record)
        size = delta_vec.numel()
        if self.sampling.sample_format == "lwzq" or self._ordinary_mask is None:
            record.update_record_fields(
                sample_extra_coder_rate=self._sample_extra_bits / size,
                sample_coder_overhead_rate=self._sample_overhead_bits / size,
            )
        return payload

    def release_round_resources(self) -> None:
        """Keep sample transport costs from leaking into frozen-round records."""
        super().release_round_resources()
        self._sample_bits = self._sample_extra_bits = self._sample_overhead_bits = 0
