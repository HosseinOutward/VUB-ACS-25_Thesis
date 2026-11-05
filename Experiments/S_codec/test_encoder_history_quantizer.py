from __future__ import annotations

import pytest
import torch
from torch import nn

from FL_code.cancer_protocol.wz_quantizer import (
    WZcfgQuant,
    WZQuantizerCancer,
    new_rnn_model,
    unique_row_groups,
)


def _quantizer(history: int = 0) -> WZQuantizerCancer:
    config = WZcfgQuant(
        bins_per_plane=2, num_planes=1, norm_slices=(slice(0, 4),),
        encoder_history=history, hidden_dim=8, layers=1,
    )
    return WZQuantizerCancer(config, si_size=1)


def test_encoder_history_widens_only_the_encoder_and_changes_its_input() -> None:
    torch.manual_seed(9)
    quantizer = _quantizer(2)
    assert quantizer.coding_model.encoder.input_dim == 3
    assert quantizer.coding_model.reconstructor.out_features == 1
    assert quantizer.coding_model.copy_for_prior_retraining().conditionalRNN.input_dim == 3

    target = torch.tensor([0.0, 1.0, 2.0, 3.0])
    quantizer.encoder_history_values = (
        torch.tensor([1.0, 2.0, 3.0, 4.0]), torch.tensor([-1.0, 2.0, 1.0, 7.0]),
    )
    first, _ = quantizer.preprocess_x(target)
    quantizer.encoder_history_values = (quantizer.encoder_history_values[0], torch.zeros(4))
    second, _ = quantizer.preprocess_x(target)
    assert first.shape == second.shape == (4, 3)
    assert torch.equal(first[:, :1], second[:, :1])
    assert not torch.equal(
        quantizer.coding_model.encoder(first.cpu().unsqueeze(1)),
        quantizer.coding_model.encoder(second.cpu().unsqueeze(1)),
    )


def test_encoder_history_uses_current_target_normalization_at_float32_precision() -> None:
    quantizer = _quantizer(1)
    target = torch.tensor([0.1, 1.0, 3.0, 9.0], dtype=torch.float32)
    history = torch.tensor([2.0**-20, 1.0 / 3, 5.0, 11.0], dtype=torch.float32)
    quantizer.encoder_history_values = (history,)
    prepared, metadata = quantizer.preprocess_x(target)
    scale, center = metadata.norm_factors[0].tolist()
    expected = (history - center) / scale
    assert prepared.dtype == torch.float32
    assert torch.equal(prepared[:, 1].cpu(), expected)


def test_history_normalization_streams_across_layer_and_chunk_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    import FL_code.cancer_protocol.wz_quantizer as wz_quantizer

    monkeypatch.setattr(wz_quantizer, "_CHUNK_ELEMENTS", 3)
    quantizer = WZQuantizerCancer(WZcfgQuant(
        bins_per_plane=2, num_planes=1, norm_slices=(slice(0, 4), slice(4, 8)),
        encoder_history=1,
    ), si_size=1)
    target = torch.tensor([0.0, 1.0, 2.0, 3.0, 10.0, 12.0, 14.0, 16.0], dtype=torch.float32)
    history = torch.tensor([1.0, 4.0, 5.0, 2.0, 13.0, 15.0, 10.0, 20.0], dtype=torch.float32)
    quantizer.encoder_history_values = (history,)
    prepared, metadata = quantizer.preprocess_x(target)
    expected = torch.empty_like(history)
    for index, value_slice in enumerate((slice(0, 4), slice(4, 8))):
        scale, center = metadata.norm_factors[index].tolist()
        expected[value_slice] = (history[value_slice] - center) / scale
    torch.testing.assert_close(prepared[:, 1].cpu(), expected)


def test_history_is_required_and_row_aligned() -> None:
    quantizer = _quantizer(1)
    with pytest.raises(AssertionError, match="requires exactly 1"):
        quantizer.preprocess_x(torch.arange(4, dtype=torch.float32))
    quantizer.encoder_history_values = (torch.arange(3, dtype=torch.float32),)
    with pytest.raises(AssertionError, match="one-dimensional with 4 rows"):
        quantizer.preprocess_x(torch.arange(4, dtype=torch.float32))


def test_legacy_preprocess_stays_scalar_and_empty_history() -> None:
    quantizer = _quantizer()
    prepared, _ = quantizer.preprocess_x(torch.arange(4, dtype=torch.float32))
    assert prepared.shape == (4, 1)
    assert quantizer.encoder_history_values == ()


class _FixedOutputModel(nn.Module):
    num_planes = 1

    def forward(
        self, x: torch.Tensor, side_info: torch.Tensor, tau: float = 1.0,
        force_prior_softmax: bool = False,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
        zeros = torch.zeros((x.shape[0], 1), device=x.device)
        symbols = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
        probabilities = torch.ones((x.shape[0], 2), device=x.device) / 2
        return [zeros], [symbols], [probabilities], [probabilities]


def test_training_distortion_uses_only_target_column() -> None:
    config = WZcfgQuant(bins_per_plane=2, num_planes=1, norm_slices=(slice(0, 2),))
    model = _FixedOutputModel()
    target = torch.tensor([[1.0], [2.0]])
    first = torch.cat((target, torch.tensor([[0.0], [0.0]])), dim=1)
    second = torch.cat((target, torch.tensor([[1e6], [-1e6]])), dim=1)
    args = (torch.zeros((2, 1)), 0, config, None, 1.0, torch.Generator().manual_seed(0))
    loss_one = WZQuantizerCancer.compute_loss(model, (first,), *args)
    loss_two = WZQuantizerCancer.compute_loss(model, (second,), *args)
    assert torch.equal(loss_one, loss_two)


def test_deduplication_keys_include_encoder_history_columns() -> None:
    first = torch.tensor([[0.0, 1.0], [0.0, 2.0]], dtype=torch.float32)
    representatives, inverse, collisions = unique_row_groups((first,), 24)
    assert representatives.numel() == 2
    assert inverse.unique().numel() == 2
    assert collisions.numel() == 0


def test_new_rnn_model_keeps_decoder_scalar_and_default_prior_encoder_width() -> None:
    widened = new_rnn_model(1, 2, 3, False, 8, 1, encoder_input_dim=4)
    prior = new_rnn_model(1, 2, 3, False, 8, 1)
    assert widened.encoder.input_dim == 4
    assert widened.reconstructor.out_features == 1
    assert prior.encoder.input_dim == 1
    assert prior.conditionalRNN.input_dim == 5


def test_history_config_requires_strict_nonnegative_integer() -> None:
    with pytest.raises(ValueError):
        WZcfgQuant(bins_per_plane=2, num_planes=1, encoder_history=-1)
    with pytest.raises(ValueError):
        WZcfgQuant(bins_per_plane=2, num_planes=1, encoder_history=1.0)
