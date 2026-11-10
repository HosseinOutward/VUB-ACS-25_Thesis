from __future__ import annotations

import types

import pytest
import torch
from torch import nn

from FL_code.FL_core.utils import OutlierMetadata, PreprocessMetadata
from FL_code.cancer_protocol.wz_quantizer import WZcfgQuant, WZQuantizerCancer


def _quantizer(**options: object) -> WZQuantizerCancer:
    config = WZcfgQuant(
        bins_per_plane=2, num_planes=2, norm_slices=(slice(0, 8),),
        marginal_loss=True, hidden_dim=8, layers=1, **options,
    )
    return WZQuantizerCancer(config, si_size=0)


class _ValidationModel(nn.Module):
    def __init__(self, planes: int = 2) -> None:
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.num_planes = planes
        self.bins_per_plane = 2
        self.received_si: torch.Tensor | None = None

    def encode(self, x: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        symbols = x[:, 0].long().clamp(0, 1)
        bins = [torch.zeros_like(symbols), symbols]
        return bins[:self.num_planes], [torch.nn.functional.one_hot(v, 2).float() for v in bins[:self.num_planes]]

    def decode(self, codes: list[torch.Tensor], y: torch.Tensor) -> list[torch.Tensor]:
        self.received_si = y.detach().clone()
        outputs = [y[:, :1] * 0, y[:, 1:2]]
        return outputs[:self.num_planes]

    def get_priors(
        self, codes: list[torch.Tensor], y: torch.Tensor, force_softmax: bool = False,
    ) -> list[torch.Tensor]:
        return [torch.full((y.shape[0], 2), 0.5, device=y.device) for _ in codes]


def test_zero_default_keeps_training_selection_hooks_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    quantizer = _quantizer()
    x_raw = torch.arange(8, dtype=torch.float32)
    x_prep, metadata = quantizer.preprocess_x(x_raw)
    monkeypatch.setattr(quantizer, "normalize_side_info_tensor", lambda *_: torch.zeros((8, 1)))
    observed: dict[str, object] = {}

    def fit(x: torch.Tensor, side_info: torch.Tensor) -> None:
        observed.update(rows=x.shape[0], selection=quantizer.selection_metric, sampler=quantizer.training_index_sampler)

    monkeypatch.setattr(quantizer, "_fit_prepared", fit)
    quantizer.train_model(x_raw, None)
    assert observed == {"rows": 8, "selection": None, "sampler": None}


def test_validation_sampler_excludes_fixed_rows_and_scores_initial_interval_and_final(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    quantizer = _quantizer(heldout_rd_samples=4, heldout_rd_every=2)
    quantizer.c_cfg.train_epochs = 5
    x_raw = torch.arange(8, dtype=torch.float32)
    monkeypatch.setattr(quantizer, "normalize_side_info_tensor", lambda *_: torch.zeros((8, 1)))
    scores: list[int] = []

    def fake_score(*args: object) -> float:
        scores.append(1)
        return 1.0

    monkeypatch.setattr(quantizer, "_heldout_rd_score", fake_score)
    observed: dict[str, object] = {}

    def fit(x: torch.Tensor, side_info: torch.Tensor) -> None:
        sampler = quantizer.training_index_sampler
        assert sampler is not None
        sampled = sampler(256).cpu()
        heldout = torch.randperm(8, generator=torch.Generator().manual_seed(0))[:4]
        assert not torch.isin(sampled, heldout).any()
        callback = quantizer.selection_metric
        assert callback is not None
        model = quantizer.coding_model
        observed["scores"] = [callback(model, epoch) for epoch in (-1, 0, 1, 4)]
        quantizer.training_provenance = {}
        quantizer.fit_selection_epoch = 4
        quantizer.fit_selection_score = 1.0

    monkeypatch.setattr(quantizer, "_fit_prepared", fit)
    quantizer.train_model(x_raw, None)
    assert len(scores) == 3
    assert observed["scores"] == [1.0, float("inf"), 1.0, 1.0]
    assert quantizer.training_index_sampler is None and quantizer.selection_metric is None
    assert quantizer.training_provenance["heldout_rd"]["selected_epoch"] == 4


def test_heldout_score_uses_raw_layer_affines_native_si_and_deployed_plane_prefix() -> None:
    quantizer = WZQuantizerCancer(WZcfgQuant(
        bins_per_plane=2, num_planes=4, norm_slices=(slice(0, 2), slice(2, 4)),
        marginal_loss=True, hidden_dim=8, layers=1,
    ), si_size=0)
    quantizer.vector_size = 4
    quantizer.heldout_rd_num_planes = 2
    model = _ValidationModel(planes=4)
    inputs = torch.tensor([[0.0], [1.0], [0.0], [1.0]])
    native_si = torch.tensor([[0.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 1.0]])
    raw_target = torch.tensor([10.0, 20.0, 100.0, 200.0])
    factors = torch.tensor([[10.0, 10.0], [10.0, 10.0], [100.0, 100.0], [100.0, 100.0]])
    metadata = PreprocessMetadata(
        norm_factors=torch.tensor([[10.0, 10.0], [100.0, 100.0]]),
        outliers=OutlierMetadata((), None, torch.zeros(0, dtype=torch.bool).numpy()),
    )

    score = quantizer._heldout_rd_score(
        model, inputs, native_si, raw_target, factors, torch.zeros(4), None, rate_weight=5.0,
    )
    assert model.num_planes == 4
    assert model.received_si is not None and torch.equal(model.received_si, native_si)
    # Stage zero has 33.3% WMAPE; stage one reconstructs the heldout raw target exactly.
    assert score == pytest.approx((100 * 110 / 330) / 2 + 5 * 2)


def test_heldout_score_rejects_nonimproving_refinement_stage() -> None:
    quantizer = _quantizer()
    model = _ValidationModel()
    model.decode = types.MethodType(lambda self, codes, y: [torch.zeros_like(y[:, :1])] * 2, model)
    target = torch.ones(4)
    factors = torch.tensor([[1.0, 0.0]] * 4)
    metadata = PreprocessMetadata(torch.tensor([[1.0, 0.0]]), OutlierMetadata((), None, torch.zeros(0, dtype=torch.bool).numpy()))
    score = quantizer._heldout_rd_score(
        model, torch.zeros((4, 1)), torch.zeros((4, 2)), target, factors,
        torch.zeros(4), None, rate_weight=5.0,
    )
    assert score == float("inf")


def test_heldout_config_is_strict_and_bounded() -> None:
    with pytest.raises(ValueError):
        _quantizer(heldout_rd_samples=-1)
    with pytest.raises(ValueError):
        _quantizer(heldout_rd_every=0)
