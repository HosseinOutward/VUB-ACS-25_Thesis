"""Exactness tests for per-stage prior reuse during rANS rate accounting."""
from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from FL_code.FL_core.codec import Access
from FL_code.cancer_protocol.bin_coder.rans_coder import HEADER, RansConfig, decode, encode
from FL_code.cancer_protocol.bin_coder.rans_mixin import RansRoundMixin
from FL_code.cancer_protocol.brent_wz_models import EncoderDecoderLayeredRNN
from FL_code.cancer_protocol.prior_code import DedupedPriorCalculator, PriorCalculator
from FL_code.cancer_protocol.round_codecs import PriorEvaluation
from FL_code.cancer_protocol.wz_quantizer import PreprocessMetadata


class RansHarness(RansRoundMixin):
    """Provide real prior models and SI to the production rANS mixin methods."""

    def __init__(
        self, evaluations: dict[Access, PriorEvaluation], planes: int, lanes: int,
        transport_access: Access, prior_calculator: type[PriorCalculator],
    ) -> None:
        self.evaluations = evaluations
        self.quantizer = SimpleNamespace(num_planes=planes, prior_calculator=prior_calculator)
        self.rans_config = RansConfig(lanes=lanes)
        self.transport_prior_access = transport_access

    def prior_evaluations(self, metadata: PreprocessMetadata) -> dict[Access, PriorEvaluation]:
        return self.evaluations


def reference_encode(
    codec: RansHarness, bins: torch.Tensor, metadata: PreprocessMetadata,
) -> tuple[dict[Access, bytes], dict[Access, tuple[float, list[float], float]]]:
    """Reproduce the former repeated-prior implementation as an equality oracle."""
    accesses = {Access.SERVER_ONLY, codec.transport_prior_access}
    payloads = {
        access: encode(bins, codec._rans_prior(metadata, access), codec.rans_config)
        for access in accesses
    }
    metrics: dict[Access, tuple[float, list[float], float]] = {}
    overhead_bits = 8 * (HEADER.size + 4 * codec.rans_config.lanes)
    for access, payload in payloads.items():
        prior = codec._rans_prior(metadata, access)
        prefix_bits = [
            8 * len(encode(bins[:stage], prior, codec.rans_config)) - overhead_bits
            for stage in range(1, bins.shape[0])
        ] + [8 * len(payload) - overhead_bits]
        stage_bits = [
            current - previous
            for current, previous in zip(prefix_bits, (0, *prefix_bits[:-1]), strict=True)
        ]
        positions = bins.shape[1]
        stage_rates = [
            (bits + (overhead_bits if stage == 0 else 0)) / positions
            for stage, bits in enumerate(stage_bits)
        ]
        metrics[access] = sum(stage_rates), stage_rates, overhead_bits / positions
    return payloads, metrics


def make_codec_and_bins(
    *, planes: int, positions: int, lanes: int, temporal: bool, deduped: bool,
) -> tuple[RansHarness, torch.Tensor]:
    generator = torch.Generator().manual_seed(31415 + planes + positions)
    bins = torch.randint(0, 4, (planes, positions), generator=generator, dtype=torch.uint8)
    side_info = torch.randn(positions, 3, generator=generator)
    if deduped:
        # Repeated symbols with distinct and repeated SI exercise grouping under each masked prefix.
        bins = bins[:, torch.arange(positions) % 11]
        side_info = side_info[torch.arange(positions) % 7]
    server_model = EncoderDecoderLayeredRNN(
        input_dim=2, side_info_size=3, bins_per_plane=4, num_planes=planes,
        layers=2, hidden_dim=8, shared_priors=False,
    ).eval()
    temporal_model = EncoderDecoderLayeredRNN(
        input_dim=2, side_info_size=3, bins_per_plane=4, num_planes=planes,
        layers=2, hidden_dim=8, shared_priors=True,
    ).eval()
    evaluations = {
        Access.SERVER_ONLY: PriorEvaluation(server_model, side_info),
        Access.TEMPORAL_TOO: PriorEvaluation(temporal_model, side_info + 0.17),
    }
    codec = RansHarness(
        evaluations, planes, lanes,
        Access.TEMPORAL_TOO if temporal else Access.SERVER_ONLY,
        DedupedPriorCalculator if deduped else PriorCalculator,
    )
    return codec, bins


@pytest.mark.parametrize("planes,positions,lanes", [(3, 37, 8), (2, 23, 7), (4, 41, 13)])
@pytest.mark.parametrize("temporal,deduped", [(False, False), (True, False), (False, True), (True, True)])
def test_prior_reuse_preserves_bytes_stage_rates_and_decode(
    planes: int, positions: int, lanes: int, temporal: bool, deduped: bool,
) -> None:
    """Reuse masked-stage priors without changing either access's stream or reported rates."""
    codec, bins = make_codec_and_bins(
        planes=planes, positions=positions, lanes=lanes, temporal=temporal, deduped=deduped)
    metadata = None
    with torch.inference_mode():
        expected_payloads, expected_metrics = reference_encode(codec, bins, metadata)
        actual_payload = codec.encode_staged_indices(bins, metadata)
    assert codec._rans_payloads == expected_payloads
    assert codec._rans_metrics == expected_metrics
    assert actual_payload == expected_payloads[codec.transport_prior_access]
    decoded = codec.decode_staged_indices(actual_payload, metadata)
    assert torch.equal(decoded, bins.long())


@pytest.mark.parametrize("temporal", [False, True])
def test_prior_reuse_calls_calculator_once_per_stage_and_access(temporal: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each distinct SI access evaluates each masked-stage prior once, not once per prefix."""
    codec, bins = make_codec_and_bins(
        planes=3, positions=37, lanes=8, temporal=temporal, deduped=True)
    calculator = codec.quantizer.prior_calculator
    original: Callable[..., torch.Tensor] = calculator.compute_prior_from_network
    calls = 0

    def counted(*args: Any, **kwargs: Any) -> torch.Tensor:
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(calculator, "compute_prior_from_network", counted)
    with torch.inference_mode():
        codec.encode_staged_indices(bins, None)
    distinct_accesses = len({Access.SERVER_ONLY, codec.transport_prior_access})
    assert calls == bins.shape[0] * distinct_accesses
