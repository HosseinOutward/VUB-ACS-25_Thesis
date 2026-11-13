"""Check the client-history ring and the encoder-only history input of the WZ quantizer."""

import pytest
import torch

from FL_code.cancer_protocol.history import HistoryVector, RawClientHistory
from FL_code.cancer_protocol.wz_quantizer import DedupedWZQuantizerCancer, WZcfgQuant

SIZE = 128
SLICES = (slice(0, 50), slice(50, SIZE))


def _quantizer(history: int = 5, **options: object) -> DedupedWZQuantizerCancer:
    config = WZcfgQuant(
        bins_per_plane=2, num_planes=2, hidden_dim=8, layers=1, encoder_history=history,
        norm_slices=SLICES, **options,
    )
    return DedupedWZQuantizerCancer(c_cfg=config, si_size=2)


def test_raw_client_history_ring() -> None:
    """Return chronological views, overwrite the oldest when full, and tolerate short histories."""
    ring = RawClientHistory(capacity=3)
    assert ring.latest(7, 3) == () and ring.count(7) == 0
    for value in range(5):
        ring.commit(0, torch.full((SIZE,), float(value)))
    ring.commit(1, torch.full((SIZE,), 9.0))
    assert [v[0].item() for v in ring.latest(0, 3)] == [2.0, 3.0, 4.0]
    assert [v[0].item() for v in ring.latest(0, 2)] == [3.0, 4.0]
    assert [v[0].item() for v in ring.latest(1, 3)] == [9.0]
    assert ring.count(0) == 5
    with pytest.raises(AssertionError, match="vector size"):
        ring.commit(2, torch.zeros(SIZE + 1))


@pytest.mark.parametrize("available", [0, 2, 5])
def test_preprocess_x_history_columns(available: int) -> None:
    """Supplied history fills the last columns using the target's factors; the rest stay zero."""
    torch.manual_seed(0)
    target = torch.randn(SIZE) * 3 + 1
    history = tuple(torch.randn(SIZE) for _ in range(available))
    plain = _quantizer(history=0)
    expected_target, _ = plain.preprocess_x(target)

    quantizer = _quantizer()
    quantizer.encoder_history_values = history
    originals = [value.clone() for value in history]
    prepared, metadata = quantizer.preprocess_x(target)
    assert prepared.shape == (SIZE, 6)
    assert torch.equal(prepared[:, :1], expected_target)
    assert not prepared[:, 1:6 - available].any()
    for offset, value in enumerate(history):
        expected = value.clone()
        for (scale, center), vector_slice in zip(metadata.norm_factors.tolist(), SLICES, strict=True):
            expected[vector_slice] = (expected[vector_slice] - center) / scale
        torch.testing.assert_close(prepared[:, 6 - available + offset].cpu(), expected)
        assert torch.equal(value, originals[offset])


def test_history_end_to_end() -> None:
    """Train, encode and decode with encoder-only history; the decoder never sees it."""
    if not torch.cuda.is_available():
        pytest.skip("The shared training loop is CUDA-only")
    torch.manual_seed(0)
    quantizer = _quantizer(history=2, train_epochs=40, train_sample_size=SIZE, quantizer_train_repeats=1,
        max_training_attempts=20)
    quantizer.encoder_history_values = (torch.randn(SIZE), torch.randn(SIZE))
    side_info = [HistoryVector(torch.randn(SIZE)) for _ in range(2)]
    delta = torch.randn(SIZE)
    quantizer.train_model(delta, side_info)
    bins, _, metadata = quantizer.encoding_process(delta)
    assert bins.shape == (2, SIZE)
    assert quantizer.decoding_stages_process((bins, metadata)).shape == (2, SIZE)
