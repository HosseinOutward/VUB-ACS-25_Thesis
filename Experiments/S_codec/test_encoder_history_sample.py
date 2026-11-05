"""Exercise sampled fitting with reconstructed contexts after scalar-parent acquisition."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from FL_code.FL_core.utils import decompress_data_list
from FL_code.cancer_protocol.brent_wz_models import EncoderDecoderLayeredRNN
from FL_code.cancer_protocol.history import HistoryVector
from FL_code.cancer_protocol.sampled_codec import SamplePayload, SampledRansRoundCodec


@pytest.mark.skipif(not torch.cuda.is_available(), reason="The quantizer training loop requires CUDA.")
def test_sr_fits_with_reconstructed_history_but_keeps_raw_inference_history(monkeypatch: pytest.MonkeyPatch) -> None:
    """S's scalar-parent pilot sees raw context; teacher fitting sees server reconstructions."""
    torch.manual_seed(314)
    size = 2048
    target = torch.randn(size)
    raw_history = target * 0.8 + 0.1 * torch.randn(size)
    reconstructed_history = target + 0.05 * torch.randn(size)
    decoder_history = [HistoryVector(reconstructed_history)]
    codec = SampledRansRoundCodec(dict(
        bins_per_plane=2, num_planes=1, encoder_history=1, sd_slices=(slice(0, size),),
        sample_size=512, sample_extra_planes=0, sample_rans_lanes=8, rans_lanes=8,
        hidden_dim=8, layers=1, shared_heads=False, train_epochs=1, train_sample_size=2048,
        train_batch_size=512, quantizer_train_repeats=1, max_training_attempts=8,
        prior_train_repeats=1, prior_retrain_epochs=1, sample_fit_epochs=1,
        sample_fit_batch_size=512, mixed_precision=False, deduplicate_training=False,
    ), "SR")
    codec.build_quantizer(None, decoder_history)
    codec.quantizer.encoder_history_values = (raw_history,)
    codec.encoder_training_history_values = (HistoryVector(reconstructed_history + 0.3),)
    scalar_parent = EncoderDecoderLayeredRNN(
        input_dim=1, side_info_size=1, bins_per_plane=2, num_planes=1,
        layers=1, hidden_dim=8, shared_encoder=False, shared_decoder=False,
        encoder_input_dim=1,
    )
    codec.set_previous_codec(SimpleNamespace(quantizer=SimpleNamespace(
        num_planes=1, coding_model=scalar_parent, trained_num_planes=1)))

    captured_training_history: list[tuple[torch.Tensor, ...]] = []
    train_model = codec.quantizer.train_model

    def capture_training_history(*args: object, **kwargs: object) -> None:
        captured_training_history.append(codec.quantizer.encoder_history_values)
        train_model(*args, **kwargs)

    monkeypatch.setattr(codec.quantizer, "train_model", capture_training_history)
    codec.pre_encode_training_steps(target)
    assert codec.quantizer.coding_model.encoder.input_layers[0].in_features == 2
    assert len(codec.quantizer.encoder_history_values) == 1
    packet: SamplePayload = decompress_data_list(codec._sample_payload)
    assert not hasattr(packet, "encoder_history_payload")
    assert len(captured_training_history) == 1
    assert torch.equal(captured_training_history[0][0], (reconstructed_history + 0.3)[packet.indices()])
    assert torch.equal(codec.quantizer.encoder_history_values[0], raw_history)
    bins, _, metadata = codec.quantizer.encoding_process(target)
    codec._oracle_full_si_prior_model = codec.quantizer.coding_model.copy_for_prior_retraining()
    transported = codec.encode_staged_indices(bins, metadata)
    decoded_bins = codec.decode_staged_indices(transported, metadata)

    assert torch.equal(decoded_bins[:, codec._ordinary_mask], bins[:, codec._ordinary_mask])
    codec.release_round_resources()
    assert codec.encoder_training_history_values == ()
