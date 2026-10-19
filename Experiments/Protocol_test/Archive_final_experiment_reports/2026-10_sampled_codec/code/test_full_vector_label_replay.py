"""Exercise retained S replay through real preprocessing, networks and rANS."""

import json
from pathlib import Path

import pytest
import torch

from . import full_vector_label_diagnostic as diagnostic
from .full_vector_label_diagnostic import LabelDiagnosticPlan, evaluate
from .sampled_plane_sweep import _MeasuredSampleCodec
from FL_code.cancer_protocol.test_sampled_codec import FitInputs, fits, make_codec
from FL_code.FL_core.explicit_cache import PickleCodec, content_hash


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Replay uses the source CUDA fitting device.")
def test_saved_full_s_fit_codes_every_coordinate_without_sample_replacement(
    tmp_path: Path, fits: list[FitInputs], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only fitting is stubbed; replay must preserve weights, reproduce joint CE and charge acquisition once."""
    codec, target, history = make_codec(_MeasuredSampleCodec, samples=64, refiner=True)
    source_record = codec.create_r_record(5, 0)
    source_record.model_size = target.numel()
    codec.pre_encode_training_steps(target)
    acquisition = codec.quantizer.sample_reconstruction.clone()
    payload = codec.encode(target, source_record)
    codec.decode(payload, source_record)
    fit_count = len(fits)

    reference = tmp_path / "reference"
    (reference / "problem").mkdir(parents=True)
    PickleCodec().save(dict(target=target, si=history, slices=(slice(0, 32), slice(32, 64))),
                       reference / "problem/target.pkl")
    reference_manifest = dict(target_hash=content_hash(target),
                              si_hash=content_hash(tuple(content_hash(value.materialize()) for value in history)),
                              plan=dict(output_root=str(reference), target_round=5, target_client=0,
                                        quantizer=codec.c_cfg.model_dump(mode="json", exclude={"norm_slices"})))
    (reference / "test_config.json").write_text(json.dumps(reference_manifest))
    source = tmp_path / "source"
    full = source / "cases/S_full_seed43/target"
    full.mkdir(parents=True)
    (source / "test_config.json").write_text(json.dumps(dict(identity="matched", reference_manifest=reference_manifest)))
    (full / "complete.json").write_text(json.dumps(dict(identity="matched", method="S_full", record=source_record.to_dict())))
    torch.save(dict(joint=codec.joint_quantizer_state,
                    native={key: value.detach().cpu().clone() for key, value in codec.quantizer.coding_model.state_dict().items()}),
               full / "weights.pt")
    oracle = source / "cases/O_seed43/target"
    oracle.mkdir(parents=True)
    (oracle / "complete.json").write_text(json.dumps(dict(identity="matched", method="O",
                                                         record=dict(sample_count=None, model_size=target.numel()))))

    plan = LabelDiagnosticPlan(name="test", source_root=source, output_root=tmp_path / "out")
    result = evaluate(plan)

    raw = result["record_symbols_only"]
    paid = result["record_acquisition_charged_rans"]
    packet = result["record_acquisition_charged_packet"]
    assert len(fits) == fit_count and result["weights_unchanged"]
    assert raw["symbol_error_rate"] == 0
    assert raw["stage_wmapes"] != pytest.approx(source_record.stage_wmapes)
    assert raw["stage_wmapes"] == paid["stage_wmapes"] == packet["stage_wmapes"]
    assert paid["coder_stage_rates"][0] == pytest.approx(raw["coder_stage_rates"][0] + source_record.sample_coder_rate)
    assert paid["coder_stage_rates"][1:] == raw["coder_stage_rates"][1:]
    assert paid["marginal_rate"] == pytest.approx(raw["marginal_rate"] + source_record.marginal_rate)
    assert packet["coder_rate"] == pytest.approx(raw["coder_rate"] + result["sample_packet_bits_per_float"])
    assert acquisition.numel() == target.numel() and result["_payload"]
    (oracle / "complete.json").write_text(json.dumps(dict(identity="matched", method="O", record=raw)))
    monkeypatch.setattr(diagnostic, "evaluate", lambda _plan: result)
    diagnostic.run(plan)
    assert (plan.output_root / "cases/labels_only/target/payload.bin").is_file()
    assert (plan.output_root / "cases/labels_only/target/compression_records.csv").is_file()
    assert (plan.output_root / "cases/labels_only/target/complete.json").is_file()
    assert (plan.output_root / "diagnostic.png").is_file()
