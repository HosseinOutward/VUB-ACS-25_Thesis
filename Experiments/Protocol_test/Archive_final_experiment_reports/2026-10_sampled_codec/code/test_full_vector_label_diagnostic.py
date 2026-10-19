"""Focused checks for the full-vector label diagnostic's accounting and queue."""

import json
from pathlib import Path

from . import full_vector_label_diagnostic as diagnostic


def test_charged_views_add_prior_and_transport_once_to_first_stage() -> None:
    record = {"marginal_rate": 0.7, "quantizer_prior_stage_rates": [0.1, 0.2],
              "server_si_prior_stage_rates": [0.3, 0.4], "coder_stage_rates": [0.5, 0.6],
              "coder_rate": 1.1, "server_si_rans_stage_rates": [0.7, 0.8],
              "server_si_rans_rate": 1.5, "temporal_si_rans_stage_rates": [0.9, 1.],
              "temporal_si_rans_rate": 1.9}

    charged = diagnostic._charged(record, prior_rate=0.05, coder_rate=0.08)

    for field, expected in (("quantizer_prior_stage_rates", [0.15, 0.2]),
                            ("server_si_prior_stage_rates", [0.35, 0.4]),
                            ("coder_stage_rates", [0.58, 0.6]),
                            ("server_si_rans_stage_rates", [0.78, 0.8]),
                            ("temporal_si_rans_stage_rates", [0.9, 1.])):
        assert all(abs(actual - wanted) < 1e-12 for actual, wanted in zip(charged[field], expected, strict=True))
    assert charged["marginal_rate"] == record["marginal_rate"]
    assert record["coder_stage_rates"] == [0.5, 0.6]


def test_source_queue_returns_when_o_and_full_s_are_complete(tmp_path: Path) -> None:
    cases = tmp_path / "cases"
    for method, sample_count in (("O", None), ("S", 10)):
        directory = cases / f"{method}_seed43" / "target"
        directory.mkdir(parents=True)
        (directory / "complete.json").write_text(json.dumps({"method": method, "record": {
            "sample_count": sample_count, "model_size": 10}}))

    diagnostic._await_source(tmp_path)
