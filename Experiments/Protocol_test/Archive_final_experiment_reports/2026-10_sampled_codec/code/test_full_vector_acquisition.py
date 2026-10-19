"""Check the composed experiment plan and detached plotter interface."""

from pathlib import Path
import json
import sys
from typing import Any

import pytest

from Experiments.Protocol_test.live_plot import source_digest
from . import full_vector_acquisition as acquisition
from .frozen_starting_model import FrozenStartingPlan
from .sampled_plane_sweep import PlaneSweepPlan


def _plans(reference_root: Path, sweep_reference_root: Path) -> tuple[FrozenStartingPlan, PlaneSweepPlan]:
    reference = FrozenStartingPlan(name="reference", output_root=reference_root, fl_config=Path("fl.json"),
                                   dataset_revision="revision", trace_device="cuda:0", fit_device="cuda:0")
    sweep = PlaneSweepPlan(name="sweep", output_root=Path("sweep-output"), reference_root=sweep_reference_root,
                           seeds=(43,), extra_planes=(0,), retain_seeds=1)
    return reference, sweep


def test_run_reconstructs_reference_before_sweep(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    reference, sweep = _plans(tmp_path / "reference", tmp_path / "reference")
    plan = acquisition.FullVectorAcquisitionPlan(name="combined", reference=reference, sweep=sweep)
    calls: list[str] = []
    monkeypatch.setattr(acquisition.frozen_starting_model, "run", lambda _plan: calls.append("reference"))
    monkeypatch.setattr(acquisition.sampled_plane_sweep, "run", lambda _plan: calls.append("sweep"))
    monkeypatch.setattr(acquisition, "publish_report", lambda *_args: calls.append("report"))

    acquisition.run(plan)

    assert calls == ["reference", "sweep", "report"]


def test_load_plan_rejects_different_reference_roots(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    reference, sweep = _plans(tmp_path / "reference", tmp_path / "other-reference")
    reference_path, sweep_path = tmp_path / "reference.json", tmp_path / "sweep.json"
    reference_path.touch()
    sweep_path.touch()
    paths = tmp_path / "combined.json"
    paths.write_text('{"name":"combined","reference_plan":"reference.json","sweep_plan":"sweep.json"}')
    monkeypatch.setattr(acquisition.frozen_starting_model, "load_plan", lambda _path: reference)
    monkeypatch.setattr(acquisition.sampled_plane_sweep, "load_plan", lambda _path: sweep)

    with pytest.raises(AssertionError, match="differs from frozen output_root"):
        acquisition.load_plan(paths)


def test_plotter_interface_watches_passed_output_root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    output_root, control_dir = tmp_path / "output", tmp_path / "control"
    calls: list[tuple[Any, ...]] = []
    monkeypatch.setattr(acquisition, "watch", lambda *args, **kwargs: calls.append((args, kwargs)))
    monkeypatch.setattr(sys, "argv", ["full_vector_acquisition", str(output_root), "--runner-pid", "123",
                                       "--control-dir", str(control_dir)])

    acquisition.main()

    args, kwargs = calls[0]
    assert args == (output_root, 123, control_dir)
    assert kwargs["plot_module"] == acquisition.__spec__.name
    assert kwargs["source_paths"] == (Path(acquisition.__file__), Path(acquisition.frozen_starting_model.__file__),
                                       Path(acquisition.sampled_plane_sweep.__file__),
                                       Path(acquisition.__file__).with_name("starting_model_tables.py"),
                                       Path(acquisition.rd_metrics.__file__))
    assert all(path.is_file() for path in kwargs["source_paths"])
    assert source_digest(kwargs["source_paths"])


def test_supplemental_report_keeps_full_vector_final_as_one_point(tmp_path: Path) -> None:
    output = tmp_path / "sweep"
    output.mkdir()
    (output / "test_config.json").write_text(json.dumps({"identity": "matched", "plan": {"seeds": [43]},
                                                         "reference_manifest": {"plan": {"target_round": 5,
                                                                                          "target_client": 0}}}))

    def write_case(method: str, sample_count: int | None, scale: float) -> None:
        record = {"symbol_error_rate": 0, "model_size": 11_181_642, "sample_count": sample_count,
                  "stage_wmapes": [80., 60., 40.], "marginal_rate": 2., "server_si_prior_rate": 1.2,
                  "quantizer_prior_stage_rates": [.3, .3, .3], "temporal_si_prior_stage_rates": [.35, .3, .25],
                  "server_si_prior_stage_rates": [.4, .3, .2], "coder_stage_rates": [scale] * 3,
                  "temporal_si_rans_stage_rates": [scale + .1] * 3, "server_si_rans_stage_rates": [scale + .2] * 3}
        if sample_count is not None:
            record |= {"sample_metadata_size": .00001, "sample_packet_bytes": 125,
                       "sample_stage_prior_rate": [.1, .1, .1, .1],
                       "sample_stage_wmape": [90., 80., 70., 60.],
                       "sample_stage_cumulative_coder_rates": [.1, .2, .3, .4]}
        if sample_count == 11_181_642:
            record |= {"stage_wmapes": [60., 60., 60.], "coder_stage_rates": [.4, 0., 0.],
                       "server_si_rans_stage_rates": [.4, 0., 0.]}
        case = output / "cases" / f"{method}_seed43" / "target"
        case.mkdir(parents=True)
        (case / "complete.json").write_text(json.dumps({"method": method, "fit_seed": 43, "identity": "matched", "record": record}))

    write_case("O", None, .4)
    write_case("S_partial", 3_600_000, .5)
    write_case("S_full", 11_181_642, .6)
    destination = output / "analysis"
    acquisition.publish_report(output, destination)

    summary = json.loads((destination / "full_vector_rd.json").read_text())
    labels = tuple(summary["curves"])
    full = "S full final"
    partial = "S n=3.6M"
    assert len(summary["curves"][full]["wmape_db"]) == 1
    assert summary["directed_rate_gaps_percent"]["server_si_rans_stage_rates"][full]["O"] is None
    matrix = summary["directed_rate_gaps_percent"]["server_si_rans_stage_rates"]
    assert matrix[partial]["O"] > 0 and matrix["O"][partial] < 0
    assert len(summary["curves"]["S full acquisition"]["wmape_db"]) == 4
    assert (destination / "full_vector_rd.md").is_file() and (destination / "full_vector_rd.png").is_file()
    assert summary["sample_metadata"][partial]["sample_packet_bytes"] == 125
    report = (destination / "full_vector_rd.md").read_text()
    stage_table = report.split("## Stage RD measurements\n", 1)[1].split("## Acquisition packet", 1)[0]
    assert all(len(line.strip("|").split("|")) == 10 for line in stage_table.splitlines() if line.startswith("| "))
