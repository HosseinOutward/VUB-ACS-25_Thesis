"""Check that seed selection compares equal distortions and averages linear measurements."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from unittest.mock import patch

from Experiments.S_codec.plot import best_two_curves, load_seed_curves, plot_curves
from Experiments.Protocol_test.rd_metrics import wmape_to_db


def test_selection_uses_equal_distortion_instead_of_raw_stage_rates() -> None:
    """A cheap but distorted seed loses when the full RD curves are distortion-matched."""
    seeds = pd.DataFrame([
        {"codec": "O", "seed": 1, "rate": np.array([1., 2., 3.]), "wmape": np.array([80., 40., 20.])},
        {"codec": "O", "seed": 2, "rate": np.array([.9, 1.8, 2.7]), "wmape": np.array([90., 45., 22.5])},
        {"codec": "O", "seed": 3, "rate": np.array([.8, 1.6, 2.4]), "wmape": np.array([99., 70., 50.])},
    ])
    curves = best_two_curves(seeds)
    assert set(curves.iloc[0].seeds) == {1, 2}
    np.testing.assert_allclose(curves.iloc[0].rate, [.95, 1.9, 2.85])
    np.testing.assert_allclose(curves.iloc[0].wmape, [85., 42.5, 21.25])
    figure = plot_curves(curves)
    np.testing.assert_allclose(figure.axes[0].lines[0].get_ydata(), wmape_to_db(np.array([85., 42.5, 21.25])))


def test_seed_ranking_recomputes_both_reference_directions() -> None:
    """Every pair must be evaluated with each curve serving as reference."""
    from Experiments.Protocol_test.rd_metrics import rd_curve_gap

    seeds = pd.DataFrame([{"codec": "O", "seed": seed, "rate": np.array([1., 2.]) * seed,
                           "wmape": np.array([80., 40.])} for seed in (1, 2, 3)])
    with patch("Experiments.S_codec.plot.rd_curve_gap", wraps=rd_curve_gap) as metric:
        selected = best_two_curves(seeds)
    assert metric.call_count == 6
    directions = {(float(call.args[0][0]), float(call.args[2][0])) for call in metric.call_args_list}
    assert directions == {(1., 2.), (2., 1.), (1., 3.), (3., 1.), (2., 3.), (3., 2.)}
    assert selected.iloc[0].seeds == (1, 2)


def test_nonoverlapping_distortion_curves_do_not_silently_extrapolate() -> None:
    """Undefined pairwise gaps cannot participate in selecting seeds."""
    seeds = pd.DataFrame([{"codec": "O", "seed": seed, "rate": np.array([1., 2.]),
                           "wmape": np.array(wmape)} for seed, wmape in ((1, [80., 40.]), (2, [20., 10.]))])
    with pytest.raises(AssertionError, match="shared RD range"):
        best_two_curves(seeds)


@pytest.mark.parametrize("codec", ("S", "T"))
def test_round_split_keeps_acquisition_cost_in_training_only(tmp_path: Path, codec: str) -> None:
    """Filtering rounds precedes averaging, so the frozen curve receives no training packet cost."""
    directory = tmp_path / f"cases/{codec}/seed43"
    directory.mkdir(parents=True)
    (directory / "complete.json").write_text(json.dumps({"identity": {"seed": 43}}))
    (tmp_path / "test_config.json").write_text(json.dumps({"identity": {
        "trace": {}, "setup": {"manifest": {}},
        "cases": [{"codec_id": codec, "case_id": "seed43", "client_ids": list(range(10))}],
    }}))
    rows = pd.DataFrame([
        {"round_id": round_id, "client_id": client,
         "oracle_full_si_rans_stage_rates": str([5., 1.] if round_id == 10 else [.25, .5]),
         "stage_wmapes": str([20., 10.] if round_id == 10 else [80., 40.]), "symbol_error_rate": 0.,
         "server_si_prior_rate": 5.5 if round_id == 10 else .7,
         "oracle_full_si_prior_rate": 5.6 if round_id == 10 else .8,
         **({"temporal_si_prior_rate": 5.8 if round_id == 10 else .9} if codec == "T" else {})}
        for round_id in range(10, 20) for client in range(10)
    ])
    with patch("Experiments.S_codec.plot.read_completed_case", return_value=rows):
        trained = load_seed_curves([tmp_path], rounds=range(10, 11)).iloc[0]
        frozen = load_seed_curves([tmp_path], rounds=range(11, 20)).iloc[0]
        full = load_seed_curves([tmp_path]).iloc[0]
        prior = load_seed_curves([tmp_path], "server_si_prior_rate", rounds=range(10, 11)).iloc[0]
        oracle = load_seed_curves([tmp_path], "oracle_full_si_prior_rate", rounds=range(10, 11)).iloc[0]
        if codec == "T":
            temporal = load_seed_curves([tmp_path], "temporal_si_prior_rate", rounds=range(10, 11)).iloc[0]
            np.testing.assert_allclose(temporal.rate, [5.8])
            np.testing.assert_allclose(temporal.wmape, [10.])
    np.testing.assert_allclose(prior.rate, [5.5])
    np.testing.assert_allclose(prior.wmape, [10.])
    np.testing.assert_allclose(oracle.rate, [5.6])
    np.testing.assert_allclose(oracle.wmape, [10.])
    np.testing.assert_allclose(trained.rate, [5., 6.])
    np.testing.assert_allclose(frozen.rate, [.25, .75])
    np.testing.assert_allclose(trained.wmape, [20., 10.])
    np.testing.assert_allclose(frozen.wmape, [80., 40.])
    np.testing.assert_allclose(full.rate, (trained.rate + 9 * frozen.rate) / 10)
    np.testing.assert_allclose(full.wmape, (trained.wmape + 9 * frozen.wmape) / 10)
