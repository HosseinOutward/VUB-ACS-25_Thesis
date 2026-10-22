"""Plot one stage RD curve per codec after selecting its best two complete seeds in memory."""

from __future__ import annotations

import argparse
import ast
import json
from itertools import combinations
from pathlib import Path
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
import numpy as np
import pandas as pd

from Experiments.Protocol_test.rd_metrics import rd_curve_gap, wmape_to_db
from Experiments.Protocol_test.records import read_completed_case


def load_seed_curves(
    roots: Sequence[Path], rate_field: str = "oracle_full_si_rans_stage_rates", *, rounds: range = range(10, 20),
) -> pd.DataFrame:
    """Read complete cases and average the requested measured rounds into each seed's RD curve."""
    assert rounds and set(rounds) <= set(range(10, 20)), "Plot rounds must be within 10–19."
    curves: list[dict[str, object]] = []
    reference: tuple[object, ...] | None = None
    for root in roots:
        identity = json.loads((root / "test_config.json").read_text())["identity"]
        for case in identity["cases"]:
            if rate_field == "temporal_si_prior_rate" and case["codec_id"] != "T":
                continue
            directory = root / "cases" / case["codec_id"] / case["case_id"]
            if not (directory / "complete.json").is_file():
                print(f"Pending: {case['codec_id']} {case['case_id']} (excluded from seed selection)")
                continue
            rows = read_completed_case(directory)
            assert set(rows.round_id) == set(range(10, 20)), f"Expected full rounds 10–19: {directory}."
            match = (identity["trace"], case["client_ids"], identity["setup"]["manifest"])
            assert reference is None or reference == match, f"Unmatched FL trace, clients, or O setup: {directory}."
            reference = match
            rows = rows.loc[rows.round_id.isin(rounds)]
            wmapes = np.stack(rows.stage_wmapes.map(ast.literal_eval))
            if rate_field in {"server_si_prior_rate", "temporal_si_prior_rate", "oracle_full_si_prior_rate"}:
                rates = rows[rate_field].to_numpy(dtype=float)[:, None]
                wmapes = wmapes[:, -1:]
            else:
                rates = np.stack(rows[rate_field].map(ast.literal_eval)).cumsum(axis=1)
            assert rates.shape == wmapes.shape, f"Stage counts differ: {directory}."
            assert np.isfinite(rates).all() and (rates >= 0).all(), f"Invalid {rate_field}: {directory}."
            assert not rows.symbol_error_rate.fillna(0).ne(0).any(), f"Symbol errors: {directory}."
            seed = json.loads((directory / "complete.json").read_text())["identity"]["seed"]
            curves.append({"codec": case["codec_id"], "seed": seed,
                           "rate": rates.mean(axis=0), "wmape": wmapes.mean(axis=0)})
    result = pd.DataFrame(curves)
    assert not result.empty, "No complete seed windows."
    assert not result.duplicated(["codec", "seed"]).any(), "Duplicate codec/seed inputs."
    return result


def average_selected_curves(seeds: pd.DataFrame, selection: Mapping[str, Sequence[int]]) -> pd.DataFrame:
    """Average a fixed seed selection, retaining its individual curves for dashed overlays."""
    curves: list[dict[str, object]] = []
    for codec, seed_ids in selection.items():
        group = seeds.loc[seeds.codec.eq(codec)]
        selected = group.set_index("seed").loc[list(seed_ids)]
        curves.append({"codec": codec, "seeds": tuple(seed_ids), "candidates": len(group),
                       "rate": np.stack(selected.rate).mean(axis=0),
                       "wmape": np.stack(selected.wmape).mean(axis=0),
                       "seed_rates": tuple(selected.rate), "seed_wmapes": tuple(selected.wmape)})
    return pd.DataFrame(curves)


def best_two_curves(seeds: pd.DataFrame) -> pd.DataFrame:
    """Rank seeds by pairwise equal-distortion rate gaps with both reference directions, then average the best two."""
    selection: dict[str, tuple[int, ...]] = {}
    for codec, group in seeds.groupby("codec", sort=False):
        assert len(group) >= 2, f"{codec} needs at least two complete seeds."
        distortions = [wmape_to_db(value) for value in group.wmape]
        assert all(np.all(np.diff(value) < 0) for value in distortions), f"{codec} has non-improving distortion stages."
        rates = list(group.rate)
        scores = np.zeros(len(group))
        for first, second in combinations(range(len(group)), 2):
            forward = rd_curve_gap(rates[first], distortions[first], rates[second], distortions[second])["rate_gap_percent"]
            reverse = rd_curve_gap(rates[second], distortions[second], rates[first], distortions[first])["rate_gap_percent"]
            assert np.isfinite([forward, reverse]).all(), f"{codec} seeds {group.seed.iloc[first]} and {group.seed.iloc[second]} have no valid shared RD range."
            # Reverse the second sign so both reference choices describe the first seed's advantage.
            gap = (forward - reverse) / 2
            scores[first] += gap
            scores[second] -= gap
        ranked = group.copy()
        ranked["rd_score"] = scores / (len(group) - 1)
        selected = ranked.sort_values(["rd_score", "seed"]).head(2)
        print(f"{codec}: selected {tuple(selected.seed)} from {len(group)} complete seeds; "
              "pairwise RD rate gaps with both reference directions")
        selection[codec] = tuple(selected.seed)
    return average_selected_curves(seeds, selection)


def plot_curves(
    curves: pd.DataFrame, rate_label: str = "Oracle full-SI rANS", *, axis: Axes | None = None,
    title: str = "Best two seeds per codec · rounds 10–19", background: bool = False,
) -> Figure:
    """Draw solid averages and faded selected-seed curves without writing files."""
    if axis is None:
        figure, axis = plt.subplots(figsize=(7, 4.5), layout="constrained")
    else:
        figure = axis.figure
    opacity = .08 if background else 1.
    for color_index, row in enumerate(curves.itertuples(index=False)):
        distortion = wmape_to_db(row.wmape)
        line, = axis.plot(row.rate, distortion, "o-", alpha=.7 * opacity,
                          color=f"C{color_index}", zorder=0 if background else 3,
                          label="_nolegend_" if background else f"{row.codec} · seeds {', '.join(map(str, row.seeds))}")
        for rates, wmapes in zip(row.seed_rates, row.seed_wmapes, strict=True):
            axis.plot(rates, wmape_to_db(wmapes), "o--", color=line.get_color(),
                      alpha=.4 * opacity, linewidth=1.2, markersize=4, markerfacecolor="none",
                      zorder=0 if background else 4)
        if background or len(row.rate) == 1:
            continue
        for stage, (rate, value) in enumerate(zip(row.rate, distortion, strict=True), 1):
            axis.annotate(str(stage), (rate, value), xytext=(5, 5), textcoords="offset points", fontsize=8)
    axis.set(xlabel=f"{rate_label} cumulative rate (bits/float)", ylabel="WMAPE (dB)",
             title=title)
    axis.grid(alpha=.2)
    if not background:
        axis.legend()
    return figure


def plot_round_split(roots: Sequence[Path], rate_field: str = "oracle_full_si_rans_stage_rates", rate_label: str = "Oracle full-SI rANS") -> Figure:
    """Separate trained/frozen RD, optionally showing exact prior totals over washed rANS curves."""
    prior_comparison = rate_field in {"server_si_prior_rate", "oracle_full_si_prior_rate"}
    ranking_field = "oracle_full_si_rans_stage_rates" if prior_comparison else rate_field
    averages = best_two_curves(load_seed_curves(roots, ranking_field))
    selection = {row.codec: row.seeds for row in averages.itertuples(index=False)}
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.8), sharey=True, layout="constrained")
    for axis, rounds, title in zip(axes, (range(10, 11), range(11, 20)),
                                  ("Training · round 10", "Frozen · rounds 11–19"), strict=True):
        curves = average_selected_curves(load_seed_curves(roots, rate_field, rounds=rounds), selection)
        if prior_comparison:
            old = average_selected_curves(load_seed_curves(roots, ranking_field, rounds=rounds), selection)
            plot_curves(old, rate_label, axis=axis, title=title, background=True)
            if "T" in selection:
                temporal = average_selected_curves(
                    load_seed_curves(roots, "temporal_si_prior_rate", rounds=rounds), {"T": selection["T"]})
                temporal["codec"] = "T · temporal prior"
                curves = pd.concat([curves, temporal], ignore_index=True)
        plot_curves(curves, rate_label, axis=axis, title=title)
        axis.get_legend().remove()
    axes[1].set_ylabel("")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=2, fontsize=8)
    return figure


def main() -> None:
    """Read a few result roots, select seeds and display the figure; write no analysis artifacts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+")
    parser.add_argument("--rate-field", choices=("oracle_full_si_rans_stage_rates", "oracle_full_si_prior_stage_rates", "quantizer_prior_stage_rates", "coder_stage_rates"),
                        default="oracle_full_si_rans_stage_rates")
    args = parser.parse_args()
    labels = {"oracle_full_si_rans_stage_rates": "Oracle full-SI rANS", "oracle_full_si_prior_stage_rates": "Oracle full-SI prior",
              "quantizer_prior_stage_rates": "Joint prior", "coder_stage_rates": "Selected transport"}
    plot_round_split(args.roots, args.rate_field, labels[args.rate_field])
    plot_round_split(args.roots, "oracle_full_si_prior_rate", "Oracle full-SI prior")
    plt.show()


if __name__ == "__main__":
    main()
