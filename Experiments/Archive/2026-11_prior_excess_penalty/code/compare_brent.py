"""Compare synthetic Brent penalty runs against a reference run: RD gaps per config, phase and prior, and blow-ups.

Trial curves are averaged in rate and linear MSE before converting MSE to dB and calling ``rd_curve_gap``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from Experiments.Protocol_test.rd_metrics import rd_curve_gap


def curves(path: Path) -> dict[tuple[int, str, str], tuple[np.ndarray, np.ndarray]]:
    """Mean cumulative (rate, MSE dB) curves keyed by (bins, phase, prior)."""
    frame = pd.read_csv(path / "protocol_quantizer_check.csv")
    frame["native_rate"] = frame.groupby(["trial_number", "bins_per_plane", "phase"])["native_stage_rate"].cumsum()
    mean = frame.groupby(["bins_per_plane", "phase", "num_planes"])[["quantizer_prior_rate", "native_rate", "mse"]].mean()
    return {(bins, phase, prior): (group[field].to_numpy(), 10 * np.log10(group["mse"].to_numpy()))
            for (bins, phase), group in mean.groupby(level=[0, 1])
            for prior, field in (("quantizer", "quantizer_prior_rate"), ("fine-tuned", "native_rate"))}


def main() -> None:
    """Print rate gaps (%) of each run versus the reference, then per-stage blow-ups."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    reference = curves(args.reference)
    print(f"rate gap % vs {args.reference.name} (negative favors the run)")
    for run in args.runs:
        gaps = {key: rd_curve_gap(*value, *reference[key], name=f"{run.name} {key}")["rate_gap_percent"]
                for key, value in curves(run).items()}
        print(f"  {run.name:22s} " + "  ".join(f"{b}b {phase[:5]} {prior[:5]} {gap:+6.1f}"
                                               for (b, phase, prior), gap in sorted(gaps.items())))
    print("blow-ups (stage rate above the raw symbol rate):")
    for run in (args.reference, *args.runs):
        frame = pd.read_csv(run / "protocol_quantizer_check.csv")
        raw = np.log2(frame["bins_per_plane"])
        for prior in ("quantizer", "native"):
            hits = frame[frame[f"{prior}_stage_rate"] > raw]
            print(f"  {run.name:22s} {prior:9s} " + (", ".join(
                f"{r.bins_per_plane}b t{r.trial_number} {r.phase} st{r.num_planes} {getattr(r, prior + '_stage_rate'):.3f}"
                for r in hits.itertuples()) or "none") + f" | max element bits {frame[f'{prior}_max_bits'].max():.1f}")


if __name__ == "__main__":
    main()
