from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    """Refresh the three diagnostic panels from currently available subset records."""
    parser = argparse.ArgumentParser()
    parser.add_argument("output_root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    files = sorted((args.output_root / "cases/probe").glob("*/compression_records.csv"))
    frames = [pd.read_csv(path) for path in files if path.exists() and path.stat().st_size]
    if frames:
        records = pd.concat(frames, ignore_index=True)
        points = records.groupby(["family", "scope", "encoder_own", "operating_lambda"], as_index=False).agg(
            analytic_bits=("analytic_bits", "mean"), rans_bits=("rans_bits", "mean"),
            wmape=("wmape", "mean"), mse=("mse", "mean"))
        points["wmape_db"] = 20 * (points["wmape"] / 100).map(__import__("numpy").log10)
    else:
        points = pd.DataFrame(columns=["family", "scope", "encoder_own", "operating_lambda", "analytic_bits", "rans_bits", "wmape", "mse", "wmape_db"])
    args.out.mkdir(parents=True, exist_ok=True)
    points.to_csv(args.out / "averaged_points.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    colors = dict(zip(sorted(points["family"].dropna().unique()), plt.get_cmap("tab10").colors))
    for (family, scope, own), group in points.groupby(["family", "scope", "encoder_own"]):
        group = group.sort_values("wmape_db")
        style = "-" if scope == "own" else "--"
        marker = "^" if own else "o"
        label = f"{family}, {scope}, own={own}"
        for axis, metric in zip(axes, ("analytic_bits", "rans_bits", "mse")):
            axis.plot(group["wmape_db"], group[metric], color=colors[family], linestyle=style, marker=marker, label=label)
            axis.set_xlabel("WMAPE (dB)")
            axis.set_ylabel(metric)
    axes[2].set_yscale("log")
    if any(axis.lines for axis in axes):
        axes[0].legend(fontsize="x-small", bbox_to_anchor=(1.02, 1), loc="upper left")
    title = "Classical SI probe"
    if not (args.output_root / "complete.json").exists():
        title += " — INCOMPLETE"
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(args.out / "rd.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
