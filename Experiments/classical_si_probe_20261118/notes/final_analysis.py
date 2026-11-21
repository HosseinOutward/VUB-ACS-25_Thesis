"""Produce focused matched comparisons and weighted scientific figures after the queue."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from Experiments.classical_si_probe_20261118.report import aggregate, matrix, markdown
from Experiments.classical_si_probe_20261118.notes.predictor_summary import summarize


def read_rows(root: Path) -> pd.DataFrame:
    """Require every planned case before collecting its selected operating points."""
    plan = json.loads((root / "test_config.json").read_text())["identity"]["plan"]
    frames = []
    for tensor, round_id, client in plan["cases"]:
        case = root / "cases/probe" / f"t{tensor}_r{round_id}_c{client}"
        assert (case / "complete.json").exists(), case
        frames.append(pd.read_csv(case / "compression_records.csv"))
    return pd.concat(frames, ignore_index=True)


def transport_points(rows: pd.DataFrame) -> pd.DataFrame:
    """Add actual marginal transport to the repository-compatible weighted aggregate."""
    points = aggregate(rows)
    marginal = aggregate(rows.assign(rans_bits=rows.marginal_rans_rate))
    keys = ["family", "scope", "encoder_own", "operating_lambda"]
    return points.merge(marginal[keys + ["rans_bits"]].rename(columns={"rans_bits": "marginal_rans_bits"}), on=keys, validate="one_to_one")


def focused(points: pd.DataFrame) -> pd.DataFrame:
    """Read SI and shared-history encoder ablations from independently computed matrix entries."""
    gaps = matrix(points)
    result = []
    for family in sorted(points.family.unique()):
        for encoder in ("none", "own"):
            row, col = f"{family}/all30/enc_{encoder}", f"{family}/own/enc_{encoder}"
            result.append({"comparison": "all30 vs own decoder", "family": family, "setting": encoder,
                "rate_change_percent": gaps.loc[row, col]})
        for scope in ("own", "all30"):
            row, col = f"{family}/{scope}/enc_own", f"{family}/{scope}/enc_none"
            result.append({"comparison": "own-history encoder vs none", "family": family, "setting": scope,
                "rate_change_percent": gaps.loc[row, col]})
    return pd.DataFrame(result)


def main() -> None:
    """Write final, seed, and matched predictor-seed comparisons without refitting anything."""
    logging.disable(logging.WARNING)
    root = Path(__file__).resolve().parents[1]
    assert (root / "results/queue_complete.json").exists()
    out = root / "results/final_fresh_v4/report"
    rows = read_rows(out.parent)
    points = transport_points(rows)
    points.to_csv(out / "points_with_marginal_rans.csv", index=False)
    comparisons = focused(points)
    comparisons.to_csv(out / "focused_comparisons.csv", index=False)
    parts = ["# Focused comparisons", "Equal-distortion conditional-rANS rate changes (%); negative favors the first setting. Dashes are unavailable curves, never ties.",
        markdown(comparisons.set_index(["comparison", "family", "setting"]))]
    for seed, group in rows.groupby("seed"):
        table = focused(aggregate(group))
        table.to_csv(out / f"focused_quantizer_seed{seed}.csv", index=False)
        parts += [f"## Quantizer seed {seed}", markdown(table.set_index(["comparison", "family", "setting"]))]
    robust_cases = {"t3_r4_c0", "t3_r4_c17", "t4_r4_c0", "t4_r4_c17"}
    for seed in (43, 44, 45):
        subset = rows[rows.case.isin(robust_cases) & rows.seed.eq(43)] if seed == 43 else read_rows(root / f"results/fresh_predictor{seed}_v4")
        assert set(subset.case) == robust_cases
        pooled = transport_points(subset)
        pooled.to_csv(out / f"predictor_seed{seed}_matched_points.csv", index=False)
        table = focused(pooled)
        table.to_csv(out / f"focused_predictor_seed{seed}.csv", index=False)
        parts += [f"## Predictor seed {seed}: matched four-case subset only", markdown(table.set_index(["comparison", "family", "setting"]))]
    predictions = summarize(out.parent)
    (out / "predictor_summary.json").write_text(json.dumps(predictions, indent=2) + "\n")
    (out / "FOCUSED.md").write_text("\n\n".join(parts) + "\n")
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    for ax, (family, group) in zip(axes.flat, points.groupby("family", sort=True), strict=True):
        for (scope, encoder), curve in group.groupby(["scope", "encoder_own"]):
            curve = curve.drop_duplicates(["wmape_db", "rans_bits"]).sort_values("wmape_db")
            line, = ax.plot(curve.wmape_db, curve.rans_bits, "o-", markersize=4,
                label=f"{scope}, enc={'own' if encoder else 'none'}")
            ax.plot(curve.wmape_db, curve.marginal_rans_bits, ":", color=line.get_color(), alpha=.7)
        ax.set(title=family, xlabel="WMAPE dB (lower is better)", ylabel="bits / float")
        ax.grid(alpha=.2)
        ax.legend(fontsize=7)
    fig.suptitle("Fresh held-out SVHN / ResNet18 subset: selected conditional rANS (solid), marginal rANS (dotted)")
    fig.savefig(out / "weighted_rd.png", dpi=160)
    plt.close(fig)
    diagnostics = {"records": len(rows), "symbol_errors_max": float(rows.symbol_error_rate.max()),
        "unique_streams": int(rows.drop_duplicates(["case", "transport_id"]).shape[0]),
        "prior_models": rows.prior_model.value_counts().to_dict(),
        "marginal_minus_conditional_bits_range": [float((points.marginal_rans_bits - points.rans_bits).min()), float((points.marginal_rans_bits - points.rans_bits).max())]}
    (out / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n")
    print(json.dumps({"output": str(out), "diagnostics": diagnostics, "predictors": predictions}, indent=2))


if __name__ == "__main__":
    main()
