"""Pool matched subset observations before computing equal-distortion RD differences."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from Experiments.Protocol_test.rd_metrics import rd_curve_gap


def aggregate(rows: pd.DataFrame) -> pd.DataFrame:
    """Weight sampled tensors by their true size, then give client-rounds/seeds equal weight."""
    keys = ["family", "scope", "encoder_own", "seed", "operating_lambda", "round", "client"]
    metrics = ["analytic_bits", "marginal_rate", "rans_bits", "rans_stream_bits", "overhead_bits", "fixed_bits", "mse", "mae", "target_abs"]
    frame = rows.copy()
    for field in metrics:
        frame[field] *= frame.tensor_numel
    obs = frame.groupby(keys, as_index=False)[[*metrics, "tensor_numel"]].sum()
    for field in metrics:
        obs[field] /= obs.tensor_numel
    obs["wmape"] = 100 * obs.mae / obs.target_abs
    result = obs.groupby(["family", "scope", "encoder_own", "operating_lambda"], as_index=False)[[*metrics, "wmape"]].mean()
    result["wmape_db"] = 20 * np.log10(result.wmape / 100)
    result["mse_db"] = 10 * np.log10(result.mse)
    result["method"] = result.family + "/" + result.scope + "/enc_" + result.encoder_own.map({True: "own", False: "none"})
    return result


def matrix(points: pd.DataFrame, rate: str = "rans_bits", distortion: str = "wmape_db") -> pd.DataFrame:
    """Evaluate both matrix directions from the averaged curves; mark unusable curves unavailable."""
    curves = {}
    for method, group in points.groupby("method", sort=True):
        curve = group[[distortion, rate]].drop_duplicates().sort_values(distortion)
        x, y = curve[distortion].to_numpy(), curve[rate].to_numpy()
        usable = len(x) >= 2 and np.isfinite(x).all() and np.isfinite(y).all() and (np.diff(x) > 1e-10).all() and (np.diff(y) <= 1e-10).all()
        curves[method] = (y, x) if usable else None
    table = pd.DataFrame(np.nan, index=list(curves), columns=list(curves))
    for method, curve in curves.items():
        for reference, ref_curve in curves.items():
            if method == reference:
                table.loc[method, reference] = 0.
            elif curve is not None and ref_curve is not None and min(curve[1].max(), ref_curve[1].max()) > max(curve[1].min(), ref_curve[1].min()):
                table.loc[method, reference] = rd_curve_gap(*curve, *ref_curve)["rate_gap_percent"]
    return table


def markdown(frame: pd.DataFrame) -> str:
    """Render numeric result tables using only pandas and the standard library."""
    return "| " + " | ".join(["row / column", *map(str, frame.columns)]) + " |\n| " + " | ".join(["---"] * (len(frame.columns) + 1)) + " |\n" + "\n".join(
        "| " + " | ".join([str(index), *["—" if pd.isna(value) else (f"{value:.3g}" if 0 < abs(value) < .001 else f"{value:.3f}") if isinstance(value, float) else str(value) for value in row]]) + " |"
        for index, row in zip(frame.index, frame.to_numpy(), strict=True))


def main() -> None:
    """Report one complete experiment version without pooling pilot or different-version records."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root
    manifest = json.loads((root / "test_config.json").read_text())["identity"]
    plan = manifest["plan"]
    frames = []
    for tensor, round_id, client in plan["cases"]:
        case = root / "cases/probe" / f"t{tensor}_r{round_id}_c{client}"
        assert (case / "complete.json").is_file(), f"Incomplete case: {case}"
        frame = pd.read_csv(case / "compression_records.csv")
        keys = ["family", "scope", "encoder_own", "seed", "operating_lambda"]
        assert len(frame) == frame.family.nunique() * 2 * 2 * len(plan["seeds"]) * 7 and not frame.duplicated(keys).any(), f"Unmatched records: {case}"
        frames.append(frame)
    rows = pd.concat(frames, ignore_index=True)
    out = root / "report"
    out.mkdir(exist_ok=True)
    points = aggregate(rows)
    points.to_csv(out / "points.csv", index=False)
    gaps = matrix(points)
    gaps.to_csv(out / "wmape_rans_gap_percent.csv")
    matrix(points, "analytic_bits").to_csv(out / "wmape_prior_gap_percent.csv")
    matrix(points, distortion="mse_db").to_csv(out / "mse_rans_gap_percent.csv")
    # Catastrophic reconstruction and symbol failures flag a client symmetrically across the full subset.
    source = Path(__file__).resolve().parent / plan.get("data_variant", "data")
    zero = {}
    for tensor, round_id, client in plan["cases"]:
        data = np.load(source / f"tensor{tensor}.npz")
        zero[f"t{tensor}_r{round_id}_c{client}"] = float(np.mean(data["samples"][round_id, client, data["split"] == 2].astype(float)**2))
    rows["zero_mse"] = rows["case"].map(zero)
    flags = rows[(rows.mse > 4 * rows.zero_mse) | (rows.symbol_error_rate > 0)]
    excluded = sorted(map(int, flags.client.unique()))
    retained = rows[~rows.client.isin(excluded)]
    filtered = matrix(aggregate(retained)) if not retained.empty else gaps * np.nan
    filtered.to_csv(out / "wmape_rans_gap_percent_excluded.csv")
    prior_flags = rows[rows.analytic_bits > rows.fixed_bits + .25]
    primary = points[["method", "operating_lambda", "fixed_bits", "marginal_rate", "analytic_bits", "rans_bits", "rans_stream_bits", "overhead_bits", "wmape_db", "wmape", "mse"]]
    parts = [f"# {plan['name']}",
        f"Complete subset: {len(plan['cases'])} tensor/client/round cases; {rows.client.nunique()} target clients, rounds {sorted(map(int, rows['round'].unique()))}, {rows.tensor.nunique()} tensors, codec seeds {plan['seeds']}. History length {plan['history']}; all-client decoder has {30 * plan['history']} raw history values per coordinate. This is not a trained-plus-nine-frozen replay.",
        "Tensors are weighted by their true parameter counts, rates and original-unit errors are combined into a subset vector per client-round/seed, then client-rounds/seeds count equally. WMAPE is averaged in raw percentages before conversion to dB. Lagrange operating points were chosen on calibration data. Models and initial raw history are uncharged oracle grants.",
        "Primary matrices: conditional rANS payload bits/float, row versus column (%), negative favors row. Both directions are recomputed. A dash means one-point, nonmonotone, or nonoverlapping curves; it is not a tie. Full-SI and own-SI transport remain separate labels. See README for the conditional-rANS endpoint grants and scalar predictor bottleneck.",
        "## All clients", markdown(gaps),
        f"## Symmetric whole-subset client exclusion sensitivity\n\nFlagged clients: {excluded}; criterion: symbol error or reconstruction MSE >4× the zero predictor. Remove a flagged client from every method, tensor and round. Retained {retained.client.nunique()}/{rows.client.nunique()} clients; {retained['case'].nunique()}/{rows['case'].nunique()} tensor/client/round cases.", markdown(filtered),
        f"## Measurement diagnostics\n\nMaximum symbol error: {rows.symbol_error_rate.max():g}. {len(prior_flags)}/{len(rows)} selected records have conditional prior CE > fixed symbol width +0.25 bits; these are prior-fit diagnostics, not automatically removed clients. Scalar modulo alias fraction ranges {rows.loc[rows.family.eq('modulo'),'alias_fraction'].min():.6f}–{rows.loc[rows.family.eq('modulo'),'alias_fraction'].max():.6f}. One-symbol GLA choices are intentional prediction-only points.",
        "## Operating points\n\nAll rates bits/float; source distortion is measured on held-out coordinates. Marginal/conditional fields are calibration-fitted prior cross-entropies, not measured Shannon entropies. rANS stream excludes header/lane flush. These are independent quantizer operating points, not progressive stages; joint/pre-finetuning or temporal/full-SI prior fields that were not measured are —.",
        markdown(primary.set_index(["method", "operating_lambda"]))]
    for seed, group in rows.groupby("seed"):
        table = matrix(aggregate(group))
        table.to_csv(out / f"seed{seed}_gap_percent.csv")
        parts += [f"## Codec seed {seed} diagnostic", markdown(table)]
    for round_id, group in rows.groupby("round"):
        table = matrix(aggregate(group))
        table.to_csv(out / f"round{round_id}_gap_percent.csv")
        parts += [f"## Target round {round_id} diagnostic", markdown(table)]
    (out / "REPORT.md").write_text("\n\n".join(parts) + "\n")
    summary = {"complete_cases": len(plan["cases"]), "records": len(rows), "excluded_clients": excluded,
        "max_symbol_error": float(rows.symbol_error_rate.max()), "prior_flags": len(prior_flags)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
