"""Compare the prior-excess O runs with the history-default O baseline over a shared round window.

Averages cumulative stage rates and raw WMAPE over matched clients and rounds before converting to dB,
then prints stage RD tables, square equal-distortion rate-gap tables, and per-stage blow-ups (>1 bit).
"""

from __future__ import annotations

import argparse
import ast
import csv
from pathlib import Path

import numpy as np

from Experiments.Protocol_test.rd_metrics import rd_curve_gap, wmape_to_db

RATE_FIELDS = {"quantizer prior": "quantizer_prior_stage_rates", "full-SI prior": "oracle_full_si_prior_stage_rates",
               "full-SI rANS": "oracle_full_si_rans_stage_rates"}
SPLITS = {"trained r10": (10,), "frozen r11-13": (11, 12, 13), "window r10-13": (10, 11, 12, 13)}


def load(case_dirs: dict[str, list[Path]]) -> dict[str, dict[int, list[dict]]]:
    """Read every case CSV as rows keyed by method and seed."""
    return {method: {int(d.name.removeprefix("seed")): list(csv.DictReader((d / "compression_records.csv").open()))
                     for d in dirs} for method, dirs in case_dirs.items()}


def curve(rows: list[dict], rounds: tuple[int, ...], field: str, clients: set[int], num_seeds: int,
          ) -> tuple[np.ndarray, np.ndarray]:
    """Mean cumulative stage rates and dB of mean raw stage WMAPE over the selected rows."""
    picked = [r for r in rows if int(r["round_id"]) in rounds and int(r["client_id"]) in clients]
    assert len(picked) == num_seeds * len(rounds) * len(clients), f"missing rows for {field} rounds {rounds}"
    rates = np.mean([np.cumsum(ast.literal_eval(r[field])) for r in picked], axis=0)
    return rates, wmape_to_db(np.mean([ast.literal_eval(r["stage_wmapes"]) for r in picked], axis=0))


def main() -> None:
    """Print the comparison for per-seed and pooled curves, with and without excluded clients."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path("_/data/s_codec/os_history_default_svhn_20261114/cases/O"))
    parser.add_argument("--penalty", type=Path, default=Path("_/data/s_codec/o_prior_excess_svhn_20261115/cases"))
    parser.add_argument("--exclude", type=int, nargs="*", default=[])
    args = parser.parse_args()
    methods = {d.name: sorted(d.glob("seed*")) for d in sorted(args.penalty.iterdir())}
    seeds = sorted({int(p.name[4:]) for dirs in methods.values() for p in dirs if (p / "complete.json").exists()})
    methods = {"w0": [args.baseline / f"seed{s}" for s in seeds]} | {
        m.removeprefix("O_"): [d for d in dirs if int(d.name[4:]) in seeds] for m, dirs in methods.items()}
    data = load(methods)
    for exclude in ([], args.exclude) if args.exclude else ([],):
        clients = set(range(10)) - set(exclude)
        print(f"\n######## clients {sorted(clients)} (excluded {exclude}) seeds {seeds}")
        for split, rounds in SPLITS.items():
            for seed_set in [[s] for s in seeds] + [seeds]:
                label = f"seed {seed_set[0]}" if len(seed_set) == 1 else "pooled"
                curves = {}
                print(f"\n=== {split}, {label}")
                for method in data:
                    rows = [r for seed in seed_set for r in data[method][seed]]
                    stats = {name: curve(rows, rounds, field, clients, len(seed_set)) for name, field in RATE_FIELDS.items()}
                    curves[method] = stats["full-SI rANS"]
                    print(f"  {method:6s} " + " | ".join(f"{name} " + "/".join(f"{v:.3f}" for v in rates)
                                                         for name, (rates, _) in stats.items())
                          + " | WMAPE dB " + "/".join(f"{v:.2f}" for v in curves[method][1]))
                names = list(curves)
                print("  full-SI rANS gap % (row vs column, negative favors row): " + "  ".join(f"{n:>7s}" for n in names))
                for a in names:
                    print(f"  {a:>6s} " + "  ".join("      —" if a == b else f"{rd_curve_gap(*curves[a], *curves[b], name=f'{a} vs {b}')['rate_gap_percent']:+7.2f}"
                                                   for b in names))
        print("\n=== blow-ups: (method, seed, round, client, stage, field, bits) with stage increment > 1 bit")
        for method, by_seed in data.items():
            for seed, rows in by_seed.items():
                for r in rows:
                    for name in ("quantizer prior", "full-SI prior"):
                        for stage, bits in enumerate(ast.literal_eval(r[RATE_FIELDS[name]])):
                            if bits > 1 and int(r["round_id"]) <= 13:
                                print(f"  {method} s{seed} r{r['round_id']} c{r['client_id']} st{stage} {name} {bits:.3f}")
                if any(float(r["symbol_error_rate"] or 0) > 0 for r in rows if int(r["round_id"]) <= 13):
                    print(f"  {method} s{seed}: nonzero symbol errors")


if __name__ == "__main__":
    main()
