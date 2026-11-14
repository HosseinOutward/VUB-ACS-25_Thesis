"""Charge T's round-10 decoder+prior weight upload (a stage-zero cost, like S's packet) and re-run S-vs-T gaps (analysis only)."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from Experiments.SvT.decompose import BLOWUP_BITS, gap, load, prepare, square

PARAMS = {"128-wide": 234_119, "256-wide (what-if)": 926_983}
MIB_BITS = 8 * 2**20


def charged(rows: pd.DataFrame, bits_per_float: float | np.ndarray) -> pd.DataFrame:
    """Add the weight charge to stage 1 of round-10 rows, so every cumulative stage rate carries it."""
    inc = np.stack(rows.inc).copy()
    inc[:, 0] += np.where(rows.round_id == 10, bits_per_float, 0.0)
    return rows.assign(inc=list(inc))


def blowup_masks(data: dict[str, pd.DataFrame]) -> dict[str, np.ndarray]:
    """Row-level and whole-window (seed, client) keep masks from uncharged blow-ups, as in decompose.py section 5."""
    flags = []
    for rows in data.values():
        inc = np.stack(rows.inc).copy()
        inc[:, 0] -= rows.acq.to_numpy()
        flags.append((inc > BLOWUP_BITS).any(axis=1))
    ref = data["O"]
    bad = ref[np.any(flags, axis=0)][["seed", "client_id"]].drop_duplicates()
    client_keep = ~ref.set_index(["seed", "client_id"]).index.isin(bad.set_index(["seed", "client_id"]).index)
    return {"row exclusion": ~np.any(flags, axis=0), "whole-window exclusion": client_keep}


def main() -> None:
    logging.disable(logging.WARNING)
    data = {name: prepare(rows) for name, rows in load().items()}
    ref, size = data["O"], data["T"].model_size.iloc[0]
    every = np.ones(len(ref), bool)
    masks = {"no exclusion": every} | blowup_masks(data)
    seeds = sorted(ref.seed.unique())
    r10 = data["T"].round_id == 10
    print(f"\nT decoder_size (round 10): mean {data['T'].decoder_size[r10].mean():.6f} MiB = "
          f"{data['T'].decoder_size[r10].mean() * MIB_BITS / size:.4f} bits/float over model_size {size}")

    recorded = data["T"].decoder_size.to_numpy() * MIB_BITS / size
    scenarios = {"a. recorded decoder_size": recorded} | {
        f"{w} {n} params @ {b} bit": n * b / size for w, n in PARAMS.items() for b in (32, 16, 8)}
    for label, charge in scenarios.items():
        data_c = {**data, "T": charged(data["T"], charge)}
        r10_charge = charge[r10.to_numpy()].mean() if isinstance(charge, np.ndarray) else charge
        print(f"\n===== {label}: round-10 charge {r10_charge:.4f} bits/float, amortised over 10 rounds {r10_charge / 10:.4f} bits/float =====")
        square(data_c, every, "POOLED full window, T charged")
        print("SR vs T(charged) per seed: " + ", ".join(
            f"{s}: {gap(data_c['SR'][m], data_c['T'][m]):+.2f}" for s in seeds if (m := (ref.seed == s).to_numpy()).any()))
        for name, mask in list(masks.items())[1:]:
            print(f"SR vs T(charged), pooled, {name} (kept {int(mask.sum())}/{len(ref)}): {gap(data_c['SR'][mask], data_c['T'][mask]):+.2f}%")

    print("\n===== Break-even round-10 charge (uniform over T round-10 rows); negative = T could be credited =====")
    for name, mask in masks.items():
        f = lambda c: gap(data["SR"][mask], charged(data["T"], c)[mask])
        c0 = brentq(f, -3, 10)
        print(f"{name:24s}: SR vs T at zero charge {f(0):+.2f}%; break-even {c0:+.4f} bits/float "
              f"= {c0 * size / PARAMS['128-wide']:+.2f} bits/param (234,119 params) = {c0 * size / PARAMS['256-wide (what-if)']:+.2f} bits/param (926,983 params)")


if __name__ == "__main__":
    main()
