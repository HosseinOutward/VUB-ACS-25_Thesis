"""Decompose S vs T/O rate-distortion gaps from completed warm S-codec windows (analysis only, no training)."""

from __future__ import annotations

import ast
import json
import logging
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from Experiments.Protocol_test.rd_metrics import rd_curve_gap, wmape_to_db
from Experiments.Protocol_test.records import read_completed_case

DATA = Path(__file__).resolve().parents[2] / "_/data/s_codec"
ROOTS = {"O": ("o_warm_svhn_20261019_r2", "O"), "T": ("t_warm_svhn_20261019", "T"),
         "SR": ("s_variants_replacement_warm_svhn_20261020", "S_quantized"),
         "SOR": ("s_variants_replacement_warm_svhn_20261020", "S_sample_only")}
# These runs predate the oracle_full_si_* rename: `server_si_rans_*` is the legacy full-SI transport
# (for O and T), and for S it is the native sample-prior transport (equal to `coder_*` exactly).
RATE = "server_si_rans_stage_rates"
KEY = ["seed", "round_id", "client_id"]
BLOWUP_BITS, DEAD_BITS = 1.05, 0.01


def stages(rows: pd.DataFrame, field: str) -> np.ndarray:
    return np.stack(rows[field].map(ast.literal_eval))


def load() -> dict[str, pd.DataFrame]:
    """Read every complete case, check matched trace/clients/setup, and align rows across codecs."""
    data: dict[str, pd.DataFrame] = {}
    reference = None
    for name, (root, codec_id) in ROOTS.items():
        identity = json.loads((DATA / root / "test_config.json").read_text())["identity"]
        frames = []
        for case in (c for c in identity["cases"] if c["codec_id"] == codec_id):
            directory = DATA / root / "cases" / codec_id / case["case_id"]
            complete = json.loads((directory / "complete.json").read_text())["identity"]
            rows = read_completed_case(directory)
            match = (identity["trace"], case["client_ids"], identity["setup"]["manifest"])
            assert reference is None or reference == match, f"Unmatched trace/clients/setup: {directory}."
            reference = match
            frames.append(rows.assign(seed=complete["seed"]))
            print(f"complete: {name:3s} {codec_id:13s} {case['case_id']}  rows={len(rows)}")
        data[name] = pd.concat(frames).sort_values(KEY).reset_index(drop=True)
    keys = {n: d[KEY].to_numpy() for n, d in data.items()}
    assert all((k == keys["O"]).all() for k in keys.values()), "Row keys differ across codecs."
    return data


def prepare(rows: pd.DataFrame) -> pd.DataFrame:
    """Add per-stage increments (acquisition packet kept in stage 1), raw WMAPE and the acquisition packet."""
    inc, wmape = stages(rows, RATE), stages(rows, "stage_wmapes")
    acquisition = rows["sample_payload_rate"].fillna(0).to_numpy() if "sample_payload_rate" in rows else np.zeros(len(rows))
    return rows.assign(inc=list(inc), wmape=list(wmape), acq=acquisition)


def curve(rows: pd.DataFrame, drop_acq: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Average cumulative rates and raw WMAPE over rows first; only then convert to dB."""
    inc = np.stack(rows.inc).copy()
    if drop_acq:
        inc[:, 0] -= rows.acq.to_numpy()
    return inc.cumsum(axis=1).mean(axis=0), wmape_to_db(np.stack(rows.wmape).mean(axis=0))


def gap(a: pd.DataFrame, b: pd.DataFrame, **kw) -> float:
    """Equal-distortion rate change of `a` against reference `b` in percent (negative favours `a`)."""
    (ra, da), (rb, db) = curve(a, **kw), curve(b)
    return rd_curve_gap(ra, da, rb, db)["rate_gap_percent"]


def square(data: Mapping[str, pd.DataFrame], mask: np.ndarray, title: str) -> pd.DataFrame:
    """Full square table, every entry recomputed with its own row curve as candidate."""
    names = list(data)
    table = pd.DataFrame({c: {r: (np.nan if r == c else gap(data[r][mask], data[c][mask])) for r in names} for c in names})
    print(f"\n{title}  (rows={int(mask.sum())}; entry = % rate change of ROW vs COLUMN at equal distortion, negative favours row)")
    print(table.round(2).to_string(na_rep="  ."))
    return table


def stage_table(rows: pd.DataFrame, name: str) -> None:
    """Pooled stage RD in bits/float; scalar totals only on the final stage, missing fields are '—'."""
    def cum(field: str) -> np.ndarray | None:
        return np.cumsum(stages(rows, field), axis=1).mean(axis=0) if field in rows and rows[field].notna().all() else None

    def total(field: str) -> float | None:
        return rows[field].mean() if field in rows and rows[field].notna().all() else None

    wmape = np.stack(rows.wmape).mean(axis=0)
    columns = {"marginal": None, "joint prior": cum("quantizer_prior_stage_rates"), "temporal prior": None,
               "full-SI/native prior": None, "native rANS": cum("coder_stage_rates"),
               "temporal rANS": cum("temporal_si_rans_stage_rates"), "full-SI rANS (legacy)": cum(RATE)}
    n = len(wmape)
    out = pd.DataFrame("—", index=range(1, n + 1), columns=list(columns) + ["WMAPE dB (raw %)"])
    for column, values in columns.items():
        if values is not None:
            out[column] = [f"{v:.4f}" for v in values]
    for column, field in {"marginal": "marginal_rate", "temporal prior": "temporal_si_prior_rate",
                          "full-SI/native prior": "server_si_prior_rate"}.items():
        if (value := total(field)) is not None:
            out.loc[n, column] = f"{value:.4f}"
    out["WMAPE dB (raw %)"] = [f"{d:.2f} ({w:.1f})" for d, w in zip(wmape_to_db(wmape), wmape)]
    print(f"\n{name}: pooled stage RD, bits/float")
    print(out.to_string())


def main() -> None:
    logging.disable(logging.WARNING)  # rd_curve_gap also computes an unused distortion-axis gap that warns spuriously
    data = {name: prepare(rows) for name, rows in load().items()}
    ref = data["O"]
    every = np.ones(len(ref), bool)
    trained, frozen = (ref.round_id == 10).to_numpy(), (ref.round_id > 10).to_numpy()
    seeds = sorted(ref.seed.unique())

    print("\n== 1. Square tables, rate field", RATE, "(legacy name; S = native sample-prior rANS) ==")
    square(data, every, "POOLED rounds 10-19")
    per_seed = {s: square(data, (ref.seed == s).to_numpy(), f"SEED {s}") for s in seeds}
    print("\n== 2. DIAGNOSTIC SPLITS ==")
    square(data, trained, "TRAINED round 10 only")
    square(data, frozen, "FROZEN rounds 11-19 only")

    print("\n== 3. Stage tables ==")
    for name, rows in data.items():
        stage_table(rows, name)

    print("\n== 4. S acquisition accounting ==")
    for name in ("SR", "SOR"):
        rows = data[name]
        r10 = rows[rows.round_id == 10]
        print(f"{name}: sample_payload_rate (packet, MiB*8*2^20/model_size, includes metadata) round-10 mean "
              f"{r10.acq.mean():.4f} bits/float; stage-1 rate {np.stack(r10.inc)[:, 0].mean():.4f}; "
              f"packet share of stage 1 {100 * r10.acq.mean() / np.stack(r10.inc)[:, 0].mean():.1f}%; frozen acq = {rows[rows.round_id > 10].acq.abs().max():.1f}")
        recompute = (r10.sample_payload_size * 8 * 2**20 / r10.model_size - r10.acq).abs().max()
        print(f"  check: payload_size*8*2^20/model_size vs payload_rate max abs diff {recompute:.2e}")
        if name == "SR":
            rest = np.stack(r10.inc)[:, 0] - r10.acq
            expected = np.stack(r10.normal_quantizer_prior_stage_rates.map(ast.literal_eval))[:, 0] * (1 - r10.sample_count / r10.model_size)
            print(f"  check: stage1 - packet = {rest.mean():.4f}; normal-model stage-1 PRIOR rate x unsampled fraction (prior, not rANS; expect somewhat higher) = {expected.mean():.4f}")
    print("Gap % (row vs column) with packet cost removed from S stage 1 (DIAGNOSTIC; distortion keeps acquired values):")
    for label, mask in (("full window", every), ("round 10", trained)):
        for name in ("SR", "SOR"):
            print(f"  {label:11s} {name}: vs T with packet {gap(data[name][mask], data['T'][mask]):+7.2f}  without {gap(data[name][mask], data['T'][mask], drop_acq=True):+7.2f}"
                  f" | vs O with packet {gap(data[name][mask], data['O'][mask]):+7.2f}  without {gap(data[name][mask], data['O'][mask], drop_acq=True):+7.2f}")

    print("\n== 5. Blow-ups (two-bin stage increment > %.2f bits/float; S stage 1 measured after removing the packet) ==" % BLOWUP_BITS)
    flags = {}
    for name, rows in data.items():
        inc = np.stack(rows.inc).copy()
        inc[:, 0] -= rows.acq.to_numpy()
        flags[name] = (inc > BLOWUP_BITS).any(axis=1)
        raw = (np.stack(rows.inc) > BLOWUP_BITS).any(axis=1)
        by_seed = {s: (int(flags[name][(rows.seed == s).to_numpy() & trained].sum()), int(flags[name][(rows.seed == s).to_numpy() & frozen].sum())) for s in seeds}
        print(f"{name:3s}: total {int(flags[name].sum()):3d} (trained {int(flags[name][trained].sum())}, frozen {int(flags[name][frozen].sum())}); "
              f"per seed (trained,frozen) {by_seed}; max increment {inc.max():.3f}; literal count incl. packet {int(raw.sum())}")
        if flags[name].any():
            worst = rows[flags[name]]
            print(f"     clients: {sorted(set(worst.client_id))}, rounds: {sorted(set(worst.round_id))}")
    any_blow = np.any(list(flags.values()), axis=0)
    keep = ~any_blow
    print(f"Union blow-up rows: {int(any_blow.sum())} of {len(ref)}")
    clients = ref[any_blow][["seed", "client_id"]].drop_duplicates()
    client_keep = ~ref.set_index(["seed", "client_id"]).index.isin(clients.set_index(["seed", "client_id"]).index)
    for label, mask in (("row-level exclusion", keep), ("whole-window (seed, client) exclusion", client_keep)):
        print(f"{label}: retained coverage {int(mask.sum())}/{len(ref)} = {100 * mask.mean():.1f}%; "
              f"per seed {[int(mask[(ref.seed == s).to_numpy()].sum()) for s in seeds]}; trained {int(mask[trained].sum())}/{int(trained.sum())}, frozen {int(mask[frozen].sum())}/{int(frozen.sum())}")
        square(data, mask, f"POOLED after {label}")

    print("\n== 6. Dead stages (increment < %.2f; S stage 1 excludes packet) and symbol errors ==" % DEAD_BITS)
    for name, rows in data.items():
        inc = np.stack(rows.inc).copy()
        inc[:, 0] -= rows.acq.to_numpy()
        print(f"{name:3s}: dead rows per stage {(inc < DEAD_BITS).sum(axis=0).tolist()}; nonzero symbol_error_rate rows "
              f"{int(rows.symbol_error_rate.fillna(0).ne(0).sum())}; non-finite/negative increments {int((~np.isfinite(inc) | (inc < 0)).sum())}")

    print("\n== 7. Per-seed spread, SR vs T and SR vs O (% rate change, negative favours SR) ==")
    for ref_name in ("T", "O"):
        values = [per_seed[s].loc["SR", ref_name] for s in seeds]
        print(f"SR vs {ref_name}: " + ", ".join(f"seed {s}: {v:+.2f}" for s, v in zip(seeds, values)) + f"; range {min(values):+.2f}..{max(values):+.2f} (width {max(values) - min(values):.2f})")


if __name__ == "__main__":
    main()
