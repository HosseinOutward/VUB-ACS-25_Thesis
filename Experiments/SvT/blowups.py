"""Why do frozen-round blow-ups happen? Co-occurrence, persistence, stage anatomy, raw-update statistics, round dependence."""

from __future__ import annotations

import logging
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from Experiments.SvT.decompose import BLOWUP_BITS, ROOTS, load, prepare, stages

PROBE = Path(__file__).resolve().parents[2] / "_/data/svt/si_probe/iid.pt"
CODECS = ("O", "T", "SR")


def flag_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """Add blown stage (argmax increment, S packet removed) and blow-up flag."""
    inc = np.stack(rows.inc).copy()
    inc[:, 0] -= rows.acq.to_numpy()
    return rows.assign(blow=(inc > BLOWUP_BITS).any(axis=1), stage=inc.argmax(axis=1) + 1, peak=inc.max(axis=1),
                       final_wmape=rows.wmape.map(lambda w: w[-1]), joint=list(stages(rows, "quantizer_prior_stage_rates")))


def raw_stats() -> pd.DataFrame:
    """Per (client, round 11-19) statistics of the raw delta subsample relative to round 10 / previous round."""
    probe = torch.load(PROBE, weights_only=True, map_location="cpu")
    x, counts = probe["samples"].double(), probe["counts"]
    bounds = np.cumsum([0, *counts])
    out = []
    for c in range(10):
        for r in range(11, 20):
            cur, ref, prev = x[r, c], x[10, c], x[r - 1, c]
            std = np.array([cur[a:b].std() / ref[a:b].std() for a, b in zip(bounds[:-1], bounds[1:])])
            tn = np.array([cur[a:b].norm() / ref[a:b].norm() for a, b in zip(bounds[:-1], bounds[1:])])
            out.append(dict(client_id=c, round_id=r, norm_ratio=float(cur.norm() / ref.norm()), max_tensor_norm_ratio=tn.max(),
                            max_scale_drift=std.max(), prev_corr=float(torch.corrcoef(torch.stack([cur, prev]))[0, 1]),
                            kurtosis=float(((cur - cur.mean()) ** 4).mean() / cur.var(unbiased=False) ** 2 - 3),
                            r10_corr=float(torch.corrcoef(torch.stack([cur, ref]))[0, 1])))
    return pd.DataFrame(out)


def auc(values: np.ndarray, label: np.ndarray) -> float:
    """P(value of blow-up row > value of non-blow-up row), ties half (Mann-Whitney)."""
    ranks = pd.Series(values).rank().to_numpy()
    n1, n0 = label.sum(), (~label).sum()
    return (ranks[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def main() -> None:
    logging.disable(logging.WARNING)
    data = {n: flag_rows(prepare(r)) for n, r in load().items() if n in CODECS}
    seeds = sorted(data["O"].seed.unique())
    fro = {n: d[d.round_id > 10] for n, d in data.items()}

    print("\n== 0. Counts (all rounds 10-19 / frozen 11-19 rows of 360 frozen) ==")
    for n, d in data.items():
        print(f"{n}: total {int(d.blow.sum())}, frozen {int(fro[n].blow.sum())}, trained {int((d.blow & (d.round_id == 10)).sum())}, "
              f"stage of blown row {d[d.blow].stage.value_counts().to_dict()}, peak median {d[d.blow].peak.median():.2f} max {d[d.blow].peak.max():.2f}")

    print("\n== 1. Co-occurrence across seeds: #(client, round) cells (frozen, 90 cells) by number of seeds (of 4) blown ==")
    for n, d in fro.items():
        per_cell = d.groupby(["client_id", "round_id"]).blow.sum()
        p = d.blow.mean()
        obs = per_cell.value_counts().reindex(range(5), fill_value=0)
        exp = [90 * comb(4, k) * p**k * (1 - p) ** (4 - k) for k in range(5)]
        # Row-level independence is not the right null for persistent clients: also test client-level and (client) clustering.
        print(f"{n}: p={p:.4f}  k seeds: observed {obs.tolist()}  expected-independent {np.round(exp, 2).tolist()}")
        cells = per_cell[per_cell >= 2]
        print(f"   cells with >=2 seeds: {[(c, r, int(k)) for (c, r), k in cells.items()]}")
        per_client = d.groupby("client_id").blow.sum()
        print(f"   blow rows per client (0-9): {per_client.tolist()}   per round (11-19): {d.groupby('round_id').blow.sum().tolist()}")
    print("Across codecs (frozen rows; overlap of blown (seed,client,round) vs independent expectation / of (client,round) cells):")
    for a, b in combinations(CODECS, 2):
        sa, sb = fro[a].set_index(["seed", "client_id", "round_id"]).blow, fro[b].set_index(["seed", "client_id", "round_id"]).blow
        both = int((sa & sb).sum())
        ca, cb = fro[a].groupby(["client_id", "round_id"]).blow.any(), fro[b].groupby(["client_id", "round_id"]).blow.any()
        print(f"  {a}-{b}: row overlap {both} (expected {sa.sum() * sb.sum() / len(sa):.2f}; |{a}|={int(sa.sum())}, |{b}|={int(sb.sum())}); "
              f"cell overlap {int((ca & cb).sum())} (expected {ca.sum() * cb.sum() / len(ca):.2f}; {int(ca.sum())}, {int(cb.sum())}); "
              f"clients {a}: {sorted(set(fro[a][fro[a].blow].client_id))} {b}: {sorted(set(fro[b][fro[b].blow].client_id))}")

    print("\n== 2. Persistence: per affected (seed, client): blown-stage rate by round 10..19 ('*' = blow-up), then final WMAPE % ==")
    for n, d in data.items():
        print(f"-- {n}")
        for (s, c), g in d[d.groupby(["seed", "client_id"]).blow.transform("any")].groupby(["seed", "client_id"]):
            g = g.sort_values("round_id")
            st = int(g[g.blow].stage.iloc[0])
            inc = np.stack(g.inc)[:, st - 1] - (g.acq.to_numpy() if st == 1 else 0)
            rate = " ".join(f"{v:4.2f}{'*' if b else ' '}" for v, b in zip(inc, g.blow))
            print(f"s{s} c{c} st{st} rate: {rate}\n          wmape: " + " ".join(f"{v:5.1f} " for v in g.final_wmape))
        after = []
        for (s, c), g in d.groupby(["seed", "client_id"]):
            g = g.sort_values("round_id").reset_index(drop=True)
            after += [bool(g.blow[i + k]) for i in g.index[g.blow & (g.round_id < 19)] for k in (1,) if i + k < len(g)]
        print(f"{n}: P(blown at r+1 | blown at r<19) = {np.mean(after):.2f} (n={len(after)}); unconditional frozen rate {fro[n].blow.mean():.3f}")

    print("\n== 3. Stage anatomy: blown row vs same (seed, client) previous round and vs non-blown median (stage of the blow) ==")
    for n, d in data.items():
        recs = []
        d = d.sort_values(["seed", "client_id", "round_id"])
        for (s, c), g in d.groupby(["seed", "client_id"]):
            g = g.reset_index(drop=True)
            for i in g.index[g.blow & (g.round_id > 10)]:
                st = g.stage[i] - 1
                col = lambda row, f: (np.stack(row.inc)[st] - (row.acq if st == 0 else 0), row.wmape[st], row.joint[st]) if f else None
                cur, prev = col(g.loc[i], 1), col(g.loc[i - 1], 1)
                recs.append((s, c, g.round_id[i], st + 1, *cur, *prev, g.final_wmape[i], g.final_wmape[i - 1], g.blow[i - 1]))
        ok = d[~d.blow & (d.round_id > 10)]
        print(f"-- {n}: cols = seed client round stage | rANS, stage-WMAPE%, joint-prior | prev-round same | final WMAPE cur, prev | prev blown")
        for r in recs:
            print("  " + " ".join(f"{v:.2f}" if isinstance(v, float) else str(v) for v in r))
        if recs:
            a = np.array([r[4:10] for r in recs], float)
            print(f"  median blown: rate {np.median(a[:, 0]):.2f} wmape {np.median(a[:, 1]):.1f} joint {np.median(a[:, 2]):.2f}; median previous-round: "
                  f"{np.median(a[:, 3]):.2f} {np.median(a[:, 4]):.1f} {np.median(a[:, 5]):.2f}; non-blown frozen medians (all stages): "
                  f"rate {np.median(np.stack(ok.inc)):.2f} joint {np.median(np.stack(ok.joint)):.2f}")
            print(f"  joint-prior in blown row > 1.05: {int((a[:, 2] > 1.05).sum())}/{len(a)}; wmape ratio cur/prev stage median {np.median(a[:, 1] / np.maximum(a[:, 4], 1e-9)):.2f}")

    print("\n== 4. Raw-update statistics, blow-up vs non-blow-up frozen rows (median blow | median ok | AUC; AUC>0.5 means larger in blow-ups) ==")
    raw = raw_stats()
    print("Raw stats are seed-independent (same trace); rows = (seed, client, round) of each codec, so AUC is row-weighted.")
    cols = [c for c in raw if c not in ("client_id", "round_id")]
    for n, d in fro.items():
        m = d.merge(raw, on=["client_id", "round_id"])
        lab = m.blow.to_numpy()
        print(f"-- {n} (n blow={lab.sum()}, ok={(~lab).sum()})")
        for c in cols:
            print(f"   {c:22s} {m[c][lab].median():8.3f} | {m[c][~lab].median():8.3f} | AUC {auc(m[c].to_numpy(), lab):.2f}")
    print("Cell-level, any codec blown (client, round): ")
    anyb = pd.concat(fro.values()).groupby(["client_id", "round_id"]).blow.any().rename("any").reset_index().merge(raw)
    lab = anyb["any"].to_numpy()
    for c in cols:
        print(f"   {c:22s} {anyb[c][lab].median():8.3f} | {anyb[c][~lab].median():8.3f} | AUC {auc(anyb[c].to_numpy(), lab):.2f}")
    print("Largest raw-stat cells (top 5 by max_scale_drift / norm_ratio / lowest prev_corr):")
    for c, asc in (("max_scale_drift", False), ("norm_ratio", False), ("prev_corr", True)):
        print(f"   {c}: " + ", ".join(f"(c{int(r.client_id)},r{int(r.round_id)}) {r[c]:.2f}" for _, r in raw.sort_values(c, ascending=asc).head(5).iterrows()))

    print("\n== 5. Blow-ups by round (rows over 40 seed-client pairs; round 10 = trained) ==")
    print(pd.DataFrame({n: d.groupby("round_id").blow.sum() for n, d in data.items()}).T.to_string())
    print("Number of distinct (seed, client) pairs that first blow at round r:")
    print(pd.DataFrame({n: d[d.blow].groupby(["seed", "client_id"]).round_id.min().value_counts().reindex(range(10, 20), fill_value=0) for n, d in data.items()}).T.to_string())


if __name__ == "__main__":
    main()
