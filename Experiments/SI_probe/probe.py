"""Held-out, tensor-stratified side-information probe on raw client deltas of the SVHN 30-client trace.

`extract` streams the deterministic trace once and caches a fixed per-tensor coordinate subsample;
`analyse` fits linear (and small MLP) predictors of clients 0-9 at rounds 10-19 from own-history and
other-client side information, and reports held-out residual fractions and Gaussian rate proxies.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from FL_code.FL_core.models import initialize_model
from FL_code.FL_core.trace import Trace
from FL_code.FL_core.utils import StateDictManager
from FL_code.run_fl import FLConfig

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "_/data/svt/si_probe"
BASE_CONFIG = ROOT / "Experiments/Protocol_test/plans/svhn_30c_fl_config.json"
DATA_FOLDER = Path("/home/hojjat/proj/proj/FL_WZ_Quant/FL_code/data")
DATASET_REVISION = "torchvision-svhn-train_32x32.mat-md5:e26dedcc434d2e4c54c9b2d4a06d8373"
CONFIGS: dict[str, dict[str, Any]] = {
    "iid": {},
    "alpha0.5": {"non_iid_partition": True, "dirichlet_alpha": 0.5},
    "alpha0.1": {"non_iid_partition": True, "dirichlet_alpha": 0.1},
    # Bridge to the August study: 5 workers, 5 local epochs, small lr (its optimiser and BN recalibration are not reproduced).
    "august_like": {"num_clients": 5, "local_epochs": 5, "batch_size": 500, "lr": 0.001},
}
ROUNDS, COORDS_PER_TENSOR = 20, 10_000
TARGET_ROUNDS = range(10, 20)
AGES = (1, 2, 3, 5)
FIT_DEVICE = torch.device("cuda:1")


def make_config(name: str) -> FLConfig:
    """Build the SVHN 30-client config with the dataset path made absolute and the partition overridden."""
    payload = json.loads(BASE_CONFIG.read_text()) | CONFIGS[name] | {"data_folder": str(DATA_FOLDER)}
    return FLConfig.model_validate(payload)


def extract(name: str) -> Path:
    """Stream rounds 0-19 on cuda:1 and cache `samples[round, client, coord]` for a fixed per-tensor subsample."""
    path = OUT / f"{name}.pt"
    if path.exists():
        return path
    cfg = make_config(name)
    manager = StateDictManager(initialize_model(cfg, torch.device("cpu")))
    generator = torch.Generator().manual_seed(0)
    picks = [torch.randperm(n, generator=generator)[:COORDS_PER_TENSOR].sort().values for n in manager.numels]
    index = torch.cat([pick + s.start for pick, s in zip(picks, manager.get_slices())])
    samples = torch.empty(ROUNDS, cfg.num_clients, len(index))
    trace = Trace(cfg, dataset_revision=DATASET_REVISION, device=FIT_DEVICE)
    for round_id, deltas in trace.stream(0, ROUNDS - 1):
        samples[round_id] = torch.stack([delta.cpu()[index] for delta in deltas])
        print(f"{name}: round {round_id + 1}/{ROUNDS}", flush=True)
    torch.save({"samples": samples, "names": manager.keys, "shapes": [tuple(s) for s in manager.shapes],
                "numels": manager.numels, "counts": [len(p) for p in picks]}, path.with_suffix(".tmp"))
    path.with_suffix(".tmp").rename(path)
    return path


@torch.no_grad()
def analyse(name: str) -> None:
    """Print held-out residual fractions, rate proxies, raw pooled R^2, tensor-type breakdown, diagnostics and MLP check."""
    data = torch.load(OUT / f"{name}.pt", weights_only=True)
    samples = data["samples"].to(FIT_DEVICE)
    numels, counts, names, shapes = data["numels"], data["counts"], data["names"], data["shapes"]
    kinds = [tensor_kind(n, len(s)) for n, s in zip(names, shapes)]
    clients = samples.shape[1]
    cases = [(t, c) for t in TARGET_ROUNDS for c in range(min(10, clients))]
    ts = torch.tensor([t for t, _ in cases], device=FIT_DEVICE)
    cs = torch.tensor([c for _, c in cases], device=FIT_DEVICE)
    num_tensors, p = len(names), 13
    split = torch.Generator().manual_seed(1)
    # Normalised Gram [tensor, age, half, p+1, p+1]; raw Gram pooled over tensors with true-size weights.
    gram = torch.zeros(num_tensors, len(AGES), 2, p + 1, p + 1, dtype=torch.float64, device=FIT_DEVICE)
    raw = torch.zeros(len(AGES), 2, p + 1, p + 1, dtype=torch.float64, device=FIT_DEVICE)
    energy = torch.zeros(num_tensors, dtype=torch.float64)
    stash: dict[int, list[tuple[torch.Tensor, torch.Tensor, int]]] = {a: [] for a in (1, 5)}
    offset = 0
    for k, (n, m) in enumerate(zip(counts, numels)):
        x = samples[:, :, offset:offset + n]
        offset += n
        half = torch.randperm(n, generator=split)[: n // 2], torch.randperm(n, generator=split)
        halves = torch.zeros(n, dtype=torch.bool)
        halves[half[0]] = True
        halves = halves.to(FIT_DEVICE)
        total = x.sum(1)
        others = lambda r: (total[r] - x[r, cs]) / (clients - 1)
        op5 = [others(ts - 1 - j) for j in range(5)]
        lower = torch.where((cs > 0)[:, None], x.cumsum(1)[ts, (cs - 1).clamp(min=0)] / cs.clamp(min=1)[:, None], 0.0)
        shared = [*op5, others(ts), lower, x[ts, (cs - 1) % clients]]
        y = x[ts, cs]
        scale = y.pow(2).mean(1, keepdim=True).sqrt().clamp(min=1e-30)
        for ai, a in enumerate(AGES):
            z = torch.stack([*(x[ts - a - j, cs] for j in range(5)), *shared, y], -1)
            for h, mask in enumerate((halves, ~halves)):
                zh = z[:, mask]
                zn = (zh / scale[..., None]).reshape(-1, p + 1).double()
                gram[k, ai, h] = zn.T @ zn
                zr = zh.reshape(-1, p + 1).double()
                raw[ai, h] += (m / n) * (zr.T @ zr)
            if a in stash:
                zn = (z / scale[..., None])
                fit, held = zn[:, halves].reshape(-1, p + 1), zn[:, ~halves].reshape(-1, p + 1)
                gen = torch.Generator(device=FIT_DEVICE).manual_seed(k)
                stash[a].append((fit[torch.randperm(len(fit), device=FIT_DEVICE, generator=gen)[:100_000]],
                                 held[torch.randperm(len(held), device=FIT_DEVICE, generator=gen)[:100_000]], m))
        energy[k] = (m / n) * y.double().pow(2).sum().cpu()
    weights = torch.tensor(numels, dtype=torch.float64)

    def fit_eval(g: torch.Tensor, idx: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        """Fit on half 0 of `g[..., half, p+1, p+1]`; return (in-sample, held-out) residual fractions."""
        out = []
        for fit_half, eval_half in ((0, 0), (0, 1)):
            gf, ge = g[..., fit_half, :, :], g[..., eval_half, :, :]
            ix = torch.tensor(idx, device=g.device, dtype=torch.long)
            yy = ge[..., p, p]
            if not idx:
                out.append(torch.ones_like(yy))
                continue
            a = gf[..., ix[:, None], ix[None, :]]
            ridge = 1e-8 * a.diagonal(dim1=-2, dim2=-1).mean(-1)
            beta = torch.linalg.solve(a + ridge[..., None, None] * torch.eye(len(idx), device=g.device, dtype=a.dtype),
                                      gf[..., ix, p].unsqueeze(-1)).squeeze(-1)
            ae, be = ge[..., ix[:, None], ix[None, :]], ge[..., ix, p]
            sse = yy - 2 * (beta * be).sum(-1) + (beta.unsqueeze(-2) @ ae @ beta.unsqueeze(-1)).squeeze(-1).squeeze(-1)
            out.append(sse / yy)
        return out[0], out[1]

    sets = predictor_sets()
    held: dict[tuple[str, int], torch.Tensor] = {}
    insample: dict[tuple[str, int], torch.Tensor] = {}
    for ai, a in enumerate(AGES):
        for label, idx in sets.items():
            ins, out = fit_eval(gram[:, ai], idx)
            held[label, a], insample[label, a] = out.cpu(), ins.cpu()
    report(name, held, kinds, weights, energy, raw, gram, fit_eval, sets)
    mlp_check(name, stash, kinds)


def tensor_kind(name: str, ndim: int) -> str:
    """Classify a parameter tensor for the breakdown."""
    if ndim == 4:
        return "conv"
    if ".fc." in name:
        return "fc"
    return "bn_weight" if name.endswith("weight") else "bn_bias"


def predictor_sets() -> dict[str, list[int]]:
    """Column indices into [own(a) x5, others_past t-1..t-5, same_all, same_lower, same_neighbour]."""
    own, op1, op5, same, lower, nb = [0, 1, 2, 3, 4], [5], [5, 6, 7, 8, 9], [10], [11], [12]
    return {
        "none": [], "own": own,
        "own+op1": own + op1, "own+op5": own + op5,
        "own+same_all": own + same, "own+same_lower": own + lower, "own+same_nb": own + nb,
        "own+op1+same_all": own + op1 + same, "own+op5+same_all": own + op5 + same,
        "op1": op1, "op5": op5, "same_all": same, "same_lower": lower, "same_nb": nb,
        "all13": list(range(13)),
    }


def report(name, held, kinds, weights, energy, raw, gram, fit_eval, sets) -> None:
    """Print every table for one configuration."""
    def agg(v: torch.Tensor, mask: torch.Tensor | None = None) -> float:
        w = weights if mask is None else weights * mask
        return float((w * v.double()).sum() / w.sum())

    def gain(a: str, ref: str, age: int, ref_age: int, mask: torch.Tensor | None = None) -> float:
        return agg(0.5 * torch.log2(held[ref, ref_age] / held[a, age]), mask)

    print(f"\n===== {name}: weighted held-out residual fraction (tensor-normalised, true-size weights) =====")
    header = "set".ljust(20) + "".join(f"age{a}".rjust(9) for a in AGES)
    print(header)
    for label in sets:
        print(label.ljust(20) + "".join(f"{agg(held[label, a]):9.4f}" for a in AGES))
    for title, ref_same_age in (("bits/coord saved vs own(a), same age", True), ("bits/coord saved vs own(1)", False)):
        print(f"\n----- {name}: {title} (0.5*log2(res_ref/res_set), positive = set better) -----")
        print(header)
        for label in list(sets)[2:]:
            print(label.ljust(20) + "".join(f"{gain(label, 'own', a, a if ref_same_age else 1):9.4f}" for a in AGES))

    kind_names = ["conv", "bn_weight", "bn_bias", "fc"]
    masks = {k: torch.tensor([kd == k for kd in kinds], dtype=torch.float64) for k in kind_names}
    print(f"\n----- {name}: tensor-type breakdown (age 1 unless stated) -----")
    print("type".ljust(11) + "coord%".rjust(8) + "energy%".rjust(9) + "".join(c.rjust(14) for c in (
        "own1", "own1+op5", "own1+same", "own5", "own5+same", "same_all", "g(op5|1)", "g(same|1)", "g(same|5)")))
    for k, mask in masks.items():
        row = [agg(held["own", 1], mask), agg(held["own+op5", 1], mask), agg(held["own+same_all", 1], mask),
               agg(held["own", 5], mask), agg(held["own+same_all", 5], mask), agg(held["same_all", 1], mask),
               gain("own+op5", "own", 1, 1, mask), gain("own+same_all", "own", 1, 1, mask),
               gain("own+same_all", "own", 5, 5, mask)]
        print(k.ljust(11) + f"{100 * float(mask @ weights / weights.sum()):8.2f}"
              + f"{100 * float(mask @ energy / energy.sum()):9.2f}" + "".join(f"{v:14.4f}" for v in row))
    top = energy.argsort(descending=True)[:3]
    print("top-3 energy tensors (raw delta energy share, coord share): "
          + ", ".join(f"#{int(i)}({kinds[int(i)]}) {100 * float(energy[i] / energy.sum()):.1f}% / {100 * float(weights[i] / weights.sum()):.2f}%" for i in top))

    print(f"\n----- {name}: pooled UN-normalised R^2, raw coordinates, true-size weighted (August style) -----")
    print("set".ljust(20) + "".join(f"in-s a{a}".rjust(10) + f"held a{a}".rjust(10) for a in AGES))
    for label in ("own", "own+op1", "own+op5", "own+same_all", "own+op5+same_all", "all13", "same_all"):
        cells = []
        for ai in range(len(AGES)):
            gr = raw[ai].cpu()
            tot = gr[0] + gr[1]
            ix = torch.tensor(sets[label])
            beta = torch.linalg.solve(gr[0][ix[:, None], ix] + 1e-10 * torch.eye(len(ix), dtype=torch.float64) * gr[0][ix, ix].mean(), gr[0][ix, 13])
            r2 = lambda g: float(1 - (g[13, 13] - 2 * beta @ g[ix, 13] + beta @ g[ix[:, None], ix] @ beta) / g[13, 13])
            cells.append(f"{r2(gr[0]):10.4f}{r2(gr[1]):10.4f}")
        print(label.ljust(20) + "".join(cells))

    g = gram[:, 0].sum(1).cpu()
    cos = lambda i, j: g[:, i, j] / (g[:, i, i] * g[:, j, j]).sqrt()
    # Client-specific parts: target minus same-round all-client mean, own t-1 minus the others' t-1 mean.
    u_v = (g[:, 13, 0] - g[:, 13, 5] - g[:, 10, 0] + g[:, 10, 5])
    uu = g[:, 13, 13] - 2 * g[:, 13, 10] + g[:, 10, 10]
    vv = g[:, 0, 0] - 2 * g[:, 0, 5] + g[:, 5, 5]
    print(f"\n----- {name}: diagnostics, pooled cosine per tensor type (age 1; weighted mean [min, max over tensors]) -----")
    for label, vals in (("own(t-1) ~ y", cos(13, 0)), ("others_mean(t-1) ~ y", cos(13, 5)), ("others_mean(t) ~ y", cos(13, 10)),
                        ("neighbour(t) ~ y", cos(13, 12)), ("others_mean(t-1) ~ others_mean(t)", cos(5, 10)),
                        ("client-specific part t vs t-1", u_v / (uu * vv).sqrt())):
        cells = []
        for k, mask in masks.items():
            sel = mask.bool()
            if not sel.any():
                continue
            cells.append(f"{k}={agg(vals, mask):.2f}[{float(vals[sel].min()):.2f},{float(vals[sel].max()):.2f}]")
        print(label.ljust(36) + "  ".join(cells))


class SkipMLP(torch.nn.Module):
    """Two hidden layers of 64 plus a linear skip, so the non-linear model contains the linear one."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(width, 1)
        self.mlp = torch.nn.Sequential(torch.nn.Linear(width, 64), torch.nn.ReLU(), torch.nn.Linear(64, 64),
                                       torch.nn.ReLU(), torch.nn.Linear(64, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x) + self.mlp(x)


@torch.enable_grad()
def mlp_check(name: str, stash, kinds) -> None:
    """Compare a shared 2x64 MLP with a shared linear fit on identical rows, metric weighted by true tensor size."""
    own = lambda a: list(range(5))
    configs = {"own1": (1, own(1)), "own1+same": (1, own(1) + [10]), "own1+op5": (1, own(1) + list(range(5, 10))),
               "own5": (5, own(5)), "own5+same": (5, own(5) + [10])}
    print(f"\n----- {name}: non-linear check, weighted held-out residual fraction (shared model across tensors, normalised rows) -----")
    print("set".ljust(14) + "linear".rjust(10) + "MLP".rjust(10) + "  | MLP bits saved vs MLP own(age)")
    results: dict[str, float] = {}
    for label, (age, idx) in configs.items():
        ix = torch.tensor(idx, device=FIT_DEVICE)
        fit = torch.cat([f for f, _, _ in stash[age]])
        w = torch.cat([torch.full((len(f),), m / len(f), device=FIT_DEVICE) for f, _, m in stash[age]])
        w = (w / w.mean()).float()
        torch.manual_seed(0)
        net = SkipMLP(len(idx)).to(FIT_DEVICE)
        steps = 4000
        opt = torch.optim.Adam(net.parameters(), 2e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        for _ in range(steps):
            b = torch.randint(0, len(fit), (32768,), device=FIT_DEVICE)
            loss = (w[b] * (net(fit[b][:, ix]).squeeze(-1) - fit[b][:, 13]).pow(2)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        x = fit[:, ix].double()
        beta = torch.linalg.solve(x.T @ (w[:, None].double() * x) + 1e-8 * torch.eye(len(idx), device=FIT_DEVICE, dtype=torch.float64),
                                  x.T @ (w.double() * fit[:, 13].double()))
        tot_lin = tot_mlp = tot_w = 0.0
        for _, held, m in stash[age]:
            xh, yh = held[:, ix], held[:, 13]
            tot_lin += m * float((yh.double() - xh.double() @ beta).pow(2).mean())
            tot_mlp += m * float((yh - net(xh).squeeze(-1)).pow(2).mean())
            tot_w += m
        results[label] = tot_mlp / tot_w
        ref = results["own1" if age == 1 else "own5"]
        print(label.ljust(14) + f"{tot_lin / tot_w:10.4f}{tot_mlp / tot_w:10.4f}  | {0.5 * torch.log2(torch.tensor(ref / results[label])):.4f}")


SCALE_AGES = (1, 2, 5)
LOG2E = 1.4426950408889634


@torch.no_grad()
def analyse_scale(name: str, nonzero_only: bool) -> None:
    """Held-out prediction of log|x| and of sign(x), converted to Laplace-NLL and sign cross-entropy bits/coordinate.

    Same cases, coordinate split and true-size tensor weighting as `analyse`. Columns of the log-magnitude design:
    [const, own(a) x5, others_past t-1..t-5, same_all, same_lower, target].
    """
    data = torch.load(OUT / f"{name}.pt", weights_only=True)
    samples = data["samples"].to(FIT_DEVICE)
    numels, counts, names, shapes = data["numels"], data["counts"], data["names"], data["shapes"]
    kinds = [tensor_kind(n, len(s)) for n, s in zip(names, shapes)]
    clients = samples.shape[1]
    cases = [(t, c) for t in TARGET_ROUNDS for c in range(min(10, clients))]
    ts = torch.tensor([t for t, _ in cases], device=FIT_DEVICE)
    cs = torch.tensor([c for _, c in cases], device=FIT_DEVICE)
    const, own, op1, op5, same, lower = [0], [1, 2, 3, 4, 5], [6], [6, 7, 8, 9, 10], [11], [12]
    sets = {"none": const, "own": const + own, "own+op1": const + own + op1, "own+op5": const + own + op5,
            "own+same_all": const + own + same, "own+same_lower": const + own + lower,
            "own+op5+same_all": const + own + op5 + same,
            "op1": const + op1, "op5": const + op5, "same_all": const + same, "same_lower": const + lower}
    sign_ctx = {"none": [], "own1": ["o1"], "same_all": ["s"], "op1": ["p"], "own1+same": ["o1", "s"],
                "own1+op1": ["o1", "p"], "own1+op1+same": ["o1", "p", "s"], "own5": ["o5"], "own5+same": ["o5", "s"]}
    mse = {(l, a): torch.zeros(len(names)) for l in sets for a in SCALE_AGES}
    nll = {(l, a): torch.zeros(len(names)) for l in sets for a in SCALE_AGES}
    sign = {l: torch.zeros(len(names)) for l in sign_ctx}
    zero_frac = torch.zeros(len(names))
    split = torch.Generator().manual_seed(1)
    offset = 0
    for k, n in enumerate(counts):
        x = samples[:, :, offset:offset + n]
        offset += n
        train = torch.zeros(n, dtype=torch.bool)
        train[torch.randperm(n, generator=split)[: n // 2]] = True
        torch.randperm(n, generator=split)
        train = train.to(FIT_DEVICE)
        y = x[ts, cs]
        x = x / y.pow(2).mean(1).sqrt().clamp(min=1e-30).mean()  # tensor-level scale; eps below is then 1e-3 * tensor RMS
        y, ax = x[ts, cs], x.abs()
        eps = 1e-3
        tot_abs, tot = ax.sum(1), x.sum(1)
        others_abs = lambda r: (tot_abs[r] - ax[r, cs]) / (clients - 1)
        feats = lambda v: torch.log(v + eps)
        op_cols = [feats(others_abs(ts - 1 - j)) for j in range(5)]
        same_col = feats(others_abs(ts))
        lower_abs = torch.where((cs > 0)[:, None], ax.cumsum(1)[ts, (cs - 1).clamp(min=0)] / cs.clamp(min=1)[:, None], 0.0)
        target = torch.log(y.abs() + eps)
        keep = (y != 0) if nonzero_only else torch.ones_like(y, dtype=torch.bool)
        fit_rows, eval_rows = keep & train, keep & ~train
        zero_frac[k] = float((y == 0).float().mean())
        for a in SCALE_AGES:
            z = torch.stack([torch.ones_like(y), *(feats(ax[ts - a - j, cs]) for j in range(5)), *op_cols, same_col,
                             feats(lower_abs), target], -1)
            for label, idx in sets.items():
                ix = torch.tensor(idx, device=FIT_DEVICE)
                zf = z[fit_rows][..., ix].double()
                beta = torch.linalg.solve(zf.T @ zf + 1e-8 * torch.eye(len(idx), device=FIT_DEVICE, dtype=torch.float64),
                                          zf.T @ z[fit_rows][:, 13].double()).float()
                pred = [(z[rows][..., ix] @ beta).clamp(-8, 8) for rows in (fit_rows, eval_rows)]
                xs = [y[rows].abs() for rows in (fit_rows, eval_rows)]
                calib = torch.log((xs[0] * torch.exp(-pred[0])).mean())
                mse[label, a][k] = float((pred[1] - z[eval_rows][:, 13]).pow(2).mean())
                b = torch.exp(pred[1] + calib)
                nll[label, a][k] = float((torch.log2(2 * b) + xs[1] / b * LOG2E).mean())
        bits = {"o1": (x[ts - 1, cs] > 0), "o5": (x[ts - 5, cs] > 0), "s": ((tot[ts] - y) > 0), "p": ((tot[ts - 1] - x[ts - 1, cs]) > 0)}
        pos = y > 0
        for label, ctx in sign_ctx.items():
            cell = sum((bits[c].long() << i for i, c in enumerate(ctx)), torch.zeros_like(pos, dtype=torch.long))
            cells = 2 ** len(ctx)
            counts_pos = torch.zeros(cells, device=FIT_DEVICE).index_add_(0, cell[fit_rows], pos[fit_rows].float())
            counts_all = torch.bincount(cell[fit_rows], minlength=cells).float()
            q = ((counts_pos + 0.5) / (counts_all + 1))[cell[eval_rows]]
            sign[label][k] = float(-torch.log2(torch.where(pos[eval_rows], q, 1 - q)).mean())
    weights = torch.tensor(numels, dtype=torch.float64)
    masks = {t: torch.tensor([kd == t for kd in kinds], dtype=torch.float64) for t in ("conv", "bn_weight", "bn_bias", "fc")}
    agg = lambda v, m=None: float(((weights if m is None else weights * m) * v.double()).sum() / (weights if m is None else weights * m).sum())
    saved = lambda l, a, ra, m=None: agg(nll["own", ra] - nll[l, a], m)
    print(f"\n[{name}] nonzero_only={nonzero_only}; exact-zero target fraction (true-size weighted): all {agg(zero_frac):.3f}"
          + "".join(f", {t} {agg(zero_frac, m):.3f}" for t, m in masks.items()))
    head = "set".ljust(20) + "".join(f"age{a}".rjust(10) for a in SCALE_AGES)
    print(f"\n===== {name}: log|x| held-out MSE (weighted; none = per-tensor constant) =====\n{head}")
    for l in sets:
        print(l.ljust(20) + "".join(f"{agg(mse[l, a]):10.4f}" for a in SCALE_AGES))
    print(f"\n----- {name}: Laplace NLL bits/coord (weighted, per-case-normalised units; differences are what matter) -----\n{head}")
    for l in sets:
        print(l.ljust(20) + "".join(f"{agg(nll[l, a]):10.4f}" for a in SCALE_AGES))
    for title, same_age in (("bits saved vs own(a), same age", True), ("bits saved vs own(1)", False)):
        print(f"\n----- {name}: NLL {title} (positive = better) -----\n{head}")
        for l in list(sets)[2:]:
            print(l.ljust(20) + "".join(f"{saved(l, a, a if same_age else 1):10.4f}" for a in SCALE_AGES))
    print(f"\n----- {name}: NLL bits saved vs own(a) by tensor type (a=1 | a=5) -----")
    for t, m in masks.items():
        print(t.ljust(10) + "".join(f"  {l}: {saved(l, 1, 1, m):.4f}|{saved(l, 5, 5, m):.4f}" for l in ("own+op5", "own+same_all", "own+op5+same_all")))
    print(f"\n----- {name}: sign cross-entropy bits/coord (weighted held-out; contingency table per tensor) -----")
    for l in sign_ctx:
        print(l.ljust(16) + f"{agg(sign[l]):8.4f}" + "".join(f"  {t}={agg(sign[l], m):.4f}" for t, m in masks.items()))
    print("sign saved vs own1: own1+same %.4f, own1+op1+same %.4f; vs own5: own5+same %.4f" % (
        agg(sign["own1"] - sign["own1+same"]), agg(sign["own1"] - sign["own1+op1+same"]), agg(sign["own5"] - sign["own5+same"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["extract", "analyse", "analyse_scale", "analyse_scale_nz"])
    parser.add_argument("config", choices=list(CONFIGS))
    args = parser.parse_args()
    extract(args.config)
    if args.stage == "analyse":
        analyse(args.config)
    if args.stage.startswith("analyse_scale"):
        analyse_scale(args.config, args.stage.endswith("_nz"))
