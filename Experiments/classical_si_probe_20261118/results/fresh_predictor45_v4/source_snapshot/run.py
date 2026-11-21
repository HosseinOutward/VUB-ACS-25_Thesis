"""Quick matched classical source-coding screen; every fit and rANS stream runs on CPU."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch

from . import ecvq_adapter, lattice_adapter, lloyd_adapter, tcq_adapter
from .conditional_transport import evaluate_transport, fit_prior
from .config import load_plan
from .predictors import fit_predictions


def errors(target: np.ndarray, decoded: np.ndarray) -> dict[str, float]:
    """Return distortion in original gradient units and raw WMAPE percentage."""
    return {"mse": float(np.mean((target - decoded)**2)),
        "mae": float(np.mean(np.abs(target - decoded))), "target_abs": float(np.mean(np.abs(target))),
        "wmape": float(100 * np.abs(target - decoded).sum() / np.abs(target).sum())}


def main() -> None:
    """Evaluate one explicit plan and append complete per-operating-point records as work progresses."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    args = parser.parse_args()
    plan = load_plan(args.plan)
    root = Path(__file__).resolve().parent
    source = json.loads((root / plan.data_variant / "manifest.json").read_text())
    source_files = sorted([*root.glob("*.py"), *(p for p in (root / "vendor").rglob("*") if p.is_file() and "__pycache__" not in p.parts)])
    source_hash = hashlib.sha256(b"".join(p.read_bytes() for p in source_files if p.name not in {"plot.py", "live_plot.py"})).hexdigest()
    identity = {"plan": plan.model_dump(mode="json"), "data": source, "code_sha256": source_hash}
    manifest = plan.output_root / "test_config.json"
    assert not manifest.exists(), f"Use a fresh output root: {plan.output_root}"
    plan.output_root.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({"identity": identity}, indent=2) + "\n")
    for path in source_files:
        target = plan.output_root / "source_snapshot" / path.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    torch.set_num_threads(1)
    methods = {"lloyd": lloyd_adapter.fit_plain_models, "ecvq": ecvq_adapter.fit_models, "wz_gla": lloyd_adapter.fit_models,
        "modulo": lattice_adapter.fit_grid_models, "tcq": tcq_adapter.fit_models, "discus": tcq_adapter.fit_discus_models}
    predictor_records: list[dict[str, Any]] = []
    for tensor_id, round_id, client in plan.cases:
        started = perf_counter()
        case = f"t{tensor_id}_r{round_id}_c{client}"
        data = np.load(root / plan.data_variant / f"tensor{tensor_id}.npz")
        samples, split = data["samples"], data["split"]
        train, cal, test = (split == value for value in range(3))
        x = samples[round_id, client].astype(np.float64)
        own_history = samples[round_id-plan.history:round_id, client].T.astype(np.float64)
        all_history = samples[round_id-plan.history:round_id].reshape(plan.history * 30, -1).T.astype(np.float64)
        own = fit_predictions(own_history, x, split, plan.predictor_seed)
        full = fit_predictions(all_history, x, split, plan.predictor_seed)
        if np.mean((x[cal] - full["mean"][cal])**2) > np.mean((x[cal] - own["mean"][cal])**2):
            full["mean"], full["model"] = own["mean"].copy(), "own_fallback"
        for scope, prediction in (("own", own), ("all30", full)):
            predictor_records.append({"case": case, "tensor": tensor_id, "round": round_id, "client": client,
                "scope": scope, "predictor": prediction["model"], "features": prediction["features"],
                **errors(x[test], prediction["mean"][test])})
        path = plan.output_root / "cases/probe" / case / "compression_records.csv"
        path.parent.mkdir(parents=True)
        artifacts: dict[str, np.ndarray] = {}
        with path.open("w", newline="") as handle:
            writer: csv.DictWriter[str] | None = None
            for scope, prediction in (("own", own), ("all30", full)):
                for encoder_own in (False, True):
                    shift = own["mean"] if encoder_own else np.zeros_like(x)
                    residual, si = x - shift, prediction["mean"] - shift
                    context = np.column_stack((si, prediction["log_scale"]))
                    for family, fit in methods.items():
                        decoder_si = context if family == "wz_gla" else si
                        seeds = plan.seeds if family in {"modulo", "wz_gla"} else plan.seeds[:1]
                        for seed in seeds:
                            models = fit(residual[train], decoder_si[train], seed=seed, levels=plan.levels)
                            candidates: list[tuple[Any, float, float]] = []
                            for model in models:
                                symbols = model.encode(residual[cal])
                                reconstructed = model.decode(symbols, decoder_si[cal]) + shift[cal]
                                train_symbols = model.encode(residual[train])
                                if model.alphabet_size == 1:
                                    rate = 0.
                                else:
                                    prior = fit_prior(train_symbols, context[train], model.alphabet_size)
                                    probs = prior.probabilities(context[cal])
                                    rate = float(-np.log2(probs[np.arange(len(symbols)), symbols]).mean())
                                candidates.append((model, rate, float(np.mean((x[cal] - reconstructed)**2))))
                            # Common Lagrange weights define matched curve points before averaging cases.
                            selected: dict[int, list[float]] = {}
                            variance = float(np.var(x[train]))
                            for weight in (0., .003, .01, .03, .1, .3, 1.):
                                choice = min(range(len(candidates)), key=lambda i: candidates[i][2] / variance + weight * candidates[i][1])
                                selected.setdefault(choice, []).append(weight)
                            for index, weights in selected.items():
                                model, cal_rate, cal_mse = candidates[index]
                                cal_symbols = model.encode(residual[cal])
                                symbols = model.encode(residual[test])
                                reconstructed = model.decode(symbols, decoder_si[test]) + shift[test]
                                if model.alphabet_size == 1:
                                    probabilities = np.ones((len(symbols), 1))
                                    marginal = probabilities
                                    prior_kind = "constant"
                                else:
                                    prior = fit_prior(cal_symbols, context[cal], model.alphabet_size)
                                    probabilities = prior.probabilities(context[test])
                                    marginal = np.broadcast_to(prior.marginal, probabilities.shape)
                                    prior_kind = prior.kind
                                transport = evaluate_transport(symbols, probabilities, lanes=16)
                                marginal_transport = transport if prior_kind in {"marginal", "constant"} else evaluate_transport(symbols, marginal, lanes=16)
                                marginal_rate = float(-np.log2(marginal[np.arange(len(symbols)), symbols]).mean())
                                transport_id = f"{scope}_e{int(encoder_own)}_{family}_s{seed}_m{index}"
                                artifacts[f"{scope}_e{int(encoder_own)}_cal_context"] = context[cal]
                                artifacts[f"{scope}_e{int(encoder_own)}_test_context"] = context[test]
                                artifacts[f"{transport_id}_cal_symbols"] = cal_symbols.astype(np.uint8)
                                artifacts[f"{transport_id}_test_symbols"] = symbols.astype(np.uint8)
                                duplicate_seeds = plan.seeds if family not in {"modulo", "wz_gla"} else (seed,)
                                for recorded_seed, weight in ((s, w) for s in duplicate_seeds for w in weights):
                                    row = {"case": case, "tensor": tensor_id, "round": round_id, "client": client,
                                        "tensor_numel": source["tensors"][tensor_id]["numel"],
                                        "family": family, "model": model.name, "scope": scope, "encoder_own": encoder_own,
                                        "seed": recorded_seed, "predictor_seed": plan.predictor_seed, "deterministic_reused": family not in {"modulo", "wz_gla"},
                                        "operating_lambda": weight,
                                        "level": getattr(model, "requested_levels", model.alphabet_size),
                                        "beta": getattr(model, "beta", -1.), "alphabet": model.alphabet_size,
                                        "transport_id": transport_id, "prior_model": prior_kind,
                                        "fine_levels": len(model.codebook) if hasattr(model, "codebook") else model.alphabet_size,
                                        "fixed_bits": float(np.ceil(np.log2(model.alphabet_size))),
                                        "nominal_rate": model.nominal_rate, "cal_rate": cal_rate, "cal_mse": cal_mse,
                                        "marginal_rate": marginal_rate, **transport, **errors(x[test], reconstructed),
                                        "marginal_rans_rate": marginal_transport["rans_bits"],
                                        "oracle_full_si_prior_rate": transport["analytic_bits"] if scope == "all30" else None,
                                        "oracle_full_si_rans_rate": transport["rans_bits"] if scope == "all30" else None,
                                        "temporal_si_prior_rate": transport["analytic_bits"] if scope == "own" else None,
                                        "temporal_si_rans_rate": transport["rans_bits"] if scope == "own" else None,
                                        "alias_fraction": float(np.mean(np.abs(model.decode(symbols, si[test]) - model.fine_quantized(residual[test])) > model.parameters.epsilon / 2)) if family == "modulo" else -1.,
                                        "test_positions": int(test.sum()), "train_positions": int(train.sum()), "cal_positions": int(cal.sum())}
                                    if writer is None:
                                        writer = csv.DictWriter(handle, fieldnames=list(row))
                                        writer.writeheader()
                                    writer.writerow(row)
                                handle.flush()
                            print(f"{case} {scope} enc_own={encoder_own} {family} seed={seed}: {len(selected)} points", flush=True)
        np.savez_compressed(path.parent / "transport_symbols.npz", **artifacts)
        (path.parent / "complete.json").write_text(json.dumps({"case": case, "seconds": perf_counter() - started}))
        print(f"DONE {case}: {perf_counter() - started:.1f}s", flush=True)
        pred_path = plan.output_root / "predictors.json"
        pred_path.write_text(json.dumps(predictor_records, indent=2) + "\n")
    assert not torch.cuda.is_initialized(), "The classical probe unexpectedly initialized CUDA"
    (plan.output_root / "complete.json").write_text(json.dumps({"cases": len(plan.cases)}))


if __name__ == "__main__":
    main()
