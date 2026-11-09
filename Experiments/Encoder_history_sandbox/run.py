from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from Experiments.Protocol_test.rd_metrics import rd_curve_gap
from Experiments.Protocol_test.sparse_replay import load_fl_config
from FL_code.FL_core.models import initialize_model
from FL_code.FL_core.utils import StateDictManager, normalization_params
from FL_code.cancer_protocol.wz_quantizer import WZcfgQuant, WZQuantizerCancer, new_rnn_model


ROOT = Path(__file__).resolve().parents[2]
SETUP = ROOT / "_/data/s_codec/setup_svhn_20261019"
SEED = 31415
HISTORY_COUNT = 4


def load_rows() -> tuple[dict[str, Any], dict[str, dict[str, torch.Tensor]]]:
    """Load the bootstrap target and own past raw gradients for client zero."""
    manifest = json.loads((SETUP / "manifest.json").read_text())
    checkpoint = SETUP / manifest["server_checkpoint"]
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    plan = manifest["plan"]
    config_path = Path(plan["fl_config"])
    if not config_path.is_absolute():
        config_path = SETUP / config_path
    manager = StateDictManager(initialize_model(load_fl_config(config_path), torch.device("cpu")))
    layer_id = int(np.argmax(manager.numels))
    bounds = manager.get_slices()[layer_id]
    layer_name = manager.keys[layer_id]
    history = state["initial_history"]
    assert len(history) >= 5 and len(history[4]) > 0
    count = min(16_384, bounds.stop - bounds.start)
    assert count == 16_384, f"Largest parameter layer {layer_name} has only {count} coordinates."
    generator = torch.Generator().manual_seed(SEED)
    coordinates = torch.randperm(bounds.stop - bounds.start, generator=generator)[:count] + bounds.start
    split_indices = {"train": coordinates[:8_192], "valid": coordinates[8_192:12_288], "test": coordinates[12_288:]}
    vectors = [history[round_id][0] for round_id in range(5)]
    rows = {
        split: {
            "target_raw": vectors[4][indices].float().clone(),
            "history_raw": torch.stack([vectors[round_id][indices].float() for round_id in range(4)], dim=1),
        }
        for split, indices in split_indices.items()
    }
    metadata = {
        "setup_checkpoint": str(checkpoint.relative_to(ROOT)), "client_id": 0,
        "target_round": 4, "encoder_history_rounds": [0, 1, 2, 3],
        "layer_name": layer_name, "layer_slice": [bounds.start, bounds.stop],
        "sampled_indices": coordinates.tolist(),
        "split_indices": {key: value.tolist() for key, value in split_indices.items()},
        "seed": SEED, "source_rounds_are_identity_bootstrap": True,
        "caveat": "Bootstrap coordinate-heldout diagnostic; not a round-10 protocol or S mismatch test.",
    }
    del state
    return metadata, rows


def prepare_rows(rows: dict[str, dict[str, torch.Tensor]], device: torch.device) -> tuple[dict[str, dict[str, torch.Tensor]], tuple[float, float]]:
    """Normalize all columns using scale and center fitted from train target coordinates."""
    scale, center = normalization_params(rows["train"]["target_raw"])
    result: dict[str, dict[str, torch.Tensor]] = {}
    for split, raw in rows.items():
        target = ((raw["target_raw"] - center) / scale).to(device).unsqueeze(1)
        history = ((raw["history_raw"] - center) / scale).to(device)
        result[split] = {"x": target, "history": history, "si": history}
    return result, (scale, center)


def model_input(rows: dict[str, torch.Tensor], use_history: bool) -> torch.Tensor:
    """Return scalar target input or its target plus encoder-history columns."""
    return torch.cat((rows["x"], rows["history"]), dim=1) if use_history else rows["x"]


def hard_validation(model: torch.nn.Module, rows: dict[str, torch.Tensor], use_history: bool, denominator: float, reconst_ld: float) -> float:
    """Score hard reconstructions and native conditional-prior rates on a held-out split."""
    model.eval()
    with torch.inference_mode():
        bins, _ = model.encode(model_input(rows, use_history), force_softmax=True)
        codes = [F.one_hot(symbols, num_classes=2).float() for symbols in bins]
        reconstructions = model.decode(codes, rows["si"])
        priors = model.get_priors(codes, rows["si"], force_softmax=True)
        sample_ids = torch.arange(len(bins[0]), device=rows["x"].device)
        score = torch.stack([
            (reconst_ld / denominator) * (reconstruction - rows["x"]).square().mean()
            - torch.log(prior[sample_ids, symbols] + 1e-12).mean()
            for reconstruction, symbols, prior in zip(reconstructions, bins, priors, strict=True)
        ]).mean()
        return float(score)


def train_select(
    model: torch.nn.Module, train: dict[str, torch.Tensor], valid: dict[str, torch.Tensor],
    use_history: bool, history_only: bool, steps: int, batches: torch.Tensor,
    config: WZcfgQuant, denominator: float, seed: int,
) -> tuple[dict[str, Any], list[dict[str, float]]]:
    """Train fixed batches and retain the best initial, intermediate, or final validation checkpoint."""
    if history_only:
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        input_weight = model.encoder.input_layers[0].weight
        input_weight.requires_grad_(True)
        input_weight.register_hook(lambda gradient: torch.cat((torch.zeros_like(gradient[:, :1]), gradient[:, 1:]), dim=1))
    optimizer = torch.optim.Adam((parameter for parameter in model.parameters() if parameter.requires_grad), lr=config.lr)
    perturb_rng = torch.Generator(device=train["x"].device).manual_seed(seed)
    best_score = hard_validation(model, valid, use_history, denominator, config.reconst_ld)
    best = {"step": 0, "objective": best_score}
    best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    curve = [{"step": 0.0, "validation_objective": best_score}]
    model.train()
    for step in range(steps):
        indices = batches[step].to(train["x"].device)
        inputs = model_input(train, use_history)[indices]
        optimizer.zero_grad(set_to_none=True)
        loss = WZQuantizerCancer.compute_loss(
            model, (inputs,), train["si"][indices], step, config, None, denominator, perturb_rng,
        )
        loss.backward()
        optimizer.step()
        if (step + 1) % 20 == 0 or step + 1 == steps:
            score = hard_validation(model, valid, use_history, denominator, config.reconst_ld)
            curve.append({"step": float(step + 1), "validation_objective": score})
            if score < best_score:
                best_score, best = score, {"step": step + 1, "objective": score}
                best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            model.train()
    model.load_state_dict(best_state)
    return best, curve


def measure(
    model: torch.nn.Module, test: dict[str, torch.Tensor], train: dict[str, torch.Tensor],
    use_history: bool, factor: tuple[float, float],
) -> dict[str, Any]:
    """Report stage marginal and native joint-prior rates with raw-space test distortion."""
    model.eval()
    with torch.inference_mode():
        train_bins, _ = model.encode(model_input(train, use_history), force_softmax=True)
        bins, _ = model.encode(model_input(test, use_history), force_softmax=True)
        codes = [F.one_hot(symbols, num_classes=2).float() for symbols in bins]
        reconstructions = model.decode(codes, test["si"])
        priors = model.get_priors(codes, test["si"], force_softmax=True)
        marginals = []
        for symbols in train_bins:
            counts = torch.bincount(symbols, minlength=2).float()
            marginals.append((counts + 1e-12) / (counts.sum() + 2e-12))
        ids = torch.arange(len(bins[0]), device=test["x"].device)
        scale, center = factor
        raw_target = test["x"][:, 0] * scale + center
        marginal_bits, joint_bits, mse, wmape = [], [], [], []
        for symbols, prior, reconstruction, marginal in zip(bins, priors, reconstructions, marginals, strict=True):
            marginal_bits.append(float(-torch.log2(marginal[symbols]).mean()))
            joint_bits.append(float(-torch.log2(prior[ids, symbols] + 1e-12).mean()))
            raw_reconstruction = reconstruction[:, 0] * scale + center
            error = raw_reconstruction - raw_target
            mse.append(float(error.square().mean()))
            wmape.append(float(error.abs().sum() / raw_target.abs().sum().clamp_min(1e-12) * 100))
    wmape_db = (20 * np.log10(np.maximum(wmape, 1e-12) / 100)).tolist()
    return {
        "marginal_stage_bits": marginal_bits, "native_joint_prior_stage_bits": joint_bits,
        "cumulative_marginal_bits": np.cumsum(marginal_bits).tolist(),
        "cumulative_native_joint_prior_bits": np.cumsum(joint_bits).tolist(),
        "stage_mse_raw": mse, "stage_wmape_raw_percent": wmape,
        "stage_wmape_db": wmape_db,
        "near_zero_joint_prior_stage_increment_below_0_01": [rate < 0.01 for rate in joint_bits],
        "nonimproving_distortion_stage": [False, *(
            current >= previous for previous, current in zip(wmape_db, wmape_db[1:]))],
    }


def run(args: argparse.Namespace) -> Path:
    """Run one fixed-split, one-seed diagnostic and save a report outside source fingerprints."""
    torch.set_num_threads(2)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    metadata, raw = load_rows()
    data, factors = prepare_rows(raw, device)
    del raw
    train = data["train"]
    denominator = float(train["x"].square().mean().item() / 2 + 1e-8)
    config = WZcfgQuant(
        bins_per_plane=2, num_planes=3, norm_slices=(slice(0, len(train["x"])),),
        hidden_dim=32, layers=2, shared_heads=False, train_epochs=args.base_steps,
        train_batch_size=args.batch_size, lr=0.002, tau=1.0,
    )
    batch_rng = torch.Generator().manual_seed(SEED + 1)
    base_batches = torch.randint(len(train["x"]), (args.base_steps, args.batch_size), generator=batch_rng)
    continuation_batches = torch.randint(len(train["x"]), (args.continuation_steps, args.batch_size), generator=batch_rng)
    started = time.perf_counter()

    torch.manual_seed(SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(SEED)
    baseline = new_rnn_model(3, 2, HISTORY_COUNT, False, 32, 2, False, encoder_input_dim=1).to(device)
    torch.manual_seed(SEED + 2)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(SEED + 2)
    baseline_choice, baseline_curve = train_select(
        baseline, train, data["valid"], False, False, args.base_steps, base_batches,
        config.model_copy(update={"train_epochs": args.base_steps}), denominator, SEED + 2,
    )
    baseline_state = {key: value.detach().clone() for key, value in baseline.state_dict().items()}
    reports: dict[str, Any] = {
        "scalar_frozen_baseline": {
            "validation_checkpoint": baseline_choice, "validation_curve": baseline_curve,
            "test_rd": measure(baseline, data["test"], train, False, factors),
        }
    }

    variants = (
        ("scalar_continued", False, False, False),
        ("history_only_real", True, False, True),
        ("history_only_shuffled", True, True, True),
        ("history_joint_real", True, False, False),
    )
    for name, use_history, shuffled, history_only in variants:
        torch.manual_seed(SEED + 3)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(SEED + 3)
        model = new_rnn_model(3, 2, HISTORY_COUNT, False, 32, 2, False,
                              encoder_input_dim=1 + HISTORY_COUNT if use_history else 1).to(device)
        state = {key: value.clone() for key, value in baseline_state.items()}
        if use_history:
            key = "encoder.input_layers.0.weight"
            state[key] = torch.cat((state[key], state[key].new_zeros((state[key].shape[0], HISTORY_COUNT))), dim=1)
        model.load_state_dict(state)
        train_rows = train
        valid_rows = data["valid"]
        test_rows = data["test"]
        if shuffled:
            shuffle_rng = torch.Generator().manual_seed(SEED + 100)
            def shuffled_copy(rows: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
                context = torch.stack([
                    column[torch.randperm(len(column), generator=shuffle_rng).to(device)]
                    for column in rows["history"].T
                ], dim=1)
                return rows | {"history": context}
            train_rows, valid_rows, test_rows = map(shuffled_copy, (train, data["valid"], data["test"]))
        if use_history:
            model.eval()
            with torch.inference_mode():
                scalar_bins, _ = baseline.encode(valid_rows["x"], force_softmax=True)
                context_bins, _ = model.encode(model_input(valid_rows, True), force_softmax=True)
                scalar_rec = baseline.decode([F.one_hot(v, 2).float() for v in scalar_bins], valid_rows["si"])
                context_rec = model.decode([F.one_hot(v, 2).float() for v in context_bins], valid_rows["si"])
                assert all(torch.equal(a, b) for a, b in zip(scalar_bins, context_bins, strict=True))
                assert all(torch.equal(a, b) for a, b in zip(scalar_rec, context_rec, strict=True))
        torch.manual_seed(SEED + 2)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(SEED + 2)
        choice, curve = train_select(
            model, train_rows, valid_rows, use_history, history_only,
            args.continuation_steps, continuation_batches,
            config.model_copy(update={"train_epochs": args.continuation_steps}),
            denominator, SEED + 4,
        )
        if history_only:
            for key, value in model.state_dict().items():
                if key == "encoder.input_layers.0.weight":
                    assert torch.equal(value[:, :1], baseline_state[key])
                else:
                    assert torch.equal(value, baseline_state[key]), f"History-only fit changed frozen tensor {key}."
        reports[name] = {
            "validation_checkpoint": choice, "validation_curve": curve,
            "test_rd": measure(model, test_rows, train_rows, use_history, factors),
        }
        del model

    rate_key = "cumulative_native_joint_prior_bits"
    scalar_refs = {
        "scalar_frozen_baseline": reports["scalar_frozen_baseline"]["test_rd"],
        "scalar_continued": reports["scalar_continued"]["test_rd"],
    }
    for report in reports.values():
        rd = report["test_rd"]
        for ref_name, reference in scalar_refs.items():
            rate, distortion = rd[rate_key], rd["stage_wmape_db"]
            ref_rate, ref_distortion = reference[rate_key], reference["stage_wmape_db"]
            valid_curves = (
                all(a < b for a, b in zip(rate, rate[1:]))
                and all(a > b for a, b in zip(distortion, distortion[1:]))
                and all(a < b for a, b in zip(ref_rate, ref_rate[1:]))
                and all(a > b for a, b in zip(ref_distortion, ref_distortion[1:]))
                and max(min(distortion), min(ref_distortion)) < min(max(distortion), max(ref_distortion))
            )
            key = f"rd_curve_gap_vs_{ref_name}"
            rd[key] = (
                rd_curve_gap(np.asarray(rate), np.asarray(distortion), np.asarray(ref_rate),
                             np.asarray(ref_distortion), f"history sandbox vs {ref_name}")
                if valid_curves else None
            )
            rd[f"{key}_valid"] = valid_curves
            rd[f"{key}_caveat"] = (
                "At least one stage has <0.01 native prior bits; interpret gap cautiously."
                if valid_curves and (any(rd["near_zero_joint_prior_stage_increment_below_0_01"])
                                     or any(reference["near_zero_joint_prior_stage_increment_below_0_01"]))
                else None
            )
    elapsed = time.perf_counter() - started
    results = {
        "metadata": metadata | {"normalization_scale": factors[0], "normalization_center": factors[1]},
        "settings": {"device": str(device), "base_steps": args.base_steps,
                     "continuation_steps": args.continuation_steps, "batch_size": args.batch_size,
                     "rd_denominator": denominator, "reconst_ld": config.reconst_ld,
                     "budget_diagnostic_pair": "same seed and heldout coordinate split as history_sandbox_20261109_235501; exploratory, not independent replicates"},
        "variants": reports, "runtime_seconds": elapsed,
        "rate_label": "native trained joint prior estimate; no oracle full-SI or rANS transport",
    }
    output = ROOT / "_/data/s_codec" / f"history_sandbox_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}"
    output.mkdir(parents=True, exist_ok=False)
    (output / "config.json").write_text(json.dumps({"seed": SEED, **vars(args)}, indent=2) + "\n")
    (output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    fig, axis = plt.subplots(figsize=(7, 5))
    for name, report in reports.items():
        rd = report["test_rd"]
        axis.plot(rd["stage_wmape_db"], rd[rate_key], marker="o", label=name)
    axis.set_xlabel("WMAPE (dB; raw target)")
    axis.set_ylabel("Cumulative native joint-prior bits / coordinate")
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output / "rd.png", dpi=150)
    plt.close(fig)
    table = "\n".join(
        f"| {name} | {row['validation_checkpoint']['step']} | {row['validation_checkpoint']['objective']:.4g} | "
        f"{row['test_rd']['cumulative_native_joint_prior_bits']} | {row['test_rd']['stage_wmape_raw_percent']} | "
        f"{row['test_rd']['near_zero_joint_prior_stage_increment_below_0_01']} | "
        f"{row['test_rd']['nonimproving_distortion_stage']} | "
        f"{row['test_rd']['rd_curve_gap_vs_scalar_frozen_baseline']} | "
        f"{row['test_rd']['rd_curve_gap_vs_scalar_continued']} |"
        for name, row in reports.items()
    )
    (output / "report.md").write_text(
        "# Encoder-history sandbox\n\n"
        "Bootstrap coordinate-heldout diagnostic: client 0, target round 4, own raw history rounds 0–3. "
        "These are identity-bootstrap updates, so reconstructed history equals raw history. "
        "This is not a round-10 protocol result or an S mismatch test. The 160-step and 400-step baseline "
        "budget diagnostics reuse the same heldout split and are not independent replicates.\n\n"
        f"Layer `{metadata['layer_name']}`; split 8192/4096/4096; device `{device}`; runtime {elapsed:.1f}s. "
        "Validation hard RD objective selected checkpoints; the test split was evaluated once afterward. "
        "Rate uses the native trained joint prior, not oracle full-SI rANS.\n\n"
        "| Variant | Selected step | Validation objective | Cumulative native prior bits | Stage WMAPE (%) | Near-zero prior stages | Nonimproving distortion stages | Gap vs frozen scalar | Gap vs continued scalar |\n"
        "|---|---:|---:|---|---|---|---|---|---|\n" + table + "\n\n"
        "Stage prior increments below 0.01 bits/coordinate and stages without distortion improvement are flagged in results. "
        "`rd_curve_gap` is reported only for strictly monotone curves with shared distortion support; near-zero stages limit its interpretation. "
        "See `results.json` and `rd.png` for detail.\n"
    )
    return output


def main() -> None:
    """Run the bounded fixed-split diagnostic from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--base-steps", type=int, default=160)
    parser.add_argument("--continuation-steps", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=512)
    output = run(parser.parse_args())
    print(output)


if __name__ == "__main__":
    main()
