from __future__ import annotations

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
HISTORY_ROUNDS = 4
CLIENTS = 30
SPLIT_SEED = 27_182
BASE_STEPS = 300
CONTINUATION_STEPS = 60
BATCH_SIZE = 512
BASELINE_RATE_WEIGHT = 5.0


def _load_rows() -> tuple[dict[str, Any], dict[str, dict[str, torch.Tensor]]]:
    """Read client zero's bootstrap target, own raw context, and complete raw server history."""
    manifest = json.loads((SETUP / "manifest.json").read_text())
    checkpoint = SETUP / manifest["server_checkpoint"]
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    config_path = Path(manifest["plan"]["fl_config"])
    if not config_path.is_absolute():
        config_path = SETUP / config_path
    manager = StateDictManager(initialize_model(load_fl_config(config_path), torch.device("cpu")))
    layer_id = int(np.argmax(manager.numels))
    layer_slice = manager.get_slices()[layer_id]
    layer_name = manager.keys[layer_id]
    rounds = state["initial_history"]
    assert len(rounds) == 5 and all(len(values) == CLIENTS for values in rounds)
    count = min(16_384, layer_slice.stop - layer_slice.start)
    assert count == 16_384, f"Largest trainable layer {layer_name} has only {count} coordinates."
    rng = torch.Generator().manual_seed(SPLIT_SEED)
    coordinates = torch.randperm(layer_slice.stop - layer_slice.start, generator=rng)[:count] + layer_slice.start
    split_indices = {"train": coordinates[:8_192], "valid": coordinates[8_192:12_288], "test": coordinates[12_288:]}
    vectors = [[round_values[client].float() for client in range(CLIENTS)] for round_values in rounds]
    rows = {
        split: {
            "target_raw": vectors[4][0][indices].clone(),
            "own_history_raw": torch.stack([vectors[round_id][0][indices] for round_id in range(4)], dim=1),
            "server_si_raw": torch.stack([
                vectors[round_id][client][indices]
                for client in range(CLIENTS) for round_id in range(HISTORY_ROUNDS)
            ], dim=1),
        }
        for split, indices in split_indices.items()
    }
    prior_result = ROOT / "_/data/s_codec/history_sandbox_20261109_235501/results.json"
    old_coordinates: set[int] = set()
    if prior_result.is_file():
        old = json.loads(prior_result.read_text())["metadata"]
        assert old["layer_name"] == layer_name, "The previous sandbox sampled a different model layer."
        old_coordinates = set(old["sampled_indices"])
    coordinate_set = set(coordinates.tolist())
    metadata = {
        "checkpoint": str(checkpoint.relative_to(ROOT)), "client_id": 0, "target_round": 4,
        "own_encoder_history_rounds": [0, 1, 2, 3],
        "raw_server_si_source": "all clients' own raw rounds 0-3 from identity bootstrap",
        "target_rounds_are_identity_bootstrap": True,
        "decoder_si_source": "deterministic train-fit 4-level per-column proxy of all 120 raw server-history columns; not actual O reconstructions",
        "server_si_columns": CLIENTS * HISTORY_ROUNDS, "layer_name": layer_name,
        "layer_slice": [layer_slice.start, layer_slice.stop], "sampled_indices": coordinates.tolist(),
        "split_indices": {key: value.tolist() for key, value in split_indices.items()},
        "split_seed": SPLIT_SEED, "overlap_with_previous_sandbox": len(coordinate_set & old_coordinates),
        "previous_coordinates_found": bool(old_coordinates),
        "caveat": "Availability-pattern bootstrap diagnostic with a deterministic coarse-SI proxy; not an actual O prior, round-10 protocol, or S mismatch result.",
    }
    del state
    return metadata, rows


def _prepare_rows(
    raw_rows: dict[str, dict[str, torch.Tensor]], device: torch.device,
) -> tuple[dict[str, dict[str, torch.Tensor]], tuple[float, float], dict[str, Any]]:
    """Normalize by train target statistics and quantize every decoder SI column to four train-fit levels."""
    scale, center = normalization_params(raw_rows["train"]["target_raw"])
    server_train = raw_rows["train"]["server_si_raw"]
    lows, highs = server_train.amin(dim=0), server_train.amax(dim=0)
    widths = highs - lows
    prepared: dict[str, dict[str, torch.Tensor]] = {}
    for split, raw in raw_rows.items():
        scaled = ((raw["server_si_raw"] - lows) / widths.clamp_min(1e-20)).clamp(0, 1)
        codes = (scaled * 4).floor().clamp(max=3)
        coarse_raw = torch.where(widths > 0, lows + (codes + 0.5) * widths / 4, lows)
        target = ((raw["target_raw"] - center) / scale).to(device).unsqueeze(1)
        own_history = ((raw["own_history_raw"] - center) / scale).to(device)
        decoder_si = ((coarse_raw - center) / scale).to(device)
        prepared[split] = {
            "x": target, "own_history": own_history, "si": decoder_si,
            "target_raw": raw["target_raw"].to(device),
            "own_history_raw": raw["own_history_raw"].to(device),
            "server_si_coarse_raw": coarse_raw.to(device),
        }
    own_raw = raw_rows["train"]["own_history_raw"]
    assert not torch.equal(prepared["train"]["server_si_coarse_raw"][:, :HISTORY_ROUNDS], own_raw.to(device)), (
        "The coarse decoder-SI proxy unexpectedly preserved the raw own-history columns.")
    quantizer = {"bits_per_column": 2, "levels": 4, "train_fit_min": lows.tolist(), "train_fit_max": highs.tolist(),
                 "clipped_validation_values": int(((raw_rows["valid"]["server_si_raw"] < lows) |
                                                    (raw_rows["valid"]["server_si_raw"] > highs)).sum()),
                 "clipped_test_values": int(((raw_rows["test"]["server_si_raw"] < lows) |
                                              (raw_rows["test"]["server_si_raw"] > highs)).sum()),
                 "own_history_reconstruction_error": {
                     split: {
                         "mean_absolute_raw": float((prepared[split]["server_si_coarse_raw"][:, :HISTORY_ROUNDS].cpu() -
                                                      raw_rows[split]["own_history_raw"]).abs().mean()),
                         "mse_raw": float((prepared[split]["server_si_coarse_raw"][:, :HISTORY_ROUNDS].cpu() -
                                           raw_rows[split]["own_history_raw"]).square().mean()),
                     }
                     for split in raw_rows
                 }}
    return prepared, (scale, center), quantizer


def _model(hidden_dim: int, layers: int, include_history: bool, device: torch.device) -> torch.nn.Module:
    """Create a scalar-decoder model with fixed 120-column proxy SI."""
    return new_rnn_model(
        3, 2, CLIENTS * HISTORY_ROUNDS, False, hidden_dim, layers, shared_heads=False,
        encoder_input_dim=1 + HISTORY_ROUNDS if include_history else 1,
    ).to(device)


def _inputs(rows: dict[str, torch.Tensor], include_history: bool) -> torch.Tensor:
    return torch.cat((rows["x"], rows["own_history"]), dim=1) if include_history else rows["x"]


def _rd_metrics(
    model: torch.nn.Module, evaluation: dict[str, torch.Tensor], training: dict[str, torch.Tensor],
    include_history: bool, factor: tuple[float, float],
) -> dict[str, Any]:
    """Measure hard reconstruction stages and marginal/proxy-SI native prior rates."""
    model.eval()
    with torch.inference_mode():
        train_bins, _ = model.encode(_inputs(training, include_history), force_softmax=True)
        bins, _ = model.encode(_inputs(evaluation, include_history), force_softmax=True)
        codes = [F.one_hot(symbols, num_classes=2).float() for symbols in bins]
        reconstructions = model.decode(codes, evaluation["si"])
        priors = model.get_priors(codes, evaluation["si"], force_softmax=True)
        marginal_priors = []
        for symbols in train_bins:
            counts = torch.bincount(symbols, minlength=2).float()
            marginal_priors.append((counts + 1e-12) / (counts.sum() + 2e-12))
        row_ids = torch.arange(len(bins[0]), device=evaluation["x"].device)
        scale, center = factor
        target_raw = evaluation["target_raw"]
        marginal_bits, joint_bits, wmape, mse = [], [], [], []
        for symbols, prior, reconstruction, marginal in zip(bins, priors, reconstructions, marginal_priors, strict=True):
            marginal_bits.append(float(-torch.log2(marginal[symbols]).mean()))
            joint_bits.append(float(-torch.log2(prior[row_ids, symbols] + 1e-12).mean()))
            error = reconstruction[:, 0] * scale + center - target_raw
            wmape.append(float(error.abs().sum() / target_raw.abs().sum().clamp_min(1e-12) * 100))
            mse.append(float(error.square().mean()))
    distortion_db = (20 * np.log10(np.maximum(wmape, 1e-12) / 100)).tolist()
    increments = np.diff([0.0, *np.cumsum(joint_bits).tolist()]).tolist()
    return {
        "marginal_stage_bits": marginal_bits,
        "native_prior_with_coarse_si_stage_bits": joint_bits,
        "cumulative_marginal_bits": np.cumsum(marginal_bits).tolist(),
        "cumulative_native_prior_with_coarse_si_bits": np.cumsum(joint_bits).tolist(),
        "stage_mse_raw": mse, "stage_wmape_raw_percent": wmape, "stage_wmape_db": distortion_db,
        "near_zero_prior_increment_below_0_01": [value < 0.01 for value in increments],
        "nonimproving_distortion_stage": [False, *(right >= left for left, right in zip(distortion_db, distortion_db[1:]))],
    }


def _gap(candidate: dict[str, Any], reference: dict[str, Any]) -> tuple[dict[str, float] | None, float, str | None]:
    """Compute a rate gap only for strictly monotone curves covering half the scalar baseline range."""
    rate_key = "cumulative_native_prior_with_coarse_si_bits"
    rates, dist = candidate[rate_key], candidate["stage_wmape_db"]
    ref_rates, ref_dist = reference[rate_key], reference["stage_wmape_db"]
    monotone = (all(a < b for a, b in zip(rates, rates[1:])) and all(a > b for a, b in zip(dist, dist[1:]))
                and all(a < b for a, b in zip(ref_rates, ref_rates[1:]))
                and all(a > b for a, b in zip(ref_dist, ref_dist[1:])))
    if not monotone:
        return None, 0.0, "one or both validation curves are not strictly monotone"
    overlap = max(0.0, min(max(dist), max(ref_dist)) - max(min(dist), min(ref_dist)))
    support = overlap / (max(ref_dist) - min(ref_dist)) if max(ref_dist) > min(ref_dist) else 0.0
    if support < 0.5:
        return None, support, "shared distortion support is below 50% of frozen scalar range"
    return rd_curve_gap(np.asarray(rates), np.asarray(dist), np.asarray(ref_rates), np.asarray(ref_dist), "O sandbox"), support, None


def _baseline_score(rd: dict[str, Any]) -> float:
    """Select cold scalar checkpoints by mean hard WMAPE plus a fixed rate-weighted scalar proxy."""
    return float(np.mean(rd["stage_wmape_raw_percent"]) + BASELINE_RATE_WEIGHT * rd["cumulative_native_prior_with_coarse_si_bits"][-1])


def _pad_scalar(model: torch.nn.Module, state: dict[str, torch.Tensor]) -> None:
    """Copy a scalar checkpoint into the widened encoder with four exact zero columns."""
    widened = {name: value.clone() for name, value in state.items()}
    name = "encoder.input_layers.0.weight"
    weight = widened[name]
    widened[name] = torch.cat((weight, weight.new_zeros((weight.shape[0], HISTORY_ROUNDS))), dim=1)
    model.load_state_dict(widened)


def _train_select(
    model: torch.nn.Module, train: dict[str, torch.Tensor], valid: dict[str, torch.Tensor],
    include_history: bool, protected: bool, steps: int, batches: torch.Tensor,
    config: WZcfgQuant, denominator: float, seed: int, factor: tuple[float, float],
    reference: dict[str, Any] | None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Train fixed batches and select checkpoints using baseline proxy or supported validation RD gap."""
    if protected:
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        first_weight = model.encoder.input_layers[0].weight
        first_weight.requires_grad_(True)
        first_weight.register_hook(lambda grad: torch.cat((torch.zeros_like(grad[:, :1]), grad[:, 1:]), dim=1))
    optimizer = torch.optim.Adam((parameter for parameter in model.parameters() if parameter.requires_grad), lr=config.lr)
    perturb_rng = torch.Generator(device=train["x"].device).manual_seed(seed + 1000)
    history: list[dict[str, Any]] = []
    best_rd = _rd_metrics(model, valid, train, include_history, factor)
    best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    best_score: float | None = None
    best_step = 0

    def consider(step: int) -> None:
        nonlocal best_state, best_rd, best_score, best_step
        current = _rd_metrics(model, valid, train, include_history, factor)
        if reference is None:
            curve, support, reason = _gap(current, current)
            score = _baseline_score(current) if curve is not None else None
            gap = None
            eligible = score is not None and (best_score is None or score < best_score)
        else:
            gap, support, reason = _gap(current, reference)
            score = None if gap is None else gap["rate_gap_percent"]
            eligible = score is not None and (best_score is None or score < best_score)
        history.append({"step": step, "validation_score": score, "rd_gap": gap,
                        "support_fraction": support, "ineligible_reason": reason})
        if eligible:
            best_score, best_step, best_rd = score, step, current
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}

    consider(0)
    model.train()
    for step in range(steps):
        ids = batches[step].to(train["x"].device)
        loss = WZQuantizerCancer.compute_loss(
            model, (_inputs(train, include_history)[ids],), train["si"][ids], step,
            config, None, denominator, perturb_rng,
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if (step + 1) % 20 == 0 or step + 1 == steps:
            model.eval()
            consider(step + 1)
            model.train()
    model.load_state_dict(best_state)
    return {"selected_step": best_step, "selected_score": best_score, "selected_validation_rd": best_rd,
            "no_valid_rd_checkpoint": best_score is None}, history


def run_study(
    output_tag: str, hidden_dim: int = 32, layers: int = 2, fit_seeds: tuple[int, ...] = (43, 44),
) -> Path:
    """Run paired scalar, protected-history, and joint-history O probes with a labeled coarse-SI proxy."""
    assert fit_seeds and hidden_dim > 0 and layers > 0
    torch.set_num_threads(2)
    device = torch.device("cuda:1" if torch.cuda.device_count() > 1 else "cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    metadata, raw = _load_rows()
    data, factor, si_quantizer = _prepare_rows(raw, device)
    del raw
    output: dict[str, Any] = {
        "metadata": metadata | {"normalization_scale": factor[0], "normalization_center": factor[1]},
        "server_si_proxy": si_quantizer,
        "settings": {
            "device": str(device), "hidden_dim": hidden_dim, "layers": layers,
            "feature_mode": "raw own-client four-round context only", "fit_seeds": list(fit_seeds),
            "base_steps": BASE_STEPS, "continuation_steps": CONTINUATION_STEPS, "batch_size": BATCH_SIZE,
            "baseline_validation_proxy": "mean stage raw WMAPE percent + 5 * final cumulative prior bits",
            "continuation_selection": "best validation equal-distortion rate gap versus frozen scalar; strictly monotone and >=50% baseline distortion span; step zero eligible",
            "rate_label": "native trained conditional prior using deterministic coarse-SI proxy; not actual O reconstruction, separate prior refit, or rANS",
        },
        "seeds": {},
    }
    started = time.perf_counter()
    for seed in fit_seeds:
        train, valid = data["train"], data["valid"]
        denominator = float(train["x"].square().mean().item() / 2 + 1e-8)
        config = WZcfgQuant(
            bins_per_plane=2, num_planes=3, norm_slices=(slice(0, len(train["x"])),),
            hidden_dim=hidden_dim, layers=layers, shared_heads=False, train_epochs=BASE_STEPS,
            train_batch_size=BATCH_SIZE, lr=0.002, tau=1.0,
        )
        sampler = torch.Generator().manual_seed(seed + SPLIT_SEED)
        base_batches = torch.randint(len(train["x"]), (BASE_STEPS, BATCH_SIZE), generator=sampler)
        continued_batches = torch.randint(len(train["x"]), (CONTINUATION_STEPS, BATCH_SIZE), generator=sampler)
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        baseline = _model(hidden_dim, layers, False, device)
        torch.manual_seed(seed + 20)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed + 20)
        baseline_choice, baseline_curve = _train_select(
            baseline, train, valid, False, False, BASE_STEPS, base_batches,
            config.model_copy(update={"train_epochs": BASE_STEPS}), denominator, seed, factor, None,
        )
        baseline_state = {key: value.detach().clone() for key, value in baseline.state_dict().items()}
        frozen_valid = _rd_metrics(baseline, valid, train, False, factor)
        baseline_self_gap, baseline_support, baseline_reason = _gap(frozen_valid, frozen_valid)
        seed_result: dict[str, Any] = {
            "denominator": denominator,
            "frozen_scalar": {"validation_selection": baseline_choice, "validation_curve": baseline_curve,
                              "validation_rd": frozen_valid,
                              "test_rd": _rd_metrics(baseline, data["test"], train, False, factor)},
            "scalar_continued": {}, "history": {},
            "baseline_curve_valid": baseline_self_gap is not None,
            "baseline_curve_support": baseline_support, "baseline_curve_invalid_reason": baseline_reason,
        }
        continuation = _model(hidden_dim, layers, False, device)
        continuation.load_state_dict(baseline_state)
        torch.manual_seed(seed + 20)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed + 20)
        continued_choice, continued_curve = _train_select(
            continuation, train, valid, False, False, CONTINUATION_STEPS, continued_batches,
            config.model_copy(update={"train_epochs": CONTINUATION_STEPS}), denominator, seed, factor, frozen_valid,
        )
        seed_result["scalar_continued"] = {
            "validation_selection": continued_choice, "validation_curve": continued_curve,
            "test_rd": _rd_metrics(continuation, data["test"], train, False, factor),
        }
        del continuation
        for mode, protected in (("protected_history", True), ("joint_history", False)):
            model = _model(hidden_dim, layers, True, device)
            _pad_scalar(model, baseline_state)
            model.eval()
            with torch.inference_mode():
                zero_history_rd = _rd_metrics(model, valid, train, True, factor)
                assert zero_history_rd["stage_wmape_raw_percent"] == frozen_valid["stage_wmape_raw_percent"]
                assert torch.equal(
                    torch.tensor(zero_history_rd["cumulative_native_prior_with_coarse_si_bits"]),
                    torch.tensor(frozen_valid["cumulative_native_prior_with_coarse_si_bits"]),
                )
            torch.manual_seed(seed + 20)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(seed + 20)
            choice, curve = _train_select(
                model, train, valid, True, protected, CONTINUATION_STEPS, continued_batches,
                config.model_copy(update={"train_epochs": CONTINUATION_STEPS}), denominator, seed, factor, frozen_valid,
            )
            if protected:
                for name, value in model.state_dict().items():
                    if name == "encoder.input_layers.0.weight":
                        assert torch.equal(value[:, :1], baseline_state[name])
                    else:
                        assert torch.equal(value, baseline_state[name]), f"Protected fit changed frozen parameter {name}."
            seed_result["history"][mode] = {
                "validation_selection": choice, "validation_curve": curve,
                "test_rd": _rd_metrics(model, data["test"], train, True, factor),
            }
            del model
        refs = {"frozen_scalar": seed_result["frozen_scalar"]["test_rd"],
                "scalar_continued": seed_result["scalar_continued"]["test_rd"]}
        all_reports = [seed_result["frozen_scalar"], seed_result["scalar_continued"], *seed_result["history"].values()]
        for report in all_reports:
            candidate = report["test_rd"]
            for ref_name, reference in refs.items():
                gap, support, reason = _gap(candidate, reference)
                candidate[f"rd_gap_vs_{ref_name}"] = gap
                candidate[f"rd_support_vs_{ref_name}"] = support
                candidate[f"rd_invalid_reason_vs_{ref_name}"] = reason
        seed_result["test_vs_scalar_continued"] = _gap(
            seed_result["history"]["protected_history"]["test_rd"], refs["scalar_continued"])
        output["seeds"][str(seed)] = seed_result
    output["runtime_seconds"] = time.perf_counter() - started
    destination = ROOT / "_/data/s_codec" / f"o_probe_{output_tag}_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}"
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "results.json").write_text(json.dumps(output, indent=2) + "\n")
    _write_report(destination, output)
    _write_plot(destination, output)
    return destination


def _write_report(destination: Path, result: dict[str, Any]) -> None:
    """Write per-seed stage arrays, validation selections, and guarded test gaps."""
    lines = [
        "# O encoder-history architecture probe", "",
        "Bootstrap source target: client 0 raw round 4; the four own raw rounds 0–3 are private encoder-only context. "
        "Decoder/prior SI is a deterministic train-fit four-level-per-column proxy of all clients' 120 raw round-0–3 values. "
        "It is deliberately lossy and differs from the private raw own-history values; it is not actual O reconstructed SI. "
        "This is an availability-pattern diagnostic only, not round-10 protocol evidence.", "",
        f"Layer `{result['metadata']['layer_name']}`; split 8192/4096/4096; seed {SPLIT_SEED}; "
        f"coordinate overlap with earlier sandbox {result['metadata']['overlap_with_previous_sandbox']}; "
        f"server SI proxy 4-level scalar quantization, train-only extrema, 120 columns; runtime {result['runtime_seconds']:.1f}s.", "",
        "Cold baseline validation selection uses mean stage raw WMAPE (%) + 5 × cumulative native-prior bits. "
        "Continuation checkpoints minimize validation equal-distortion rate gap versus frozen scalar, including step zero, "
        "and require strict monotonicity plus at least 50% of baseline distortion support. Test is evaluated once after selection.", "",
    ]
    for seed, values in result["seeds"].items():
        lines.extend([f"## Fit seed {seed}", "", f"Frozen baseline curve valid: {values['baseline_curve_valid']} "
                      f"(reason: {values['baseline_curve_invalid_reason']}).", "",
                      "| Variant | Selected step | Validation score | Test cumulative prior bits | Test WMAPE (%) | Gap vs frozen | Gap vs continued |",
                      "|---|---:|---:|---|---|---|---|"])
        reports = [("frozen scalar", values["frozen_scalar"]), ("scalar continued", values["scalar_continued"]),
                   ("protected history", values["history"]["protected_history"]),
                   ("joint history", values["history"]["joint_history"])]
        for label, report in reports:
            selection = report.get("validation_selection", {})
            step = selection.get("selected_step", 0)
            score = selection.get("selected_score")
            rd = report["test_rd"]
            lines.append(f"| {label} | {step} | {score} | {rd['cumulative_native_prior_with_coarse_si_bits']} | "
                         f"{rd['stage_wmape_raw_percent']} | {rd.get('rd_gap_vs_frozen_scalar')} | "
                         f"{rd.get('rd_gap_vs_scalar_continued')} |")
            lines.append(f"  Stage flags: near-zero prior {rd['near_zero_prior_increment_below_0_01']}; "
                         f"nonimproving distortion {rd['nonimproving_distortion_stage']}.")
        lines.append("")
    (destination / "report.md").write_text("\n".join(lines) + "\n")


def _write_plot(destination: Path, result: dict[str, Any]) -> None:
    """Plot each fit-seed's test RD stages for the three training modes."""
    fig, axes = plt.subplots(1, len(result["seeds"]), figsize=(6 * len(result["seeds"]), 4), squeeze=False)
    rate_key = "cumulative_native_prior_with_coarse_si_bits"
    for axis, (seed, values) in zip(axes[0], result["seeds"].items(), strict=True):
        reports = [("frozen scalar", values["frozen_scalar"]),
                   ("scalar continued", values["scalar_continued"]),
                   ("protected history", values["history"]["protected_history"]),
                   ("joint history", values["history"]["joint_history"])]
        for name, report in reports:
            rd = report["test_rd"]
            axis.plot(rd["stage_wmape_db"], rd[rate_key], marker="o", label=name)
        axis.set_title(f"fit seed {seed}")
        axis.set_xlabel("WMAPE (dB; raw target)")
        axis.grid(True, alpha=0.3)
    axes[0][0].set_ylabel("Cumulative prior bits / coordinate")
    axes[0][-1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(destination / "rd.png", dpi=150)
    plt.close(fig)
