"""Reproduce lightweight seed audit checks without fitting a full experiment."""

from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from FL_code.FL_core.explicit_cache import content_hash
from FL_code.FL_core.utils import normalization_params, set_global_seed
from FL_code.cancer_protocol.prior_code import PriorCalculator
from FL_code.cancer_protocol.wz_quantizer import WZcfgQuant, WZQuantizerCancer, new_rnn_model, unique_row_groups


def main() -> None:
    """Check RNG reset, saved sample coordinates, warm model initialization, and toy fits."""
    torch.set_num_threads(1)
    root = Path(__file__).resolve().parents[3]
    reference = root / "_/experiments/frozen_starting_svhn_seed43_rtx3090_20261007"
    old_roots = tuple(root / f"_/experiments/{name}" for name in (
        "matched_os_svhn_seed43base_20261008", "matched_t_svhn_seed43base_20261008",
        "matched_o_tau025_svhn_seed43base_20261008"))
    evidence: dict[str, Any] = {"scope": "lightweight CPU toy training; saved full-fit artifacts; tiny CUDA RNG draws"}

    def rng_snapshot(seed: int) -> dict[str, Any]:
        set_global_seed(seed)
        return dict(python=[random.random() for _ in range(4)], numpy=np.random.rand(4).tolist(),
                    torch_cpu=torch.rand(4).tolist(),
                    torch_cuda={str(device): torch.rand(4, device=f"cuda:{device}").tolist()
                                for device in range(torch.cuda.device_count())})

    first = rng_snapshot(43)
    changed = rng_snapshot(47)
    repeated = rng_snapshot(43)
    assert first == repeated
    assert all(first[key] != changed[key] for key in first)
    assert all(first["torch_cuda"][key] != changed["torch_cuda"][key] for key in first["torch_cuda"])
    evidence["global_rngs"] = dict(same_seed_after_different_seed_equal=True, changed_seed_changes_all_rngs=True,
                                   cuda_devices=len(first["torch_cuda"]))

    artifact_rows = []
    for output_root in old_roots:
        for path in sorted((output_root / "cases").glob("*/*/complete.json")):
            result = json.loads(path.read_text())
            weights = torch.load(path.parent / "weights.pt", map_location="cpu", weights_only=True)
            preserved = all(torch.equal(value, weights["native"][key]) for key, value in weights["joint"].items()
                            if key.startswith(("encoder.", "decoder.", "binner", "reconstructor")))
            assert preserved
            row = dict(method=result["method"], seed=result["fit_seed"], initial_hash=result["initial_state_hash"],
                       joint_hash=content_hash(dict(weights["joint"])), native_hash=content_hash(dict(weights["native"])),
                       quantizer_unchanged_during_prior_fit=preserved)
            if "sample_indices" in weights:
                set_global_seed(result["fit_seed"])
                coordinate_seed = int(torch.randint(0, 2**31, ()).item())
                expected = torch.from_numpy(np.sort(np.random.default_rng(coordinate_seed).choice(
                    11_181_642, 3_000_000, replace=False)))
                assert torch.equal(expected, weights["sample_indices"])
                row.update(sample_coordinate_seed=coordinate_seed, sample_hash=content_hash(expected),
                           all_sample_coordinates_match=True)
            artifact_rows.append(row)
    for method in {row["method"] for row in artifact_rows}:
        rows = [row for row in artifact_rows if row["method"] == method]
        assert len({row["initial_hash"] for row in rows}) == 1
        assert len({row["joint_hash"] for row in rows}) == len(rows)
        assert len({row["native_hash"] for row in rows}) == len(rows)
    evidence["saved_full_fits"] = artifact_rows

    values = torch.sin(torch.arange(1024).float()) + torch.arange(1024).float() / 1000
    set_global_seed(43)
    before = torch.get_rng_state().clone()
    factors = normalization_params(values)
    groups = unique_row_groups((values[:, None],), 26)
    assert torch.equal(torch.get_rng_state(), before)
    set_global_seed(47)
    before = torch.get_rng_state().clone()
    factors2 = normalization_params(values)
    groups2 = unique_row_groups((values[:, None],), 26)
    assert torch.equal(torch.get_rng_state(), before)
    assert factors == factors2 and all(torch.equal(a, b) for a, b in zip(groups, groups2))
    evidence["local_seed_zero_generators"] = dict(normalization_and_grouping_do_not_advance_global_rng=True,
                                                same_normalization_and_groups_across_fit_seeds=True)

    manifest = json.loads((reference / "test_config.json").read_text())
    config = WZcfgQuant.model_validate(manifest["plan"]["quantizer"]).model_copy(update={"num_planes": 3, "warm_training": True})
    baseline = torch.load(next((reference / "baseline").glob("*.pt")), map_location="cpu", weights_only=True)["state"]
    generator = torch.Generator().manual_seed(7)
    x = torch.randn(64, 1, generator=generator)
    si = torch.randn(64, 150, generator=generator)
    fit_config = config.warm_retraining_config().model_copy(update={"train_epochs": 4, "tau": 0.25})

    def toy_fit(seed: int, constructor_noise: int) -> dict[str, Any]:
        set_global_seed(1000 + constructor_noise)
        torch.rand(constructor_noise)
        model = new_rnn_model(3, config.bins_per_plane, 150, config.marginal_loss,
                              config.hidden_dim, config.layers, config.shared_heads,
                              numerical_policy=config.numerical_policy)
        initial = {key: baseline[key] for key in model.state_dict()}
        model.load_state_dict(initial, strict=True)
        assert all(torch.equal(value, initial[key]) for key, value in model.state_dict().items())
        set_global_seed(seed)
        model.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=fit_config.lr, eps=1e-8 / model.num_planes)
        draws = []
        for epoch in range(fit_config.train_epochs):
            indices = torch.randint(x.shape[0], (32,))
            draws.append(indices.tolist())
            optimizer.zero_grad()
            loss = WZQuantizerCancer.compute_loss(model, (x[indices],), si[indices], epoch, fit_config,
                                                None, x.square().mean().item() / 2 + 1e-8,
                                                torch.Generator().manual_seed(seed))
            loss.backward()
            optimizer.step()
        joint_hash = content_hash(dict(model.state_dict()))
        model.eval()
        bins, soft_codes = model.encode(x, force_softmax=True)
        prior = model.copy_for_prior_retraining()
        prior.train()
        optimizer = torch.optim.Adam(prior.parameters(), lr=fit_config.lr * 0.3, eps=1e-8 / model.num_planes)
        prior_inputs = (torch.stack(bins, dim=1), F.one_hot(torch.stack(bins, dim=1).long(), config.bins_per_plane).float())
        for epoch in range(fit_config.train_epochs):
            indices = torch.randint(x.shape[0], (32,))
            optimizer.zero_grad()
            loss = PriorCalculator.prior_loss(prior, tuple(value[indices] for value in prior_inputs),
                                             si[indices], epoch, fit_config, None)
            loss.backward()
            optimizer.step()
        return dict(initial_hash=content_hash(initial), batch_indices=draws, joint_hash=joint_hash,
                    prior_hash=content_hash(dict(prior.state_dict())))

    original = toy_fit(43, 0)
    different = toy_fit(47, 17)
    repeat = toy_fit(43, 913)
    assert original == repeat
    assert original["initial_hash"] == different["initial_hash"]
    assert all(original[key] != different[key] for key in ("batch_indices", "joint_hash", "prior_hash"))
    evidence["cpu_toy_quantizer_and_prior"] = dict(real_network_and_loss_functions=True, epochs_each=4,
        original=original, different_seed=different, repeat_after_different_seed_and_constructor_noise=repeat,
        same_seed_exactly_repeatable=True, warm_state_overwrites_constructor_randomness=True)
    destination = Path(__file__).with_name("seed_audit_probe.json")
    destination.write_text(json.dumps(evidence, indent=2))
    print(f"PASS: all four RNG families, 12 saved fits, 9M sample coordinates, isolated local generators, CPU quantizer/prior repeatability. Evidence: {destination}")


if __name__ == "__main__":
    main()
