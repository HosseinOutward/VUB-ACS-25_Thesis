"""Keep training/calibration fixed and extract previously untouched confirmation coordinates."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from Experiments.Protocol_test.sparse_replay import load_fl_config
from FL_code.FL_core.models import initialize_model
from FL_code.FL_core.utils import StateDictManager


def main() -> None:
    """Build one fresh held-out coordinate set without fitting anything or using a GPU."""
    root = Path(__file__).resolve().parent
    original = json.loads((root / "data/manifest.json").read_text())
    state = torch.load(original["checkpoint"], weights_only=True, map_location="cpu", mmap=True)
    manager = StateDictManager(initialize_model(load_fl_config(root.parents[1] / "Experiments/Protocol_test/plans/svhn_30c_fl_config.json"), torch.device("cpu")))
    bounds = dict(zip(manager.keys, manager.get_slices(), strict=True))
    output = root / "data_fresh"
    output.mkdir(exist_ok=True)
    manifest = original | {"confirmation_seed": 987, "training_calibration": "unchanged_from_data",
        "test_coordinates": "disjoint_from_every_coordinate_in_original_data", "tensors": []}
    for info in original["tensors"]:
        old = np.load(root / "data" / info["path"])
        seen = set((old["positions"] // 128).tolist())
        remaining = np.array([b for b in range(info["numel"] // 128) if b not in seen])
        blocks = np.random.default_rng(987 + info["id"]).choice(remaining, min(32, len(remaining)), replace=False)
        fresh_positions = (blocks[:, None] * 128 + np.arange(128)).reshape(-1)
        assert not set(fresh_positions) & set(old["positions"])
        take = torch.from_numpy(fresh_positions + bounds[info["name"]].start)
        fresh = np.stack([[delta[take].numpy() for delta in ds] for ds in state["initial_history"]])
        keep = old["split"] != 2
        positions = np.r_[old["positions"][keep], fresh_positions]
        split = np.r_[old["split"][keep], np.full(len(fresh_positions), 2, dtype=np.int8)]
        samples = np.concatenate((old["samples"][:, :, keep], fresh), axis=2)
        path = output / info["path"]
        np.savez(path, samples=samples, positions=positions, split=split)
        manifest["tensors"].append(info | {"sampled": len(positions), "fresh_test": len(fresh_positions),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        print(f"{info['name']}: {len(fresh_positions)} untouched test coordinates", flush=True)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
