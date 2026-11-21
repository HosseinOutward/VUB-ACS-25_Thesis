"""Read small coordinate blocks from existing S-codec raw history, without running FL."""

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
    """Extract six representative tensors while retaining source metadata and disjoint coordinate blocks."""
    root = Path(__file__).resolve().parent
    project = root.parents[1]
    setup = project / "_/data/s_codec/setup_svhn_20261113"
    manifest_path = setup / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    checkpoint = setup / manifest["server_checkpoint"]
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    assert state["round"] == 5 and len(state["initial_history"]) == 5
    manager = StateDictManager(initialize_model(load_fl_config(project / "Experiments/Protocol_test/plans/svhn_30c_fl_config.json"), torch.device("cpu")))
    wanted = ("model.conv1.weight", "model.layer1.0.conv1.weight", "model.layer2.0.conv2.weight",
              "model.layer3.0.conv2.weight", "model.layer4.0.conv2.weight", "model.layer4.1.conv2.weight")
    index = {name: (s, n) for name, s, n in zip(manager.keys, manager.get_slices(), manager.numels, strict=True)}
    root.joinpath("data").mkdir(exist_ok=True)
    metadata: dict[str, object] = {"source_manifest": str(manifest_path), "source_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "checkpoint": str(checkpoint), "checkpoint_bytes": checkpoint.stat().st_size, "trace": manifest["trace"],
        "rounds": list(range(5)), "clients": list(range(30)), "block_size": 128, "sample_seed": 123, "tensors": []}
    for tensor_id, name in enumerate(wanted):
        bounds, size = index[name]
        rng = np.random.default_rng(123 + tensor_id)
        blocks = rng.choice(size // 128, 64, replace=False)
        positions = (blocks[:, None] * 128 + np.arange(128)).reshape(-1)
        # Whole contiguous blocks belong to one split; test coordinates never enter fitting or calibration.
        split = np.repeat(np.r_[np.zeros(32), np.ones(16), np.full(16, 2)], 128).astype(np.int8)
        samples = np.empty((5, 30, len(positions)), dtype=np.float32)
        take = torch.from_numpy(positions + bounds.start)
        for round_id, deltas in enumerate(state["initial_history"]):
            assert len(deltas) == 30
            for client_id, delta in enumerate(deltas):
                samples[round_id, client_id] = delta[take].numpy()
        path = root / "data" / f"tensor{tensor_id}.npz"
        np.savez(path, samples=samples, positions=positions, split=split)
        metadata["tensors"].append({"id": tensor_id, "name": name, "numel": size, "sampled": len(positions),
            "path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        print(f"Extracted {name}: {samples.shape}, {path.stat().st_size / 2**20:.1f} MiB", flush=True)
    (root / "data/manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
