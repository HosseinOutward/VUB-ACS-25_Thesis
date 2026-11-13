"""Generate the shared round-5 continuation and one trained O codec per client."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from Experiments.S_codec.checkpoints import save_codec
from Experiments.S_codec.config import SetupPlan, codec_seed, load_setup_plan, source_fingerprint
from Experiments.Protocol_test.sparse_replay import load_fl_config
from FL_code.FL_core.codec import Access, CompressionRecord, create_protocol, simulate_compression
from FL_code.FL_core.explicit_cache import CacheEntry, TorchCodec, atomic_output
from FL_code.FL_core.models import initialize_model
from FL_code.FL_core.trace import Trace
from FL_code.FL_core.utils import StateDictManager, set_global_seed
from FL_code.cancer_protocol.cancer_protocol import WZCancerProtocol


def _manifest(plan: SetupPlan, trace: Trace, source: str, server: Path, clients: list[Path]) -> dict[str, Any]:
    """Build the only completion marker published by generation."""
    root = plan.output_root
    return {
        "version": 1,
        "trace": trace.identity(),
        "source_fingerprint": source,
        "plan": plan.model_dump(mode="json"),
        "server_checkpoint": server.relative_to(root).as_posix(),
        "client_checkpoints": [path.relative_to(root).as_posix() for path in clients],
        "num_clients": 30,
        "start_round": 5,
        "experiment_round": 10,
    }


def _reuse_completed(plan: SetupPlan, trace: Trace, source: str) -> bool:
    """Validate and reuse a complete output without accepting a mismatched experiment."""
    manifest_path = plan.output_root / "manifest.json"
    if not manifest_path.is_file():
        return False
    manifest = json.loads(manifest_path.read_text())
    expected = {
        "version": 1,
        "trace": trace.identity(),
        "source_fingerprint": source,
        "plan": plan.model_dump(mode="json"),
        "num_clients": 30,
        "start_round": 5,
        "experiment_round": 10,
    }
    for field, value in expected.items():
        assert manifest.get(field) == value, f"Completed S_codec manifest field {field!r} differs."
    paths = [plan.output_root / manifest["server_checkpoint"], *(
        plan.output_root / relative for relative in manifest["client_checkpoints"]
    )]
    assert len(paths) == 31, f"Completed S_codec manifest lists {len(paths)} checkpoints, expected 31."
    assert all(path.is_file() for path in paths), "Completed S_codec manifest has a missing checkpoint."
    print(f"S_codec already complete: {plan.output_root}", flush=True)
    return True


def generate(plan: SetupPlan) -> None:
    """Generate the round-5 server continuation and all thirty client O checkpoints."""
    config = load_fl_config(plan.fl_config)
    assert config.num_clients == 30, f"S_codec requires 30 clients, got {config.num_clients}."
    trace = Trace(config, dataset_revision=plan.dataset_revision, device=torch.device(plan.trace_device))
    source = source_fingerprint()
    if _reuse_completed(plan, trace, source):
        return
    assert not plan.output_root.exists() or not any(plan.output_root.iterdir()), (
        f"Refusing to use incomplete S_codec output directory {plan.output_root}."
    )
    plan.output_root.mkdir(parents=True, exist_ok=True)

    manager = StateDictManager(initialize_model(config, torch.device("cpu")))
    protocol = create_protocol("wz_cancer", manager.get_slices())
    assert isinstance(protocol, WZCancerProtocol), "S_codec generation requires WZCancerProtocol."
    protocol.set_schedule(5, (plan.o_codec, "F"))
    checkpoint = CacheEntry(plan.output_root / "server", trace.identity(), TorchCodec())
    initial_history: list[tuple[torch.Tensor, ...]] = []
    round5_deltas: tuple[torch.Tensor, ...] | None = None
    for round_id, deltas in trace.stream(0, 5, checkpoint, save_round=5):
        if round_id < 5:
            initial_history.append(deltas)
            for client_id, delta in enumerate(deltas):
                record = CompressionRecord(round_id, client_id, "I")
                for history in protocol.histories:
                    history.commit(delta, record, Access.SERVER_ONLY)
                protocol.raw_history.commit(client_id, delta)
            print(f"raw round {round_id + 1}/5 ready", flush=True)
            continue
        round5_deltas = deltas
        break

    assert round5_deltas is not None and len(initial_history) == 5
    server_state = checkpoint.load()
    server_state["initial_history"] = tuple(initial_history)
    checkpoint.save(server_state)
    del server_state, initial_history
    print(f"server continuation ready: {checkpoint.path}", flush=True)

    fit_device = torch.device(plan.fit_device)
    if fit_device.type == "cuda":
        torch.cuda.set_device(fit_device)
    records_dir = plan.output_root / "generation_records"
    client_paths: list[Path] = []
    for client_id, delta in enumerate(round5_deltas):
        set_global_seed(codec_seed(plan.seed, 5, client_id))
        simulate_compression(protocol, delta, client_id, 5, manager, records_dir, {}, (), ())
        codec = protocol.last_trained_codec[client_id]
        client_path = plan.output_root / "clients" / f"client_{client_id}.pt"
        save_codec(codec, client_path)
        client_paths.append(client_path)
        print(f"O codec {client_id + 1}/30 ready: {client_path}", flush=True)

    del round5_deltas
    manifest = _manifest(plan, trace, source, checkpoint.path, client_paths)
    with atomic_output(plan.output_root / "manifest.json") as temporary:
        temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"S_codec complete: {plan.output_root} (31 checkpoints)", flush=True)


def main() -> None:
    """Load a setup JSON and generate its complete checkpoint set."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    generate(load_setup_plan(args.path))


if __name__ == "__main__":
    main()
