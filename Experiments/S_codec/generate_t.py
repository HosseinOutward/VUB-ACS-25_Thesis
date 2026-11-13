"""One-time generation of thirty native T parents on the existing round-five setup."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict
import torch

from Experiments.Protocol_test.sparse_replay import load_fl_config
from Experiments.S_codec.checkpoints import load_codec, save_codec
from Experiments.S_codec.config import SetupPlan, codec_seed, source_fingerprint
from Experiments.S_codec.load import _ContinuationCodec
from FL_code.FL_core.codec import Access, CompressionRecord, create_protocol, simulate_compression
from FL_code.FL_core.explicit_cache import CacheEntry, atomic_output, content_hash
from FL_code.FL_core.models import initialize_model
from FL_code.FL_core.trace import Trace
from FL_code.FL_core.utils import StateDictManager, set_global_seed
from FL_code.cancer_protocol.cancer_protocol import _WZProtocol


class TSetupPlan(BaseModel):
    """Dedicated one-time T generation inputs; the completed O setup supplies the FL state."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str
    output_root: Path
    setup_root: Path
    fit_device: str = "cuda:0"
    seed: int = 43

    @property
    def cases(self) -> tuple[int, ...]:
        """Expose the fixed thirty T setup fits to the detached supervisor."""
        return tuple(range(30))


def load_plan(path: Path) -> TSetupPlan:
    """Resolve the two artifact directories relative to the T setup plan."""
    payload = json.loads(path.read_text())
    for field in ("output_root", "setup_root"):
        payload[field] = (path.parent / payload[field]).resolve()
    return TSetupPlan.model_validate(payload)


def generate(plan: TSetupPlan) -> None:
    """Fit native T parents at round five without changing the common O history trajectory."""
    base = json.loads((plan.setup_root / "manifest.json").read_text())
    identity = {"o_setup": content_hash(base), "seed": plan.seed,
                "token": "T|bins_per_plane=2|num_planes=3", "source": source_fingerprint()}
    complete = plan.output_root / "manifest.json"
    if complete.is_file():
        assert json.loads(complete.read_text())["identity"] == identity, f"T setup identity differs: {complete}."
        return
    assert not plan.output_root.exists() or not any(plan.output_root.iterdir()), f"Partial T setup: {plan.output_root}."
    plan.output_root.mkdir(parents=True)
    original = SetupPlan.model_validate(base["plan"])
    trace = Trace(load_fl_config(original.fl_config), dataset_revision=original.dataset_revision,
                  device=torch.device(original.trace_device))
    assert trace.identity() == base["trace"]
    manager = StateDictManager(initialize_model(trace.cfg, torch.device("cpu")))
    history_protocol = create_protocol("wz_cancer", manager.get_slices())
    t_protocol = create_protocol("wz_cancer", manager.get_slices())
    assert isinstance(history_protocol, _WZProtocol) and isinstance(t_protocol, _WZProtocol)
    history_protocol.set_schedule(5, (original.o_codec, "F"))
    t_protocol.set_schedule(5, (identity["token"], "F"))
    checkpoint: CacheEntry[dict[str, Any]] = CacheEntry(plan.setup_root / "server", trace.identity(), _ContinuationCodec())
    state = torch.load(checkpoint.path, map_location="cpu", weights_only=True, mmap=True)
    for round_id, deltas in enumerate(state["initial_history"]):
        for client_id, delta in enumerate(deltas):
            history_protocol._recons_history.commit(delta, CompressionRecord(round_id, client_id, "I"), Access.TEMPORAL_TOO)
            history_protocol.raw_history.commit(client_id, delta)
    del state, deltas, delta
    history_protocol.last_trained_codec = {
        client: load_codec(plan.setup_root / path, manager.get_slices())
        for client, path in enumerate(base["client_checkpoints"])
    }
    paths: list[str] = []
    for round_id, deltas in trace.stream(5, 5, checkpoint):
        for client_id, delta in enumerate(deltas):
            torch.cuda.set_device(torch.device(plan.fit_device))
            set_global_seed(codec_seed(plan.seed, round_id, client_id))
            # T is fitted against the common O ledger; its setup reconstruction never replaces it.
            t_protocol._recons_history = history_protocol._recons_history.copy()
            t_protocol.histories = (t_protocol._recons_history,)
            simulate_compression(t_protocol, delta, client_id, round_id, manager,
                                 plan.output_root / "generation_records", {}, (), ())
            path = Path("clients") / f"client_{client_id}.pt"
            save_codec(t_protocol.last_trained_codec.pop(client_id), plan.output_root / path)
            paths.append(path.as_posix())
            old = history_protocol._reuse_trained_codec("F", history_protocol.last_trained_codec[client_id], client_id)
            record = old.create_r_record(round_id, client_id)
            decoded = old.decode(old.encode(delta, record), record)
            history_protocol._recons_history.commit(decoded, record, Access.SERVER_ONLY)
            history_protocol.after_encode(delta, record, old)
            old.release_round_resources()
            print(f"T setup {client_id + 1}/30 complete", flush=True)
    with atomic_output(complete) as temporary:
        temporary.write_text(json.dumps({"identity": identity, "trace": base["trace"], "round": 5,
                                         "num_clients": 30, "client_checkpoints": paths}, indent=2))


def main() -> None:
    """Generate the separately declared T checkpoint set exactly once."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    args = parser.parse_args()
    generate(load_plan(args.plan.resolve()))


if __name__ == "__main__":
    main()
