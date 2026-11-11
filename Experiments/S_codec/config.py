"""Small, explicit plans shared by the independent experiment entry points."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

class SetupPlan(BaseModel):
    """Inputs consumed by generation to publish the common round-five checkpoint set."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str
    output_root: Path
    fl_config: Path
    dataset_revision: str
    trace_device: str = "cuda:0"
    fit_device: str = "cuda:1"
    seed: int = Field(default=43, ge=0)
    o_codec: str = "O|bins_per_plane=2|num_planes=4"

    @property
    def cases(self) -> tuple[int, ...]:
        """Expose the thirty bootstrap fits to the detached supervisor."""
        return tuple(range(30))


class RunPlan(BaseModel):
    """A fixed checkpoint set and matched seeded S/O/T windows consumed by the runner."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str
    output_root: Path
    setup_root: Path
    setup_plan: Path
    t_setup_root: Path | None = None
    fit_device: str = "cuda:1"
    seeds: tuple[int, ...] = (43, 44, 45, 46)
    client_ids: tuple[int, ...] = tuple(range(10))
    codecs: dict[str, str]
    parallel_groups: tuple[tuple[str, str], ...] = ()
    parallel_worker_memory_mib: int = Field(default=12500, gt=0)

    @model_validator(mode="after")
    def validate_design(self) -> RunPlan:
        """Keep the requested four-seed, ten-client design and safe output identifiers."""
        assert len(self.seeds) == len(set(self.seeds)) == 4 and min(self.seeds) >= 0
        assert len(self.client_ids) == len(set(self.client_ids)) == 10
        assert tuple(sorted(self.client_ids)) == self.client_ids and all(0 <= client < 30 for client in self.client_ids)
        assert self.codecs and all(name not in {"", ".", ".."} and Path(name).name == name for name in self.codecs)
        grouped_labels = tuple(label for group in self.parallel_groups for label in group)
        assert all(len(group) == 2 for group in self.parallel_groups), "Parallel groups must contain two labels."
        assert len(grouped_labels) == len(set(grouped_labels)), "Parallel labels must be unique across groups."
        assert set(grouped_labels) <= set(self.codecs), f"Unknown parallel codec labels: {set(grouped_labels) - set(self.codecs)}."
        if any(token.split("|", maxsplit=1)[0] == "T" for token in self.codecs.values()):
            assert self.t_setup_root is not None, "T codecs require their separate checkpoint setup."
        return self

    @property
    def cases(self) -> tuple[tuple[str, int], ...]:
        """Expose one measured window per method and seed to the detached supervisor."""
        return tuple((codec, seed) for seed in self.seeds for codec in self.codecs)


def load_setup_plan(path: Path) -> SetupPlan:
    """Read generation inputs with paths relative to the plan file."""
    payload = json.loads(path.read_text())
    for field in ("output_root", "fl_config"):
        payload[field] = (path.parent / payload[field]).resolve()
    return SetupPlan.model_validate(payload)


def load_run_plan(path: Path) -> RunPlan:
    """Read a run plan without generating or fitting any missing setup data."""
    payload = json.loads(path.read_text())
    for field in ("output_root", "setup_root", "setup_plan"):
        payload[field] = (path.parent / payload[field]).resolve()
    if payload.get("t_setup_root") is not None:
        payload["t_setup_root"] = (path.parent / payload["t_setup_root"]).resolve()
    return RunPlan.model_validate(payload)


def load_plan(path: Path) -> SetupPlan | RunPlan:
    """Provide the existing detached supervisor with the selected entry point's plan."""
    return load_run_plan(path) if "setup_root" in json.loads(path.read_text()) else load_setup_plan(path)


def codec_seed(seed: int, round_id: int, client_id: int) -> int:
    """Give each client-round an independent fit seed shared across compared methods."""
    from FL_code.FL_core.explicit_cache import content_hash

    return int(content_hash((seed, 10, round_id, client_id))[:8], 16)


def source_fingerprint() -> str:
    """Identify the numerical and experiment source used to produce local artifacts."""
    from FL_code.FL_core.explicit_cache import content_hash

    root = Path(__file__).resolve().parents[2]
    sources: dict[str, Any] = {
        str(path.relative_to(root)): path.read_bytes()
        for folder in (root / "FL_code", root / "Experiments/S_codec")
        for path in sorted(folder.rglob("*.py")) if not path.name.startswith("test_")
    }
    return content_hash(sources)
