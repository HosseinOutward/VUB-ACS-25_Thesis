"""Small plans understood by the existing detached experiment supervisor."""
from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict


class Plan(BaseModel):
    """Subset choices and output location consumed by the classical screen runner."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str
    output_root: Path
    cases: tuple[tuple[int, int, int], ...]
    seeds: tuple[int, ...] = (43, 44, 45)
    history: int = 3
    levels: tuple[int, ...] = (2, 4, 8, 16)
    predictor_seed: int = 43
    data_variant: str = "data"


def load_plan(path: Path) -> Plan:
    """Read a named subset plan with paths relative to the plan file."""
    data = json.loads(path.read_text())
    data["output_root"] = (path.parent / data["output_root"]).resolve()
    return Plan.model_validate(data)
