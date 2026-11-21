"""Summarize predictor errors with tensor-size and client-round weighting."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def summarize(root: Path) -> dict[str, Any]:
    """Aggregate predictor errors per client-round and then equally across client-rounds."""
    rows: list[dict[str, Any]] = json.loads((root / "predictors.json").read_text())
    identity = json.loads((root / "test_config.json").read_text())["identity"]
    sizes: dict[int, int] = {}
    for tensor in identity["data"]["tensors"]:
        sizes[int(tensor["id"])] = int(tensor["numel"])
    grouped: dict[tuple[int, int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(int(row["round"]), int(row["client"]), str(row["scope"]))].append(row)

    rounds: dict[str, dict[str, list[dict[str, float]]]] = defaultdict(lambda: {"own": [], "all30": []})
    def combine(items: list[dict[str, Any]]) -> dict[str, float]:
        total = sum(sizes[int(item["tensor"])] for item in items)
        result = {name: sum(float(item[name]) * sizes[int(item["tensor"])] for item in items) / total
                  for name in ("mse", "mae", "target_abs")}
        result["wmape"] = 100 * result["mae"] / result["target_abs"]
        return result

    for (round_id, client, scope), items in grouped.items():
        rounds[str(round_id)][scope].append(combine(items))

    def average(values: list[dict[str, float]]) -> dict[str, float]:
        names = ("mse", "mae", "target_abs", "wmape")
        return {name: sum(value[name] for value in values) / len(values) for name in names}

    pooled = {scope: average([item for round_values in rounds.values() for item in round_values[scope]])
              for scope in ("own", "all30")}
    pooled["relative_mse_change_percent"] = 100 * (pooled["all30"]["mse"] - pooled["own"]["mse"]) / pooled["own"]["mse"]
    per_round = {round_id: {scope: average(values) for scope, values in scopes.items()}
                 for round_id, scopes in sorted(rounds.items(), key=lambda pair: int(pair[0]))}
    for values in per_round.values():
        values["relative_mse_change_percent"] = 100 * (values["all30"]["mse"] - values["own"]["mse"]) / values["own"]["mse"]
    return {"pooled": pooled, "per_round": per_round}


def main() -> None:
    """Print the predictor summary as JSON for one completed output root."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_root", type=Path)
    print(json.dumps(summarize(parser.parse_args().output_root), indent=2))


if __name__ == "__main__":
    main()
