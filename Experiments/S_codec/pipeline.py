"""Run the separate generation and baseline programs under one detached supervisor."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

from Experiments.S_codec.config import load_run_plan, load_setup_plan


def main() -> None:
    """Build the declared setup first, then execute the independent baseline runner."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    args = parser.parse_args()
    plan = load_run_plan(args.plan.resolve())
    setup = load_setup_plan(plan.setup_plan)
    assert setup.output_root == plan.setup_root, "Run setup_root differs from setup_plan.output_root."
    subprocess.run((sys.executable, "-u", "-m", "Experiments.S_codec.generate", str(plan.setup_plan)), check=True)
    subprocess.run((sys.executable, "-u", "-m", "Experiments.S_codec.run", str(args.plan.resolve())), check=True)


if __name__ == "__main__":
    main()
