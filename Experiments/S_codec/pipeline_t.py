"""Run the dedicated one-time T setup before its warm baseline windows."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

from Experiments.S_codec.config import load_run_plan


def main() -> None:
    """Generate the separate T checkpoint set, then start the explicitly declared T plan."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    args = parser.parse_args()
    path = args.plan.resolve()
    plan = load_run_plan(path)
    assert set(plan.codecs) == {"T"} and plan.t_setup_root is not None
    setup_plan = path.with_name("setup_t_svhn_20261019.json")
    subprocess.run((sys.executable, "-u", "-m", "Experiments.S_codec.generate_t", str(setup_plan)), check=True)
    subprocess.run((sys.executable, "-u", "-m", "Experiments.S_codec.run", str(path)), check=True)


if __name__ == "__main__":
    main()
