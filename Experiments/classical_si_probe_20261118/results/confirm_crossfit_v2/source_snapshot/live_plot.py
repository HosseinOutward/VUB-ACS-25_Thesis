"""Reuse the existing disposable, failure-safe live plot watcher for this subset study."""
from __future__ import annotations

import argparse
from pathlib import Path

from Experiments.Protocol_test.live_plot import watch


def main() -> None:
    """Watch this runner's records with the experiment's own plot module."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("--runner-pid", type=int, required=True)
    parser.add_argument("--control-dir", type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(watch(args.target, args.runner_pid, args.control_dir,
        plot_module="Experiments.classical_si_probe_20261118.plot",
        source_paths=(Path(__file__).with_name("plot.py"),)))


if __name__ == "__main__":
    main()
