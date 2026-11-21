"""Run the locked fresh screen and two small predictor-seed checks sequentially."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .config import load_plan


def main() -> None:
    """Wait for the older diagnostic, then use one bounded supervised worker for the final queue."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    prior = root / "results/final_v3"
    while not (prior / "complete.json").exists():
        status = json.loads((root / "results/final_v3_control/supervisor.json").read_text())["status"]
        assert status != "failed", "Earlier diagnostic failed; inspect it before continuing."
        time.sleep(30)
    os.nice(15)
    plans = (args.plan.resolve(), root / "fresh_predictor44_v4.json", root / "fresh_predictor45_v4.json")
    for path in plans:
        plan = load_plan(path)
        print(f"START {plan.name}", flush=True)
        subprocess.run((sys.executable, "-u", "-m", "Experiments.classical_si_probe_20261118.run", str(path)),
            env=os.environ | {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}, check=True)
        with (plan.output_root / "report_run.log").open("w") as log:
            subprocess.run((sys.executable, "-m", "Experiments.classical_si_probe_20261118.report", str(plan.output_root)),
                stdout=log, stderr=subprocess.STDOUT, check=True)
        print(f"COMPLETE {plan.name}", flush=True)
    (root / "results/queue_complete.json").write_text(json.dumps({"plans": [str(path) for path in plans]}))


if __name__ == "__main__":
    main()
