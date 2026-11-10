from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from Experiments.Encoder_history_sandbox.o_probe import ROOT, run_study


def run() -> Path:
    """Compare only 32×2 and 64×2 O encoders on the same fixed splits and fit seeds."""
    started = time.perf_counter()
    paths = {
        "h32_l2": run_study("architecture_h32_l2", hidden_dim=32, layers=2, fit_seeds=(43, 44)),
        "h64_l2": run_study("architecture_h64_l2", hidden_dim=64, layers=2, fit_seeds=(43, 44)),
    }
    studies = {name: json.loads((path / "results.json").read_text()) for name, path in paths.items()}
    result: dict[str, Any] = {
        "study_paths": {name: str(path.relative_to(ROOT)) for name, path in paths.items()},
        "architecture_results": studies,
        "runtime_seconds": time.perf_counter() - started,
        "caveat": "Same fixed coordinate splits and bootstrap source across both architectures; fit seeds are paired stochastic fits, not independent data replicates. Decoder SI is the labeled train-fit coarse proxy, not actual O reconstructions.",
    }
    output = ROOT / "_/data/s_codec" / f"o_architecture_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}"
    output.mkdir(parents=True, exist_ok=False)
    (output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        "# O encoder architecture diagnostic", "",
        result["caveat"], "",
        "| Hidden width × layers | Fit seed | Variant | Selected step | Test cumulative prior bits | Test WMAPE (%) | Gap vs frozen scalar | Gap vs scalar continued |",
        "|---|---:|---|---:|---|---|---|---|",
    ]
    for architecture, study in studies.items():
        for seed, values in study["seeds"].items():
            reports = [("frozen scalar", values["frozen_scalar"]), ("scalar continued", values["scalar_continued"]),
                       ("protected history", values["history"]["protected_history"]),
                       ("joint history", values["history"]["joint_history"])]
            for label, report in reports:
                rd = report["test_rd"]
                step = report.get("validation_selection", {}).get("selected_step", 0)
                lines.append(f"| {architecture} | {seed} | {label} | {step} | "
                             f"{rd['cumulative_native_prior_with_coarse_si_bits']} | {rd['stage_wmape_raw_percent']} | "
                             f"{rd.get('rd_gap_vs_frozen_scalar')} | {rd.get('rd_gap_vs_scalar_continued')} |")
    (output / "report.md").write_text("\n".join(lines) + "\n")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), squeeze=False)
    for axis, seed in zip(axes[0], ("43", "44"), strict=True):
        for architecture, study in studies.items():
            values = study["seeds"][seed]
            reports = [("frozen scalar", values["frozen_scalar"]),
                       ("scalar continued", values["scalar_continued"]),
                       ("protected history", values["history"]["protected_history"]),
                       ("joint history", values["history"]["joint_history"])]
            for label, report in reports:
                rd = report["test_rd"]
                axis.plot(rd["stage_wmape_db"], rd["cumulative_native_prior_with_coarse_si_bits"],
                          marker="o", label=f"{architecture} {label}")
        axis.set_title(f"fit seed {seed}")
        axis.set_xlabel("WMAPE (dB; raw target)")
        axis.grid(True, alpha=0.3)
    axes[0][0].set_ylabel("Cumulative prior bits / coordinate")
    axes[0][-1].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(output / "rd.png", dpi=150)
    plt.close(fig)
    print(f"32×2: {paths['h32_l2']}\n64×2: {paths['h64_l2']}\ncombined: {output}")
    return output


if __name__ == "__main__":
    run()
