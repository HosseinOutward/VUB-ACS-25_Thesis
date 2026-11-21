# Compact history-storage evidence

The baseline and round-shared directories retain `summary.csv`, `metadata.json`, storage measurements, `layer_summary.csv`, `magnitude_summary.csv`, and the original `distortion.png`/`.pdf`. Round-shared per-layer MAPE, all-client admissions/timing/profile tables, and the complete small histogram bundle are also retained. The five research reports remain in the parent directory.

Four detailed `layers.csv`/`magnitude_bins.csv` files (about 24 MiB) were removed. Their paths, hashes and row counts are in [removed_bulk.json](removed_bulk.json). `layer_summary.csv` pools additive quantities per method/tensor over all measured clients/rounds; `magnitude_summary.csv` pools per method/magnitude bin. WMAPE, MAPE and relative L2 are formed after summing the appropriate numerators and denominators. Maxima are retained. Per-observation percentiles and individual client/round measurements cannot be recovered from the compact tables; no pooled percentile is claimed. The original global summaries retain their observed worst/mean layer statistics.

Recreate the two distortion figures from compact tables without FL training, from the repository root:

```bash
.venv/bin/python - <<'PYCODE'
from pathlib import Path
import pandas as pd
from importlib import import_module
plot = import_module('Experiments.Archive.2026-10_history_storage_distortion.code.run').plot
for name in ('svhn_seed44_round0_5_complete', 'svhn_seed44_round_shared_20261005'):
    root = Path('Experiments/Archive/2026-10_history_storage_distortion/results') / name
    plot(pd.read_csv(root / 'layer_summary.csv'), pd.read_csv(root / 'magnitude_summary.csv'), root)
PYCODE
```

To regenerate detailed client/round rows, use the runner and original configuration described in the parent README with a fresh output path under a fresh local output directory. This requires the dataset, original device policy and a new FL replay. Historical summaries are the source of truth for the retained measurements; refitting/replaying under a changed software or numerical environment is not guaranteed to reproduce every bit. These are storage-error and memory/timing measurements, not communication rates or end-to-end learned-codec RD results.
