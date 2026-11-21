# Does compressed history storage distort decoder-side updates?

> Archive note: this dated report preserves its original context. Source, commands and raw-output references use the historical layout; see [retention and recovery](../RETENTION.md).

**Question.** How much error does the current history representation add to real federated-learning updates, especially for small values and exact zeros, and can round-shared normalization reduce it at similar memory cost?

**Conclusion.** The active centered 18-bit-prefix history representation changes every exact zero and creates large relative errors in the smallest-magnitude tail. Round-shared factors reduce global nonzero MAPE from 0.1195% to 0.0887% and the full-SI fraction above 1% error by about 55.8%, but still change every zero and leave substantial small-value error. Uncentered prefix storage gives the best small-value behavior at similar payload size among prefix variants; power-of-two scaled float16 also performs well with about 11.4% more payload memory. These are raw-update storage diagnostics, not communication rates, codec RD results, or evidence of improved FL convergence.

## Setup and limits

The studies use one seed-44 SVHN/ResNet18 identity-FL trajectory. All 30 clients contribute to training; clients 0, 10, and 20 are measured over rounds 0–5 (18 vectors, 201,269,556 float values). The histogram follow-up checks client 10, round 4 and every coordinate in the 150-entry server SI snapshot at the start of round 5. Measurements compare raw local model deltas before and after history storage, so codec reconstruction error is excluded. One trajectory, one architecture, one dataset, and one seed limit generalization. Production history usually stores decoded reconstructions, whose distributions may differ. Shared factors also require decoder-side availability; this experiment does not establish a deployment mechanism for workers that lack the first client's decoded update.

## Reports and evidence

- [Original storage comparison](REPORT.md): seven storage variants, per-layer and within-layer magnitude results.
- [Round-shared proposal and timing](ROUND_SHARED_REPORT.md): matched comparison and all-client admission/retrieval timing.
- [Entry and full-SI histograms](HISTOGRAM_REPORT.md): complete coordinate counts and zero-sensitive error thresholds.
- [Per-layer MAPE table](PER_LAYER_MAPE.md).
- [Retained evidence index](results/README.md): five reports, six figures, compact summaries, metadata, storage/timing/histogram tables, and pooled layer/magnitude tables. The four removed detailed CSVs are documented with hashes and row counts in [removed_bulk.json](results/removed_bulk.json); they are intentionally not retained.

The archived scripts are in [code/](https://github.com/HosseinOutward/VUB-ACS-25_Thesis/tree/37502e5da09d846d78aa68f1825cb0d8de572b0f/Experiments/Archive/2026-10_history_storage_distortion/code). Shared FL, trace, codec, and normalization implementations are imported from `FL_code`; production code is not copied into this archive.

## Regeneration

From the repository root, use `runpy` to execute archived scripts because the dated folder name contains a hyphen. These worker commands write to fresh ignored output directories. The training-based command requires the original SVHN data and configured device; it is not needed to read the retained reports or tables. A new replay emits both the current comparison and round-shared variants in one run. It does not reproduce the distinct historical seven-variant and nine-variant baselines; the retained reports and tables remain authoritative for those runs. Long experiments should follow the repository's detached experiment supervision policy.

```bash
.venv/bin/python -c 'import runpy,sys; sys.argv=["run.py","--output","_/experiments/history_storage_replay_20261019"]; runpy.run_path("Experiments/Archive/2026-10_history_storage_distortion/code/run.py", run_name="__main__")'
.venv/bin/python -c 'import runpy,sys; sys.argv=["timing.py","--output","_/experiments/history_storage_timing_20261019"]; runpy.run_path("Experiments/Archive/2026-10_history_storage_distortion/code/timing.py", run_name="__main__")'
.venv/bin/python -c 'import runpy,sys; sys.argv=["histogram.py","--output","_/experiments/history_storage_histogram_20261019"]; runpy.run_path("Experiments/Archive/2026-10_history_storage_distortion/code/histogram.py", run_name="__main__")'
```

The training runner replays the configured trajectory rather than loading a checkpoint. Timing and histogram runs read the specified reference metadata, identity-match clients, and replay the same trace. Retained historical values are the source of truth; changed software, device, or data environments may change regenerated values. Run the archived focused tests from the repository root with:

```bash
.venv/bin/python -m pytest -q Experiments/Archive/2026-10_history_storage_distortion/code/test_distortion.py
```
