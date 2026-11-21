# 2026-10 — Sampled-codec development studies

> Archive note: this dated report preserves its original context. Source, commands and raw-output references use the historical layout; see [retention and recovery](../RETENTION.md).

## Question and setup

Can a useful quantizer be fitted from acquired current-update samples after paying for acquisition? S fits from selected coordinates reconstructed by the preceding deployed quantizer, using decoder-visible history as side information. SR adds conditional rANS transport. SO/SOR used raw sampled labels in historical controls; older zero-cost raw-label records retain that assumption. O assumes free full-target fitting and is a privileged reference.

The studies mostly use one fixed SVHN/ResNet18 gradient with repeated fit seeds, not full protocol windows. They investigate sample count and optimizer settings, extra acquisition planes, dedicated refinement, loss variants, frozen encoder/backbone capacity, held-out fitting, and full-vector acquisition. Several historical rate results fit priors on current full-target symbols; those measurements retain that decoder-access confound. Full-vector acquisition collapses standard S to one point and does not establish a useful multi-stage curve.

## Findings and limits

The twenty-seed S04/S08 comparison supports S08 as a provisional optimizer setting, not a significant optimizer improvement. Extra acquisition/refinement planes and reported sample reconstructions must be interpreted with their acquisition-packet costs. Held-out studies often selected initialization or epoch zero despite lower training error. Full-vector acquisition demonstrates the high cost of acquiring all coordinates. None of these studies establishes population-wide or end-to-end federated-learning gains.

## Study reports

- [Sample count, optimizer, and search overview](reports/SAMPLED_SEARCH_REPORT.md)
- [Twenty-seed S04/S08 comparison](reports/S04_S08_EXPANDED_SEED_REPORT.md)
- [Local grid results](reports/S_LOCAL_GRID_REPORT.md), [comparison](reports/S_LOCAL_GRID_COMPARISON_REPORT.md)
- [Extra-plane sweep](reports/S_EXTRA_PLANE_SWEEP.md)
- [Dedicated refiner sweep](reports/S_DEDICATED_REFINER_SWEEP.md)
- [Full-vector acquisition](reports/S_FULL_VECTOR_ACQUISITION_20261016.md) and [results](reports/S_FULL_VECTOR_RESULTS_20261016.md)
- [Received-FP16 held-out pilot](reports/S_RECEIVED_FP16_VALIDATED_PILOT_PROGRESS_20261014.md)
- Remaining dated pilot/progress notes are grouped in [`reports/`](https://github.com/HosseinOutward/VUB-ACS-25_Thesis/tree/11458d28a4bddeba0d9b70f07256cbd222a3f337/Experiments/Protocol_test/Archive_final_experiment_reports/2026-10_sampled_codec/reports).

## Reproducibility and retention

Archived runners, analysis helpers, and study tests are in [`code/`](https://github.com/HosseinOutward/VUB-ACS-25_Thesis/tree/11458d28a4bddeba0d9b70f07256cbd222a3f337/Experiments/Protocol_test/Archive_final_experiment_reports/2026-10_sampled_codec/code); dated study plans are in [`plans/`](https://github.com/HosseinOutward/VUB-ACS-25_Thesis/tree/11458d28a4bddeba0d9b70f07256cbd222a3f337/Experiments/Protocol_test/Archive_final_experiment_reports/2026-10_sampled_codec/plans). Their former top-level module paths in historical report commands are provenance. Invoke an archived module from the repository root by its current dotted path (the dated package component intentionally contains a hyphen):

```bash
.venv/bin/python -m Experiments.Protocol_test.Archive_final_experiment_reports.2026-10_sampled_codec.code.sampled_local_grid --help
```

The first command shows the current archived CLI. Retained reports and compact measured records can be inspected without training. Full case-report regeneration requires complete run artifacts; where weights, caches, or starting runs are absent, recreate them with a new run. Commands embedded in dated study reports are preserved as historical provenance, and their former top-level module paths are not current entry points.

The detached supervisor also supports archived custom plans. Copy the appropriate archived plan to a fresh plan file, set its output root to a new ignored directory, then pass the matching archived worker, plotter, and plan modules. For a sampled plane sweep, for example:

```bash
.venv/bin/python -m Experiments.Protocol_test.detached_replay launch <fresh-plan.json> --worker-module Experiments.Protocol_test.Archive_final_experiment_reports.2026-10_sampled_codec.code.sampled_plane_sweep --plotter-module Experiments.Protocol_test.Archive_final_experiment_reports.2026-10_sampled_codec.code.sampled_plane_sweep --plan-module Experiments.Protocol_test.Archive_final_experiment_reports.2026-10_sampled_codec.code.sampled_plane_sweep
```

For the composed full-vector acquisition plan, use `Experiments.Protocol_test.Archive_final_experiment_reports.2026-10_sampled_codec.code.full_vector_acquisition` for all three module arguments. Plans preserve historical measurement/configuration values; original source paths in evidence are provenance, not supplied data.

[`results/`](https://github.com/HosseinOutward/VUB-ACS-25_Thesis/tree/11458d28a4bddeba0d9b70f07256cbd222a3f337/Experiments/Protocol_test/Archive_final_experiment_reports/2026-10_sampled_codec/results) contains compact measured records, configurations, reports, and figures from the former `Experiments/Archive/2026-10_sampled_codec_studies` tree. [`manifest.json`](https://github.com/HosseinOutward/VUB-ACS-25_Thesis/blob/11458d28a4bddeba0d9b70f07256cbd222a3f337/Experiments/Protocol_test/Archive_final_experiment_reports/2026-10_sampled_codec/manifest.json) retains original source hashes and validates retained files. The manifest inventories retained files, three individually listed large cache/weight omissions, and four individually listed routine runner/health files; remaining exclusions are documented by category, not path by path. No dataset or shared trace was removed. Recreating removed weights/caches requires a fresh full run; reproducing summaries from retained artifacts does not require training. Refit identity is not guaranteed.
