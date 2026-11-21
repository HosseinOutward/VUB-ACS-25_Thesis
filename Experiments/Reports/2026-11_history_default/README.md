# Wide history-default O/S/T comparison

Completed SVHN/ResNet18 windows: clients 0–9, codec seeds 43–46, trained round 10 followed by frozen rounds 11–19, fixed FL seed 43. The November setup uses the wider encoder and five own-client history vectors. These runs predate the squared excess-rate penalty; they do not validate the complete current default combination.

[REPORT.txt](REPORT.txt) contains full independently recomputed rate-change matrices, per seed and pooled, with/without symmetric whole-window exclusions, trained/frozen diagnostics, stage rates and raw WMAPE. Full-SI rANS is primary; the saved operational coder rates also use that oracle transport. An independent native-S or temporal-T transport was not measured here. Frozen rounds reuse trained priors without refitting. S acquisition is charged once in the first stage.

[window_points.csv](window_points.csv) retains per-seed/client cumulative stage means and mean raw WMAPE separately for the full window, trained round, and frozen rounds. [failure_flags.csv](failure_flags.csv) names the affected methods, rounds, stages and seed/client windows; [coverage.csv](coverage.csv) identifies the twelve completed cases. Detailed per-round records and repeated plots were discarded after aggregation. The report's source is `Experiments/SvT/history_default_report.py` at tag `archive/history-default-analysis-2026-11`.

These are oracle conditional-transport RD measurements, with decoder context and target-fitted prior weights granted at both transport endpoints. They do not establish achievable Slepian–Wolf communication costs or FL convergence.
