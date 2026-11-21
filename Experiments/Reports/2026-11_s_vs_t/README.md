# S versus T diagnostics

Analysis of completed October SVHN/ResNet18 windows, clients 0–9, seeds 43–46, trained round 10 plus frozen rounds 11–19. All tables were recomputed from the completed records during consolidation; no fitting was performed.

- [Rate decomposition](decompose.txt): full square RD comparisons, stage priors/transport/distortion, acquisition charges, dead/blown stages, symbol errors, and symmetric whole-window exclusions.
- [Uncoded-stage what-if](cap.txt): per-vector and lag-one stage switches; diagnostic hypothetical rates, not an implemented transport.
- [Model-weight charges](weights.txt): recorded and hypothetical T model transmission costs, kept separate from measured transport.
- [Blow-up anatomy](blowups.txt): client/round and seed persistence, stage behavior, and raw-update statistics.
- [SI prediction probes](si_prediction/): retained printed analyses for IID, two non-IID partitions, and an August-like bridge. Their Gaussian proxies are not measured codec rates.

The historical `server_si_rans_*` field means full-SI transport for O/T but native sample-prior transport for S. **These tables are not a matched full-SI S/O/T ranking.** Use the [November full-SI comparison](../2026-11_history_default/README.md) separately. No absent full-SI S measurements have been inferred.

Source runners and analysis are at `archive/consolidation-source-2026-11:Experiments/SvT/` and `Experiments/SI_probe/`. Extracted prediction tensors and detailed run records were discarded; a small record sample remains alongside the reports. Prediction-fit grants and within-round SI vary by probe and are described by its source and printed labels.
