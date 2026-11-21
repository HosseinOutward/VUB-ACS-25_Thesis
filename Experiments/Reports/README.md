# Completed research

These reports preserve findings and compact evidence. Active implementation lives in `FL_code/`; replay and comparison tools remain in `Experiments/Protocol_test/` and `Experiments/S_codec/`. [Retention and source recovery](RETENTION.md) explains archive tags, removed artifacts, and historical commands.

## Current implementation and recent evidence

- [Matched wide/history-default O/S/T window](2026-11_history_default/README.md): four seeds, one trained plus nine frozen rounds; full-SI rANS, whole-window exclusions, stage tables, and compact numeric evidence. These runs predate the excess penalty.
- [Prior excess-rate penalty](2026-11_prior_excess_penalty/README.md): squared ramped penalty adopted; real-data neutrality and limited synthetic shift evidence.
- [Classical history-SI screen](2026-11_classical_si_screen/README.md): ECVQ, Lloyd, modulo and trellis methods; early raw-history subset with oracle transport and explicit access limits.
- [S versus T diagnostics](2026-11_s_vs_t/README.md): historical native-S transport, acquisition, blow-ups, model-weight charges, and prediction probes. Separate from the newer full-SI comparison.
- [Audit of archived SI prediction](2026-11_si_prediction_audit/AUDIT.md): what the historical 16% prediction-MSE gain measures and why it is not a compression guarantee.
- [Encoder history, width and held-out selection](2026-11_client_encoder_history/README.md): earlier matched study and frozen-stage failure analysis; its earlier integration decision is historical.

[Additional October handoffs](2026-10_local_handoffs/README.md) preserve reports that previously lived only beside ignored runs.

## Earlier studies

- [Sampled-codec development](2026-10_sampled_codec/README.md): acquisition, sample counts, optimizers, extra planes, refiners, and held-out fitting.
- [Oracle protocol stability](2026-10_oracle_protocol_stability/README.md): stabilized defaults and multi-round alternatives.
- [History-storage distortion](2026-10_history_storage_distortion/README.md): storage error, layer summaries, timing, and histograms.
- [Alternating prior/quantizer fitting](2026-10_alternating_prior_quantizer/README.md).
- [Warm-start retraining](2026-09_warm_start_retraining/README.md).
- [Quantizer collapse](2026-09_quantizer_collapse/README.md) and [synthetic quantizer measurements](2026-09_quantizer_check/README.md).
- [Hyperparameter search](2026-09_hyperparameter_search/README.md).
- [Cross-worker SI](2026-08_cross_worker_side_information/README.md) and [index-aware multi-round coding](2026-08_index_aware_multi_round_codec/README.md).
- [Protocol transports](2026-08_protocol_transport/README.md) and [Slepian–Wolf benchmarks](2026-08_slepian_wolf/README.md).

[Invalid cached-training](2026-09_invalid_cached_training/README.md) and [invalid frozen-prior refitting](2026-09_invalid_frozen_prior/README.md) retain their rejection reasons; their measurements are not scientific evidence.
