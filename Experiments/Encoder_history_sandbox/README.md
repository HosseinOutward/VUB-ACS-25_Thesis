# Encoder-history sandbox

Run a bounded, fixed-split diagnostic against the checked-in S_codec setup:

```bash
.venv/bin/python -m Experiments.Encoder_history_sandbox.run --device cuda:1
```

The script reads client 0's saved raw rounds 0–4 from the server checkpoint. It uses round 4 as the target and the same client's raw rounds 0–3 as encoder context and decoder SI. Those first rounds are identity-bootstrap updates, so the reconstructed history equals the raw history. The result is a bootstrap coordinate-heldout diagnostic, not a round-10 protocol result or an S mismatch test.

It samples 16,384 coordinates from the largest trainable parameter tensor, using disjoint 8,192/4,096/4,096 train, validation, and test splits. Normalization comes from training target coordinates only. A cold scalar baseline is validation-selected; scalar continuation and three encoder-history continuations fork its selected state. The encoder-only fit updates only new input columns, shuffled history permutes those columns separately within each split, and joint history fine-tunes all weights. Every fork receives the same batch sequence and Gumbel RNG seed.

The decoder sees the same four historical values as conditional prior SI for all variants. Reported prior rates are native trained joint-prior estimates, not oracle full-SI rANS rates. The 160-step and 400-step baseline budget diagnostics reuse the same heldout coordinates and seed; they are exploratory checks, not independent replicates. Results flag prior stages below 0.01 bits per coordinate and stages without distortion improvement. RD gaps are withheld for curves without strict monotonicity and shared support.

The script writes configuration, split indices, metrics, a concise report, and an RD plot under a fresh `_/data/s_codec/history_sandbox_<timestamp>/` directory. It does not change production code or existing experiment outputs.

## Fixed private-history model probes

Run `.venv/bin/python -m Experiments.Encoder_history_sandbox.o_architecture` for the
bounded 32/64-wide, two-layer probes with fit seeds 43 and 44. Encoder inputs always use
the same four raw own-client history columns. Decoder and prior inputs use only one fixed,
train-fit four-level reconstruction proxy of 120 server-history columns. This replaces
identity-bootstrap SI, which would otherwise expose the encoder's raw history to the
decoder. The proxy is not an actual learned O reconstruction or a transport measurement.

Each fit uses 300 baseline steps and three 60-step continuations: scalar control,
protected history weights, and joint history fitting. Validation RD selects continuations,
including their unchanged start, with strict monotonicity and at least 50% shared distortion
support. Tests are evaluated after selection. Invalid baselines and near-zero stages remain
flagged; averaging across fit seeds does not establish independent-data replication.
