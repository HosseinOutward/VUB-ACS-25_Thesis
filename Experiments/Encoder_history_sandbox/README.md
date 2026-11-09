# Encoder-history sandbox

Run a bounded, fixed-split diagnostic against the checked-in S_codec setup:

```bash
.venv/bin/python -m Experiments.Encoder_history_sandbox.run --device cuda:1
```

The script reads client 0's saved raw rounds 0–4 from the server checkpoint. It uses round 4 as the target and the same client's raw rounds 0–3 as encoder context and decoder SI. Those first rounds are identity-bootstrap updates, so the reconstructed history equals the raw history. The result is a bootstrap coordinate-heldout diagnostic, not a round-10 protocol result or an S mismatch test.

It samples 16,384 coordinates from the largest trainable parameter tensor, using disjoint 8,192/4,096/4,096 train, validation, and test splits. Normalization comes from training target coordinates only. A cold scalar baseline is validation-selected; scalar continuation and three encoder-history continuations fork its selected state. The encoder-only fit updates only new input columns, shuffled history permutes those columns separately within each split, and joint history fine-tunes all weights. Every fork receives the same batch sequence and Gumbel RNG seed.

The decoder sees the same four historical values as conditional prior SI for all variants. Reported prior rates are native trained joint-prior estimates, not oracle full-SI rANS rates. The 160-step and 400-step baseline budget diagnostics reuse the same heldout coordinates and seed; they are exploratory checks, not independent replicates. Results flag prior stages below 0.01 bits per coordinate and stages without distortion improvement. RD gaps are withheld for curves without strict monotonicity and shared support.

The script writes configuration, split indices, metrics, a concise report, and an RD plot under a fresh `_/data/s_codec/history_sandbox_<timestamp>/` directory. It does not change production code or existing experiment outputs.
