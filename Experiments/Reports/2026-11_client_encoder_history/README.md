# 2026-11 — Client encoder history, tailored width, and held-out selection

> Archive note: this dated report preserves its original context. Source, commands and raw-output references use the historical layout; see [retention and recovery](../RETENTION.md).

**Question:** does giving the encoder the client's own past high-resolution updates improve RD for
O, S and T? Follow-ups asked whether a wider (256) model or held-out RD checkpoint selection helps.

All matched runs use the S_codec setup (19 October O/T setup roots, SVHN/ResNet18, FL seed 43),
clients 0–9, one trained round 10 plus nine frozen rounds 11–19, and codec seeds 43–46. Gaps are
equal-distortion rate changes (`rd_metrics.rd_curve_gap`) on pooled mean cumulative oracle full-SI
rANS rates and mean raw WMAPE. Negative favours the first method. Frozen rounds reuse trained
prior weights; nothing was refit.

## Design

- **Encoder history (K=5):** the encoder sees K strictly prior same-client vectors as extra input
  columns. The decoder, prior and payload are unchanged, and no history is transmitted. O trains
  and infers with raw history. S trains with reconstructed history and infers with raw history.
  T uses reconstructed history at both ends. Raw history lives in a disk-backed float32 ring per
  measured client (`Experiments/S_codec/encoder_history.py` at the tag). Warm
  starts keep the parent's scalar column and zero-pad the added columns.
- **Tailored:** `hidden_dim=256`, plus held-out RD checkpoint selection: 8,192 held-out
  coordinates, scored every 5 epochs with rate weight 5.0 on the native prior. S acquires its
  sample with the preceding 128-wide model.

## Findings

| Study (output) | Comparison | Pooled gap | Per seed 43/44/45/46 |
|---|---|---:|---|
| Encoder history (`encoder_history_svhn_20261105`) | O history vs O | −0.32% | −1.5 / +16.3 / −12.5 / −1.4 |
| | S history vs S | +2.47% | +53.7 / −14.9 / −39.0 / +29.9 |
| | T history vs T | +8.24% | +42.1 / −12.4 / +6.3 / +1.4 |
| Width ablation (`o_width_ablation_svhn_20261112`) | O wide (256) vs O | −6.14% | −4.9 / +9.1 / −13.0 / −13.5 |
| | O scalar (256 + held-out) vs O wide | −3.37% | −0.0 / −8.2 / −3.1 / −1.6 |
| | **same, blow-up rows removed from all codecs (22/400)** | **+0.63% / −1.54%** | — |
| Tailored transfer, seed 43 only (`tailored_transfer_fast_svhn_20261111`) | O tailored history vs O tailored scalar | +3.21% | partial: 6 of 36 cases |

1. **Encoder history did not help.** The pooled effects are small (O) or negative (S, T). The
   per-seed swings are far larger than the effects themselves.
2. **The swings come from frozen-round stage-1 blow-ups.** In some frozen rounds, one client's
   stage-1 rate jumps from about 0.39 to 0.7–5.7 bits/float. For a two-bin stage that means the
   prior is confidently wrong. Its joint prior and WMAPE spike too, so the encoder's symbols
   shift as well. The affected rows (any stage above 1.05 bits) were O 12, O history 11, S 25,
   S history 23, T 5 and T history 12, out of 400 each. No symbol errors occurred.
3. **Widening alone is roughly neutral.** Its apparent 6% gain came from O's blow-ups: 19 rows in
   4 of 4 seeds, against 3 rows in 1 seed for O wide. Removing the blow-up rows from all three
   codecs leaves O wide vs O at +0.63%. Without blow-ups, width and selection only move the
   operating point: O wide reaches 0.633 bits at −6.77 dB, O 0.669 at −7.41 dB, and O scalar
   0.716 at −8.10 dB.
4. **Held-out selection was the only variant with zero blow-ups** (0 of 4 seeds). That robustness
   is its main measured benefit; four seeds is a small sample.
5. **Sandbox and probes** (single client, layer and split; native prior only): history encoder
   variants showed no replicated gain. The H64×2 multi-seed confirmation failed in 0 of 3 seeds.

**Open:** why a frozen encoder blows up on a particular client. A suspected cause is the client's
update drifting outside the trained round's range; this has not been tested.

## Source

Outputs were discarded after this report; only the findings above are kept. The exact code and
RunPlans are on `experiment/client-encoder-history` at `81f9ab7`, which is tagged
`archive/client-encoder-history-2026-11`, relative to `master` (`47d29f3`). Rerun a plan from
that tag to regenerate its records.

## Integration

Encoder history, held-out RD selection, width transfer for S, and paired case scheduling were
reverted from active code. Two exact-output speedups were kept:

- the rANS mixin computes each masked-stage prior once per SI access and reuses it, giving
  identical bytes;
- unmeasured and bootstrap frozen plain-O clients only reconstruct and advance history
  (`decode_frozen_o`).
