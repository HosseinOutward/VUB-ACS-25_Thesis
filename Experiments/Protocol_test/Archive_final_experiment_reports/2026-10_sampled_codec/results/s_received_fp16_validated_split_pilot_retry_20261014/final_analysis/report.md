# Received FP16 training-message budget pilot

One fixed SVHN client-0 round-5 target, trace seed 43, fit seed 43. Both S models start from the same projected three-plane baseline and use O's warm 35-epoch optimizer settings. A validated-split candidate trains on 80% of received rows and caps draws at that training partition, so its update count per accepted quantizer candidate is 105 updates at 20k rows and 455 at 100k; it does not match O's 3,080-update budget. This is a two-case exploratory pilot, not a best-three result.

O is imported read-only from the matched cold-fit study; its target and starting-state hashes match. O's full-target quantizer and prior are the intended oracle reference. S fits its quantizer and prior from received FP16 sample values/SI only; the prior is frozen during full-target evaluation. Each S transmits symbols for all N coordinates, with no sample-position restoration.

Primary full-SI rANS curves include the complete compressed sample packet exactly once in stage 1. The sample packet includes transmitted sample coordinates and FP16 labels. Ordinary codec metadata is shown only as a separate proxy adjustment; it is not added to the sample packet cost a second time. The metadata proxy adds the measured ordinary metadata size at stage 1 for both O and S.

Encoder feedback is reported separately as the encoder-only downlink. Decoder and prior weights remain at the server and are excluded from that size. The full-SI prior column for S was trained on sample-only bins/SI; O's corresponding prior uses full-target access.

## Stage RD measurements

Cumulative bits/float; — marks unmeasured values. Distortion averages are raw WMAPE before dB conversion. Marginal rates are final totals only.

| Method | Stage | Marginal | Joint / pre-fit prior | Sample-trained full-SI prior | Full-SI rANS primary | WMAPE dB (raw %) |
|---|---:|---:|---:|---:|---:|---|
| O | 1 | — | 0.2518592 | 0.2438581 | 0.2488729 | -2.856652 (71.972638%) |
| O | 2 | — | 0.4368433 | 0.4140236 | 0.4192594 | -5.070811 (55.777553%) |
| O | 3 | 1.5198060 | 0.7336587 | 0.7002959 | 0.7062083 | -8.520415 (37.495509%) |
| S-20,000 received FP16 | 1 | — | 0.3811414 | 0.3811414 | 0.3869142 | -3.093789 (70.034263%) |
| S-20,000 received FP16 | 2 | — | 0.5049179 | 0.5049179 | 0.5107515 | -4.631368 (58.672093%) |
| S-20,000 received FP16 | 3 | 1.7993462 | 0.7804620 | 0.7804620 | 0.7859368 | -8.779112 (36.395226%) |
| S-100,000 received FP16 | 1 | — | 0.4306377 | 0.4306377 | 0.4360540 | -3.148897 (69.591333%) |
| S-100,000 received FP16 | 2 | — | 0.5368869 | 0.5368869 | 0.5426387 | -4.438704 (59.988060%) |
| S-100,000 received FP16 | 3 | 1.7993365 | 0.7927645 | 0.7927645 | 0.7991392 | -8.175764 (39.013221%) |

## Full-SI rANS equal-distortion rate changes

Complete directed matrices; row versus column, negative favors the row. Each reverse entry is independently recomputed over the shared distortion span.

Exact sample-packet costs are present in the primary S curves; this comparison adds ordinary metadata proxy costs to stage 1.

Primary:

```text
                     O S-20,000 received FP16 S-100,000 received FP16
          O     +0.000    -17.572    -24.596
S-20,000 received FP16    +21.318     +0.000     -7.730
S-100,000 received FP16    +32.619     +8.378     +0.000
```

With ordinary metadata proxy:

```text
                     O S-20,000 received FP16 S-100,000 received FP16
          O     +0.000    -17.567    -24.588
S-20,000 received FP16    +21.310     +0.000     -7.727
S-100,000 received FP16    +32.605     +8.375     +0.000
```

## Packet and model distribution

| Method | Sample rows | Sample packet bytes | Packet bpf, charged once | Ordinary metadata MiB | Ordinary metadata proxy bpf | Encoder-only downlink MiB | Decoder MiB (server-side) |
|---|---:|---:|---:|---:|---:|---:|---:|
| O | — | — | — | 0.000943 | 0.0007076 | 0.416025 | 0.484607 |
| S-20,000 received FP16 | 20,000 | 20,437 | 0.0146218 | 0.000944 | 0.0007083 | 0.415977 | 0.484706 |
| S-100,000 received FP16 | 100,000 | 92,594 | 0.0662472 | 0.000943 | 0.0007076 | 0.416036 | 0.484674 |

## Update-budget, validation selection, and sample-only prior checks

Validation partitions are deterministic per normalization slice and shared between main quantizer and prior selection. Training and prior fits see only the 80% train partition; all current N coordinates are still coded. Main validation score is hard-symbol normalized MSE RD plus conditional CE in nats; prior validation score is hard conditional CE in nats. `updates / candidate` is the full epoch cap; selected best epochs may stop before it. Validation-attempt update totals count every scored attempt that ran.

| Sample rows | Train rows | Validation rows | Split hash | Main draws / epoch | Main batches / epoch | Main updates / candidate | Main accepted candidates | Main best epoch / score | Main attempts / scored updates | Prior draws / epoch | Prior updates / candidate | Prior candidates | Prior best epoch / CE nats | Prior attempts / scored updates | Full-target prior refit rows |
|---:|---:|---:|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|---:|---:|
| 20,000 | 16001 | 3999 | db9340f1e32ca3127ccd9bc387b641e48033408a2a36b7e5270f2ca923b57c92 | 16,001 | 3 | 105 | 2 | -1 / 38.804771 | 2 / 210 | 16,001 | 30 | 3 | -1 / 0.177261 | 3 / 90 | 0 |
| 100,000 | 79995 | 20005 | 2e0141d445771cf09eb63a464209c8fbafc04fb3c3282316a09d107c00ded00a | 79,995 | 13 | 455 | 2 | 1 / 39.419823 | 2 / 910 | 79,995 | 60 | 3 | 12 / 0.169704 | 3 / 180 | 0 |

## Diagnostics

- O: monotone distortion; no flagged prior/rate growth; symbol error rate 0.0%.
- S-20,000 received FP16: monotone distortion; no flagged prior/rate growth; symbol error rate 0.0%.
- S-100,000 received FP16: monotone distortion; no flagged prior/rate growth; symbol error rate 0.0%.

No frozen evaluation window is included. The old S study's full-target prior-refit rate is not used as a sample-only prior result. Any differences from this pilot also reflect the stricter prior-information restriction and should not be attributed solely to sample size.
