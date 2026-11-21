# Received FP16 training-message budget pilot

One fixed SVHN client-0 round-5 target, trace seed 43, fit seed 43. Both S models start from the same projected three-plane baseline and use O's warm 35-epoch optimizer settings. Each fit repeats the received sample pool to O's 550k draws per epoch (88 batches, 3,080 updates per accepted quantizer candidate). This is a two-case exploratory pilot, not a best-three result.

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
| S-20,000 received FP16 | 1 | — | 3.1043769 | 3.1043769 | 2.2761015 | -1.506288 (84.078624%) |
| S-20,000 received FP16 | 2 | — | 6.3259917 | 6.3259917 | 4.6001108 | -2.820619 (72.271831%) |
| S-20,000 received FP16 | 3 | 2.2587217 | 8.9796244 | 8.9796244 | 6.5342797 | -4.342150 (60.658616%) |
| S-100,000 received FP16 | 1 | — | 1.2836539 | 1.2836539 | 1.1181785 | -2.519349 (74.822556%) |
| S-100,000 received FP16 | 2 | — | 3.2090824 | 3.2090824 | 2.6468098 | -6.270143 (48.583952%) |
| S-100,000 received FP16 | 3 | 2.2346387 | 5.2635332 | 5.2635332 | 4.2198296 | -8.946008 (35.702580%) |

## Full-SI rANS equal-distortion rate changes

Complete directed matrices; row versus column, negative favors the row. Each reverse entry is independently recomputed over the shared distortion span.

Exact sample-packet costs are present in the primary S curves; this comparison adds ordinary metadata proxy costs to stage 1.

Primary:

```text
                     O S-20,000 received FP16 S-100,000 received FP16
          O     +0.000    -94.526    -80.993
S-20,000 received FP16  +1726.651     +0.000   +260.047
S-100,000 received FP16   +426.129    -72.226     +0.000
```

With ordinary metadata proxy:

```text
                     O S-20,000 received FP16 S-100,000 received FP16
          O     +0.000    -94.517    -80.989
S-20,000 received FP16  +1723.849     +0.000   +259.919
S-100,000 received FP16   +426.016    -72.216     +0.000
```

## Packet and model distribution

| Method | Sample rows | Sample packet bytes | Packet bpf, charged once | Ordinary metadata MiB | Ordinary metadata proxy bpf | Encoder-only downlink MiB | Decoder MiB (server-side) |
|---|---:|---:|---:|---:|---:|---:|---:|
| O | — | — | — | 0.000943 | 0.0007076 | 0.416025 | 0.484607 |
| S-20,000 received FP16 | 20,000 | 20,438 | 0.0146225 | 0.000944 | 0.0007083 | 0.415963 | 0.484468 |
| S-100,000 received FP16 | 100,000 | 92,595 | 0.0662479 | 0.000944 | 0.0007083 | 0.416186 | 0.484694 |

## Update-budget, validation selection, and sample-only prior checks

Validation partitions are deterministic per normalization slice and shared between main quantizer and prior selection. Training and prior fits see only the 80% train partition; all current N coordinates are still coded. Main validation score is hard-symbol normalized MSE RD plus conditional CE in nats; prior validation score is hard conditional CE in nats. `updates / candidate` is the full epoch cap; selected best epochs may stop before it. Validation-attempt update totals count every scored attempt that ran.

| Sample rows | Train rows | Validation rows | Split hash | Main draws / epoch | Main batches / epoch | Main updates / candidate | Main accepted candidates | Main best epoch / score | Main attempts / scored updates | Prior draws / epoch | Prior updates / candidate | Prior candidates | Prior best epoch / CE nats | Prior attempts / scored updates | Full-target prior refit rows |
|---:|---:|---:|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|---:|---:|
| 20,000 | — | — | — | 550,000 | 88 | 3,080 | 2 | — / — | — / — | 550,000 | 330 | 3 | — / — | — / — | 0 |
| 100,000 | — | — | — | 550,000 | 88 | 3,080 | 2 | — / — | — / — | 550,000 | 330 | 3 | — / — | — / — | 0 |

## Diagnostics

- O: monotone distortion; no flagged prior/rate growth; symbol error rate 0.0%.
- S-20,000 received FP16: joint prior exceeds marginal, stage 1 native stream growth 2.276101 bpf, stage 2 native stream growth 2.324009 bpf, stage 3 native stream growth 1.934169 bpf; symbol error rate 0.0%.
- S-100,000 received FP16: joint prior exceeds marginal, stage 1 native stream growth 1.118179 bpf, stage 2 native stream growth 1.528631 bpf, stage 3 native stream growth 1.573020 bpf; symbol error rate 0.0%.

No frozen evaluation window is included. The old S study's full-target prior-refit rate is not used as a sample-only prior result. Any differences from this pilot also reflect the stricter prior-information restriction and should not be attributed solely to sample size.
