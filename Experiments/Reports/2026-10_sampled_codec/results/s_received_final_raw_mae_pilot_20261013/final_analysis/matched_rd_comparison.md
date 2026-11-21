# Received-prefix final raw-MAE pilot

This is an untrimmed, predeclared seed 43–45 comparison. The causal objective-only comparison is final-S raw-MAE versus final-S MSE under the existing normalized-MAE acquisition fit. Acquisition and final-fit schedule, 3.6M sample size, received-prefix fitting, frozen final-S encoder, source target, starting weights, decoder SI, sample coordinates, acquired symbol bytes and metadata are paired exactly. The only intended difference is the final-S distortion objective.

The selected sample is decoded before fitting the replacement S model. Final raw-MAE uses the exact per-slice scales from the received packet's normalization metadata and denominator `max(mean(abs(decoded_teacher_raw_sample)), float32.tiny)`. This uses only the acquired reconstruction and packet metadata, not current-target labels. The previous/acquisition fit remains MSE at its final-distortion boundary. The full-vector/full-SI rANS curve charges all acquired symbols, overhead, and metadata; sample WMAPE is diagnostic only.

O and old S_e1/MSE are read-only end-to-end context, not causal controls: old S_e1 uses a trainable encoder and reencode-teacher final fitting. The normalized-MAE control is read-only from the matched received-prefix study. No baseline or reference fits were rerun.

Cohort points average cumulative rates and raw WMAPE over all three fixed seeds before dB conversion and equal-distortion comparison. Each matrix direction is recomputed; negative favors the row. No seed trimming or client exclusions are applied. Nonmonotone curves or pairs without shared distortion support are shown as unavailable. The gzip/pickle wrappers differ because their nested PyTorch tensor pickle stores a storage-key string that changes with the allocated storage (and gzip headers record the serialization time); decoded symbols, coordinates, normalization factors, outlier metadata, wrapper lengths, and charged rates are checked directly.

## Full-vector stage RD means

| Method | Stage | Marginal | Joint/pre-fit prior | Temporal prior | Full-SI prior | Native rANS | Temporal rANS | Full-SI rANS | WMAPE dB (raw %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| O | 1 | — | 0.352643 | — | 0.321005 | 0.326197 | — | 0.326197 | -3.407677 (67.548570%) |
| O | 2 | — | 0.498275 | — | 0.451549 | 0.456943 | — | 0.456943 | -5.095414 (55.619783%) |
| O | 3 | 1.246088 | 0.688453 | — | 0.621535 | 0.627267 | — | 0.627267 | -7.303473 (43.134655%) |
| S_e1 | 1 | — | 0.491600 | — | 0.485804 | 0.495438 | — | 0.495438 | -4.877532 (57.032632%) |
| S_e1 | 2 | — | 0.618481 | — | 0.576583 | 0.586390 | — | 0.586390 | -5.556091 (52.746718%) |
| S_e1 | 3 | 1.762430 | 0.802673 | — | 0.743509 | 0.753645 | — | 0.753645 | -8.546915 (37.381288%) |
| S_received_MAE | 1 | — | 0.501381 | — | 0.499920 | 0.509250 | — | 0.509250 | -5.264053 (54.550328%) |
| S_received_MAE | 2 | — | 0.580648 | — | 0.577897 | 0.587461 | — | 0.587461 | -6.378587 (47.981152%) |
| S_received_MAE | 3 | 1.973689 | 0.764151 | — | 0.760113 | 0.770122 | — | 0.770122 | -9.187284 (34.724486%) |
| S_received_final_raw_MAE | 1 | — | 0.501379 | — | 0.499904 | 0.509169 | — | 0.509169 | -5.161854 (55.195963%) |
| S_received_final_raw_MAE | 2 | — | 0.580690 | — | 0.577839 | 0.587305 | — | 0.587305 | -6.089888 (49.602731%) |
| S_received_final_raw_MAE | 3 | 1.973689 | 0.764092 | — | 0.760052 | 0.769968 | — | 0.769968 | -9.201836 (34.666358%) |

## Full-SI rANS directed matrix (%)

Row versus column; negative favors row.

```text
                     O       S_e1 S_received_MAE S_received_final_raw_MAE
          O     +0.000    -12.345     -5.368     -7.771
       S_e1    +14.084     +0.000     +6.457     +4.494
S_received_MAE     +5.672     -6.065     +0.000     -1.537
S_received_final_raw_MAE     +8.425     -4.301     +1.561     +0.000
```

## Paired seed comparisons

Each gap uses that pair's shared WMAPE-dB interval; it is a seed-level diagnostic, not an aggregate estimate.

| Seed | Comparator | Final raw-MAE vs comparator (%) | Comparator vs final raw-MAE (%) |
|---:|---|---:|---:|
| 43 | O | +10.940 | -9.861 |
| 43 | S_e1 | -0.435 | +0.437 |
| 43 | S_received_MAE | +1.442 | -1.421 |
| 44 | O | +5.874 | -5.548 |
| 44 | S_e1 | -3.137 | +3.238 |
| 44 | S_received_MAE | +1.478 | -1.456 |
| 45 | O | +8.292 | -7.657 |
| 45 | S_e1 | -8.283 | +9.031 |
| 45 | S_received_MAE | +1.760 | -1.730 |

## Acquisition packet and state parity

Decoded acquisition symbols and metadata match the normalized-MAE control exactly. The serialized wrapper is not byte-identical, but has equal length and equal charged rates.

| Seed | Acquisition/refiner state hash | Index hash | Symbol-payload hash | Encoder hash | Wrapper bytes | Sample rANS b/float |
|---:|---|---|---|---|---:|---:|
| 43 | `a0655ebd5213f91ef7c3cdcab224589dafeea061178813e2992613313f6b42b4` | `d286c98d8509b7fa495425fe6effa596b8d6dbdfecfa55a83110aff7f2e7ce15` | `e2c9ec86f59f2dc2bd9d8881b684a9df7a4c6996d31cab1bbb5c8d3ae1f714b5` | `59d6de00512cfee710f160c4bcadbd172dc9770d033cca9195e52366e2b94a31` | 369248 | 0.263488314 |
| 44 | `753254a62a0261b334cebe1106975ec060d6b3adf4415226a5fc117e8a34bcc5` | `29dabb2c9ff0663551dedd23b1b6531a6ce363af9637d8f0a1197e87f80fe616` | `ef7a49560d712e0837b3235f7c50665f1526f3c8ad3e3ceaa8532ca2a82ca6ea` | `59d6de00512cfee710f160c4bcadbd172dc9770d033cca9195e52366e2b94a31` | 361718 | 0.258102343 |
| 45 | `c302a4ac3dda9347a56a8144e0cfab4d51de597ecbc41c18d8a237d5a3bea9c0` | `625c9c1b3e12764802da24f9392d00535f62f47b8800af58be350bf0b782d739` | `d8e225a68a3a73df10db2b57263f0e9f0614617656ad247fcf79cf50d11888b9` | `59d6de00512cfee710f160c4bcadbd172dc9770d033cca9195e52366e2b94a31` | 370686 | 0.264531453 |

## Sample diagnostics (FYI)

| Method | Seed | Sample WMAPE % | Sample prior/rANS b/float | rANS overhead b/float | Metadata MiB | Full-vector/full-SI rANS b/float |
|---|---:|---:|---:|---:|---:|---|
| S_e1 | 43 | 35.115167 | 0.253369/0.258044 | 0.005882 | 0.000960 | 0.488672/0.582709/0.739549 |
| S_e1 | 44 | 32.094492 | 0.273244/0.277750 | 0.005882 | 0.000961 | 0.504720/0.578056/0.753011 |
| S_e1 | 45 | 33.766131 | 0.265875/0.270617 | 0.005882 | 0.000961 | 0.492922/0.598405/0.768375 |
| S_e1 mean | 43–45 | 33.658597 | 0.264163/0.268804 | 0.005882 | 0.000961 | — |
| S_received_MAE | 43 | 33.469236 | 0.259032/0.263488 | 0.005882 | 0.000960 | 0.510694/0.588958/0.771625 |
| S_received_MAE | 44 | 33.815308 | 0.253513/0.258102 | 0.005882 | 0.000961 | 0.505257/0.583435/0.765964 |
| S_received_MAE | 45 | 33.521968 | 0.260664/0.264531 | 0.005882 | 0.000961 | 0.511799/0.589988/0.772777 |
| S_received_MAE mean | 43–45 | 33.602171 | 0.257737/0.262041 | 0.005882 | 0.000961 | — |
| S_received_final_raw_MAE | 43 | 33.469236 | 0.259032/0.263488 | 0.005882 | 0.000960 | 0.510663/0.588832/0.771499 |
| S_received_final_raw_MAE | 44 | 33.815308 | 0.253513/0.258102 | 0.005882 | 0.000961 | 0.505208/0.583332/0.765998 |
| S_received_final_raw_MAE | 45 | 33.521968 | 0.260664/0.264531 | 0.005882 | 0.000961 | 0.511637/0.589750/0.772407 |
| S_received_final_raw_MAE mean | 43–45 | 33.602171 | 0.257737/0.262041 | 0.005882 | 0.000961 | — |

Nonmonotone seed curves: none.
Symbol-error records: none.
