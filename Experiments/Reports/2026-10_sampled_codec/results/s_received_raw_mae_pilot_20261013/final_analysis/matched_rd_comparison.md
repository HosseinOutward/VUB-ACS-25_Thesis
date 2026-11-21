# Received-prefix raw-MAE acquisition pilot

This is an untrimmed, fixed seed 43–45 comparison. The objective-only comparison is raw-MAE versus normalized-MAE: acquisition/refiner and final-S schedules, 3.6M sample size, received-prefix fitting, frozen final-S encoder, target, starting weights, SI, and sample coordinates are matched; only the acquisition loss changes. O and S_e1/MSE are read-only end-to-end context from the cold-fit five-seed study, not causal controls: S_e1 uses reencode-teacher final fitting with a trainable encoder. Normalized-MAE records are read-only from the received-prefix five-seed confirmation. No control fits or sample payloads were reused.

For each active plane, raw-MAE distortion is `(2 * reconst_ld / max(mean(abs(baseline_raw_target)), float32.tiny)) * mean_i(scale_i * mean_coordinate(abs(xnorm_hat_i - xnorm_i)))`, plus the unchanged KL rate; plane losses are then averaged. Each `scale_i` is the exact per-slice scale from `PreprocessMetadata.norm_factors` for that baseline fit target. The scale-normalized denominator makes positive uniform changes of raw units cancel, including for tiny source values. No current-target labels or current-target-derived scale weights enter acquisition training. The final-S fit consumes the actually received ordinary prefix sample, and the reported full-vector/full-SI rANS curve includes all charged sample symbols, overhead, and metadata. Sample WMAPE is diagnostic only.

Cohort curves average cumulative rates and raw WMAPE over the same three seeds before WMAPE-to-dB conversion and equal-distortion comparison. Each matrix direction is recomputed; negative favors the row. No trimming or client exclusions are applied.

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
| S_received_raw_MAE | 1 | — | 0.522264 | — | 0.520834 | 0.530389 | — | 0.530389 | -5.314353 (54.235336%) |
| S_received_raw_MAE | 2 | — | 0.601553 | — | 0.598756 | 0.608515 | — | 0.608515 | -6.379466 (47.976297%) |
| S_received_raw_MAE | 3 | 1.911436 | 0.784975 | — | 0.780986 | 0.791174 | — | 0.791174 | -9.228130 (34.561572%) |

## Full-SI rANS directed matrix (%)

```text
                     O       S_e1 S_received_MAE S_received_raw_MAE
          O     +0.000    -12.345     -5.368     -8.449
       S_e1    +14.084     +0.000     +6.457     +3.163
S_received_MAE     +5.672     -6.065     +0.000     -2.956
S_received_raw_MAE     +9.229     -3.066     +3.046     +0.000
```

## Paired seed comparisons

Each gap uses that pair's shared WMAPE-dB interval; entries are diagnostic and are not averaged for the cohort result. Raw-MAE versus normalized-MAE isolates the acquisition objective. O and old MSE comparisons show end-to-end context because their final-S fitting paths differ.

| Seed | Comparator | Raw-MAE vs comparator (%) | Comparator vs raw-MAE (%) |
|---:|---|---:|---:|
| 43 | O | +14.540 | -12.694 |
| 43 | S_e1 | +3.222 | -3.122 |
| 43 | S_received_MAE | +5.247 | -4.985 |
| 44 | O | +7.085 | -6.617 |
| 44 | S_e1 | -1.793 | +1.826 |
| 44 | S_received_MAE | +3.182 | -3.084 |
| 45 | O | +5.935 | -5.602 |
| 45 | S_e1 | -9.443 | +10.428 |
| 45 | S_received_MAE | +0.735 | -0.729 |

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
| S_received_raw_MAE | 43 | 31.013696 | 0.300444/0.305005 | 0.005882 | 0.000961 | 0.552211/0.630475/0.813141 |
| S_received_raw_MAE | 44 | 32.163338 | 0.281527/0.286097 | 0.005882 | 0.000960 | 0.533214/0.611259/0.793911 |
| S_received_raw_MAE | 45 | 34.024962 | 0.254021/0.258632 | 0.005882 | 0.000962 | 0.505743/0.583810/0.766471 |
| S_received_raw_MAE mean | 43–45 | 32.400665 | 0.278664/0.283245 | 0.005882 | 0.000961 | — |

All 12 curves have zero symbol errors. Nonmonotone seed curves: none.
