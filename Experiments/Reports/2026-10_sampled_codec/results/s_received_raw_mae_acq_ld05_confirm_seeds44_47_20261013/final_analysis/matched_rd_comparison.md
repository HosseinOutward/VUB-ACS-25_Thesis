# Raw-MAE acquisition λ=0.5 confirmation (seeds 43–47)

The practical raw-domain acquisition-MAE fit at λ=0.5 is paired against read-only O and normalized-MAE acquisition references on the same fixed SVHN client-0 round-5 target, starting weights and SI. Seed 43 is carried forward from the completed λ=0.5 pilot (not refit); seeds 44–47 are fresh fits from the dated confirmation plan, with no cached fits. The changed parameter is the acquisition refiner's local `reconst_ld` multiplier; the raw-MAE loss source/denominator, 3.6M sample, 140/28 epoch schedule, received-prefix bins, frozen final encoder, and final-MSE loss remain fixed.

All-five curves average cumulative rates and raw WMAPE before dB conversion. Primary rates are metadata-adjusted measured-size estimates: stage one adds `8 * 2^20 * (meta_data_size + sample_metadata_size) / model_size` bits/float to coded full-SI rANS; O uses base metadata only. These are standalone gzip/pickle compressed-size proxies, not exact additive fragments of nested payload serialization. The sample rANS byte rate already includes header and lane flush, so diagnostic overhead is not added again. Full-payload `final_bytes` is distinct. Original coded full-SI and exact native transport matrices are shown separately. Best-three selection is independent per method: each seed's metadata-adjusted full-SI curve is ranked against the same full-five O mean over the common distortion span shared by every individual curve and that O mean. Lower integrated mean rate is better; ties use seed order. The table records every kept and excluded seed. No client exclusions apply.

Fit coverage is 5/5 for O, normalized-MAE, and raw-MAE λ=0.5. Common ranking span: -6.143485 to -5.674847 WMAPE dB (49.297595% to 52.030457% raw WMAPE). All curves are monotone, all symbol-error rates are zero, and there are no exclusions.

## Independent best-three seed selection

| Method | Seed | Mean metadata-adjusted measured-size estimate over common span | Gap vs full-five O mean (%) | Best-three |
|---|---:|---:|---:|---|
| O | 43 | 0.489703978 | -4.859030 | yes |
| O | 46 | 0.492340219 | -4.346854 | yes |
| O | 47 | 0.515879039 | +0.226329 | yes |
| O | 45 | 0.528528758 | +2.683950 | no |
| O | 44 | 0.537562256 | +4.439001 | no |
| S_received_MAE | 45 | 0.554471419 | +7.724158 | yes |
| S_received_MAE | 44 | 0.554835127 | +7.794820 | yes |
| S_received_MAE | 47 | 0.555816252 | +7.985435 | yes |
| S_received_MAE | 43 | 0.558367687 | +8.481135 | no |
| S_received_MAE | 46 | 0.562620599 | +9.307402 | no |
| S_received_raw_MAE_ld05 | 43 | 0.555007047 | +7.828221 | yes |
| S_received_raw_MAE_ld05 | 47 | 0.561888201 | +9.165109 | yes |
| S_received_raw_MAE_ld05 | 46 | 0.566230513 | +10.008745 | yes |
| S_received_raw_MAE_ld05 | 44 | 0.577400102 | +12.178802 | no |
| S_received_raw_MAE_ld05 | 45 | 0.582632490 | +13.195364 | no |

## All five, untrimmed: metadata-adjusted measured-size estimate directed matrix (%)

Negative favors the row; reverse entries are independently recomputed.

```text
                     O S_received_MAE S_received_raw_MAE_ld05
          O     +0.000     -6.664     -8.356
S_received_MAE     +7.140     +0.000     -1.665
S_received_raw_MAE_ld05     +9.118     +1.693     +0.000
```

### All five, untrimmed: original coded full-SI rANS directed matrix (%)

```text
                     O S_received_MAE S_received_raw_MAE_ld05
          O     +0.000     -6.556     -8.256
S_received_MAE     +7.017     +0.000     -1.668
S_received_raw_MAE_ld05     +8.999     +1.697     +0.000
```

### All five, untrimmed: native transport directed matrix (%)

Exact native transport is listed separately from the measured-size estimate.

```text
                     O S_received_MAE S_received_raw_MAE_ld05
          O     +0.000     -6.556     -8.256
S_received_MAE     +7.017     +0.000     -1.668
S_received_raw_MAE_ld05     +8.999     +1.697     +0.000
```

### All five, untrimmed: shared distortion spans

Pair gaps use the metadata-adjusted estimate over each pair's complete shared WMAPE support.

| Row | Column | Shared WMAPE dB | Shared raw WMAPE | Row vs column (%) | Column vs row (%) |
|---|---|---:|---:|---:|---:|
| O | S_received_MAE | -7.344558 to -5.240712 dB | 42.931108% to 54.697115% | -6.664004% | +7.139801% |
| O | S_received_raw_MAE_ld05 | -7.344558 to -5.355057 dB | 42.931108% to 53.981777% | -8.356432% | +9.118405% |
| S_received_MAE | S_received_raw_MAE_ld05 | -9.167141 to -5.355057 dB | 34.805104% to 53.981777% | -1.664830% | +1.693016% |

## Best three, selected independently: metadata-adjusted measured-size estimate directed matrix (%)

Negative favors the row; reverse entries are independently recomputed.

```text
                     O S_received_MAE S_received_raw_MAE_ld05
          O     +0.000     -7.690     -8.576
S_received_MAE     +8.330     +0.000     -0.773
S_received_raw_MAE_ld05     +9.380     +0.779     +0.000
```

### Best three, selected independently: original coded full-SI rANS directed matrix (%)

```text
                     O S_received_MAE S_received_raw_MAE_ld05
          O     +0.000     -7.587     -8.476
S_received_MAE     +8.210     +0.000     -0.775
S_received_raw_MAE_ld05     +9.261     +0.781     +0.000
```

### Best three, selected independently: native transport directed matrix (%)

Exact native transport is listed separately from the measured-size estimate.

```text
                     O S_received_MAE S_received_raw_MAE_ld05
          O     +0.000     -7.587     -8.476
S_received_MAE     +8.210     +0.000     -0.775
S_received_raw_MAE_ld05     +9.261     +0.781     +0.000
```

### Best three, selected independently: shared distortion spans

Pair gaps use the metadata-adjusted estimate over each pair's complete shared WMAPE support.

| Row | Column | Shared WMAPE dB | Shared raw WMAPE | Row vs column (%) | Column vs row (%) |
|---|---|---:|---:|---:|---:|
| O | S_received_MAE | -7.762201 to -5.268463 dB | 40.915694% to 54.522635% | -7.689792% | +8.330381% |
| O | S_received_raw_MAE_ld05 | -7.762201 to -5.238646 dB | 40.915694% to 54.710124% | -8.575628% | +9.380024% |
| S_received_MAE | S_received_raw_MAE_ld05 | -9.158252 to -5.268463 dB | 34.840743% to 54.522635% | -0.773074% | +0.779097% |

## Mean stage RD tables

### all five mean stage RD

Cumulative bits/float. Marginal is a final-stage scalar total; missing SI values remain —.

| Method | Stage | Marginal | Joint/pre-fit prior | Temporal prior | Full-SI prior | Native rANS | Temporal rANS | Coded full-SI rANS | Metadata-adjusted measured-size estimate | WMAPE dB (raw %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| O | 1 | — | 0.336600 | — | 0.315372 | 0.320513 | — | 0.320513 | 0.321221 | -3.429478 (67.379236%) |
| O | 2 | — | 0.459648 | — | 0.424482 | 0.429816 | — | 0.429816 | 0.430524 | -4.811072 (57.470689%) |
| O | 3 | 1.332573 | 0.672968 | — | 0.618361 | 0.624057 | — | 0.624057 | 0.624765 | -7.344558 (42.931108%) |
| S_received_MAE | 1 | — | 0.500782 | — | 0.499322 | 0.508785 | — | 0.508785 | 0.510214 | -5.240712 (54.697115%) |
| S_received_MAE | 2 | — | 0.580063 | — | 0.577304 | 0.586953 | — | 0.586953 | 0.588382 | -6.351316 (48.132032%) |
| S_received_MAE | 3 | 1.979096 | 0.763593 | — | 0.759565 | 0.769666 | — | 0.769666 | 0.771094 | -9.167141 (34.805104%) |
| S_received_raw_MAE_ld05 | 1 | — | 0.519834 | — | 0.518348 | 0.528007 | — | 0.528007 | 0.529436 | -5.355057 (53.981777%) |
| S_received_raw_MAE_ld05 | 2 | — | 0.599089 | — | 0.596341 | 0.606172 | — | 0.606172 | 0.607601 | -6.458331 (47.542655%) |
| S_received_raw_MAE_ld05 | 3 | 1.975490 | 0.782681 | — | 0.778594 | 0.788910 | — | 0.788910 | 0.790339 | -9.324582 (34.179907%) |

### best three mean stage RD

Cumulative bits/float. Marginal is a final-stage scalar total; missing SI values remain —.

| Method | Stage | Marginal | Joint/pre-fit prior | Temporal prior | Full-SI prior | Native rANS | Temporal rANS | Coded full-SI rANS | Metadata-adjusted measured-size estimate | WMAPE dB (raw %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| O | 1 | — | 0.292310 | — | 0.285901 | 0.290949 | — | 0.290949 | 0.291657 | -3.255679 (68.741036%) |
| O | 2 | — | 0.413419 | — | 0.393929 | 0.399170 | — | 0.399170 | 0.399878 | -4.618776 (58.757216%) |
| O | 3 | 1.481469 | 0.677713 | — | 0.642499 | 0.648230 | — | 0.648230 | 0.648938 | -7.762201 (40.915694%) |
| S_received_MAE | 1 | — | 0.499528 | — | 0.498035 | 0.507502 | — | 0.507502 | 0.508931 | -5.268463 (54.522635%) |
| S_received_MAE | 2 | — | 0.578717 | — | 0.576008 | 0.585645 | — | 0.585645 | 0.587074 | -6.353747 (48.118562%) |
| S_received_MAE | 3 | 1.981960 | 0.762288 | — | 0.758244 | 0.768307 | — | 0.768307 | 0.769736 | -9.158252 (34.840743%) |
| S_received_raw_MAE_ld05 | 1 | — | 0.503585 | — | 0.502091 | 0.511538 | — | 0.511538 | 0.512967 | -5.238646 (54.710124%) |
| S_received_raw_MAE_ld05 | 2 | — | 0.582885 | — | 0.580107 | 0.589716 | — | 0.589716 | 0.591144 | -6.328976 (48.255987%) |
| S_received_raw_MAE_ld05 | 3 | 1.996236 | 0.766507 | — | 0.762384 | 0.772458 | — | 0.772458 | 0.773887 | -9.167425 (34.803965%) |


## Sample diagnostics and measured-size metadata (FYI)

Sample WMAPE is diagnostic; the whole-vector metadata-adjusted estimate is primary. Sample rANS rates include their encoded header and lane flush; the overhead field below is diagnostic and is not charged again. Metadata sizes are standalone compressed-size proxies.

| Cohort | Method | Coverage | Sample WMAPE | Sample prior b/float | Sample rANS b/float | Overhead b/float (diagnostic) | Sample metadata | Samples |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| all_five | O | — | — | — | — | — | — | — |
| all_five | S_received_MAE | 5/5 | 33.628755% | 0.257180769 | 0.261624688 | 0.005881784 | 0.000960922 MiB | 3600000 |
| all_five | S_received_raw_MAE_ld05 | 5/5 | 31.673634% | 0.276185233 | 0.280834461 | 0.005881784 | 0.000960922 MiB | 3600000 |
| best_three | O | — | — | — | — | — | — | — |
| best_three | S_received_MAE | 3/5 | 33.772364% | 0.255901080 | 0.260307863 | 0.005881784 | 0.000960986 MiB | 3600000 |
| best_three | S_received_raw_MAE_ld05 | 3/5 | 33.401427% | 0.259933039 | 0.264400762 | 0.005881784 | 0.000960668 MiB | 3600000 |

Across all five seeds, λ=.5 lowers mean sample WMAPE (31.674% vs 33.629%) but raises mean sample rANS (0.280834 vs 0.261625 b/float); this is not a consistent sample-rate benefit. The primary full-vector estimate is 1.693% worse than normalized-MAE on the same five-seed cohort.

### Mean acquisition-stage sample diagnostics

| Cohort | Method | Acquisition stage | Sample WMAPE | Marginal entropy b/float | Joint prior b/float |
|---|---|---:|---:|---:|---:|
| all_five | S_received_MAE | 1 | 70.006473% | 0.622599 | 0.118030967 |
| all_five | S_received_MAE | 2 | 58.673882% | 0.653867 | 0.039857265 |
| all_five | S_received_MAE | 3 | 36.399449% | 0.508800 | 0.088746223 |
| all_five | S_received_MAE | 4 | 33.628755% | 0.603727 | 0.010546314 |
| all_five | S_received_raw_MAE_ld05 | 1 | 70.006473% | 0.622599 | 0.118030967 |
| all_five | S_received_raw_MAE_ld05 | 2 | 58.673882% | 0.653867 | 0.039857265 |
| all_five | S_received_raw_MAE_ld05 | 3 | 36.399449% | 0.508800 | 0.088746223 |
| all_five | S_received_raw_MAE_ld05 | 4 | 31.673634% | 0.592527 | 0.029550778 |
| best_three | S_received_MAE | 1 | 70.009916% | 0.622692 | 0.118035128 |
| best_three | S_received_MAE | 2 | 58.687815% | 0.653759 | 0.039870940 |
| best_three | S_received_MAE | 3 | 36.408430% | 0.509106 | 0.088735342 |
| best_three | S_received_MAE | 4 | 33.772364% | 0.612622 | 0.009259671 |
| best_three | S_received_raw_MAE_ld05 | 1 | 70.020901% | 0.622445 | 0.118024138 |
| best_three | S_received_raw_MAE_ld05 | 2 | 58.682894% | 0.653860 | 0.039824205 |
| best_three | S_received_raw_MAE_ld05 | 3 | 36.407658% | 0.508525 | 0.088741491 |
| best_three | S_received_raw_MAE_ld05 | 4 | 33.401427% | 0.656962 | 0.013343205 |

### Metadata-size estimate by cohort

Base plus sample metadata for S; O is charged base metadata only. The estimates use the same per-record model-size denominator.

| Cohort | Method | Base metadata | Sample metadata | Added bits/float estimate |
|---|---|---:|---:|---:|
| all_five | O | 0.000943756 MiB | 0.000000000 MiB | 0.000708018 |
| all_five | S_received_MAE | 0.000943184 MiB | 0.000960922 MiB | 0.001428484 |
| all_five | S_received_raw_MAE_ld05 | 0.000943375 MiB | 0.000960922 MiB | 0.001428627 |
| best_three | O | 0.000943820 MiB | 0.000000000 MiB | 0.000708065 |
| best_three | S_received_MAE | 0.000943184 MiB | 0.000960986 MiB | 0.001428532 |
| best_three | S_received_raw_MAE_ld05 | 0.000943502 MiB | 0.000960668 MiB | 0.001428532 |

## Per-seed paired metadata-adjusted measured-size estimate gaps

These are diagnostics. The aggregate result comes from raw-averaged curves, not mean gap percentages.

| Seed | Normalized-MAE vs O (%) | Raw-MAE λ=.5 vs O (%) | Raw-MAE λ=.5 vs normalized-MAE (%) |
|---:|---:|---:|---:|
| 43 | +9.061901 | +8.593590 | -0.419335 |
| 44 | +3.448605 | +7.537944 | +3.279658 |
| 45 | +4.902487 | +9.855051 | +3.966051 |
| 46 | +11.018389 | +11.706988 | +0.683482 |
| 47 | +8.271343 | +9.379754 | +0.831457 |

## Provenance and diagnostics

The 0.5 acquisition weight provenance is checked against every completion: multiplier 0.5, effective `reconst_ld` equal to half the base, and unchanged final-S base `reconst_ld`. Sample indices match the normalized-MAE control for every seed; target, SI, fit source, and frozen full-target encoder match. Full acquired symbols can differ because the refiner fit changes, and their entire cost remains included.

Base encoder hash: `59d6de00512cfee710f160c4bcadbd172dc9770d033cca9195e52366e2b94a31`.
Target hash: `7adfd1c464234afbe8299f27ec32685a363fd7bd4ac073dc71a0c594531af3b3`. SI hash: `88df865ca05dc259a1888dfc3f21429eac1b4d693003d70b58d452af9db24053`.

Acquisition raw-MAE λ=1 was 5.374% worse than λ=0.5 on the single paired seed 43 under the metadata-adjusted measured-size estimate; the separate final-S raw-MAE pilot on normalized-MAE acquisition was 1.561% worse than its normalized-MAE final-MSE control over seeds 43–45. These earlier negative results remain context and are not mixed into the five-seed confirmation matrix.
