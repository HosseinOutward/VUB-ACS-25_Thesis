# Seed-43 acquisition raw-MAE reconstruction-weight probe

This is a fixed, single-seed matched comparison; no seeds are trimmed. The causal coefficient comparison is the same raw-domain acquisition-MAE path with `reconst_ld` multipliers 1.0, 0.5, and 0.75. The normalized-MAE practical S and O curves provide end-to-end context. O is read-only. Every method uses the same retained target/SI and baseline encoder; all sample methods use the same coordinates and frozen full-target encoder. The primary is a metadata-adjusted measured-size estimate: the coded full-SI rANS rate plus independently measured gzip/pickle sizes for decoder metadata, charged once at stage one as `8 * 2^20 * (meta_data_size + sample_metadata_size) / model_size` bits/float. O uses base metadata only; S also includes sample metadata. These compressed-size measurements are proxies, not exact additive fragments of nested payload serialization. Sample rANS bytes already include header and lane flush; diagnostic overhead is not added again. Full-payload `final_bytes` is distinct and is not substituted for this estimate. Original coded full-SI rates and exact native transport remain separate. Negative matrix entries favor the row. No symbol errors or nonmonotone curves occur.

For the multiplier runs, only the local acquisition refiner's `reconst_ld` was scaled. Raw-MAE acquisition distortion, baseline-derived scales/denominator, sample packet format, received-prefix final fit, and final-fit/base `reconst_ld` stayed fixed. Provenance records the requested multiplier, base value, and effective acquisition value. The normalized-MAE comparator changes the acquisition loss as a separate end-to-end reference.

Seed-43 result: λ=0.5 is 0.419% better than normalized-MAE and 5.374% better than raw-MAE λ=1 on the metadata-adjusted measured-size full-SI estimate; λ=0.75 is 1.939% worse than normalized-MAE and 3.137% better than raw-MAE λ=1 on that estimate. These are single-seed probe results, pending the preauthorized fresh seeds 44–47 confirmation. The prior untrimmed seed-43–45 final-S raw-MAE objective pilot was 1.561% worse than its matched normalized-MAE final-MSE control.

## Metadata-adjusted measured-size full-SI estimate: directed matrix (%)

```text
                     O S_norm_MAE S_raw_MAE_ld1 S_raw_MAE_ld05 S_raw_MAE_ld075
          O     +0.000     -8.309    -12.776     -7.914    -10.074
 S_norm_MAE     +9.062     +0.000     -4.975     +0.421     -1.902
S_raw_MAE_ld1    +14.647     +5.236     +0.000     +5.679     +3.238
S_raw_MAE_ld05     +8.594     -0.419     -5.374     +0.000     -2.317
S_raw_MAE_ld075    +11.203     +1.939     -3.137     +2.372     +0.000
```

## Original coded full-SI rANS directed matrix (%)
This is the measured coded rANS symbol rate before the metadata-size estimate.
```text
                     O S_norm_MAE S_raw_MAE_ld1 S_raw_MAE_ld05 S_raw_MAE_ld075
          O     +0.000     -8.212    -12.694     -7.815     -9.983
 S_norm_MAE     +8.947     +0.000     -4.985     +0.422     -1.906
S_raw_MAE_ld1    +14.540     +5.247     +0.000     +5.691     +3.245
S_raw_MAE_ld05     +8.477     -0.420     -5.385     +0.000     -2.322
S_raw_MAE_ld075    +11.090     +1.943     -3.143     +2.377     +0.000
```

## Native transport directed matrix (%)

This is the exact measured native symbol transport, kept separate from the metadata-adjusted estimate. In this cohort, it equals the unadjusted full-SI rANS symbols.

```text
                     O S_norm_MAE S_raw_MAE_ld1 S_raw_MAE_ld05 S_raw_MAE_ld075
          O     +0.000     -8.212    -12.694     -7.815     -9.983
 S_norm_MAE     +8.947     +0.000     -4.985     +0.422     -1.906
S_raw_MAE_ld1    +14.540     +5.247     +0.000     +5.691     +3.245
S_raw_MAE_ld05     +8.477     -0.420     -5.385     +0.000     -2.322
S_raw_MAE_ld075    +11.090     +1.943     -3.143     +2.377     +0.000
```

## Pairwise shared distortion spans and directed gaps

Gaps use the metadata-adjusted measured-size full-SI estimate. The shared WMAPE range is the interval both curves cover; each direction is independently recomputed with its own denominator.

| Row | Column | Shared WMAPE dB | Shared raw WMAPE | Row vs column (%) | Column vs row (%) |
|---|---|---:|---:|---:|---:|
| O | S_norm_MAE | -8.520415 to -5.225069 dB | 37.495509% to 54.795710% | -8.308952% | +9.061901% |
| O | S_raw_MAE_ld1 | -8.520415 to -5.376760 dB | 37.495509% to 53.847063% | -12.776008% | +14.647355% |
| O | S_raw_MAE_ld05 | -8.520415 to -5.212659 dB | 37.495509% to 54.874052% | -7.913534% | +8.593590% |
| O | S_raw_MAE_ld075 | -8.520415 to -5.262886 dB | 37.495509% to 54.557653% | -10.074242% | +11.202843% |
| S_norm_MAE | S_raw_MAE_ld1 | -9.205960 to -5.376760 dB | 34.649901% to 53.847063% | -4.975213% | +5.235700% |
| S_norm_MAE | S_raw_MAE_ld05 | -9.151193 to -5.225069 dB | 34.869067% to 54.795710% | +0.421101% | -0.419335% |
| S_norm_MAE | S_raw_MAE_ld075 | -9.205960 to -5.262886 dB | 34.649901% to 54.557653% | -1.901658% | +1.938522% |
| S_raw_MAE_ld1 | S_raw_MAE_ld05 | -9.151193 to -5.376760 dB | 34.869067% to 53.847063% | +5.678795% | -5.373637% |
| S_raw_MAE_ld1 | S_raw_MAE_ld075 | -9.261874 to -5.376760 dB | 34.427564% to 53.847063% | +3.238078% | -3.136515% |
| S_raw_MAE_ld05 | S_raw_MAE_ld075 | -9.151193 to -5.262886 dB | 34.869067% to 54.557653% | -2.316836% | +2.371787% |

## Full-vector staged RD points

Rates are cumulative bits/float through each stage. Full-SI estimate includes the metadata-size proxy at stage one; coded full-SI and native transport remain unadjusted. Scalar marginal rate is shown at the final stage only.

| Method | Stage | Marginal | Joint/pre-fit prior | Temporal prior | Full-SI prior | Native rANS | Temporal rANS | Coded full-SI rANS | Metadata-adjusted estimate | WMAPE dB (raw %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| O | 1 | — | 0.251859 | — | 0.243858 | 0.248873 | — | 0.248873 | 0.249581 | -2.856652 (71.972638%) |
| O | 2 | — | 0.436843 | — | 0.414024 | 0.419259 | — | 0.419259 | 0.419967 | -5.070811 (55.777553%) |
| O | 3 | 1.519806 | 0.733659 | — | 0.700296 | 0.706208 | — | 0.706208 | 0.706916 | -8.520415 (37.495509%) |
| S_norm_MAE | 1 | — | 0.502664 | — | 0.501256 | 0.510694 | — | 0.510694 | 0.512122 | -5.225069 (54.795710%) |
| S_norm_MAE | 2 | — | 0.582264 | — | 0.579282 | 0.588958 | — | 0.588958 | 0.590386 | -6.382810 (47.957829%) |
| S_norm_MAE | 3 | 1.974444 | 0.765804 | — | 0.761520 | 0.771625 | — | 0.771625 | 0.773053 | -9.205960 (34.649901%) |
| S_raw_MAE_ld1 | 1 | — | 0.544076 | — | 0.542668 | 0.552211 | — | 0.552211 | 0.553640 | -5.376760 (53.847063%) |
| S_raw_MAE_ld1 | 2 | — | 0.623676 | — | 0.620695 | 0.630475 | — | 0.630475 | 0.631904 | -6.480704 (47.420355%) |
| S_raw_MAE_ld1 | 3 | 1.897131 | 0.807216 | — | 0.802933 | 0.813141 | — | 0.813141 | 0.814571 | -9.331705 (34.151892%) |
| S_raw_MAE_ld05 | 1 | — | 0.496882 | — | 0.495474 | 0.505148 | — | 0.505148 | 0.506577 | -5.212659 (54.874052%) |
| S_raw_MAE_ld05 | 2 | — | 0.576482 | — | 0.573501 | 0.583412 | — | 0.583412 | 0.584841 | -6.338241 (48.204543%) |
| S_raw_MAE_ld05 | 3 | 1.973142 | 0.760022 | — | 0.755739 | 0.766079 | — | 0.766079 | 0.767508 | -9.151193 (34.869067%) |
| S_raw_MAE_ld075 | 1 | — | 0.517253 | — | 0.515844 | 0.525622 | — | 0.525622 | 0.527050 | -5.262886 (54.557653%) |
| S_raw_MAE_ld075 | 2 | — | 0.596852 | — | 0.593871 | 0.603886 | — | 0.603886 | 0.605314 | -6.406701 (47.826097%) |
| S_raw_MAE_ld075 | 3 | 1.975052 | 0.780393 | — | 0.776109 | 0.786552 | — | 0.786552 | 0.787980 | -9.261874 (34.427564%) |

### Independently measured metadata-size proxies

Base decoder metadata is measured for O and S. Sample-coordinate/normalization metadata is measured only for S. These standalone gzip/pickle compressed-size measurements are proxies, not exact additive wire fragments. Their b/float estimate uses `record.model_size`; neither nested full-payload `final_bytes` nor an alternative wrapper serialization is substituted.

| Method | Base metadata | Sample metadata | Added estimate b/float | Coded full-SI stage one | Metadata-adjusted estimate stage one |
|---|---:|---:|---:|---:|---:|
| O | 0.000943184 MiB | 0.000000000 MiB | 0.000707588 | 0.248872929 | 0.249580518 |
| S_norm_MAE | 0.000943184 MiB | 0.000960350 MiB | 0.001428055 | 0.510694225 | 0.512122280 |
| S_raw_MAE_ld1 | 0.000944138 MiB | 0.000961304 MiB | 0.001429486 | 0.552210847 | 0.553640333 |
| S_raw_MAE_ld05 | 0.000944138 MiB | 0.000961304 MiB | 0.001429486 | 0.505147992 | 0.506577478 |
| S_raw_MAE_ld075 | 0.000943184 MiB | 0.000960350 MiB | 0.001428055 | 0.525621550 | 0.527049605 |

## Sample cost and reconstruction diagnostics (FYI)

Sample WMAPE is a diagnostic only; the primary objective is the whole-vector curve above.

| Method | Samples | Final sample WMAPE | Sample prior rate | Sample rANS | rANS overhead | Base metadata MiB | Sample metadata MiB | Total metadata b/float | Coordinate seed | Index hash |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| S_norm_MAE | 3600000 | 33.469236% | 0.259031978 | 0.263488314 | 0.005881784 | 0.000943184 MiB | 0.000960350 MiB | 0.001428055 | 494155588 | `d286c98d8509b7fa495425fe6effa596b8d6dbdfecfa55a83110aff7f2e7ce15` |
| S_raw_MAE_ld1 | 3600000 | 31.013696% | 0.300444461 | 0.305004936 | 0.005881784 | 0.000944138 MiB | 0.000961304 MiB | 0.001429486 | 494155588 | `d286c98d8509b7fa495425fe6effa596b8d6dbdfecfa55a83110aff7f2e7ce15` |
| S_raw_MAE_ld05 | 3600000 | 34.016882% | 0.253250374 | 0.257942080 | 0.005881784 | 0.000944138 MiB | 0.000961304 MiB | 0.001429486 | 494155588 | `d286c98d8509b7fa495425fe6effa596b8d6dbdfecfa55a83110aff7f2e7ce15` |
| S_raw_MAE_ld075 | 3600000 | 32.618805% | 0.273620876 | 0.278415639 | 0.005881784 | 0.000943184 MiB | 0.000960350 MiB | 0.001428055 | 494155588 | `d286c98d8509b7fa495425fe6effa596b8d6dbdfecfa55a83110aff7f2e7ce15` |

### Acquisition-stage sample values

| Method | Acquired stage | Sample WMAPE | Marginal entropy b/float | Joint prior b/float |
|---|---:|---:|---:|---:|
| S_norm_MAE | 1 | 69.988573% | 0.621842 | 0.117934868 |
| S_norm_MAE | 2 | 58.642777% | 0.653658 | 0.039764114 |
| S_norm_MAE | 3 | 36.395144% | 0.508331 | 0.088739216 |
| S_norm_MAE | 4 | 33.469236% | 0.589278 | 0.012593780 |
| S_raw_MAE_ld1 | 1 | 69.988573% | 0.621842 | 0.117934868 |
| S_raw_MAE_ld1 | 2 | 58.642777% | 0.653658 | 0.039764114 |
| S_raw_MAE_ld1 | 3 | 36.395144% | 0.508331 | 0.088739216 |
| S_raw_MAE_ld1 | 4 | 31.013696% | 0.349141 | 0.054006264 |
| S_raw_MAE_ld05 | 1 | 69.988573% | 0.621842 | 0.117934868 |
| S_raw_MAE_ld05 | 2 | 58.642777% | 0.653658 | 0.039764114 |
| S_raw_MAE_ld05 | 3 | 36.395144% | 0.508331 | 0.088739216 |
| S_raw_MAE_ld05 | 4 | 34.016882% | 0.585232 | 0.006812176 |
| S_raw_MAE_ld075 | 1 | 69.988573% | 0.621842 | 0.117934868 |
| S_raw_MAE_ld075 | 2 | 58.642777% | 0.653658 | 0.039764114 |
| S_raw_MAE_ld075 | 3 | 36.395144% | 0.508331 | 0.088739216 |
| S_raw_MAE_ld075 | 4 | 32.618805% | 0.591166 | 0.027182678 |

## Acquisition weight provenance

| Method | Acquisition multiplier | Base `reconst_ld` | Effective acquisition `reconst_ld` | Final sample-fit `reconst_ld` | Acquisition state hash |
|---|---:|---:|---:|---:|---|
| S_norm_MAE | 1.00 | — | — | — | `a0655ebd5213f91ef7c3cdcab224589dafeea061178813e2992613313f6b42b4` |
| S_raw_MAE_ld1 | 1.00 | — | — | — | `5d0bb5d672bb30d597b772779eb7b0cdfa24d4e698178815b8695b7fd0021ffc` |
| S_raw_MAE_ld05 | 0.50 | 72.31601255189986 | 36.15800627594993 | 72.31601255189986 | `d4e08b5b968dd060665217ce8960a24c1493f8424d09e05209aa521754f3373a` |
| S_raw_MAE_ld075 | 0.75 | 72.31601255189986 | 54.237009413924895 | 72.31601255189986 | `c14a63ea881be0f7ef60453f1c70e8d0638e70c6ae9703abc948ae63ab5200ef` |

The 0.5 and 0.75 fits are independent fresh seed-43 acquisition/final fits. Neither uses a cached fit.
