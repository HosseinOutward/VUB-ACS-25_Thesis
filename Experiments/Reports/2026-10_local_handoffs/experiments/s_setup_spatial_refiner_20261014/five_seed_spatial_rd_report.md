# Five-seed spatial S setup audit

The radius-1 3×3 spatial blend is fitted on received sample labels only, excludes each center label, and modifies only unsampled ordinary coefficients with at least one received neighbor. All sample coordinates, symbols, prior rates, sample cost, and ordinary rANS rates are held fixed. Each seed passed exact sample packet and ordinary symbol-digest checks before raw-target scoring.

Seeds 43–47. Ranking span for independent best-three selection: [-6.143485, -5.394862] WMAPE dB, common to all individual O/S curves. Each method selects its three lowest mean full-SI rANS rates over this span; all-five means are untrimmed. Cumulative stage rates and raw WMAPE are averaged before dB conversion and RD comparison.

## Per-seed stages

| Seed | Stage | O WMAPE % | S original % | S spatial % | Gain (points) | Full-SI rANS b/float | Modified ordinary coordinates | Digest |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 43 | 1 | 71.972638 | 54.795710 | 54.185051 | +0.610672 | 0.771624776 | 4,637,496 | `header=b9093c3f38bcb898 regenerated=b9093c3f38bcb898` |
| 43 | 2 | 55.777553 | 47.957829 | 47.658722 | +0.299114 | 0.771624776 | 4,637,496 | `header=b9093c3f38bcb898 regenerated=b9093c3f38bcb898` |
| 43 | 3 | 37.495509 | 34.649901 | 34.649895 | +0.000000 | 0.771624776 | 0 | `header=b9093c3f38bcb898 regenerated=b9093c3f38bcb898` |
| 44 | 1 | 66.059390 | 54.781695 | 54.148926 | +0.632767 | 0.765964069 | 4,637,368 | `header=b9797d880143b9b0 regenerated=b9797d880143b9b0` |
| 44 | 2 | 53.533273 | 48.225852 | 47.813889 | +0.411964 | 0.765964069 | 4,637,368 | `header=b9797d880143b9b0 regenerated=b9797d880143b9b0` |
| 44 | 3 | 44.503628 | 34.809362 | 34.809315 | +0.000053 | 0.765964069 | 316,686 | `header=b9797d880143b9b0 regenerated=b9797d880143b9b0` |
| 45 | 1 | 64.613683 | 54.073579 | 53.734959 | +0.338619 | 0.772776664 | 5,903,579 | `header=a38cc02c2af7ab5c regenerated=a38cc02c2af7ab5c` |
| 45 | 2 | 57.548522 | 47.759777 | 47.558807 | +0.200974 | 0.772776664 | 4,635,750 | `header=a38cc02c2af7ab5c regenerated=a38cc02c2af7ab5c` |
| 45 | 3 | 47.404830 | 34.714194 | 34.714191 | +0.000000 | 0.772776664 | 0 | `header=a38cc02c2af7ab5c regenerated=a38cc02c2af7ab5c` |
| 46 | 1 | 68.280693 | 55.121961 | 54.257435 | +0.864529 | 0.771782177 | 4,636,867 | `header=4b099da1104bea52 regenerated=4b099da1104bea52` |
| 46 | 2 | 57.653061 | 48.346643 | 47.852531 | +0.494118 | 0.771782177 | 4,636,867 | `header=4b099da1104bea52 regenerated=4b099da1104bea52` |
| 46 | 3 | 35.953980 | 34.853392 | 34.789200 | +0.064201 | 0.771782177 | 5,905,292 | `header=4b099da1104bea52 regenerated=4b099da1104bea52` |
| 47 | 1 | 65.969777 | 54.712632 | 54.363655 | +0.348980 | 0.766181568 | 4,637,825 | `header=fea43716eaaa5b2d regenerated=fea43716eaaa5b2d` |
| 47 | 2 | 62.841034 | 48.370058 | 48.086514 | +0.283550 | 0.766181568 | 4,637,825 | `header=fea43716eaaa5b2d regenerated=fea43716eaaa5b2d` |
| 47 | 3 | 49.297595 | 34.998672 | 34.998356 | +0.000324 | 0.766181568 | 2,537,611 | `header=fea43716eaaa5b2d regenerated=fea43716eaaa5b2d` |

## Mean stage RD

Rates are cumulative bits per full-vector float; all stage rates remain unchanged under blending.

### All Five

| Method | Stage | Full-SI rANS b/float | WMAPE dB (raw %) |
|---|---:|---:|---:|
| O | 1 | 0.320512640 | -3.429478 (67.379236%) |
| O | 2 | 0.429815800 | -4.811072 (57.470689%) |
| O | 3 | 0.624056753 | -7.344558 (42.931108%) |
| S_original | 1 | 0.508785382 | -5.240712 (54.697115%) |
| S_original | 2 | 0.586953222 | -6.351316 (48.132032%) |
| S_original | 3 | 0.769665851 | -9.167141 (34.805104%) |
| S_spatial | 1 | 0.508785382 | -5.329955 (54.138005%) |
| S_spatial | 2 | 0.586953222 | -6.412516 (47.794093%) |
| S_spatial | 3 | 0.769665851 | -9.170364 (34.792191%) |

Full directed equal-distortion full-SI rANS rate changes (%), row versus column; negative favors the row. Reverse entries are recomputed.

```text
                     O S_original  S_spatial
          O     +0.000     -6.556     -5.758
 S_original     +7.017     +0.000     +0.467
  S_spatial     +6.109     -0.464     +0.000
```

Native transport matrix (these S/O cases use full-SI rANS):

```text
                     O S_original  S_spatial
          O     +0.000     -6.556     -5.758
 S_original     +7.017     +0.000     +0.467
  S_spatial     +6.109     -0.464     +0.000
```

### Best Three

| Method | Stage | Full-SI rANS b/float | WMAPE dB (raw %) |
|---|---:|---:|---:|
| O | 1 | 0.290948563 | -3.255679 (68.741036%) |
| O | 2 | 0.399169758 | -4.618776 (58.757216%) |
| O | 3 | 0.648230376 | -7.762201 (40.915694%) |
| S_original | 1 | 0.507502327 | -5.268463 (54.522635%) |
| S_original | 2 | 0.585645173 | -6.353747 (48.118562%) |
| S_original | 3 | 0.768307433 | -9.158252 (34.840743%) |
| S_spatial | 1 | 0.507502327 | -5.338863 (54.082513%) |
| S_spatial | 2 | 0.585645173 | -6.407856 (47.819736%) |
| S_spatial | 3 | 0.768307433 | -9.158282 (34.840621%) |

Full directed equal-distortion full-SI rANS rate changes (%), row versus column; negative favors the row. Reverse entries are recomputed.

```text
                     O S_original  S_spatial
          O     +0.000     -7.587     -6.961
 S_original     +8.210     +0.000     +0.394
  S_spatial     +7.482     -0.392     +0.000
```

Native transport matrix (these S/O cases use full-SI rANS):

```text
                     O S_original  S_spatial
          O     +0.000     -7.587     -6.961
 S_original     +8.210     +0.000     +0.394
  S_spatial     +7.482     -0.392     +0.000
```

## Stage-gain variability

Per-seed WMAPE gain is original minus spatial (positive means lower distortion after blending). Mean and population standard deviation are in percentage points.

| Stage | Mean gain (pp) | Population SD (pp) | Min | Max |
|---:|---:|---:|---:|---:|
| 1 | 0.559113 | 0.197046 | 0.338619 | 0.864529 |
| 2 | 0.337944 | 0.103050 | 0.200974 | 0.494118 |
| 3 | 0.012916 | 0.025643 | 0.000000 | 0.064201 |
## Seed selection

| Method | Ranked seeds, best first | Retained best three |
|---|---|---|
| O | 43, 46, 47, 45, 44 | 43, 46, 47 |
| S_original | 45, 44, 47, 43, 46 | 45, 44, 47 |
| S_spatial | 44, 45, 47, 43, 46 | 44, 45, 47 |

## Paired per-seed full-SI gaps

Negative favors the row; each direction is recomputed over its own shared distortion interval, so reverse percentages need not be exact negatives.

| Seed | S original vs O (%) | S spatial vs O (%) | S spatial vs S original (%) | S original vs S spatial (%) |
|---:|---:|---:|---:|---:|
| 43 | +8.946581 | +8.179589 | -0.421957 | +0.423745 |
| 44 | +3.322155 | +2.375167 | -0.540233 | +0.543168 |
| 45 | +4.772477 | +4.117840 | -0.277259 | +0.278030 |
| 46 | +10.906053 | +9.904101 | -0.715903 | +0.721065 |
| 47 | +8.138420 | +7.285117 | -0.355792 | +0.357062 |

## Metadata-size adjusted estimate

This separate proxy adds `8 * 2^20 * (meta_data_size + sample_metadata_size) / model_size` once to stage 1. It estimates standalone compressed metadata size and is not an exact additive wire-fragment measurement. Spatial S reuses the original S metadata cost.

### All Five

| Method | Stage | Full-SI plus metadata proxy (b/float) | WMAPE dB (raw %) |
|---|---:|---:|---:|
| O | 1 | 0.321220658 | -3.429478 (67.379236%) |
| O | 2 | 0.430523818 | -4.811072 (57.470689%) |
| O | 3 | 0.624764771 | -7.344558 (42.931108%) |
| S_original | 1 | 0.510213867 | -5.240712 (54.697115%) |
| S_original | 2 | 0.588381706 | -6.351316 (48.132032%) |
| S_original | 3 | 0.771094335 | -9.167141 (34.805104%) |
| S_spatial | 1 | 0.510213867 | -5.329955 (54.138005%) |
| S_spatial | 2 | 0.588381706 | -6.412516 (47.794093%) |
| S_spatial | 3 | 0.771094335 | -9.170364 (34.792191%) |

Full directed equal-distortion rate changes (%), row versus column; negative favors the row.

```text
                     O S_original  S_spatial
          O     +0.000     -6.664     -5.867
 S_original     +7.140     +0.000     +0.466
  S_spatial     +6.233     -0.463     +0.000
```

Native transport matrix with the same metadata proxy:

```text
                     O S_original  S_spatial
          O     +0.000     -6.664     -5.867
 S_original     +7.140     +0.000     +0.466
  S_spatial     +6.233     -0.463     +0.000
```

S_original versus O: +7.139801%; S_spatial versus O: +6.233052%.

### Best Three

| Method | Stage | Full-SI plus metadata proxy (b/float) | WMAPE dB (raw %) |
|---|---:|---:|---:|
| O | 1 | 0.291656628 | -3.255679 (68.741036%) |
| O | 2 | 0.399877824 | -4.618776 (58.757216%) |
| O | 3 | 0.648938442 | -7.762201 (40.915694%) |
| S_original | 1 | 0.508930859 | -5.268463 (54.522635%) |
| S_original | 2 | 0.587073705 | -6.353747 (48.118562%) |
| S_original | 3 | 0.769735965 | -9.158252 (34.840743%) |
| S_spatial | 1 | 0.508930859 | -5.338863 (54.082513%) |
| S_spatial | 2 | 0.587073705 | -6.407856 (47.819736%) |
| S_spatial | 3 | 0.769735965 | -9.158282 (34.840621%) |

Full directed equal-distortion rate changes (%), row versus column; negative favors the row.

```text
                     O S_original  S_spatial
          O     +0.000     -7.690     -7.065
 S_original     +8.330     +0.000     +0.393
  S_spatial     +7.603     -0.391     +0.000
```

Native transport matrix with the same metadata proxy:

```text
                     O S_original  S_spatial
          O     +0.000     -7.690     -7.065
 S_original     +8.330     +0.000     +0.393
  S_spatial     +7.603     -0.391     +0.000
```

S_original versus O: +8.330381%; S_spatial versus O: +7.602568%.

Metadata proxy added by method and seed (b/float):

| Seed | O | S original | S spatial |
|---:|---:|---:|---:|
| 43 | 0.000707588 | 0.001428055 | 0.001428055 |
| 44 | 0.000708304 | 0.001428055 | 0.001428055 |
| 45 | 0.000707588 | 0.001428770 | 0.001428770 |
| 46 | 0.000708304 | 0.001428770 | 0.001428770 |
| 47 | 0.000708304 | 0.001428770 | 0.001428770 |

For these single-client cases, native transport is the same full-SI rANS stream; the two matrices should match within numerical precision.


## Sample and beta provenance

| Seed | Sample indices hash | Sample bins hash | Beta artifact hash | Ordinary digest hash |
|---:|---|---|---|---|
| 43 | `d286c98d8509b7fa495425fe6effa596b8d6dbdfecfa55a83110aff7f2e7ce15` | `3d8b2a9986a777365f30c92748a6f8e2ba28d07b0da92c8baa6b86f368be7818` | `de1d2c51aae9cf1ffa6e33beb6af3fc3b455fc1b81dffecd410bfe1ecc8c055e` | `header=b9093c3f38bcb898 regenerated=b9093c3f38bcb898` |
| 44 | `29dabb2c9ff0663551dedd23b1b6531a6ce363af9637d8f0a1197e87f80fe616` | `7f200e597b2717ab94ff3dbeb4f83b772fa54cbd105d73a7325ac00173591ed4` | `3486ff829e4771afa21badf79beb28c8c828d88a583f55d43caefa9f16347c89` | `header=b9797d880143b9b0 regenerated=b9797d880143b9b0` |
| 45 | `625c9c1b3e12764802da24f9392d00535f62f47b8800af58be350bf0b782d739` | `58653e041392f872085527cb1d1bf7606cf21aac2f04d284207598e7dcde00c1` | `286b50c30339ba56089229cf24a625c12221fb3fde212b055f9d4ac096340ba4` | `header=a38cc02c2af7ab5c regenerated=a38cc02c2af7ab5c` |
| 46 | `34c181518b48f050970ec81c0e8b90e17321a3fad0f1533a2972f8ae4c9d3fc4` | `d179ba04bf4014e74030ac17b68e44fc58d286b6989b08a4be283ec0d5fe6c17` | `738dcc1ec293406c7955500df72af08df22be19ec53b1366e704231043093b62` | `header=4b099da1104bea52 regenerated=4b099da1104bea52` |
| 47 | `d28ff4309e3e28fdd46e5768dda95d43f951280b23569defeb0614fe67ee7a94` | `71e4eba723ca8c259bf080ff7f56f23c99446f83aed9c37a2217973176be7f1c` | `d5b45920b78f549640f2087c48f9e138f65c2a596f938060e48a3e4fc6ee963b` | `header=fea43716eaaa5b2d regenerated=fea43716eaaa5b2d` |
