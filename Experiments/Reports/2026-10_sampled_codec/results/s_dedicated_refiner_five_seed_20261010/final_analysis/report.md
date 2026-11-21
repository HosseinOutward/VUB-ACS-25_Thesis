# Practical S dedicated-refiner sweep versus O

COMPLETE: {'O': [43, 44, 45, 46, 47], 'S_e0': [43, 44, 45, 46, 47], 'S_e1': [43, 44, 45, 46, 47], 'S_e2': [43, 44, 45, 46, 47], 'S_e3': [43, 44, 45, 46, 47], 'S_e6': [43, 44, 45, 46, 47]}

Fixed SVHN client 0, round 5; trace/starting seed 43; fit/sample seeds vary. One trained round, no frozen window.
All methods use the same retained starting weights and 150 decoder-visible SI columns. O uses the full current target; S fits decoded LWZQ samples only.
S uses 3,600,000 positions, 3 ordinary planes plus the declared extra planes, 28 epochs, LR 0.0006807383623518464, tau 0.3, batch 7500.
Sample symbols are rANS compressed with the retained model before fitting S; all acquisition bytes are charged from stage 1. Normalization and sample coordinates are transmitted metadata.
Model distribution and prior availability retain O's existing assumption. Native transport is full-SI rANS for both O and S.
The starting three-plane prefix stays fixed during acquisition-refiner training. Only the independent secondary network is fitted on the same baseline gradient used to train the starting model, with the sample-fit optimizer settings and hard decoder inputs. S then fits only three ordinary planes on decoded samples. Refiner fitting never uses the current raw target.
Quantizer and conditional-prior fitting are separate; fitted priors use the ordinary warm schedule. No frozen-prior refit is measured.
Trim independently to the best 3/5 seeds per method by mean full-SI rANS over the interval shared by that method's valid individual runs.
Per-method ranking intervals (WMAPE dB): {'O': [-6.143485429911042, -3.7935100227445484], 'S_e0': [-7.727978204473123, -5.001395110124695], 'S_e1': [-7.12617950238096, -4.924156188806206], 'S_e2': [-7.596501590812888, -4.914824157558809], 'S_e3': [-8.18403914908657, -4.940750684595717], 'S_e6': [-7.381452704326545, -5.213919016778034]}.
There is no requirement for every method to share one ranking interval; scores are compared only within each method. Aggregate matrix entries use each pair's shared distortion interval.
Unrankable curves are flagged; insufficient valid curves leave a trimmed method unavailable. Missing comparisons are —, without extrapolation.
Client exclusions: none; with/without symmetric client exclusions identical, 1/1 retained. Fit-seed trimming is separate selection per method and is not a matched-seed population estimate.
Average cumulative rates and raw WMAPE before conversion to dB and curve comparisons. Every reverse matrix entry is recomputed; negative favors the row.

| Method | Seed | Common-span bpf | Selected | Reason |
|---|---:|---:|---|---|
| O | 43 | 0.412911263283255 | True | retained |
| O | 44 | 0.4705060205155924 | False | worst RD seed |
| O | 45 | 0.45556705501879374 | False | worst RD seed |
| O | 46 | 0.4225803365564405 | True | retained |
| O | 47 | 0.4408074287550737 | True | retained |
| S_e0 | 43 | 0.6160382550396392 | False | worst RD seed |
| S_e0 | 44 | 0.6130426530799048 | True | retained |
| S_e0 | 45 | 0.6075515589705115 | True | retained |
| S_e0 | 46 | 0.612765881866097 | True | retained |
| S_e0 | 47 | 0.65282965649207 | False | worst RD seed |
| S_e1 | 43 | 0.5858179199358982 | True | retained |
| S_e1 | 44 | 0.5879830603331987 | True | retained |
| S_e1 | 45 | 0.5770865086815022 | True | retained |
| S_e1 | 46 | 0.6099815147634814 | False | worst RD seed |
| S_e1 | 47 | 0.5900920725832766 | False | worst RD seed |
| S_e2 | 43 | 0.617215258105685 | True | retained |
| S_e2 | 44 | 0.5917320919652783 | True | retained |
| S_e2 | 45 | 0.6172594114552451 | True | retained |
| S_e2 | 46 | 0.6222906316196058 | False | worst RD seed |
| S_e2 | 47 | 0.6251388870309091 | False | worst RD seed |
| S_e3 | 43 | 0.6155569442151385 | True | retained |
| S_e3 | 44 | 0.6206849051351565 | True | retained |
| S_e3 | 45 | 0.6410868672265952 | False | worst RD seed |
| S_e3 | 46 | 0.6279346336093452 | False | worst RD seed |
| S_e3 | 47 | 0.6107800471554328 | True | retained |
| S_e6 | 43 | 0.627724565761422 | True | retained |
| S_e6 | 44 | 0.6145672444682564 | True | retained |
| S_e6 | 45 | 0.5938429042365082 | True | retained |
| S_e6 | 46 | 0.6380987310496145 | False | worst RD seed |
| S_e6 | 47 | 0.675678082984334 | False | worst RD seed |

## untrimmed

Full-SI rANS (primary):

```text
                     O       S_e0       S_e1       S_e2       S_e3       S_e6
          O     +0.000    -11.886    -11.299    -12.465    -11.015    -14.236
       S_e0    +13.489     +0.000     +1.344     -0.216     +1.663     -1.958
       S_e1    +12.739     -1.326     +0.000     -1.566     +0.325     -3.226
       S_e2    +14.240     +0.217     +1.591     +0.000     +1.927     -1.702
       S_e3    +12.378     -1.636     -0.324     -1.890     +0.000     -3.540
       S_e6    +16.600     +1.997     +3.333     +1.732     +3.670     +0.000
```

Native transport:

```text
                     O       S_e0       S_e1       S_e2       S_e3       S_e6
          O     +0.000    -11.886    -11.299    -12.465    -11.015    -14.236
       S_e0    +13.489     +0.000     +1.344     -0.216     +1.663     -1.958
       S_e1    +12.739     -1.326     +0.000     -1.566     +0.325     -3.226
       S_e2    +14.240     +0.217     +1.591     +0.000     +1.927     -1.702
       S_e3    +12.378     -1.636     -0.324     -1.890     +0.000     -3.540
       S_e6    +16.600     +1.997     +3.333     +1.732     +3.670     +0.000
```

| Method | Stage | Marginal | Joint prior | Temporal prior | Full-SI prior | Native rANS | Temporal rANS | Full-SI rANS | WMAPE dB (raw %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| O | 1 | — | 0.336600 | — | 0.315372 | 0.320513 | — | 0.320513 | -3.429478 (67.379236%) |
| O | 2 | — | 0.459648 | — | 0.424482 | 0.429816 | — | 0.429816 | -4.811072 (57.470689%) |
| O | 3 | 1.332573 | 0.672968 | — | 0.618361 | 0.624057 | — | 0.624057 | -7.344558 (42.931108%) |
| S_e0 | 1 | — | 0.501766 | — | 0.490445 | 0.500101 | — | 0.500101 | -4.884278 (56.988351%) |
| S_e0 | 2 | — | 0.607433 | — | 0.573474 | 0.583298 | — | 0.583298 | -5.830448 (51.106671%) |
| S_e0 | 3 | 1.764538 | 0.791990 | — | 0.737537 | 0.747778 | — | 0.747778 | -8.091083 (39.395431%) |
| S_e1 | 1 | — | 0.502102 | — | 0.496060 | 0.505771 | — | 0.505771 | -4.837262 (57.297664%) |
| S_e1 | 2 | — | 0.611078 | — | 0.564276 | 0.574088 | — | 0.574088 | -5.714502 (51.793457%) |
| S_e1 | 3 | 1.824831 | 0.773152 | — | 0.717025 | 0.727211 | — | 0.727211 | -8.168903 (39.044048%) |
| S_e2 | 1 | — | 0.514356 | — | 0.501336 | 0.510917 | — | 0.510917 | -4.804687 (57.512952%) |
| S_e2 | 2 | — | 0.612656 | — | 0.571297 | 0.581019 | — | 0.581019 | -5.762247 (51.509537%) |
| S_e2 | 3 | 2.061601 | 0.789200 | — | 0.737174 | 0.747285 | — | 0.747285 | -8.180377 (38.992505%) |
| S_e3 | 1 | — | 0.498524 | — | 0.490943 | 0.500548 | — | 0.500548 | -4.842591 (57.262517%) |
| S_e3 | 2 | — | 0.591362 | — | 0.561920 | 0.571704 | — | 0.571704 | -5.685789 (51.964956%) |
| S_e3 | 3 | 2.132246 | 0.777827 | — | 0.732624 | 0.742752 | — | 0.742752 | -8.468037 (37.722300%) |
| S_e6 | 1 | — | 0.501241 | — | 0.493589 | 0.501506 | — | 0.501506 | -4.737058 (57.962499%) |
| S_e6 | 2 | — | 0.673927 | — | 0.571504 | 0.579590 | — | 0.579590 | -5.472032 (53.259661%) |
| S_e6 | 3 | 2.575226 | 0.856299 | — | 0.735869 | 0.744316 | — | 0.744316 | -8.077458 (39.457277%) |

## trimmed

Full-SI rANS (primary):

```text
                     O       S_e0       S_e1       S_e2       S_e3       S_e6
          O     +0.000    -12.150    -11.654    -13.023    -11.139    -13.279
       S_e0    +13.831     +0.000     +0.739     -0.648     +1.507     -0.884
       S_e1    +13.192     -0.734     +0.000     -1.467     +0.634     -1.717
       S_e2    +14.973     +0.653     +1.489     +0.000     +2.238     -0.229
       S_e3    +12.536     -1.484     -0.630     -2.189     +0.000     -2.357
       S_e6    +15.313     +0.892     +1.747     +0.230     +2.414     +0.000
```

Native transport:

```text
                     O       S_e0       S_e1       S_e2       S_e3       S_e6
          O     +0.000    -12.150    -11.654    -13.023    -11.139    -13.279
       S_e0    +13.831     +0.000     +0.739     -0.648     +1.507     -0.884
       S_e1    +13.192     -0.734     +0.000     -1.467     +0.634     -1.717
       S_e2    +14.973     +0.653     +1.489     +0.000     +2.238     -0.229
       S_e3    +12.536     -1.484     -0.630     -2.189     +0.000     -2.357
       S_e6    +15.313     +0.892     +1.747     +0.230     +2.414     +0.000
```

| Method | Stage | Marginal | Joint prior | Temporal prior | Full-SI prior | Native rANS | Temporal rANS | Full-SI rANS | WMAPE dB (raw %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| O | 1 | — | 0.292310 | — | 0.285901 | 0.290949 | — | 0.290949 | -3.255679 (68.741036%) |
| O | 2 | — | 0.413419 | — | 0.393929 | 0.399170 | — | 0.399170 | -4.618776 (58.757216%) |
| O | 3 | 1.481469 | 0.677713 | — | 0.642499 | 0.648230 | — | 0.648230 | -7.762201 (40.915694%) |
| S_e0 | 1 | — | 0.490561 | — | 0.484108 | 0.493797 | — | 0.493797 | -4.853061 (57.193539%) |
| S_e0 | 2 | — | 0.589963 | — | 0.563287 | 0.573184 | — | 0.573184 | -5.816455 (51.189069%) |
| S_e0 | 3 | 1.735636 | 0.782686 | — | 0.732594 | 0.742941 | — | 0.742941 | -8.183905 (38.976670%) |
| S_e1 | 1 | — | 0.503375 | — | 0.495902 | 0.505603 | — | 0.505603 | -4.854795 (57.182117%) |
| S_e1 | 2 | — | 0.583938 | — | 0.554798 | 0.564608 | — | 0.564608 | -5.679933 (52.000000%) |
| S_e1 | 3 | 1.851025 | 0.738649 | — | 0.701994 | 0.712122 | — | 0.712122 | -8.013586 (39.748494%) |
| S_e2 | 1 | — | 0.511921 | — | 0.498099 | 0.507666 | — | 0.507666 | -4.790584 (57.606408%) |
| S_e2 | 2 | — | 0.629454 | — | 0.572029 | 0.581798 | — | 0.581798 | -5.835585 (51.076458%) |
| S_e2 | 3 | 2.055907 | 0.816497 | — | 0.747015 | 0.757202 | — | 0.757202 | -8.496264 (37.599910%) |
| S_e3 | 1 | — | 0.492783 | — | 0.488401 | 0.498045 | — | 0.498045 | -4.835241 (57.310993%) |
| S_e3 | 2 | — | 0.574653 | — | 0.556868 | 0.566696 | — | 0.566696 | -5.738788 (51.648843%) |
| S_e3 | 3 | 2.121793 | 0.770313 | — | 0.735803 | 0.745992 | — | 0.745992 | -8.661795 (36.890134%) |
| S_e6 | 1 | — | 0.508407 | — | 0.498986 | 0.505635 | — | 0.505635 | -4.774696 (57.711876%) |
| S_e6 | 2 | — | 0.711703 | — | 0.573880 | 0.580711 | — | 0.580711 | -5.770871 (51.458422%) |
| S_e6 | 3 | 2.578680 | 0.880007 | — | 0.730455 | 0.737704 | — | 0.737704 | -8.204035 (38.886446%) |

## Acquisition and stage diagnostics

Sample rates include all acquisition planes and are already included in stage rates. Extra-plane stream growth and included stream overhead are shown separately.

| Method | Seed | Sample WMAPE % | Sample prior bpf | Sample rANS bpf | Extra rANS bpf | Sample overhead bpf | Flags |
|---|---:|---:|---:|---:|---:|---:|---|
| O | 43 | — | — | — | — | — | none; zero symbol errors |
| O | 44 | — | — | — | — | — | none; zero symbol errors |
| O | 45 | — | — | — | — | — | none; zero symbol errors |
| O | 46 | — | — | — | — | — | none; zero symbol errors |
| O | 47 | — | — | — | — | — | none; zero symbol errors |
| S_e0 | 43 | 36.395144 | 0.246438 | 0.251161 | 0.000000 | 0.005882 | none; zero symbol errors |
| S_e0 | 44 | 36.389053 | 0.246699 | 0.251429 | 0.000000 | 0.005882 | none; zero symbol errors |
| S_e0 | 45 | 36.385215 | 0.246703 | 0.251436 | 0.000000 | 0.005882 | none; zero symbol errors |
| S_e0 | 46 | 36.376807 | 0.246810 | 0.251544 | 0.000000 | 0.005882 | none; zero symbol errors |
| S_e0 | 47 | 36.451024 | 0.246521 | 0.251248 | 0.000000 | 0.005882 | none; zero symbol errors |
| S_e1 | 43 | 36.484572 | 0.254595 | 0.259379 | 0.008218 | 0.005882 | none; zero symbol errors |
| S_e1 | 44 | 36.411584 | 0.257684 | 0.261857 | 0.010429 | 0.005882 | none; zero symbol errors |
| S_e1 | 45 | 36.357795 | 0.255273 | 0.260018 | 0.008583 | 0.005882 | none; zero symbol errors |
| S_e1 | 46 | 37.542668 | 0.255079 | 0.259804 | 0.008259 | 0.005882 | none; zero symbol errors |
| S_e1 | 47 | 34.421685 | 0.273381 | 0.278131 | 0.026883 | 0.005882 | none; zero symbol errors |
| S_e2 | 43 | 37.140724 | 0.257262 | 0.261992 | 0.010831 | 0.005882 | none; zero symbol errors |
| S_e2 | 44 | 35.999713 | 0.257919 | 0.262275 | 0.010846 | 0.005882 | none; zero symbol errors |
| S_e2 | 45 | 36.086530 | 0.256453 | 0.261290 | 0.009855 | 0.005882 | none; zero symbol errors |
| S_e2 | 46 | 37.015753 | 0.255705 | 0.260386 | 0.008842 | 0.005882 | none; zero symbol errors |
| S_e2 | 47 | 37.530191 | 0.256422 | 0.260954 | 0.009706 | 0.005882 | none; zero symbol errors |
| S_e3 | 43 | 36.116397 | 0.257434 | 0.262248 | 0.011087 | 0.005882 | none; zero symbol errors |
| S_e3 | 44 | 35.979211 | 0.256294 | 0.260708 | 0.009279 | 0.005882 | none; zero symbol errors |
| S_e3 | 45 | 35.546887 | 0.259851 | 0.264182 | 0.012747 | 0.005882 | none; zero symbol errors |
| S_e3 | 46 | 36.489763 | 0.257163 | 0.261871 | 0.010327 | 0.005882 | none; zero symbol errors |
| S_e3 | 47 | 34.382063 | 0.269172 | 0.273965 | 0.022717 | 0.005882 | none; zero symbol errors |
| S_e6 | 43 | 37.312743 | 0.259544 | 0.264023 | 0.012863 | 0.005882 | none; zero symbol errors |
| S_e6 | 44 | 35.221606 | 0.279898 | 0.275720 | 0.024291 | 0.005882 | none; zero symbol errors |
| S_e6 | 45 | 35.909948 | 0.255320 | 0.260068 | 0.008633 | 0.005882 | none; zero symbol errors |
| S_e6 | 46 | 36.781685 | 0.257157 | 0.261911 | 0.010367 | 0.005882 | none; zero symbol errors |
| S_e6 | 47 | 35.592762 | 0.256785 | 0.261592 | 0.010344 | 0.005882 | none; zero symbol errors |

## Matched fit-seed comparisons

These individual gaps are diagnostics; aggregate comparisons use mean RD curves above.

| Variant | Seed | Full-SI rate change versus same-seed O % |
|---|---:|---:|
| S_e0 | 43 | +15.929909 |
| S_e0 | 44 | +8.126524 |
| S_e0 | 45 | +9.543783 |
| S_e0 | 46 | +16.395390 |
| S_e0 | 47 | +19.555467 |
| S_e1 | 43 | +13.565498 |
| S_e1 | 44 | +8.501587 |
| S_e1 | 45 | +8.808169 |
| S_e1 | 46 | +19.333882 |
| S_e1 | 47 | +15.137525 |
| S_e2 | 43 | +16.852115 |
| S_e2 | 44 | +6.542323 |
| S_e2 | 45 | +12.899995 |
| S_e2 | 46 | +20.035941 |
| S_e2 | 47 | +17.448273 |
| S_e3 | 43 | +12.432159 |
| S_e3 | 44 | +7.929239 |
| S_e3 | 45 | +13.008142 |
| S_e3 | 46 | +16.767979 |
| S_e3 | 47 | +13.150138 |
| S_e6 | 43 | +20.161822 |
| S_e6 | 44 | +9.589277 |
| S_e6 | 45 | +9.771465 |
| S_e6 | 46 | +21.273755 |
| S_e6 | 47 | +26.872245 |
