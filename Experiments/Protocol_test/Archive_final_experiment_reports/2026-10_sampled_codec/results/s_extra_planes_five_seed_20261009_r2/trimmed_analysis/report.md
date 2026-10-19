# Practical S extra-plane sweep versus O

COMPLETE: {'O': [43, 44, 45, 46, 47], 'S_e0': [43, 44, 45, 46, 47], 'S_e1': [43, 44, 45, 46, 47], 'S_e2': [43, 44, 45, 46, 47], 'S_e3': [43, 44, 45, 46, 47], 'S_e6': [43, 44, 45, 46, 47]}

Fixed SVHN client 0, round 5; trace/starting seed 43; fit/sample seeds vary. One trained round, no frozen window.
All methods use the same retained starting weights and 150 decoder-visible SI columns. O uses the full current target; S fits decoded LWZQ samples only.
S uses 3,600,000 positions, 3 ordinary planes plus the declared extra planes, 28 epochs, LR 0.0006807383623518464, tau 0.3, batch 7500.
Sample symbols are rANS compressed with the retained model before fitting S; all acquisition bytes are charged from stage 1. Normalization and sample coordinates are transmitted metadata.
Model distribution and prior availability retain O's existing assumption. Native transport is full-SI rANS for both O and S.
S trains all ordinary plus extra planes, then deploys the three-plane prefix. Sample refinement therefore changes both acquired labels and the fit objective.
Quantizer and conditional-prior fitting are separate; fitted priors use the ordinary warm schedule. No frozen-prior refit is measured.
Trim independently to the best 3/5 seeds per method by mean full-SI rANS over the interval shared by that method's valid individual runs.
Per-method ranking intervals (WMAPE dB): {'O': [-6.143485429911042, -3.7935100227445484], 'S_e0': [-8.126138041658251, -4.928948192020407], 'S_e1': [-8.897367771814427, -5.305906188153994], 'S_e2': [-9.81715485285073, -5.9875578297243575], 'S_e3': [-10.328599782430896, -6.453432096009324], 'S_e6': [-10.008905463398673, -6.8273573866154535]}.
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
| S_e0 | 43 | 0.6216089370464887 | True | retained |
| S_e0 | 44 | 0.6039100308041581 | True | retained |
| S_e0 | 45 | — | False | unrankable stage curve or no common span |
| S_e0 | 46 | 0.6602165522128325 | False | worst RD seed |
| S_e0 | 47 | 0.6432048495943029 | True | retained |
| S_e1 | 43 | 0.6649682431985419 | False | worst RD seed |
| S_e1 | 44 | 0.658666991705681 | True | retained |
| S_e1 | 45 | — | False | unrankable stage curve or no common span |
| S_e1 | 46 | 0.6434571184980037 | True | retained |
| S_e1 | 47 | 0.6468879859895016 | True | retained |
| S_e2 | 43 | 0.7844661708292757 | False | worst RD seed |
| S_e2 | 44 | 0.7530279735379312 | True | retained |
| S_e2 | 45 | 0.7365841827753145 | True | retained |
| S_e2 | 46 | 0.7769770791806685 | False | worst RD seed |
| S_e2 | 47 | 0.7715321630632704 | True | retained |
| S_e3 | 43 | 0.9634231120592035 | False | worst RD seed |
| S_e3 | 44 | 0.9575784256027949 | True | retained |
| S_e3 | 45 | 0.9446033795187201 | True | retained |
| S_e3 | 46 | 0.9556451206702202 | True | retained |
| S_e3 | 47 | 0.9616179200985521 | False | worst RD seed |
| S_e6 | 43 | 1.419308351231038 | True | retained |
| S_e6 | 44 | 1.4229895261039178 | False | worst RD seed |
| S_e6 | 45 | 1.4222127821152681 | True | retained |
| S_e6 | 46 | 1.4345977929311489 | False | worst RD seed |
| S_e6 | 47 | 1.4220204105839211 | True | retained |

## untrimmed

Full-SI rANS (primary):

```text
                     O       S_e0       S_e1       S_e2       S_e3       S_e6
          O     +0.000    -14.142    -13.097    -17.718    -32.670    -55.716
       S_e0    +16.471     +0.000     +0.726     -6.069    -23.268    -49.271
       S_e1    +15.071     -0.720     +0.000     -6.011    -22.795    -48.446
       S_e2    +21.533     +6.461     +6.396     +0.000    -17.296    -44.232
       S_e3    +48.523    +30.323    +29.526    +20.913     +0.000    -32.530
       S_e6   +125.817    +97.125    +93.973    +79.313    +48.215     +0.000
```

Native transport:

```text
                     O       S_e0       S_e1       S_e2       S_e3       S_e6
          O     +0.000    -14.142    -13.097    -17.718    -32.670    -55.716
       S_e0    +16.471     +0.000     +0.726     -6.069    -23.268    -49.271
       S_e1    +15.071     -0.720     +0.000     -6.011    -22.795    -48.446
       S_e2    +21.533     +6.461     +6.396     +0.000    -17.296    -44.232
       S_e3    +48.523    +30.323    +29.526    +20.913     +0.000    -32.530
       S_e6   +125.817    +97.125    +93.973    +79.313    +48.215     +0.000
```

| Method | Stage | Marginal | Joint prior | Temporal prior | Full-SI prior | Native rANS | Temporal rANS | Full-SI rANS | WMAPE dB (raw %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| O | 1 | — | 0.336600 | — | 0.315372 | 0.320513 | — | 0.320513 | -3.429478 (67.379236%) |
| O | 2 | — | 0.459648 | — | 0.424482 | 0.429816 | — | 0.429816 | -4.811072 (57.470689%) |
| O | 3 | 1.332573 | 0.672968 | — | 0.618361 | 0.624057 | — | 0.624057 | -7.344558 (42.931108%) |
| S_e0 | 1 | — | 0.488909 | — | 0.480245 | 0.490023 | — | 0.490023 | -4.854542 (57.183783%) |
| S_e0 | 2 | — | 0.631971 | — | 0.575046 | 0.585033 | — | 0.585033 | -5.393373 (53.744170%) |
| S_e0 | 3 | 1.697295 | 0.825294 | — | 0.736193 | 0.746500 | — | 0.746500 | -8.410133 (37.974613%) |
| S_e1 | 1 | — | 0.519824 | — | 0.516099 | 0.525930 | — | 0.525930 | -5.266024 (54.537948%) |
| S_e1 | 2 | — | 0.633976 | — | 0.592604 | 0.602634 | — | 0.602634 | -5.756625 (51.542886%) |
| S_e1 | 3 | 1.938497 | 0.851633 | — | 0.785472 | 0.795985 | — | 0.795985 | -9.327861 (34.167010%) |
| S_e2 | 1 | — | 0.616220 | — | 0.613363 | 0.623390 | — | 0.623390 | -5.923196 (50.563856%) |
| S_e2 | 2 | — | 0.725216 | — | 0.692353 | 0.702543 | — | 0.702543 | -6.625736 (46.635133%) |
| S_e2 | 3 | 2.157196 | 0.927295 | — | 0.880181 | 0.890750 | — | 0.890750 | -10.331514 (30.438574%) |
| S_e3 | 1 | — | 0.828246 | — | 0.814341 | 0.828910 | — | 0.828910 | -6.294580 (48.447461%) |
| S_e3 | 2 | — | 0.921205 | — | 0.877205 | 0.891899 | — | 0.891899 | -7.152979 (43.888532%) |
| S_e3 | 3 | 2.336088 | 1.107453 | — | 1.057009 | 1.072153 | — | 1.072153 | -10.526469 (29.762990%) |
| S_e6 | 1 | — | 1.310999 | — | 1.299359 | 1.324720 | — | 1.324720 | -6.616402 (46.685274%) |
| S_e6 | 2 | — | 1.389871 | — | 1.370599 | 1.396067 | — | 1.396067 | -7.826279 (40.614964%) |
| S_e6 | 3 | 2.961966 | 1.557573 | — | 1.527946 | 1.553700 | — | 1.553700 | -10.878880 (28.579590%) |

## trimmed

Full-SI rANS (primary):

```text
                     O       S_e0       S_e1       S_e2       S_e3       S_e6
          O     +0.000    -12.517    -10.404    -17.119    -32.805    -55.373
       S_e0    +14.308     +0.000     +1.597     -6.957    -24.894    -50.241
       S_e1    +11.612     -1.572     +0.000     -7.332    -24.492    -49.415
       S_e2    +20.655     +7.478     +7.912     +0.000    -18.198    -44.955
       S_e3    +48.820    +33.145    +32.436    +22.246     +0.000    -32.676
       S_e6   +124.079   +100.970    +97.687    +81.671    +48.536     +0.000
```

Native transport:

```text
                     O       S_e0       S_e1       S_e2       S_e3       S_e6
          O     +0.000    -12.517    -10.404    -17.119    -32.805    -55.373
       S_e0    +14.308     +0.000     +1.597     -6.957    -24.894    -50.241
       S_e1    +11.612     -1.572     +0.000     -7.332    -24.492    -49.415
       S_e2    +20.655     +7.478     +7.912     +0.000    -18.198    -44.955
       S_e3    +48.820    +33.145    +32.436    +22.246     +0.000    -32.676
       S_e6   +124.079   +100.970    +97.687    +81.671    +48.536     +0.000
```

| Method | Stage | Marginal | Joint prior | Temporal prior | Full-SI prior | Native rANS | Temporal rANS | Full-SI rANS | WMAPE dB (raw %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| O | 1 | — | 0.292310 | — | 0.285901 | 0.290949 | — | 0.290949 | -3.255679 (68.741036%) |
| O | 2 | — | 0.413419 | — | 0.393929 | 0.399170 | — | 0.399170 | -4.618776 (58.757216%) |
| O | 3 | 1.481469 | 0.677713 | — | 0.642499 | 0.648230 | — | 0.648230 | -7.762201 (40.915694%) |
| S_e0 | 1 | — | 0.477977 | — | 0.473546 | 0.483246 | — | 0.483246 | -4.785140 (57.642524%) |
| S_e0 | 2 | — | 0.599859 | — | 0.561518 | 0.571408 | — | 0.571408 | -5.570499 (52.659294%) |
| S_e0 | 3 | 1.669062 | 0.792575 | — | 0.724023 | 0.734231 | — | 0.734231 | -8.402520 (38.007912%) |
| S_e1 | 1 | — | 0.520787 | — | 0.516944 | 0.526837 | — | 0.526837 | -5.275749 (54.476919%) |
| S_e1 | 2 | — | 0.619070 | — | 0.594037 | 0.604186 | — | 0.604186 | -6.311005 (48.355931%) |
| S_e1 | 3 | 1.939328 | 0.821264 | — | 0.783075 | 0.793611 | — | 0.793611 | -9.459448 (33.653295%) |
| S_e2 | 1 | — | 0.613359 | — | 0.610226 | 0.620268 | — | 0.620268 | -5.936973 (50.483717%) |
| S_e2 | 2 | — | 0.696843 | — | 0.672720 | 0.682873 | — | 0.682873 | -6.521999 (47.195444%) |
| S_e2 | 3 | 2.144836 | 0.899625 | — | 0.863957 | 0.874474 | — | 0.874474 | -10.185009 (30.956335%) |
| S_e3 | 1 | — | 0.841735 | — | 0.820084 | 0.834723 | — | 0.834723 | -6.346509 (48.158677%) |
| S_e3 | 2 | — | 0.937578 | — | 0.873856 | 0.888509 | — | 0.888509 | -7.122100 (44.044839%) |
| S_e3 | 3 | 2.330843 | 1.113019 | — | 1.042735 | 1.057816 | — | 1.057816 | -10.409172 (30.167643%) |
| S_e6 | 1 | — | 1.316477 | — | 1.300581 | 1.325920 | — | 1.325920 | -6.709530 (46.187397%) |
| S_e6 | 2 | — | 1.395590 | — | 1.370113 | 1.395525 | — | 1.395525 | -7.813554 (40.674506%) |
| S_e6 | 3 | 2.904561 | 1.552145 | — | 1.513812 | 1.539447 | — | 1.539447 | -10.794416 (28.858860%) |

## Acquisition and stage diagnostics

Sample rates include all acquisition planes and are already included in stage rates. Extra-plane stream growth and included stream overhead are shown separately.

| Method | Seed | Sample WMAPE % | Sample prior bpf | Sample rANS bpf | Extra rANS bpf | Sample overhead bpf | Flags |
|---|---:|---:|---:|---:|---:|---:|---|
| O | 43 | — | — | — | — | — | none; zero symbol errors |
| O | 44 | — | — | — | — | — | none; zero symbol errors |
| O | 45 | — | — | — | — | — | none; zero symbol errors |
| O | 46 | — | — | — | — | — | none; zero symbol errors |
| O | 47 | — | — | — | — | — | none; zero symbol errors |
| S_e0 | 43 | 36.375592 | 0.246588 | 0.251321 | 0.000000 | 0.005882 | none; zero symbol errors |
| S_e0 | 44 | 36.366899 | 0.246552 | 0.251253 | 0.000000 | 0.005882 | none; zero symbol errors |
| S_e0 | 45 | 36.412105 | 0.246566 | 0.251284 | 0.000000 | 0.005882 | nonmonotone distortion |
| S_e0 | 46 | 36.365701 | 0.246739 | 0.251473 | 0.000000 | 0.005882 | none; zero symbol errors |
| S_e0 | 47 | 36.372369 | 0.246691 | 0.251449 | 0.000000 | 0.005882 | none; zero symbol errors |
| S_e1 | 43 | 28.220840 | 0.288057 | 0.292874 | 0.041552 | 0.005882 | none; zero symbol errors |
| S_e1 | 44 | 28.248020 | 0.287949 | 0.292753 | 0.041501 | 0.005882 | none; zero symbol errors |
| S_e1 | 45 | 28.278771 | 0.287957 | 0.292778 | 0.041494 | 0.005882 | nonmonotone distortion |
| S_e1 | 46 | 28.253756 | 0.288185 | 0.293010 | 0.041537 | 0.005882 | none; zero symbol errors |
| S_e1 | 47 | 28.201101 | 0.288128 | 0.292934 | 0.041485 | 0.005882 | none; zero symbol errors |
| S_e2 | 43 | 17.016696 | 0.382076 | 0.387099 | 0.135778 | 0.005882 | none; zero symbol errors |
| S_e2 | 44 | 17.032260 | 0.382104 | 0.387128 | 0.135876 | 0.005882 | none; zero symbol errors |
| S_e2 | 45 | 17.051032 | 0.382130 | 0.387164 | 0.135880 | 0.005882 | none; zero symbol errors |
| S_e2 | 46 | 17.024465 | 0.382416 | 0.387447 | 0.135974 | 0.005882 | none; zero symbol errors |
| S_e2 | 47 | 17.031680 | 0.382187 | 0.387220 | 0.135771 | 0.005882 | none; zero symbol errors |
| S_e3 | 43 | 11.450221 | 0.582547 | 0.592007 | 0.340686 | 0.005882 | none; zero symbol errors |
| S_e3 | 44 | 11.451900 | 0.582643 | 0.592114 | 0.340862 | 0.005882 | none; zero symbol errors |
| S_e3 | 45 | 11.461328 | 0.582581 | 0.592054 | 0.340770 | 0.005882 | none; zero symbol errors |
| S_e3 | 46 | 11.438545 | 0.582931 | 0.592442 | 0.340969 | 0.005882 | none; zero symbol errors |
| S_e3 | 47 | 11.441758 | 0.582670 | 0.592150 | 0.340701 | 0.005882 | none; zero symbol errors |
| S_e6 | 43 | 4.733975 | 1.055193 | 1.075647 | 0.824325 | 0.005882 | stage 1 stream growth 1.322637 bpf |
| S_e6 | 44 | 4.743050 | 1.055564 | 1.076044 | 0.824792 | 0.005882 | stage 1 stream growth 1.313678 bpf |
| S_e6 | 45 | 4.741186 | 1.055470 | 1.075936 | 0.824652 | 0.005882 | stage 1 stream growth 1.323089 bpf |
| S_e6 | 46 | 4.733164 | 1.055798 | 1.076232 | 0.824759 | 0.005882 | stage 1 stream growth 1.332161 bpf |
| S_e6 | 47 | 4.731536 | 1.055487 | 1.075957 | 0.824509 | 0.005882 | stage 1 stream growth 1.332035 bpf |

## Matched fit-seed comparisons

These individual gaps are diagnostics; aggregate comparisons use mean RD curves above.

| Variant | Seed | Full-SI rate change versus same-seed O % |
|---|---:|---:|
| S_e0 | 43 | +14.768198 |
| S_e0 | 44 | +5.403889 |
| S_e0 | 45 | — |
| S_e0 | 46 | +23.190620 |
| S_e0 | 47 | +21.284923 |
| S_e1 | 43 | +14.168182 |
| S_e1 | 44 | +7.784912 |
| S_e1 | 45 | — |
| S_e1 | 46 | +11.675644 |
| S_e1 | 47 | +11.377138 |
| S_e2 | 43 | +25.094535 |
| S_e2 | 44 | +16.723575 |
| S_e2 | 45 | +16.159374 |
| S_e2 | 46 | +25.162089 |
| S_e2 | 47 | +22.734340 |
| S_e3 | 43 | +48.338451 |
| S_e3 | 44 | +47.201430 |
| S_e3 | 45 | +47.810528 |
| S_e3 | 46 | +48.456209 |
| S_e3 | 47 | — |
| S_e6 | 43 | +116.732849 |
| S_e6 | 44 | +129.592589 |
| S_e6 | 45 | — |
| S_e6 | 46 | +122.795462 |
| S_e6 | 47 | — |
