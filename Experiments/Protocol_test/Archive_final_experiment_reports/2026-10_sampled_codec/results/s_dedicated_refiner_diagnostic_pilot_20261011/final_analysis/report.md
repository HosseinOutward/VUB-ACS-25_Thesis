# Practical S dedicated-refiner sweep versus O

COMPLETE: {'O': [43], 'S_e0': [43], 'S_e1': [43], 'S_e3': [43], 'S_e6': [43]}

Fixed SVHN client 0, round 5; trace/starting seed 43; fit/sample seeds vary. One trained round, no frozen window.
All methods use the same retained starting weights and 150 decoder-visible SI columns. O uses the full current target; S fits decoded LWZQ samples only.
S uses 200,000 positions, 3 ordinary planes plus the declared extra planes, 28 epochs, LR 0.0006807383623518464, tau 0.3, batch 7500.
Sample symbols are rANS compressed with the retained model before fitting S; all acquisition bytes are charged from stage 1. Normalization and sample coordinates are transmitted metadata.
Model distribution and prior availability retain O's existing assumption. Native transport is full-SI rANS for both O and S.
The starting three-plane prefix stays fixed during acquisition-refiner training. Only the independent secondary network is fitted on the same baseline gradient used to train the starting model, with the sample-fit optimizer settings and hard decoder inputs. S then fits only three ordinary planes on decoded samples. Refiner fitting never uses the current raw target.
Quantizer and conditional-prior fitting are separate; fitted priors use the ordinary warm schedule. No frozen-prior refit is measured.
Trim independently to the best 1/1 seeds per method by mean full-SI rANS over the interval shared by that method's valid individual runs.
Per-method ranking intervals (WMAPE dB): {'O': [-8.52041502175781, -2.8566515446830816], 'S_e0': [-8.054607013652005, -3.277873650467122], 'S_e1': [-8.41517295313817, -3.38183248510566], 'S_e3': [-8.506984781498439, -3.082478397251576], 'S_e6': [-8.182221886300486, -3.3700599527563577]}.
There is no requirement for every method to share one ranking interval; scores are compared only within each method. Aggregate matrix entries use each pair's shared distortion interval.
Unrankable curves are flagged; insufficient valid curves leave a trimmed method unavailable. Missing comparisons are —, without extrapolation.
Client exclusions: none; with/without symmetric client exclusions identical, 1/1 retained. Fit-seed trimming is separate selection per method and is not a matched-seed population estimate.
Average cumulative rates and raw WMAPE before conversion to dB and curve comparisons. Every reverse matrix entry is recomputed; negative favors the row.

| Method | Seed | Common-span bpf | Selected | Reason |
|---|---:|---:|---|---|
| O | 43 | 0.473339777745536 | True | retained |
| S_e0 | 43 | 0.5629564219386977 | True | retained |
| S_e1 | 43 | 0.5659081482208419 | True | retained |
| S_e3 | 43 | 0.5342732034353969 | True | retained |
| S_e6 | 43 | 0.5719302831186276 | True | retained |

## untrimmed

Full-SI rANS (primary):

```text
                     O       S_e0       S_e1       S_e3       S_e6
          O     +0.000    -16.355    -13.436     -9.831    -16.108
       S_e0    +19.553     +0.000     +2.544     +6.937     -0.053
       S_e1    +15.521     -2.481     +0.000     +4.527     -2.564
       S_e3    +10.903     -6.487     -4.331     +0.000     -6.703
       S_e6    +19.201     +0.053     +2.632     +7.184     +0.000
```

Native transport:

```text
                     O       S_e0       S_e1       S_e3       S_e6
          O     +0.000    -16.355    -13.436     -9.831    -16.108
       S_e0    +19.553     +0.000     +2.544     +6.937     -0.053
       S_e1    +15.521     -2.481     +0.000     +4.527     -2.564
       S_e3    +10.903     -6.487     -4.331     +0.000     -6.703
       S_e6    +19.201     +0.053     +2.632     +7.184     +0.000
```

| Method | Stage | Marginal | Joint prior | Temporal prior | Full-SI prior | Native rANS | Temporal rANS | Full-SI rANS | WMAPE dB (raw %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| O | 1 | — | 0.251859 | — | 0.243858 | 0.248873 | — | 0.248873 | -2.856652 (71.972638%) |
| O | 2 | — | 0.436843 | — | 0.414024 | 0.419259 | — | 0.419259 | -5.070811 (55.777553%) |
| O | 3 | 1.519806 | 0.733659 | — | 0.700296 | 0.706208 | — | 0.706208 | -8.520415 (37.495509%) |
| S_e0 | 1 | — | 0.370531 | — | 0.353607 | 0.363238 | — | 0.363238 | -3.277874 (68.565606%) |
| S_e0 | 2 | — | 0.615536 | — | 0.484162 | 0.494217 | — | 0.494217 | -4.685256 (58.309215%) |
| S_e0 | 3 | 1.707201 | 0.948765 | — | 0.733376 | 0.743831 | — | 0.743831 | -8.054607 (39.561218%) |
| S_e1 | 1 | — | 0.387591 | — | 0.371191 | 0.381036 | — | 0.381036 | -3.381832 (67.749856%) |
| S_e1 | 2 | — | 0.552978 | — | 0.476659 | 0.486882 | — | 0.486882 | -4.744800 (57.910861%) |
| S_e1 | 3 | 1.811328 | 0.865187 | — | 0.732078 | 0.742931 | — | 0.742931 | -8.415173 (37.952584%) |
| S_e3 | 1 | — | 0.361800 | — | 0.341543 | 0.351413 | — | 0.351413 | -3.082478 (70.125518%) |
| S_e3 | 2 | — | 0.537805 | — | 0.438743 | 0.449059 | — | 0.449059 | -4.419827 (60.118568%) |
| S_e3 | 3 | 1.648263 | 0.847691 | — | 0.696104 | 0.707203 | — | 0.707203 | -8.506985 (37.553530%) |
| S_e6 | 1 | — | 0.398146 | — | 0.374275 | 0.384088 | — | 0.384088 | -3.370060 (67.841744%) |
| S_e6 | 2 | — | 0.737879 | — | 0.502144 | 0.512174 | — | 0.512174 | -4.960193 (56.492445%) |
| S_e6 | 3 | 1.846529 | 1.022504 | — | 0.743470 | 0.753881 | — | 0.753881 | -8.182222 (38.984225%) |

## trimmed

Full-SI rANS (primary):

```text
                     O       S_e0       S_e1       S_e3       S_e6
          O     +0.000    -16.355    -13.436     -9.831    -16.108
       S_e0    +19.553     +0.000     +2.544     +6.937     -0.053
       S_e1    +15.521     -2.481     +0.000     +4.527     -2.564
       S_e3    +10.903     -6.487     -4.331     +0.000     -6.703
       S_e6    +19.201     +0.053     +2.632     +7.184     +0.000
```

Native transport:

```text
                     O       S_e0       S_e1       S_e3       S_e6
          O     +0.000    -16.355    -13.436     -9.831    -16.108
       S_e0    +19.553     +0.000     +2.544     +6.937     -0.053
       S_e1    +15.521     -2.481     +0.000     +4.527     -2.564
       S_e3    +10.903     -6.487     -4.331     +0.000     -6.703
       S_e6    +19.201     +0.053     +2.632     +7.184     +0.000
```

| Method | Stage | Marginal | Joint prior | Temporal prior | Full-SI prior | Native rANS | Temporal rANS | Full-SI rANS | WMAPE dB (raw %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| O | 1 | — | 0.251859 | — | 0.243858 | 0.248873 | — | 0.248873 | -2.856652 (71.972638%) |
| O | 2 | — | 0.436843 | — | 0.414024 | 0.419259 | — | 0.419259 | -5.070811 (55.777553%) |
| O | 3 | 1.519806 | 0.733659 | — | 0.700296 | 0.706208 | — | 0.706208 | -8.520415 (37.495509%) |
| S_e0 | 1 | — | 0.370531 | — | 0.353607 | 0.363238 | — | 0.363238 | -3.277874 (68.565606%) |
| S_e0 | 2 | — | 0.615536 | — | 0.484162 | 0.494217 | — | 0.494217 | -4.685256 (58.309215%) |
| S_e0 | 3 | 1.707201 | 0.948765 | — | 0.733376 | 0.743831 | — | 0.743831 | -8.054607 (39.561218%) |
| S_e1 | 1 | — | 0.387591 | — | 0.371191 | 0.381036 | — | 0.381036 | -3.381832 (67.749856%) |
| S_e1 | 2 | — | 0.552978 | — | 0.476659 | 0.486882 | — | 0.486882 | -4.744800 (57.910861%) |
| S_e1 | 3 | 1.811328 | 0.865187 | — | 0.732078 | 0.742931 | — | 0.742931 | -8.415173 (37.952584%) |
| S_e3 | 1 | — | 0.361800 | — | 0.341543 | 0.351413 | — | 0.351413 | -3.082478 (70.125518%) |
| S_e3 | 2 | — | 0.537805 | — | 0.438743 | 0.449059 | — | 0.449059 | -4.419827 (60.118568%) |
| S_e3 | 3 | 1.648263 | 0.847691 | — | 0.696104 | 0.707203 | — | 0.707203 | -8.506985 (37.553530%) |
| S_e6 | 1 | — | 0.398146 | — | 0.374275 | 0.384088 | — | 0.384088 | -3.370060 (67.841744%) |
| S_e6 | 2 | — | 0.737879 | — | 0.502144 | 0.512174 | — | 0.512174 | -4.960193 (56.492445%) |
| S_e6 | 3 | 1.846529 | 1.022504 | — | 0.743470 | 0.753881 | — | 0.753881 | -8.182222 (38.984225%) |

## Acquisition and stage diagnostics

Sample rates include all acquisition planes and are already included in stage rates. Extra-plane stream growth and included stream overhead are shown separately.

The acquisition table reports every hard-decoded LWZQ stage before the replacement S fit. Occupancy and empirical entropy use the transmitted hard symbols; conditional prior cost is converted to bits per sampled symbol.

| Method | Seed | Stage | Raw WMAPE % | Occupied bins | Empirical entropy (bits/symbol) | Conditional prior (bits/symbol) | Flag |
|---|---:|---:|---:|---:|---:|---:|---|
| O | 43 | — | — | — | — | — | acquisition diagnostics unavailable |
| S_e0 | 43 | 1 | 69.804542 | 2 | 0.622433 | 0.365829 | none |
| S_e0 | 43 | 2 | 58.413543 | 2 | 0.653282 | 0.124682 | none |
| S_e0 | 43 | 3 | 36.298751 | 2 | 0.508111 | 0.273212 | none |
| S_e1 | 43 | 1 | 69.804542 | 2 | 0.622433 | 0.365829 | none |
| S_e1 | 43 | 2 | 58.413543 | 2 | 0.653282 | 0.124682 | none |
| S_e1 | 43 | 3 | 36.298751 | 2 | 0.508111 | 0.273212 | none |
| S_e1 | 43 | 4 | 36.376404 | 2 | 0.454793 | 0.034655 | none |
| S_e3 | 43 | 1 | 69.804542 | 2 | 0.622433 | 0.365829 | none |
| S_e3 | 43 | 2 | 58.413543 | 2 | 0.653282 | 0.124682 | none |
| S_e3 | 43 | 3 | 36.298751 | 2 | 0.508111 | 0.273212 | none |
| S_e3 | 43 | 4 | 36.372991 | 2 | 0.454793 | 0.033997 | none |
| S_e3 | 43 | 5 | 35.652358 | 2 | 0.454793 | 0.000774 | none |
| S_e3 | 43 | 6 | 35.687271 | 2 | 0.454793 | 0.001014 | none |
| S_e6 | 43 | 1 | 69.804542 | 2 | 0.622433 | 0.365829 | none |
| S_e6 | 43 | 2 | 58.413543 | 2 | 0.653282 | 0.124682 | none |
| S_e6 | 43 | 3 | 36.298751 | 2 | 0.508111 | 0.273212 | none |
| S_e6 | 43 | 4 | 37.214561 | 2 | 0.454793 | 0.034206 | none |
| S_e6 | 43 | 5 | 36.149609 | 2 | 0.454793 | 0.000099 | none |
| S_e6 | 43 | 6 | 36.019894 | 2 | 0.454793 | 0.000063 | none |
| S_e6 | 43 | 7 | 35.716963 | 2 | 0.454793 | 0.000069 | none |
| S_e6 | 43 | 8 | 35.856250 | 2 | 0.454793 | 0.000104 | none |
| S_e6 | 43 | 9 | 35.923727 | 2 | 0.454793 | 0.000083 | none |

### Extra-symbol alignment ablation

For nonzero extra-plane counts, each secondary symbol row is reversed across the same sample coordinates before decoding. This preserves each stage's symbol counts while breaking its coordinate alignment; the ordinary prefix and SI stay fixed.

| Method | Seed | Actual sample WMAPE % | Reversed-extra WMAPE % | Change (percentage points) |
|---|---:|---:|---:|---:|
| O | 43 | — | — | — |
| S_e0 | 43 | 36.298751 | — | — |
| S_e1 | 43 | 36.376404 | 97.134620 | 60.758216 |
| S_e3 | 43 | 35.687271 | 96.906068 | 61.218797 |
| S_e6 | 43 | 35.923727 | 98.043329 | 62.119602 |

### Acquisition and final-fit summary

The acquisition measurements above describe the old model's sample stream. The RD curves and stage WMAPE below describe the newly fitted three-plane S codec.

| Method | Seed | Final acquisition WMAPE % | Sample prior b/full-gradient-float | Sample rANS b/full-gradient-float | Extra rANS b/full-gradient-float | Sample overhead b/full-gradient-float | Final S curve flags |
|---|---:|---:|---:|---:|---:|---:|---|
| O | 43 | — | — | — | — | — | none; zero symbol errors |
| S_e0 | 43 | 36.298751 | 0.013660 | 0.018128 | 0.000000 | 0.005882 | none; zero symbol errors |
| S_e1 | 43 | 36.376404 | 0.014280 | 0.018759 | 0.000631 | 0.005882 | none; zero symbol errors |
| S_e3 | 43 | 35.687271 | 0.014300 | 0.018764 | 0.000637 | 0.005882 | none; zero symbol errors |
| S_e6 | 43 | 35.923727 | 0.014280 | 0.018767 | 0.000640 | 0.005882 | none; zero symbol errors |

## Matched fit-seed comparisons

These individual gaps are diagnostics; aggregate comparisons use mean RD curves above.

| Variant | Seed | Full-SI rate change versus same-seed O % |
|---|---:|---:|
| S_e0 | 43 | +19.552750 |
| S_e1 | 43 | +15.520975 |
| S_e3 | 43 | +10.903131 |
| S_e6 | 43 | +19.200980 |
