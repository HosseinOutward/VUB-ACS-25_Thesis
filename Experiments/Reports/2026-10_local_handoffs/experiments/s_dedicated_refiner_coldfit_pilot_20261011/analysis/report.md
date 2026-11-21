# Practical S dedicated-refiner sweep versus O

COMPLETE: {'O': [43], 'S_e0': [43], 'S_e1': [43], 'S_e3': [43]}

Fixed SVHN client 0, round 5; trace/starting seed 43; fit/sample seeds vary. One trained round, no frozen window.
All methods use the same retained starting weights and 150 decoder-visible SI columns. O uses the full current target; S fits decoded LWZQ samples only.
S uses 200,000 positions, 3 ordinary planes plus the declared extra planes, 28 epochs, LR 0.0006807383623518464, tau 0.3, batch 7500.
Sample symbols are rANS compressed with the retained model before fitting S; all acquisition bytes are charged from stage 1. Normalization and sample coordinates are transmitted metadata.
Model distribution and prior availability retain O's existing assumption. Native transport is full-SI rANS for both O and S.
The starting three-plane prefix stays fixed and deterministic during acquisition-refiner training. Only the independent secondary network is fitted on the same baseline gradient used to train the starting model, with acquisition settings 140 epochs, LR 0.0028364098431326932, tau 5.5, lr_step 43, batch 6250, and hard decoder inputs. Existing candidate/repeat selection remains unchanged; these settings do not imply independent cold restarts. S then fits only three ordinary planes on decoded samples using the distinct final-S settings above. Refiner fitting never uses the current raw target.
Quantizer and conditional-prior fitting are separate; fitted priors use the ordinary warm schedule. No frozen-prior refit is measured.
Trim independently to the best 1/1 seeds per method by full-SI rANS equal-distortion gap against the mean O curve from all available O seeds; lower is better. The completed five-seed study uses all five O seeds as the reference.
Per-method ranking intervals (WMAPE dB): {'O': [-8.52041502175781, -2.8566515446830816], 'S_e0': [-8.054607013652005, -3.277873650467122], 'S_e1': [-8.517929667803415, -3.152672732779524], 'S_e3': [-7.288949338097153, -3.3689683084305715]}.
Ranking intervals show each method's shared distortion span with the all-O mean curve; individual gaps use each pair's shared span. Aggregate matrix entries use each pair's shared distortion interval.
Unrankable curves are flagged; insufficient valid curves leave a trimmed method unavailable. Missing comparisons are —, without extrapolation.
Client exclusions: none; with/without symmetric client exclusions identical, 1/1 retained. Fit-seed trimming is separate selection per method against the all-O mean, not a matched-seed population estimate.
Average cumulative rates and raw WMAPE before conversion to dB and curve comparisons. Every reverse matrix entry is recomputed; negative favors the row.

| Method | Seed | Full-SI gap vs all-O mean (%) | Selected | Reason |
|---|---:|---:|---|---|
| O | 43 | 0.0 | True | retained |
| S_e0 | 43 | 19.55275045676981 | True | retained |
| S_e1 | 43 | 17.18621954833874 | True | retained |
| S_e3 | 43 | 32.59684150963353 | True | retained |

## untrimmed

Full-SI rANS (primary):

```text
                     O       S_e0       S_e1       S_e3
          O     +0.000    -16.355    -14.666    -24.583
       S_e0    +19.553     +0.000     +1.035     -8.467
       S_e1    +17.186     -1.025     +0.000     -9.099
       S_e3    +32.597     +9.250    +10.010     +0.000
```

Native transport:

```text
                     O       S_e0       S_e1       S_e3
          O     +0.000    -16.355    -14.666    -24.583
       S_e0    +19.553     +0.000     +1.035     -8.467
       S_e1    +17.186     -1.025     +0.000     -9.099
       S_e3    +32.597     +9.250    +10.010     +0.000
```

| Method | Stage | Marginal | Joint prior | Temporal prior | Full-SI prior | Native rANS | Temporal rANS | Full-SI rANS | WMAPE dB (raw %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| O | 1 | — | 0.251859 | — | 0.243858 | 0.248873 | — | 0.248873 | -2.856652 (71.972638%) |
| O | 2 | — | 0.436843 | — | 0.414024 | 0.419259 | — | 0.419259 | -5.070811 (55.777553%) |
| O | 3 | 1.519806 | 0.733659 | — | 0.700296 | 0.706208 | — | 0.706208 | -8.520415 (37.495509%) |
| S_e0 | 1 | — | 0.370531 | — | 0.353607 | 0.363238 | — | 0.363238 | -3.277874 (68.565606%) |
| S_e0 | 2 | — | 0.615536 | — | 0.484162 | 0.494217 | — | 0.494217 | -4.685256 (58.309215%) |
| S_e0 | 3 | 1.707201 | 0.948765 | — | 0.733376 | 0.743831 | — | 0.743831 | -8.054607 (39.561218%) |
| S_e1 | 1 | — | 0.362669 | — | 0.343312 | 0.352907 | — | 0.352907 | -3.152673 (69.561088%) |
| S_e1 | 2 | — | 0.623136 | — | 0.486143 | 0.495934 | — | 0.495934 | -4.683176 (58.323178%) |
| S_e1 | 3 | 1.665714 | 0.970129 | — | 0.745525 | 0.755624 | — | 0.755624 | -8.517930 (37.506239%) |
| S_e3 | 1 | — | 0.398582 | — | 0.377213 | 0.386847 | — | 0.386847 | -3.368968 (67.850271%) |
| S_e3 | 2 | — | 0.620059 | — | 0.494871 | 0.504766 | — | 0.504766 | -4.364801 (60.500636%) |
| S_e3 | 3 | 1.868165 | 0.963694 | — | 0.756334 | 0.766608 | — | 0.766608 | -7.288949 (43.206843%) |

## trimmed

Full-SI rANS (primary):

```text
                     O       S_e0       S_e1       S_e3
          O     +0.000    -16.355    -14.666    -24.583
       S_e0    +19.553     +0.000     +1.035     -8.467
       S_e1    +17.186     -1.025     +0.000     -9.099
       S_e3    +32.597     +9.250    +10.010     +0.000
```

Native transport:

```text
                     O       S_e0       S_e1       S_e3
          O     +0.000    -16.355    -14.666    -24.583
       S_e0    +19.553     +0.000     +1.035     -8.467
       S_e1    +17.186     -1.025     +0.000     -9.099
       S_e3    +32.597     +9.250    +10.010     +0.000
```

| Method | Stage | Marginal | Joint prior | Temporal prior | Full-SI prior | Native rANS | Temporal rANS | Full-SI rANS | WMAPE dB (raw %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| O | 1 | — | 0.251859 | — | 0.243858 | 0.248873 | — | 0.248873 | -2.856652 (71.972638%) |
| O | 2 | — | 0.436843 | — | 0.414024 | 0.419259 | — | 0.419259 | -5.070811 (55.777553%) |
| O | 3 | 1.519806 | 0.733659 | — | 0.700296 | 0.706208 | — | 0.706208 | -8.520415 (37.495509%) |
| S_e0 | 1 | — | 0.370531 | — | 0.353607 | 0.363238 | — | 0.363238 | -3.277874 (68.565606%) |
| S_e0 | 2 | — | 0.615536 | — | 0.484162 | 0.494217 | — | 0.494217 | -4.685256 (58.309215%) |
| S_e0 | 3 | 1.707201 | 0.948765 | — | 0.733376 | 0.743831 | — | 0.743831 | -8.054607 (39.561218%) |
| S_e1 | 1 | — | 0.362669 | — | 0.343312 | 0.352907 | — | 0.352907 | -3.152673 (69.561088%) |
| S_e1 | 2 | — | 0.623136 | — | 0.486143 | 0.495934 | — | 0.495934 | -4.683176 (58.323178%) |
| S_e1 | 3 | 1.665714 | 0.970129 | — | 0.745525 | 0.755624 | — | 0.755624 | -8.517930 (37.506239%) |
| S_e3 | 1 | — | 0.398582 | — | 0.377213 | 0.386847 | — | 0.386847 | -3.368968 (67.850271%) |
| S_e3 | 2 | — | 0.620059 | — | 0.494871 | 0.504766 | — | 0.504766 | -4.364801 (60.500636%) |
| S_e3 | 3 | 1.868165 | 0.963694 | — | 0.756334 | 0.766608 | — | 0.766608 | -7.288949 (43.206843%) |

## Acquisition and stage diagnostics

Sample rates include all acquisition planes and are already included in stage rates. Extra-plane stream growth and included stream overhead are shown separately.

The acquisition table reports every hard-decoded LWZQ stage before the replacement S fit. Occupancy and empirical entropy use the transmitted hard symbols; conditional prior cost is converted to bits per sampled symbol.

| Method | Seed | Stage | Raw WMAPE % | Occupied bins | Empirical entropy | H(stage | prefix, earlier extras) | Conditional prior | Flag |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| O | 43 | — | — | — | — | — | — | acquisition diagnostics unavailable |
| S_e0 | 43 | 1 | 69.804542 | 2 | 0.622433 | — | 0.365829 | none |
| S_e0 | 43 | 2 | 58.413543 | 2 | 0.653282 | — | 0.124682 | none |
| S_e0 | 43 | 3 | 36.298751 | 2 | 0.508111 | — | 0.273212 | none |
| S_e1 | 43 | 1 | 69.804542 | 2 | 0.622433 | — | 0.365829 | none |
| S_e1 | 43 | 2 | 58.413543 | 2 | 0.653282 | — | 0.124682 | none |
| S_e1 | 43 | 3 | 36.298751 | 2 | 0.508111 | — | 0.273212 | none |
| S_e1 | 43 | 4 | 35.054898 | 2 | 0.586878 | 0.029421 | 0.021920 | none |
| S_e3 | 43 | 1 | 69.804542 | 2 | 0.622433 | — | 0.365829 | none |
| S_e3 | 43 | 2 | 58.413543 | 2 | 0.653282 | — | 0.124682 | none |
| S_e3 | 43 | 3 | 36.298751 | 2 | 0.508111 | — | 0.273212 | none |
| S_e3 | 43 | 4 | 36.605902 | 2 | 0.511924 | 0.000398 | 0.000716 | none |
| S_e3 | 43 | 5 | 35.004466 | 2 | 0.630022 | 0.029666 | 0.020276 | none |
| S_e3 | 43 | 6 | 30.830558 | 2 | 0.503405 | 0.186957 | 0.117415 | none |

### Final-extra-stage counterfactuals

These ablations affect only the final extra-symbol stage, so they do not isolate the aggregate contribution of all extra stages. The prefix-preserving shuffle permutes that row only within exact discrete prefix and earlier-extra contexts, retaining within-context counts but breaking alignment with continuous SI. The prior-mode counterfactual replaces that final transmitted symbol with the fitted decoder prior's argmax conditioned on SI and earlier symbols. It measures reliance on the final transmitted symbol while also changing decoder inputs; neither is an RD-optimality claim.

| Method | Seed | Actual sample WMAPE % | Final-stage prefix-conditioned shuffle % | Final-stage prior-mode % |
|---|---:|---:|---:|---:|
| O | 43 | — | — | — |
| S_e0 | 43 | 36.298751 | — | — |
| S_e1 | 43 | 35.054898 | 37.096031 | 36.485725 |
| S_e3 | 43 | 30.830558 | 37.132008 | 35.088683 |

### Acquisition and final-fit summary

The acquisition measurements above describe the old model's sample stream. The RD curves and stage WMAPE below describe the newly fitted three-plane S codec.

| Method | Seed | Final acquisition WMAPE % | Sample prior b/full-gradient-float | Sample rANS b/full-gradient-float | Extra rANS b/full-gradient-float | Sample overhead b/full-gradient-float | Final S curve flags |
|---|---:|---:|---:|---:|---:|---:|---|
| O | 43 | — | — | — | — | — | none; zero symbol errors |
| S_e0 | 43 | 36.298751 | 0.013660 | 0.018128 | 0.000000 | 0.005882 | none; zero symbol errors |
| S_e1 | 43 | 35.054898 | 0.014052 | 0.018517 | 0.000389 | 0.005882 | none; zero symbol errors |
| S_e3 | 43 | 30.830558 | 0.016136 | 0.020570 | 0.002443 | 0.005882 | none; zero symbol errors |

## Matched fit-seed comparisons

These individual gaps are diagnostics; aggregate comparisons use mean RD curves above.

| Variant | Seed | Full-SI rate change versus same-seed O % |
|---|---:|---:|
| S_e0 | 43 | +19.552750 |
| S_e1 | 43 | +17.186220 |
| S_e3 | 43 | +32.596842 |
