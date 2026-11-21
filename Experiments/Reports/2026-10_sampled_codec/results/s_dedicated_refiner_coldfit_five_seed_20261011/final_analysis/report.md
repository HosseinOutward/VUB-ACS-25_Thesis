# Practical S dedicated-refiner sweep versus O

COMPLETE: {'O': [43, 44, 45, 46, 47], 'S_e0': [43, 44, 45, 46, 47], 'S_e1': [43, 44, 45, 46, 47], 'S_e2': [43, 44, 45, 46, 47], 'S_e3': [43, 44, 45, 46, 47], 'S_e6': [43, 44, 45, 46, 47]}

Fixed SVHN client 0, round 5; trace/starting seed 43; fit/sample seeds vary. One trained round, no frozen window.
All methods use the same retained starting weights and 150 decoder-visible SI columns. O uses the full current target; S fits decoded LWZQ samples only.
S uses 3,600,000 positions, 3 ordinary planes plus the declared extra planes, 28 epochs, LR 0.0006807383623518464, tau 0.3, batch 7500.
Sample symbols are rANS compressed with the retained model before fitting S; all acquisition bytes are charged from stage 1. Normalization and sample coordinates are transmitted metadata.
Model distribution and prior availability retain O's existing assumption. Native transport is full-SI rANS for both O and S.
The starting three-plane prefix stays fixed and deterministic during acquisition-refiner training. Only the independent secondary network is fitted on the same baseline gradient used to train the starting model, with acquisition settings 140 epochs, LR 0.0028364098431326932, tau 5.5, lr_step 43, batch 6250, and hard decoder inputs. Existing candidate/repeat selection remains unchanged; these settings do not imply independent cold restarts. S then fits only three ordinary planes on decoded samples using the distinct final-S settings above. Refiner fitting never uses the current raw target.
Quantizer and conditional-prior fitting are separate; fitted priors use the ordinary warm schedule. No frozen-prior refit is measured.
Trim independently to the best 3/5 seeds per method by full-SI rANS equal-distortion gap against the mean O curve from all available O seeds; lower is better. The completed five-seed study uses all five O seeds as the reference.
Per-method ranking intervals (WMAPE dB): {'O': [-6.143485429911042, -3.7935100227445484], 'S_e0': [-7.3445580100062235, -5.001395110124695], 'S_e1': [-7.3445580100062235, -5.178371219768593], 'S_e2': [-7.3445580100062235, -5.415410414878109], 'S_e3': [-7.3445580100062235, -5.1902578659742895], 'S_e6': [-7.3445580100062235, -5.375270608051607]}.
Ranking intervals show each method's shared distortion span with the all-O mean curve; individual gaps use each pair's shared span. Aggregate matrix entries use each pair's shared distortion interval.
Unrankable curves are flagged; insufficient valid curves leave a trimmed method unavailable. Missing comparisons are —, without extrapolation.
Client exclusions: none; with/without symmetric client exclusions identical, 1/1 retained. Fit-seed trimming is separate selection per method against the all-O mean, not a matched-seed population estimate.
Average cumulative rates and raw WMAPE before conversion to dB and curve comparisons. Every reverse matrix entry is recomputed; negative favors the row.

| Method | Seed | Full-SI gap vs all-O mean (%) | Selected | Reason |
|---|---:|---:|---|---|
| O | 43 | -5.423045036161626 | True | retained |
| O | 44 | 5.289741401379821 | False | worst RD seed |
| O | 45 | 3.1090345665568075 | False | worst RD seed |
| O | 46 | -4.44036816398437 | True | retained |
| O | 47 | -0.18486100666082345 | True | retained |
| S_e0 | 43 | 12.78182326654984 | False | worst RD seed |
| S_e0 | 44 | 12.226508341341445 | True | retained |
| S_e0 | 45 | 11.43225587659047 | True | retained |
| S_e0 | 46 | 11.985178739166058 | True | retained |
| S_e0 | 47 | 19.1795477749353 | False | worst RD seed |
| S_e1 | 43 | 10.651653604650383 | True | retained |
| S_e1 | 44 | 12.338064354115515 | True | retained |
| S_e1 | 45 | 23.051142458342056 | False | worst RD seed |
| S_e1 | 46 | 11.17747078406654 | True | retained |
| S_e1 | 47 | 19.54758438951982 | False | worst RD seed |
| S_e2 | 43 | 20.27407144148134 | True | retained |
| S_e2 | 44 | 56.256097329203854 | False | worst RD seed |
| S_e2 | 45 | — | False | unrankable stage curve or no shared span with all-O mean |
| S_e2 | 46 | 12.552694145750129 | True | retained |
| S_e2 | 47 | 13.425936164919252 | True | retained |
| S_e3 | 43 | 12.501102466249913 | True | retained |
| S_e3 | 44 | 14.752034307789694 | True | retained |
| S_e3 | 45 | 17.06382081523016 | True | retained |
| S_e3 | 46 | 20.042375637834095 | False | worst RD seed |
| S_e3 | 47 | — | False | unrankable stage curve or no shared span with all-O mean |
| S_e6 | 43 | 15.601073136175222 | True | retained |
| S_e6 | 44 | 35.07032353110107 | False | worst RD seed |
| S_e6 | 45 | 101.61184187712561 | False | worst RD seed |
| S_e6 | 46 | 23.949362462375106 | True | retained |
| S_e6 | 47 | 13.9197049033951 | True | retained |

## untrimmed

Full-SI rANS (primary):

```text
                     O       S_e0       S_e1       S_e2       S_e3       S_e6
          O     +0.000    -11.886    -13.252    -22.334    -16.898    -27.595
       S_e0    +13.489     +0.000     -0.824    -10.735     -5.172    -16.809
       S_e1    +15.277     +0.831     +0.000     -9.652     -4.460    -15.806
       S_e2    +28.757    +12.026    +10.684     +0.000     +5.851     -6.857
       S_e3    +20.334     +5.454     +4.668     -5.527     +0.000    -11.939
       S_e6    +38.111    +20.206    +18.774     +7.362    +13.557     +0.000
```

Native transport:

```text
                     O       S_e0       S_e1       S_e2       S_e3       S_e6
          O     +0.000    -11.886    -13.252    -22.334    -16.898    -27.595
       S_e0    +13.489     +0.000     -0.824    -10.735     -5.172    -16.809
       S_e1    +15.277     +0.831     +0.000     -9.652     -4.460    -15.806
       S_e2    +28.757    +12.026    +10.684     +0.000     +5.851     -6.857
       S_e3    +20.334     +5.454     +4.668     -5.527     +0.000    -11.939
       S_e6    +38.111    +20.206    +18.774     +7.362    +13.557     +0.000
```

| Method | Stage | Marginal | Joint prior | Temporal prior | Full-SI prior | Native rANS | Temporal rANS | Full-SI rANS | WMAPE dB (raw %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| O | 1 | — | 0.336600 | — | 0.315372 | 0.320513 | — | 0.320513 | -3.429478 (67.379236%) |
| O | 2 | — | 0.459648 | — | 0.424482 | 0.429816 | — | 0.429816 | -4.811072 (57.470689%) |
| O | 3 | 1.332573 | 0.672968 | — | 0.618361 | 0.624057 | — | 0.624057 | -7.344558 (42.931108%) |
| S_e0 | 1 | — | 0.501766 | — | 0.490445 | 0.500101 | — | 0.500101 | -4.884278 (56.988351%) |
| S_e0 | 2 | — | 0.607433 | — | 0.573474 | 0.583298 | — | 0.583298 | -5.830448 (51.106671%) |
| S_e0 | 3 | 1.764538 | 0.791990 | — | 0.737537 | 0.747778 | — | 0.747778 | -8.091083 (39.395431%) |
| S_e1 | 1 | — | 0.498884 | — | 0.493554 | 0.503127 | — | 0.503127 | -4.935138 (56.655634%) |
| S_e1 | 2 | — | 0.625860 | — | 0.585174 | 0.594940 | — | 0.594940 | -5.698168 (51.890947%) |
| S_e1 | 3 | 1.754012 | 0.811092 | — | 0.753136 | 0.763283 | — | 0.763283 | -8.610267 (37.109633%) |
| S_e2 | 1 | — | 0.568725 | — | 0.562946 | 0.572734 | — | 0.572734 | -5.022351 (56.089616%) |
| S_e2 | 2 | — | 0.705271 | — | 0.654984 | 0.664964 | — | 0.664964 | -5.597918 (52.493325%) |
| S_e2 | 3 | 2.030680 | 0.916355 | — | 0.836093 | 0.846490 | — | 0.846490 | -8.970019 (35.604021%) |
| S_e3 | 1 | — | 0.531732 | — | 0.525445 | 0.530709 | — | 0.530709 | -5.003005 (56.214679%) |
| S_e3 | 2 | — | 0.646041 | — | 0.604847 | 0.610307 | — | 0.610307 | -5.587964 (52.553517%) |
| S_e3 | 3 | 2.278025 | 0.852856 | — | 0.790076 | 0.796002 | — | 0.796002 | -8.461834 (37.749245%) |
| S_e6 | 1 | — | 0.663700 | — | 0.658417 | 0.664240 | — | 0.664240 | -5.167865 (55.157779%) |
| S_e6 | 2 | — | 0.761648 | — | 0.733862 | 0.739889 | — | 0.739889 | -6.057299 (49.789189%) |
| S_e6 | 3 | 2.247801 | 0.947624 | — | 0.905525 | 0.911956 | — | 0.911956 | -9.005562 (35.458627%) |

## trimmed

Full-SI rANS (primary):

```text
                     O       S_e0       S_e1       S_e2       S_e3       S_e6
          O     +0.000    -12.150    -11.461    -14.548    -14.071    -15.986
       S_e0    +13.831     +0.000     +0.879     -2.414     -2.183     -4.142
       S_e1    +12.945     -0.871     +0.000     -3.115     -3.119     -4.801
       S_e2    +17.024     +2.473     +3.215     +0.000     -0.040     -1.735
       S_e3    +16.376     +2.232     +3.219     +0.040     +0.000     -1.696
       S_e6    +19.027     +4.321     +5.043     +1.765     +1.725     +0.000
```

Native transport:

```text
                     O       S_e0       S_e1       S_e2       S_e3       S_e6
          O     +0.000    -12.150    -11.461    -14.548    -14.071    -15.986
       S_e0    +13.831     +0.000     +0.879     -2.414     -2.183     -4.142
       S_e1    +12.945     -0.871     +0.000     -3.115     -3.119     -4.801
       S_e2    +17.024     +2.473     +3.215     +0.000     -0.040     -1.735
       S_e3    +16.376     +2.232     +3.219     +0.040     +0.000     -1.696
       S_e6    +19.027     +4.321     +5.043     +1.765     +1.725     +0.000
```

| Method | Stage | Marginal | Joint prior | Temporal prior | Full-SI prior | Native rANS | Temporal rANS | Full-SI rANS | WMAPE dB (raw %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| O | 1 | — | 0.292310 | — | 0.285901 | 0.290949 | — | 0.290949 | -3.255679 (68.741036%) |
| O | 2 | — | 0.413419 | — | 0.393929 | 0.399170 | — | 0.399170 | -4.618776 (58.757216%) |
| O | 3 | 1.481469 | 0.677713 | — | 0.642499 | 0.648230 | — | 0.648230 | -7.762201 (40.915694%) |
| S_e0 | 1 | — | 0.490561 | — | 0.484108 | 0.493797 | — | 0.493797 | -4.853061 (57.193539%) |
| S_e0 | 2 | — | 0.589963 | — | 0.563287 | 0.573184 | — | 0.573184 | -5.816455 (51.189069%) |
| S_e0 | 3 | 1.735636 | 0.782686 | — | 0.732594 | 0.742941 | — | 0.742941 | -8.183905 (38.976670%) |
| S_e1 | 1 | — | 0.500311 | — | 0.495466 | 0.505044 | — | 0.505044 | -5.003553 (56.211137%) |
| S_e1 | 2 | — | 0.608613 | — | 0.578366 | 0.588137 | — | 0.588137 | -5.989336 (50.180296%) |
| S_e1 | 3 | 1.777743 | 0.787856 | — | 0.744217 | 0.754322 | — | 0.754322 | -8.662178 (36.888507%) |
| S_e2 | 1 | — | 0.511775 | — | 0.504295 | 0.514050 | — | 0.514050 | -4.887203 (56.969167%) |
| S_e2 | 2 | — | 0.623622 | — | 0.590977 | 0.600926 | — | 0.600926 | -5.847505 (51.006409%) |
| S_e2 | 3 | 1.935585 | 0.823597 | — | 0.771369 | 0.781743 | — | 0.781743 | -8.812422 (36.255919%) |
| S_e3 | 1 | — | 0.523974 | — | 0.517433 | 0.527250 | — | 0.527250 | -5.027468 (56.056581%) |
| S_e3 | 2 | — | 0.621819 | — | 0.591929 | 0.601945 | — | 0.601945 | -5.975455 (50.260549%) |
| S_e3 | 3 | 2.258416 | 0.818951 | — | 0.777570 | 0.788063 | — | 0.788063 | -8.739419 (36.561923%) |
| S_e6 | 1 | — | 0.539485 | — | 0.534997 | 0.544799 | — | 0.544799 | -5.041485 (55.966190%) |
| S_e6 | 2 | — | 0.636908 | — | 0.611497 | 0.621482 | — | 0.621482 | -5.982581 (50.219331%) |
| S_e6 | 3 | 2.143754 | 0.813163 | — | 0.777039 | 0.787442 | — | 0.787442 | -8.737748 (36.568958%) |

## Acquisition and stage diagnostics

Sample rates include all acquisition planes and are already included in stage rates. Extra-plane stream growth and included stream overhead are shown separately.

The acquisition table reports every hard-decoded LWZQ stage before the replacement S fit. Occupancy and empirical entropy use the transmitted hard symbols; conditional prior cost is converted to bits per sampled symbol.

| Method | Seed | Stage | Raw WMAPE % | Occupied bins | Empirical entropy | H(stage | prefix, earlier extras) | Conditional prior | Flag |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| O | 43 | — | — | — | — | — | — | acquisition diagnostics unavailable |
| O | 44 | — | — | — | — | — | — | acquisition diagnostics unavailable |
| O | 45 | — | — | — | — | — | — | acquisition diagnostics unavailable |
| O | 46 | — | — | — | — | — | — | acquisition diagnostics unavailable |
| O | 47 | — | — | — | — | — | — | acquisition diagnostics unavailable |
| S_e0 | 43 | 1 | 69.988573 | 2 | 0.621842 | — | 0.366307 | none |
| S_e0 | 43 | 2 | 58.642777 | 2 | 0.653658 | — | 0.123508 | none |
| S_e0 | 43 | 3 | 36.395144 | 2 | 0.508331 | — | 0.275625 | none |
| S_e0 | 44 | 1 | 69.943838 | 2 | 0.622748 | — | 0.366585 | none |
| S_e0 | 44 | 2 | 58.639849 | 2 | 0.653637 | — | 0.123943 | none |
| S_e0 | 44 | 3 | 36.389053 | 2 | 0.509137 | — | 0.275724 | none |
| S_e0 | 45 | 1 | 70.025825 | 2 | 0.622913 | — | 0.366690 | none |
| S_e0 | 45 | 2 | 58.680879 | 2 | 0.654114 | — | 0.123960 | none |
| S_e0 | 45 | 3 | 36.385215 | 2 | 0.509288 | — | 0.275614 | none |
| S_e0 | 46 | 1 | 70.014047 | 2 | 0.623078 | — | 0.366865 | none |
| S_e0 | 46 | 2 | 58.663189 | 2 | 0.654399 | — | 0.123959 | none |
| S_e0 | 46 | 3 | 36.376807 | 2 | 0.508351 | — | 0.275770 | none |
| S_e0 | 47 | 1 | 70.060084 | 2 | 0.622414 | — | 0.366581 | none |
| S_e0 | 47 | 2 | 58.742716 | 2 | 0.653524 | — | 0.123616 | none |
| S_e0 | 47 | 3 | 36.451024 | 2 | 0.508893 | — | 0.275501 | none |
| S_e1 | 43 | 1 | 69.988573 | 2 | 0.621842 | — | 0.366307 | none |
| S_e1 | 43 | 2 | 58.642777 | 2 | 0.653658 | — | 0.123508 | none |
| S_e1 | 43 | 3 | 36.395144 | 2 | 0.508331 | — | 0.275625 | none |
| S_e1 | 43 | 4 | 35.115167 | 2 | 0.585232 | 0.028384 | 0.021528 | none |
| S_e1 | 44 | 1 | 69.943838 | 2 | 0.622748 | — | 0.366585 | none |
| S_e1 | 44 | 2 | 58.639849 | 2 | 0.653637 | — | 0.123943 | none |
| S_e1 | 44 | 3 | 36.389053 | 2 | 0.509137 | — | 0.275724 | none |
| S_e1 | 44 | 4 | 32.094492 | 2 | 0.182649 | 0.085658 | 0.082447 | none |
| S_e1 | 45 | 1 | 70.025825 | 2 | 0.622913 | — | 0.366690 | none |
| S_e1 | 45 | 2 | 58.680879 | 2 | 0.654114 | — | 0.123960 | none |
| S_e1 | 45 | 3 | 36.385215 | 2 | 0.509288 | — | 0.275614 | none |
| S_e1 | 45 | 4 | 33.766131 | 2 | 0.283046 | 0.059850 | 0.059548 | none |
| S_e1 | 46 | 1 | 70.014047 | 2 | 0.623078 | — | 0.366865 | none |
| S_e1 | 46 | 2 | 58.663189 | 2 | 0.654399 | — | 0.123959 | none |
| S_e1 | 46 | 3 | 36.376807 | 2 | 0.508351 | — | 0.275770 | none |
| S_e1 | 46 | 4 | 31.660352 | 2 | 0.225440 | 0.158874 | 0.126476 | none |
| S_e1 | 47 | 1 | 70.060084 | 2 | 0.622414 | — | 0.366581 | none |
| S_e1 | 47 | 2 | 58.742716 | 2 | 0.653524 | — | 0.123616 | none |
| S_e1 | 47 | 3 | 36.451024 | 2 | 0.508893 | — | 0.275501 | none |
| S_e1 | 47 | 4 | 31.374032 | 2 | 0.203707 | 0.101335 | 0.097842 | none |
| S_e2 | 43 | 1 | 69.988573 | 2 | 0.621842 | — | 0.366307 | none |
| S_e2 | 43 | 2 | 58.642777 | 2 | 0.653658 | — | 0.123508 | none |
| S_e2 | 43 | 3 | 36.395144 | 2 | 0.508331 | — | 0.275625 | none |
| S_e2 | 43 | 4 | 34.179167 | 2 | 0.547307 | 0.053833 | 0.054309 | none |
| S_e2 | 43 | 5 | 30.380239 | 2 | 0.863579 | 0.262378 | 0.127835 | none |
| S_e2 | 44 | 1 | 69.943838 | 2 | 0.622748 | — | 0.366585 | none |
| S_e2 | 44 | 2 | 58.639849 | 2 | 0.653637 | — | 0.123943 | none |
| S_e2 | 44 | 3 | 36.389053 | 2 | 0.509137 | — | 0.275724 | none |
| S_e2 | 44 | 4 | 33.990935 | 2 | 0.805075 | 0.048210 | 0.038021 | none |
| S_e2 | 44 | 5 | 28.850207 | 2 | 0.997747 | 0.797827 | 0.834952 | none |
| S_e2 | 45 | 1 | 70.025825 | 2 | 0.622913 | — | 0.366690 | none |
| S_e2 | 45 | 2 | 58.680879 | 2 | 0.654114 | — | 0.123960 | none |
| S_e2 | 45 | 3 | 36.385215 | 2 | 0.509288 | — | 0.275614 | none |
| S_e2 | 45 | 4 | 34.499912 | 2 | 0.530101 | 0.037234 | 0.029143 | none |
| S_e2 | 45 | 5 | 31.008311 | 2 | 0.595851 | 0.261378 | 0.184784 | none |
| S_e2 | 46 | 1 | 70.014047 | 2 | 0.623078 | — | 0.366865 | none |
| S_e2 | 46 | 2 | 58.663189 | 2 | 0.654399 | — | 0.123959 | none |
| S_e2 | 46 | 3 | 36.376807 | 2 | 0.508351 | — | 0.275770 | none |
| S_e2 | 46 | 4 | 34.426394 | 2 | 0.144422 | 0.045461 | 0.047475 | none |
| S_e2 | 46 | 5 | 32.752063 | 2 | 0.453643 | 0.028661 | 0.021523 | none |
| S_e2 | 47 | 1 | 70.060084 | 2 | 0.622414 | — | 0.366581 | none |
| S_e2 | 47 | 2 | 58.742716 | 2 | 0.653524 | — | 0.123616 | none |
| S_e2 | 47 | 3 | 36.451024 | 2 | 0.508893 | — | 0.275501 | none |
| S_e2 | 47 | 4 | 33.503886 | 2 | 0.141550 | 0.057373 | 0.048818 | none |
| S_e2 | 47 | 5 | 30.186292 | 2 | 0.334355 | 0.062691 | 0.060668 | none |
| S_e3 | 43 | 1 | 69.988573 | 2 | 0.621842 | — | 0.366307 | none |
| S_e3 | 43 | 2 | 58.642777 | 2 | 0.653658 | — | 0.123508 | none |
| S_e3 | 43 | 3 | 36.395144 | 2 | 0.508331 | — | 0.275625 | none |
| S_e3 | 43 | 4 | 36.674000 | 2 | 0.509933 | 0.000371 | 0.000608 | none |
| S_e3 | 43 | 5 | 35.089157 | 2 | 0.629130 | 0.028602 | 0.019896 | none |
| S_e3 | 43 | 6 | 30.876815 | 2 | 0.503591 | 0.189476 | 0.119571 | none |
| S_e3 | 44 | 1 | 69.943838 | 2 | 0.622748 | — | 0.366585 | none |
| S_e3 | 44 | 2 | 58.639849 | 2 | 0.653637 | — | 0.123943 | none |
| S_e3 | 44 | 3 | 36.389053 | 2 | 0.509137 | — | 0.275724 | none |
| S_e3 | 44 | 4 | 36.426635 | 2 | 0.632307 | 0.005836 | 0.006086 | none |
| S_e3 | 44 | 5 | 34.807337 | 2 | 0.630084 | 0.028458 | 0.021993 | none |
| S_e3 | 44 | 6 | 34.760267 | 2 | 0.162561 | 0.000003 | 0.000089 | none |
| S_e3 | 45 | 1 | 70.025825 | 2 | 0.622913 | — | 0.366690 | none |
| S_e3 | 45 | 2 | 58.680879 | 2 | 0.654114 | — | 0.123960 | none |
| S_e3 | 45 | 3 | 36.385215 | 2 | 0.509288 | — | 0.275614 | none |
| S_e3 | 45 | 4 | 34.296174 | 2 | 0.529634 | 0.048367 | 0.040289 | none |
| S_e3 | 45 | 5 | 31.498563 | 2 | 0.150925 | 0.056520 | 0.055278 | none |
| S_e3 | 45 | 6 | 31.222812 | 2 | 0.553963 | 0.016809 | 0.017292 | none |
| S_e3 | 46 | 1 | 70.014047 | 2 | 0.623078 | — | 0.366865 | none |
| S_e3 | 46 | 2 | 58.663189 | 2 | 0.654399 | — | 0.123959 | none |
| S_e3 | 46 | 3 | 36.376807 | 2 | 0.508351 | — | 0.275770 | none |
| S_e3 | 46 | 4 | 33.065002 | 2 | 0.547435 | 0.071898 | 0.233748 | none |
| S_e3 | 46 | 5 | 33.083703 | 2 | 0.789589 | 0.000000 | 0.000106 | none |
| S_e3 | 46 | 6 | 33.082070 | 2 | 0.789589 | 0.000000 | 0.000050 | none |
| S_e3 | 47 | 1 | 70.060084 | 2 | 0.622414 | — | 0.366581 | none |
| S_e3 | 47 | 2 | 58.742716 | 2 | 0.653524 | — | 0.123616 | none |
| S_e3 | 47 | 3 | 36.451024 | 2 | 0.508893 | — | 0.275501 | none |
| S_e3 | 47 | 4 | 34.412132 | 2 | 0.779298 | 0.038415 | 0.028869 | none |
| S_e3 | 47 | 5 | 34.350839 | 2 | 0.443994 | 0.000117 | 0.000324 | none |
| S_e3 | 47 | 6 | 30.624951 | 2 | 0.393938 | 0.279059 | 0.121430 | none |
| S_e6 | 43 | 1 | 69.988573 | 2 | 0.621842 | — | 0.366307 | none |
| S_e6 | 43 | 2 | 58.642777 | 2 | 0.653658 | — | 0.123508 | none |
| S_e6 | 43 | 3 | 36.395144 | 2 | 0.508331 | — | 0.275625 | none |
| S_e6 | 43 | 4 | 36.870561 | 2 | 0.249359 | 0.000000 | 0.000146 | none |
| S_e6 | 43 | 5 | 35.267735 | 2 | 0.684283 | 0.028384 | 0.019897 | none |
| S_e6 | 43 | 6 | 34.613664 | 2 | 0.016236 | 0.005590 | 0.005745 | low entropy |
| S_e6 | 43 | 7 | 32.448816 | 2 | 0.131392 | 0.055692 | 0.055901 | none |
| S_e6 | 43 | 8 | 32.418263 | 2 | 0.012504 | 0.000960 | 0.001035 | low entropy |
| S_e6 | 43 | 9 | 32.404268 | 2 | 0.014404 | 0.000204 | 0.000256 | low entropy |
| S_e6 | 44 | 1 | 69.943838 | 2 | 0.622748 | — | 0.366585 | none |
| S_e6 | 44 | 2 | 58.639849 | 2 | 0.653637 | — | 0.123943 | none |
| S_e6 | 44 | 3 | 36.389053 | 2 | 0.509137 | — | 0.275724 | none |
| S_e6 | 44 | 4 | 36.565824 | 2 | 0.399326 | 0.000717 | 0.001157 | none |
| S_e6 | 44 | 5 | 36.532198 | 2 | 0.146589 | 0.000029 | 0.000129 | none |
| S_e6 | 44 | 6 | 34.829113 | 2 | 0.192116 | 0.028389 | 0.018302 | none |
| S_e6 | 44 | 7 | 27.494982 | 2 | 0.618824 | 0.346680 | 0.190639 | none |
| S_e6 | 44 | 8 | 26.661917 | 2 | 0.750501 | 0.018828 | 0.018777 | none |
| S_e6 | 44 | 9 | 25.747803 | 2 | 0.634765 | 0.168404 | 0.296494 | none |
| S_e6 | 45 | 1 | 70.025825 | 2 | 0.622913 | — | 0.366690 | none |
| S_e6 | 45 | 2 | 58.680879 | 2 | 0.654114 | — | 0.123960 | none |
| S_e6 | 45 | 3 | 36.385215 | 2 | 0.509288 | — | 0.275614 | none |
| S_e6 | 45 | 4 | 29.805061 | 2 | 0.763231 | 0.129236 | 0.115537 | none |
| S_e6 | 45 | 5 | 29.679916 | 2 | 0.029685 | 0.000000 | 0.000628 | low entropy |
| S_e6 | 45 | 6 | 27.282780 | 2 | 0.460515 | 0.168984 | 0.596812 | none |
| S_e6 | 45 | 7 | 27.355416 | 2 | 0.151556 | 0.007198 | 0.549987 | none |
| S_e6 | 45 | 8 | 26.281803 | 2 | 0.153331 | 0.037491 | 0.471235 | none |
| S_e6 | 45 | 9 | 26.251953 | 2 | 0.045419 | 0.015320 | 0.018254 | low entropy |
| S_e6 | 46 | 1 | 70.014047 | 2 | 0.623078 | — | 0.366865 | none |
| S_e6 | 46 | 2 | 58.663189 | 2 | 0.654399 | — | 0.123959 | none |
| S_e6 | 46 | 3 | 36.376807 | 2 | 0.508351 | — | 0.275770 | none |
| S_e6 | 46 | 4 | 35.279035 | 2 | 0.050419 | 0.028567 | 0.018654 | low entropy |
| S_e6 | 46 | 5 | 35.207744 | 2 | 0.123333 | 0.000000 | 0.000200 | none |
| S_e6 | 46 | 6 | 31.886467 | 2 | 0.505594 | 0.068530 | 0.072357 | none |
| S_e6 | 46 | 7 | 27.492685 | 2 | 0.412080 | 0.290405 | 0.146024 | none |
| S_e6 | 46 | 8 | 23.753444 | 2 | 0.859012 | 0.177094 | 0.122057 | none |
| S_e6 | 46 | 9 | 22.961037 | 2 | 0.561600 | 0.057605 | 0.066084 | none |
| S_e6 | 47 | 1 | 70.060084 | 2 | 0.622414 | — | 0.366581 | none |
| S_e6 | 47 | 2 | 58.742716 | 2 | 0.653524 | — | 0.123616 | none |
| S_e6 | 47 | 3 | 36.451024 | 2 | 0.508893 | — | 0.275501 | none |
| S_e6 | 47 | 4 | 32.232125 | 2 | 0.718628 | 0.085891 | 0.082786 | none |
| S_e6 | 47 | 5 | 32.076924 | 2 | 0.146497 | 0.000000 | 0.000038 | none |
| S_e6 | 47 | 6 | 31.575775 | 2 | 0.006950 | 0.002927 | 0.004042 | low entropy |
| S_e6 | 47 | 7 | 31.524271 | 2 | 0.000388 | 0.000050 | 0.000598 | low entropy |
| S_e6 | 47 | 8 | 31.513469 | 1 | -0.000000 | 0.000000 | 0.000000 | dead stage: one occupied bin |
| S_e6 | 47 | 9 | 31.536601 | 1 | -0.000000 | 0.000000 | 0.000000 | dead stage: one occupied bin |

### Final-extra-stage counterfactuals

These ablations affect only the final extra-symbol stage, so they do not isolate the aggregate contribution of all extra stages. The prefix-preserving shuffle permutes that row only within exact discrete prefix and earlier-extra contexts, retaining within-context counts but breaking alignment with continuous SI. The prior-mode counterfactual replaces that final transmitted symbol with the fitted decoder prior's argmax conditioned on SI and earlier symbols. It measures reliance on the final transmitted symbol while also changing decoder inputs; neither is an RD-optimality claim.

| Method | Seed | Actual sample WMAPE % | Final-stage prefix-conditioned shuffle % | Final-stage prior-mode % |
|---|---:|---:|---:|---:|
| O | 43 | — | — | — |
| O | 44 | — | — | — |
| O | 45 | — | — | — |
| O | 46 | — | — | — |
| O | 47 | — | — | — |
| S_e0 | 43 | 36.395144 | — | — |
| S_e0 | 44 | 36.389053 | — | — |
| S_e0 | 45 | 36.385215 | — | — |
| S_e0 | 46 | 36.376807 | — | — |
| S_e0 | 47 | 36.451024 | — | — |
| S_e1 | 43 | 35.115167 | 37.056237 | 36.504669 |
| S_e1 | 44 | 32.094492 | 39.865520 | 36.160850 |
| S_e1 | 45 | 33.766131 | 38.688903 | 36.469692 |
| S_e1 | 46 | 31.660352 | 39.516558 | 36.213434 |
| S_e1 | 47 | 31.374032 | 40.127915 | 36.036803 |
| S_e2 | 43 | 30.380239 | 36.085522 | 35.422774 |
| S_e2 | 44 | 28.850207 | 37.506126 | 34.202872 |
| S_e2 | 45 | 31.008311 | 35.960143 | 35.778380 |
| S_e2 | 46 | 32.752063 | 34.835752 | 34.170951 |
| S_e2 | 47 | 30.186292 | 35.213486 | 33.266947 |
| S_e3 | 43 | 30.876815 | 37.154355 | 35.170182 |
| S_e3 | 44 | 34.760267 | 34.760324 | 34.760963 |
| S_e3 | 45 | 31.222812 | 31.709749 | 31.671109 |
| S_e3 | 46 | 33.082070 | 33.082070 | 33.082068 |
| S_e3 | 47 | 30.624951 | 36.473518 | 36.008251 |
| S_e6 | 43 | 32.404268 | 32.406136 | 32.405108 |
| S_e6 | 44 | 25.747803 | 26.882691 | 26.868376 |
| S_e6 | 45 | 26.251953 | 26.338776 | 26.340485 |
| S_e6 | 46 | 22.961037 | 24.062345 | 24.057722 |
| S_e6 | 47 | 31.536601 | 31.536601 | 31.536601 |

### Acquisition and final-fit summary

The acquisition measurements above describe the old model's sample stream. The RD curves and stage WMAPE below describe the newly fitted three-plane S codec.

| Method | Seed | Final acquisition WMAPE % | Sample prior b/full-gradient-float | Sample rANS b/full-gradient-float | Extra rANS b/full-gradient-float | Sample overhead b/full-gradient-float | Final S curve flags |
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
| S_e1 | 43 | 35.115167 | 0.253369 | 0.258044 | 0.006883 | 0.005882 | none; zero symbol errors |
| S_e1 | 44 | 32.094492 | 0.273244 | 0.277750 | 0.026322 | 0.005882 | none; zero symbol errors |
| S_e1 | 45 | 33.766131 | 0.265875 | 0.270617 | 0.019181 | 0.005882 | none; zero symbol errors |
| S_e1 | 46 | 31.660352 | 0.287530 | 0.292190 | 0.040645 | 0.005882 | none; zero symbol errors |
| S_e1 | 47 | 31.374032 | 0.278022 | 0.282379 | 0.031131 | 0.005882 | none; zero symbol errors |
| S_e2 | 43 | 30.380239 | 0.305081 | 0.309776 | 0.058615 | 0.005882 | none; zero symbol errors |
| S_e2 | 44 | 28.850207 | 0.527759 | 0.531383 | 0.279955 | 0.005882 | none; zero symbol errors |
| S_e2 | 45 | 31.008311 | 0.315579 | 0.321568 | 0.070132 | 0.005882 | nonmonotone final S distortion |
| S_e2 | 46 | 32.752063 | 0.269024 | 0.273737 | 0.022192 | 0.005882 | none; zero symbol errors |
| S_e2 | 47 | 30.186292 | 0.281771 | 0.286608 | 0.035359 | 0.005882 | none; zero symbol errors |
| S_e3 | 43 | 30.876815 | 0.291537 | 0.296395 | 0.045234 | 0.005882 | none; zero symbol errors |
| S_e3 | 44 | 34.760267 | 0.255768 | 0.260309 | 0.008880 | 0.005882 | none; zero symbol errors |
| S_e3 | 45 | 31.222812 | 0.283039 | 0.287910 | 0.036474 | 0.005882 | none; zero symbol errors |
| S_e3 | 46 | 33.082070 | 0.322117 | 0.304291 | 0.052746 | 0.005882 | none; zero symbol errors |
| S_e3 | 47 | 30.624951 | 0.295016 | 0.299723 | 0.048475 | 0.005882 | nonmonotone final S distortion |
| S_e6 | 43 | 32.404268 | 0.273154 | 0.277878 | 0.026717 | 0.005882 | none; zero symbol errors |
| S_e6 | 44 | 25.747803 | 0.415887 | 0.417900 | 0.166471 | 0.005882 | none; zero symbol errors |
| S_e6 | 45 | 26.251953 | 0.810917 | 0.798790 | 0.547354 | 0.005882 | none; zero symbol errors |
| S_e6 | 46 | 22.961037 | 0.383762 | 0.388880 | 0.137335 | 0.005882 | none; zero symbol errors |
| S_e6 | 47 | 31.536601 | 0.274681 | 0.279294 | 0.028046 | 0.005882 | none; zero symbol errors |

## Matched fit-seed comparisons

These individual gaps are diagnostics; aggregate comparisons use mean RD curves above.

| Variant | Seed | Full-SI rate change versus same-seed O % |
|---|---:|---:|
| S_e0 | 43 | +15.929909 |
| S_e0 | 44 | +8.126524 |
| S_e0 | 45 | +9.543783 |
| S_e0 | 46 | +16.395390 |
| S_e0 | 47 | +19.555467 |
| S_e1 | 43 | +12.155133 |
| S_e1 | 44 | +8.611220 |
| S_e1 | 45 | +23.331927 |
| S_e1 | 46 | +13.825613 |
| S_e1 | 47 | +21.698570 |
| S_e2 | 43 | +21.745567 |
| S_e2 | 44 | +52.977875 |
| S_e2 | 45 | — |
| S_e2 | 46 | +14.291645 |
| S_e2 | 47 | +15.075675 |
| S_e3 | 43 | +13.569792 |
| S_e3 | 44 | +10.501913 |
| S_e3 | 45 | +15.578178 |
| S_e3 | 46 | +23.685962 |
| S_e3 | 47 | — |
| S_e6 | 43 | +18.645674 |
| S_e6 | 44 | +31.834141 |
| S_e6 | 45 | +103.981662 |
| S_e6 | 46 | +24.684789 |
| S_e6 | 47 | +16.252151 |
