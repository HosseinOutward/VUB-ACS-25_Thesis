# Practical S dedicated-refiner sweep versus O

COMPLETE: {'O': [43], 'current_e1_mse_n1800000': [43], 'current_e1_mse_n2400000': [43]}

Fixed SVHN client 0, round 5; trace/starting seed 43; fit/sample seeds vary. One trained round, no frozen window.
All methods use the same retained starting weights and 150 decoder-visible SI columns. O uses the full current target; S fits decoded LWZQ samples only.
S uses per-case budget overrides (global default 3,600,000), 3 ordinary planes plus the declared extra planes, 28 epochs, LR 0.0006807383623518464, tau 0.3, batch 7500.
Sample symbols are rANS compressed with the retained model before fitting S; all acquisition bytes are charged from stage 1. Normalization and sample coordinates are transmitted metadata.
Budget variants use 1,800,000, 2,400,000 sampled positions. Each size uses the configured coordinate seed with an independent no-replacement draw; these subsets are not guaranteed to be nested.
Model distribution and prior availability retain O's existing assumption. Native transport is full-SI rANS for both O and S.
Primary pilot comparison is each S curve against the fresh paired O/seed43 curve, using full-vector full-SI rANS rates with all sample acquisition and metadata cost included. Sample WMAPE is a diagnostic only.
The starting three-plane prefix stays fixed and deterministic during acquisition-refiner training. Only the independent secondary network is fitted on the same baseline gradient used to train the starting model, with acquisition settings 140 epochs, LR 0.0028364098431326932, tau 5.5, lr_step 43, batch 6250, and hard decoder inputs. Existing candidate/repeat selection remains unchanged; these settings do not imply independent cold restarts. S then fits only three ordinary planes on decoded samples using the distinct final-S settings above. Refiner fitting never uses the current raw target.
Variant-mode pilot: current_e1_mse. Acquisition MSE/MAE applies only to the baseline-only refiner fit; MAE is normalized absolute error scaled by 2, not the exact raw WMAPE objective. Every replacement S fit remains on decoded sample labels with the same final-S schedule.
Variant definitions: current_e1_mse = current refiner + MSE; current_e1_mae = current refiner + normalized absolute error; residual_e1_mse = residual anchor + MSE; residual_e1_mae = residual anchor + normalized absolute error.
Quantizer and conditional-prior fitting are separate; fitted priors use the ordinary warm schedule. No frozen-prior refit is measured.
Trim independently to the best 1/1 seeds per method by full-SI rANS equal-distortion gap against the mean O curve from all available O seeds; lower is better. The completed five-seed study uses all five O seeds as the reference.
Per-method ranking intervals (WMAPE dB): {'O': [-8.52041502175781, -2.8566515446830816], 'current_e1_mse_n1800000': [-8.32596788915283, -3.986959886626948], 'current_e1_mse_n2400000': [-8.26114518808275, -4.3992080963757605]}.
Ranking intervals show each method's shared distortion span with the all-O mean curve; individual gaps use each pair's shared span. Aggregate matrix entries use each pair's shared distortion interval.
Unrankable curves are flagged; insufficient valid curves leave a trimmed method unavailable. Missing comparisons are —, without extrapolation.
Client exclusions: none; with/without symmetric client exclusions identical, 1/1 retained. Fit-seed trimming is separate selection per method against the all-O mean, not a matched-seed population estimate.
Average cumulative rates and raw WMAPE before conversion to dB and curve comparisons. Every reverse matrix entry is recomputed; negative favors the row.

| Method | Seed | Full-SI gap vs all-O mean (%) | Selected | Reason |
|---|---:|---:|---|---|
| O | 43 | 0.0 | True | retained |
| current_e1_mse_n1800000 | 43 | 19.84398242054091 | True | retained |
| current_e1_mse_n2400000 | 43 | 19.431992593541395 | True | retained |

## untrimmed

Full-SI rANS (primary):

```text
                     O current_e1_mse_n1800000 current_e1_mse_n2400000
          O     +0.000    -16.558    -16.270
current_e1_mse_n1800000    +19.844     +0.000     +0.177
current_e1_mse_n2400000    +19.432     -0.177     +0.000
```

Native transport:

```text
                     O current_e1_mse_n1800000 current_e1_mse_n2400000
          O     +0.000    -16.558    -16.270
current_e1_mse_n1800000    +19.844     +0.000     +0.177
current_e1_mse_n2400000    +19.432     -0.177     +0.000
```

| Method | Stage | Marginal | Joint prior | Temporal prior | Full-SI prior | Native rANS | Temporal rANS | Full-SI rANS | WMAPE dB (raw %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| O | 1 | — | 0.251859 | — | 0.243858 | 0.248873 | — | 0.248873 | -2.856652 (71.972638%) |
| O | 2 | — | 0.436843 | — | 0.414024 | 0.419259 | — | 0.419259 | -5.070811 (55.777553%) |
| O | 3 | 1.519806 | 0.733659 | — | 0.700296 | 0.706208 | — | 0.706208 | -8.520415 (37.495509%) |
| current_e1_mse_n1800000 | 1 | — | 0.412080 | — | 0.407188 | 0.416518 | — | 0.416518 | -3.986960 (63.190531%) |
| current_e1_mse_n1800000 | 2 | — | 0.582348 | — | 0.528863 | 0.538789 | — | 0.538789 | -5.162434 (55.192278%) |
| current_e1_mse_n1800000 | 3 | 1.828326 | 0.868829 | — | 0.773506 | 0.784217 | — | 0.784217 | -8.325968 (38.344370%) |
| current_e1_mse_n2400000 | 1 | — | 0.480446 | — | 0.461261 | 0.470930 | — | 0.470930 | -4.399208 (60.261452%) |
| current_e1_mse_n2400000 | 2 | — | 0.596661 | — | 0.543699 | 0.553560 | — | 0.553560 | -5.180462 (55.077840%) |
| current_e1_mse_n2400000 | 3 | 1.975611 | 0.818720 | — | 0.746460 | 0.756835 | — | 0.756835 | -8.261145 (38.631604%) |

## trimmed

Full-SI rANS (primary):

```text
                     O current_e1_mse_n1800000 current_e1_mse_n2400000
          O     +0.000    -16.558    -16.270
current_e1_mse_n1800000    +19.844     +0.000     +0.177
current_e1_mse_n2400000    +19.432     -0.177     +0.000
```

Native transport:

```text
                     O current_e1_mse_n1800000 current_e1_mse_n2400000
          O     +0.000    -16.558    -16.270
current_e1_mse_n1800000    +19.844     +0.000     +0.177
current_e1_mse_n2400000    +19.432     -0.177     +0.000
```

| Method | Stage | Marginal | Joint prior | Temporal prior | Full-SI prior | Native rANS | Temporal rANS | Full-SI rANS | WMAPE dB (raw %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| O | 1 | — | 0.251859 | — | 0.243858 | 0.248873 | — | 0.248873 | -2.856652 (71.972638%) |
| O | 2 | — | 0.436843 | — | 0.414024 | 0.419259 | — | 0.419259 | -5.070811 (55.777553%) |
| O | 3 | 1.519806 | 0.733659 | — | 0.700296 | 0.706208 | — | 0.706208 | -8.520415 (37.495509%) |
| current_e1_mse_n1800000 | 1 | — | 0.412080 | — | 0.407188 | 0.416518 | — | 0.416518 | -3.986960 (63.190531%) |
| current_e1_mse_n1800000 | 2 | — | 0.582348 | — | 0.528863 | 0.538789 | — | 0.538789 | -5.162434 (55.192278%) |
| current_e1_mse_n1800000 | 3 | 1.828326 | 0.868829 | — | 0.773506 | 0.784217 | — | 0.784217 | -8.325968 (38.344370%) |
| current_e1_mse_n2400000 | 1 | — | 0.480446 | — | 0.461261 | 0.470930 | — | 0.470930 | -4.399208 (60.261452%) |
| current_e1_mse_n2400000 | 2 | — | 0.596661 | — | 0.543699 | 0.553560 | — | 0.553560 | -5.180462 (55.077840%) |
| current_e1_mse_n2400000 | 3 | 1.975611 | 0.818720 | — | 0.746460 | 0.756835 | — | 0.756835 | -8.261145 (38.631604%) |

## Acquisition and stage diagnostics

Sample rates include all acquisition planes and are already included in stage rates. Extra-plane stream growth and included stream overhead are shown separately.

The acquisition table reports every hard-decoded LWZQ stage before the replacement S fit. Occupancy and empirical entropy use the transmitted hard symbols; conditional prior cost is converted to bits per sampled symbol.

| Method | Seed | Stage | Raw WMAPE % | Occupied bins | Empirical entropy | H(stage | prefix, earlier extras) | Conditional prior | Flag |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| O | 43 | — | — | — | — | — | — | acquisition diagnostics unavailable |
| current_e1_mse_n1800000 | 43 | 1 | 70.056414 | 2 | 0.621886 | — | 0.366018 | none |
| current_e1_mse_n1800000 | 43 | 2 | 58.743528 | 2 | 0.653333 | — | 0.123271 | none |
| current_e1_mse_n1800000 | 43 | 3 | 36.434136 | 2 | 0.508040 | — | 0.275575 | none |
| current_e1_mse_n1800000 | 43 | 4 | 35.159293 | 2 | 0.584948 | 0.028181 | 0.021420 | none |
| current_e1_mse_n2400000 | 43 | 1 | 70.104790 | 2 | 0.621755 | — | 0.366107 | none |
| current_e1_mse_n2400000 | 43 | 2 | 58.733965 | 2 | 0.653542 | — | 0.123281 | none |
| current_e1_mse_n2400000 | 43 | 3 | 36.453118 | 2 | 0.507942 | — | 0.275481 | none |
| current_e1_mse_n2400000 | 43 | 4 | 35.172089 | 2 | 0.585109 | 0.028244 | 0.021442 | none |

### Final-extra-stage counterfactuals

These ablations affect only the final extra-symbol stage, so they do not isolate the aggregate contribution of all extra stages. The prefix-preserving shuffle permutes that row only within exact discrete prefix and earlier-extra contexts, retaining within-context counts but breaking alignment with continuous SI. The prior-mode counterfactual replaces that final transmitted symbol with the fitted decoder prior's argmax conditioned on SI and earlier symbols. It measures reliance on the final transmitted symbol while also changing decoder inputs; neither is an RD-optimality claim.

| Method | Seed | Actual sample WMAPE % | Final-stage prefix-conditioned shuffle % | Final-stage prior-mode % |
|---|---:|---:|---:|---:|
| O | 43 | — | — | — |
| current_e1_mse_n1800000 | 43 | 35.159293 | 37.101049 | 36.542542 |
| current_e1_mse_n2400000 | 43 | 35.172089 | 37.113702 | 36.555078 |

### Acquisition and final-fit summary

The acquisition measurements above describe the old model's sample stream. The RD curves and stage WMAPE below describe the newly fitted three-plane S codec.

| Method | Seed | Final acquisition WMAPE % | Sample prior b/full-gradient-float | Sample rANS b/full-gradient-float | Extra rANS b/full-gradient-float | Sample overhead b/full-gradient-float | Final S curve flags |
|---|---:|---:|---:|---:|---:|---:|---|
| O | 43 | — | — | — | — | — | none; zero symbol errors |
| current_e1_mse_n1800000 | 43 | 35.159293 | 0.126575 | 0.131124 | 0.003417 | 0.005882 | none; zero symbol errors |
| current_e1_mse_n2400000 | 43 | 35.172089 | 0.168772 | 0.173361 | 0.004566 | 0.005882 | none; zero symbol errors |

## Matched fit-seed comparisons

These individual gaps are diagnostics; aggregate comparisons use mean RD curves above.

| Variant | Seed | Full-SI rate change versus same-seed O % |
|---|---:|---:|
| current_e1_mse_n1800000 | 43 | +19.843982 |
| current_e1_mse_n2400000 | 43 | +19.431993 |
