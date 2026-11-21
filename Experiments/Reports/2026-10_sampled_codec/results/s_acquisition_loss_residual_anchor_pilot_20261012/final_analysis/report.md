# Practical S dedicated-refiner sweep versus O

COMPLETE: {'O': [43], 'S_e0': [43], 'current_e1_mse': [43], 'current_e1_mae': [43], 'residual_e1_mse': [43], 'residual_e1_mae': [43]}

Fixed SVHN client 0, round 5; trace/starting seed 43; fit/sample seeds vary. One trained round, no frozen window.
All methods use the same retained starting weights and 150 decoder-visible SI columns. O uses the full current target; S fits decoded LWZQ samples only.
S uses 3,600,000 positions, 3 ordinary planes plus the declared extra planes, 28 epochs, LR 0.0006807383623518464, tau 0.3, batch 7500.
Sample symbols are rANS compressed with the retained model before fitting S; all acquisition bytes are charged from stage 1. Normalization and sample coordinates are transmitted metadata.
Model distribution and prior availability retain O's existing assumption. Native transport is full-SI rANS for both O and S.
Primary pilot comparison is each S curve against the fresh paired O/seed43 curve, using full-vector full-SI rANS rates with all sample acquisition and metadata cost included. Sample WMAPE is a diagnostic only.
The starting three-plane prefix stays fixed and deterministic during acquisition-refiner training. Only the independent secondary network is fitted on the same baseline gradient used to train the starting model, with acquisition settings 140 epochs, LR 0.0028364098431326932, tau 5.5, lr_step 43, batch 6250, and hard decoder inputs. Existing candidate/repeat selection remains unchanged; these settings do not imply independent cold restarts. S then fits only three ordinary planes on decoded samples using the distinct final-S settings above. Refiner fitting never uses the current raw target.
Variant-mode pilot: current_e1_mse, current_e1_mae, residual_e1_mse, residual_e1_mae. Acquisition MSE/MAE applies only to the baseline-only refiner fit; MAE is normalized absolute error scaled by 2, not the exact raw WMAPE objective. Every replacement S fit remains on decoded sample labels with the same final-S schedule.
Variant definitions: current_e1_mse = current refiner + MSE; current_e1_mae = current refiner + normalized absolute error; residual_e1_mse = residual anchor + MSE; residual_e1_mae = residual anchor + normalized absolute error.
Quantizer and conditional-prior fitting are separate; fitted priors use the ordinary warm schedule. No frozen-prior refit is measured.
Trim independently to the best 1/1 seeds per method by full-SI rANS equal-distortion gap against the mean O curve from all available O seeds; lower is better. The completed five-seed study uses all five O seeds as the reference.
Per-method ranking intervals (WMAPE dB): {'O': [-8.52041502175781, -2.8566515446830816], 'S_e0': [-8.185409872600452, -4.953263763762081], 'current_e1_mse': [-8.52041502175781, -4.831635724432189], 'current_e1_mae': None, 'residual_e1_mse': [-8.52041502175781, -4.9457436452562895], 'residual_e1_mae': [-8.52041502175781, -5.07722501337928]}.
Ranking intervals show each method's shared distortion span with the all-O mean curve; individual gaps use each pair's shared span. Aggregate matrix entries use each pair's shared distortion interval.
Unrankable curves are flagged; insufficient valid curves leave a trimmed method unavailable. Missing comparisons are —, without extrapolation.
Client exclusions: none; with/without symmetric client exclusions identical, 1/1 retained. Fit-seed trimming is separate selection per method against the all-O mean, not a matched-seed population estimate.
Average cumulative rates and raw WMAPE before conversion to dB and curve comparisons. Every reverse matrix entry is recomputed; negative favors the row.

| Method | Seed | Full-SI gap vs all-O mean (%) | Selected | Reason |
|---|---:|---:|---|---|
| O | 43 | 0.0 | True | retained |
| S_e0 | 43 | 15.929909392160727 | True | retained |
| current_e1_mse | 43 | 12.155133040009396 | True | retained |
| current_e1_mae | 43 | — | False | unrankable stage curve or no shared span with all-O mean |
| residual_e1_mse | 43 | 12.865744932489697 | True | retained |
| residual_e1_mae | 43 | 13.199912730652063 | True | retained |

## untrimmed

Full-SI rANS (primary):

```text
                     O       S_e0 current_e1_mse current_e1_mae residual_e1_mse residual_e1_mae
          O     +0.000    -13.741    -10.838          —    -11.399    -11.661
       S_e0    +15.930     +0.000     +2.654          —     +1.857     +1.639
current_e1_mse    +12.155     -2.586     +0.000          —     -0.841     -1.366
current_e1_mae          —          —          —          —          —          —
residual_e1_mse    +12.866     -1.823     +0.848          —     +0.000     -0.563
residual_e1_mae    +13.200     -1.613     +1.385          —     +0.566     +0.000
```

Native transport:

```text
                     O       S_e0 current_e1_mse current_e1_mae residual_e1_mse residual_e1_mae
          O     +0.000    -13.741    -10.838          —    -11.399    -11.661
       S_e0    +15.930     +0.000     +2.654          —     +1.857     +1.639
current_e1_mse    +12.155     -2.586     +0.000          —     -0.841     -1.366
current_e1_mae          —          —          —          —          —          —
residual_e1_mse    +12.866     -1.823     +0.848          —     +0.000     -0.563
residual_e1_mae    +13.200     -1.613     +1.385          —     +0.566     +0.000
```

| Method | Stage | Marginal | Joint prior | Temporal prior | Full-SI prior | Native rANS | Temporal rANS | Full-SI rANS | WMAPE dB (raw %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| O | 1 | — | 0.251859 | — | 0.243858 | 0.248873 | — | 0.248873 | -2.856652 (71.972638%) |
| O | 2 | — | 0.436843 | — | 0.414024 | 0.419259 | — | 0.419259 | -5.070811 (55.777553%) |
| O | 3 | 1.519806 | 0.733659 | — | 0.700296 | 0.706208 | — | 0.706208 | -8.520415 (37.495509%) |
| S_e0 | 1 | — | 0.510142 | — | 0.499166 | 0.508979 | — | 0.508979 | -4.953264 (56.537527%) |
| S_e0 | 2 | — | 0.611665 | — | 0.578432 | 0.588432 | — | 0.588432 | -5.951896 (50.397058%) |
| S_e0 | 3 | 1.806259 | 0.785263 | — | 0.735543 | 0.745918 | — | 0.745918 | -8.185410 (38.969919%) |
| current_e1_mse | 1 | — | 0.484449 | — | 0.479023 | 0.488672 | — | 0.488672 | -4.831636 (57.334788%) |
| current_e1_mse | 2 | — | 0.609723 | — | 0.572923 | 0.582709 | — | 0.582709 | -5.954816 (50.380122%) |
| current_e1_mse | 3 | 1.848392 | 0.782971 | — | 0.729478 | 0.739549 | — | 0.739549 | -8.664644 (36.878039%) |
| current_e1_mae | 1 | — | 0.490729 | — | 0.488648 | 0.498022 | — | 0.498022 | -5.153031 (55.252055%) |
| current_e1_mae | 2 | — | 0.696215 | — | 0.612527 | 0.622062 | — | 0.622062 | -4.723408 (58.053657%) |
| current_e1_mae | 3 | 1.852618 | 0.904942 | — | 0.784244 | 0.794087 | — | 0.794087 | -9.311637 (34.230888%) |
| residual_e1_mse | 1 | — | 0.502761 | — | 0.496565 | 0.506296 | — | 0.506296 | -4.945744 (56.586498%) |
| residual_e1_mse | 2 | — | 0.592747 | — | 0.571343 | 0.581211 | — | 0.581211 | -5.911717 (50.630725%) |
| residual_e1_mse | 3 | 1.808349 | 0.764156 | — | 0.736135 | 0.746233 | — | 0.746233 | -8.611211 (37.105601%) |
| residual_e1_mae | 1 | — | 0.485347 | — | 0.483456 | 0.493147 | — | 0.493147 | -5.077225 (55.736379%) |
| residual_e1_mae | 2 | — | 0.622844 | — | 0.574351 | 0.584279 | — | 0.584279 | -6.011074 (50.054863%) |
| residual_e1_mae | 3 | 1.952904 | 0.848172 | — | 0.754101 | 0.764394 | — | 0.764394 | -8.529517 (37.456238%) |

## trimmed

Full-SI rANS (primary):

```text
                     O       S_e0 current_e1_mse residual_e1_mse residual_e1_mae
          O     +0.000    -13.741    -10.838    -11.399    -11.661
       S_e0    +15.930     +0.000     +2.654     +1.857     +1.639
current_e1_mse    +12.155     -2.586     +0.000     -0.841     -1.366
residual_e1_mse    +12.866     -1.823     +0.848     +0.000     -0.563
residual_e1_mae    +13.200     -1.613     +1.385     +0.566     +0.000
```

Native transport:

```text
                     O       S_e0 current_e1_mse residual_e1_mse residual_e1_mae
          O     +0.000    -13.741    -10.838    -11.399    -11.661
       S_e0    +15.930     +0.000     +2.654     +1.857     +1.639
current_e1_mse    +12.155     -2.586     +0.000     -0.841     -1.366
residual_e1_mse    +12.866     -1.823     +0.848     +0.000     -0.563
residual_e1_mae    +13.200     -1.613     +1.385     +0.566     +0.000
```

| Method | Stage | Marginal | Joint prior | Temporal prior | Full-SI prior | Native rANS | Temporal rANS | Full-SI rANS | WMAPE dB (raw %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| O | 1 | — | 0.251859 | — | 0.243858 | 0.248873 | — | 0.248873 | -2.856652 (71.972638%) |
| O | 2 | — | 0.436843 | — | 0.414024 | 0.419259 | — | 0.419259 | -5.070811 (55.777553%) |
| O | 3 | 1.519806 | 0.733659 | — | 0.700296 | 0.706208 | — | 0.706208 | -8.520415 (37.495509%) |
| S_e0 | 1 | — | 0.510142 | — | 0.499166 | 0.508979 | — | 0.508979 | -4.953264 (56.537527%) |
| S_e0 | 2 | — | 0.611665 | — | 0.578432 | 0.588432 | — | 0.588432 | -5.951896 (50.397058%) |
| S_e0 | 3 | 1.806259 | 0.785263 | — | 0.735543 | 0.745918 | — | 0.745918 | -8.185410 (38.969919%) |
| current_e1_mse | 1 | — | 0.484449 | — | 0.479023 | 0.488672 | — | 0.488672 | -4.831636 (57.334788%) |
| current_e1_mse | 2 | — | 0.609723 | — | 0.572923 | 0.582709 | — | 0.582709 | -5.954816 (50.380122%) |
| current_e1_mse | 3 | 1.848392 | 0.782971 | — | 0.729478 | 0.739549 | — | 0.739549 | -8.664644 (36.878039%) |
| residual_e1_mse | 1 | — | 0.502761 | — | 0.496565 | 0.506296 | — | 0.506296 | -4.945744 (56.586498%) |
| residual_e1_mse | 2 | — | 0.592747 | — | 0.571343 | 0.581211 | — | 0.581211 | -5.911717 (50.630725%) |
| residual_e1_mse | 3 | 1.808349 | 0.764156 | — | 0.736135 | 0.746233 | — | 0.746233 | -8.611211 (37.105601%) |
| residual_e1_mae | 1 | — | 0.485347 | — | 0.483456 | 0.493147 | — | 0.493147 | -5.077225 (55.736379%) |
| residual_e1_mae | 2 | — | 0.622844 | — | 0.574351 | 0.584279 | — | 0.584279 | -6.011074 (50.054863%) |
| residual_e1_mae | 3 | 1.952904 | 0.848172 | — | 0.754101 | 0.764394 | — | 0.764394 | -8.529517 (37.456238%) |

## Acquisition and stage diagnostics

Sample rates include all acquisition planes and are already included in stage rates. Extra-plane stream growth and included stream overhead are shown separately.

The acquisition table reports every hard-decoded LWZQ stage before the replacement S fit. Occupancy and empirical entropy use the transmitted hard symbols; conditional prior cost is converted to bits per sampled symbol.

| Method | Seed | Stage | Raw WMAPE % | Occupied bins | Empirical entropy | H(stage | prefix, earlier extras) | Conditional prior | Flag |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| O | 43 | — | — | — | — | — | — | acquisition diagnostics unavailable |
| S_e0 | 43 | 1 | 69.988573 | 2 | 0.621842 | — | 0.366307 | none |
| S_e0 | 43 | 2 | 58.642777 | 2 | 0.653658 | — | 0.123508 | none |
| S_e0 | 43 | 3 | 36.395144 | 2 | 0.508331 | — | 0.275625 | none |
| current_e1_mse | 43 | 1 | 69.988573 | 2 | 0.621842 | — | 0.366307 | none |
| current_e1_mse | 43 | 2 | 58.642777 | 2 | 0.653658 | — | 0.123508 | none |
| current_e1_mse | 43 | 3 | 36.395144 | 2 | 0.508331 | — | 0.275625 | none |
| current_e1_mse | 43 | 4 | 35.115167 | 2 | 0.585232 | 0.028384 | 0.021528 | none |
| current_e1_mae | 43 | 1 | 69.988573 | 2 | 0.621842 | — | 0.366307 | none |
| current_e1_mae | 43 | 2 | 58.642777 | 2 | 0.653658 | — | 0.123508 | none |
| current_e1_mae | 43 | 3 | 36.395144 | 2 | 0.508331 | — | 0.275625 | none |
| current_e1_mae | 43 | 4 | 33.469236 | 2 | 0.589278 | 0.039074 | 0.039116 | none |
| residual_e1_mse | 43 | 1 | 69.988573 | 2 | 0.621842 | — | 0.366307 | none |
| residual_e1_mse | 43 | 2 | 58.642777 | 2 | 0.653658 | — | 0.123508 | none |
| residual_e1_mse | 43 | 3 | 36.395144 | 2 | 0.508331 | — | 0.275625 | none |
| residual_e1_mse | 43 | 4 | 36.787455 | 2 | 0.000006 | 0.000004 | 0.000007 | low entropy |
| residual_e1_mae | 43 | 1 | 69.988573 | 2 | 0.621842 | — | 0.366307 | none |
| residual_e1_mae | 43 | 2 | 58.642777 | 2 | 0.653658 | — | 0.123508 | none |
| residual_e1_mae | 43 | 3 | 36.395144 | 2 | 0.508331 | — | 0.275625 | none |
| residual_e1_mae | 43 | 4 | 35.330723 | 2 | 0.615420 | 0.000000 | 0.000170 | none |

### Final-extra-stage counterfactuals

These ablations affect only the final extra-symbol stage, so they do not isolate the aggregate contribution of all extra stages. The prefix-preserving shuffle permutes that row only within exact discrete prefix and earlier-extra contexts, retaining within-context counts but breaking alignment with continuous SI. The prior-mode counterfactual replaces that final transmitted symbol with the fitted decoder prior's argmax conditioned on SI and earlier symbols. It measures reliance on the final transmitted symbol while also changing decoder inputs; neither is an RD-optimality claim.

| Method | Seed | Actual sample WMAPE % | Final-stage prefix-conditioned shuffle % | Final-stage prior-mode % |
|---|---:|---:|---:|---:|
| O | 43 | — | — | — |
| S_e0 | 43 | 36.395144 | — | — |
| current_e1_mse | 43 | 35.115167 | 37.056237 | 36.504669 |
| current_e1_mae | 43 | 33.469236 | 36.286167 | 35.225086 |
| residual_e1_mse | 43 | 36.787455 | 36.787970 | 36.787738 |
| residual_e1_mae | 43 | 35.330723 | 35.330723 | 35.330704 |

### Acquisition and final-fit summary

The acquisition measurements above describe the old model's sample stream. The RD curves and stage WMAPE below describe the newly fitted three-plane S codec.

| Method | Seed | Final acquisition WMAPE % | Sample prior b/full-gradient-float | Sample rANS b/full-gradient-float | Extra rANS b/full-gradient-float | Sample overhead b/full-gradient-float | Final S curve flags |
|---|---:|---:|---:|---:|---:|---:|---|
| O | 43 | — | — | — | — | — | none; zero symbol errors |
| S_e0 | 43 | 36.395144 | 0.246438 | 0.251161 | 0.000000 | 0.005882 | none; zero symbol errors |
| current_e1_mse | 43 | 35.115167 | 0.253369 | 0.258044 | 0.006883 | 0.005882 | none; zero symbol errors |
| current_e1_mae | 43 | 33.469236 | 0.259032 | 0.263488 | 0.012327 | 0.005882 | nonmonotone final S distortion |
| residual_e1_mse | 43 | 36.787455 | 0.246441 | 0.251168 | 0.000007 | 0.005882 | none; zero symbol errors |
| residual_e1_mae | 43 | 35.330723 | 0.246493 | 0.251237 | 0.000076 | 0.005882 | none; zero symbol errors |

## Matched fit-seed comparisons

These individual gaps are diagnostics; aggregate comparisons use mean RD curves above.

| Variant | Seed | Full-SI rate change versus same-seed O % |
|---|---:|---:|
| S_e0 | 43 | +15.929909 |
| current_e1_mse | 43 | +12.155133 |
| current_e1_mae | 43 | — |
| residual_e1_mse | 43 | +12.865745 |
| residual_e1_mae | 43 | +13.199913 |
