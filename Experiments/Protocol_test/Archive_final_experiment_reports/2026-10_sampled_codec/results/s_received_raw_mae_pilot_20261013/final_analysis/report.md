# Practical S dedicated-refiner sweep versus O

COMPLETE: {'current_e1_raw_mae_received_prefix_bins': [43, 44, 45]}

Fixed SVHN client 0, round 5; trace/starting seed 43; fit/sample seeds vary. One trained round, no frozen window.
All methods use the same retained starting weights and 150 decoder-visible SI columns. O uses the full current target; S fits decoded LWZQ samples only.
S uses 3,600,000 positions, 3 ordinary planes plus the declared extra planes, 28 epochs, LR 0.0006807383623518464, tau 0.3, batch 7500.
Sample symbols are rANS compressed with the retained model before fitting S; all acquisition bytes are charged from stage 1. Normalization and sample coordinates are transmitted metadata.

Model distribution and prior availability retain O's existing assumption. Native transport is full-SI rANS for both O and S.
Primary comparison is the aggregate full-vector full-SI rANS rate-distortion curve; all sample acquisition and metadata costs are included. Sample WMAPE is a diagnostic only.
The starting three-plane prefix stays fixed and deterministic during acquisition-refiner training. Only the independent secondary network is fitted on the same baseline gradient used to train the starting model, with acquisition settings 140 epochs, LR 0.0028364098431326932, tau 5.5, lr_step 43, batch 6250, and hard decoder inputs. Existing candidate/repeat selection remains unchanged; these settings do not imply independent cold restarts. S then fits only three ordinary planes on decoded samples using the distinct final-S settings above. Refiner fitting never uses the current raw target.
Variant-mode pilot: current_e1_raw_mae_received_prefix_bins = acquisition raw_mae, final S received_prefix_bins, sample encoder frozen. Normalized MAE uses normalized absolute error scaled by 2; raw_mae weights normalized error with per-slice source scales and the source-target raw mean absolute value.

Quantizer and conditional-prior fitting are separate; fitted priors use the ordinary warm schedule. No frozen-prior refit is measured.
Trim independently to the best 3/3 seeds per method by full-SI rANS equal-distortion gap against the mean O curve from all available O seeds; lower is better. The completed five-seed study uses all five O seeds as the reference.
Per-method ranking intervals (WMAPE dB): {'current_e1_raw_mae_received_prefix_bins': None}.
Ranking intervals show each method's shared distortion span with the all-O mean curve; individual gaps use each pair's shared span. Aggregate matrix entries use each pair's shared distortion interval.
Unrankable curves are flagged; insufficient valid curves leave a trimmed method unavailable. Missing comparisons are —, without extrapolation.
Client exclusions: none; with/without symmetric client exclusions identical, 1/1 retained. Fit-seed trimming is separate selection per method against the all-O mean, not a matched-seed population estimate.
Average cumulative rates and raw WMAPE before conversion to dB and curve comparisons. Every reverse matrix entry is recomputed; negative favors the row.

| Method | Seed | Full-SI gap vs all-O mean (%) | Selected | Reason |
|---|---:|---:|---|---|
| current_e1_raw_mae_received_prefix_bins | 43 | — | False | unrankable stage curve or no shared span with all-O mean |
| current_e1_raw_mae_received_prefix_bins | 44 | — | False | unrankable stage curve or no shared span with all-O mean |
| current_e1_raw_mae_received_prefix_bins | 45 | — | False | unrankable stage curve or no shared span with all-O mean |

## untrimmed

Full-SI rANS (primary):

```text
            current_e1_raw_mae_received_prefix_bins
current_e1_raw_mae_received_prefix_bins     +0.000
```

Native transport:

```text
            current_e1_raw_mae_received_prefix_bins
current_e1_raw_mae_received_prefix_bins     +0.000
```

| Method | Stage | Marginal | Joint prior | Temporal prior | Full-SI prior | Native rANS | Temporal rANS | Full-SI rANS | WMAPE dB (raw %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| current_e1_raw_mae_received_prefix_bins | 1 | — | 0.522264 | — | 0.520834 | 0.530389 | — | 0.530389 | -5.314353 (54.235336%) |
| current_e1_raw_mae_received_prefix_bins | 2 | — | 0.601553 | — | 0.598756 | 0.608515 | — | 0.608515 | -6.379466 (47.976297%) |
| current_e1_raw_mae_received_prefix_bins | 3 | 1.911436 | 0.784975 | — | 0.780986 | 0.791174 | — | 0.791174 | -9.228130 (34.561572%) |

## trimmed

Full-SI rANS (primary):

```text

```

Native transport:

```text

```

| Method | Stage | Marginal | Joint prior | Temporal prior | Full-SI prior | Native rANS | Temporal rANS | Full-SI rANS | WMAPE dB (raw %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|

## Acquisition and stage diagnostics

Sample rates include all acquisition planes and are already included in stage rates. Extra-plane stream growth and included stream overhead are shown separately.

The acquisition table reports every hard-decoded LWZQ stage before the replacement S fit. Occupancy and empirical entropy use the transmitted hard symbols; conditional prior cost is converted to bits per sampled symbol.

| Method | Seed | Stage | Raw WMAPE % | Occupied bins | Empirical entropy | H(stage | prefix, earlier extras) | Conditional prior | Flag |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| current_e1_raw_mae_received_prefix_bins | 43 | 1 | 69.988573 | 2 | 0.621842 | — | 0.366307 | none |
| current_e1_raw_mae_received_prefix_bins | 43 | 2 | 58.642777 | 2 | 0.653658 | — | 0.123508 | none |
| current_e1_raw_mae_received_prefix_bins | 43 | 3 | 36.395144 | 2 | 0.508331 | — | 0.275625 | none |
| current_e1_raw_mae_received_prefix_bins | 43 | 4 | 31.013696 | 2 | 0.349141 | 0.232272 | 0.167744 | none |
| current_e1_raw_mae_received_prefix_bins | 44 | 1 | 69.943838 | 2 | 0.622748 | — | 0.366585 | none |
| current_e1_raw_mae_received_prefix_bins | 44 | 2 | 58.639849 | 2 | 0.653637 | — | 0.123943 | none |
| current_e1_raw_mae_received_prefix_bins | 44 | 3 | 36.389053 | 2 | 0.509137 | — | 0.275724 | none |
| current_e1_raw_mae_received_prefix_bins | 44 | 4 | 32.163338 | 2 | 0.652572 | 0.191178 | 0.108175 | none |
| current_e1_raw_mae_received_prefix_bins | 45 | 1 | 70.025825 | 2 | 0.622913 | — | 0.366690 | none |
| current_e1_raw_mae_received_prefix_bins | 45 | 2 | 58.680879 | 2 | 0.654114 | — | 0.123960 | none |
| current_e1_raw_mae_received_prefix_bins | 45 | 3 | 36.385215 | 2 | 0.509288 | — | 0.275614 | none |
| current_e1_raw_mae_received_prefix_bins | 45 | 4 | 34.024962 | 2 | 0.179009 | 0.028440 | 0.022729 | none |

### Final-extra-stage counterfactuals

These ablations affect only the final extra-symbol stage, so they do not isolate the aggregate contribution of all extra stages. The prefix-preserving shuffle permutes that row only within exact discrete prefix and earlier-extra contexts, retaining within-context counts but breaking alignment with continuous SI. The prior-mode counterfactual replaces that final transmitted symbol with the fitted decoder prior's argmax conditioned on SI and earlier symbols. It measures reliance on the final transmitted symbol while also changing decoder inputs; neither is an RD-optimality claim.

| Method | Seed | Actual sample WMAPE % | Final-stage prefix-conditioned shuffle % | Final-stage prior-mode % |
|---|---:|---:|---:|---:|
| current_e1_raw_mae_received_prefix_bins | 43 | 31.013696 | 38.092499 | 36.578698 |
| current_e1_raw_mae_received_prefix_bins | 44 | 32.163338 | 37.007380 | 36.155864 |
| current_e1_raw_mae_received_prefix_bins | 45 | 34.024962 | 36.133384 | 35.425291 |

### Acquisition and final-fit summary

The acquisition measurements above describe the old model's sample stream. The RD curves and stage WMAPE below describe the newly fitted three-plane S codec.

| Method | Seed | Final acquisition WMAPE % | Sample prior b/full-gradient-float | Sample rANS b/full-gradient-float | Extra rANS b/full-gradient-float | Sample overhead b/full-gradient-float | Final S curve flags |
|---|---:|---:|---:|---:|---:|---:|---|
| current_e1_raw_mae_received_prefix_bins | 43 | 31.013696 | 0.300444 | 0.305005 | 0.053844 | 0.005882 | none; zero symbol errors |
| current_e1_raw_mae_received_prefix_bins | 44 | 32.163338 | 0.281527 | 0.286097 | 0.034668 | 0.005882 | none; zero symbol errors |
| current_e1_raw_mae_received_prefix_bins | 45 | 34.024962 | 0.254021 | 0.258632 | 0.007196 | 0.005882 | none; zero symbol errors |

## Matched fit-seed comparisons

These individual gaps are diagnostics; aggregate comparisons use mean RD curves above.

| Variant | Seed | Full-SI rate change versus same-seed O % |
|---|---:|---:|
