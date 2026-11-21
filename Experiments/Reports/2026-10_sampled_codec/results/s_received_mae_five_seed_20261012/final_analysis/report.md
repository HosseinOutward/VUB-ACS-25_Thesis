# Practical S dedicated-refiner sweep versus O

COMPLETE: {'current_e1_mae_received_prefix_bins': [43, 44, 45, 46, 47]}

Fixed SVHN client 0, round 5; trace/starting seed 43; fit/sample seeds vary. One trained round, no frozen window.
All methods use the same retained starting weights and 150 decoder-visible SI columns. O uses the full current target; S fits decoded LWZQ samples only.
S uses 3,600,000 positions, 3 ordinary planes plus the declared extra planes, 28 epochs, LR 0.0006807383623518464, tau 0.3, batch 7500.
Sample symbols are rANS compressed with the retained model before fitting S; all acquisition bytes are charged from stage 1. Normalization and sample coordinates are transmitted metadata.

Model distribution and prior availability retain O's existing assumption. Native transport is full-SI rANS for both O and S.
Primary comparison is the aggregate full-vector full-SI rANS rate-distortion curve; all sample acquisition and metadata costs are included. Sample WMAPE is a diagnostic only.
The starting three-plane prefix stays fixed and deterministic during acquisition-refiner training. Only the independent secondary network is fitted on the same baseline gradient used to train the starting model, with acquisition settings 140 epochs, LR 0.0028364098431326932, tau 5.5, lr_step 43, batch 6250, and hard decoder inputs. Existing candidate/repeat selection remains unchanged; these settings do not imply independent cold restarts. S then fits only three ordinary planes on decoded samples using the distinct final-S settings above. Refiner fitting never uses the current raw target.
Variant-mode pilot: current_e1_mae_received_prefix_bins = acquisition mae, final S received_prefix_bins, sample encoder frozen. Acquisition MAE is normalized absolute error scaled by 2, not the exact raw WMAPE objective.

Quantizer and conditional-prior fitting are separate; fitted priors use the ordinary warm schedule. No frozen-prior refit is measured.
Trim independently to the best 3/5 seeds per method by full-SI rANS equal-distortion gap against the mean O curve from all available O seeds; lower is better. The completed five-seed study uses all five O seeds as the reference.
Per-method ranking intervals (WMAPE dB): {'current_e1_mae_received_prefix_bins': None}.
Ranking intervals show each method's shared distortion span with the all-O mean curve; individual gaps use each pair's shared span. Aggregate matrix entries use each pair's shared distortion interval.
Unrankable curves are flagged; insufficient valid curves leave a trimmed method unavailable. Missing comparisons are —, without extrapolation.
Client exclusions: none; with/without symmetric client exclusions identical, 1/1 retained. Fit-seed trimming is separate selection per method against the all-O mean, not a matched-seed population estimate.
Average cumulative rates and raw WMAPE before conversion to dB and curve comparisons. Every reverse matrix entry is recomputed; negative favors the row.

| Method | Seed | Full-SI gap vs all-O mean (%) | Selected | Reason |
|---|---:|---:|---|---|
| current_e1_mae_received_prefix_bins | 43 | — | False | unrankable stage curve or no shared span with all-O mean |
| current_e1_mae_received_prefix_bins | 44 | — | False | unrankable stage curve or no shared span with all-O mean |
| current_e1_mae_received_prefix_bins | 45 | — | False | unrankable stage curve or no shared span with all-O mean |
| current_e1_mae_received_prefix_bins | 46 | — | False | unrankable stage curve or no shared span with all-O mean |
| current_e1_mae_received_prefix_bins | 47 | — | False | unrankable stage curve or no shared span with all-O mean |

## untrimmed

Full-SI rANS (primary):

```text
            current_e1_mae_received_prefix_bins
current_e1_mae_received_prefix_bins     +0.000
```

Native transport:

```text
            current_e1_mae_received_prefix_bins
current_e1_mae_received_prefix_bins     +0.000
```

| Method | Stage | Marginal | Joint prior | Temporal prior | Full-SI prior | Native rANS | Temporal rANS | Full-SI rANS | WMAPE dB (raw %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| current_e1_mae_received_prefix_bins | 1 | — | 0.500782 | — | 0.499322 | 0.508785 | — | 0.508785 | -5.240712 (54.697115%) |
| current_e1_mae_received_prefix_bins | 2 | — | 0.580063 | — | 0.577304 | 0.586953 | — | 0.586953 | -6.351316 (48.132032%) |
| current_e1_mae_received_prefix_bins | 3 | 1.979096 | 0.763593 | — | 0.759565 | 0.769666 | — | 0.769666 | -9.167141 (34.805104%) |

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
| current_e1_mae_received_prefix_bins | 43 | 1 | 69.988573 | 2 | 0.621842 | — | 0.366307 | none |
| current_e1_mae_received_prefix_bins | 43 | 2 | 58.642777 | 2 | 0.653658 | — | 0.123508 | none |
| current_e1_mae_received_prefix_bins | 43 | 3 | 36.395144 | 2 | 0.508331 | — | 0.275625 | none |
| current_e1_mae_received_prefix_bins | 43 | 4 | 33.469236 | 2 | 0.589278 | 0.039074 | 0.039116 | none |
| current_e1_mae_received_prefix_bins | 44 | 1 | 69.943838 | 2 | 0.622748 | — | 0.366585 | none |
| current_e1_mae_received_prefix_bins | 44 | 2 | 58.639849 | 2 | 0.653637 | — | 0.123943 | none |
| current_e1_mae_received_prefix_bins | 44 | 3 | 36.389053 | 2 | 0.509137 | — | 0.275724 | none |
| current_e1_mae_received_prefix_bins | 44 | 4 | 33.815308 | 2 | 0.585238 | 0.028357 | 0.021163 | none |
| current_e1_mae_received_prefix_bins | 45 | 1 | 70.025825 | 2 | 0.622913 | — | 0.366690 | none |
| current_e1_mae_received_prefix_bins | 45 | 2 | 58.680879 | 2 | 0.654114 | — | 0.123960 | none |
| current_e1_mae_received_prefix_bins | 45 | 3 | 36.385215 | 2 | 0.509288 | — | 0.275614 | none |
| current_e1_mae_received_prefix_bins | 45 | 4 | 33.521968 | 2 | 0.586282 | 0.039513 | 0.043363 | none |
| current_e1_mae_received_prefix_bins | 46 | 1 | 70.014047 | 2 | 0.623078 | — | 0.366865 | none |
| current_e1_mae_received_prefix_bins | 46 | 2 | 58.663189 | 2 | 0.654399 | — | 0.123959 | none |
| current_e1_mae_received_prefix_bins | 46 | 3 | 36.376807 | 2 | 0.508351 | — | 0.275770 | none |
| current_e1_mae_received_prefix_bins | 46 | 4 | 33.357446 | 2 | 0.591491 | 0.041650 | 0.038387 | none |
| current_e1_mae_received_prefix_bins | 47 | 1 | 70.060084 | 2 | 0.622414 | — | 0.366581 | none |
| current_e1_mae_received_prefix_bins | 47 | 2 | 58.742716 | 2 | 0.653524 | — | 0.123616 | none |
| current_e1_mae_received_prefix_bins | 47 | 3 | 36.451024 | 2 | 0.508893 | — | 0.275501 | none |
| current_e1_mae_received_prefix_bins | 47 | 4 | 33.979818 | 2 | 0.666345 | 0.028550 | 0.021755 | none |

### Final-extra-stage counterfactuals

These ablations affect only the final extra-symbol stage, so they do not isolate the aggregate contribution of all extra stages. The prefix-preserving shuffle permutes that row only within exact discrete prefix and earlier-extra contexts, retaining within-context counts but breaking alignment with continuous SI. The prior-mode counterfactual replaces that final transmitted symbol with the fitted decoder prior's argmax conditioned on SI and earlier symbols. It measures reliance on the final transmitted symbol while also changing decoder inputs; neither is an RD-optimality claim.

| Method | Seed | Actual sample WMAPE % | Final-stage prefix-conditioned shuffle % | Final-stage prior-mode % |
|---|---:|---:|---:|---:|
| current_e1_mae_received_prefix_bins | 43 | 33.469236 | 36.286167 | 35.225086 |
| current_e1_mae_received_prefix_bins | 44 | 33.815308 | 35.965775 | 35.214272 |
| current_e1_mae_received_prefix_bins | 45 | 33.521968 | 36.260413 | 35.245376 |
| current_e1_mae_received_prefix_bins | 46 | 33.357446 | 36.395620 | 35.222249 |
| current_e1_mae_received_prefix_bins | 47 | 33.979818 | 36.115138 | 35.384154 |

### Acquisition and final-fit summary

The acquisition measurements above describe the old model's sample stream. The RD curves and stage WMAPE below describe the newly fitted three-plane S codec.

| Method | Seed | Final acquisition WMAPE % | Sample prior b/full-gradient-float | Sample rANS b/full-gradient-float | Extra rANS b/full-gradient-float | Sample overhead b/full-gradient-float | Final S curve flags |
|---|---:|---:|---:|---:|---:|---:|---|
| current_e1_mae_received_prefix_bins | 43 | 33.469236 | 0.259032 | 0.263488 | 0.012327 | 0.005882 | none; zero symbol errors |
| current_e1_mae_received_prefix_bins | 44 | 33.815308 | 0.253513 | 0.258102 | 0.006674 | 0.005882 | none; zero symbol errors |
| current_e1_mae_received_prefix_bins | 45 | 33.521968 | 0.260664 | 0.264531 | 0.013096 | 0.005882 | none; zero symbol errors |
| current_e1_mae_received_prefix_bins | 46 | 33.357446 | 0.259169 | 0.263712 | 0.012167 | 0.005882 | none; zero symbol errors |
| current_e1_mae_received_prefix_bins | 47 | 33.979818 | 0.253526 | 0.258290 | 0.007042 | 0.005882 | none; zero symbol errors |

## Matched fit-seed comparisons

These individual gaps are diagnostics; aggregate comparisons use mean RD curves above.

| Variant | Seed | Full-SI rate change versus same-seed O % |
|---|---:|---:|
