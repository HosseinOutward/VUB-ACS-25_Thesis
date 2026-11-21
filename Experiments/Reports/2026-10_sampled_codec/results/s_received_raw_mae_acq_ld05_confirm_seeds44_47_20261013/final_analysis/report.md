# Practical S dedicated-refiner sweep versus O

COMPLETE: {'current_e1_raw_mae_received_prefix_bins': [44, 45, 46, 47]}

Fixed SVHN client 0, round 5; trace/starting seed 43; fit/sample seeds vary. One trained round, no frozen window.
All methods use the same retained starting weights and 150 decoder-visible SI columns. O uses the full current target; S fits decoded LWZQ samples only.
S uses 3,600,000 positions, 3 ordinary planes plus the declared extra planes, 28 epochs, LR 0.0006807383623518464, tau 0.3, batch 7500.
Sample symbols are rANS compressed with the retained model before fitting S; all acquisition bytes are charged from stage 1. Normalization and sample coordinates are transmitted metadata.

Model distribution and prior availability retain O's existing assumption. Native transport is full-SI rANS for both O and S.
Primary comparison is the aggregate full-vector full-SI rANS rate-distortion curve; all sample acquisition and metadata costs are included. Sample WMAPE is a diagnostic only.
The starting three-plane prefix stays fixed and deterministic during acquisition-refiner training. Only the independent secondary network is fitted on the same baseline gradient used to train the starting model, with acquisition settings 140 epochs, LR 0.0028364098431326932, tau 5.5, lr_step 43, batch 6250, and hard decoder inputs. Existing candidate/repeat selection remains unchanged; these settings do not imply independent cold restarts. S then fits only three ordinary planes on decoded samples using the distinct final-S settings above. Refiner fitting never uses the current raw target.
Variant-mode pilot: current_e1_raw_mae_received_prefix_bins = acquisition raw_mae, final S received_prefix_bins, sample encoder frozen, final distortion mse. Normalized MAE uses normalized absolute error scaled by 2; raw_mae weights normalized error with per-slice source scales and the source-target raw mean absolute value.

Quantizer and conditional-prior fitting are separate; fitted priors use the ordinary warm schedule. No frozen-prior refit is measured.
Trim independently to the best 4/4 seeds per method by full-SI rANS equal-distortion gap against the mean O curve from all available O seeds; lower is better. The completed five-seed study uses all five O seeds as the reference.
Per-method ranking intervals (WMAPE dB): {'current_e1_raw_mae_received_prefix_bins': None}.
Ranking intervals show each method's shared distortion span with the all-O mean curve; individual gaps use each pair's shared span. Aggregate matrix entries use each pair's shared distortion interval.
Unrankable curves are flagged; insufficient valid curves leave a trimmed method unavailable. Missing comparisons are —, without extrapolation.
Client exclusions: none; with/without symmetric client exclusions identical, 1/1 retained. Fit-seed trimming is separate selection per method against the all-O mean, not a matched-seed population estimate.
Average cumulative rates and raw WMAPE before conversion to dB and curve comparisons. Every reverse matrix entry is recomputed; negative favors the row.

| Method | Seed | Full-SI gap vs all-O mean (%) | Selected | Reason |
|---|---:|---:|---|---|
| current_e1_raw_mae_received_prefix_bins | 44 | — | False | unrankable stage curve or no shared span with all-O mean |
| current_e1_raw_mae_received_prefix_bins | 45 | — | False | unrankable stage curve or no shared span with all-O mean |
| current_e1_raw_mae_received_prefix_bins | 46 | — | False | unrankable stage curve or no shared span with all-O mean |
| current_e1_raw_mae_received_prefix_bins | 47 | — | False | unrankable stage curve or no shared span with all-O mean |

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
| current_e1_raw_mae_received_prefix_bins | 1 | — | 0.525572 | — | 0.524066 | 0.533722 | — | 0.533722 | -5.391024 (53.758708%) |
| current_e1_raw_mae_received_prefix_bins | 2 | — | 0.604741 | — | 0.602051 | 0.611862 | — | 0.611862 | -6.488615 (47.377183%) |
| current_e1_raw_mae_received_prefix_bins | 3 | 1.976077 | 0.788346 | — | 0.784308 | 0.794618 | — | 0.794618 | -9.368476 (34.007617%) |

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
| current_e1_raw_mae_received_prefix_bins | 44 | 1 | 69.943838 | 2 | 0.622748 | — | 0.366585 | none |
| current_e1_raw_mae_received_prefix_bins | 44 | 2 | 58.639849 | 2 | 0.653637 | — | 0.123943 | none |
| current_e1_raw_mae_received_prefix_bins | 44 | 3 | 36.389053 | 2 | 0.509137 | — | 0.275724 | none |
| current_e1_raw_mae_received_prefix_bins | 44 | 4 | 30.440491 | 2 | 0.591100 | 0.182793 | 0.131052 | none |
| current_e1_raw_mae_received_prefix_bins | 45 | 1 | 70.025825 | 2 | 0.622913 | — | 0.366690 | none |
| current_e1_raw_mae_received_prefix_bins | 45 | 2 | 58.680879 | 2 | 0.654114 | — | 0.123960 | none |
| current_e1_raw_mae_received_prefix_bins | 45 | 3 | 36.385215 | 2 | 0.509288 | — | 0.275614 | none |
| current_e1_raw_mae_received_prefix_bins | 45 | 4 | 27.723398 | 2 | 0.400649 | 0.342493 | 0.203541 | none |
| current_e1_raw_mae_received_prefix_bins | 46 | 1 | 70.014047 | 2 | 0.623078 | — | 0.366865 | none |
| current_e1_raw_mae_received_prefix_bins | 46 | 2 | 58.663189 | 2 | 0.654399 | — | 0.123959 | none |
| current_e1_raw_mae_received_prefix_bins | 46 | 3 | 36.376807 | 2 | 0.508351 | — | 0.275770 | none |
| current_e1_raw_mae_received_prefix_bins | 46 | 4 | 32.885355 | 2 | 0.792081 | 0.054287 | 0.059917 | none |
| current_e1_raw_mae_received_prefix_bins | 47 | 1 | 70.060084 | 2 | 0.622414 | — | 0.366581 | none |
| current_e1_raw_mae_received_prefix_bins | 47 | 2 | 58.742716 | 2 | 0.653524 | — | 0.123616 | none |
| current_e1_raw_mae_received_prefix_bins | 47 | 3 | 36.451024 | 2 | 0.508893 | — | 0.275501 | none |
| current_e1_raw_mae_received_prefix_bins | 47 | 4 | 33.302045 | 2 | 0.593573 | 0.047293 | 0.043256 | none |

### Final-extra-stage counterfactuals

These ablations affect only the final extra-symbol stage, so they do not isolate the aggregate contribution of all extra stages. The prefix-preserving shuffle permutes that row only within exact discrete prefix and earlier-extra contexts, retaining within-context counts but breaking alignment with continuous SI. The prior-mode counterfactual replaces that final transmitted symbol with the fitted decoder prior's argmax conditioned on SI and earlier symbols. It measures reliance on the final transmitted symbol while also changing decoder inputs; neither is an RD-optimality claim.

| Method | Seed | Actual sample WMAPE % | Final-stage prefix-conditioned shuffle % | Final-stage prior-mode % |
|---|---:|---:|---:|---:|
| current_e1_raw_mae_received_prefix_bins | 44 | 30.440491 | 37.755442 | 35.758028 |
| current_e1_raw_mae_received_prefix_bins | 45 | 27.723398 | 39.231698 | 36.712820 |
| current_e1_raw_mae_received_prefix_bins | 46 | 32.885355 | 36.909952 | 35.244805 |
| current_e1_raw_mae_received_prefix_bins | 47 | 33.302045 | 36.584030 | 35.410566 |

### Acquisition and final-fit summary

The acquisition measurements above describe the old model's sample stream. The RD curves and stage WMAPE below describe the newly fitted three-plane S codec.

| Method | Seed | Final acquisition WMAPE % | Sample prior b/full-gradient-float | Sample rANS b/full-gradient-float | Extra rANS b/full-gradient-float | Sample overhead b/full-gradient-float | Final S curve flags |
|---|---:|---:|---:|---:|---:|---:|---|
| current_e1_raw_mae_received_prefix_bins | 44 | 30.440491 | 0.288893 | 0.293789 | 0.042361 | 0.005882 | none; zero symbol errors |
| current_e1_raw_mae_received_prefix_bins | 45 | 27.723398 | 0.312235 | 0.317181 | 0.065745 | 0.005882 | none; zero symbol errors |
| current_e1_raw_mae_received_prefix_bins | 46 | 32.885355 | 0.266101 | 0.270144 | 0.018599 | 0.005882 | none; zero symbol errors |
| current_e1_raw_mae_received_prefix_bins | 47 | 33.302045 | 0.260448 | 0.265117 | 0.013868 | 0.005882 | none; zero symbol errors |

## Matched fit-seed comparisons

These individual gaps are diagnostics; aggregate comparisons use mean RD curves above.

| Variant | Seed | Full-SI rate change versus same-seed O % |
|---|---:|---:|
