# Practical S dedicated-refiner sweep versus O

COMPLETE: {'current_e1_mse_received_prefix_bins': [43], 'current_e1_mae_received_prefix_bins': [43], 'current_e1_mse_reencode_teacher_frozen_control': [43]}

Fixed SVHN client 0, round 5; trace/starting seed 43; fit/sample seeds vary. One trained round, no frozen window.
All methods use the same retained starting weights and 150 decoder-visible SI columns. O uses the full current target; S fits decoded LWZQ samples only.
S uses 3,600,000 positions, 3 ordinary planes plus the declared extra planes, 28 epochs, LR 0.0006807383623518464, tau 0.3, batch 7500.
Sample symbols are rANS compressed with the retained model before fitting S; all acquisition bytes are charged from stage 1. Normalization and sample coordinates are transmitted metadata.

Model distribution and prior availability retain O's existing assumption. Native transport is full-SI rANS for both O and S.
This run contains only new S fits; compare against the explicitly named read-only reference records in the postprocessed study report. Full-vector full-SI rANS remains primary and sample WMAPE is diagnostic.
The starting three-plane prefix stays fixed and deterministic during acquisition-refiner training. Only the independent secondary network is fitted on the same baseline gradient used to train the starting model, with acquisition settings 140 epochs, LR 0.0028364098431326932, tau 5.5, lr_step 43, batch 6250, and hard decoder inputs. Existing candidate/repeat selection remains unchanged; these settings do not imply independent cold restarts. S then fits only three ordinary planes on decoded samples using the distinct final-S settings above. Refiner fitting never uses the current raw target.
Variant-mode pilot: current_e1_mse_received_prefix_bins = acquisition mse, final S received_prefix_bins, sample encoder frozen; current_e1_mae_received_prefix_bins = acquisition mae, final S received_prefix_bins, sample encoder frozen; current_e1_mse_reencode_teacher_frozen_control = acquisition mse, final S reencode_teacher, sample encoder frozen. Acquisition MAE is normalized absolute error scaled by 2, not the exact raw WMAPE objective.
The reencode_teacher frozen control is a fit-path ablation: its teacher bins are regenerated from decoded teacher values and need not match deployment bins, while evaluation uses the unchanged deployed encoder.
Quantizer and conditional-prior fitting are separate; fitted priors use the ordinary warm schedule. No frozen-prior refit is measured.
Trim independently to the best 1/1 seeds per method by full-SI rANS equal-distortion gap against the mean O curve from all available O seeds; lower is better. The completed five-seed study uses all five O seeds as the reference.
Per-method ranking intervals (WMAPE dB): {'current_e1_mse_received_prefix_bins': None, 'current_e1_mae_received_prefix_bins': None, 'current_e1_mse_reencode_teacher_frozen_control': None}.
Ranking intervals show each method's shared distortion span with the all-O mean curve; individual gaps use each pair's shared span. Aggregate matrix entries use each pair's shared distortion interval.
Unrankable curves are flagged; insufficient valid curves leave a trimmed method unavailable. Missing comparisons are —, without extrapolation.
Client exclusions: none; with/without symmetric client exclusions identical, 1/1 retained. Fit-seed trimming is separate selection per method against the all-O mean, not a matched-seed population estimate.
Average cumulative rates and raw WMAPE before conversion to dB and curve comparisons. Every reverse matrix entry is recomputed; negative favors the row.

| Method | Seed | Full-SI gap vs all-O mean (%) | Selected | Reason |
|---|---:|---:|---|---|
| current_e1_mse_received_prefix_bins | 43 | — | False | unrankable stage curve or no shared span with all-O mean |
| current_e1_mae_received_prefix_bins | 43 | — | False | unrankable stage curve or no shared span with all-O mean |
| current_e1_mse_reencode_teacher_frozen_control | 43 | — | False | unrankable stage curve or no shared span with all-O mean |

## untrimmed

Full-SI rANS (primary):

```text
            current_e1_mse_received_prefix_bins current_e1_mae_received_prefix_bins current_e1_mse_reencode_teacher_frozen_control
current_e1_mse_received_prefix_bins     +0.000     +2.169     -0.006
current_e1_mae_received_prefix_bins     -2.123     +0.000     -2.142
current_e1_mse_reencode_teacher_frozen_control     +0.006     +2.189     +0.000
```

Native transport:

```text
            current_e1_mse_received_prefix_bins current_e1_mae_received_prefix_bins current_e1_mse_reencode_teacher_frozen_control
current_e1_mse_received_prefix_bins     +0.000     +2.169     -0.006
current_e1_mae_received_prefix_bins     -2.123     +0.000     -2.142
current_e1_mse_reencode_teacher_frozen_control     +0.006     +2.189     +0.000
```

| Method | Stage | Marginal | Joint prior | Temporal prior | Full-SI prior | Native rANS | Temporal rANS | Full-SI rANS | WMAPE dB (raw %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| current_e1_mse_received_prefix_bins | 1 | — | 0.497001 | — | 0.495593 | 0.505250 | — | 0.505250 | -5.004358 (56.205928%) |
| current_e1_mse_received_prefix_bins | 2 | — | 0.576601 | — | 0.573620 | 0.583514 | — | 0.583514 | -6.113642 (49.467263%) |
| current_e1_mse_received_prefix_bins | 3 | 1.973142 | 0.760141 | — | 0.755858 | 0.766180 | — | 0.766180 | -8.862244 (36.048549%) |
| current_e1_mae_received_prefix_bins | 1 | — | 0.502664 | — | 0.501256 | 0.510694 | — | 0.510694 | -5.225069 (54.795710%) |
| current_e1_mae_received_prefix_bins | 2 | — | 0.582264 | — | 0.579282 | 0.588958 | — | 0.588958 | -6.382810 (47.957829%) |
| current_e1_mae_received_prefix_bins | 3 | 1.974444 | 0.765804 | — | 0.761520 | 0.771625 | — | 0.771625 | -9.205960 (34.649901%) |
| current_e1_mse_reencode_teacher_frozen_control | 1 | — | 0.498555 | — | 0.495756 | 0.505441 | — | 0.505441 | -5.036706 (55.996990%) |
| current_e1_mse_reencode_teacher_frozen_control | 2 | — | 0.596851 | — | 0.573988 | 0.583891 | — | 0.583891 | -6.094004 (49.579231%) |
| current_e1_mse_reencode_teacher_frozen_control | 3 | 1.973142 | 0.786710 | — | 0.756302 | 0.766672 | — | 0.766672 | -8.891897 (35.925694%) |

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
| current_e1_mse_received_prefix_bins | 43 | 1 | 69.988573 | 2 | 0.621842 | — | 0.366307 | none |
| current_e1_mse_received_prefix_bins | 43 | 2 | 58.642777 | 2 | 0.653658 | — | 0.123508 | none |
| current_e1_mse_received_prefix_bins | 43 | 3 | 36.395144 | 2 | 0.508331 | — | 0.275625 | none |
| current_e1_mse_received_prefix_bins | 43 | 4 | 35.115167 | 2 | 0.585232 | 0.028384 | 0.021528 | none |
| current_e1_mae_received_prefix_bins | 43 | 1 | 69.988573 | 2 | 0.621842 | — | 0.366307 | none |
| current_e1_mae_received_prefix_bins | 43 | 2 | 58.642777 | 2 | 0.653658 | — | 0.123508 | none |
| current_e1_mae_received_prefix_bins | 43 | 3 | 36.395144 | 2 | 0.508331 | — | 0.275625 | none |
| current_e1_mae_received_prefix_bins | 43 | 4 | 33.469236 | 2 | 0.589278 | 0.039074 | 0.039116 | none |
| current_e1_mse_reencode_teacher_frozen_control | 43 | 1 | 69.988573 | 2 | 0.621842 | — | 0.366307 | none |
| current_e1_mse_reencode_teacher_frozen_control | 43 | 2 | 58.642777 | 2 | 0.653658 | — | 0.123508 | none |
| current_e1_mse_reencode_teacher_frozen_control | 43 | 3 | 36.395144 | 2 | 0.508331 | — | 0.275625 | none |
| current_e1_mse_reencode_teacher_frozen_control | 43 | 4 | 35.115167 | 2 | 0.585232 | 0.028384 | 0.021528 | none |

### Final-extra-stage counterfactuals

These ablations affect only the final extra-symbol stage, so they do not isolate the aggregate contribution of all extra stages. The prefix-preserving shuffle permutes that row only within exact discrete prefix and earlier-extra contexts, retaining within-context counts but breaking alignment with continuous SI. The prior-mode counterfactual replaces that final transmitted symbol with the fitted decoder prior's argmax conditioned on SI and earlier symbols. It measures reliance on the final transmitted symbol while also changing decoder inputs; neither is an RD-optimality claim.

| Method | Seed | Actual sample WMAPE % | Final-stage prefix-conditioned shuffle % | Final-stage prior-mode % |
|---|---:|---:|---:|---:|
| current_e1_mse_received_prefix_bins | 43 | 35.115167 | 37.056237 | 36.504669 |
| current_e1_mae_received_prefix_bins | 43 | 33.469236 | 36.286167 | 35.225086 |
| current_e1_mse_reencode_teacher_frozen_control | 43 | 35.115167 | 37.056237 | 36.504669 |

### Acquisition and final-fit summary

The acquisition measurements above describe the old model's sample stream. The RD curves and stage WMAPE below describe the newly fitted three-plane S codec.

| Method | Seed | Final acquisition WMAPE % | Sample prior b/full-gradient-float | Sample rANS b/full-gradient-float | Extra rANS b/full-gradient-float | Sample overhead b/full-gradient-float | Final S curve flags |
|---|---:|---:|---:|---:|---:|---:|---|
| current_e1_mse_received_prefix_bins | 43 | 35.115167 | 0.253369 | 0.258044 | 0.006883 | 0.005882 | none; zero symbol errors |
| current_e1_mae_received_prefix_bins | 43 | 33.469236 | 0.259032 | 0.263488 | 0.012327 | 0.005882 | none; zero symbol errors |
| current_e1_mse_reencode_teacher_frozen_control | 43 | 35.115167 | 0.253369 | 0.258044 | 0.006883 | 0.005882 | none; zero symbol errors |

## Matched fit-seed comparisons

These individual gaps are diagnostics; aggregate comparisons use mean RD curves above.

| Variant | Seed | Full-SI rate change versus same-seed O % |
|---|---:|---:|
