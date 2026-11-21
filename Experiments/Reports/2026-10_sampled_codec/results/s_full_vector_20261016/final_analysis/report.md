# Practical S dedicated-refiner sweep versus O

COMPLETE: {'O': [43], 'current_e1_mae_received_prefix_bins_n3600000': [43], 'current_e1_mae_received_prefix_bins_n11181642': [43]}


Fixed SVHN client 0, round 5; trace/starting seed 43; fit/sample seeds vary. One trained round, no frozen window.
All methods use the same retained starting weights and 150 decoder-visible SI columns. O uses the full current target; S fits decoded LWZQ samples only.
S uses per-case budget overrides (global default 3,600,000), 3 ordinary planes plus the declared extra planes, 28 epochs, LR 0.0006807383623518464, tau 0.3, batch 7500.
Sample symbols are rANS compressed with the retained model before fitting S; all acquisition bytes are charged from stage 1. Normalization and sample coordinates are transmitted metadata.
Budget variants use 3,600,000, 11,181,642 sampled positions. Each size uses the configured coordinate seed with an independent no-replacement draw; these subsets are not guaranteed to be nested.
Model distribution and prior availability retain O's existing assumption. Native transport is full-SI rANS for both O and S.
Primary pilot comparison is each S curve against the fresh paired O/seed43 curve, using full-vector full-SI rANS rates with all sample acquisition and metadata cost included. Sample WMAPE is a diagnostic only.
The starting three-plane prefix stays fixed and deterministic during acquisition-refiner training. Only the independent secondary network is fitted on the same baseline gradient used to train the starting model, with acquisition settings 140 epochs, LR 0.0028364098431326932, tau 5.5, lr_step 43, batch 6250, and hard decoder inputs. Existing candidate/repeat selection remains unchanged; these settings do not imply independent cold restarts. S then fits only three ordinary planes on decoded samples using the distinct final-S settings above. Refiner fitting never uses the current raw target.
Variant-mode pilot: current_e1_mae_received_prefix_bins = acquisition mae, final S received_prefix_bins, sample encoder frozen, final distortion mse. Normalized MAE uses normalized absolute error scaled by 2; raw_mae weights normalized error with per-slice source scales and the source-target raw mean absolute value.


Quantizer and conditional-prior fitting are separate; fitted priors use the ordinary warm schedule. No frozen-prior refit is measured.
Trim independently to the best 1/1 seeds per method by full-SI rANS equal-distortion gap against the mean O curve from all available O seeds; lower is better. The completed five-seed study uses all five O seeds as the reference.
Per-method ranking intervals (WMAPE dB): {'O': [-8.52041502175781, -2.8566515446830816], 'current_e1_mae_received_prefix_bins_n3600000': [-8.52041502175781, -5.225068854591618], 'current_e1_mae_received_prefix_bins_n11181642': None}.
Ranking intervals show each method's shared distortion span with the all-O mean curve; individual gaps use each pair's shared span. Aggregate matrix entries use each pair's shared distortion interval.
Unrankable curves are flagged; insufficient valid curves leave a trimmed method unavailable. Missing comparisons are —, without extrapolation.
Client exclusions: none; with/without symmetric client exclusions identical, 1/1 retained. Fit-seed trimming is separate selection per method against the all-O mean, not a matched-seed population estimate.
Average cumulative rates and raw WMAPE before conversion to dB and curve comparisons. Every reverse matrix entry is recomputed; negative favors the row.

| Method | Seed | Full-SI gap vs all-O mean (%) | Selected | Reason |
|---|---:|---:|---|---|
| O | 43 | 0.0 | True | retained |
| current_e1_mae_received_prefix_bins_n3600000 | 43 | 8.946580637315728 | True | retained |
| current_e1_mae_received_prefix_bins_n11181642 | 43 | — | False | unrankable stage curve or no shared span with all-O mean |

## untrimmed

Full-SI rANS (primary):

```text
                     O current_e1_mae_received_prefix_bins_n3600000 current_e1_mae_received_prefix_bins_n11181642
          O     +0.000     -8.212          —
current_e1_mae_received_prefix_bins_n3600000     +8.947     +0.000          —
current_e1_mae_received_prefix_bins_n11181642          —          —          —
```

Native transport:

```text
                     O current_e1_mae_received_prefix_bins_n3600000 current_e1_mae_received_prefix_bins_n11181642
          O     +0.000     -8.212          —
current_e1_mae_received_prefix_bins_n3600000     +8.947     +0.000          —
current_e1_mae_received_prefix_bins_n11181642          —          —          —
```

| Method | Stage | Marginal | Joint prior | Temporal prior | Full-SI prior | Native rANS | Temporal rANS | Full-SI rANS | WMAPE dB (raw %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| O | 1 | — | 0.251859 | — | 0.243858 | 0.248873 | — | 0.248873 | -2.856652 (71.972638%) |
| O | 2 | — | 0.436843 | — | 0.414024 | 0.419259 | — | 0.419259 | -5.070811 (55.777553%) |
| O | 3 | 1.519806 | 0.733659 | — | 0.700296 | 0.706208 | — | 0.706208 | -8.520415 (37.495509%) |
| current_e1_mae_received_prefix_bins_n3600000 | 1 | — | 0.502664 | — | 0.501256 | 0.510694 | — | 0.510694 | -5.225069 (54.795710%) |
| current_e1_mae_received_prefix_bins_n3600000 | 2 | — | 0.582264 | — | 0.579282 | 0.588958 | — | 0.588958 | -6.382810 (47.957829%) |
| current_e1_mae_received_prefix_bins_n3600000 | 3 | 1.974444 | 0.765804 | — | 0.761520 | 0.771625 | — | 0.771625 | -9.205960 (34.649901%) |
| current_e1_mae_received_prefix_bins_n11181642 | 1 | — | 0.805203 | — | 0.805203 | 0.809880 | — | 0.809880 | -9.511049 (33.453961%) |
| current_e1_mae_received_prefix_bins_n11181642 | 2 | — | 0.805203 | — | 0.805203 | 0.809880 | — | 0.809880 | -9.511049 (33.453961%) |
| current_e1_mae_received_prefix_bins_n11181642 | 3 | 2.374168 | 0.805203 | — | 0.805203 | 0.809880 | — | 0.809880 | -9.511049 (33.453961%) |

## trimmed

Full-SI rANS (primary):

```text
                     O current_e1_mae_received_prefix_bins_n3600000
          O     +0.000     -8.212
current_e1_mae_received_prefix_bins_n3600000     +8.947     +0.000
```

Native transport:

```text
                     O current_e1_mae_received_prefix_bins_n3600000
          O     +0.000     -8.212
current_e1_mae_received_prefix_bins_n3600000     +8.947     +0.000
```

| Method | Stage | Marginal | Joint prior | Temporal prior | Full-SI prior | Native rANS | Temporal rANS | Full-SI rANS | WMAPE dB (raw %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| O | 1 | — | 0.251859 | — | 0.243858 | 0.248873 | — | 0.248873 | -2.856652 (71.972638%) |
| O | 2 | — | 0.436843 | — | 0.414024 | 0.419259 | — | 0.419259 | -5.070811 (55.777553%) |
| O | 3 | 1.519806 | 0.733659 | — | 0.700296 | 0.706208 | — | 0.706208 | -8.520415 (37.495509%) |
| current_e1_mae_received_prefix_bins_n3600000 | 1 | — | 0.502664 | — | 0.501256 | 0.510694 | — | 0.510694 | -5.225069 (54.795710%) |
| current_e1_mae_received_prefix_bins_n3600000 | 2 | — | 0.582264 | — | 0.579282 | 0.588958 | — | 0.588958 | -6.382810 (47.957829%) |
| current_e1_mae_received_prefix_bins_n3600000 | 3 | 1.974444 | 0.765804 | — | 0.761520 | 0.771625 | — | 0.771625 | -9.205960 (34.649901%) |

## Acquisition and stage diagnostics

Sample rates include all acquisition planes and are already included in stage rates. Extra-plane stream growth and included stream overhead are shown separately.

The acquisition table reports every hard-decoded LWZQ stage before the replacement S fit. Occupancy and empirical entropy use the transmitted hard symbols; conditional prior cost is converted to bits per sampled symbol.

| Method | Seed | Stage | Raw WMAPE % | Occupied bins | Empirical entropy | H(stage | prefix, earlier extras) | Conditional prior | Flag |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| O | 43 | — | — | — | — | — | — | acquisition diagnostics unavailable |
| current_e1_mae_received_prefix_bins_n3600000 | 43 | 1 | 69.988573 | 2 | 0.621842 | — | 0.366307 | none |
| current_e1_mae_received_prefix_bins_n3600000 | 43 | 2 | 58.642777 | 2 | 0.653658 | — | 0.123508 | none |
| current_e1_mae_received_prefix_bins_n3600000 | 43 | 3 | 36.395144 | 2 | 0.508331 | — | 0.275625 | none |
| current_e1_mae_received_prefix_bins_n3600000 | 43 | 4 | 33.469236 | 2 | 0.589278 | 0.039074 | 0.039116 | none |
| current_e1_mae_received_prefix_bins_n11181642 | 43 | 1 | 70.034263 | 2 | 0.622491 | — | 0.366520 | none |
| current_e1_mae_received_prefix_bins_n11181642 | 43 | 2 | 58.672093 | 2 | 0.653672 | — | 0.123776 | none |
| current_e1_mae_received_prefix_bins_n11181642 | 43 | 3 | 36.395230 | 2 | 0.508561 | — | 0.275544 | none |
| current_e1_mae_received_prefix_bins_n11181642 | 43 | 4 | 33.453961 | 2 | 0.589443 | 0.039204 | 0.039363 | none |

### Final-extra-stage counterfactuals

These ablations affect only the final extra-symbol stage, so they do not isolate the aggregate contribution of all extra stages. The prefix-preserving shuffle permutes that row only within exact discrete prefix and earlier-extra contexts, retaining within-context counts but breaking alignment with continuous SI. The prior-mode counterfactual replaces that final transmitted symbol with the fitted decoder prior's argmax conditioned on SI and earlier symbols. It measures reliance on the final transmitted symbol while also changing decoder inputs; neither is an RD-optimality claim.

| Method | Seed | Actual sample WMAPE % | Final-stage prefix-conditioned shuffle % | Final-stage prior-mode % |
|---|---:|---:|---:|---:|
| O | 43 | — | — | — |
| current_e1_mae_received_prefix_bins_n3600000 | 43 | 33.469236 | 36.286167 | 35.225086 |
| current_e1_mae_received_prefix_bins_n11181642 | 43 | 33.453961 | 36.292659 | 35.213807 |

### Acquisition and final-fit summary

The acquisition measurements above describe the old model's sample stream. The RD curves and stage WMAPE below describe the newly fitted three-plane S codec.

| Method | Seed | Final acquisition WMAPE % | Sample prior b/full-gradient-float | Sample rANS b/full-gradient-float | Extra rANS b/full-gradient-float | Sample overhead b/full-gradient-float | Final S curve flags |
|---|---:|---:|---:|---:|---:|---:|---|
| O | 43 | — | — | — | — | — | none; zero symbol errors |
| current_e1_mae_received_prefix_bins_n3600000 | 43 | 33.469236 | 0.259032 | 0.263488 | 0.012327 | 0.005882 | none; zero symbol errors |
| current_e1_mae_received_prefix_bins_n11181642 | 43 | 33.453961 | 0.805203 | 0.809880 | 0.038565 | 0.005882 | nonmonotone final S distortion, stage 2 stream growth 0.000000 bpf, stage 3 stream growth 0.000000 bpf |

## Matched fit-seed comparisons

These individual gaps are diagnostics; aggregate comparisons use mean RD curves above.

| Variant | Seed | Full-SI rate change versus same-seed O % |
|---|---:|---:|
| current_e1_mae_received_prefix_bins_n3600000 | 43 | +8.946581 |
| current_e1_mae_received_prefix_bins_n11181642 | 43 | — |
