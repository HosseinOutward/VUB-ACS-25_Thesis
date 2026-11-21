# Practical S extra-plane sweep versus O

COMPLETE: {'received_fp16_training_message_validated_split_hard_categorical_prior_n20000': [43], 'received_fp16_training_message_validated_split_hard_categorical_prior_n100000': [43], 'O': [43]}

O is imported read-only from /home/hojjat/Hossein_folder/Projects/FL_WZ_Quant/_/experiments/s_dedicated_refiner_coldfit_five_seed_20261011; its target and starting-model hashes match this candidate.
Fixed SVHN client 0, round 5; trace/starting seed 43; fit/sample seeds vary. One trained round, no frozen window.
All methods use the same retained starting weights and 150 decoder-visible SI columns. O uses the full current target; S fits decoded LWZQ samples only.
S uses per-case budget overrides (global default 20,000), 3 ordinary planes plus the declared extra planes, 35 epochs, LR 0.000850922952939808, tau 0.5, batch 6250.
Sample symbols are rANS compressed with the retained model before fitting S; all acquisition bytes are charged from stage 1. Normalization and sample coordinates are transmitted metadata.
Budget variants use 20,000, 100,000 sampled positions. Each size uses the configured coordinate seed with an independent no-replacement draw; these subsets are not guaranteed to be nested.
Model distribution and prior availability retain O's existing assumption. Native transport is full-SI rANS for both O and S.
This run contains only new S fits; compare against the explicitly named read-only reference records in the postprocessed study report. Full-vector full-SI rANS remains primary and sample WMAPE is diagnostic.
S trains all ordinary plus extra planes, then deploys the three-plane prefix. Sample refinement therefore changes both acquired labels and the fit objective.
Variant-mode pilot: received_fp16_training_message_validated_split_hard_categorical_prior = acquisition mse, final S reencode_teacher, sample encoder trainable, final distortion mse. Normalized MAE uses normalized absolute error scaled by 2; raw_mae weights normalized error with per-slice source scales and the source-target raw mean absolute value.
Received-FP16 validated-split S fits with straight-through hard decoder/prior inputs and categorical-softmax prior probabilities in its joint objective, using the deterministic 80% received-sample partition; checkpoints use heldout hard-symbol RD/conditional CE in nats on the remaining 20%. Per-epoch train/heldout hard-RD traces are diagnostic; heldout score alone selects checkpoints. It codes all target coordinates. The full compressed message packet is charged once at stage 1; encoder feedback is reported separately as downlink cost, and decoder weights are not counted as downlink. Prior weights are frozen during full-target evaluation.

Quantizer and conditional-prior fitting are separate; fitted priors use the ordinary warm schedule. No frozen-prior refit is measured.
Trim independently to the best 1/1 seeds per method by full-SI rANS equal-distortion gap against the mean O curve from all available O seeds; lower is better. The completed five-seed study uses all five O seeds as the reference.
Per-method ranking intervals (WMAPE dB): {'received_fp16_training_message_validated_split_hard_categorical_prior_n20000': [-8.52041502175781, -3.0937887525165966], 'received_fp16_training_message_validated_split_hard_categorical_prior_n100000': [-8.52041502175781, -3.0937887525165966], 'O': [-8.52041502175781, -2.8566515446830816]}.
Ranking intervals show each method's shared distortion span with the all-O mean curve; individual gaps use each pair's shared span. Aggregate matrix entries use each pair's shared distortion interval.
Unrankable curves are flagged; insufficient valid curves leave a trimmed method unavailable. Missing comparisons are —, without extrapolation.
Client exclusions: none; with/without symmetric client exclusions identical, 1/1 retained. Fit-seed trimming is separate selection per method against the all-O mean, not a matched-seed population estimate.
Average cumulative rates and raw WMAPE before conversion to dB and curve comparisons. Every reverse matrix entry is recomputed; negative favors the row.

| Method | Seed | Full-SI gap vs all-O mean (%) | Selected | Reason |
|---|---:|---:|---|---|
| received_fp16_training_message_validated_split_hard_categorical_prior_n20000 | 43 | 21.318375201383073 | True | retained |
| received_fp16_training_message_validated_split_hard_categorical_prior_n100000 | 43 | 30.90510526147984 | True | retained |
| O | 43 | 0.0 | True | retained |

## untrimmed

Full-SI rANS (primary):

```text
            received_fp16_training_message_validated_split_hard_categorical_prior_n20000 received_fp16_training_message_validated_split_hard_categorical_prior_n100000          O
received_fp16_training_message_validated_split_hard_categorical_prior_n20000     +0.000     -7.227    +21.318
received_fp16_training_message_validated_split_hard_categorical_prior_n100000     +7.790     +0.000    +30.905
          O    -17.572    -23.609     +0.000
```

Native transport:

```text
            received_fp16_training_message_validated_split_hard_categorical_prior_n20000 received_fp16_training_message_validated_split_hard_categorical_prior_n100000          O
received_fp16_training_message_validated_split_hard_categorical_prior_n20000     +0.000     -7.227    +21.318
received_fp16_training_message_validated_split_hard_categorical_prior_n100000     +7.790     +0.000    +30.905
          O    -17.572    -23.609     +0.000
```

| Method | Stage | Marginal | Joint prior | Temporal prior | Full-SI prior | Native rANS | Temporal rANS | Full-SI rANS | WMAPE dB (raw %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| received_fp16_training_message_validated_split_hard_categorical_prior_n20000 | 1 | — | 0.381141 | — | 0.381141 | 0.386914 | — | 0.386914 | -3.093789 (70.034263%) |
| received_fp16_training_message_validated_split_hard_categorical_prior_n20000 | 2 | — | 0.504918 | — | 0.504918 | 0.510751 | — | 0.510751 | -4.631368 (58.672093%) |
| received_fp16_training_message_validated_split_hard_categorical_prior_n20000 | 3 | 1.799346 | 0.780462 | — | 0.780462 | 0.785937 | — | 0.785937 | -8.779112 (36.395226%) |
| received_fp16_training_message_validated_split_hard_categorical_prior_n100000 | 1 | — | 0.429046 | — | 0.429046 | 0.434488 | — | 0.434488 | -3.093789 (70.034263%) |
| received_fp16_training_message_validated_split_hard_categorical_prior_n100000 | 2 | — | 0.550544 | — | 0.550544 | 0.556375 | — | 0.556375 | -4.631368 (58.672093%) |
| received_fp16_training_message_validated_split_hard_categorical_prior_n100000 | 3 | 1.850972 | 0.826774 | — | 0.826774 | 0.832692 | — | 0.832692 | -8.779112 (36.395226%) |
| O | 1 | — | 0.251859 | — | 0.243858 | 0.248873 | — | 0.248873 | -2.856652 (71.972638%) |
| O | 2 | — | 0.436843 | — | 0.414024 | 0.419259 | — | 0.419259 | -5.070811 (55.777553%) |
| O | 3 | 1.519806 | 0.733659 | — | 0.700296 | 0.706208 | — | 0.706208 | -8.520415 (37.495509%) |

## trimmed

Full-SI rANS (primary):

```text
            received_fp16_training_message_validated_split_hard_categorical_prior_n20000 received_fp16_training_message_validated_split_hard_categorical_prior_n100000          O
received_fp16_training_message_validated_split_hard_categorical_prior_n20000     +0.000     -7.227    +21.318
received_fp16_training_message_validated_split_hard_categorical_prior_n100000     +7.790     +0.000    +30.905
          O    -17.572    -23.609     +0.000
```

Native transport:

```text
            received_fp16_training_message_validated_split_hard_categorical_prior_n20000 received_fp16_training_message_validated_split_hard_categorical_prior_n100000          O
received_fp16_training_message_validated_split_hard_categorical_prior_n20000     +0.000     -7.227    +21.318
received_fp16_training_message_validated_split_hard_categorical_prior_n100000     +7.790     +0.000    +30.905
          O    -17.572    -23.609     +0.000
```

| Method | Stage | Marginal | Joint prior | Temporal prior | Full-SI prior | Native rANS | Temporal rANS | Full-SI rANS | WMAPE dB (raw %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| received_fp16_training_message_validated_split_hard_categorical_prior_n20000 | 1 | — | 0.381141 | — | 0.381141 | 0.386914 | — | 0.386914 | -3.093789 (70.034263%) |
| received_fp16_training_message_validated_split_hard_categorical_prior_n20000 | 2 | — | 0.504918 | — | 0.504918 | 0.510751 | — | 0.510751 | -4.631368 (58.672093%) |
| received_fp16_training_message_validated_split_hard_categorical_prior_n20000 | 3 | 1.799346 | 0.780462 | — | 0.780462 | 0.785937 | — | 0.785937 | -8.779112 (36.395226%) |
| received_fp16_training_message_validated_split_hard_categorical_prior_n100000 | 1 | — | 0.429046 | — | 0.429046 | 0.434488 | — | 0.434488 | -3.093789 (70.034263%) |
| received_fp16_training_message_validated_split_hard_categorical_prior_n100000 | 2 | — | 0.550544 | — | 0.550544 | 0.556375 | — | 0.556375 | -4.631368 (58.672093%) |
| received_fp16_training_message_validated_split_hard_categorical_prior_n100000 | 3 | 1.850972 | 0.826774 | — | 0.826774 | 0.832692 | — | 0.832692 | -8.779112 (36.395226%) |
| O | 1 | — | 0.251859 | — | 0.243858 | 0.248873 | — | 0.248873 | -2.856652 (71.972638%) |
| O | 2 | — | 0.436843 | — | 0.414024 | 0.419259 | — | 0.419259 | -5.070811 (55.777553%) |
| O | 3 | 1.519806 | 0.733659 | — | 0.700296 | 0.706208 | — | 0.706208 | -8.520415 (37.495509%) |

## Acquisition and stage diagnostics

Sample rates include all acquisition planes and are already included in stage rates. Extra-plane stream growth and included stream overhead are shown separately.

The acquisition table reports every hard-decoded LWZQ stage before the replacement S fit. Occupancy and empirical entropy use the transmitted hard symbols; conditional prior cost is converted to bits per sampled symbol.

| Method | Seed | Stage | Raw WMAPE % | Occupied bins | Empirical entropy | H(stage | prefix, earlier extras) | Conditional prior | Flag |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| received_fp16_training_message_validated_split_hard_categorical_prior_n20000 | 43 | — | — | — | — | — | — | acquisition diagnostics unavailable |
| received_fp16_training_message_validated_split_hard_categorical_prior_n100000 | 43 | — | — | — | — | — | — | acquisition diagnostics unavailable |
| O | 43 | — | — | — | — | — | — | acquisition diagnostics unavailable |

### Final-extra-stage counterfactuals

These ablations affect only the final extra-symbol stage, so they do not isolate the aggregate contribution of all extra stages. The prefix-preserving shuffle permutes that row only within exact discrete prefix and earlier-extra contexts, retaining within-context counts but breaking alignment with continuous SI. The prior-mode counterfactual replaces that final transmitted symbol with the fitted decoder prior's argmax conditioned on SI and earlier symbols. It measures reliance on the final transmitted symbol while also changing decoder inputs; neither is an RD-optimality claim.

| Method | Seed | Actual sample WMAPE % | Final-stage prefix-conditioned shuffle % | Final-stage prior-mode % |
|---|---:|---:|---:|---:|
| received_fp16_training_message_validated_split_hard_categorical_prior_n20000 | 43 | 0.017385 | — | — |
| received_fp16_training_message_validated_split_hard_categorical_prior_n100000 | 43 | 0.017610 | — | — |
| O | 43 | — | — | — |

### Acquisition and final-fit summary

The acquisition measurements above describe the old model's sample stream. The RD curves and stage WMAPE below describe the newly fitted three-plane S codec.

| Method | Seed | Final acquisition WMAPE % | Sample prior b/full-gradient-float | Sample rANS b/full-gradient-float | Extra rANS b/full-gradient-float | Sample overhead b/full-gradient-float | Final S curve flags |
|---|---:|---:|---:|---:|---:|---:|---|
| received_fp16_training_message_validated_split_hard_categorical_prior_n20000 | 43 | 0.017385 | — | 0.014622 | 0.000000 | 0.000000 | none; zero symbol errors |
| received_fp16_training_message_validated_split_hard_categorical_prior_n100000 | 43 | 0.017610 | — | 0.066248 | 0.000000 | 0.000000 | none; zero symbol errors |
| O | 43 | — | — | — | — | — | none; zero symbol errors |

## Matched fit-seed comparisons

These individual gaps are diagnostics; aggregate comparisons use mean RD curves above.

| Variant | Seed | Full-SI rate change versus same-seed O % |
|---|---:|---:|
| received_fp16_training_message_validated_split_hard_categorical_prior_n20000 | 43 | +21.318375 |
| received_fp16_training_message_validated_split_hard_categorical_prior_n100000 | 43 | +30.905105 |
