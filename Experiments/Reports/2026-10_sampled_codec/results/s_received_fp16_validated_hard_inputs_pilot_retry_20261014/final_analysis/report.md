# Received FP16 hard-input validated-split pilot

Two seed-43 budgets use the same coordinate seed and deterministic stratified 80/20 received-sample split as the soft-input pilot. The hard mode uses straight-through one-hot decoder/prior inputs in joint quantizer training and hard inputs for heldout selection; all N current symbols are coded, the sample packet is charged once at stage 1, and the sample-trained prior is frozen during full-target evaluation. This remains a two-budget single-seed pilot.

The read-only comparison set includes matched O, the prior soft-input validated-split cases, and the current-best `current_e1_mae_received_prefix_bins` seed-43 run. The current-best reference uses its MAE received-prefix pipeline and is shown as a distinct benchmark.

Primary rates are full-SI rANS. Ordinary codec metadata is shown as a separate stage-1 proxy for every method, not added to the exact sample-packet cost a second time. The current-best and O sample acquisition costs follow their original protocol records.

## Stage RD measurements

Cumulative bits/float; marginal rate is the final total only. Distortion is raw WMAPE percent and its dB conversion.

| Method | Stage | Marginal | Joint / pre-fit prior | Full-SI prior | Full-SI rANS | WMAPE dB (raw %) |
|---|---:|---:|---:|---:|---:|---|
| O (read-only oracle) | 1 | — | 0.2518592 | 0.2438581 | 0.2488729 | -2.856652 (71.972638%) |
| O (read-only oracle) | 2 | — | 0.4368433 | 0.4140236 | 0.4192594 | -5.070811 (55.777553%) |
| O (read-only oracle) | 3 | 1.5198060 | 0.7336587 | 0.7002959 | 0.7062083 | -8.520415 (37.495509%) |
| S current best (MAE prefix) | 1 | — | 0.5026637 | 0.5012555 | 0.5106942 | -5.225069 (54.795710%) |
| S current best (MAE prefix) | 2 | — | 0.5822636 | 0.5792823 | 0.5889582 | -6.382810 (47.957829%) |
| S current best (MAE prefix) | 3 | 1.9744443 | 0.7658037 | 0.7615203 | 0.7716248 | -9.205960 (34.649901%) |
| S-20,000 soft inputs | 1 | — | 0.3811414 | 0.3811414 | 0.3869142 | -3.093789 (70.034263%) |
| S-20,000 soft inputs | 2 | — | 0.5049179 | 0.5049179 | 0.5107515 | -4.631368 (58.672093%) |
| S-20,000 soft inputs | 3 | 1.7993462 | 0.7804620 | 0.7804620 | 0.7859368 | -8.779112 (36.395226%) |
| S-20,000 hard inputs | 1 | — | 0.3752514 | 0.3752514 | 0.3807727 | -3.513048 (66.734066%) |
| S-20,000 hard inputs | 2 | — | 0.4814111 | 0.4814111 | 0.4871742 | -4.479320 (59.708204%) |
| S-20,000 hard inputs | 3 | 1.7435184 | 0.7498937 | 0.7498937 | 0.7566030 | -7.880366 (40.362839%) |
| S-100,000 soft inputs | 1 | — | 0.4306377 | 0.4306377 | 0.4360540 | -3.148897 (69.591333%) |
| S-100,000 soft inputs | 2 | — | 0.5368869 | 0.5368869 | 0.5426387 | -4.438704 (59.988060%) |
| S-100,000 soft inputs | 3 | 1.7993365 | 0.7927645 | 0.7927645 | 0.7991392 | -8.175764 (39.013221%) |
| S-100,000 hard inputs | 1 | — | 0.4290281 | 0.4290281 | 0.4344400 | -3.093789 (70.034263%) |
| S-100,000 hard inputs | 2 | — | 0.5507791 | 0.5507791 | 0.5566073 | -4.631368 (58.672093%) |
| S-100,000 hard inputs | 3 | 1.8509729 | 0.8266774 | 0.8266774 | 0.8328272 | -8.779112 (36.395226%) |

## Directed equal-distortion rate changes

Full square matrices compare row against column; negative favors the row. Each direction is independently recomputed over the shared distortion interval.

Primary full-SI rANS:

```text
            O (read-only oracle) S current best (MAE prefix) S-20,000 soft inputs S-20,000 hard inputs S-100,000 soft inputs S-100,000 hard inputs
O (read-only oracle)     +0.000     -8.212    -17.572    -18.483    -24.596    -23.628
S current best (MAE prefix)     +8.947     +0.000     -5.921     -8.014    -12.757    -12.037
S-20,000 soft inputs    +21.318     +6.294     +0.000     -0.157     -7.730     -7.250
S-20,000 hard inputs    +22.674     +8.712     +0.157     +0.000     -7.536     -7.256
S-100,000 soft inputs    +32.619    +14.622     +8.378     +8.151     +0.000     +0.298
S-100,000 hard inputs    +30.938    +13.685     +7.816     +7.823     -0.297     +0.000
```

With ordinary metadata proxy:

```text
            O (read-only oracle) S current best (MAE prefix) S-20,000 soft inputs S-20,000 hard inputs S-100,000 soft inputs S-100,000 hard inputs
O (read-only oracle)     +0.000     -8.230    -17.567    -18.479    -24.588    -23.622
S current best (MAE prefix)     +8.968     +0.000     -5.904     -7.991    -12.737    -12.021
S-20,000 soft inputs    +21.310     +6.275     +0.000     -0.159     -7.727     -7.249
S-20,000 hard inputs    +22.667     +8.685     +0.160     +0.000     -7.532     -7.253
S-100,000 soft inputs    +32.605    +14.596     +8.375     +8.145     +0.000     +0.296
S-100,000 hard inputs    +30.928    +13.664     +7.815     +7.820     -0.295     +0.000
```

## Received-sample provenance and fit selection

| Rows | Input mode | Train / validation | Split hash | Main draw cap / updates per accepted candidate | Main selected epoch / score | Prior selected epoch / CE (nats) | Sample packet bytes / bpf | Full-target prior refit rows |
|---:|---|---:|---|---:|---:|---:|---:|---:|
| 20,000 | soft | 16,001 / 3,999 | db9340f1e32ca3127ccd9bc387b641e48033408a2a36b7e5270f2ca923b57c92 | 16,001 / 105 | -1 / 38.804771 | -1 / 0.177261 | 20,437 / 0.0146218 | 0 |
| 20,000 | hard | 16,001 / 3,999 | db9340f1e32ca3127ccd9bc387b641e48033408a2a36b7e5270f2ca923b57c92 | 16,001 / 105 | 0 / 38.631847 | 5 / 0.168027 | 20,437 / 0.0146218 | 0 |
| 100,000 | soft | 79,995 / 20,005 | 2e0141d445771cf09eb63a464209c8fbafc04fb3c3282316a09d107c00ded00a | 79,995 / 455 | 1 / 39.419823 | 12 / 0.169704 | 92,594 / 0.0662472 | 0 |
| 100,000 | hard | 79,995 / 20,005 | 2e0141d445771cf09eb63a464209c8fbafc04fb3c3282316a09d107c00ded00a | 79,995 / 455 | -1 / 40.067482 | 14 / 0.176553 | 92,596 / 0.0662486 | 0 |

The hard-input flag is recorded as `sample_training_hard_inputs=true`. The separate prior trainer uses hard symbol contexts in both modes: the hard case records `sample_prior_fit_context=received_hard_symbols`, and the soft pilot predates that provenance field, while its fitter converts received bins to one-hot contexts internally. The ablation therefore changes the joint quantizer objective's decoder and in-model prior inputs, not the separate prior-context representation. Coordinate/split hashes match across modes; measured packet byte counts are reported separately. Quantizer and prior fits use only train rows; validation scores are receiver-only and no prior fit uses full-target rows.

## Model distribution

Encoder-only size is the worker downlink; decoder and prior weights remain server-side.

| Method | Ordinary metadata MiB | Metadata proxy bpf | Encoder-only MiB | Decoder/server MiB |
|---|---:|---:|---:|---:|
| O (read-only oracle) | 0.000943 | 0.0007076 | 0.416025 | 0.484607 |
| S current best (MAE prefix) | 0.000943 | 0.0007076 | 0.415945 | 0.484667 |
| S-20,000 soft inputs | 0.000944 | 0.0007083 | 0.415977 | 0.484706 |
| S-20,000 hard inputs | 0.000943 | 0.0007076 | 0.415940 | 0.484709 |
| S-100,000 soft inputs | 0.000943 | 0.0007076 | 0.416036 | 0.484674 |
| S-100,000 hard inputs | 0.000943 | 0.0007076 | 0.415983 | 0.484703 |
