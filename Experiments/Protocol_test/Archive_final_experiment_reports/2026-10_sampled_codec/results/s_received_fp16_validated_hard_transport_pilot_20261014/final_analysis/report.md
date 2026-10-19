# Received FP16 validated-split hard-input and hard-transport pilots

Seed-43 budgets use a common coordinate seed and deterministic stratified 80/20 received-sample split across the soft-input, hard-input, categorical-p, and hard-transport-NLL variants. Hard mode uses straight-through one-hot decoder/prior inputs in joint fitting. Categorical p uses deterministic softmax probabilities. Hard-transport NLL trains deterministic encoder softmax probabilities with the measured hard-symbol transport NLL plus a zero-valued expected-cross-entropy encoder-gradient surrogate; its distortion coefficient and categorical p remain unchanged. All N current symbols are coded, the sample packet is charged once at stage 1, and the sample-trained prior is frozen during full-target evaluation. These remain two-budget single-seed pilots.

The read-only comparison set includes matched O, the validated soft/hard/categorical controls, and the current-best `current_e1_mae_received_prefix_bins` seed-43 run. The current-best reference uses its MAE received-prefix pipeline and is shown as a distinct benchmark.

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
| S-20,000 hard categorical p | 1 | — | 0.3811414 | 0.3811414 | 0.3869142 | -3.093789 (70.034263%) |
| S-20,000 hard categorical p | 2 | — | 0.5049179 | 0.5049179 | 0.5107515 | -4.631368 (58.672093%) |
| S-20,000 hard categorical p | 3 | 1.7993462 | 0.7804620 | 0.7804620 | 0.7859368 | -8.779112 (36.395226%) |
| S-20,000 hard transport NLL | 1 | — | 0.3811457 | 0.3811457 | 0.3869185 | -3.093789 (70.034263%) |
| S-20,000 hard transport NLL | 2 | — | 0.5049222 | 0.5049222 | 0.5107558 | -4.631368 (58.672093%) |
| S-20,000 hard transport NLL | 3 | 1.7993505 | 0.7804663 | 0.7804663 | 0.7859411 | -8.779112 (36.395226%) |
| S-100,000 soft inputs | 1 | — | 0.4306377 | 0.4306377 | 0.4360540 | -3.148897 (69.591333%) |
| S-100,000 soft inputs | 2 | — | 0.5368869 | 0.5368869 | 0.5426387 | -4.438704 (59.988060%) |
| S-100,000 soft inputs | 3 | 1.7993365 | 0.7927645 | 0.7927645 | 0.7991392 | -8.175764 (39.013221%) |
| S-100,000 hard inputs | 1 | — | 0.4290281 | 0.4290281 | 0.4344400 | -3.093789 (70.034263%) |
| S-100,000 hard inputs | 2 | — | 0.5507791 | 0.5507791 | 0.5566073 | -4.631368 (58.672093%) |
| S-100,000 hard inputs | 3 | 1.8509729 | 0.8266774 | 0.8266774 | 0.8328272 | -8.779112 (36.395226%) |
| S-100,000 hard categorical p | 1 | — | 0.4290462 | 0.4290462 | 0.4344879 | -3.093789 (70.034263%) |
| S-100,000 hard categorical p | 2 | — | 0.5505443 | 0.5505443 | 0.5563748 | -4.631368 (58.672093%) |
| S-100,000 hard categorical p | 3 | 1.8509722 | 0.8267736 | 0.8267736 | 0.8326920 | -8.779112 (36.395226%) |
| S-100,000 hard transport NLL | 1 | — | 0.4290827 | 0.4290827 | 0.4345158 | -3.093789 (70.034263%) |
| S-100,000 hard transport NLL | 2 | — | 0.5502331 | 0.5502331 | 0.5558361 | -4.631368 (58.672093%) |
| S-100,000 hard transport NLL | 3 | 1.8509744 | 0.8274575 | 0.8274575 | 0.8331435 | -8.779112 (36.395226%) |

## Directed equal-distortion rate changes

Full square matrices compare row against column; negative favors the row. Each direction is independently recomputed over the shared distortion interval.

Primary full-SI rANS:

```text
            O (read-only oracle) S current best (MAE prefix) S-20,000 soft inputs S-20,000 hard inputs S-20,000 hard categorical p S-20,000 hard transport NLL S-100,000 soft inputs S-100,000 hard inputs S-100,000 hard categorical p S-100,000 hard transport NLL
O (read-only oracle)     +0.000     -8.212    -17.572    -18.483    -17.572    -17.573    -24.596    -23.628    -23.609    -23.594
S current best (MAE prefix)     +8.947     +0.000     -5.921     -8.014     -5.921     -5.922    -12.757    -12.037    -12.016    -12.019
S-20,000 soft inputs    +21.318     +6.294     +0.000     -0.157     +0.000     -0.001     -7.730     -7.250     -7.227     -7.212
S-20,000 hard inputs    +22.674     +8.712     +0.157     +0.000     +0.157     +0.157     -7.536     -7.256     -7.229     -7.200
S-20,000 hard categorical p    +21.318     +6.294     +0.000     -0.157     +0.000     -0.001     -7.730     -7.250     -7.227     -7.212
S-20,000 hard transport NLL    +21.319     +6.295     +0.001     -0.157     +0.001     +0.000     -7.729     -7.249     -7.226     -7.211
S-100,000 soft inputs    +32.619    +14.622     +8.378     +8.151     +8.378     +8.377     +0.000     +0.298     +0.324     +0.350
S-100,000 hard inputs    +30.938    +13.685     +7.816     +7.823     +7.816     +7.816     -0.297     +0.000     +0.025     +0.041
S-100,000 hard categorical p    +30.905    +13.656     +7.790     +7.793     +7.790     +7.789     -0.323     -0.025     +0.000     +0.016
S-100,000 hard transport NLL    +30.879    +13.661     +7.773     +7.759     +7.773     +7.772     -0.349     -0.041     -0.016     +0.000
```

With ordinary metadata proxy:

```text
            O (read-only oracle) S current best (MAE prefix) S-20,000 soft inputs S-20,000 hard inputs S-20,000 hard categorical p S-20,000 hard transport NLL S-100,000 soft inputs S-100,000 hard inputs S-100,000 hard categorical p S-100,000 hard transport NLL
O (read-only oracle)     +0.000     -8.230    -17.567    -18.479    -17.567    -17.567    -24.588    -23.622    -23.603    -23.587
S current best (MAE prefix)     +8.968     +0.000     -5.904     -7.991     -5.904     -5.905    -12.737    -12.021    -11.999    -12.003
S-20,000 soft inputs    +21.310     +6.275     +0.000     -0.159     +0.000     -0.001     -7.727     -7.249     -7.226     -7.211
S-20,000 hard inputs    +22.667     +8.685     +0.160     +0.000     +0.160     +0.159     -7.532     -7.253     -7.227     -7.197
S-20,000 hard categorical p    +21.310     +6.275     +0.000     -0.159     +0.000     -0.001     -7.727     -7.249     -7.226     -7.211
S-20,000 hard transport NLL    +21.311     +6.275     +0.001     -0.159     +0.001     +0.000     -7.727     -7.248     -7.225     -7.210
S-100,000 soft inputs    +32.605    +14.596     +8.375     +8.145     +8.375     +8.374     +0.000     +0.296     +0.323     +0.348
S-100,000 hard inputs    +30.928    +13.664     +7.815     +7.820     +7.815     +7.814     -0.295     +0.000     +0.025     +0.041
S-100,000 hard categorical p    +30.895    +13.636     +7.788     +7.790     +7.788     +7.788     -0.322     -0.025     +0.000     +0.016
S-100,000 hard transport NLL    +30.869    +13.640     +7.771     +7.756     +7.771     +7.771     -0.347     -0.041     -0.016     +0.000
```

## Received-sample provenance and fit selection

| Rows | Input mode | Train / validation | Split hash | Main draw cap / updates per accepted candidate | Main selected epoch / score | Prior selected epoch / CE (nats) | Sample packet bytes / bpf | Full-target prior refit rows |
|---:|---|---:|---|---:|---:|---:|---:|---:|
| 20,000 | soft | 16,001 / 3,999 | db9340f1e32ca3127ccd9bc387b641e48033408a2a36b7e5270f2ca923b57c92 | 16,001 / 105 | -1 / 38.804771 | -1 / 0.177261 | 20,437 / 0.0146218 | 0 |
| 20,000 | hard | 16,001 / 3,999 | db9340f1e32ca3127ccd9bc387b641e48033408a2a36b7e5270f2ca923b57c92 | 16,001 / 105 | 0 / 38.631847 | 5 / 0.168027 | 20,437 / 0.0146218 | 0 |
| 20,000 | categorical | 16,001 / 3,999 | db9340f1e32ca3127ccd9bc387b641e48033408a2a36b7e5270f2ca923b57c92 | 16,001 / 105 | -1 / 38.804771 | -1 / 0.177261 | 20,437 / 0.0146218 | 0 |
| 20,000 | hard transport NLL | 16,001 / 3,999 | db9340f1e32ca3127ccd9bc387b641e48033408a2a36b7e5270f2ca923b57c92 | 16,001 / 105 | -1 / 38.804771 | -1 / 0.177261 | 20,443 / 0.0146261 | 0 |
| 100,000 | soft | 79,995 / 20,005 | 2e0141d445771cf09eb63a464209c8fbafc04fb3c3282316a09d107c00ded00a | 79,995 / 455 | 1 / 39.419823 | 12 / 0.169704 | 92,594 / 0.0662472 | 0 |
| 100,000 | hard | 79,995 / 20,005 | 2e0141d445771cf09eb63a464209c8fbafc04fb3c3282316a09d107c00ded00a | 79,995 / 455 | -1 / 40.067482 | 14 / 0.176553 | 92,596 / 0.0662486 | 0 |
| 100,000 | categorical | 79,995 / 20,005 | 2e0141d445771cf09eb63a464209c8fbafc04fb3c3282316a09d107c00ded00a | 79,995 / 455 | -1 / 40.067482 | 14 / 0.176301 | 92,595 / 0.0662479 | 0 |
| 100,000 | hard transport NLL | 79,995 / 20,005 | 2e0141d445771cf09eb63a464209c8fbafc04fb3c3282316a09d107c00ded00a | 79,995 / 455 | -1 / 40.067482 | 14 / 0.176621 | 92,598 / 0.0662500 | 0 |

The hard-input flag is recorded as `sample_training_hard_inputs=true`. The separate prior trainer uses hard symbol contexts in all modes: new cases record `sample_prior_fit_context=received_hard_symbols`, and the soft pilot predates that provenance field while its fitter converts received bins to one-hot contexts internally. Categorical p changes the joint quantizer's in-model prior distribution to deterministic softmax probabilities; the hard-transport NLL variant keeps that p and changes the encoder-side rate objective to the actual hard-symbol NLL with the zero-valued expected-CE gradient surrogate. Coordinate/split hashes match across variants; measured packet byte counts are reported separately. Quantizer and prior fits use only train rows; validation scores are receiver-only and no prior fit uses full-target rows.

## Model distribution

Encoder-only size is the worker downlink; decoder and prior weights remain server-side.

| Method | Ordinary metadata MiB | Metadata proxy bpf | Encoder-only MiB | Decoder/server MiB |
|---|---:|---:|---:|---:|
| O (read-only oracle) | 0.000943 | 0.0007076 | 0.416025 | 0.484607 |
| S current best (MAE prefix) | 0.000943 | 0.0007076 | 0.415945 | 0.484667 |
| S-20,000 soft inputs | 0.000944 | 0.0007083 | 0.415977 | 0.484706 |
| S-20,000 hard inputs | 0.000943 | 0.0007076 | 0.415940 | 0.484709 |
| S-20,000 hard categorical p | 0.000944 | 0.0007083 | 0.415949 | 0.484677 |
| S-20,000 hard transport NLL | 0.000943 | 0.0007076 | 0.415954 | 0.484687 |
| S-100,000 soft inputs | 0.000943 | 0.0007076 | 0.416036 | 0.484674 |
| S-100,000 hard inputs | 0.000943 | 0.0007076 | 0.415983 | 0.484703 |
| S-100,000 hard categorical p | 0.000944 | 0.0007083 | 0.415964 | 0.484672 |
| S-100,000 hard transport NLL | 0.000944 | 0.0007083 | 0.415961 | 0.484672 |
