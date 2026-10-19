# Matched seed-43 normalized-MAE final-fit pilot

The candidate keeps the S acquisition refiner, normalized-MAE sample acquisition, sample coordinates, decoded symbols, and metadata fixed. It changes only the final S decoder distortion from MSE to normalized MAE; the encoder remains frozen to the received prefix bins, and the prior cross-entropy still scores those received symbols. O and the frozen-prefix MSE S run are read-only controls.

This is a one-client, round-5 trained-round diagnostic. All records have zero symbol errors. All three stage WMAPE curves are monotone and the candidate has a valid equal-distortion comparison over the shared distortion range.

## Matched staged RD values

Rates are cumulative bits per full-gradient float. Missing measurements are `—`.

| Method | Stage | Marginal | Joint/pre-fit prior | Temporal prior | Full-SI prior | Native rANS | Temporal rANS | Full-SI rANS | WMAPE dB (raw %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| O | 1 | — | 0.251859 | — | 0.243858 | 0.248873 | — | 0.248873 | -2.856652 (71.972638%) |
| O | 2 | — | 0.436843 | — | 0.414024 | 0.419259 | — | 0.419259 | -5.070811 (55.777553%) |
| O | 3 | 1.519806 | 0.733659 | — | 0.700296 | 0.706208 | — | 0.706208 | -8.520415 (37.495509%) |
| S_frozen_MSE | 1 | — | 0.502664 | — | 0.501256 | 0.510694 | — | 0.510694 | -5.225069 (54.795710%) |
| S_frozen_MSE | 2 | — | 0.582264 | — | 0.579282 | 0.588958 | — | 0.588958 | -6.382810 (47.957829%) |
| S_frozen_MSE | 3 | 1.974444 | 0.765804 | — | 0.761520 | 0.771625 | — | 0.771625 | -9.205960 (34.649901%) |
| S_frozen_normalized_MAE | 1 | — | 0.502679 | — | 0.501281 | 0.510661 | — | 0.510661 | -5.208792 (54.898493%) |
| S_frozen_normalized_MAE | 2 | — | 0.582650 | — | 0.579277 | 0.588779 | — | 0.588779 | -6.090041 (49.601861%) |
| S_frozen_normalized_MAE | 3 | 1.974444 | 0.766229 | — | 0.761639 | 0.771668 | — | 0.771668 | -9.229457 (34.556295%) |

## Directed full-curve rate gaps

Full-SI rANS, row versus column; negative favors the row. Reverse entries are recomputed.

```text
                     O S_frozen_MSE S_frozen_normalized_MAE
          O     +0.000     -8.212     -9.815
S_frozen_MSE     +8.947     +0.000     -1.403
S_frozen_normalized_MAE    +10.883     +1.423     +0.000
```

Native transport:

```text
                     O S_frozen_MSE S_frozen_normalized_MAE
          O     +0.000     -8.212     -9.815
S_frozen_MSE     +8.947     +0.000     -1.403
S_frozen_normalized_MAE    +10.883     +1.423     +0.000
```

S_frozen_MSE vs O full-SI gap: +8.947% over the shared distortion interval.
S_frozen_normalized_MAE vs O full-SI gap: +10.883% over the shared distortion interval.

Switching the final fit from MSE to normalized MAE changes equal-distortion rate by +1.423% versus the frozen-prefix MSE S baseline. The candidate final endpoint is 34.556% WMAPE at 0.771668 b/float; the baseline endpoint is 34.650% at 0.771625 b/float.

## Acquisition parity

Decoded sample rANS stream hash `e2c9ec86f59f2dc2bd9d8881b684a9df7a4c6996d31cab1bbb5c8d3ae1f714b5` and length 368,279 bytes; sample coordinate hash `d286c98d8509b7fa495425fe6effa596b8d6dbdfecfa55a83110aff7f2e7ce15`; normalization metadata hash `d487aaa8aeb13266edbcce5676a0c6702d5e7cee3304571c5504d55a36d9d1c8`. Outlier positions, scales, signs, acquired sample WMAPE, prior, and coder measurements match the frozen-prefix MSE reference exactly.

The serialized outer sample wrappers have equal lengths (369,248 bytes), although the wrapper bytes differ; decoded symbol stream and metadata are identical. The acquired sample WMAPE is 33.469236% and its measured coded rate is 0.263488314 b/float. This sample rate is already included in the full-vector RD curves.

The O, baseline S and candidate manifests match the retained target, decoder SI, baseline weights, and numerical runtime. Full-SI rANS round trips recorded zero symbol errors.
