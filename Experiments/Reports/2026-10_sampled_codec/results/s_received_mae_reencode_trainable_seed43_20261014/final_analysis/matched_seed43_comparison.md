# Matched seed-43 S encoder-fit pilot

The candidate keeps normalized-MAE acquisition, the acquired coordinates, decoded symbol stream and metadata fixed. It changes final S fitting from received-prefix bins with a frozen encoder to reencoded teacher labels with a trainable encoder. The candidate fits only use decoded acquired samples; no current-target labels enter fitting. O and the frozen-encoder S curve are read-only controls.

This is one client-0, round-5 trained-round diagnostic. All curves have zero symbol errors. The candidate has a nonmonotone WMAPE curve, so the protocol's piecewise-linear equal-distortion RD gap is unavailable for every comparison involving it.

## Matched staged RD values

Cumulative rates are bits per full-gradient float. `—` means the corresponding fine-tuned prior source was not recorded.

| Method | Stage | Marginal | Joint/pre-fit prior | Temporal prior | Full-SI prior | Native rANS | Temporal rANS | Full-SI rANS | WMAPE dB (raw %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| O | 1 | — | 0.251859 | — | 0.243858 | 0.248873 | — | 0.248873 | -2.856652 (71.972638%) |
| O | 2 | — | 0.436843 | — | 0.414024 | 0.419259 | — | 0.419259 | -5.070811 (55.777553%) |
| O | 3 | 1.519806 | 0.733659 | — | 0.700296 | 0.706208 | — | 0.706208 | -8.520415 (37.495509%) |
| S_frozen | 1 | — | 0.502664 | — | 0.501256 | 0.510694 | — | 0.510694 | -5.225069 (54.795710%) |
| S_frozen | 2 | — | 0.582264 | — | 0.579282 | 0.588958 | — | 0.588958 | -6.382810 (47.957829%) |
| S_frozen | 3 | 1.974444 | 0.765804 | — | 0.761520 | 0.771625 | — | 0.771625 | -9.205960 (34.649901%) |
| S_trainable_reencode | 1 | — | 0.490729 | — | 0.488648 | 0.498022 | — | 0.498022 | -5.153031 (55.252055%) |
| S_trainable_reencode | 2 | — | 0.696215 | — | 0.612527 | 0.622062 | — | 0.622062 | -4.723408 (58.053657%) |
| S_trainable_reencode | 3 | 1.852618 | 0.904942 | — | 0.784244 | 0.794087 | — | 0.794087 | -9.311637 (34.230888%) |

## Directed full-curve rate gaps

Full-SI rANS, row versus column; negative favors the row.

```text
                     O   S_frozen S_trainable_reencode
          O     +0.000     -8.212          —
   S_frozen     +8.947     +0.000          —
S_trainable_reencode          —          —          —
```

Native transport, row versus column; negative favors the row. The entries equal full-SI rANS in this one-client comparison.

```text
                     O   S_frozen S_trainable_reencode
          O     +0.000     -8.212          —
   S_frozen     +8.947     +0.000          —
S_trainable_reencode          —          —          —
```

The valid frozen-S vs O curve gap is +8.947% over their shared distortion interval. Candidate entries are unavailable because its WMAPE changes from 55.252% to 58.054% between stages 1 and 2.

## Acquisition parity and endpoint context

The decoded acquired rANS symbol stream hash is `e2c9ec86f59f2dc2bd9d8881b684a9df7a4c6996d31cab1bbb5c8d3ae1f714b5` (368,279 bytes). Coordinate hash `d286c98d8509b7fa495425fe6effa596b8d6dbdfecfa55a83110aff7f2e7ce15` and normalization metadata hash `d487aaa8aeb13266edbcce5676a0c6702d5e7cee3304571c5504d55a36d9d1c8` match the frozen-encoder reference. Acquired sample WMAPE and coded sample rate match exactly at 33.469236% and 0.263488314 b/float. The outer compressed sample packet differs by 1 byte due to container serialization; its symbol stream and metadata are identical.

At the final stage the trainable-encoder candidate reaches 34.231% WMAPE versus 34.650% for frozen S, while cumulative full-SI rANS is 0.794087 versus 0.771625 b/float. Its middle stage worsens to 58.054% WMAPE, so this endpoint improvement does not establish a valid curve-level RD gain.

The measured sample coder rate is already included in the RD curves. A metadata-size proxy adds 0.000721 b/float to candidate cumulative rates and 0.000720 b/float to frozen-S cumulative rates; it is approximate because it converts the standalone compressed metadata size. The valid frozen-S gap against O changes from +8.947% coded to +9.073% with this proxy. The candidate remains unrankable.

The new and reference manifests match in retained target, decoder SI, baseline weights and numerical runtime. The full-SI rANS round trip recorded zero symbol errors.
