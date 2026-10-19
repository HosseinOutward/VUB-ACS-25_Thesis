# Seed-43 local spatial beta: whole-vector RD score

This is a receiver-side post-decoder diagnostic on the retained best S seed-43 packet. For each 3×3 convolution-weight tensor and decoded stage, one beta was fit by weighted-median L1 on received decoded sample labels only. The predictor averages all received labels among the available other taps in each finite 3×3 kernel (3 neighbors at corners, 5 at edges, 8 in the interior); its center tap is excluded. Fit and validation labels were split, while all received sample labels stayed in neighbor context. Unsampled coordinates with no received neighbor and all sampled coordinates are unchanged.

No model or prior was retrained, no raw target label entered beta fitting, and the packet/coder/prior are unchanged. The raw target was loaded only after beta freeze for full-vector scoring and exact regenerated ordinary-symbol digest verification. The S full-vector and sample rANS rates below are the retained bit costs and remain identical for the spatial result.

This is one client-0, round-5 trained-round diagnostic. Each WMAPE curve is averaged as raw percent before conversion to dB. Rates are cumulative bits per full-gradient float; the primary gap is full-SI rANS over pairwise shared distortion ranges.

## Stage outputs

| Curve | Stage | Full-SI rANS (b/float) | WMAPE dB (raw %) | Whole-vector gain vs original S (points) | Ordinary WMAPE raw (%) | Sample WMAPE raw (%) | Modified ordinary coefficients |
|---|---:|---:|---:|---:|---:|---:|---:|
| S spatial beta | 1 | 0.510694225 | -5.322410 (54.185051%) | +0.610672 | 64.018044 | 33.476658 | 4,637,496 |
| S spatial beta | 2 | 0.588958223 | -6.437152 (47.658722%) | +0.299114 | 54.392822 | 33.476658 | 4,637,496 |
| S spatial beta | 3 | 0.771624776 | -9.205962 (34.649895%) | +0.000000 | 35.206993 | 33.476658 | 0 |
| O | 1 | 0.248872929 | -2.856652 (71.972638%) | — | — | — | — |
| O | 2 | 0.419259354 | -5.070811 (55.777553%) | — | — | — | — |
| O | 3 | 0.706208265 | -8.520415 (37.495509%) | — | — | — | — |
| S_original | 1 | 0.510694225 | -5.225069 (54.795710%) | — | — | — | — |
| S_original | 2 | 0.588958223 | -6.382810 (47.957829%) | — | — | — | — |
| S_original | 3 | 0.771624776 | -9.205960 (34.649901%) | — | — | — | — |

## Exact directed equal-distortion gaps

Full-SI rANS, row versus column; negative favors the row. Reverse entries are recomputed.

```text
                     O S_original  S_spatial
          O     +0.000     -8.212     -7.561
 S_original     +8.947     +0.000     +0.424
  S_spatial     +8.180     -0.422     +0.000
```

Native transport is full-SI rANS for this one-client comparison:

```text
                     O S_original  S_spatial
          O     +0.000     -8.212     -7.561
 S_original     +8.947     +0.000     +0.424
  S_spatial     +8.180     -0.422     +0.000
```

S_original vs O: +8.947%.
S_spatial vs O: +8.180%.
Spatial beta vs original S: -0.422%.

## Metadata-size proxy

The proxy adds serialized `meta_data_size` plus `sample_metadata_size` to stage-1 rate as 8 MiB-scaled bytes per model float. It is approximate; standalone compressed metadata is not an exact additive wire fragment. Spatial beta adds no metadata, so its proxy rate equals the original S rate.

| Curve | Added metadata proxy (b/float) | Full-SI gap vs O |
|---|---:|---:|
| S_original | 0.001428055 | +9.062% |
| S_spatial | 0.001428055 | +8.295% |
| O | 0.000707588 | — |

## Cost and provenance

Ordinary rANS digest: `header=b9093c3f38bcb898 regenerated=b9093c3f38bcb898` (header and regenerated stream match). Sample coordinates are unchanged; the source sample-bin hash is `3d8b2a9986a777365f30c92748a6f8e2ba28d07b0da92c8baa6b86f368be7818`, sample-coordinate hash `d286c98d8509b7fa495425fe6effa596b8d6dbdfecfa55a83110aff7f2e7ce15`, beta artifact hash `de1d2c51aae9cf1ffa6e33beb6af3fc3b455fc1b81dffecd410bfe1ecc8c055e`, and raw target vector hash `7adfd1c464234afbe8299f27ec32685a363fd7bd4ac073dc71a0c594531af3b3`.

The measured sample coder cost remains 0.2634883141492099 b/float; sample prior estimate 0.2590319775044918 and coder overhead 0.005881783730868865 b/float are unchanged. The beta adjusts 4,637,496 ordinary coefficients at stages 1–2; stage 3 has zero fitted beta and no changed coordinates. All stages retain zero symbol errors.

The spatial beta improves seed-43 curve gap by less than one percentage point while leaving the final endpoint and all coded bits unchanged. Multi-seed repeat is not inferred from this one-seed diagnostic.
