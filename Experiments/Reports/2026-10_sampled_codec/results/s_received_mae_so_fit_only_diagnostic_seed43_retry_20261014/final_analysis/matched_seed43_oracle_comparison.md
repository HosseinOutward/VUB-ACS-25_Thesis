# Seed-43 matched SO fit-only diagnostic

The candidate changes only final S fitting labels to raw current-target values at the already transmitted sample coordinates. It is an oracle control: the labels are unavailable at the receiver, and the candidate is marked `sample_setup_deployable=false`. The candidate-only run did not refit O. This report joins its record read-only with frozen seed-43 S and O records.

## Stage comparison

Rates are cumulative full-SI rANS bits per float; WMAPE is raw percent.

| Method | Stage | Full-SI rANS b/float | WMAPE % | WMAPE dB |
|---|---:|---:|---:|---:|
| O | 1 | 0.248872929 | 71.972638 | -2.856652 |
| O | 2 | 0.419259354 | 55.777553 | -5.070811 |
| O | 3 | 0.706208265 | 37.495509 | -8.520415 |
| S_received | 1 | 0.510694225 | 54.795710 | -5.225069 |
| S_received | 2 | 0.588958223 | 47.957829 | -6.382810 |
| S_received | 3 | 0.771624776 | 34.649901 | -9.205960 |
| SO_raw_labels | 1 | 0.510694225 | 55.211375 | -5.159429 |
| SO_raw_labels | 2 | 0.588958223 | 48.724135 | -6.245117 |
| SO_raw_labels | 3 | 0.771624776 | 35.028687 | -9.111523 |

## Directed equal-distortion rate changes

Full-SI rANS, negative favors the row; each direction is recomputed on its shared distortion range.

```text
                     O S_received SO_raw_labels
                O +0.000 -8.212 -9.430
       S_received +8.947 +0.000 -1.143
    SO_raw_labels +10.412 +1.156 +0.000
```

Received-label S vs O: **+8.946581%**.
Raw-label SO vs O: **+10.412351%**.
Raw-label SO vs received-label S: **+1.155714%** (worse).

## Matched acquisition and provenance

Both S runs share the same starting/acquisition state hash, sample-coordinate seed and index hash. The saved acquisition tensors, sample reconstruction, received symbol bytes and per-slice normalization factors match. The sample payload outer serialization is 369248 bytes for received-label S and 369247 bytes for SO; the decoded sample-symbol stream is identical (SHA256 `c916408fb7c9a3eee9f9ffb3405794153ee52099d36f1be39f2ea0feed6c6e75`). The ordinary payload symbol stream is also byte-identical (710225 bytes; SHA256 `fa34982abd0f86aa77ad9f36fdb1985b3f85a1cb67622e584c6a22944fb32e12`). The sample coder cost is 0.263488314 b/float, prior estimate 0.259031978 b/float, and overhead 0.005881784 b/float in both. Full-SI stage rates and total rate are unchanged at [0.510694225, 0.078263997, 0.182666553] and 0.771624776 b/float. Both have zero symbol errors.

SO labels: `SO_fit_only_raw_current_target_at_sample_indices`; receiver availability: false; deployable: false. The generated worker report says the SO-only sweep is unrankable because that one-case plan contains no O rows; the comparisons above recompute each matched curve against retained O/S43 records, with no O refit.
