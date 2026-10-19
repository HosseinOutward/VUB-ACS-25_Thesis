# Received symbol tuple correction diagnostic

The exact four-stage symbols were regenerated from the sampled raw worker values, received normalization factors, and the stored acquisition model's encoder weights. The encoder accepts normalized x only; no side-information matrix was constructed or consumed. The regenerated symbol digest exactly matches the rANS sample header before any tuple-keyed results are accepted.

rANS header: 3,600,000 positions, 4 stages, alphabet 2, 2048 lanes, precision 16; symbol digest `e97fe8b89dc04d86`.
Target hash: `7adfd1c464234afbe8299f27ec32685a363fd7bd4ac073dc71a0c594531af3b3`; sample-index hash: `d286c98d8509b7fa495425fe6effa596b8d6dbdfecfa55a83110aff7f2e7ce15`; acquisition state hash: `a0655ebd5213f91ef7c3cdcab224589dafeea061178813e2992613313f6b42b4`.
Final S base-prefix weights equal the acquisition encoder; main full-target normalization factors match sample metadata; normalized sample inputs equal=True; the regenerated ordinary-S symbol digest matches its payload=True; main-S/sample-prefix symbol mismatches per stage=[0, 1, 6].
Verified symbol artifact: `verified_sample_bins_uint8.npz` (1,376,710 compressed bytes); manifest `verified_sample_bins_manifest.json`.

The four binary stages produce 10 observed full tuples (counts [2699410, 29040, 240048, 120544, 9387, 10868, 398484, 75739, 5591, 10889]); shorter prefix keys are also compared. The 50/50 sample split uses seed 20261057; each correction cell stores a normalized residual statistic. Cells with fewer than 128 training examples use explicit zero correction. Tables are float32 and scales come from received normalization metadata.

| Key | Statistic | Table | Active cells | Contract bytes | Gzip bytes | Full contract bytes | Float16 fixed wrapper bytes | Float16 added bits/float | Train WMAPE % | Held-out before % | Held-out float32 after % | Sample change (pp) | Whole-vector change (pp) | Float16 after % | Float16 sample change (pp) | Float16 whole-vector change (pp) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| prefix_1 | mean | 1x2 | 2 | 260 | 246 | 196 | 43 | 0.00003076 | 34.27939 | 33.47853 | 34.29649 | +0.81796 | +0.13167 | 34.29643 | +0.81790 | +0.13166 |
| prefix_1 | median | 1x2 | 2 | 260 | 244 | 196 | 43 | 0.00003076 | 33.38820 | 33.47853 | 33.41115 | -0.06737 | -0.01085 | 33.41115 | -0.06737 | -0.01085 |
| prefix_2 | mean | 1x4 | 4 | 268 | 257 | 204 | 47 | 0.00003363 | 34.31002 | 33.47853 | 34.33048 | +0.85196 | +0.13715 | 34.33023 | +0.85170 | +0.13711 |
| prefix_2 | median | 1x4 | 4 | 268 | 254 | 204 | 47 | 0.00003363 | 33.32035 | 33.47853 | 33.34514 | -0.13339 | -0.02147 | 33.34514 | -0.13339 | -0.02147 |
| prefix_3 | mean | 1x8 | 8 | 284 | 281 | 220 | 55 | 0.00003935 | 33.83450 | 33.47853 | 33.84953 | +0.37100 | +0.05972 | 33.84954 | +0.37102 | +0.05973 |
| prefix_3 | median | 1x8 | 8 | 284 | 279 | 220 | 55 | 0.00003935 | 33.24333 | 33.47853 | 33.27001 | -0.20852 | -0.03357 | 33.27001 | -0.20852 | -0.03357 |
| prefix_4 | mean | 1x16 | 10 | 316 | 298 | 252 | 71 | 0.00005080 | 33.83398 | 33.47853 | 33.84908 | +0.37055 | +0.05965 | 33.84908 | +0.37056 | +0.05965 |
| prefix_4 | median | 1x16 | 10 | 316 | 297 | 252 | 71 | 0.00005080 | 33.23325 | 33.47853 | 33.26070 | -0.21783 | -0.03507 | 33.26070 | -0.21783 | -0.03507 |
| slice_prefix_4 | mean | 62x16 | 132 | 4226 | 944 | 983 | 548 | 0.00039207 | 33.70580 | 33.47853 | 33.72460 | +0.24607 | +0.03961 | 33.72462 | +0.24609 | +0.03962 |
| slice_prefix_4 | median | 62x16 | 132 | 4226 | 942 | 1006 | 545 | 0.00038992 | 33.15907 | 33.47853 | 33.19332 | -0.28520 | -0.04591 | 33.19333 | -0.28520 | -0.04591 |

The symbol header digest was matched first. Tables are worker-fit from raw sample values and decoder-applicable using only received sample symbols, packet normalization metadata, and coordinate-to-slice group. Full contract cost uses the added bytes from recompressing the payload with a self-describing table contract. The fixed-version path sends a float16 byte array plus a version field; its predefined lookup key, shape, clipping, and scaling semantics are part of the codec version. This diagnostic does not retrain final S or establish an end-to-end RD gain.
