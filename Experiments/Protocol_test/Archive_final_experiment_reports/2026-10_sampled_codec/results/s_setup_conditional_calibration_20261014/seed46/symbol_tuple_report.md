# Received symbol tuple correction diagnostic

The exact four-stage symbols were regenerated from the sampled raw worker values, received normalization factors, and the stored acquisition model's encoder weights. The encoder accepts normalized x only; no side-information matrix was constructed or consumed. The regenerated symbol digest exactly matches the rANS sample header before any tuple-keyed results are accepted.

rANS header: 3,600,000 positions, 4 stages, alphabet 2, 2048 lanes, precision 16; symbol digest `d671af52d090a916`.
Target hash: `7adfd1c464234afbe8299f27ec32685a363fd7bd4ac073dc71a0c594531af3b3`; sample-index hash: `34c181518b48f050970ec81c0e8b90e17321a3fad0f1533a2972f8ae4c9d3fc4`; acquisition state hash: `ed353078aefaf8444a38f5747095a584db619f0290795caf4146e4939d0c3f89`.

The four binary stages produce 10 observed full tuples (counts [9436, 10952, 399991, 75599, 7241, 10814, 2697886, 29436, 238234, 120411]); shorter prefix keys are also compared. The 50/50 sample split uses seed 20261060; each correction cell stores a normalized residual statistic. Cells with fewer than 128 training examples use explicit zero correction. Tables are float32 and scales come from received normalization metadata.

| Key | Statistic | Table | Active cells | Contract bytes | Gzip bytes | Full contract bytes | Float16 fixed wrapper bytes | Float16 added bits/float | Train WMAPE % | Held-out before % | Held-out float32 after % | Sample change (pp) | Whole-vector change (pp) | Float16 after % | Float16 sample change (pp) | Float16 whole-vector change (pp) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| prefix_1 | mean | 1x2 | 2 | 260 | 243 | 207 | 54 | 0.00003863 | 34.12601 | 33.30519 | 34.01630 | +0.71111 | +0.11465 | 34.01646 | +0.71127 | +0.11468 |
| prefix_1 | median | 1x2 | 2 | 260 | 244 | 207 | 54 | 0.00003863 | 33.34268 | 33.30519 | 33.23833 | -0.06686 | -0.01078 | 33.23833 | -0.06686 | -0.01078 |
| prefix_2 | mean | 1x4 | 4 | 268 | 259 | 215 | 58 | 0.00004150 | 34.13222 | 33.30519 | 34.03117 | +0.72599 | +0.11705 | 34.03127 | +0.72608 | +0.11706 |
| prefix_2 | median | 1x4 | 4 | 268 | 255 | 215 | 58 | 0.00004150 | 33.26935 | 33.30519 | 33.16725 | -0.13794 | -0.02224 | 33.16725 | -0.13794 | -0.02224 |
| prefix_3 | mean | 1x8 | 8 | 284 | 283 | 231 | 66 | 0.00004722 | 33.74241 | 33.30519 | 33.63925 | +0.33406 | +0.05386 | 33.63929 | +0.33410 | +0.05387 |
| prefix_3 | median | 1x8 | 8 | 284 | 281 | 231 | 66 | 0.00004722 | 33.20500 | 33.30519 | 33.10077 | -0.20442 | -0.03296 | 33.10077 | -0.20441 | -0.03296 |
| prefix_4 | mean | 1x16 | 10 | 316 | 302 | 263 | 82 | 0.00005867 | 33.74135 | 33.30519 | 33.63858 | +0.33339 | +0.05375 | 33.63861 | +0.33342 | +0.05376 |
| prefix_4 | median | 1x16 | 10 | 316 | 300 | 263 | 82 | 0.00005867 | 33.19786 | 33.30519 | 33.09330 | -0.21189 | -0.03416 | 33.09330 | -0.21188 | -0.03416 |
| slice_prefix_4 | mean | 62x16 | 131 | 4226 | 948 | 1017 | 584 | 0.00041783 | 33.61533 | 33.30519 | 33.52743 | +0.22224 | +0.03583 | 33.52742 | +0.22223 | +0.03583 |
| slice_prefix_4 | median | 62x16 | 131 | 4226 | 936 | 992 | 563 | 0.00040280 | 33.08346 | 33.30519 | 33.00304 | -0.30215 | -0.04871 | 33.00305 | -0.30214 | -0.04871 |

The symbol header digest was matched first. Tables are worker-fit from raw sample values and decoder-applicable using only received sample symbols, packet normalization metadata, and coordinate-to-slice group. Full contract cost uses the added bytes from recompressing the payload with a self-describing table contract. The fixed-version path sends a float16 byte array plus a version field; its predefined lookup key, shape, clipping, and scaling semantics are part of the codec version. This diagnostic does not retrain final S or establish an end-to-end RD gain.
