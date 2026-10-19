# Received symbol tuple correction diagnostic

The exact four-stage symbols were regenerated from the sampled raw worker values, received normalization factors, and the stored acquisition model's encoder weights. The encoder accepts normalized x only; no side-information matrix was constructed or consumed. The regenerated symbol digest exactly matches the rANS sample header before any tuple-keyed results are accepted.

rANS header: 3,600,000 positions, 4 stages, alphabet 2, 2048 lanes, precision 16; symbol digest `0f6a77a8d6aec263`.
Target hash: `7adfd1c464234afbe8299f27ec32685a363fd7bd4ac073dc71a0c594531af3b3`; sample-index hash: `625c9c1b3e12764802da24f9392d00535f62f47b8800af58be350bf0b782d739`; acquisition state hash: `c302a4ac3dda9347a56a8144e0cfab4d51de597ecbc41c18d8a237d5a3bea9c0`.

The four binary stages produce 11 observed full tuples (counts [9352, 10895, 397578, 75446, 2759, 10784, 2697476, 1982, 29540, 243609, 120579]); shorter prefix keys are also compared. The 50/50 sample split uses seed 20261059; each correction cell stores a normalized residual statistic. Cells with fewer than 128 training examples use explicit zero correction. Tables are float32 and scales come from received normalization metadata.

| Key | Statistic | Table | Active cells | Contract bytes | Gzip bytes | Full contract bytes | Float16 fixed wrapper bytes | Float16 added bits/float | Train WMAPE % | Held-out before % | Held-out float32 after % | Sample change (pp) | Whole-vector change (pp) | Float16 after % | Float16 sample change (pp) | Float16 whole-vector change (pp) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| prefix_1 | mean | 1x2 | 2 | 260 | 242 | 205 | 52 | 0.00003720 | 34.20273 | 33.56751 | 34.30132 | +0.73381 | +0.11805 | 34.30147 | +0.73395 | +0.11807 |
| prefix_1 | median | 1x2 | 2 | 260 | 244 | 205 | 52 | 0.00003720 | 33.40975 | 33.56751 | 33.49396 | -0.07356 | -0.01183 | 33.49396 | -0.07356 | -0.01183 |
| prefix_2 | mean | 1x4 | 4 | 268 | 259 | 213 | 56 | 0.00004007 | 34.20003 | 33.56751 | 34.30958 | +0.74207 | +0.11938 | 34.30945 | +0.74194 | +0.11936 |
| prefix_2 | median | 1x4 | 4 | 268 | 259 | 213 | 56 | 0.00004007 | 33.34034 | 33.56751 | 33.41746 | -0.15005 | -0.02414 | 33.41746 | -0.15005 | -0.02414 |
| prefix_3 | mean | 1x8 | 8 | 284 | 281 | 229 | 64 | 0.00004579 | 33.80793 | 33.56751 | 33.90105 | +0.33354 | +0.05366 | 33.90103 | +0.33352 | +0.05366 |
| prefix_3 | median | 1x8 | 8 | 284 | 276 | 229 | 64 | 0.00004579 | 33.24799 | 33.56751 | 33.32960 | -0.23792 | -0.03827 | 33.32960 | -0.23791 | -0.03827 |
| prefix_4 | mean | 1x16 | 11 | 316 | 299 | 261 | 80 | 0.00005724 | 33.80156 | 33.56751 | 33.89456 | +0.32705 | +0.05261 | 33.89459 | +0.32708 | +0.05262 |
| prefix_4 | median | 1x16 | 11 | 316 | 298 | 261 | 80 | 0.00005724 | 33.24020 | 33.56751 | 33.32178 | -0.24573 | -0.03953 | 33.32179 | -0.24572 | -0.03953 |
| slice_prefix_4 | mean | 62x16 | 131 | 4226 | 945 | 1023 | 596 | 0.00042641 | 33.69184 | 33.56751 | 33.79871 | +0.23120 | +0.03719 | 33.79873 | +0.23122 | +0.03720 |
| slice_prefix_4 | median | 62x16 | 131 | 4226 | 941 | 1003 | 567 | 0.00040566 | 33.16032 | 33.56751 | 33.25950 | -0.30801 | -0.04955 | 33.25950 | -0.30801 | -0.04955 |

The symbol header digest was matched first. Tables are worker-fit from raw sample values and decoder-applicable using only received sample symbols, packet normalization metadata, and coordinate-to-slice group. Full contract cost uses the added bytes from recompressing the payload with a self-describing table contract. The fixed-version path sends a float16 byte array plus a version field; its predefined lookup key, shape, clipping, and scaling semantics are part of the codec version. This diagnostic does not retrain final S or establish an end-to-end RD gain.
