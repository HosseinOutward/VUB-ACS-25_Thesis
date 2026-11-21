# Received symbol tuple correction diagnostic

The exact four-stage symbols were regenerated from the sampled raw worker values, received normalization factors, and the stored acquisition model's encoder weights. The encoder accepts normalized x only; no side-information matrix was constructed or consumed. The regenerated symbol digest exactly matches the rANS sample header before any tuple-keyed results are accepted.

rANS header: 3,600,000 positions, 4 stages, alphabet 2, 2048 lanes, precision 16; symbol digest `600dfcf2607c3dd4`.
Target hash: `7adfd1c464234afbe8299f27ec32685a363fd7bd4ac073dc71a0c594531af3b3`; sample-index hash: `d28ff4309e3e28fdd46e5768dda95d43f951280b23569defeb0614fe67ee7a94`; acquisition state hash: `18a051a3c841a8e47a53bf6769a1f2945b9e8fdb4e755209b15afaf5176e3ba5`.

The four binary stages produce 9 observed full tuples (counts [9322, 10944, 399001, 75261, 120382, 10804, 2698679, 29592, 246015]); shorter prefix keys are also compared. The 50/50 sample split uses seed 20261061; each correction cell stores a normalized residual statistic. Cells with fewer than 128 training examples use explicit zero correction. Tables are float32 and scales come from received normalization metadata.

| Key | Statistic | Table | Active cells | Contract bytes | Gzip bytes | Full contract bytes | Float16 fixed wrapper bytes | Float16 added bits/float | Train WMAPE % | Held-out before % | Held-out float32 after % | Sample change (pp) | Whole-vector change (pp) | Float16 after % | Float16 sample change (pp) | Float16 whole-vector change (pp) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| prefix_1 | mean | 1x2 | 2 | 260 | 243 | 194 | 41 | 0.00002933 | 34.64017 | 33.96830 | 34.60721 | +0.63891 | +0.10283 | 34.60725 | +0.63895 | +0.10283 |
| prefix_1 | median | 1x2 | 2 | 260 | 242 | 194 | 41 | 0.00002933 | 33.87324 | 33.96830 | 33.85961 | -0.10869 | -0.01749 | 33.85961 | -0.10869 | -0.01749 |
| prefix_2 | mean | 1x4 | 4 | 268 | 258 | 202 | 45 | 0.00003220 | 34.62864 | 33.96830 | 34.61580 | +0.64750 | +0.10421 | 34.61580 | +0.64750 | +0.10421 |
| prefix_2 | median | 1x4 | 4 | 268 | 257 | 202 | 45 | 0.00003220 | 33.80729 | 33.96830 | 33.78358 | -0.18472 | -0.02973 | 33.78359 | -0.18471 | -0.02973 |
| prefix_3 | mean | 1x8 | 8 | 284 | 282 | 218 | 53 | 0.00003792 | 34.24256 | 33.96830 | 34.22729 | +0.25899 | +0.04168 | 34.22736 | +0.25906 | +0.04169 |
| prefix_3 | median | 1x8 | 8 | 284 | 278 | 218 | 53 | 0.00003792 | 33.68215 | 33.96830 | 33.66764 | -0.30066 | -0.04839 | 33.66763 | -0.30067 | -0.04839 |
| prefix_4 | mean | 1x16 | 9 | 316 | 297 | 250 | 69 | 0.00004937 | 34.24223 | 33.96830 | 34.22706 | +0.25876 | +0.04165 | 34.22713 | +0.25883 | +0.04166 |
| prefix_4 | median | 1x16 | 9 | 316 | 294 | 250 | 69 | 0.00004937 | 33.68169 | 33.96830 | 33.66740 | -0.30090 | -0.04843 | 33.66740 | -0.30091 | -0.04843 |
| slice_prefix_4 | mean | 62x16 | 123 | 4226 | 909 | 951 | 544 | 0.00038921 | 34.13835 | 33.96830 | 34.12944 | +0.16114 | +0.02593 | 34.12946 | +0.16116 | +0.02594 |
| slice_prefix_4 | median | 62x16 | 123 | 4226 | 909 | 926 | 524 | 0.00037490 | 33.55921 | 33.96830 | 33.56748 | -0.40082 | -0.06451 | 33.56751 | -0.40079 | -0.06450 |

The symbol header digest was matched first. Tables are worker-fit from raw sample values and decoder-applicable using only received sample symbols, packet normalization metadata, and coordinate-to-slice group. Full contract cost uses the added bytes from recompressing the payload with a self-describing table contract. The fixed-version path sends a float16 byte array plus a version field; its predefined lookup key, shape, clipping, and scaling semantics are part of the codec version. This diagnostic does not retrain final S or establish an end-to-end RD gain.
