# Received symbol tuple correction diagnostic

The exact four-stage symbols were regenerated from the sampled raw worker values, received normalization factors, and the stored acquisition model's encoder weights. The encoder accepts normalized x only; no side-information matrix was constructed or consumed. The regenerated symbol digest exactly matches the rANS sample header before any tuple-keyed results are accepted.

rANS header: 3,600,000 positions, 4 stages, alphabet 2, 2048 lanes, precision 16; symbol digest `6f4cf87e9d693bb0`.
Target hash: `7adfd1c464234afbe8299f27ec32685a363fd7bd4ac073dc71a0c594531af3b3`; sample-index hash: `29dabb2c9ff0663551dedd23b1b6531a6ce363af9637d8f0a1197e87f80fe616`; acquisition state hash: `753254a62a0261b334cebe1106975ec060d6b3adf4415226a5fc117e8a34bcc5`.

The four binary stages produce 9 observed full tuples (counts [2698106, 29434, 246378, 120707, 9601, 10857, 399046, 75302, 10569]); shorter prefix keys are also compared. The 50/50 sample split uses seed 20261058; each correction cell stores a normalized residual statistic. Cells with fewer than 128 training examples use explicit zero correction. Tables are float32 and scales come from received normalization metadata.

| Key | Statistic | Table | Active cells | Contract bytes | Gzip bytes | Full contract bytes | Float16 fixed wrapper bytes | Float16 added bits/float | Train WMAPE % | Held-out before % | Held-out float32 after % | Sample change (pp) | Whole-vector change (pp) | Float16 after % | Float16 sample change (pp) | Float16 whole-vector change (pp) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| prefix_1 | mean | 1x2 | 2 | 260 | 244 | 201 | 48 | 0.00003434 | 34.64145 | 33.82730 | 34.66458 | +0.83728 | +0.13485 | 34.66431 | +0.83701 | +0.13481 |
| prefix_1 | median | 1x2 | 2 | 260 | 243 | 201 | 48 | 0.00003434 | 33.72387 | 33.82730 | 33.74604 | -0.08125 | -0.01309 | 33.74604 | -0.08126 | -0.01309 |
| prefix_2 | mean | 1x4 | 4 | 268 | 255 | 209 | 52 | 0.00003720 | 34.66694 | 33.82730 | 34.67365 | +0.84635 | +0.13631 | 34.67363 | +0.84633 | +0.13631 |
| prefix_2 | median | 1x4 | 4 | 268 | 257 | 209 | 52 | 0.00003720 | 33.65556 | 33.82730 | 33.68464 | -0.14266 | -0.02298 | 33.68464 | -0.14266 | -0.02298 |
| prefix_3 | mean | 1x8 | 8 | 284 | 283 | 225 | 60 | 0.00004293 | 34.17562 | 33.82730 | 34.20458 | +0.37728 | +0.06076 | 34.20454 | +0.37725 | +0.06076 |
| prefix_3 | median | 1x8 | 8 | 284 | 280 | 225 | 60 | 0.00004293 | 33.55399 | 33.82730 | 33.59108 | -0.23622 | -0.03805 | 33.59108 | -0.23622 | -0.03805 |
| prefix_4 | mean | 1x16 | 9 | 316 | 293 | 257 | 76 | 0.00005437 | 34.17381 | 33.82730 | 34.20282 | +0.37552 | +0.06048 | 34.20277 | +0.37547 | +0.06047 |
| prefix_4 | median | 1x16 | 9 | 316 | 291 | 257 | 76 | 0.00005437 | 33.55398 | 33.82730 | 33.59107 | -0.23623 | -0.03805 | 33.59107 | -0.23623 | -0.03805 |
| slice_prefix_4 | mean | 62x16 | 122 | 4226 | 896 | 928 | 514 | 0.00036775 | 34.04785 | 33.82730 | 34.10370 | +0.27640 | +0.04452 | 34.10370 | +0.27640 | +0.04452 |
| slice_prefix_4 | median | 62x16 | 122 | 4226 | 896 | 923 | 513 | 0.00036703 | 33.48738 | 33.82730 | 33.55107 | -0.27622 | -0.04449 | 33.55108 | -0.27622 | -0.04449 |

The symbol header digest was matched first. Tables are worker-fit from raw sample values and decoder-applicable using only received sample symbols, packet normalization metadata, and coordinate-to-slice group. Full contract cost uses the added bytes from recompressing the payload with a self-describing table contract. The fixed-version path sends a float16 byte array plus a version field; its predefined lookup key, shape, clipping, and scaling semantics are part of the codec version. This diagnostic does not retrain final S or establish an end-to-end RD gain.
