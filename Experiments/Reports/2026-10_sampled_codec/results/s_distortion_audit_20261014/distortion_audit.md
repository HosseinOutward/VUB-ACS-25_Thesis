# O/S distortion audit

This audit uses the five-seed normalized-MAE acquisition S fit (received-prefix bins, 3.6M coordinates, frozen encoder, final MSE) against the retained five-seed O control on the same SVHN round-5/client-0 target. The target is fixed across seeds; only fit/sample seeds vary. S is **7.02% worse in coded full-SI rate** at equal distortion, or **7.14%** under the metadata-size proxy. A separate raw-MAE acquisition variant measures a 9.12% gap, but the sample diagnostics below are for normalized-MAE S and should not be transferred to that variant.

The evidence does not support assigning the rate gap to “about two points from sampling, the rest from sample distortion.” These are different quantities, percentages are not additive, and there is no retained matched current SO result. The historical 3M raw-label oracle used a different, trainable-encoder setup and is only context. Current S also freezes its encoder while O trains its encoder on the full target; saved encoder+binner states differ for all five seeds. The two methods therefore do not isolate sample distortion as the sole cause.

## What the transmitted sample does

S fits on the *decoded sample reconstruction*. Its decoder then restores that same reconstruction at the sampled coordinates at every full-vector stage. That makes sampled-position error an immutable distortion floor for S; only unsampled positions can change with its new model. From raw L1 sums, this floor is **10.83 WMAPE points** on the whole-vector denominator (10.75–10.93 across seeds). S final WMAPE is **34.81%**, decomposing exactly into **10.83 points on sampled coordinates + 23.97 on the rest**. O final WMAPE is 42.93%. This is an S-only distortion decomposition, not a causal O/S gap attribution.

| Seed | Sample WMAPE | Exact-zero targets | Zero targets decoded nonzero | True flips among nonzero targets | Zero-target share of sample L1 | Fixed sample floor on whole-vector WMAPE | S final WMAPE | Unsampled remainder |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 43 | 33.47% | 62.15% | 100% | 9.10% | 0.080% | 10.78 | 34.65 | 23.87 |
| 44 | 33.82% | 62.11% | 100% | 9.10% | 0.025% | 10.89 | 34.81 | 23.92 |
| 45 | 33.52% | 62.11% | 100% | 9.11% | 0.099% | 10.80 | 34.71 | 23.91 |
| 46 | 33.36% | 62.11% | 100% | 9.11% | 0.206% | 10.75 | 34.85 | 24.11 |
| 47 | 33.98% | 62.12% | 100% | 9.14% | 0.192% | 10.93 | 35.00 | 24.07 |

“True flip” means `decoded * heldout_target < 0` and is divided by the number of nonzero held-out targets. Exact-zero targets are reported separately: 62.12% of sampled coordinates decode to nonzero values, but they contribute only **0.12%** of pooled sample L1 error. This is support corruption, not sign reversal. On sampled S coordinates, the corrected true-flip rate spans just 0.04 percentage points across seeds; an apparent 18-point swing in an earlier all-coordinate sign-flip statistic is not reproduced by this definition. Sampled target composition is also stable: exact-zero share varies only 0.04 points and sample WMAPE varies 0.62 points.

The acquisition-fit baseline target and current heldout target differ much more than the received reconstruction does: same-index baseline-versus-heldout WMAPE is 159.60%, while decoded-sample-versus-heldout WMAPE is 33.63%. This is a source/domain-shift diagnostic, not transmitted-sample distortion. Across sampled coordinates, absolute received error correlates 0.750 with target magnitude and 0.623 with baseline/heldout mismatch; within heldout-magnitude quintiles, the mismatch/error correlation ranges 0.24–0.40. That leaves a possible relation between acquisition mismatch and reconstruction error, but does not isolate it from parameter/layer effects.

The error concentrates in small nonzero targets more than in a tiny set of huge outliers. The lowest nonzero-magnitude quintile supplies 1.74% of the held-out L1 denominator but 9.26% of sample error (179.1% WMAPE within that band); 40.0% of those coordinates flip sign. The largest 0.1% of errors contribute 3.68% of the numerator; the largest 1% contribute 17.24%, and the largest 10% contribute 63.90%. So the extreme tail matters, but no tiny outlier set explains the bulk of distortion.

The largest named parameter contributions to the *sample's raw error numerators* are:

| Parameter | Sample coordinate share | Sample L1 error share | Raw sample squared-error share |
|---|---:|---:|---:|
| `model.layer3.0.conv2.weight` | 5.27% | 10.64% | 5.49% |
| `model.layer3.1.conv1.weight` | 5.27% | 9.99% | 4.58% |
| `model.layer4.0.conv1.weight` | 10.56% | 9.42% | 6.87% |
| `model.layer3.0.conv1.weight` | 2.64% | 9.32% | 7.56% |
| `model.layer3.1.conv2.weight` | 5.28% | 8.33% | 3.37% |

The 62 normalization-slice boundaries in the source manifest match, in order and extent, the configured ResNet18 trainable parameter slices from `StateDictManager`. Thus these parameter joins are valid. The table and plot below cover sample coordinates only; full-vector parameter breakdowns are reported separately below.

![Sample error tails and parameter contributions](sample/patterns.png)

## Rate accounting and controls

The primary rate already charges S for its measured sample rANS stream. Its mean sample coder rate is **0.261625 bits/float** (cross-entropy prior estimate 0.257181), equivalent to about **0.812 coded bits per sampled coordinate** at the 32.2% sample fraction; the sample metadata proxy is only 0.000721 bits/float. Removing the sample coder rate from S while holding its trained model and distortion curve fixed gives a **−41.13%** equal-distortion gap versus O; also removing the sample metadata proxy gives −41.21%. This deliberately impossible free-acquisition diagnostic is not a causal attribution: the no-charge curve was not trained or measured as SO, and the model and distortion are held fixed.

For context, these are measured cumulative full-SI rANS rates and mean raw WMAPE at each stage; S's first-stage total includes the separate sample stream. These same-stage rows are not equal-distortion comparisons.

| Method | Stage | Cumulative full-SI rANS (bits/float) | Mean raw WMAPE |
|---|---:|---:|---:|
| O | 1 | 0.320513 | 67.379% |
| O | 2 | 0.429816 | 57.471% |
| O | 3 | 0.624057 | 42.931% |
| S | 1 | 0.508785 | 54.697% |
| S | 2 | 0.586953 | 48.132% |
| S | 3 | 0.769666 | 34.805% |

The S main stream does **not** encode the sampled coordinates a second time. The encoder builds an ordinary-position mask, sends only `bins[:, ordinary_mask]` to the full-vector rANS coder, and restricts its decoder-side prior rows to those same positions; the separate acquisition stream codes sample symbols, and the decoder expands ordinary symbols then restores the received sample. The sample coder cost is therefore a real separate rate term, while the fixed sample distortion floor does not also incur ordinary-stream symbol bits.

| Comparison | Equal-distortion rate gap vs O | Interpretation |
|---|---:|---|
| Measured coded full-SI rANS | +7.02% | Actual coded stream; primary comparison |
| Metadata-adjusted measured-size proxy | +7.14% | Adds standalone compressed metadata-size proxy |
| Remove sample coder stream, freeze S curve | −41.13% | Rate bookkeeping only; not achievable S/SO |
| Also remove sample metadata proxy | −41.21% | Rate bookkeeping only; metadata fragment is approximate |

Sample quality/rate move together in one controlled objective comparison: raw-MAE λ=.5 lowers pooled sample WMAPE from 33.63% to 31.67% on the same coordinate indices, while raising mean sample coder rate from 0.2616 to 0.2808 bits/float. That improved sample error does not improve end-to-end RD; the raw-MAE S curve is worse than normalized-MAE S in its matched five-seed report.

A held-out calibration check tests whether this sample error is mostly a cheap amplitude bias. Within each seed, a deterministic 50/50 split fits only on one half of the transmitted coordinates and evaluates on the other; decoder-visible normalization centers are used to apply gains in raw units. The pooled held-out WMAPE moves from 33.6293% to 33.4325% with one positive global L1 gain (−0.1968 points, four float32 bytes), and to 33.4236% with 62 per-parameter gains (−0.2056 points, 248 bytes). Per-parameter gains add only 0.0088 points beyond the global scalar. The fitted global scalar is a contraction (0.950–0.963), while the per-parameter values vary; raw through-origin positive/negative slopes are 0.859/0.891. L2-fitted gains worsen held-out WMAPE by 0.149/0.334 points. This falsifies a large, simple amplitude-calibration opportunity: a cheap scalar recovers only about 0.2 sample-WMAPE points, and the more flexible fit barely helps further. It is still a sample-only diagnostic, not a measured whole-vector RD gain or a decoder retraining result. See [calibration details](sample/gain_calibration/README.md) and its pooled, per-seed, and per-parameter CSVs.

## Whole-vector distortion structure

For whole-vector reconstruction, the original rANS prior could not physically decode the saved streams: its CDF left coded words unread. As a diagnostic fallback, the saved encoder weights regenerated symbols from the exact target and payload normalization metadata; the regenerated-symbol BLAKE2 header digest matched for every O/S seed. Saved decoder weights and side information then reconstructed all three stages. Across 30 method/seed/stage checks, WMAPE differed from the archived values by at most 0.000018 points. The header stores no independent symbol histogram; the digest match is the available symbol-sequence validation, not a separate histogram comparison. These are regenerated-symbol diagnostics, not physical rANS decode; actual per-coordinate coded-byte allocation remains unavailable.

Across five seeds, stage-3 L1 distortion partitions as follows. The sampled positions are the same 3.6M coordinates in O and S. S's sampled-position contribution stays fixed at its sample reconstruction through every stage; O's sampled positions improve through its full-vector refinement.

| Method | Sampled-position WMAPE contribution | Unsampled-position contribution | Whole-vector WMAPE | Sampled share of total error |
|---|---:|---:|---:|---:|
| O | 13.83 (11.58–15.87) | 29.10 (24.37–33.42) | 42.93 | 32.2% |
| S | 10.83 (10.75–10.93) | 23.97 (23.87–24.11) | 34.81 | 31.1% |

The S result is lower in both partitions on this target, but the roughly 3.00-point sampled and 5.13-point unsampled differences are descriptive decompositions, not causal contributions to the rate gap. In particular, S has a frozen received-prefix encoder while O has a trainable encoder, and saved encoder+binner states differ in every seed. O's final true-sign-flip rate also varies sharply by fit seed (4.0%, 8.4%, 9.1%, 19.9%, 17.4% of nonzero coordinates); S stays near 9.12% in all five. This fit-seed sensitivity is much larger than the sample-composition variation, but it does not identify a single cause.

The reconstructed vector has 62.127% exact-zero targets. Every zero is reconstructed as a nonzero number, yet false-positive zero coordinates contribute only 0.342% of O and 0.167% of S total L1 error on average. Neither method reconstructs any nonzero target as exactly zero. Thus support mismatch is visually broad but numerically minor under L1. By contrast, the largest stage-3 error tails carry appreciable mass: top 0.1% coordinates account for 3.56% O / 3.88% S error L1, top 1% for 16.76% / 17.73%, and top 5% for 43.90% / 45.05% (five-seed means). The tail is concentrated, but the top 0.1% alone is not large enough to explain most distortion.

A separate seed-43 pass measures raw squared-error concentration on coordinates ranked by absolute error. These L1 and squared-error tails rank the complete final reconstruction, including S's received-sample positions:

| Largest-error coordinates | O L1 share | O squared-error share | S L1 share | S squared-error share |
|---:|---:|---:|---:|---:|
| 0.01% | 0.65% | 6.52% | 0.72% | 7.72% |
| 0.1% | 3.66% | 21.45% | 3.92% | 23.63% |
| 1% | 16.98% | 51.63% | 17.90% | 54.77% |
| 5% | 44.23% | 79.80% | 45.35% | 81.68% |
| 10% | 63.33% | 90.52% | 64.26% | 91.44% |

These tails are also high-magnitude target coordinates on average: their mean absolute target is about 24.5×, 12.5×, and 6.8× the global mean for O top 0.1%, 1%, and 5% (23.8×, 12.6×, and 7.0× for S). Thus large-error coordinates concentrate raw squared error more than they concentrate WMAPE error, and they tend to occur where the target itself is large. These are one-seed diagnostics, not five-seed MSE estimates or measured training-loss shares: the S fit's final objective used normalized MSE on teacher labels. The extraction did not calculate overlap with separately selected top-target-magnitude sets, so this is a mean-magnitude comparison only.

Per-coordinate *conditional* wire cost could not be recovered: native saved-model NLLs substantially disagree with the recorded server-SI rate, and that prior does not reproduce the physical rANS CDF. A valid but non-wire marginal-entropy check finds the highest-error 1% among encoded positions carries 2.60% of O and 2.45% of S-ordinary marginal surprisal, measured in bits per encoded float summed over three stages. For S, this error ranking is among its 7,581,642 ordinary positions only, unlike the full-vector L1/squared-error tails above. This is a modest entropy/error association, not actual conditional-rate attribution. The sample positions are excluded from S's main stream, as shown by its header's 7,581,642 wire coordinates out of 11,181,642 total; they are coded in the separate acquisition stream instead.

After normalizing layer error by its share of target L1, the largest absolute contributors are not extreme outliers: they are also large target-mass layers. The first five rows below have similar rank in O and S, suggesting a stable layer pattern rather than a seed-specific event.

| Parameter | Coordinates | Target L1 share | O error L1 share | O local WMAPE | S error L1 share | S local WMAPE |
|---|---:|---:|---:|---:|---:|---:|
| `model.layer3.0.conv2.weight` | 5.27% | 9.96% | 4.56% | 45.80% | 3.70% | 37.19% |
| `model.layer3.1.conv1.weight` | 5.27% | 9.39% | 4.31% | 45.90% | 3.48% | 37.06% |
| `model.layer4.0.conv1.weight` | 10.55% | 10.10% | 4.05% | 40.07% | 3.30% | 32.73% |
| `model.layer3.0.conv1.weight` | 2.64% | 8.89% | 4.02% | 45.28% | 3.23% | 36.39% |
| `model.layer3.1.conv2.weight` | 5.27% | 7.82% | 3.57% | 45.64% | 2.90% | 37.06% |

Local WMAPE is that parameter's error divided by its own target L1, averaged across seeds; whole-vector WMAPE is 42.93% for O and 34.81% for S. Several local values are above the whole-vector mean, but their contributions are largely explained by the layers' high target-L1 mass, not merely by coordinate count. The full breakdown is in [layer_stage3.csv](vector/layer_stage3.csv).

![Five-seed vector stage split and L1 tails, with layer error compared to target-mass share; raw squared-error tail series are seed 43](vector/patterns.png)

## What the zeros mean and what remains unknown

The trace target is a client parameter update, not a captured gradient tensor: `train_client_update` computes the new trainable parameter vector minus its pre-training vector in float32. The trace path contains no explicit sparsifier. The zero entries are therefore exact zeros in the transmitted update, but the retained artifacts cannot distinguish a genuinely unchanged parameter from float32 subtraction cancellation. Calling them zero gradients would overstate the evidence.

The full-vector aggregate O/S distortion and rate curves are measured, and the regenerated-symbol diagnostic supports coordinate-level L1 decompositions. Five-seed MSE-tail shares and per-coordinate conditional wire rates are unavailable; raw MSE tails and marginal symbol surprisal were measured only for seed 43. A separate SO comparison with the current sample count, encoder factor matched, and the same decoder path is also unavailable.

The strongest next checks, ranked by observed evidence, are: (1) factorially control encoder trainability with the same sample indices and fitting budget, since O and S encoder states differ and O's true-flip rate varies sharply by seed; (2) isolate teacher-label distortion by fitting paired refiners on decoded-sample labels versus raw target labels with the same frozen encoder, received bins, 3.6M coordinate budget, and schedule, while forcing both decoders to restore the same acquired sample at those positions; this directly tests whether label distortion harms the unsampled remainder; (3) test whether targeted refinement of the high-error/high-target-magnitude tail can beat uniform extra planes at equal coded rate, measuring whole-vector RD; (4) evaluate training-objective-aligned loss tails separately, since raw squared-error tails are not the normalized-MSE teacher-label training loss. Exact-zero support preservation is lower priority under L1 because its current false-positive error share is below 0.35%.

Supporting artifacts: [sample metrics](sample/README.md), [sample seed summary](sample/sample_seed_summary.csv), [sample tails](sample/sample_error_tails.csv), [magnitude bands](sample/sample_target_magnitude_bins.csv), [sample parameter breakdown](sample/sample_layer_distortion.csv), [heldout gain calibration](sample/gain_calibration/README.md), [vector validation](vector/validation.csv), [vector sampled/unsampled decomposition](vector/sampled_vs_unsampled.csv), [five-seed L1 tails](vector/error_outlier_tails.csv), [seed-43 L1/MSE tails and marginal-rate diagnostic](vector/rate_seed43/error_outlier_tails.csv), [seed-43 rate proxy](vector/rate_seed43/rate_proxy_seed43.csv), [vector layer breakdown](vector/layer_stage3.csv), [zero-support table](vector/zero_support_stage3.csv), [source parameter map](vector/slice_parameter_map.csv), [rate counterfactual](controls/sample_rate_counterfactual.md), and [machine-readable rate data](https://github.com/HosseinOutward/VUB-ACS-25_Thesis/blob/11458d28a4bddeba0d9b70f07256cbd222a3f337/Experiments/Protocol_test/Archive_final_experiment_reports/2026-10_sampled_codec/results/s_distortion_audit_20261014/controls/sample_rate_counterfactual.json).
