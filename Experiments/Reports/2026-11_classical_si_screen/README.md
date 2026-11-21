# Classical history-SI screen: final findings

> Archive note: this dated report preserves its original context. Source, commands and raw-output references use the historical layout; see [retention and recovery](../RETENTION.md).

The screen completed successfully. The useful follow-up is a strong classical ECVQ plus conditional-prior baseline. These measurements do not justify scaling the present modulo or trellis ports, and do not establish an advantage for the finite-histogram WZ optimizer over ECVQ.

## Matched rate–distortion results

Conditional rANS payload rate change at equal WMAPE dB over each pair's shared distortion range. Negative favors all-client history. Rates and raw errors were pooled before computing gaps; these are not averages of per-case gaps.

| Method | All30 vs own: encoder gets no history | All30 vs own: encoder subtracts own-history prediction |
| --- | ---: | ---: |
| ECVQ | +0.24% | −3.93% |
| Ordinary Lloyd | +1.16% | −3.27% |
| Scalar modulo lattice | +0.95% | — |
| Native TCQ | −0.04% | −1.60% |
| Histogram WZ GLA | — | — |
| DISCUS trellis/coset port | — | — |

A dash means an unusable full curve, not a tie: WZ GLA and residual modulo have small nonmonotonic held-out WMAPE/rate segments; DISCUS is single-point or dominated. No test-selected frontier was substituted. Complete independently recomputed square matrices, both directions, with/without symmetric client exclusions, and all operating points are in [REPORT.md](report/REPORT.md).

ECVQ with own-history transport and no encoder history used **8.43% less rate than ordinary Lloyd** at equal distortion. Conversely, subtracting the own-history prediction increased ECVQ's rate by **14.77%** versus encoding the original source with the same own-history transport. Thus the all30 residual-ECVQ gain does not beat the stronger no-residual reference. Modulo without encoder history required **33.59% more rate** than that ECVQ reference; native TCQ with own-history subtraction required **239.09% more**, on their respective common distortion ranges. These compare these particular scalar/Gaussian-codebook adaptations, not optimal lattice/TCQ methods in general.

Example operating point (calibration lambda 0.1): original-source ECVQ/own uses 0.843 bits/float at 29.22% WMAPE (−10.687 dB); all30 uses 0.839 at 29.05% (−10.736 dB). Residual ECVQ/own uses 0.966 at 28.84% (−10.800 dB); all30 uses 0.928 at 28.82% (−10.805 dB). These examples are not equal-distortion gap calculations.

Conditional priors help even without a WZ quantizer. At lambda 0, the identical original-source ECVQ quantizer has measured marginal rANS 1.401 bits/float versus 1.250 with own history and 1.245 with all30, at identical 12.23% WMAPE. Most of that gain is already available from own history. All rates include packet overhead; weighted header/flush overhead is approximately 0.182 bits/float. Model/history acquisition costs are free grants.

## Prediction and robustness

The uncompressed all30 predictor lowered pooled MSE by **4.78%** relative to the own-history predictor (round 3: 3.34%; round 4: 5.96%). Own-history MSE was 7.3216e−7; all30 was 6.9719e−7. The zero predictor was 7.3107e−7: the own-history mean predictor was essentially no better than zero, while all30 was about 4.63% better than zero. Prediction WMAPE remained 103.31%/102.71%. This is limited mean-prediction evidence, not a 4.78% compression guarantee or a reproduction of the archived 16% experiment.

On the matched four-case predictor-seed check, residual ECVQ all30-vs-own rate savings were 4.29%, 4.15%, and 2.32% for predictor seeds 43/44/45. Native residual TCQ savings were 1.72%, 1.47%, and 1.70%; its absolute RD remained poor. Modulo results were more sensitive. Across matched individual modulo operating points, the average quantizer-seed max-minus-min spread was 0.090 bits/float and 4.91 WMAPE percentage points. WZ GLA label permutations gave identical reconstruction errors, so its nominal three seeds do not establish independent optimizer-start robustness. See [FOCUSED.md](report/FOCUSED.md) for the separate comparisons; robustness subsets are never pooled into the main curve.

## What was actually tested and validated

- Exact raw S-codec SVHN/ResNet18 checkpoint prefix; 30 history clients, three preceding updates each (90 values/coordinate), versus three own-client values. No current-round SI.
- Four target clients (0,5,17,29), rounds 3/4, six convolution tensors representing about 49% of parameters: 48 cases, 24,192 selected records. Two additional four-case predictor-seed runs completed.
- Fresh test coordinate blocks are disjoint from every development coordinate; training/calibration unchanged. All 48 cases have complete markers, 504 uniquely keyed rows each, and zero rANS symbol errors. No exclusion flags; retained 4/4 clients and 48/48 cases. All final jobs and live plotter exited with code zero.
- Downloaded ordinary Lloyd/ECVQ, modulo-lattice and trellis source was reused. WZ GLA is a new paper-based finite histogram adaptation initialized with downloaded ECVQ. Native TCQ is full path/member transport; DISCUS is a four-state path-only coset port, not the Yang TCQ+LDPC implementation. Upstream MATLAB was not executed. Source commits/licenses and adaptations are retained in notes/vendor.
- Quantizer encoders never receive other clients' realized history. The full-SI conditional rANS comparison grants context/weights at both transport endpoints and is therefore oracle transport, not implemented Slepian–Wolf coding. Own-history context is genuinely shared.
- One bounded CPU worker, no CUDA computation, roughly 0.6 GiB process-tree RSS at scheduled checks. Original S-codec jobs were still active after completion and were not changed. All artifacts remain in this folder; production code and environment dependencies were not changed.

## Remaining work, in priority order

1. Evaluate the ECVQ plus conditional-prior baseline on later matched rounds and all 30 target clients, including a trained-plus-nine-frozen window and lossy deployed histories. The present early raw-history subset cannot establish deployment benefit.
2. Strengthen the non-neural mean/scale prior and validate the WZ GLA optimizer/discretization with genuinely different starts. The current mean/scale summary bottleneck and irregular curves prevent a convincing classical WZ conclusion.
3. Charge fitted weights, acquisition and initial histories; implement actual Slepian–Wolf transport if a WZ advantage survives. Present oracle rANS gains are not an achievable communication claim with decoder-only SI.
4. Run a matched neural O comparison only if desired; this screen cannot say how much of the archived 16% O recovers. The archived setup and this strictly past-history study differ.
5. If trellis/lattice methods are revisited, use gradient-adapted codebooks/vector constructions and a validated TCQ+SW implementation. The current downloaded ports provide no positive scaling signal.

No experiment remains running for this screen. These are follow-up research tasks, not missing results from the completed screen. [Weighted RD figure](report/weighted_rd.png); [all numeric points including marginal rANS](report/points_with_marginal_rans.csv).
