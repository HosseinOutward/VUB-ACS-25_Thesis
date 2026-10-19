# Conditional sample residual calibration diagnostic

Seed-43 current S sample, CPU-only postprocessing. The worker-side fit uses original current-target values only at the 3.6M transmitted sample coordinates. The decoder-side inputs are the received sample reconstruction, packet normalization scales/centers, and coordinate-to-parameter groups; no raw target value is supplied to the decoder. The sample was split deterministically 50/50 before fitting. WMAPE is measured on held-out sample coordinates.

Source target hash: `7adfd1c464234afbe8299f27ec32685a363fd7bd4ac073dc71a0c594531af3b3`; sample-index hash: `d286c98d8509b7fa495425fe6effa596b8d6dbdfecfa55a83110aff7f2e7ce15`; train/evaluation counts: 1,800,000/1,800,000.

Table lookup uses fixed equal-width bins over normalized decoded value [-4, 4], with out-of-range values clipped to edge cells. Corrections are median normalized residuals `(target - decoded) / norm_scale`. Cells with fewer than 128 training samples transmit zero correction. The parameter group is known from coordinate order and packet normalization metadata. Each serialized table includes its version and lookup contract; gzip bytes are listed as a lower-level correction payload estimate, separate from existing sample and metadata costs.

| Method | Table shape | Active cells | Raw serialized bytes | Gzip bytes | Added bits/full-vector float | Train WMAPE % | Held-out WMAPE % | Held-out change (pp) | Held-out whole-vector change (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| uncorrected | 0 | 0 | 0 | 0 | 0.00000000 | 33.45994 | 33.47853 | +0.00000 | +0.00000 |
| global_center_gain_l1 | 1 | 1 | 162 | 165 | 0.00011805 | 33.28798 | 33.31422 | -0.16431 | -0.02645 |
| global_residual_128 | 1x128 | 89 | 750 | 617 | 0.00044144 | 33.19238 | 33.22357 | -0.25495 | -0.04104 |
| global_residual_256 | 1x256 | 159 | 1264 | 905 | 0.00064749 | 33.18960 | 33.22630 | -0.25223 | -0.04060 |
| slice_residual_4 | 62x4 | 75 | 1230 | 579 | 0.00041425 | 33.26991 | 33.29083 | -0.18769 | -0.03021 |
| slice_residual_8 | 62x8 | 117 | 2222 | 779 | 0.00055734 | 33.20099 | 33.22942 | -0.24911 | -0.04010 |

The correction costs must be added to S's charged acquisition stream for any whole-vector RD comparison. This experiment measures only received-sample reconstruction; it does not retrain final S or claim an end-to-end RD gain.
