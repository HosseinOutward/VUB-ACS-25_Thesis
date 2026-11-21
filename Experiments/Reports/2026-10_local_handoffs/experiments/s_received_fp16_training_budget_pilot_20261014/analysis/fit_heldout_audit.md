# Received-FP16 fit versus heldout audit

No model was fitted in this audit. It evaluates the completed 20k and 100k candidate checkpoints on their received training sample I and on the same 20k heldout coordinates, sampled from the complement of the 100k set (NumPy PCG64 seed 9943). O43 is evaluated on the 100k sample I and heldout set. Candidate and O use the same 3-plane projected initialization, hash `082ab357d75ac374f1e9e16df47b5c0f94b99851ffd87b1622d3214c4917b668`.

Provenance: cached source problem `_/experiments/frozen_starting_svhn_seed43_rtx3090_20261007/problem/c13435385fb67dcc38578bab6ea6080e119612b356dff5517102221110e5c5a0.pkl`; target hash `7adfd1c464234afbe8299f27ec32685a363fd7bd4ac073dc71a0c594531af3b3`; candidate experiment identity `978c26fe62dcc9853542f6daeb732273cc3db946a0d8f9044db5b52131288bbc`. The target has 11,181,642 coordinates and 150 decoder side-information columns. Sample coordinate hashes are retained in the JSON companion.

Packet labels were decompressed and postprocessed from transmitted FP16 values; they match the saved received training labels exactly for both sizes. Sample normalization factors agree with the corresponding full-target factors within absolute tolerance `2e-10` (maximum observed difference `1.17e-10`, float32 roundoff). Reconstructed sample SI was normalized back using transmitted row factors and compared with full-target normalized SI: max absolute difference `9.54e-7`, mean approximately `6e-11`.

Each WMAPE column reports error against received labels on I and exact target on heldout; the target column also shows exact-target error on I. Normalized MSE and prior cross entropy use each checkpoint’s hard symbols and full decoder-available SI.

| Model / split | Rows | WMAPE against fit label (%) | WMAPE against target (%) | Normalized MSE against fit label | Prior CE (bpf) |
|---|---:|---|---|---|---|
| S-20000 / I | 20,000 | 10.2370 / 8.2595 / 6.9365 | 10.2370 / 8.2598 / 6.9370 | 0.0056 / 0.0035 / 0.0028 | 0.0005 / 0.0121 / 0.0061 |
| S-20000 / heldout | 20,000 | 83.8637 / 72.3726 / 60.8181 | 83.8637 / 72.3726 / 60.8181 | 1.1179 / 1.0092 / 0.9004 | 3.7671 / 3.8970 / 3.1856 |
| S-100000 / I | 100,000 | 39.2861 / 23.5266 / 15.3032 | 39.2861 / 23.5267 / 15.3033 | 0.0744 / 0.0273 / 0.0148 | 0.1826 / 0.0316 / 0.0510 |
| S-100000 / heldout | 20,000 | 76.0703 / 48.5174 / 35.6754 | 76.0703 / 48.5174 / 35.6754 | 1.1823 / 0.8696 / 0.7813 | 1.2927 / 2.2778 / 2.4562 |
| O43 / I | 100,000 | 71.7604 / 55.8562 / 37.4727 | 71.7604 / 55.8562 / 37.4727 | 0.7462 / 0.3939 / 0.2899 | 0.2433 / 0.1690 / 0.2876 |
| O43 / heldout | 20,000 | 72.7737 / 56.2390 / 37.8646 | 72.7737 / 56.2390 / 37.8646 | 0.7591 / 0.4107 / 0.3031 | 0.2454 / 0.1726 / 0.2887 |

The S checkpoints fit I much better than heldout. S-20k WMAPE moves from `10.24/8.26/6.94%` on I to `83.86/72.37/60.82%` heldout; its sample-trained prior CE moves from near zero to `3.77/3.90/3.19` bpf. S-100k moves from `39.29/23.53/15.30%` to `76.07/48.52/35.68%`, with prior CE `0.183/0.032/0.051` to `1.293/2.278/2.456` bpf. O43 is stable between I and heldout (`71.76/55.86/37.47%` vs `72.77/56.24/37.86%`; CE `0.243/0.169/0.288` vs `0.245/0.173/0.289`). This identifies severe sample overfit in the candidate quantizer and prior; the 100k heldout distortion also matches the whole-vector worker result within sampling variation.

Warm initialization is confirmed in source: the candidate loader retains `warm_training=True`, stores the projected O parent state, and `_train_finite_candidate` loads that state before each attempt. The candidate projected initial-state hash equals the frozen reference and O comparison initialization. No cold reinitialization explains the generalization gap.

Full per-stage metrics and hashes: `fit_heldout_audit.json`.
