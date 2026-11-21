# Classical SI screen — 18 November 2026

This is a small screening experiment, separate from production and the running S-codec jobs.
Everything for it lives in this folder: downloaded source, adaptations, gradient subsets,
plans, results, source notes and figures. No shared environment packages are installed.

## Data and access

`prepare.py` reads the existing `setup_svhn_20261113` server checkpoint with a read-only memory
map. Its `initial_history` contains genuine raw SVHN/ResNet18 updates for 30 clients at rounds
0–4. No FL replay or GPU computation is needed. Six convolution tensors contribute 64 sampled
contiguous blocks of 128 coordinates each. Whole blocks are disjoint across 4,096 training,
2,048 calibration and 2,048 test coordinates. The data occupies about 29 MiB.

The main subset has target clients 0,5,17,29 at rounds 3 and 4. The decoder sees either its target
client's three preceding vectors (3 features) or all thirty clients' three preceding vectors
(90 features). **No current-round or future client updates are side information.** Histories
are exact raw setup grants, not lossy feedback. This is an early-round subset study, not the
usual trained-plus-nine-frozen protocol window or an FL accuracy/convergence experiment.

Classical ridge/boosted-tree predictors fitted on training coordinates turn those histories
into decoder mean/scale features. Choices use calibration coordinates; test labels never fit
predictors, quantizers, rate models, or select operating points. In the final screen the WZ
Lloyd decoder uses a 4×4 histogram of mean/log-scale SI; modulo/DISCUS use the scalar predicted
mean. The entropy prior uses mean and log-scale. This bottleneck limits conclusions about all the
information in the original histories.

There are two quantizer encoder settings:

- `encoder_own=False`: quantize the source itself, with no history input to the quantizer.
- `encoder_own=True`: subtract the common own-history prediction before quantization and add it
  back after decoding. This is a legal use of shared own history in conditional WZ coding;
  the quantizer encoder still never sees other clients' realized history. For ordinary Lloyd
  or native TCQ with own-history transport this is a non-WZ predictive coding reference.

Current-target TRAINING/calibration coordinates and fitted weights are free oracle design
grants. Models/parameters are frozen for held-out test coordinates; model transmission, sample
acquisition and initial raw-history costs are not paid. These rates are screening symbol rates,
not deployed FL communication costs.

## Methods and provenance

- `lloyd`: downloaded BSD ECVQ solver, ordinary Lloyd at zero entropy penalty.
- `ecvq` (final screen): the same downloaded solver with positive entropy penalties, fitted on
  unit-variance training sources; encoder assignment includes the entropy penalty. This supplies
  an entropy-constrained non-WZ reference in addition to ordinary distortion-only Lloyd.
- `wz_gla`: **paper-based finite histogram WZ adaptation**, initialized with the downloaded
  solver. No runnable upstream WZ Lloyd optimizer was found; all new SI updates are identified
  in `notes/lloyd_sources.md`. This is not a claim of reproducing the paper's continuous optimum.
- `modulo`: scalar nested-lattice modulo quantization adapted from downloaded code. This is
  a finite scalar lattice; no asymptotic vector-lattice optimality is claimed.
- `tcq`: downloaded 64-state TCQ Viterbi construction, ported from Torch to small NumPy code.
  It transports complete path/member symbols; native reconstruction ignores SI.
- `discus`: downloaded four-state MATLAB trellis/coset decoder port. The encoder transports
  only a path bit; decoder SI selects the omitted member. This is a WZ binning prototype,
  **not** the Yang TCQ+LDPC implementation. Octave is absent, so the upstream MATLAB was not
  executed; exhaustive small Viterbi checks and independent branch-table checks cover the port.

Pinned commits, source URLs, licenses (including absent licenses), exact adaptations and tiny
smoke results are in `notes/` and `vendor/`. The original source downloads total less than 1 MiB.

## Transport and randomness

The existing repository rANS implementation is reused unchanged. A smoothed empirical prior
is fitted on calibration symbols using decoder mean/scale bins. Both symbol cross-entropy and
measured rANS payload rates are reported; header/lane flush overhead is separated. Every stream
is actually decoded and compared with its symbols.

For all-client SI this is explicitly **oracle conditional rANS**: transport endpoints are
granted the decoder context and prior weights, as in the repository convention. The quantizer
encoder remains denied other-client SI. This is not an implemented Slepian–Wolf encoder.
The own-history predictive reference can supply its context at both endpoints legitimately.

Modulo and WZ initialization are evaluated with seeds 43,44,45 on identical data/splits.
Deterministic Lloyd/TCQ/DISCUS results are computed once and repeated identically in matched
seed tables; these are marked `deterministic_reused`, not independent fits. WZ cyclic-label
permutations can converge to identical partitions, so its seed spread may be zero.

Common Lagrange weights select candidates on calibration rate and normalized MSE. These define
matched operating points for pooling; test points are not selected into an optimistic envelope.
Keep fixed rates, marginal rates, conditional cross-entropy and actual rANS rates separate.

`confirm_v1` is retained as an initial diagnostic. `confirm_crossfit_v2` fixes optimistic training
SI: the quantizer's training predictions are now out of fold, while calibration/test predictions
come from a model fitted only on training coordinates. It also selects modulo spacings from the
whole training-derived grid using calibration performance and reduces the WZ decoder table to
eight SI cells. `final_v3` adds the actual positive-penalty downloaded ECVQ reference; it keeps
those corrections and uses distinct-support quantiles to initialize/source-grid sparse data,
avoiding codebook collapse caused by repeated zero-valued quantiles. It also lets WZ Lloyd
reconstruction use both predicted mean and scale. Source snapshots preserve each version. Versions are
reported separately, never pooled. Predictor-seed robustness plans are explicitly smaller subsets.

## Reproduction and resource limits

The locked final run is `final_fresh_v4.json`, using `data_fresh/`. Its test blocks are disjoint
from every original prototype coordinate; training/calibration arrays are unchanged. Five tensors
have 4,096 fresh test coordinates, and the smaller first convolution has 1,152. The histogram prior
selects marginal, mean-only, scale-only or joint tables on an internal calibration split and refits
that choice on all calibration data. Conditional counts shrink toward a smoothed marginal, with
no added uniform pseudocount in each conditional cell. Selected and marginal rANS payloads are
both measured. Compact selected symbols/contexts are retained for rate-only audits.

`pipeline.py` runs this main set, then predictor seeds 44/45 on four matched cases (tensors 3/4,
round 4, clients 0/17; quantizer seed 43 fixed). Compare them with the same four seed-43 cases of
the main run; do not pool their smaller coverage into the main curve. The main run keeps quantizer
seeds 43/44/45. Earlier versions are diagnostics and never enter the final aggregate.

Run extraction once, then a fresh named plan through the existing detached supervisor:

```bash
.venv/bin/python -m Experiments.classical_si_probe_20261118.prepare
.venv/bin/python -m Experiments.Protocol_test.detached_replay launch \
  Experiments/classical_si_probe_20261118/confirm.json \
  --worker-module Experiments.classical_si_probe_20261118.run \
  --plotter-module Experiments.classical_si_probe_20261118.live_plot \
  --plan-module Experiments.classical_si_probe_20261118.config
systemctl --user set-property --runtime fl-wz-classical-si-confirm-20261118.service \
  MemoryHigh=1200M MemoryMax=1800M MemorySwapMax=0 CPUQuota=100% CPUWeight=10 IOWeight=10
```

One CPU worker, no CUDA context; initial measured process-tree RSS was 544 MiB and cgroup
memory below 0.5 GiB. The existing supervisor records its scheduled health checks and keeps
the disposable live plotter enabled. Stop only this experiment's named unit. Existing running
jobs and setup artifacts are never changed. Plans use fresh output roots and refuse reuse;
source snapshots and the data manifest make each version reviewable.
