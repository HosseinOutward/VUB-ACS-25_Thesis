# Experiment reports

One folder per investigation. Each folder has its own `README.md` indexing its parts.

Naming: `YYYY-MM_topic/`.

### 2026-11 — Client encoder history, width and held-out selection

[2026-11_client_encoder_history](../../Archive/2026-11_client_encoder_history/README.md)

Matched S_codec windows (4 seeds, clients 0–9, 1 trained + 9 frozen rounds) gave the O/S/T
encoders five prior own-client vectors. History did not help: −0.32% (O), +2.47% (S) and
+8.24% (T). Widening O to 256 looked like a 6% gain, but it was driven by frozen-round stage-1
prior blow-ups in the narrow model and was neutral (+0.63%) without them. Held-out RD checkpoint
selection was the only variant with no blow-ups. Only the report is kept; code is at tag
`archive/client-encoder-history-2026-11`.

---

### 2026-10 — Alternating prior and quantizer training

[2026-10_alternating_prior_quantizer](../../Archive/2026-10_alternating_prior_quantizer/README.md)

Five-client round-7 diagnostic with fixed rounds-5–6 decoder SI. Prior-only fitting reduced
estimated rate substantially, but continuing the quantizer with that improved prior frozen
did not improve RD after another prior fit. The quantizer therefore seems not to have been
constrained by prior underfitting in this setting. Experiment code, a complete report, an RD
plot, and one measurement table are colocated under `Experiments/Archive/`.

---

### 2026-10 — Oracle protocol stability and multi-round alternatives
`2026-10_oracle_protocol_stability/`

Stable WZ optimizer defaults restored usable OR quantizers. Complete OR/TR windows favor OR;
multi-round OMR/TMR and fallback-selection diagnostics did not establish a decisive incremental
win over simpler OR. The handoff separates complete 1-trained+9-frozen protocol averages from
partial/common-history diagnostics, documents frozen-prior failures and acceptance/retry limits,
and preserves experimental source snapshots and compact evidence. Closed run folders are colocated
with their plans under this investigation's `runs/` and `plans/`; raw runs remain gitignored.

---

### 2026-09 — Warm-start retraining studies
`2026-09_warm_start_retraining/`

Archive of the synthetic shifted-side-information study and the SVHN/ResNet-18
gradient warm-start development studies. Includes source/configuration, compact
reports and per-repeat evidence; excludes traces, checkpoints, caches, logs, and
abandoned run versions.

---

### 2026-09 — Sparse initial side information
`2026-09_sparse_initial_si/`

**How do O and T behave when their five-round initial SI is raw versus classically quantized?** Runs
30-client ResNet-18/SVHN windows starting at rounds 5, 10, and 20 with three learned binary planes
and the schedule `(codec, F×6)`.

---

### 2026-08 — Cross-worker side information
`2026-08_cross_worker_side_information/`

**Is the distributed half of the codec earning its keep?** Prices what the *other workers'* past
updates add over a worker's own, and tries six ways to widen it. Verdict: worth ~5% as currently
implemented; six attempts to widen it landed at or below zero. The sparsity mask is the one lead
left open.

---

### 2026-08 — Index-aware multi-round codec
`2026-08_index_aware_multi_round_codec/`

**Can exact coordinate embeddings plus lagged training make the oracle WZ codec the best curve?**
Exact identity and shared router gradients work, but their training-round gain reverses when frozen.
OMI beats TMI by 0.02457 bit yet ties T and loses to O; plain lag-1 OM is best by 0.00879 bit over O.
Giving OM/TM raw-source local history at the encoder also loses about 0.012 bit to matched controls.

### 2026-10 — History storage distortion
[2026-10_history_storage_distortion](../../Archive/2026-10_history_storage_distortion/README.md)

**How much distortion does compressed reconstruction history add to real updates?** On one
seed-44 SVHN/ResNet18 trajectory, centered 18-bit-prefix storage changes exact zeros and has a
large relative-error tail near zero. Round-shared factors reduce the >1% full-SI error fraction,
but do not remove zero or small-value distortion. The archive retains five reports, six figures,
compact measurements, pooled layer/magnitude tables, and regeneration code. This is a storage
diagnostic; codec RD, deployment feasibility across workers, and FL convergence were not tested.

---

### 2026-10 — Sampled-codec development studies

[2026-10_sampled_codec](2026-10_sampled_codec/README.md)

Can a useful quantizer be fitted from acquired current-update samples after paying the acquisition cost? The studies cover sample/optimizer searches, extra planes, refinement, held-out fitting and full-vector acquisition. Most use one fixed SVHN/ResNet18 target rather than a complete protocol window. The archive retains reports, code, dated plans, compact measured records/configurations/figures, and provenance hashes. Historical full-target-fitted priors and free raw-sample controls remain explicitly identified as access confounds.
