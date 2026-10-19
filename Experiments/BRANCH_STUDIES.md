# What the three experiment branches do

These branches investigate different parts of the same two-step pipeline: a learned WZ quantizer emits symbols, then a conditional entropy coder compresses them. Decoder-visible history is side information; current raw targets are not automatically available to the fitter or decoder.

## 1. `experiment/alternating-prior-quantizer`

**Question:** Does an inadequately fitted joint prior push the quantizer toward a worse RD solution?

On one SVHN/ResNet18 target round, five clients and fixed preceding decoder SI, the experiment runs joint training → prior-only fitting → quantizer continuation with the prior frozen → prior-only fitting → joint continuation → final prior-only fitting. It holds SI fixed and measures three binary stages.

The first prior-only fit reduced estimated rate by 38.78% at equal distortion. Continuing the quantizer then cost 1.80%; final joint-plus-prior continuation was 2.10% worse than the first fitted-prior curve. This supports separately fitting the prior in this setting; it does not establish a general advantage for alternating optimization. These are conditional cross-entropy estimates, not measured rANS transport.

**Artifacts:** [archive](Archive/2026-10_alternating_prior_quantizer/README.md), runner/plan/plotting code, configuration, 90 measured observations, the phase comparison report and RD plot. All are small and retained.

**Integration:** already an ancestor of master and both other experiment branches. It adds nothing in a new merge and does not replace active training.

## 2. `experiment/history-storage-distortion`

**Question:** How much error is introduced merely by retaining decoder history, before using it as SI?

The standalone runners replay actual local FL updates and compare exact float32, raw 18-bit prefixes, production scale/center normalization, fresh factors, power-of-two scaling, float16, and round-shared factors. Additional runs measure all-client admission/retrieval latency and full-SI error histograms. The experimental round-shared factors come from the first admitted item and are retained in each stored vector; they are not an automatic change to production history.

The main finding is that centering before prefix truncation can produce large relative errors near zero despite small global WMAPE. Round-shared factors improve global MAPE but do not remove that mechanism. Memory figures are local bytes per float, not communication bitrate. End-to-end codec RD and FL convergence were not measured.

**Artifacts:** on that branch, `Experiments/history_distortion/` contains runners/tests, five reports, compact pooled layer/magnitude tables, original global summaries and metadata, timing/profile/histogram tables and six PNG/PDF figures. Four detailed CSVs were replaced with pooled additive statistics; individual client/round rows require replay. The retention manifest records their sizes/hashes.

**Integration:** adds an independent experiment directory. It does not modify production history policy. This branch has been kept separate pending consolidation.

## 3. `experiment/sampled-s-sr`

**Question:** Can a useful quantizer be fitted from acquired current-update samples after paying their acquisition cost?

S acquires selected coordinates through the preceding deployed quantizer and fits from their decoded values with decoder-visible SI. Its acquired reconstruction replaces those sample positions; the newly fitted machine codes the other positions. SR uses conditional rANS for symbol transport. SO/SOR use exact raw sampled labels and code every final coordinate; the current implementation charges their serialized raw acquisition packet. Historical free-raw-sample records retain their original assumption. O assumes free full-target fitting and is a privileged reference.

This branch develops sample-count and optimizer searches (including provisional S08 defaults), extra acquisition planes, a dedicated refiner, loss variants, frozen encoder/backbone capacity and receiver-only held-out fitting. Shared training changes add optional validation checkpoint selection, hard/deterministic input controls, bounded candidate attempts and resource release. Separate quantizer and entropy-prior fitting remain explicit. Some historical measurements refit the prior on current full-target symbols; those rates retain that access assumption.

The 16 October study additionally acquires the entire vector. Standard S then delivers the acquired values everywhere and has one final RD point, with no ordinary new-model stream. A separate diagnostic replays the fitted model without replacement and reports free-acquisition, stream-paid and packet-paid cost views. Paying for acquisition and then coding all coordinates is expensive; it is not a new deployed three-stage S curve. Most studies use one fixed gradient and repeated fit seeds, not a full population protocol window.

**Artifacts:** [consolidated study archive](Protocol_test/Archive_final_experiment_reports/2026-10_sampled_codec/README.md) contains completed reports, study-only runners/tests, dated plans, compact measurements and configurations. Routine logs and regenerable duplicates are omitted; the manifest preserves provenance and omissions.

**Integration:** S/SR is officially implemented in `FL_code/cancer_protocol/sampled_codec.py` and registered through the generic Protocol_test runner. Ongoing codec/refiner/replay/budget/numerical tests remain active. Historical development code and completed evidence are archived in [the 2026-10 study archive](Protocol_test/Archive_final_experiment_reports/2026-10_sampled_codec/README.md); no new measurements were made for this promotion. Historical free-sample and full-target-prior assumptions remain visible in their reports.

## Consolidation

The earlier review found clean three-way merges for history and sampled into master, in either order. Master also preserves the numerical-policy fix and reconnected remote history. Studies 1 and 2 are merged and archived. Sampled S/SR promotion is complete in `FL_code/cancer_protocol/sampled_codec.py`; completed studies and tests are archived, while ongoing integration tests and replay machinery remain active. No new training or research measurement was performed. No remote branch is updated by this local cleanup.
