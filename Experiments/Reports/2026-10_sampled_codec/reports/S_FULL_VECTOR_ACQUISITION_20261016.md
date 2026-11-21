# Full-vector S acquisition pilot

This fresh, single-gradient diagnostic compares O, received-prefix MAE S with 3,600,000 acquired coordinates, and the same S with all 11,181,642 coordinates acquired. It matches the recent sampled studies: SVHN/ResNet18, trace seed 43, target round 5/client 0, preceding model trained on client 1, and 150 decoder-visible history columns from rounds 0–4. Fit seed is 43. This is one trained target, **not** the default population comparison of one trained plus nine frozen rounds. No clients or fit seeds are excluded; retained coverage is 1/1 client for each finished method.

Historical reference vectors, weights and dataset files were absent in this checkout. The pilot regenerates the reference into a fresh directory and fits a fresh paired O. Historical O measurements are not silently combined with a newly reconstructed reference. The SVHN train file is downloaded from the torchvision dataset source and checked against MD5 `e26dedcc434d2e4c54c9b2d4a06d8373`.

The historical trace used an RTX 3090 as logical `cuda:0`. The CUDA and `nvidia-smi` index orders differ on this host. Launch pins the RTX 3090 by its GPU UUID, retaining logical `cuda:0` and the same GPU model for trace generation and fitting. Cases run sequentially: host memory is approximately 31 GiB total/26 GiB available before launch; past single workers used about 5–7 GiB RSS. No parallel codec workers are started.

## Experiment and interpretation

The acquisition refiner has the existing normalized-MAE objective and is trained on decoder-available baseline client 1, never the current client 0 target. Its three-plane prefix is frozen. Final S fits the received prefix bins and decoded teacher values with its encoder frozen. Optimizer settings match the recent best MAE received-prefix study. Sample pool size and the 550,000-row per-epoch optimizer cap remain distinct quantities.

At full coverage, standard S delivers its already-received acquisition reconstruction at every final S stage. There are no ordinary current-model symbol bytes. The complete acquisition is charged once, from final S stage 1; later stage increments are zero. Thus the actual trained-round S result is a **single RD point**, and its curve gap is unavailable. It must not be presented as a new three-point quantizer improvement. The acquisition prefixes provide a separate, useful RD curve, measured with actual rANS prefix payloads and their decoded stage WMAPE. Their earlier prefixes do not claim the final S model could have been fitted before the full acquisition arrived.

Rate accounting keeps acquisition rANS symbol streams (including their coder headers/lanes), normalization/coordinate metadata, and serialized whole payload/model weights separate. No sample cost is added twice. Acquisition prior weights remain fixed while encoding the current vector. Final O/S conditional priors are actually fine-tuned on the current target symbols with full server SI, following the existing oracle/prior-availability assumption; this pilot does not establish deployment without that assumption. Quantization and conditional entropy coding remain separate operations.

Use the supplementary full-vector report for full square directed equal-distortion matrices, stage RD data, acquisition-prefix curves and sample-cost diagnostics. Gaps are evaluated only on overlapping monotone curves using `rd_metrics.rd_curve_gap`, after averaging cumulative rates and raw WMAPE. Native and full-SI rANS coincide here; temporal measurements are unavailable. Repeated/full-coverage final stages are flagged and produce unavailable gaps rather than artificial zero gains.

## Execution

Plan: [s_full_vector_20261016.json](https://github.com/HosseinOutward/VUB-ACS-25_Thesis/blob/11458d28a4bddeba0d9b70f07256cbd222a3f337/Experiments/Protocol_test/Archive_final_experiment_reports/2026-10_sampled_codec/plans/s_full_vector_20261016.json). It composes a fresh reference plan and a three-case sweep plan.

```bash
CUDA_VISIBLE_DEVICES=GPU-fb701071-aa18-5004-3861-1c836295d773 .venv/bin/python -m Experiments.Protocol_test.detached_replay launch \
  Experiments/Protocol_test/plans/s_full_vector_20261016.json \
  --worker-module Experiments.Protocol_test.full_vector_acquisition \
  --plotter-module Experiments.Protocol_test.full_vector_acquisition \
  --plan-module Experiments.Protocol_test.full_vector_acquisition
```

The detached supervisor keeps the live plotter enabled and records health at 1, 5 and 30 minutes, then every 90 minutes. During reference regeneration the sweep plotter waits for its first records. Stop only this run with `systemctl --user stop fl-wz-s-full-vector-20261016`.

Reference: `_/experiments/s_full_vector_reference_20261016/`.
Results: `_/experiments/s_full_vector_20261016/`.
Control/logs: `_/experiments/s_full_vector_20261016_control/`.

Status: launched on 16 October 2026 as `fl-wz-s-full-vector-20261016`; numerical results are pending. Preflight verified that the regenerated trace identity exactly matches the historical reference (including the RTX 3090 device signature); the downloaded training dataset has 73,257 images. The focused codec, sweep and orchestration/report suites passed **145 tests**, with the report suite rerun after adding full-vector acquisition/final-output consistency assertions.

The final supplementary report, JSON data and plot are written automatically to `_/experiments/s_full_vector_20261016/final_analysis/full_vector_rd.{md,json,png}`. Live partial reports use the sweep `analysis/` directory. The ordinary sweep report remains `final_analysis/report.md`. Its historical wording about including metadata in the primary rate is superseded by the supplementary report: primary RD uses measured symbol-stream rANS rates; exact serialized sample-packet cost and metadata-only size are shown separately. No historical measurements are substituted for missing new points.

The full-coverage regression exposed and fixed an experiment-only empty-stream prior evaluation. Standard S already handled empty ordinary rANS output; the measurement subclass now also handles that boundary. Full acquisition prefixes are re-encoded with identical coder settings for measurement only; the transmitted payload and primary rates are unchanged.

## Added training-label diagnostic

The follow-up plan `plans/s_full_vector_labels_20261016.json` reuses the **same** completed full-coverage S fit and its joint/native model weights. It evaluates that fitted encoder/decoder on all current-target coordinates without substituting received acquisition values into the output. Every newly fitted three-plane symbol is actually rANS encoded and decoded. No additional quantizer or entropy-prior fitting is performed. This isolates the output of the learned model from the direct replacement rule, while keeping the received quantized labels, fit, normalization and SI fixed. The selected S configuration freezes the encoder, so this is decoder adaptation to received lossy labels, rather than a separate fit of all networks.

Three rate views share exactly the same model, symbols and stage WMAPE:

- **Symbols only:** excludes acquisition cost deliberately; this is a training-label diagnostic, not a deployable communication saving.
- **Acquisition stream paid:** adds the measured acquisition rANS stream once, at stage 1, in addition to all newly coded symbols.
- **Complete acquisition packet paid:** adds the exact serialized acquisition packet once instead of its bare rANS stream, capturing packet/metadata cost without double counting. Whole-model distribution remains under the existing O assumption.

All views are compared with the same fresh O and standard partial/full-coverage S records using directed, equal-distortion RD gaps over shared monotone ranges. A separate output root, `_/experiments/s_full_vector_labels_20261016/`, preserves the original run. The diagnostic waits for the source worker to exit, then validates source completion and identity before reading its fitted weights. A source failure is reported rather than replaced by historical data.

The follow-up was launched as `fl-wz-s-full-vector-labels-20261016`, on the same UUID-pinned RTX 3090, using the detached supervisor with its live plotter enabled. It waits on the specific source process with a Linux pidfd; it does not poll or fit concurrently. Replay/accounting and existing orchestration/report checks passed (7 focused checks, including a real-network/rANS replay with only fitting stubbed). The replay verifies unchanged weights, identical joint CE to the source, zero symbol errors, and identical distortion across the three cost views. It also retains the replay payload, CSV and completion record under `cases/labels_only/target/`.

Its report/data/plot will be `_/experiments/s_full_vector_labels_20261016/diagnostic.{md,json,png}`, with refreshes under `analysis/`. Source outputs remain unchanged. Logs and scheduled health checks are under `_/experiments/s_full_vector_labels_20261016_control/`.

## Completion

Both runs completed successfully on 16 October: the source supervisor finished at 13:49:59 CEST and the diagnostic at 13:52:04 CEST. All 3 source cases and the replay completed without symbol errors. [Consolidated measured results, square directed matrices, and stage RD tables](S_FULL_VECTOR_RESULTS_20261016.md) supersede the pending-result notes above.
