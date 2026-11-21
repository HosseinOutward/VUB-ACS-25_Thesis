# Seed handling audit

No seed-handling defect was demonstrated in the matched starting-model O, Oτ.25, raw-Sτ.25, or T runner. This statement covers the source review, saved 43–45 artifacts, and the probes below; the separate full-size GPU S43 replay is recorded by the experiment's final analysis.

The fit seed changes stochastic optimization while the seed-43 starting weights, target, side information, normalizers, numerical policy, and accelerator remain fixed. This tests sensitivity to fine-tuning randomness conditional on that one starting model. It does not test variation across starting-model seeds. For raw S, the fit seed also changes its 3,000,000-coordinate training pool.

## Checks and evidence

| Check | Result |
|---|---|
| Reset Python, NumPy legacy, PyTorch CPU, and both CUDA generators with `set_global_seed` | Seed43 reproduced exactly after seed47; changing the seed changed all tested streams. |
| Saved initial-state hashes, 12 full fits (four methods × seeds43–45) | One identical initial hash per method. O, Oτ.25 and S share the full-SI prefix; T shares its own fixed five-column projection. |
| Saved trained states | All three joint hashes and all three native-prior hashes differ within each method. The seed changes the actual fits. |
| Separate prior fitting | Encoder, decoder, binner, and reconstructor tensors remain exactly unchanged in all 12 saved joint/native pairs. |
| Saved S sample pools | Reconstructed all 9,000,000 indices exactly from the corresponding fit seeds. Coordinate seeds: 43→494155588, 44→1438136084, 45→2100288459. All three sample hashes differ. |
| Isolated seed-zero normalization and dedup generators | Identical factors/groups across fit seeds and no advancement of global CPU torch RNG state. These fixed seeds serve codec reproducibility, not optimization. |
| CPU toy fits using the real network, quantizer loss, and fixed-symbol prior loss | Four quantizer steps plus four prior steps; seed43 reproduced batch indices and both fitted states exactly after an intervening seed47 fit and different constructor RNG consumption. Seed47 changed batches and both fitted states. Warm initial weights stayed equal. |
| Existing sampled-codec tests | `test_sample_seed_is_payload_owned` and `test_preceding_weights_are_used_and_can_supply_a_shorter_prefix`: 2 passed. |

Reproduce the artifact and CPU/RNG probes from the repository root:

```sh
PYTHONPATH=. .venv/bin/python _/experiments/five_seed_svhn_20261008_analysis/seed_audit_probe.py
.venv/bin/python -m pytest Experiments/Protocol_test/test_sampled_codec.py -k 'seed_is_payload_owned or preceding_weights' -q
```

The full tensor hashes and probe outputs are saved in `seed_audit_probe.json`; the reproducing code is `seed_audit_probe.py`. The toy fit uses CPU Adam and synthetic rows, so its exact-repeat result is a control-flow check, not a replacement for the full-size GPU replay.

## Source review

- `Experiments/Protocol_test/starting_model_comparison.py:200` resets the fit seed immediately before training each method/seed case. Codec construction precedes this reset, and `load_warm_start_states` strictly loads and clones every deployed parameter from the retained starting state. No mutable trained model is shared between cases.
- `FL_code/cancer_protocol/wz_quantizer.py:547` draws new epoch rows with global-device `torch.randint`. Training encoder/prior Gumbel draws use the global torch stream in `brent_wz_models.py`. Quantizer candidates load the same retained parent before each attempt, and candidate attempts advance the RNG stream rather than all being reseeded identically.
- `FL_code/cancer_protocol/prior_code.py:231` independently copies the source prior or builds and strictly loads the supplied prior state for each attempt. Only prior parameters are optimized. The prior's minibatch stream continues from quantizer fitting; it is not silently reset to a constant seed.
- `Experiments/Protocol_test/starting_model_comparison.py:109` derives the raw-S coordinate seed from the freshly seeded global CPU torch generator; NumPy PCG64 then deterministically selects distinct sorted coordinates. The saved 43–45 arrays match that mechanism exactly.
- `FL_code/FL_core/utils.py:65` and `FL_code/cancer_protocol/wz_quantizer.py:1230` seed separate local generators for normalization and dedup projections. They do not call global seeding or freeze the epoch/Gumbel draws.
- Practical S carries its coordinate seed inside `SamplePayload`; decoding regenerates coordinates independently of subsequent global RNG draws. It has different acquisition/replacement semantics from the raw-S research control and should not be presented as the identical experiment.

## Limits relevant to interpreting the five-seed table

- Matched seed labels do not imply every O/S/T method uses identical random draws: methods consume different operations and S adds sample selection. Pairing controls the starting seed label, model, and data; it does not construct common random numbers throughout all methods.
- The configured numerical policy records `deterministic_algorithms=False`. Seeding alone is not a guarantee of bitwise GPU determinism. The dedicated same-seed full replay checks the actual setup without changing numerical policy or hardware.
- The two discarded fits are performance-based trimming, not invalid-data or client exclusions. Report their seed IDs and ranking rule, and retain the all-five mean alongside the requested best-three mean so that selection effects remain visible.

## Five-seed analysis review

Read-only review of `Experiments/Protocol_test/five_seed_tables.py` found no demonstrated mathematical error in averaging or ranking. Independent numerical probes checked:

- Incremental stage rates `[1, 2]` and `[3, 4]` produce mean cumulative rates `[2, 5]`.
- Raw WMAPE `[20, 10]` and `[30, 20]` produce `[25, 15]`, then `20*log10([25, 15]/100)`; individual dB values are not averaged.
- A curve with distortion dB `[-8, -4, -2]` and full-SI cumulative rates `[3, 2, 1]` has mean rate **2.21875 bpf** over `[-7, -3]`, including its interior knot at -4.
- Against a second piecewise-linear curve with different knots, the reported common-span score `100*(mean_candidate_rate/mean_reference_rate - 1)` equals `rd_metrics.rd_curve_gap` when both curves are explicitly clipped to the same bounds.

Every seed uses the same common distortion interval for trimming. Its integrated F-reference denominator is fixed, so ranking by mean rate and ranking by the corresponding equal-distortion rate gap give the same order. Selection is separate for each codec and uses full-SI rANS, including for T; it does not claim that selected cohorts still share identical seed IDs. The primary and native final matrices use each pair's full shared range, explicitly distinguished from the ranking interval. Full directed matrices recompute the reverse direction.

Source archives from the original O/S, T, Oτ.25, both 46–47 extension roots, and the S43 replay were compared. Every archived `FL_code/` file is byte-identical across all six roots. The static comparison runner is byte-identical across the Oτ.25 control, both extensions, and replay. Relative to the earlier O/S and T runner, its only changes add the Oτ.25 option/dispatch and move S's identical `tau=0.25` method into the shared `TunedQuantizer` base; raw-S sampling and existing-method fit behavior are unchanged. Practical S default edits occur outside the raw-S runner and do not alter its explicit retained config or training target.

## Completed full-size extension and GPU repeat

`final_validation.py` validates all20 unique fits, 15M S coordinates, five distinct joint/native hashes per method, matching initial tensors, stage/scalar agreement, and all three completed workers/plotters. See `validation.json`. The independent S43 repeat has exact sample indices and every joint/native tensor, exact measured stage rates and raw WMAPE, and unchanged effective training config; see `gpu_repeat_validation.json`. No seed defect was found. The original S/O advantage is sensitive to the additional seeds; the full report retains all five and selected-three means.
