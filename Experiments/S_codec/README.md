# S codec experiment

The three entry points have separate responsibilities. `generate.py` trains the common
starting models and publishes 31 checkpoints. `load.py` reconstructs decoder objects from
those files without fitting. `run.py` requires that setup and measures independent seeded
windows; it never generates missing checkpoints.

The supplied setup uses SVHN/ResNet-18, 30 clients, and FL seed 43 on `cuda:0`.
Round numbers are zero based. The global checkpoint is the complete FL continuation at
the **start of round 5**, including server/client optimizers, buffers, scaler and loader
states, plus raw rounds 0–4 needed to decode the initial O models. The other 30 checkpoints
hold each client's deployed four-plane O model and its preserved joint prior, fitted at
round 5. They contain no SI tensors. Generation uses ordinary cold O training and the
current candidate acceptance rules.

Loading replays **F at rounds 5–9**, using those fixed weights and refreshed decoder SI.
There are no quantizer or prior fits in this step. Every bootstrap decoded update is
explicitly fed back to its owning worker. This setup feedback is an uncharged setup grant
needed for T's temporal SI; it is recorded separately from measured transport. Clients
never receive other clients' histories. The server sees all thirty clients, in ascending
order, including earlier clients' current-round reconstructions.

The global model always advances using **raw updates**, independently of the quantizers
and their outputs, exactly as in `Protocol_test`. Each case starts from a fresh load of the
same setup. All 30 clients contribute history every round. Clients 0–9 train and are
measured at round 10, followed by F at rounds 11–19; clients 10–29 continue the bootstrap
O models using F. Codec seeds 43, 44, 45, and 46 vary fitting independently of the fixed FL
seed. No priors are refitted on F rounds. Cases run serially within each method, with a
disposable process per seed. O and the dedicated T setup/baseline flow run concurrently
in two memory-bounded process trees.

`warm_protocol.py` loads the **same client's saved quantizer weights before training**.
The O/T warm quantizer budget is 35 epochs and two accepted candidates per client, with
the existing acceptance gate and eight-attempt cap. Native priors fine-tune existing
weights for 30 epochs; T's full-SI prior also starts from its saved T prior. F rounds never
reload the old parent or refit priors. S retains all four parent planes for its sampled
training and acquisition; its sample-fit options remain explicit codec settings.

`generate_t.py` is a separate, one-time flow producing 30 native three-plane T checkpoints
at round 5, including temporal and full-SI prior weights. It uses the existing global FL
checkpoint and raw rounds 0–4. Each T model sees its own five temporal updates; its full-SI
comparison prior sees the common server O ledger. T setup reconstructions do not replace
that ledger. The measured T cases still load the same O-decoded rounds 5–9 as O/S; only
their fine-tuning parents differ. There is no O-to-T input projection.

The O/T baseline plans use OR/T, labeled O/T. T keeps its name and uses oracle full-SI
rANS; the former temporal TR transport is now `Ttemporalrans`. Ordinary rANS uses an oracle
prior fitted on all current symbols with full server SI. S/SO preserve their sample-trained
native priors and fit an independent oracle prior for the ordinary symbol stream. Acquisition
still uses the preceding deployed model and is charged once. Frozen rounds reuse both priors.
The matching fields are `oracle_full_si_prior_rate`, `oracle_full_si_prior_stage_rates`, and
`oracle_full_si_rans_*`. Native S prior measurements remain in `server_si_prior_rate`.
These oracle transport rates simulate best-case performance for the given learned prior,
with encoder SI and prior weights granted.
The S plan uses SR, with three ordinary planes and one additional acquisition plane.
Quantization and entropy coding remain separate; O's full-target fitting and the existing
decoder-available prior assumptions are oracle controls. S acquisition is charged by its
codec. Keep setup fixed when changing S.

Run the stages independently:

```bash
.venv/bin/python -m Experiments.S_codec.generate Experiments/S_codec/plans/setup_svhn_20261019.json
.venv/bin/python -m Experiments.S_codec.load _/data/s_codec/setup_svhn_20261019
.venv/bin/python -m Experiments.S_codec.generate_t Experiments/S_codec/plans/setup_t_svhn_20261019.json
.venv/bin/python -m Experiments.S_codec.run Experiments/S_codec/plans/o_warm_svhn_20261019_r2.json
.venv/bin/python -m Experiments.S_codec.run Experiments/S_codec/plans/t_warm_svhn_20261019.json
```

Run O fine-tuning and the dedicated T preparation/baseline flow under the existing
supervisor with health checks and live plots:

```bash
.venv/bin/python -m Experiments.Protocol_test.detached_replay launch \
  Experiments/S_codec/plans/o_warm_svhn_20261019_r2.json \
  --worker-module Experiments.S_codec.run --plan-module Experiments.S_codec.config
.venv/bin/python -m Experiments.Protocol_test.detached_replay launch \
  Experiments/S_codec/plans/t_warm_svhn_20261019.json \
  --worker-module Experiments.S_codec.pipeline_t --plan-module Experiments.S_codec.config
```

Once setup exists, run S through the same supervisor with `--worker-module
Experiments.S_codec.run` and `s_warm_svhn_20261019.json`. Outputs and control logs are beneath
`_/data/s_codec/`; stop only the specific unit recorded in `<output_root>_control/launch.json`.
Completed artifacts require matching identity. Partial outputs fail clearly; use a fresh
named plan/output after investigating a failure.

CSV records and completion manifests follow the existing Protocol_test contract, so its
live plotter can read complete cases and explicitly labeled partial prefixes. Compare the
full trained-plus-nine-frozen window by averaging cumulative rates and raw WMAPE before
conversion to dB and `rd_metrics.rd_curve_gap`. Report full-SI rANS as primary and native
transport separately, per seed and pooled, including symmetric whole-client exclusions
and stage failures. Missing rate measurements stay `—`.

The earlier `baselines_svhn_20261019` output is preserved as a stopped **cold-fit diagnostic**,
not part of the corrected warm comparison. Its completed O seed 43 and partial seed 44 must
not be combined with the new warm runs. The original 31 O/global checkpoints are reused.

`plot.py` reads only complete cases, averages rounds 10–19 and clients per seed, and retains
the best two seeds per codec. Each pair of seed curves is compared over its shared distortion
range using `rd_curve_gap`, once with each curve as reference. The symmetric pair score for A
is `(gap(A, B) - gap(B, A)) / 2`, using rate-gap percentages. A seed's ranking score is its
mean pair score against the other seeds of that codec; lower is better. This swaps the
reference RD curve and uses piecewise-linear interpolation through all its stages.
It then averages those seeds' cumulative stage rates and raw WMAPE, converts WMAPE to dB,
and displays one solid average per codec, with its two selected seeds as faded dashed
curves in the same color. Everything stays in memory; it writes no figures or
intermediate tables. The default rate is oracle full-SI rANS; `--rate-field` also accepts oracle prior, joint
prior, or selected-transport stage rates. Pending seeds are explicitly excluded, so rerun after
they finish to rank the complete population.

The command displays round 10 (training) and rounds 11–19 (frozen) side by side, with a
shared distortion axis and separate rate axes. Both panels retain the same best two
seeds selected from the full ten-round window. Each panel averages its own rounds;
acquisition is charged fully in the training panel and is absent from the frozen panel.

The command also displays a second trained/frozen figure using `oracle_full_si_prior_rate`,
plus T's native `temporal_si_prior_rate` as a separate series. This view shows final-stage
points with the same selected seeds over washed rANS curves; use
`--rate-field oracle_full_si_prior_stage_rates` for the complete oracle prior curve.
Oracle prior and rANS totals include the same serialized acquisition packet charge at
stage zero. Native sample-prior records retain their analytical acquisition convention,
including 32 bits per raw sample for SOR. Older saved results retain their original fields;
the renamed schema and separate S oracle prior require fresh experiment outputs.

```bash
.venv/bin/python -m Experiments.S_codec.plot \
  _/data/s_codec/o_warm_svhn_20261019_r2 _/data/s_codec/t_warm_svhn_20261019
```

For notebooks, call `plot_round_split` for both panels, or `load_seed_curves`,
`best_two_curves`, and `plot_curves` for the combined window.

`plans/s_variants_replacement_warm_svhn_20261020.json` queues the two S methods: `S_quantized`
uses SR's LWZQ sample acquisition, while `S_sample_only` uses SOR's raw float32 sample
packet. Both use paid acquisition with sampled-coordinate replacement, a 3,600,000-coordinate
sample, 28-epoch sample fitting, three reported stages, and own-client warm parent.
At round 10, both transmit the acquisition packet once and new-model symbols only for
unsampled coordinates. The complete packet cost is included in the first rate increment,
normalized by full gradient size; all cumulative stage rates include it. Stage distortions
combine acquired values on sampled coordinates with new-model reconstructions elsewhere.
SOR's acquired values are exact raw floats; SR's are decoded quantized samples. Analytical
prior rates also exclude the sampled new-model symbols. Rounds 11–19 acquire no samples
and encode the full gradient normally. No plotting adjustment is needed.

The earlier `s_variants_warm_svhn_20261020` run was stopped before this correction. Its
outputs are preserved and must not be combined with the corrected replacement run.
The eight method/seed windows run one at a time alongside the final T baseline case:

```bash
.venv/bin/python -m Experiments.Protocol_test.detached_replay launch \
  Experiments/S_codec/plans/s_variants_replacement_warm_svhn_20261020.json \
  --worker-module Experiments.S_codec.run --plan-module Experiments.S_codec.config
```

## Encoder history comparison (November 5, 2026)

`plans/encoder_history_svhn_20261105.json` is one matched six-method RunPlan: O, O with
five encoder-history vectors, S, S with five encoder-history vectors, T, and T with five
encoder-history vectors. It uses seeds 43–46, measured clients 0–9, the October 19 O and T
setup roots, and `cuda:1` for fitting. Cases run serially in one detached supervisor job:

```bash
.venv/bin/python -m Experiments.Protocol_test.detached_replay launch \
  Experiments/S_codec/plans/encoder_history_svhn_20261105.json \
  --worker-module Experiments.S_codec.run --plan-module Experiments.S_codec.config
```

Each history-enabled case creates a temporary disk-backed float32 ring for only its ten measured
clients for O and S. It is seeded from each client's own raw trace updates at rounds 5–9 during the
existing bootstrap replay. Every method uses K=5 same-client, strictly prior vectors. O uses raw
history for encoder training and inference. S trains its encoder on reconstructed own-client
history already held at the server, then uses raw own-client history for inference. T uses
reconstructed own-client history for both training and inference. The reconstructed history is
selected from the decoder ledger through each codec's history access policy; no other client's
ledger rows are used. History features are local encoder inputs, not transmitted payloads or paid
sample features. After measured encoding, O and S replace the oldest raw-ring entry with the current
raw vector after mapped feature references are cleared. Warm-start projection keeps the parent's
scalar encoder column and initializes added history columns to zero.

S history inputs currently support `reencode_teacher` with MSE acquisition/fitting and no
refiner; unsupported combinations fail explicitly.

## Tailored width transfer comparison (November 10, 2026)

`plans/tailored_transfer_svhn_20261110.json` compares the normal 128-wide, four-layer warm
configuration with 256-wide O, S, and T fits, each with scalar and five-vector encoder-history
variants. It reuses the October 19 O and T setup checkpoints and the same trace device, then runs
seeds 43–46 and clients 0–9. Cases execute serially in seed-major order: all nine codec labels
for one seed finish before the next seed begins. The new 256-wide S fit acquires its sample with
the preceding deployed 128-wide model, then fits and deploys its own 256-wide model. This is the
full protocol transfer of the sandbox 32-to-64 width idea; the measured plan uses 128-to-256.

The tailored variants use 8,192 held-out RD samples every five epochs with rate weight 5.0;
S checkpoint selection evaluates only its three ordinary deployed planes. The held-out native
prior is a checkpoint-selection proxy, not the oracle transport rate. Quantizer and entropy
accounting retain their existing decoder-available side-information ledgers and prior conventions:
S's native prior remains sample-trained, while its full-SI rANS measurement uses the separate
oracle prior. There is no coarse rate proxy in the protocol totals. The earlier
`encoder_history_svhn_20261105` plan remains a separate six-method baseline archive. All three
S variants use the same fixed sample-coordinate seed (43) for every client and fit seed, so width
comparisons see the same coordinate grid. Fit seeds 43–46 still vary fitting randomness. The
fresh normal S case is a matched control within this plan, not a numerically matched replay of
older S outputs.

### Faster tailored transfer replay

`plans/tailored_transfer_fast_svhn_20261111.json` retains all nine configurations, four
codec seeds, ten measured clients, and one trained plus nine frozen rounds. It schedules
the history configurations first within each method. The independent normal O/T cases
may run as a pair; all other cases remain serial. Pair admission requires available host
RAM of twice the configured 12,500 MiB worker allowance plus 2,048 MiB headroom. Previous
normal O/T process-tree peaks were 11,827/10,524 MiB; history cases reached 14,824 MiB.
The trace remains on its original device and each case keeps its own decoder histories.

rANS now computes each exact masked-stage prior once per SI access and reuses those PMFs
for the actual full and cumulative-prefix encodings. The decoder still derives its own
priors from decoded prefixes. Future symbols must remain masked because deduplicated
prior evaluation groups by those symbols. Bootstrap and unmeasured frozen plain-O clients
only reconstruct their symbols and advance history; their unused rate/distortion reports
are omitted. Every measured client retains the complete original metrics and transport.

Focused CUDA1 benchmarks (1M coordinates) measured 3.740 to 2.314 seconds for three-plane
rANS encoding/rate accounting, with identical bytes, and 4.204 to 0.994 seconds for
four-plane frozen plain-O reconstruction, with identical reconstructed tensors. Two
concurrent rANS workers completed six encodes in 15.15 versus 23.69 seconds serially.
These component timings are not an end-to-end speed guarantee. Equivalence tests cover
masked deduplication, SI accesses, actual payload/stage rates, multi-client/multi-round
compressed histories, and unchanged fitting/RNG behavior.

The accelerated replay uses a fresh output and source identity. The preceding output
is preserved separately; its completed records are not relabeled or imported. Launch
through the usual detached supervisor with the live plotter enabled.
