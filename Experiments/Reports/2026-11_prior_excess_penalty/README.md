# 2026-11 — Prior excess-rate penalty

> Archive note: this dated report preserves its original context. Source, commands and raw-output references use the historical layout; see [retention and recovery](../RETENTION.md).

**Question:** frozen-round blow-ups happen when a confidently wrong prior charges an element far more
than its raw symbol rate `log2 K`; for 2 bins this is above 1 bit (26.6 bits per element, worst case
observed). Does a loss term that penalises each symbol's code length above `log2 K` remove them
without costing RD?

**Outcome:** the squared form, ramped in over the first half of training, is now the default for all
quantizer training: `WZcfgQuant.prior_excess_weight=0.2`, `prior_excess_ramp=0.5`
(`FL_code/cancer_protocol/prior_code.py::excess_rate_penalty`). It is RD-neutral on real SVHN. No run
in this study had blow-ups, so its protection is shown on the synthetic shift test only.

## Penalty

With `e = max(0, -log2 p(symbol) - log2 K)` excess bits, the term is added to the per-element rate in
both the quantizer loss (`log q/p`) and the prior fine-tuning loss (`-log p`):

- **exp (first try, removed):** `w (2^e - 1) = w (1/(Kp) - 1)`, applied from epoch 0.
- **square + ramp (kept):** `w · ramp · e²`, `ramp = min(1, progress / 0.5)`.

Calibration on the round-5 setup O models (`outputs/calibration_round5.json`, `code/calibrate.py`): the
usual trained rate term is ≈0.267 bits ≈ 0.185 nats per element per stage. One element at the raw rate
already costs 375% of that, and the exponential term averaged over even 10 M elements stays huge at a
26.6-bit blow-up, which is why the gentler squared form was tried (`outputs/plots.html`).

## Real SVHN (S_codec)

History-default setup, O token `OR|bins_per_plane=2|num_planes=3|rans_lanes=2048|warm_training`,
clients 0–9, seeds 43/44, **shortened window**: trained round 10 + frozen rounds 11–13 (not the usual
nine frozen rounds). Baseline w0 is `os_history_default_svhn_20261114/cases/O`. Frozen rounds reuse
trained weights; nothing was refit. Full-SI rANS equal-distortion rate change, pooled, negative favours
the row (full tables, per seed and per split: `outputs/svhn_compare.txt`):

| window r10–13 | w0 | exp0.05 | exp0.2 | sq0.05 | sq0.2 |
|---|---:|---:|---:|---:|---:|
| **w0** | — | −5.16 | −9.77 | +0.62 | −0.33 |
| **exp0.05** | +5.44 | — | −4.82 | +6.28 | +5.33 |
| **exp0.2** | +10.83 | +5.06 | — | +11.64 | +10.60 |
| **sq0.05** | −0.62 | −5.91 | −10.43 | — | −0.98 |
| **sq0.2** | +0.33 | −5.06 | −9.59 | +0.99 | — |

Pooled stage RD, bits/float cumulative:

| method | quantizer prior | full-SI prior | full-SI rANS | WMAPE dB |
|---|---|---|---|---|
| w0 | 0.476/0.683/0.935 | 0.370/0.542/0.770 | 0.375/0.548/0.777 | −3.36/−5.69/−8.62 |
| exp0.05 | 0.444/0.622/0.845 | 0.366/0.530/0.760 | 0.371/0.536/0.766 | −3.13/−5.29/−7.68 |
| exp0.2 | 0.559/0.741/0.971 | 0.386/0.574/0.801 | 0.391/0.579/0.806 | −3.20/−5.32/−7.96 |
| sq0.05 | 0.495/0.671/0.925 | 0.361/0.527/0.771 | 0.367/0.533/0.777 | −3.29/−5.57/−8.61 |
| sq0.2 | 0.374/0.549/0.780 | 0.359/0.535/0.762 | 0.364/0.541/0.768 | −3.28/−5.60/−8.37 |

1. **exp is worse** (+5–11%): it pushes the quantizer about 1 dB coarser at stage 3.
2. **square + ramp is neutral** at both weights (±1%, within the seed spread: sq0.2 vs w0 is +0.2 /
   +0.4% for seeds 43/44) and stays on the w0 curve.
3. **sq0.2 closes the quantizer-prior gap**: its own rate estimate at stage 3 is 0.780 vs full-SI
   prior 0.762, against 0.935 vs 0.770 for w0. That is why 0.2, not 0.05, became the default.
4. **No stage above 1 bit and no symbol errors** in any of the 5 methods × 2 seeds.

## Synthetic Brent check

`brent_quantizer_check_paper` with the frozen round given weaker SI (shift), 2 trials, 2 and 4 bins.
Rate change vs w0 (`outputs/brent_shift_compare.txt`; nominal SI: `outputs/brent_nominal_compare.txt`):

| run | 2b/4b trained quantizer | trained fine-tuned | frozen quantizer | frozen fine-tuned |
|---|---|---|---|---|
| sq0.05 | +2.4 / −1.7 | +3.6 / −0.4 | −1.8 / −11.1 | +8.6 / −3.1 |
| sq0.2 | −0.3 / −1.1 | +3.9 / +0.9 | −16.1 / −12.6 | −12.6 / −7.6 |

w0 had one blow-up (2b, trial 1, frozen stage 3, 1.019 bits); no penalised run had one. Two trials
are noisy.

## Contents

- `code/`: `calibrate.py`, `compare_s_codec.py`, `compare_brent.py` (ran as `Experiments.Prior_excess.*`),
  the three S_codec plans, and `harness_changes.patch`, which is the uncommitted experiment-side change
  they ran with: S_codec `window_rounds` and 1–4 seeds, and Brent check excess/frozen-noise flags.
  The plans use the removed `prior_excess_form` option; to rerun them, restore it from the exp
  formula above.
- `outputs/`: comparison printouts, calibration summary, RD/loss plots (`plots.html`), and
  `records_sample_seed43_clients01.csv` (rounds 10–13, clients 0–1, seed 43, all 5 methods).
- Full outputs (not committed): `_/data/s_codec/o_prior_excess_svhn_20261115/`,
  `_/data/s_codec/o_prior_excess_sq_w{0.05,0.2}_svhn_20261118/`, `_/data/prior_excess/`.

**Open:** the default has not been tested on a window that actually blows up. The client-encoder-
history study (`../2026-11_client_encoder_history`) had them in frozen rounds 11–19. Rerunning its
full 9-frozen-round window would test whether the penalty removes them.
