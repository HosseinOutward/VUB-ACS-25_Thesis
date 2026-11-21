# Generalized Lloyd source search (2026-11-18)

Final-screen update: the implementation discussion below describes the initial scalar-SI prototype. The final locked run uses up to 64 source cells and a 4×4 mean/log-scale SI histogram (at most 16 cells), distinct-support quantiles for sparse-source initialization, and out-of-fold training SI from the runner. Final findings are in `../FINDINGS.md`; source snapshots preserve every version.

## Downloaded code

Spencer Kent's [`generalized-lloyd-quantization`](https://github.com/spencerkent/generalized-lloyd-quantization), commit `6d27b1b1a16a128104f224b06ee8361f6ed600d9`, provides executable NumPy/SciPy entropy-constrained vector quantization (ECVQ). The exact upstream source, README, and BSD-3-Clause license are retained in `vendor/lloyd_spencerkent/`; that directory's `provenance.json` records source URLs, byte counts, and SHA-256 hashes. No package installation is needed.

**The downloaded ECVQ implementation has no decoder side information. It must not be described as downloaded Wyner-Ziv quantization code.** Its objective uses marginal symbol entropy and fixed centroids.

## Search result and limits

Web searches covered combinations of Wyner-Ziv, Lloyd, generalized Lloyd, ECVQ, decoder side information, Python, MATLAB, GitHub, source code, software, and download. GitHub repository API searches covered `Wyner-Ziv quantizer`, `wyner ziv lloyd`, `decoder side information quantization`, and broader Wyner-Ziv queries (further API searches encountered rate limiting). No runnable classical decoder-SI Lloyd source was located through these searches. This is a search outcome, not a claim that none exists.

The identified Wyner-Ziv software alternatives were neural code ([Özyılkan/Ballé/Erkip JSAIT 2024](https://github.com/ezgimez/neural-distributed-compressor-JSAIT2024)), a generic modular [Kaira WynerZivModel](https://kaira.readthedocs.io/en/latest/_modules/kaira/models/wyner_ziv.html) that does not provide classical WZ Lloyd training, binary rate-distortion numerical reproduction, and video/lattice/TCQ implementations. These do not supply the requested classical SI-aware Lloyd optimizer.

## Primary algorithm references

- Rebollo-Monedero, Zhang, Girod, [Design of Optimal Quantizers for Distributed Source Coding, DCC 2003](https://web.stanford.edu/~bgirod/pdfs/RebolloDCC03.pdf), DOI `10.1109/DCC.2003.1193992`: Section 3, equations (3), (5), and (6), and alternating algorithm on pp. 5–6. Optimize `D + beta H(Q|Y)` by alternating encoder assignments averaged over `P(Y|X)`, decoder conditional means `E[X|Q,Y]`, and `P(Q|Y)`. The encoder uses source samples and learned joint statistics, never the realized decoder SI. The paper explicitly discusses estimating conditional expectations from training samples. Disconnected encoder cells are permitted.
- Tu, Li, Blum, [On Scalar Quantizer Design with Decoder Side Information, CISS 2006](https://www.cse.lehigh.edu/~jingli/pub/paper/CISS2006_WZQuantizer.pdf), DOI `10.1109/CISS.2006.286467`: interval-restricted Gaussian model, analytic conditional-MMSE reconstruction and sequential boundary optimization. This is a different, narrower algorithm than a finite-alphabet histogram GLA.

Any SI extension written for this probe is an **experimental paper-based adaptation using downloaded ECVQ for initialization**, not an upstream WZ implementation or a faithful reproduction of the continuous-source numerical experiments. Conditional entropy/cross-entropy is an ideal transport estimate; no Slepian-Wolf or rANS implementation is provided by this adapter.

## Implemented probe adapter

`lloyd_adapter.fit_models(x_train, si_train, seed=...)` produces models with frozen `encode(x)` / `decode(symbols, si)` tables. Upstream `compute_quantization` runs with `lagrange_mult=0` to obtain ordinary source-distortion Lloyd centroids, and upstream `quantize` maps source-cell means to the initial assignments. The upstream entropy-constrained assignment machinery is therefore executed at its zero-rate-penalty setting. All SI-aware optimization is newly written in `lloyd_adapter.py`.

The new optimizer minimizes normalized MSE plus `beta * H(Q|B(Y))`, with `beta` in `(0, .01, .1, 1)`, up to 64 source cells and 32 SI cells. Here `B(Y)` is a frozen empirical quantile discretization of the scalar SI predictor supplied by the runner. The histogram retains empirical source first and second moments within each `(source cell, SI cell)` pair, rather than replacing source samples by cell centers when evaluating distortion. Its conditional means, conditional symbol probabilities, and source-only assignment updates follow DCC 2003 Section 3. A total of one pseudo-observation with independent source/SI cell masses regularizes unseen pairs; its source moments use the source-cell mean. Empty labels have zero conditional mass and are removed from the returned model. Every candidate's training objective is checked to be non-increasing.

Three starts are compared per level and beta: downloaded Lloyd assignments and two cyclic assignments with two/four repetitions across the source cells. The latter allow disconnected cells; they are initializations, not a nested-lattice construction. Runs stop when assignments stabilize, the objective improvement is negligible, or 25 updates are reached. The supplied seed permutes cyclic labels deterministically. A common training-source mean and standard deviation normalize both source and SI. Grid cuts, tables, and scale stay fixed during evaluation. Values beyond the training range saturate to the outer source/SI cells; no magnitude escape code is provided.

This setup constrains the encoder to a piecewise-constant 64-cell map and the decoder to a 32-cell SI table. The conditional prior used for GLA training is not the runner's separately calibrated full-SI entropy prior. Training uses joint statistics from paired samples; online `encode(x)` has no SI argument and never observes per-coordinate decoder SI. `nominal_rate` reports `log2(active alphabet size)` as an ideal fixed-length rate; a non-power-of-two active alphabet would require ceiling this for independent fixed-width symbols. It is not an actual entropy-coded or Slepian-Wolf transport measurement.

## Tiny smoke result

`notes/lloyd_smoke.json` records a synthetic Gaussian-only smoke: 4,096 train / 2,048 test samples, seed 54, `Y=X+N(0,.35²)`. All 16 models produced finite reconstruction, valid integer symbols, and non-increasing training objectives. Repeated source quantiles (75% zeros), constant SI, and extreme tail inputs were also exercised. One thread, 1.54 seconds elapsed, peak RSS 68,148 KiB. Example: two symbols and beta zero gave held-out MSE 0.0788053 with aligned SI; shuffled SI gave 1.71654. These numbers check operation and SI dependence only; they are not gradient RD research results.
