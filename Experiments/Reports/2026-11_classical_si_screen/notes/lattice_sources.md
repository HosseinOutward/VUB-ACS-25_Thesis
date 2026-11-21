# Scalar nested-lattice modulo quantizer

The implemented named baseline is the scalar **Modulo Quantizer (MQ)** in Algorithms 2 and 3 of Mayekar, Suresh, and Tyagi, [Wyner-Ziv Estimators: Efficient Distributed Mean Estimation with Side-Information, AISTATS 2021](https://proceedings.mlr.press/v130/mayekar21a.html). The downloaded code is an independent implementation at [basturkme/federated_learning](https://github.com/basturkme/federated_learning), commit `0cdbc6dfa46b56c114ff33646bc271563b51ba3a`; it is not represented as the paper authors' official code.

## Download and adaptation

`vendor/lattice_mq/quantizers.py.txt` and `README.md` preserve the downloaded bytes. `notes/lattice_provenance.json` records exact raw URLs, commit, SHA-256 digests, sizes, retrieval date, license status, and modifications. Total downloaded code/README: 12,321 bytes. The source commit has no LICENSE file or license metadata; no open-source license is inferred, and this research download is not presented as a redistributable production dependency.

The upstream file contains literal `[cite_start]` annotations in notebook demonstration statements, so it cannot be imported as a whole. `vendor/lattice_mq/scalar_functions.py` preserves the original two MQ functions and only their `math`/`random` imports, omitting the invalid demonstration suffix and unused NumPy/SciPy/matplotlib imports. `lattice_adapter.py` vectorizes those two equations, uses an explicit NumPy random generator, and adds training-only parameter search and the shared runner interface. The extracted upstream functions are actually executed in the smoke verification, and paired uniform draws give exact matching symbols, fine points, and reconstructions.

Search covered general web/GitHub terms `Wyner Ziv`, `modulo quantizer`, `Wyner Ziv estimators`, `nested lattice quantization`, GitHub repository search, the author's publication list, PMLR paper/supplement, and multiple discovered nested-lattice repositories. No official author MQ repository or ready multidimensional WZ nested-lattice implementation was identified. `orimeirgit/NestedLatticeLut` is nested-lattice matrix storage/inner products, not a decoder-SI WZ implementation. `langnatalie/Data-Driven-Lattices-for-Vector-Quantization` is learned vector quantization rather than this classical decoder-SI quantizer. The selected small independent MQ source directly implements the required encoder/decoder.

## Equations and information boundary

For shared fine spacing `epsilon > 0` and integer `k = 2**bits`, the fine lattice is `epsilon * Z`, and the coarse lattice is `k * epsilon * Z`. The encoder samples integer `z` by unbiased stochastic rounding of `x / epsilon` and transmits `w = z mod k`. The decoder returns

```
x_hat = epsilon * (w + k * round((prediction / epsilon - w) / k))
```

The current encoder sees only `x`, frozen shared parameters, and its seeded randomness. Decoder-only `prediction` enters only `decode`. The local fine point `epsilon*z` is exposed solely for offline alias diagnostics and is never a transmitted symbol. Changing decoder SI does not change an encoded message. If the runner subtracts an encoder-available own-history mean from both `x` and `prediction`, it must add that mean to reconstruction before measuring distortion. MQ otherwise operates directly at the supplied scale, with no source variance normalization or source clipping.

The scalar sufficient no-alias condition from the paper is `k*epsilon >= 2*(epsilon+Delta_prime)` when `abs(x-prediction) <= Delta_prime`. Our empirical spacing fit does **not** assert such a bound for gradients; actual alias fractions must be reported. In particular `k=2` is an operational one-bit scalar baseline without that sufficient guarantee. Overload/alias errors are retained in original-scale distortion.

`fit_models(x_train, si_train, seed=..., levels=...)` chooses one spacing per alphabet from 12 coarse-period factors `(1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24)` times the training residual RMS, minimizing training MSE. Candidates use paired seeded rounding draws. Frozen models never refit on evaluation samples. Training-time design may use training pairs; it is not sample-wise encoder access to evaluation SI. The model RNG restarts from its stored seed for reproducibility. The parent runner fits its source predictor separately and supplies its scalar conditional-mean prediction as `si`.

This is scalar nested-lattice binning, not the paper's rotated/subsampled vector estimator, an asymptotically good lattice, or the 2025 probabilistically shaped method. It has no entropy coder. `nominal_rate = log2(k)` is the exact fixed-length symbol payload rate; measured conditional priors/rANS are separate parent-runner quantities. Parameter distribution/model fitting costs are outside this small quantizer probe and are not claimed as included payload.

## Verification

`notes/lattice_smoke.json` records the 512-training/256-held-out synthetic smoke only; those numbers are not the gradient experiment or claimed literature results. Checks cover exact downloaded scalar/vectorized equivalence, no-alias recovery when SI is sufficiently close, changing SI at the decoder without changing messages, seeded reproducibility, the common model interface, and symbol alphabet bounds. The smoke ran with one BLAS/OpenMP thread, without GPU or shared-environment changes.
