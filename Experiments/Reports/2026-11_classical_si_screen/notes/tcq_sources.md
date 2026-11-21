# TCQ and trellis-WZ source adaptations

Two distinct model families are implemented in `../tcq_adapter.py`. Both use one training-only RMS scale and frozen analytic Gaussian Lloyd-Max levels, with blocks of 128 coordinates and known start state zero. The adapter never accepts per-example SI at its encoder. The caller may subtract an own-history predictor shared at both endpoints before invoking these models. Decoder-only all-client history must enter only the decoder or the separately labeled conditional transport estimator.

## Ordinary TCQ, complete path/member transport

Source: https://github.com/godsonj64/turbopress

Pinned commit: `e02f5ed6ad9c001d7069c732783058226aaf7ca2`

License: Apache-2.0, retained at `../vendor/tcq_turbopress/LICENSE`. Original `trellis.py`, `codebooks.py`, source README and trellis tests are retained unchanged. `numpy_trellis.py` directly ports their subset-cost calculation, convolutional trellis tables, Viterbi dynamic program/backtracking, sequential bitstream decoding and analytic Gaussian Lloyd iteration. Original Torch imports are not used by the runnable adapter. Original implicit caches, Gaussian synthetic reoptimization, per-row target-derived scales, and per-row scale refinement are omitted. The frozen single scale is fitted from training targets instead. NumPy cost arithmetic uses float64 and Gaussian initialization uses `statistics.NormalDist`; numerical tie behavior is left/first.

Public factory: `fit_models(x_train, si_train, *, seed, levels=(2,4,8,16))`. The SI and seed arguments are unused because the Gaussian design is deterministic and encoder-independent of SI. Models have names `tcq_turbopress_s64_r{1,2,3,4}`, alphabet `2**R`, and nominal rate R bits/coordinate. Symbol = `2*within_subset_member + path_bit`. Doubled-codebook indices have R+1 bits but are **not** the transmitted alphabet. `preceding_state(symbols)` supplies valid decoder-known trellis context for separate conditional entropy modeling.

The source's 64-state generator pair and shift convention are preserved. The 16-state source option was visibly weaker in a small Gaussian check; the 64-state option gave MSE about 0.0945 at two bits on 8192 fresh standard Gaussian values (unoptimized doubled Lloyd codebook). This is a source quantizer selection, not a claim of optimal TCQ or a paper reproduction.

This family is **not a Wyner-Ziv decoder**. Its native reconstruction ignores SI. Adding an ideal conditional rate estimate or oracle rANS transport is a separate stage, and must be labeled accordingly. A decoder trained to combine the recovered codeword and SI is likewise an extra adaptation.

## Source-adapted DISCUS CASE1, path-only coset binning

Source: https://github.com/ramonblancocaamano/DISTRIBUTED_SOURCE_CODING_USING_SYNDROMES

Pinned commit: `ab9a8b7d62ead0e97f9889aa3df7f4b0ff177d1b`

Author in source headers: Ramon Blanco Caamano. GitHub metadata contains no license and the repository includes no license file. Sources are retained for this local research experiment without asserting an open-source redistribution license. Only MATLAB/text source files were downloaded; figures, result matrices and PDFs were omitted.

Relevant unchanged files retained in `../vendor/tcq_discus/CODE/CASE1_EST_X_WHEN_Y_KNOWN_AT_RX/`:

- `tcq_encoder1.m`: four-state minimum-error fine-quantizer path; sends only its binary trellis path.
- `decoder_side_info.m`, `decisor.m`: walk received path; choose the fine level within the corresponding coset nearest decoder SI.
- `set_partitioning.m`: every fourth sorted codeword belongs to a coset.
- `lloyd_max_quantizer.m`: Gaussian Lloyd levels.
- `estimator_case1.m`, `main.m`: source simulation and post-estimator, retained but not invoked.

The port `fit_discus_models(...)` reuses the equivalent NumPy Viterbi dynamic program with the original CASE1 branch labels `[[0,2],[1,3],[2,0],[3,1]]`. Original repeated survivor-vector copying is replaced by backpointers. Gaussian codebooks use converged numerical Lloyd iteration instead of the MATLAB fixed 10000 iterations. The native decoder ports the original nearest-SI coset-member selection directly. The source's final estimator uses quantization variance measured from the current target and quantized target; this oracle variance is **not** used in the adapter.

Names: `discus_case1_pathonly_fine{4,8,16,32}` for requested `levels=(2,4,8,16)`. Each has a binary transported alphabet and nominal rate 1 bit/coordinate. Fine4 is a useful no-member-ambiguity control; fine8 corresponds to the source's example. Fine16/fine32 extend the same source algorithm's codebook-size parameter. The member label is deliberately omitted. Decoder SI resolves it with possible aliasing, so the recovered fine codeword need not equal the encoder's selected fine codeword. This is a trellis coset-binning Wyner-Ziv prototype with genuine decoder-only SI use. It is **not** the Yang et al. TCQ+LDPC construction and contains no LDPC or Slepian-Wolf coder. Any additional conditional compression of path bits is separate.

Octave is not installed (`command -v octave` returned no path), and the original MATLAB was not executed. The source also calls `qfunc`, ordinarily a MATLAB toolbox/Octave communications dependency. The NumPy port avoids this dependency.

## Validation and resource use

`tcq_smoke.py` checks all eight models on 4097 synthetic coordinates, complete TCQ symbol/codeword recovery, TCQ independence from supplied SI, and finite native decoder output. It exhaustively enumerates all 64 paths for length-six blocks at 4/8/16/64 states and verifies the Viterbi result reaches the minimum path cost. An independent switch-table implementation checks the original MATLAB CASE1 decoder branch mapping against the NumPy decoder. This does not assert byte-for-byte MATLAB numerical equivalence or execute upstream Torch tests.

The smoke run via direct module import completed in about 0.24 seconds at 35.1 MiB peak RSS with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`. No GPU, package installation, real trace, long experiment, or production code was touched. `tcq_smoke.json` records the synthetic results. The total vendor download is well under 1 MB.

Other candidates considered: https://github.com/BLYY123/Trellis-Coded-Quantization-Implementation (Python notebook, no license; not downloaded); https://github.com/Cornell-RelaxML/qtip (GPL-3.0, LLM-specific bitshift TCQ, not selected). The primary TCQ+LDPC reference is https://ieeexplore.ieee.org/document/4784347/; its abstract explicitly distinguishes quantization, Slepian-Wolf recovery and final estimation. No runnable code for that exact construction was found in the narrow search.
