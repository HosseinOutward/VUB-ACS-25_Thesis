"""Tiny CPU checks of trellis optimality, bit recovery, and MATLAB CASE1 mapping."""

from __future__ import annotations

from itertools import product
import json
from pathlib import Path
import resource
import time

import numpy as np

from Experiments.classical_si_probe_20261118.tcq_adapter import fit_discus_models, fit_models
from Experiments.classical_si_probe_20261118.vendor.tcq_turbopress.numpy_trellis import Trellis, decode_levels, gaussian_codebook, viterbi


def main() -> None:
    """Run bounded checks and record diagnostics beside this source file."""
    started = time.perf_counter()
    rng = np.random.default_rng(44)
    x = rng.normal(size=4097)
    si = x + 0.1 * rng.normal(size=x.size)
    results: list[dict[str, str | float]] = []
    for fit in (fit_models, fit_discus_models):
        for model in fit(x[:2048], si[:2048], seed=1):
            symbols = model.encode(x)
            recon = model.decode(symbols, si)
            assert np.all((symbols >= 0) & (symbols < model.alphabet_size))
            assert np.isfinite(recon).all()
            if not model.path_only:
                assert np.array_equal(recon, model.decode(symbols, np.full_like(si, np.nan)))
            results.append({"name": model.name, "mse": float(np.mean((x - recon) ** 2)), "nominal_rate": model.nominal_rate})

    # Enumerate all 64 possible path sequences independently of Viterbi.
    codebook = gaussian_codebook(3)
    z = rng.normal(size=(1, 6))
    for states in (4, 8, 16, 64):
        trellis = Trellis(states)
        levels, path, members = viterbi(z, codebook, trellis)
        assert np.array_equal(levels, decode_levels(path, members, trellis))
        optimum = np.inf
        for bits in product((0, 1), repeat=z.size):
            state, cost = 0, 0.0
            for t, bit in enumerate(bits):
                candidates = codebook[trellis.subset_table[state, bit]::4]
                cost += float(np.min((z[0, t] - candidates) ** 2))
                state = ((state << 1) | bit) & (states - 1)
            optimum = min(optimum, cost)
        assert np.isclose(np.sum((z - codebook[levels]) ** 2), optimum)

    model = fit_discus_models(x, si, seed=1, levels=(4,))[0]
    symbols = model.encode(x[:11])
    reconstruction = model.decode(symbols, si[:11])
    # Independently express CASE1 decoder_side_info.m's switch branches.
    branch_table = (((0, 0), (2, 1)), ((1, 2), (3, 3)), ((2, 0), (0, 1)), ((3, 2), (1, 3)))
    state = 0
    reference = []
    for bit, side in zip(symbols, si[:11], strict=True):
        subset, state = branch_table[state][bit]
        candidates = model.codebook[subset::4]
        reference.append(candidates[np.argmin(np.abs(side - candidates))])
    assert np.array_equal(reconstruction, np.asarray(reference))

    payload = {"results": results, "exhaustive_viterbi_paths": "passed for states4/8/16/64, length6", "matlab_decoder_manual_switch_equivalence": "passed", "executed_upstream_matlab": False, "seconds": time.perf_counter() - started, "maxrss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    Path(__file__).with_suffix('.json').write_text(json.dumps(payload, indent=2) + '\n')
    print(json.dumps(payload, indent=2))


if __name__ == '__main__':
    main()
