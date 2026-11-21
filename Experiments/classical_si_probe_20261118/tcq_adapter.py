"""Internet TCQ and DISCUS adapters with distinct transport and SI semantics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .vendor.tcq_turbopress.numpy_trellis import Trellis, decode_levels, gaussian_codebook, viterbi


@dataclass
class TCQModel:
    """Frozen Gaussian TCQ codebook fitted once, consumed by NumPy probe runners.

    Complete symbols carry path and member, so reconstruction ignores decoder SI.
    DISCUS models instead carry only path bits and select the member using SI.
    """

    name: str
    alphabet_size: int
    nominal_rate: float
    codebook: NDArray[np.float64]
    trellis: Trellis
    path_only: bool = False
    block_size: int = 128

    def encode(self, x: NDArray[np.float64]) -> NDArray[np.int64]:
        """Encode target only; decoder-only SI is absent from this interface."""
        x = np.asarray(x, dtype=np.float64)
        assert x.ndim == 1 and x.size > 0, "TCQ encode expects a nonempty 1D vector"
        symbols = np.empty(x.size, dtype=np.int64)
        # Cap backpointer memory independently of the number of target coordinates.
        for start in range(0, x.size, self.block_size * 128):
            stop = min(start + self.block_size * 128, x.size)
            complete_stop = stop - (stop - start) % self.block_size
            if complete_stop > start:
                _, path, member = viterbi(x[start:complete_stop].reshape(-1, self.block_size), self.codebook, self.trellis)
                symbols[start:complete_stop] = (path if self.path_only else 2 * member + path).reshape(-1)
            if complete_stop < stop:
                _, path, member = viterbi(x[complete_stop:stop][None, :], self.codebook, self.trellis)
                symbols[complete_stop:stop] = (path if self.path_only else 2 * member + path).reshape(-1)
        return symbols

    def preceding_state(self, symbols: NDArray[np.int64]) -> NDArray[np.int64]:
        """Return state known from preceding received path bits within each block."""
        symbols = np.asarray(symbols, dtype=np.int64)
        states = np.zeros(symbols.size, dtype=np.int64)
        for start in range(0, symbols.size, self.block_size):
            stop = min(start + self.block_size, symbols.size)
            for t in range(start + 1, stop):
                states[t] = ((states[t - 1] << 1) | (symbols[t - 1] & 1)) & (self.trellis.n_states - 1)
        return states

    def decode(self, symbols: NDArray[np.int64], si: NDArray[np.float64]) -> NDArray[np.float64]:
        """Decode complete TCQ exactly, or DISCUS members by nearest decoder SI."""
        symbols = np.asarray(symbols, dtype=np.int64)
        assert symbols.ndim == 1 and np.all((0 <= symbols) & (symbols < self.alphabet_size)), f"{self.name}: invalid symbols"
        if self.path_only:
            si = np.asarray(si, dtype=np.float64)
            assert si.shape == symbols.shape, f"{self.name}: decoder SI shape mismatch"
            subsets = self.trellis.subset_table[self.preceding_state(symbols), symbols]
            recon = np.empty(symbols.size, dtype=np.float64)
            for subset in range(4):
                positions = np.flatnonzero(subsets == subset)
                members = self.codebook[subset::4]
                chosen = np.searchsorted((members[:-1] + members[1:]) / 2, si[positions], side="left")
                recon[positions] = members[chosen]
            return recon
        levels = np.empty(symbols.size, dtype=np.uint8)
        for start in range(0, symbols.size, self.block_size * 128):
            stop = min(start + self.block_size * 128, symbols.size)
            complete_stop = stop - (stop - start) % self.block_size
            if complete_stop > start:
                row = symbols[start:complete_stop].reshape(-1, self.block_size)
                levels[start:complete_stop] = decode_levels((row & 1).astype(np.uint8), (row >> 1).astype(np.uint8), self.trellis).reshape(-1)
            if complete_stop < stop:
                row = symbols[complete_stop:stop][None, :]
                levels[complete_stop:stop] = decode_levels((row & 1).astype(np.uint8), (row >> 1).astype(np.uint8), self.trellis).reshape(-1)
        return self.codebook[levels]


def fit_models(x_train: NDArray[np.float64], si_train: NDArray[np.float64], *, seed: int, levels: tuple[int, ...] = (2, 4, 8, 16)) -> list[TCQModel]:
    """Fit frozen native TCQ scales; SI is reserved for downstream conditional coding."""
    x_train = np.asarray(x_train, dtype=np.float64)
    assert x_train.ndim == 1 and x_train.size > 0, "TCQ training expects a nonempty 1D vector"
    scale = float(np.sqrt(np.mean(x_train ** 2)))
    models: list[TCQModel] = []
    for alphabet_size in levels:
        bits = alphabet_size.bit_length() - 1
        assert alphabet_size == 1 << bits and 1 <= bits <= 5, "TCQ alphabets must be powers of two between 2 and 32"
        models.append(TCQModel(f"tcq_turbopress_s64_r{bits}", alphabet_size, float(bits), scale * gaussian_codebook(bits + 1), Trellis(64)))
    return models


def fit_discus_models(x_train: NDArray[np.float64], si_train: NDArray[np.float64], *, seed: int, levels: tuple[int, ...] = (2, 4, 8, 16)) -> list[TCQModel]:
    """Port DISCUS CASE1 path-only binning with a decoder-only nearest-SI member search.

    Fine codebook sizes are twice the requested levels; every transmitted alphabet
    remains binary. No target-dependent oracle variance estimator is applied.
    """
    x_train = np.asarray(x_train, dtype=np.float64)
    assert x_train.ndim == 1 and x_train.size > 0, "DISCUS training expects a nonempty 1D vector"
    scale = float(np.sqrt(np.mean(x_train ** 2)))
    models: list[TCQModel] = []
    for requested_levels in levels:
        fine_bits = requested_levels.bit_length()
        assert requested_levels == 1 << (fine_bits - 1) and 2 <= fine_bits <= 6, "DISCUS requested levels must be powers of two between 2 and 32"
        trellis = Trellis(4)
        # Directly preserves CASE1 decoder_side_info.m's four-state transition labels.
        trellis.subset_table = np.array([[0, 2], [1, 3], [2, 0], [3, 1]], dtype=np.int64)
        ns = np.arange(4)
        trellis.sub0 = trellis.subset_table[trellis.prev0, ns & 1]
        trellis.sub1 = trellis.subset_table[trellis.prev1, ns & 1]
        models.append(TCQModel(f"discus_case1_pathonly_fine{1 << fine_bits}", 2, 1.0, scale * gaussian_codebook(fine_bits), trellis, path_only=True))
    return models
