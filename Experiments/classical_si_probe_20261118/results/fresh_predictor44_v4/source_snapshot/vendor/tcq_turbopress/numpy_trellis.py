"""NumPy port of turbopress trellis.py/codebooks.py (Apache-2.0).

Derived from godsonj64/turbopress e02f5ed6ad9c001d7069c732783058226aaf7ca2.
Changes: NumPy CPU arrays, no implicit caches, Gaussian Lloyd codebook only.
Original sources and license are retained in this directory.
"""

from __future__ import annotations

from math import erf, exp, inf, pi, sqrt
from statistics import NormalDist

import numpy as np
from numpy.typing import NDArray


class Trellis:
    """Convolutional trellis tables shared by the TCQ encoder and decoder."""

    n_states: int
    subset_table: NDArray[np.int64]
    prev0: NDArray[np.int64]
    prev1: NDArray[np.int64]
    sub0: NDArray[np.int64]
    sub1: NDArray[np.int64]

    def __init__(self, n_states: int) -> None:
        generators = {4: (0o5, 0o7), 8: (0o15, 0o17), 16: (0o23, 0o35), 64: (0o133, 0o171)}
        assert n_states in generators, f"TCQ n_states must be one of {tuple(generators)}"
        self.n_states = n_states
        m = n_states.bit_length() - 1
        g0, g1 = generators[n_states]
        self.subset_table = np.array([
            [((((b << m) | s) & g1).bit_count() & 1) << 1 | ((((b << m) | s) & g0).bit_count() & 1) for b in (0, 1)]
            for s in range(n_states)
        ], dtype=np.int64)
        ns = np.arange(n_states)
        self.prev0 = ns >> 1
        self.prev1 = (ns >> 1) | (n_states >> 1)
        self.sub0 = self.subset_table[self.prev0, ns & 1]
        self.sub1 = self.subset_table[self.prev1, ns & 1]


def gaussian_codebook(bits: int, max_iters: int = 20000, tol: float = 1e-10) -> NDArray[np.float64]:
    """Return analytic Gaussian Lloyd-Max levels without fitting target samples."""
    assert 1 <= bits <= 6, "TCQ Gaussian codebook bits must lie in [1, 6]"
    levels = np.array([NormalDist().inv_cdf((i + 0.5) / (1 << bits)) for i in range(1 << bits)])
    for _ in range(max_iters):
        thresholds = np.r_[-inf, (levels[:-1] + levels[1:]) / 2, inf]
        cdf = np.array([0.5 * (1 + erf(t / sqrt(2))) for t in thresholds])
        pdf = np.array([exp(-0.5 * t * t) / sqrt(2 * pi) for t in thresholds])
        updated = (pdf[:-1] - pdf[1:]) / np.diff(cdf)
        moved = np.max(np.abs(updated - levels))
        levels = updated
        if moved < tol:
            return levels
    raise RuntimeError(f"TCQ Gaussian codebook did not converge for bits={bits}")


def viterbi(z: NDArray[np.float64], codebook: NDArray[np.float64], trellis: Trellis) -> tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8]]:
    """Find a minimum squared-error trellis path for each row, starting at zero."""
    n, d = z.shape
    members = np.empty((n, d, 4), dtype=np.int64)
    costs = np.empty((n, d, 4), dtype=np.float64)
    for j in range(4):
        sub_cb = codebook[j::4]
        member = np.searchsorted((sub_cb[:-1] + sub_cb[1:]) / 2, z, side="left")
        members[:, :, j] = member
        costs[:, :, j] = (z - sub_cb[member]) ** 2
    alpha = np.full((n, trellis.n_states), np.inf)
    alpha[:, 0] = 0
    bp = np.empty((n, d, trellis.n_states), dtype=np.bool_)
    for t in range(d):
        cand0 = alpha[:, trellis.prev0] + costs[:, t, trellis.sub0]
        cand1 = alpha[:, trellis.prev1] + costs[:, t, trellis.sub1]
        bp[:, t, :] = cand1 < cand0
        alpha = np.minimum(cand0, cand1)
    level_codes = np.empty((n, d), dtype=np.uint8)
    path_bits = np.empty((n, d), dtype=np.uint8)
    member_codes = np.empty((n, d), dtype=np.uint8)
    rows = np.arange(n)
    state = alpha.argmin(axis=1)
    for t in range(d - 1, -1, -1):
        take1 = bp[rows, t, state]
        subset = np.where(take1, trellis.sub1[state], trellis.sub0[state])
        member = members[rows, t, subset]
        path_bits[:, t] = state & 1
        member_codes[:, t] = member
        level_codes[:, t] = 4 * member + subset
        state = np.where(take1, trellis.prev1[state], trellis.prev0[state])
    return level_codes, path_bits, member_codes


def decode_levels(path_bits: NDArray[np.uint8], member_codes: NDArray[np.uint8], trellis: Trellis) -> NDArray[np.uint8]:
    """Recover doubled-codebook indices from the R-bit symbols and known trellis."""
    n, d = path_bits.shape
    level_codes = np.empty((n, d), dtype=np.uint8)
    state = np.zeros(n, dtype=np.int64)
    for t in range(d):
        b = path_bits[:, t].astype(np.int64)
        subset = trellis.subset_table[state, b]
        level_codes[:, t] = 4 * member_codes[:, t] + subset
        state = ((state << 1) | b) & (trellis.n_states - 1)
    return level_codes
