"""Paper-based empirical WZ GLA, initialized by downloaded BSD ECVQ code.

Only the initializer is downloaded software. The SI-dependent alternating updates
below implement a finite-histogram adaptation of Rebollo-Monedero et al., DCC 2003,
Section 3. See notes/lloyd_sources.md for provenance and approximation limits.
"""

from __future__ import annotations

import contextlib
import io
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .vendor.lloyd_spencerkent.generalized_lloyd_quantization import optimal_generalized_lloyd_LBG as upstream


@dataclass(frozen=True)
class LloydWZModel:
    """Frozen encoder and decoder tables fitted on paired training samples for the probe runner."""

    name: str
    alphabet_size: int
    nominal_rate: float
    requested_levels: int
    beta: float
    source_cuts: NDArray[np.float64]
    source_symbols: NDArray[np.int64]
    si_cuts: tuple[NDArray[np.float64], ...]
    reconstruction: NDArray[np.float64]
    offset: float
    scale: float
    training_objectives: tuple[float, ...]
    initialization: str

    def encode(self, x: NDArray[np.floating]) -> NDArray[np.int64]:
        """Map source values to symbols using frozen source cells, without realized decoder SI."""
        return self.source_symbols[np.searchsorted(self.source_cuts, (np.asarray(x) - self.offset) / self.scale)]

    def decode(self, symbols: NDArray[np.integer], si: NDArray[np.floating]) -> NDArray[np.float64]:
        """Use the received symbols and decoder SI cell to reconstruct in source units."""
        bins = _context_bins((np.asarray(si) - self.offset) / self.scale, self.si_cuts)
        return self.reconstruction[np.asarray(symbols), bins] * self.scale + self.offset


@dataclass(frozen=True)
class PlainLloydModel:
    """Scalar ECVQ model fitted by the vendored solver and consumed by the probe runner."""

    name: str
    alphabet_size: int
    nominal_rate: float
    centres: NDArray[np.float64]

    def encode(self, x: NDArray[np.floating]) -> NDArray[np.int64]:
        """Assign each scalar to its nearest frozen reconstruction centre."""
        values = np.asarray(x, dtype=np.float64)
        return np.square(values[:, None] - self.centres[None, :]).argmin(axis=1).astype(np.int64)

    def decode(self, symbols: NDArray[np.integer], si: NDArray[np.floating]) -> NDArray[np.float64]:
        """Reconstruct symbols from the frozen centres; ordinary Lloyd ignores decoder SI."""
        del si
        return self.centres[np.asarray(symbols, dtype=np.int64)]


def fit_plain_models(
    x_train: NDArray[np.floating], si_train: NDArray[np.floating], *, seed: int,
    levels: tuple[int, ...] = (2, 4, 8, 16),
) -> list[PlainLloydModel]:
    """Fit scalar ECVQ models with the downloaded Lloyd solver, ignoring side information."""
    del si_train
    del seed  # Quantile initialization makes this scalar fit deterministic.
    x = np.asarray(x_train, dtype=np.float64)
    assert x.ndim == 1 and len(x) > 0 and np.isfinite(x).all()
    models: list[PlainLloydModel] = []
    for count in levels:
        assert count >= 1
        initial = np.unique(np.quantile(np.unique(x), (np.arange(count) + 0.5) / count))
        initial_lengths = np.full(len(initial), np.log2(len(initial)), dtype=np.float64)
        with contextlib.redirect_stdout(io.StringIO()):
            centres, _, _, entropy, _ = upstream.compute_quantization(
                x, initial, initial_lengths, lagrange_mult=0.0,
            )
        centres = np.asarray(centres, dtype=np.float64)
        models.append(PlainLloydModel("Lloyd-ECVQ", len(centres), float(np.ceil(np.log2(len(centres)))), centres))
    return models


def _cuts(values: NDArray[np.float64], bins: int) -> NDArray[np.float64]:
    """Choose observed quantile cuts so every resulting training cell has positive mass."""
    cuts = np.unique(np.quantile(values, np.arange(1, bins) / bins, method="nearest"))
    return cuts[cuts < values.max()]


def _context_bins(values: NDArray[np.float64], cuts: tuple[NDArray[np.float64], ...]) -> NDArray[np.int64]:
    """Map one or two decoder-context columns to a frozen Cartesian histogram cell."""
    values = values[:, None] if values.ndim == 1 else values
    ids = np.zeros(len(values), dtype=np.int64)
    for column, edges in enumerate(cuts):
        ids = ids * (len(edges) + 1) + np.searchsorted(edges, values[:, column])
    return ids


def _iterate(
    assignments: NDArray[np.int64], joint: NDArray[np.float64], first: NDArray[np.float64],
    second: NDArray[np.float64], levels: int, beta: float, max_iterations: int = 25,
) -> tuple[NDArray[np.int64], NDArray[np.float64], tuple[float, ...]]:
    """Alternate conditional means, conditional rates, and source-only cell assignments."""
    history: list[float] = []
    for _ in range(max_iterations + 1):
        symbol_joint = np.zeros((levels, joint.shape[1]))
        symbol_first = np.zeros_like(symbol_joint)
        np.add.at(symbol_joint, assignments, joint)
        np.add.at(symbol_first, assignments, first)
        # An unused label has no conditional centroid; use the SI-only mean
        # for its distortion term. Positive entropy penalties prevent revival.
        reconstruction = np.broadcast_to(first.sum(axis=0) / joint.sum(axis=0), symbol_joint.shape).copy()
        np.divide(symbol_first, symbol_joint, out=reconstruction, where=symbol_joint > 0)
        lengths = -np.log2(np.maximum(symbol_joint / joint.sum(axis=0), 1e-300))
        costs = second.sum(axis=1)[:, None] - 2 * first @ reconstruction.T + joint @ (reconstruction**2).T
        costs += beta * joint @ lengths.T
        objective = float(costs[np.arange(len(assignments)), assignments].sum())
        assert not history or objective <= history[-1] + 1e-10, "WZ histogram GLA objective increased"
        history.append(objective)
        updated = costs.argmin(axis=1)
        if np.array_equal(updated, assignments) or len(history) > max_iterations:
            break
        if len(history) > 1 and history[-2] - objective <= 1e-7 * max(1.0, abs(objective)):
            break
        assignments = updated
    return assignments, reconstruction, tuple(history)


def fit_models(
    x_train: NDArray[np.floating], si_train: NDArray[np.floating], *, seed: int,
    levels: tuple[int, ...] = (2, 4, 8, 16),
) -> list[LloydWZModel]:
    """Fit an empirical decoder-SI GLA RD sweep using paired training statistics only."""
    x_train, si_train = np.asarray(x_train, dtype=np.float64), np.asarray(si_train, dtype=np.float64)
    assert x_train.ndim == 1 and si_train.ndim in (1, 2) and len(x_train) == len(si_train)
    offset, scale = float(x_train.mean()), float(x_train.std())
    assert scale > 0, "WZ histogram GLA requires nonconstant training source"
    x, si = (x_train - offset) / scale, (si_train - offset) / scale
    si = si[:, None] if si.ndim == 1 else si
    source_cuts = _cuts(np.unique(x), 64)
    si_cuts = tuple(_cuts(si[:, column], 8 if si.shape[1] == 1 else 4) for column in range(si.shape[1]))
    source_bin, si_bin = np.searchsorted(source_cuts, x), _context_bins(si, si_cuts)
    shape = len(source_cuts) + 1, int(np.prod([len(edges) + 1 for edges in si_cuts]))
    flat = source_bin * shape[1] + si_bin
    joint = np.bincount(flat, minlength=shape[0] * shape[1]).reshape(shape).astype(np.float64)
    first = np.bincount(flat, weights=x, minlength=joint.size).reshape(shape)
    second = np.bincount(flat, weights=x*x, minlength=joint.size).reshape(shape)
    source_mass = joint.sum(axis=1)
    centers = first.sum(axis=1) / source_mass
    # One pseudo-observation in total avoids infinite unseen-pair code lengths;
    # it is an explicit independent joint prior, shared across every model.
    pseudo = np.outer(source_mass / len(x), (joint.sum(axis=0) + 1) / (len(x) + shape[1]))
    first += pseudo * centers[:, None]
    second += pseudo * centers[:, None]**2
    joint += pseudo
    first, second, joint = first / (len(x) + 1), second / (len(x) + 1), joint / (len(x) + 1)
    models: list[LloydWZModel] = []
    rng = np.random.default_rng(seed)
    for count in levels:
        initial = np.unique(np.quantile(np.unique(x), (np.arange(count) + 0.5) / count))
        # The unmodified upstream solver is genuinely executed. Its marginal-
        # entropy objective initializes, but never substitutes for, WZ training.
        with contextlib.redirect_stdout(io.StringIO()):
            points, _, _, _, probabilities = upstream.compute_quantization(
                x, initial, np.full(len(initial), np.log2(len(initial))), lagrange_mult=0.0,
            )
        _, contiguous = upstream.quantize(centers, points, -np.log2(probabilities), 0.0, True)
        starts = [("downloaded-ECVQ", contiguous)]
        for cycles in (2, 4):
            cyclic = (np.arange(shape[0]) * (count * cycles) // shape[0]) % count
            starts.append((f"cyclic-{cycles}", rng.permutation(count)[cyclic]))
        for beta in (0.0, 0.01, 0.1, 1.0):
            results = [(_iterate(start.copy(), joint, first, second, count, beta), label) for label, start in starts]
            (symbols, reconstruction, history), initialization = min(results, key=lambda item: item[0][2][-1])
            active, symbols = np.unique(symbols, return_inverse=True)
            models.append(LloydWZModel(
                name="WZ-GLA-paper-adapted", alphabet_size=len(active), nominal_rate=float(np.log2(len(active))),
                requested_levels=count, beta=beta, source_cuts=source_cuts, source_symbols=symbols,
                si_cuts=si_cuts, reconstruction=reconstruction[active], offset=offset, scale=scale,
                training_objectives=history, initialization=initialization,
            ))
    return models
