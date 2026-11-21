"""Small calibrated conditional-prior estimator and CPU rANS measurement."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from FL_code.cancer_protocol.bin_coder.rans_coder import RansConfig, encode, decode


@dataclass(frozen=True, slots=True)
class ConditionalPrior:
    """Binned context prior fitted on calibration symbols and queried for evaluation rows."""

    edges: tuple[np.ndarray, ...]
    tables: dict[tuple[int, ...], np.ndarray]
    marginal: np.ndarray
    strength: float = 8.0
    columns: tuple[int, ...] | None = None
    kind: str = "joint8"

    def probabilities(self, context_eval: np.ndarray) -> np.ndarray:
        """Return smoothed conditional probabilities for each evaluation context."""
        context = np.asarray(context_eval, dtype=np.float64)
        if self.columns is not None:
            context = context[:, list(self.columns)]
        if context.ndim != 2 or context.shape[1] != len(self.edges):
            raise ValueError(f"context_eval must have shape (N,{len(self.edges)}), got {context.shape}")
        if not self.edges:
            return np.broadcast_to(self.marginal, (len(context), len(self.marginal))).copy()
        ids = [np.searchsorted(edge, context[:, i], side="right") for i, edge in enumerate(self.edges)]
        return np.stack([self.tables.get(tuple(row), self.marginal) for row in zip(*ids)], axis=0)


def _fit_table(symbols_cal: np.ndarray, context_cal: np.ndarray, alphabet_size: int,
               columns: tuple[int, ...], bins: int) -> ConditionalPrior:
    """Fit one histogram with conditional counts shrunk toward a smoothed marginal."""
    symbols = np.asarray(symbols_cal, dtype=np.int64).reshape(-1)
    context = np.asarray(context_cal, dtype=np.float64)
    if context.ndim != 2 or context.shape[0] != symbols.size or context.shape[1] not in (1, 2):
        raise ValueError("calibration context must have shape (N,1) or (N,2), aligned with symbols")
    if alphabet_size < 2 or np.any((symbols < 0) | (symbols >= alphabet_size)):
        raise ValueError("calibration symbols must be within the declared alphabet")
    marginal_count = np.bincount(symbols, minlength=alphabet_size).astype(float) + 0.5
    marginal = marginal_count / marginal_count.sum()
    edges = tuple(np.unique(np.quantile(context[:, i], np.linspace(0, 1, bins + 1)))[1:-1] for i in columns)
    if not columns:
        return ConditionalPrior(edges, {}, marginal, columns=columns, kind="marginal")
    ids = np.column_stack([np.searchsorted(edge, context[:, i], side="right") for i, edge in zip(columns, edges, strict=True)])
    tables = {}
    for key in np.unique(ids, axis=0):
        selected = np.all(ids == key, axis=1)
        counts = np.bincount(symbols[selected], minlength=alphabet_size).astype(float)
        tables[tuple(key)] = (counts + 8.0 * marginal) / (counts.sum() + 8.0)
    return ConditionalPrior(edges, tables, marginal, columns=columns, kind=f"cols{columns}_bins{bins}")


def fit_prior(symbols_cal: np.ndarray, context_cal: np.ndarray, alphabet_size: int) -> ConditionalPrior:
    """Select marginal or conditional histograms inside calibration data, then refit that choice."""
    symbols, context = np.asarray(symbols_cal, dtype=np.int64), np.asarray(context_cal, dtype=float)
    cut = len(symbols) // 2
    choices = [((), 1), ((0,), 8)]
    if context.shape[1] == 2:
        choices += [((1,), 8), ((0, 1), 2), ((0, 1), 4), ((0, 1), 8)]
    scores = []
    for columns, bins in choices:
        prior = _fit_table(symbols[:cut], context[:cut], alphabet_size, columns, bins)
        probs = prior.probabilities(context[cut:])
        scores.append(float(-np.log2(probs[np.arange(len(symbols) - cut), symbols[cut:]]).mean()))
    columns, bins = choices[int(np.argmin(scores))]
    return _fit_table(symbols, context, alphabet_size, columns, bins)


def evaluate_transport(symbols_eval: np.ndarray, probabilities: np.ndarray, lanes: int = 1) -> dict[str, float | int]:
    """Measure analytic and CPU rANS rates, separating stream, flush, and header bits."""
    symbols = np.asarray(symbols_eval, dtype=np.int64).reshape(-1)
    probs = np.asarray(probabilities, dtype=np.float64)
    if lanes not in (1, 4, 8, 16) or probs.shape[0] != symbols.size or np.any(probs[np.arange(symbols.size), symbols] <= 0):
        raise ValueError("invalid lanes, probability shape, or zero probability for an evaluation symbol")
    class Prior:
        def __call__(self, decoded: torch.Tensor, stage: int) -> torch.Tensor:
            return torch.from_numpy(probs).float()
    bins = torch.from_numpy(symbols[None, :])
    payload = encode(bins, Prior(), RansConfig(lanes=lanes))
    recovered = decode(payload, Prior())
    error = float(np.mean(recovered.numpy().reshape(-1) != symbols))
    assert error == 0.0, "CPU rANS decoded symbols differ from evaluation symbols"
    from FL_code.cancer_protocol.bin_coder.rans_coder import HEADER
    total = len(payload) * 8
    flush = lanes * 32
    header = HEADER.size * 8
    stream = total - flush - header
    return {"analytic_bits": float(-np.log2(probs[np.arange(symbols.size), symbols]).mean()), "rans_bits": total / symbols.size, "rans_stream_bits": stream / symbols.size, "overhead_bits": (flush + header) / symbols.size, "totalbits": total, "header_bits": header, "lane_flush_bits": flush, "stream_bits": stream, "symbol_error_rate": error}
