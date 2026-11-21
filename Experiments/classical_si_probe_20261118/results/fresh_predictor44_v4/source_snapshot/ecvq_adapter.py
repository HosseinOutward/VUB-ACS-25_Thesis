"""Frozen scalar entropy-constrained quantizers from the downloaded ECVQ solver."""

from __future__ import annotations

import contextlib
import io
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .vendor.lloyd_spencerkent.generalized_lloyd_quantization import optimal_generalized_lloyd_LBG as upstream


@dataclass(frozen=True)
class ECVQModel:
    """Frozen ECVQ encoder and decoder tables fitted on training source samples."""

    name: str
    alphabet_size: int
    nominal_rate: float
    mean: float
    std: float
    centres: NDArray[np.float64]
    lengths: NDArray[np.float64]
    beta: float

    def encode(self, x: NDArray[np.floating]) -> NDArray[np.int64]:
        """Assign normalized source values using the vendor ECVQ cost rule."""
        _, symbols = upstream.quantize((np.asarray(x, dtype=np.float64) - self.mean) / self.std,
                                       self.centres, self.lengths, self.beta, True)
        return np.asarray(symbols, dtype=np.int64)

    def decode(self, symbols: NDArray[np.integer], si: NDArray[np.floating]) -> NDArray[np.float64]:
        """Reconstruct from symbols and frozen centres; decoder SI is unused."""
        del si
        return self.centres[np.asarray(symbols, dtype=np.int64)] * self.std + self.mean


def fit_models(x_train: NDArray[np.floating], si_train: NDArray[np.floating], *, seed: int,
               levels: tuple[int, ...] = (2, 4, 8, 16)) -> list[ECVQModel]:
    """Fit scalar ECVQ models on normalized training source values only."""
    del si_train, seed
    x_train = np.asarray(x_train, dtype=np.float64)
    assert x_train.ndim == 1 and len(x_train) > 0 and np.isfinite(x_train).all()
    mean, std = float(x_train.mean()), float(x_train.std())
    assert std > 0, "ECVQ requires nonconstant training source"
    x = (x_train - mean) / std
    models: list[ECVQModel] = []
    for count in levels:
        assert count >= 1
        initial = np.unique(np.quantile(np.unique(x), (np.arange(count) + 0.5) / count))
        initial_lengths = np.full(len(initial), np.log2(len(initial)), dtype=np.float64)
        for beta in (0.0, 0.01, 0.1, 1.0):
            with contextlib.redirect_stdout(io.StringIO()):
                centres, _, _, _, probabilities = upstream.compute_quantization(
                    x, initial, initial_lengths, lagrange_mult=beta,
                )
            centres, probabilities = np.asarray(centres, dtype=np.float64), np.asarray(probabilities, dtype=np.float64)
            active = probabilities > 0
            centres, probabilities = centres[active], probabilities[active]
            lengths = -np.log2(probabilities)
            models.append(ECVQModel("ECVQ", len(centres), float(np.ceil(np.log2(len(centres)))),
                                    mean, std, centres, lengths, beta))
    return models
