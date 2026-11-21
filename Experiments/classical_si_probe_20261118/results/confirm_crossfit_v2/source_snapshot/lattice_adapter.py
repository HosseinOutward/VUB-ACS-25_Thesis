"""Scalar nested-lattice MQ adapted from downloaded basturkme/federated_learning code.

The encoder sends a fine-lattice index modulo k, without receiving decoder SI.
Only the decoder uses the prediction to select a point from that coset. See
notes/lattice_sources.md for provenance and the limited scope of this baseline.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class ModuloParameters:
    """Shared fine spacing and coset count fitted on training data for frozen evaluation."""

    epsilon: float
    k: int


def encode(x: NDArray[np.floating[Any]], parameters: ModuloParameters, rng: np.random.Generator) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """Stochastically quantize source values and return coset symbols plus local fine points."""
    scaled = np.asarray(x, dtype=np.float64) / parameters.epsilon
    lower = np.floor(scaled)
    indices = (lower + (rng.random(scaled.shape) < scaled - lower)).astype(np.int64)
    return indices % parameters.k, indices * parameters.epsilon


def decode(symbols: NDArray[np.int64], prediction: NDArray[np.floating[Any]], parameters: ModuloParameters) -> NDArray[np.float64]:
    """Reconstruct the coset point nearest the decoder-only source prediction."""
    return (np.rint((np.asarray(prediction, dtype=np.float64) / parameters.epsilon - symbols) / parameters.k) * parameters.k + symbols) * parameters.epsilon


def fit_parameters(
    train_x: NDArray[np.floating[Any]], train_prediction: NDArray[np.floating[Any]], bits: int,
    period_factors: tuple[float, ...] = (1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 16.0, 24.0), seed: int = 118,
) -> tuple[ModuloParameters, list[dict[str, float]]]:
    """Choose fine spacing by training MSE over coarse periods scaled to training residual RMS."""
    assert bits >= 1, "Modulo coset rate must be at least one bit per scalar."
    x, prediction = np.asarray(train_x, dtype=np.float64), np.asarray(train_prediction, dtype=np.float64)
    assert x.shape == prediction.shape and x.size, "MQ training source and prediction must be nonempty and have matching shapes."
    residual_rms = float(np.sqrt(np.mean((x - prediction) ** 2)))
    assert residual_rms > 0, "MQ training residual RMS is zero; specify an explicit nonzero lattice spacing instead."
    candidates: list[dict[str, float]] = []
    for factor in period_factors:
        parameters = ModuloParameters(epsilon=factor * residual_rms / (2**bits), k=2**bits)
        symbols, fine = encode(x, parameters, np.random.default_rng(seed))
        reconstructed = decode(symbols, prediction, parameters)
        candidates.append({
            "epsilon": parameters.epsilon, "period_factor": factor,
            "train_mse": float(np.mean((x - reconstructed) ** 2)),
            "train_alias_fraction": float(np.mean(np.abs(reconstructed - fine) > parameters.epsilon / 2)),
        })
    best = min(candidates, key=lambda row: row["train_mse"])
    return ModuloParameters(epsilon=best["epsilon"], k=2**bits), candidates



@dataclass(frozen=True)
class ModuloModel:
    """Frozen scalar MQ model produced by fit_models and consumed by the shared probe runner."""

    parameters: ModuloParameters
    seed: int
    training_candidates: tuple[dict[str, float], ...]

    @property
    def name(self) -> str:
        """Identify the scalar nested-lattice method and finite alphabet."""
        return f"scalar_nested_lattice_mq_k{self.parameters.k}"

    @property
    def alphabet_size(self) -> int:
        """Return the number of transmitted coset symbols."""
        return self.parameters.k

    @property
    def nominal_rate(self) -> float:
        """Return the fixed-length transport rate in bits per scalar."""
        return float(np.log2(self.parameters.k))

    def encode(self, x: NDArray[np.floating[Any]]) -> NDArray[np.int64]:
        """Generate reproducible stochastic symbols using source and frozen shared parameters only."""
        return encode(x, self.parameters, np.random.default_rng(self.seed))[0]

    def decode(self, symbols: NDArray[np.int64], si: NDArray[np.floating[Any]]) -> NDArray[np.float64]:
        """Decode symbols using the server prediction supplied by the shared runner."""
        return decode(symbols, si, self.parameters)

    def fine_quantized(self, x: NDArray[np.floating[Any]]) -> NDArray[np.float64]:
        """Return local fine-lattice points for alias diagnostics, without transmitting them."""
        return encode(x, self.parameters, np.random.default_rng(self.seed))[1]


def fit_models(
    x_train: NDArray[np.floating[Any]], si_train: NDArray[np.floating[Any]], *, seed: int,
    levels: tuple[int, ...] = (2, 4, 8, 16),
) -> list[ModuloModel]:
    """Train scalar MQ spacings and expose frozen models through the common probe interface."""
    models: list[ModuloModel] = []
    for k in levels:
        bits = int(np.log2(k))
        assert 2**bits == k, f"MQ alphabet size {k} must be a power of two for fixed-length transport."
        parameters, candidates = fit_parameters(x_train, si_train, bits, seed=seed)
        models.append(ModuloModel(parameters=parameters, seed=seed, training_candidates=tuple(candidates)))
    return models


def fit_grid_models(
    x_train: NDArray[np.floating[Any]], si_train: NDArray[np.floating[Any]], *, seed: int,
    levels: tuple[int, ...] = (2, 4, 8, 16),
) -> list[ModuloModel]:
    """Fit every candidate spacing at each alphabet size for held-out selection."""
    return [
        ModuloModel(parameters=ModuloParameters(epsilon=candidate["epsilon"], k=k), seed=seed, training_candidates=tuple(candidates))
        for k in levels
        for _, candidates in (fit_parameters(x_train, si_train, bits=int(np.log2(k)), seed=seed),)
        for candidate in candidates
    ]
