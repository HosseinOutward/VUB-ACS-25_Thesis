"""Classical library predictors of source mean and residual scale from legal past history."""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def fit_predictions(history: np.ndarray, target: np.ndarray, split: np.ndarray, seed: int = 43) -> dict[str, Any]:
    """Select a classical predictor on calibration coordinates and keep test coordinates untouched."""
    train, cal = split == 0, split == 1
    scale = float(np.std(target[train]))
    assert scale > 0
    y = target / scale
    candidates: list[tuple[str, Any, np.ndarray]] = []
    for alpha in (.01, 1., 100., 10_000.):
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(history[train], y[train])
        candidates.append((f"ridge_{alpha:g}", model, model.predict(history)))
    model = HistGradientBoostingRegressor(max_iter=120, max_leaf_nodes=15, min_samples_leaf=40,
        l2_regularization=1., random_state=seed, early_stopping=True).fit(history[train], y[train])
    candidates.append(("hist_boost", model, model.predict(history)))
    name, model, mean = min(candidates, key=lambda item: float(np.mean((y[cal] - item[2][cal])**2)))
    # Quantizers must not train against an unrealistically accurate in-sample SI predictor.
    mean[train] = cross_val_predict(clone(model), history[train], y[train],
        cv=KFold(2, shuffle=True, random_state=123), n_jobs=1)
    # Model conditional uncertainty too: extra SI can help coding without improving the mean.
    magnitude = np.log(np.abs(history / scale) + .001)
    residual = np.abs(y - mean)
    scale_model = HistGradientBoostingRegressor(max_iter=80, max_leaf_nodes=7, min_samples_leaf=80,
        l2_regularization=2., random_state=seed, early_stopping=True).fit(magnitude[train], np.log(residual[train] + .001))
    width = np.exp(np.clip(scale_model.predict(magnitude), -8, 8))
    width *= float(np.mean(residual[cal] / width[cal]))
    return {"mean": mean * scale, "log_scale": np.log(width * scale + np.finfo(float).tiny),
        "model": name, "features": history.shape[1],
        "test_mse": float(np.mean((target[split == 2] - mean[split == 2] * scale)**2))}
