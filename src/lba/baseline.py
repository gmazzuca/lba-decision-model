"""A standard baseline: logistic regression of the answer on brightness.

Not in the companion document. It predicts which answer a person gives, but says
nothing about how long they take. That makes it a fair reference for the race
model on answers alone (see `fit.score_answers`).

Notation: x_i is the brightness of trial i (trial_data["strength"]), as in the companion;
y_i = 1 if the answer was "light" and 0 if "dark"; w are the 4 regression weights.
The model is P(y_i = 1) = 1 / (1 + exp(-X_i . w)).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize
from scipy.special import expit  # logistic function 1 / (1 + exp(-z))

from .data import to_arrays
from .fit import score_answers


def features(trial_data: Mapping[str, NDArray[Any]]) -> NDArray[np.float64]:
    """Design matrix X: intercept and slope in brightness, each with its own change under speed."""
    brightness = (np.asarray(trial_data["strength"], dtype=float) - 16.0) / 16.0
    speed = np.asarray(trial_data["is_speed"], dtype=float)
    cols = [np.ones_like(speed), brightness, speed, brightness * speed]
    return np.asarray(np.column_stack(cols), dtype=float)


def fit_logistic(X: NDArray[np.float64], y: ArrayLike) -> NDArray[np.float64]:
    """Maximum likelihood weights w of the logistic regression."""
    y_arr = np.asarray(y, dtype=float)

    def loss(w: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        z = X @ w
        grad = np.asarray(X.T @ (expit(z) - y_arr) / len(y_arr), dtype=float)
        return float(np.mean(np.logaddexp(0.0, z) - y_arr * z)), grad

    result = minimize(loss, np.zeros(X.shape[1]), jac=True, method="BFGS")
    return np.asarray(result.x, dtype=float)


def held_out_scores(trials: pd.DataFrame, fold: int) -> dict[str, Any]:
    """Fit one person j without the sessions of fold k, then score those sessions."""
    held_out = trials["fold"] == fold
    train, test = to_arrays(trials[~held_out]), to_arrays(trials[held_out])
    w = fit_logistic(features(train), train["light"])
    p_light = np.asarray(expit(features(test) @ w), dtype=float)
    return {
        "person": str(trials["id"].iloc[0]),
        "fold": fold,
        "n_trials": len(p_light),
        **score_answers(p_light, test["light"]),
    }
