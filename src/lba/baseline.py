"""A standard baseline: logistic regression of the answer on brightness.

It predicts which answer a person gives, but says nothing about how long they take.
That makes it a fair reference for the race model on answers alone.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit  # logistic function

from .data import to_arrays
from .fit import score_answers


def features(d):
    """Intercept and slope in brightness, each with its own change under speed instructions."""
    brightness = (d["strength"] - 16.0) / 16.0  # from -1 (black) to 1 (white)
    speed = d["is_speed"].astype(float)
    return np.column_stack([np.ones_like(speed), brightness, speed, brightness * speed])


def fit_logistic(X, y):
    """Maximum likelihood weights. The problem is convex, so one start is enough."""

    def loss(weights):
        z = X @ weights
        return np.mean(np.logaddexp(0.0, z) - y * z), X.T @ (expit(z) - y) / len(y)

    return minimize(loss, np.zeros(X.shape[1]), jac=True, method="BFGS").x


def held_out_scores(trials, fold):
    """Fit one person without the sessions in `fold`, then score those sessions."""
    held_out = trials["fold"] == fold
    train, test = to_arrays(trials[~held_out]), to_arrays(trials[held_out])
    p_light = expit(features(test) @ fit_logistic(features(train), train["light"]))
    return {
        "person": trials["id"].iloc[0],
        "fold": fold,
        "n_trials": len(p_light),
        **score_answers(p_light, test["light"]),
    }
