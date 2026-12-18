"""A standard baseline: logistic regression of the answer on brightness.

Not in the companion document. It predicts which answer a person gives, but says
nothing about how long they take. That makes it a fair reference for the race
model on answers alone (see `fit.score_answers`).

Notation: x_i is the brightness of trial i (trial_data["strength"]), as in the companion;
y_i = 1 if the answer was "light" and 0 if "dark"; w are the 4 regression weights.
The model is P(y_i = 1) = 1 / (1 + exp(-X_i . w)).
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit  # logistic function 1 / (1 + exp(-z))

from .data import to_arrays
from .fit import score_answers


def features(trial_data):
    """Design matrix X: intercept and slope in brightness, each with its own change under speed.

    With z_i = (x_i - 16) / 16, from -1 (black) to 1 (white), and
    speed_i = 1 if speed was stressed, else 0, the row of trial i is
        X_i = [1, z_i, speed_i, z_i * speed_i].

    Parameters
    ----------
    trial_data : dict of arrays, each of shape (n,)
        Trials from `data.to_arrays`. Uses "strength" (x_i) and "is_speed".

    Returns
    -------
    X : array, shape (n, 4)
    """
    brightness = (trial_data["strength"] - 16.0) / 16.0  # z_i, from -1 (black) to 1 (white)
    speed = trial_data["is_speed"].astype(float)
    return np.column_stack([np.ones_like(speed), brightness, speed, brightness * speed])


def fit_logistic(X, y):
    """Maximum likelihood weights w of the logistic regression.

    Minimises the cross-entropy loss (Section 4.1 of the companion, for a classifier)
        mean_i [ log(1 + exp(X_i . w)) - y_i X_i . w ].
    The problem is convex, so one start at w = 0 is enough.

    Parameters
    ----------
    X : array, shape (n, 4)
        Design matrix from `features`.
    y : array of bool or float, shape (n,)
        Observed answers y_i: 1 (True) for "light".

    Returns
    -------
    w : array, shape (4,)
        Fitted weights.
    """

    def loss(w):
        """Cross-entropy loss (float) and its gradient (shape (4,)) at weights w (shape (4,))."""
        z = X @ w  # shape (n,)
        return np.mean(np.logaddexp(0.0, z) - y * z), X.T @ (expit(z) - y) / len(y)

    return minimize(loss, np.zeros(X.shape[1]), jac=True, method="BFGS").x


def held_out_scores(trials, fold):
    """Fit one person j without the sessions of fold k, then score those sessions.

    The analogue of `fit.held_out_scores` for the baseline. It only predicts
    answers, so it has no "log_likelihood" of answer and time.

    Parameters
    ----------
    trials : pandas.DataFrame
        Trials of one person j, from `data.load_trials`.
    fold : int
        The held-out fold k, from 0 to 4.

    Returns
    -------
    row : dict
        "person"                 id of person j
        "fold"                   k
        "n_trials"               number of trials of person j in fold k
        "answer_log_likelihood"  and "answers_predicted": see `fit.score_answers`
    """
    held_out = trials["fold"] == fold
    train, test = to_arrays(trials[~held_out]), to_arrays(trials[held_out])
    w = fit_logistic(features(train), train["light"])
    p_light = expit(features(test) @ w)  # shape (n_test,)
    return {
        "person": trials["id"].iloc[0],
        "fold": fold,
        "n_trials": len(p_light),
        **score_answers(p_light, test["light"]),
    }
