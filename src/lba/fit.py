"""The family of models we compare, and how they are fitted and scored.

Every model is the same race from `model.py`. They differ only in what is allowed
to change between people, stimuli and instructions (see MODELS below).
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit  # logistic function

from .data import RT_MAX, RT_MIN, to_arrays
from .model import race_pdf

# Parameter: (lower bound, upper bound, starting guess)
BOUNDS = {
    "v_correct": (0.5, 1.5, 0.65),  # mean drift of the correct answer (no stimulus effect)
    "v_black": (-2.0, 0.5, 0.2),  # mean drift of "light" for a fully black square
    "v_white": (0.5, 3.0, 0.8),  # mean drift of "light" for a fully white square
    "midpoint": (8.0, 24.0, 15.5),  # strength at which the drift is halfway between them
    "width": (0.3, 10.0, 2.5),  # how gradual the transition is, in strength units
    "s": (0.02, 1.0, 0.2),  # trial-to-trial variability of the drift
    "A": (0.005, 2.0, 0.2),  # spread of the starting points
    "gap": (0.001, 2.0, 0.15),  # distance from the highest start to the threshold, b - A
    "t0": (0.01, 0.4, 0.15),  # time not spent deciding (seconds)
    "p_guess": (1e-4, 0.2, 0.01),  # share of trials that are lapses, see `trial_density`
}

# The usual alternative to our S-curve: a separate drift for each brightness bin.
# Bins hold 3 neighbouring strengths (0-2, 3-5, ..., 30-32).
N_BINS = 11
_BIN_DRIFTS = tuple(f"v_bin{i}" for i in range(N_BINS))
BOUNDS.update({name: (-2.0, 3.0, 0.2 + 0.06 * i) for i, name in enumerate(_BIN_DRIFTS)})

PROBABILITY_FLOOR = 1e-12  # keeps log() finite when a model calls a trial impossible


@dataclass(frozen=True)
class ModelSpec:
    """A recipe for one model."""

    name: str
    parameters: tuple
    by_instruction: tuple  # parameters that get separate "accuracy" and "speed" values
    pooled: bool = False  # True: one fit for everybody. False: one fit per person.

    @property
    def free_names(self):
        """Names of all fitted numbers, e.g. 'gap[speed]' and 'gap[accuracy]'."""
        names = []
        for p in self.parameters:
            names += [f"{p}[accuracy]", f"{p}[speed]"] if p in self.by_instruction else [p]
        return names


_BASIC = ("v_correct", "s", "A", "gap", "t0")
_STIMULUS = ("v_black", "v_white", "midpoint", "width", "s", "A", "gap", "t0", "p_guess")

MODELS = {
    m.name: m
    for m in (
        # 1. The starting point: everybody and every stimulus share the same drift.
        ModelSpec("original", _BASIC, _BASIC, pooled=True),
        # 2. The same model, fitted to each person separately.
        ModelSpec("per person", _BASIC, _BASIC),
        # 3. ... and a small share of trials may be lapses.
        ModelSpec("+ lapses", _BASIC + ("p_guess",), _BASIC + ("p_guess",)),
        # 4. Drift depends on the stimulus. Instructions change only response caution.
        ModelSpec("+ stimulus", _STIMULUS, ("A", "gap")),
        # 5. Instructions may also change the evidence itself (drift and its noise).
        ModelSpec("+ evidence", _STIMULUS, ("A", "gap", "v_black", "v_white", "s")),
        # Check of model 5: replace the S-curve by a free drift for every brightness bin.
        ModelSpec(
            "free drifts",
            _BIN_DRIFTS + ("s", "A", "gap", "t0", "p_guess"),
            _BIN_DRIFTS + ("s", "A", "gap"),
        ),
    )
}


def unpack(theta, spec, is_speed):
    """Turn the optimiser's flat vector into named values, one per trial if needed."""
    values = dict(zip(spec.free_names, theta))
    return {
        p: np.where(is_speed, values[f"{p}[speed]"], values[f"{p}[accuracy]"])
        if p in spec.by_instruction
        else values[p]
        for p in spec.parameters
    }


def drift_light(q, strength):
    """Mean drift of the "light" accumulator for a square of this brightness.

    The S-curve is our own modelling choice, not part of the standard LBA. It says
    that brightness matters most near the midpoint and levels off at both ends. The
    model "free drifts" checks this by giving every brightness bin its own value.
    """
    if "v_bin0" in q:
        which_bin = strength.astype(int) // 3
        return np.choose(which_bin, [q[name] for name in _BIN_DRIFTS])
    return q["v_black"] + (q["v_white"] - q["v_black"]) * expit(
        (strength - q["midpoint"]) / q["width"]
    )


def trial_density(theta, spec, d, rt=None, light=None):
    """Density of each trial's (response, response time) under the model.

    `rt` and `light` can be overridden to ask "what if?", which is how the
    prediction curves in the figures are made.

    Scale: multiplying all drifts, s, A and b by the same number changes nothing
    observable. We remove that freedom by making the two mean drifts sum to 1.

    Comparability: models 1-3 describe correct/incorrect and models 4-5 describe
    dark/light. Once the stimulus source is known these are the same event, so
    the likelihoods can be compared directly.
    """
    rt = d["rt"] if rt is None else rt
    light = d["light"] if light is None else light
    q = unpack(theta, spec, d["is_speed"])

    if "v_correct" in q:
        chosen_is_first, v_first = light == d["source_light"], q["v_correct"]
    else:
        chosen_is_first, v_first = light, drift_light(q, d["strength"])
    v_win = np.where(chosen_is_first, v_first, 1.0 - v_first)

    density = race_pdf(rt, v_win, 1.0 - v_win, q["s"], q["A"], q["A"] + q["gap"], q["t0"])
    if "p_guess" in q:
        # Lapses: a random answer at a random time. Without them, a single very
        # fast key press would force t0 below that time for every other trial.
        guess = 0.5 / (RT_MAX - RT_MIN)
        density = (1.0 - q["p_guess"]) * density + q["p_guess"] * guess
    return density


def log_likelihood(theta, spec, d):
    return np.log(np.maximum(trial_density(theta, spec, d), PROBABILITY_FLOOR)).sum()


def fit(spec, d, n_starts=3, fixed=None, seed=0):
    """Maximum likelihood fit. Returns (theta, log-likelihood).

    Every parameter is rescaled to [0, 1] so the optimiser sees them on equal terms.
    We start from several points because the surface can have local optima.
    `fixed` holds chosen parameters at given values, e.g. {"t0": 0.2}.
    """
    fixed = fixed or {}
    low, high, start = [], [], []
    for name in spec.free_names:
        lo, hi, x0 = BOUNDS[name.split("[")[0]]
        if name.startswith("t0") and "p_guess" not in spec.parameters:
            hi = d["rt"].min() - 1e-3  # without lapses, no response may beat t0
        if name in fixed:
            lo = hi = x0 = fixed[name]
        low.append(lo), high.append(hi), start.append(x0)
    low, high, start = map(np.array, (low, high, start))
    span = high - low

    def loss(u):
        return -log_likelihood(low + u * span, spec, d) / d["rt"].size

    rng = np.random.default_rng(seed)
    u_start = (start - low) / np.where(span > 0, span, 1.0)
    best = None
    for i in range(n_starts):
        jitter = rng.normal(0.0, 0.06, start.size) if i else 0.0
        result = minimize(
            loss,
            np.clip(u_start + jitter, 0.005, 0.995),
            method="L-BFGS-B",
            bounds=[(0.0, 1.0)] * start.size,
            options={"maxiter": 500, "maxfun": 20_000, "ftol": 1e-10},
        )
        if best is None or result.fun < best.fun:
            best = result
    return low + best.x * span, -best.fun * d["rt"].size


def probability_of_light(theta, spec, d):
    """Predicted probability that each trial is answered "light", whatever its time.

    We add up the density over the observed range of times. Trials with the same
    stimulus and instruction share one prediction, so each is computed only once.
    """
    rt = np.linspace(RT_MIN, RT_MAX, 461)[None, :]
    names = ("strength", "is_speed", "source_light")
    cells, which = np.unique(np.column_stack([d[n] for n in names]), axis=0, return_inverse=True)
    cell = {n: cells[:, [i]] for i, n in enumerate(names)}
    cell |= {n: cell[n] > 0 for n in names[1:]}  # these two are yes/no
    dark, light = (
        trial_density(theta, spec, cell, rt=rt, light=np.full((len(cells), 1), answer)).sum(axis=1)
        for answer in (False, True)
    )
    return (light / (dark + light))[which.ravel()]


def score_answers(p_light, light):
    """How well predicted probabilities match the answers, ignoring response times."""
    p_given = np.where(light, p_light, 1.0 - p_light)  # probability of the actual answer
    return {
        "answer_log_likelihood": np.log(np.maximum(p_given, PROBABILITY_FLOOR)).sum(),
        "answers_predicted": int((p_given > 0.5).sum()),
    }


def held_out_scores(spec, trials, fold):
    """Fit without the sessions in `fold`, then score those unseen sessions.

    Returns one row per person, so that we can see who a model works for.
    """
    theta, _ = fit(spec, to_arrays(trials[trials["fold"] != fold]), n_starts=2)
    rows = []
    for person, test in trials[trials["fold"] == fold].groupby("id"):
        d = to_arrays(test)
        rows.append(
            {
                "person": person,
                "fold": fold,
                "n_trials": len(test),
                "log_likelihood": log_likelihood(theta, spec, d),
                **score_answers(probability_of_light(theta, spec, d), d["light"]),
            }
        )
    return rows
