"""The family of models we compare, and how they are fitted and scored.

Companion document: Sections 2.3-2.4 (drift and lapses), 3 (fitting) and
4 (score), docs/companion.pdf.

Every model uses the same race from `model.py`. They differ only in what is allowed
to change between people, stimuli and instructions (see MODELS below). The model
of the companion is "+ evidence".

Notation (same symbols as the companion)
----------------------------------------
    theta        flat vector of the fitted parameters of one fit, theta in the
                 companion (14 numbers for "+ evidence", Table 1)
    params       the same parameters by name, one value per trial where needed
                 (see `unpack`)
    x_i          brightness of trial i, trial_data["strength"]
    r_{t,i}      response time of trial i, trial_data["rt"]
    v_light(x)   mean drift toward "light", equation (5), `drift_light`
    v_dark(x)    = 1 - v_light(x)
    v_w, v_l     mean drifts of the winner (observed answer) and the loser
    epsilon      lapse probability, params["p_guess"]
    p_i          density of trial i, equation (6), `trial_density`
    l(theta)     log-likelihood, equation (7), `log_likelihood`
    n            number of trials in the data being used

`trial_data` is always the dictionary of arrays made by `data.to_arrays`, one entry
per trial, and `params` the dictionary made by `unpack`.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit  # logistic function 1 / (1 + exp(-z))

from .data import RT_MAX, RT_MIN, to_arrays
from .model import race_pdf

# Parameter: (lower bound, upper bound, starting guess). Companion symbol in brackets.
BOUNDS = {
    "v_correct": (0.5, 1.5, 0.65),  # mean drift of the correct answer, models 1-3 only
    "v_black": (-2.0, 0.5, 0.2),  # [v_black] mean drift of "light" for x = 0, eq. (5)
    "v_white": (0.5, 3.0, 0.8),  # [v_white] mean drift of "light" for x = 32, eq. (5)
    "midpoint": (8.0, 24.0, 15.5),  # [m] brightness halfway between them, eq. (5)
    "width": (0.3, 10.0, 2.5),  # [lambda] how gradual the transition is, eq. (5)
    "s": (0.02, 1.0, 0.2),  # [s] standard deviation of the drift, Section 2.1
    "A": (0.005, 2.0, 0.2),  # [A] highest possible starting point, Section 2.1
    "gap": (0.001, 2.0, 0.15),  # [b - A] distance from the highest start to the threshold
    "t0": (0.01, 0.4, 0.15),  # [t0] time not spent deciding (seconds), Section 2.2
    "p_guess": (1e-4, 0.2, 0.01),  # [epsilon] probability of a lapse, eq. (6)
}

# The usual alternative to our S-curve: a separate drift for each brightness bin.
# Bins hold 3 neighbouring strengths (0-2, 3-5, ..., 30-32).
N_BINS = 11
_BIN_DRIFTS = tuple(f"v_bin{i}" for i in range(N_BINS))
BOUNDS.update({name: (-2.0, 3.0, 0.2 + 0.06 * i) for i, name in enumerate(_BIN_DRIFTS)})

PROBABILITY_FLOOR = 1e-12  # the floor 10^-12 of equation (7): keeps log() finite


@dataclass(frozen=True)
class ModelSpec:
    """A recipe for one model: which parameters it has and which depend on the instruction.

    Attributes
    ----------
    name : str
        Name of the model, the key in MODELS.
    parameters : tuple of str
        Names of the parameters, as in BOUNDS (column "In the code" of Table 1).
    by_instruction : tuple of str
        Parameters that get separate "accuracy" and "speed" values ("Values" = 2
        in Table 1).
    pooled : bool
        True: one fit for everybody. False: one fit per person j.
    """

    name: str
    parameters: tuple
    by_instruction: tuple  # parameters that get separate "accuracy" and "speed" values
    pooled: bool = False  # True: one fit for everybody. False: one fit per person.

    @property
    def free_names(self):
        """Names of the entries of theta, in order.

        Returns
        -------
        names : list of str, length len(theta)
            For example 'gap[accuracy]', 'gap[speed]', 't0'. For "+ evidence" it
            has the 14 entries of Table 1.
        """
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
        #    This is the model of the companion (Table 1).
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
    """Turn the flat vector theta into a dictionary `params` of parameters by name.

    A parameter with separate speed and accuracy values (Table 1, "Values" = 2)
    becomes an array that holds, for each trial, the value of that trial's
    instruction. The others stay single numbers.

    Parameters
    ----------
    theta : array, shape (len(spec.free_names),)
        Parameter vector theta, in the order of `spec.free_names`.
    spec : ModelSpec
        The model.
    is_speed : bool or array of bool, any shape S (usually (n,))
        Instruction of each trial: True if speed was stressed.

    Returns
    -------
    params : dict, one entry per name in `spec.parameters`
        params[p] is an array of shape S if p is in `spec.by_instruction`, else a float.
        For "+ evidence": params["v_black"], params["v_white"], params["s"],
        params["A"] and params["gap"] are arrays; params["midpoint"],
        params["width"], params["t0"] and params["p_guess"] are floats.
    """
    values = dict(zip(spec.free_names, theta))
    return {
        p: np.where(is_speed, values[f"{p}[speed]"], values[f"{p}[accuracy]"])
        if p in spec.by_instruction
        else values[p]
        for p in spec.parameters
    }


def drift_light(params, strength):
    """Mean drift v_light(x) of the "light" accumulator for a square of brightness x.

    Companion: equation (5), Section 2.3,
        v_light(x) = v_black + (v_white - v_black) / (1 + exp(-(x - m) / lambda)),
    and the "dark" accumulator has v_dark(x) = 1 - v_light(x).

    The S-curve is our own modelling choice, not part of the standard LBA. The
    model "free drifts" checks it by giving every brightness bin its own value
    params["v_bin0"], ..., params["v_bin10"] instead (Section 3.3).

    Parameters
    ----------
    params : dict
        Named parameters from `unpack`. Uses params["v_black"] (v_black),
        params["v_white"] (v_white), params["midpoint"] (m) and params["width"] (lambda),
        each a float or an array broadcastable with `strength`.
    strength : float or array, any shape S
        Brightness x, from 0 to 32.

    Returns
    -------
    v_light : float or array, shape S
        Mean drift toward "light".
    """
    if "v_bin0" in params:
        which_bin = strength.astype(int) // 3
        return np.choose(which_bin, [params[name] for name in _BIN_DRIFTS])
    return params["v_black"] + (params["v_white"] - params["v_black"]) * expit(
        (strength - params["midpoint"]) / params["width"]
    )


def trial_density(theta, spec, trial_data, rt=None, light=None):
    """Density p_i of each trial's observed answer and response time under the model.

    Companion: equation (6), Section 2.4,
        p_i = (1 - epsilon) g(r_{t,i}) + epsilon / (2 (2.5 - 0.2)),
    where g is the race density of equation (4) with
        v_w = v_light(x_i), v_l = v_dark(x_i)   if the answer was "light",
        v_w = v_dark(x_i),  v_l = v_light(x_i)  if the answer was "dark",
    and threshold b = params["A"] + params["gap"], since the code fits b - A (Table 1).
    Models without "p_guess" have epsilon = 0.

    Models 1-3 (with "v_correct") ignore the brightness: the drift of the correct
    answer is v_correct and the other is 1 - v_correct. They describe
    correct/incorrect instead of dark/light, but once the hidden source is known
    these are the same event, so all likelihoods can be compared.

    `rt` and `light` can be overridden to ask "what if?", which is how the
    prediction curves in the figures are made.

    Parameters
    ----------
    theta : array, shape (len(spec.free_names),)
        Parameter vector theta.
    spec : ModelSpec
        The model.
    trial_data : dict of arrays, each of shape S (usually (n,))
        Trials from `data.to_arrays`. Uses "strength" (x_i), "is_speed",
        "source_light", and "rt" and "light" unless they are given below.
    rt : array, broadcastable with shape S, optional
        Response times r_t to evaluate at, in seconds. Default trial_data["rt"].
    light : array of bool, broadcastable with shape S, optional
        Answer to evaluate: True for "light". Default trial_data["light"].

    Returns
    -------
    p : array, broadcast shape of S, `rt` and `light`
        Density p_i of each (answer, time), in 1/seconds. With the defaults the
        shape is (n,): one value per trial.
    """
    rt = trial_data["rt"] if rt is None else rt
    light = trial_data["light"] if light is None else light
    params = unpack(theta, spec, trial_data["is_speed"])

    if "v_correct" in params:
        chosen_is_first, v_first = light == trial_data["source_light"], params["v_correct"]
    else:
        # v_first is v_light(x_i), equation (5).
        chosen_is_first, v_first = light, drift_light(params, trial_data["strength"])
    v_w = np.where(chosen_is_first, v_first, 1.0 - v_first)  # drift of the observed answer
    v_l = 1.0 - v_w  # drift of the other answer
    b = params["A"] + params["gap"]

    g = race_pdf(rt, v_w, v_l, params["s"], params["A"], b, params["t0"])  # equation (4)
    if "p_guess" not in params:
        return g
    # Lapses: a random answer (probability 1/2) at a uniform time in [RT_MIN, RT_MAX].
    # Without them, a single very fast key press would force t0 below that time.
    epsilon = params["p_guess"]
    lapse_density = 0.5 / (RT_MAX - RT_MIN)  # 1 / (2 (2.5 - 0.2))
    return (1.0 - epsilon) * g + epsilon * lapse_density


def log_likelihood(theta, spec, trial_data):
    """Log-likelihood l(theta) of the trials in `trial_data`, equation (7).

        l(theta) = sum_i log max(p_i(theta), 10^-12)

    Parameters
    ----------
    theta : array, shape (len(spec.free_names),)
        Parameter vector theta.
    spec : ModelSpec
        The model.
    trial_data : dict of arrays, each of shape (n,)
        Trials from `data.to_arrays`.

    Returns
    -------
    l : float
        Sum over the n trials of log p_i.
    """
    p = trial_density(theta, spec, trial_data)
    return np.log(np.maximum(p, PROBABILITY_FLOOR)).sum()


def fit(spec, trial_data, n_starts=3, fixed=None, seed=0):
    """Maximum likelihood estimate theta_hat = argmax_theta l(theta), equation (7).

    Companion: Section 3.2. The optimiser L-BFGS-B minimises the loss
    L(theta) = -l(theta) / n of equation (8), with these details:
      1. every parameter is rescaled to u in [0, 1] between its BOUNDS, so that
         theta = low + u (high - low);
      2. the first start is the default guess of BOUNDS, the others are random
         perturbations of it, and the best result is kept.

    Parameters
    ----------
    spec : ModelSpec
        The model.
    trial_data : dict of arrays, each of shape (n,)
        Trials of one person (or of everybody, for a pooled model) from
        `data.to_arrays`.
    n_starts : int
        Number of starting points.
    fixed : dict, optional
        Entries of theta held at given values, by name, e.g. {"t0": 0.2}.
    seed : int
        Seed for the random starting points.

    Returns
    -------
    theta_hat : array, shape (len(spec.free_names),)
        Fitted parameters, in the order of `spec.free_names` (14 for "+ evidence").
    l_hat : float
        Maximised log-likelihood l(theta_hat).
    """
    fixed = fixed or {}
    n = trial_data["rt"].size
    low, high, start = [], [], []
    for name in spec.free_names:
        lo, hi, x0 = BOUNDS[name.split("[")[0]]
        if name.startswith("t0") and "p_guess" not in spec.parameters:
            hi = trial_data["rt"].min() - 1e-3  # without lapses, no response may beat t0
        if name in fixed:
            lo = hi = x0 = fixed[name]
        low.append(lo)
        high.append(hi)
        start.append(x0)
    low, high, start = map(np.array, (low, high, start))  # each of shape (len(theta),)
    span = high - low

    def loss(u):
        """Loss L(theta) = -l(theta) / n of equation (8), at theta = low + u * span.

        u : array, shape (len(theta),), in [0, 1].  Returns a float.
        """
        return -log_likelihood(low + u * span, spec, trial_data) / n

    rng = np.random.default_rng(seed)
    u_start = (start - low) / np.where(span > 0, span, 1.0)
    if n_starts < 1:
        raise ValueError("n_starts must be at least 1")
    results = []
    for i in range(n_starts):
        jitter = rng.normal(0.0, 0.06, start.size) if i else 0.0
        results.append(
            minimize(
                loss,
                np.clip(u_start + jitter, 0.005, 0.995),
                method="L-BFGS-B",
                bounds=[(0.0, 1.0)] * start.size,
                options={"maxiter": 500, "maxfun": 20_000, "ftol": 1e-10},
            )
        )
    best = min(results, key=lambda result: result.fun)  # the start with the lowest loss
    theta_hat = low + best.x * span
    l_hat = -best.fun * n
    return theta_hat, l_hat


def probability_of_light(theta, spec, trial_data):
    """Predicted probability that each trial is answered "light", whatever its time.

    This is p_i of equation (6) summed over the response times on a grid of 461
    points in [RT_MIN, RT_MAX], for both answers:
        P(light) = sum_t p(light, t) / (sum_t p(light, t) + sum_t p(dark, t)).
    Trials with the same brightness, instruction and source share one prediction,
    so each combination is computed only once.

    Parameters
    ----------
    theta : array, shape (len(spec.free_names),)
        Parameter vector theta.
    spec : ModelSpec
        The model.
    trial_data : dict of arrays, each of shape (n,)
        Trials from `data.to_arrays`. Uses "strength", "is_speed", "source_light".

    Returns
    -------
    p_light : array, shape (n,)
        Probability of the answer "light" for each trial, between 0 and 1.
    """
    rt = np.linspace(RT_MIN, RT_MAX, 461)[None, :]  # shape (1, 461)
    names = ("strength", "is_speed", "source_light")
    # cells: the distinct combinations, shape (n_cells, 3); which: trial -> cell, shape (n,)
    columns = np.column_stack([trial_data[n] for n in names])  # shape (n, 3)
    cells, which = np.unique(columns, axis=0, return_inverse=True)
    cell = {n: cells[:, [i]] for i, n in enumerate(names)}  # each of shape (n_cells, 1)
    cell |= {n: cell[n] > 0 for n in names[1:]}  # these two are yes/no
    # Densities of shape (n_cells, 461), summed over time: each of shape (n_cells,)
    dark, light = (
        trial_density(theta, spec, cell, rt=rt, light=np.full((len(cells), 1), answer)).sum(axis=1)
        for answer in (False, True)
    )
    return (light / (dark + light))[which.ravel()]


def score_answers(p_light, light):
    """How well predicted probabilities match the answers, ignoring response times.

    Not in the companion: a score on the answers alone, used to compare with the
    logistic regression of `baseline.py`, which predicts no times.

    Parameters
    ----------
    p_light : array, shape (n,)
        Predicted probability of "light" for each trial.
    light : array of bool, shape (n,)
        Observed answer: True for "light".

    Returns
    -------
    scores : dict
        "answer_log_likelihood"  float, sum over trials of log P(observed answer)
        "answers_predicted"      int, number of trials where the observed answer
                                 had probability above 1/2
    """
    p_given = np.where(light, p_light, 1.0 - p_light)  # probability of the actual answer
    return {
        "answer_log_likelihood": np.log(np.maximum(p_given, PROBABILITY_FLOOR)).sum(),
        "answers_predicted": int((p_given > 0.5).sum()),
    }


def held_out_scores(spec, trials, fold):
    """Fit without the sessions of fold k, then score those unseen sessions, person by person.

    Companion: equation (9), Section 4.1. For each person j this returns the inner
    sum of equation (9),
        sum over trials i of person j in fold k of log p_i(theta_hat_{j,-k}),
    where theta_hat_{j,-k} is fitted to all the other folds. Adding these sums over
    j and k and dividing by N gives the score.

    Parameters
    ----------
    spec : ModelSpec
        The model.
    trials : pandas.DataFrame
        Trials of one person j, or of everybody for a pooled model, from
        `data.load_trials`.
    fold : int
        The held-out fold k, from 0 to 4.

    Returns
    -------
    rows : list of dict, one per person in `trials`
        "person"                 id of person j
        "fold"                   k
        "n_trials"               number of trials of person j in fold k
        "log_likelihood"         sum of log p_i over those trials (equation (9))
        "answer_log_likelihood"  and "answers_predicted": see `score_answers`
    """
    theta_hat, _ = fit(spec, to_arrays(trials[trials["fold"] != fold]), n_starts=2)
    rows = []
    for person, test in trials[trials["fold"] == fold].groupby("id"):
        trial_data = to_arrays(test)
        rows.append(
            {
                "person": person,
                "fold": fold,
                "n_trials": len(test),
                "log_likelihood": log_likelihood(theta_hat, spec, trial_data),
                **score_answers(
                    probability_of_light(theta_hat, spec, trial_data), trial_data["light"]
                ),
            }
        )
    return rows
