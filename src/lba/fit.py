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

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize
from scipy.special import expit  # logistic function 1 / (1 + exp(-z))

from .data import RT_MAX, RT_MIN, to_arrays
from .model import race_pdf

# Parameter: (lower bound, upper bound, starting guess). Companion symbol in brackets.
BOUNDS: dict[str, tuple[float, float, float]] = {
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
    parameters: tuple[str, ...]
    by_instruction: tuple[str, ...]
    pooled: bool = False

    @property
    def free_names(self) -> list[str]:
        """Names of the entries of theta, in order."""
        names: list[str] = []
        for p in self.parameters:
            names += [f"{p}[accuracy]", f"{p}[speed]"] if p in self.by_instruction else [p]
        return names


_BASIC = ("v_correct", "s", "A", "gap", "t0")
_STIMULUS = ("v_black", "v_white", "midpoint", "width", "s", "A", "gap", "t0", "p_guess")

MODELS: dict[str, ModelSpec] = {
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


def unpack(
    theta: ArrayLike,
    spec: ModelSpec,
    is_speed: ArrayLike,
) -> dict[str, float | NDArray[np.float64]]:
    """Turn the flat vector theta into a dictionary `params` of parameters by name.

    A parameter with separate speed and accuracy values (Table 1, "Values" = 2)
    becomes an array that holds, for each trial, the value of that trial's
    instruction. The others stay single numbers.
    """
    theta_arr = np.asarray(theta, dtype=float)
    is_speed_arr = np.asarray(is_speed, dtype=bool)
    values = {name: float(val) for name, val in zip(spec.free_names, theta_arr)}
    return {
        p: (
            np.asarray(np.where(is_speed_arr, values[f"{p}[speed]"], values[f"{p}[accuracy]"]), dtype=float)
            if p in spec.by_instruction
            else values[p]
        )
        for p in spec.parameters
    }


def drift_light(
    params: Mapping[str, float | NDArray[np.float64]],
    strength: ArrayLike,
) -> NDArray[np.float64]:
    """Mean drift v_light(x) of the "light" accumulator for a square of brightness x.

    Companion: equation (5), Section 2.3,
        v_light(x) = v_black + (v_white - v_black) / (1 + exp(-(x - m) / lambda)),
    and the "dark" accumulator has v_dark(x) = 1 - v_light(x).
    """
    strength_arr = np.asarray(strength, dtype=float)
    if "v_bin0" in params:
        which_bin = strength_arr.astype(int) // 3
        return np.asarray(np.choose(which_bin, [params[name] for name in _BIN_DRIFTS]), dtype=float)
    scaled = (strength_arr - params["midpoint"]) / params["width"]
    return np.asarray(
        params["v_black"] + (params["v_white"] - params["v_black"]) * expit(scaled),
        dtype=float,
    )


def trial_density(
    theta: ArrayLike,
    spec: ModelSpec,
    trial_data: Mapping[str, NDArray[Any]],
    rt: ArrayLike | None = None,
    light: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Density p_i of each trial's observed answer and response time under the model.

    Companion: equation (6), Section 2.4,
        p_i = (1 - epsilon) g(r_{t,i}) + epsilon * 1_{[0.2, 2.5]}(r_{t,i}) / (2 (2.5 - 0.2)),
    where g is the race density of equation (4) evaluated untruncated on the
    [RT_MIN, RT_MAX]-filtered dataset (Ratcliff & Tuerlinckx, 2002).
    """
    rt_arr = np.asarray(trial_data["rt"] if rt is None else rt, dtype=float)
    light_arr = np.asarray(trial_data["light"] if light is None else light, dtype=bool)
    params = unpack(theta, spec, trial_data["is_speed"])

    if "v_correct" in params:
        chosen_is_first = light_arr == trial_data["source_light"]
        v_first: float | NDArray[np.float64] = params["v_correct"]
    else:
        chosen_is_first = light_arr
        v_first = drift_light(params, trial_data["strength"])
    v_w = np.where(chosen_is_first, v_first, 1.0 - v_first)
    v_l = 1.0 - v_w
    b = params["A"] + params["gap"]

    g = race_pdf(rt_arr, v_w, v_l, params["s"], params["A"], b, params["t0"])
    if "p_guess" not in params:
        return g
    epsilon = params["p_guess"]
    in_window = (rt_arr >= RT_MIN) & (rt_arr <= RT_MAX)
    lapse_density = np.where(in_window, 0.5 / (RT_MAX - RT_MIN), 0.0)
    return np.asarray((1.0 - epsilon) * g + epsilon * lapse_density, dtype=float)


def log_likelihood(
    theta: ArrayLike,
    spec: ModelSpec,
    trial_data: Mapping[str, NDArray[Any]],
) -> float:
    """Log-likelihood l(theta) of the trials in `trial_data`, equation (7)."""
    p = trial_density(theta, spec, trial_data)
    return float(np.log(np.maximum(p, PROBABILITY_FLOOR)).sum())


def fit(
    spec: ModelSpec,
    trial_data: Mapping[str, NDArray[Any]],
    n_starts: int = 3,
    fixed: Mapping[str, float] | None = None,
    seed: int = 0,
) -> tuple[NDArray[np.float64], float]:
    """Maximum likelihood estimate theta_hat = argmax_theta l(theta), equation (7).

    Companion: Section 3.2. Emits a RuntimeWarning if the best L-BFGS-B start
    does not report convergence (`OptimizeResult.success is False`).
    """
    fixed_map = dict(fixed) if fixed is not None else {}
    n = int(trial_data["rt"].size)
    low_list: list[float] = []
    high_list: list[float] = []
    start_list: list[float] = []
    min_rt = float(trial_data["rt"].min())
    for name in spec.free_names:
        lo, hi, x0 = BOUNDS[name.split("[")[0]]
        if name.startswith("t0") and "p_guess" not in spec.parameters:
            hi = max(lo, min_rt - 1e-3)  # without lapses, no response may beat t0
            x0 = min(x0, hi)
        if name in fixed_map:
            lo = hi = x0 = float(fixed_map[name])
        low_list.append(lo)
        high_list.append(hi)
        start_list.append(x0)
    low = np.asarray(low_list, dtype=float)
    high = np.asarray(high_list, dtype=float)
    start = np.asarray(start_list, dtype=float)
    span = high - low

    def loss(u: NDArray[np.float64]) -> float:
        return -log_likelihood(low + u * span, spec, trial_data) / n

    rng = np.random.default_rng(seed)
    u_start = (start - low) / np.where(span > 0.0, span, 1.0)
    if n_starts < 1:
        raise ValueError("n_starts must be at least 1")
    results = []
    for i in range(n_starts):
        jitter: float | NDArray[np.float64] = rng.normal(0.0, 0.06, start.size) if i else 0.0
        results.append(
            minimize(
                loss,
                np.clip(u_start + jitter, 0.005, 0.995),
                method="L-BFGS-B",
                bounds=[(0.0, 1.0)] * start.size,
                options={"maxiter": 500, "maxfun": 20_000, "ftol": 1e-10},
            )
        )
    best = min(results, key=lambda result: float(result.fun))
    if not best.success:
        warnings.warn(
            f"L-BFGS-B did not report convergence for model {spec.name!r}: {best.message}",
            RuntimeWarning,
            stacklevel=2,
        )
    theta_hat = np.asarray(low + best.x * span, dtype=float)
    l_hat = float(-best.fun * n)
    return theta_hat, l_hat


def probability_of_light(
    theta: ArrayLike,
    spec: ModelSpec,
    trial_data: Mapping[str, NDArray[Any]],
) -> NDArray[np.float64]:
    """Predicted probability that each trial is answered "light", renormalised over [RT_MIN, RT_MAX]."""
    rt = np.linspace(RT_MIN, RT_MAX, 461)[None, :]  # shape (1, 461)
    names = ("strength", "is_speed", "source_light")
    columns = np.column_stack([trial_data[n] for n in names])
    cells, which = np.unique(columns, axis=0, return_inverse=True)
    cell: dict[str, NDArray[Any]] = {n: cells[:, [i]] for i, n in enumerate(names)}
    cell |= {n: cell[n] > 0 for n in names[1:]}
    dark, light = (
        trial_density(theta, spec, cell, rt=rt, light=np.full((len(cells), 1), answer)).sum(axis=1)
        for answer in (False, True)
    )
    return np.asarray((light / (dark + light))[which.ravel()], dtype=float)


def score_answers(p_light: ArrayLike, light: ArrayLike) -> dict[str, float | int]:
    """How well predicted probabilities match the answers, ignoring response times."""
    p_light_arr = np.asarray(p_light, dtype=float)
    light_arr = np.asarray(light, dtype=bool)
    p_given = np.where(light_arr, p_light_arr, 1.0 - p_light_arr)
    return {
        "answer_log_likelihood": float(np.log(np.maximum(p_given, PROBABILITY_FLOOR)).sum()),
        "answers_predicted": int((p_given > 0.5).sum()),
    }


def held_out_scores(spec: ModelSpec, trials: pd.DataFrame, fold: int) -> list[dict[str, Any]]:
    """Fit without the sessions of fold k, then score those unseen sessions, person by person."""
    theta_hat, _ = fit(spec, to_arrays(trials[trials["fold"] != fold]), n_starts=2)
    rows: list[dict[str, Any]] = []
    for person, test in trials[trials["fold"] == fold].groupby("id"):
        trial_data = to_arrays(test)
        rows.append(
            {
                "person": str(person),
                "fold": fold,
                "n_trials": len(test),
                "log_likelihood": log_likelihood(theta_hat, spec, trial_data),
                **score_answers(
                    probability_of_light(theta_hat, spec, trial_data), trial_data["light"]
                ),
            }
        )
    return rows
