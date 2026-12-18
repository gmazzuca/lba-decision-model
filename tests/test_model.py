"""Checks that the mathematics, the simulator and the fitting agree with each other.

Equation numbers refer to docs/companion.pdf. PARAMS holds s, A and b of
Section 2.1. Each test takes no input and passes if its assertions hold.
"""

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.special import ndtr

from lba.baseline import held_out_scores
from lba.data import DATA_PATH, RT_MAX, RT_MIN, load_trials
from lba.fit import MODELS, drift_light, fit, probability_of_light, trial_density, unpack
from lba.model import finishing_time_pdf_cdf, race_pdf, simulate_race

PARAMS = dict(s=0.25, A=0.3, b=0.5)


def test_pdf_is_the_derivative_of_the_cdf():
    """f(t; v) of equation (2) equals the numerical derivative of F(t; v) of equation (1)."""
    t, h = np.linspace(0.1, 3.0, 50), 1e-5
    pdf, _ = finishing_time_pdf_cdf(t, 0.7, **PARAMS)
    upper = finishing_time_pdf_cdf(t + h, 0.7, **PARAMS)[1]
    lower = finishing_time_pdf_cdf(t - h, 0.7, **PARAMS)[1]
    np.testing.assert_allclose(pdf, (upper - lower) / (2 * h), atol=1e-5)


def test_cdf_tends_to_the_probability_of_a_positive_drift():
    """F(t; v) -> 1 - Phi(-v/s) as t grows: the accumulator may never finish (Remark 1)."""
    _, cdf = finishing_time_pdf_cdf(1e7, 0.2, **PARAMS)
    assert cdf == pytest.approx(ndtr(0.2 / 0.25), abs=1e-5)


@pytest.mark.parametrize("v", [0.5, 0.8, 1.2])
def test_race_probabilities_sum_to_one(v):
    """The race density g of equation (4), integrated over r_t and summed over answers, is 1."""
    total = sum(
        quad(lambda t: float(race_pdf(t, a, 1 - a, t0=0.2, **PARAMS)), 0.2, np.inf, limit=300)[0]
        for a in (v, 1 - v)
    )
    assert total == pytest.approx(1.0, abs=1e-4)


def test_nothing_is_faster_than_t0():
    """g(r_t) = 0 when r_t <= t0 (second case of equation (4))."""
    assert race_pdf(0.15, 0.7, 0.3, t0=0.2, **PARAMS) == 0.0


def test_simulator_matches_the_formula():
    """Simulated races give P(first wins, R <= r_t) equal to the integral of g, equation (4)."""
    rng = np.random.default_rng(0)
    n = 200_000
    rt, first = simulate_race(np.full(n, 0.7), np.full(n, 0.3), t0=0.2, rng=rng, **PARAMS)
    for upper in (0.6, 0.9, 1.5):
        exact = quad(lambda t: float(race_pdf(t, 0.7, 0.3, t0=0.2, **PARAMS)), 0.2, upper)[0]
        assert np.mean(first & (rt <= upper)) == pytest.approx(exact, abs=0.005)


@pytest.mark.skipif(not DATA_PATH.exists(), reason="data not downloaded yet")
def test_data_are_complete_and_folds_never_split_a_session():
    """N = 23,848 trials (Section 1), and every session lies in a single fold k (Section 4.3)."""
    trials = load_trials()
    assert len(trials) == 23_848
    assert trials.groupby(["id", "session"])["fold"].nunique().max() == 1


def test_probability_of_light_matches_the_simulator():
    """`probability_of_light` agrees with the share of "light" answers in simulated races.

    theta is a 14-entry parameter vector of "+ evidence" (Table 1) and trial_data holds
    two trials (brightness 18 with accuracy, 13 with speed).
    """
    spec = MODELS["+ evidence"]
    theta = np.array(  # in the order of spec.free_names, with almost no lapses
        [0.0, 0.3, 1.0, 0.7, 15.0, 2.2, 0.30, 0.12, 0.28, 0.09, 0.25, 0.11, 0.12, 1e-4]
    )
    trial_data = {
        "strength": np.array([18.0, 13.0]),
        "is_speed": np.array([False, True]),
        "source_light": np.array([True, True]),  # not used by this model
    }
    predicted = probability_of_light(theta, spec, trial_data)
    params, n = unpack(theta, spec, trial_data["is_speed"]), 200_000
    v = drift_light(params, trial_data["strength"])
    for i in range(2):
        s, A, gap = (params[name][i] for name in ("s", "A", "gap"))
        rng = np.random.default_rng(i)
        rt, light = simulate_race(np.full(n, v[i]), 1 - v[i], s, A, A + gap, params["t0"], rng)
        seen = (rt >= RT_MIN) & (rt <= RT_MAX)
        assert light[seen].mean() == pytest.approx(predicted[i], abs=0.005)


def test_baseline_scores_as_well_as_the_truth_on_its_own_data():
    """Answers made by a logistic curve: the fitted one should score nearly as well as the truth.

    Simulates n = 20,000 answers with P(light) = 1 / (1 + exp(-(x - 16) / scale)),
    fits the baseline without fold 0, and compares its held-out
    answer_log_likelihood on fold 0 with that of the true probabilities.
    """
    rng = np.random.default_rng(0)
    n = 20_000
    strength, is_speed = rng.integers(0, 33, n), rng.random(n) < 0.5
    p = 1 / (1 + np.exp(-(strength - 16) / np.where(is_speed, 5.0, 2.0)))
    light = rng.random(n) < p
    trials = pd.DataFrame(
        {"id": "x", "rt": 0.5, "strength": strength, "is_speed": is_speed, "light": light,
         "correct": True, "source": "light", "fold": np.arange(n) % 5}
    )  # fmt: skip
    row = held_out_scores(trials, fold=0)
    test = trials["fold"] == 0
    truth = np.log(np.where(light, p, 1 - p))[test].sum()
    assert row["n_trials"] == test.sum()
    assert row["answer_log_likelihood"] == pytest.approx(truth, abs=10)


def test_fitting_recovers_known_parameters():
    """Simulate one person with known parameters and check that `fit` gets them back.

    The true theta of "+ evidence" (Table 1) generates n = 8,000 trials with
    lapse probability epsilon = 0.01 (equation (6)). The fit must reach at least
    the log-likelihood l(theta) of the truth (equation (7)) and recover t0, m,
    s and b - A.
    """
    spec = MODELS["+ evidence"]
    truth = {
        "v_black[accuracy]": 0.0, "v_black[speed]": 0.3,
        "v_white[accuracy]": 1.0, "v_white[speed]": 0.7,
        "midpoint": 15.0, "width": 2.2,
        "s[accuracy]": 0.30, "s[speed]": 0.12,
        "A[accuracy]": 0.28, "A[speed]": 0.09,
        "gap[accuracy]": 0.25, "gap[speed]": 0.11,
        "t0": 0.12, "p_guess": 0.01,
    }  # fmt: skip
    theta = np.array([truth[n] for n in spec.free_names])
    rng = np.random.default_rng(3)
    n = 8_000  # about as many trials as one real person
    trial_data = {
        "strength": np.clip(np.round(rng.normal(16, 7, n)), 0, 32),
        "is_speed": np.arange(n) % 2 == 0,
        "rt": np.empty(n),
        "light": np.empty(n, dtype=bool),
        "source_light": np.zeros(n, dtype=bool),  # not used by this model
    }
    params = unpack(theta, spec, trial_data["is_speed"])

    v = drift_light(params, trial_data["strength"])
    for speed in (False, True):  # s and A are scalars inside the simulator
        i = trial_data["is_speed"] == speed
        s, A, gap = (params[p][i][0] for p in ("s", "A", "gap"))
        rt, light = simulate_race(v[i], 1 - v[i], s, A, A + gap, params["t0"], rng)
        trial_data["rt"][i], trial_data["light"][i] = rt, light
    lapse = rng.random(trial_data["rt"].size) < params["p_guess"]
    trial_data["rt"][lapse] = rng.uniform(0.2, 2.5, lapse.sum())
    trial_data["light"][lapse] = rng.random(lapse.sum()) < 0.5

    estimate, ll = fit(spec, trial_data, n_starts=2)
    # At least as good as the truth:
    assert ll >= np.log(trial_density(theta, spec, trial_data)).sum()
    found = dict(zip(spec.free_names, estimate))
    assert found["t0"] == pytest.approx(0.12, abs=0.04)
    assert found["midpoint"] == pytest.approx(15.0, abs=0.4)
    for name in ("s[accuracy]", "s[speed]", "gap[speed]"):
        assert found[name] == pytest.approx(truth[name], rel=0.3)
