"""Checks that the mathematics, the simulator and the fitting agree with each other."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtr

from lba.data import DATA_PATH, load_trials
from lba.fit import MODELS, drift_light, fit, trial_density, unpack
from lba.model import finishing_time_pdf_cdf, race_pdf, simulate_race

PARAMS = dict(s=0.25, A=0.3, b=0.5)


def test_pdf_is_the_derivative_of_the_cdf():
    t, h = np.linspace(0.1, 3.0, 50), 1e-5
    pdf, _ = finishing_time_pdf_cdf(t, 0.7, **PARAMS)
    upper = finishing_time_pdf_cdf(t + h, 0.7, **PARAMS)[1]
    lower = finishing_time_pdf_cdf(t - h, 0.7, **PARAMS)[1]
    np.testing.assert_allclose(pdf, (upper - lower) / (2 * h), atol=1e-5)


def test_cdf_tends_to_the_probability_of_a_positive_drift():
    _, cdf = finishing_time_pdf_cdf(1e7, 0.2, **PARAMS)
    assert cdf == pytest.approx(ndtr(0.2 / 0.25), abs=1e-5)


@pytest.mark.parametrize("v", [0.5, 0.8, 1.2])
def test_race_probabilities_sum_to_one(v):
    total = sum(
        quad(lambda t: float(race_pdf(t, a, 1 - a, t0=0.2, **PARAMS)), 0.2, np.inf, limit=300)[0]
        for a in (v, 1 - v)
    )
    assert total == pytest.approx(1.0, abs=1e-4)


def test_nothing_is_faster_than_t0():
    assert race_pdf(0.15, 0.7, 0.3, t0=0.2, **PARAMS) == 0.0


def test_simulator_matches_the_formula():
    rng = np.random.default_rng(0)
    n = 200_000
    rt, first = simulate_race(np.full(n, 0.7), np.full(n, 0.3), t0=0.2, rng=rng, **PARAMS)
    for upper in (0.6, 0.9, 1.5):
        exact = quad(lambda t: float(race_pdf(t, 0.7, 0.3, t0=0.2, **PARAMS)), 0.2, upper)[0]
        assert np.mean(first & (rt <= upper)) == pytest.approx(exact, abs=0.005)


@pytest.mark.skipif(not DATA_PATH.exists(), reason="data not downloaded yet")
def test_data_are_complete_and_folds_never_split_a_session():
    trials = load_trials()
    assert len(trials) == 23_848
    assert trials.groupby(["id", "session"])["fold"].nunique().max() == 1


def test_fitting_recovers_known_parameters():
    """Simulate one person with known parameters and check that we get them back."""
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
    d = {
        "strength": np.clip(np.round(rng.normal(16, 7, n)), 0, 32),
        "is_speed": np.arange(n) % 2 == 0,
        "rt": np.empty(n),
        "light": np.empty(n, dtype=bool),
        "source_light": np.zeros(n, dtype=bool),  # not used by this model
    }
    q = unpack(theta, spec, d["is_speed"])

    v = drift_light(q, d["strength"])
    for speed in (False, True):  # s and A are scalars inside the simulator
        i = d["is_speed"] == speed
        s, A, gap = (q[p][i][0] for p in ("s", "A", "gap"))
        d["rt"][i], d["light"][i] = simulate_race(v[i], 1 - v[i], s, A, A + gap, q["t0"], rng)
    lapse = rng.random(d["rt"].size) < q["p_guess"]
    d["rt"][lapse] = rng.uniform(0.2, 2.5, lapse.sum())
    d["light"][lapse] = rng.random(lapse.sum()) < 0.5

    estimate, ll = fit(spec, d, n_starts=2)
    assert ll >= np.log(trial_density(theta, spec, d)).sum()  # at least as good as the truth
    found = dict(zip(spec.free_names, estimate))
    assert found["t0"] == pytest.approx(0.12, abs=0.04)
    assert found["midpoint"] == pytest.approx(15.0, abs=0.4)
    for name in ("s[accuracy]", "s[speed]", "gap[speed]"):
        assert found[name] == pytest.approx(truth[name], rel=0.3)
