"""Checks that the mathematics, the simulator, data handling, plotting, and fitting agree.

Equation numbers refer to docs/companion.pdf. PARAMS holds s, A and b of
Section 2.1. Each test takes no input (or pytest fixtures) and passes if its
assertions hold.
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.special import ndtr

from lba import data as data_mod
from lba import plots
from lba.baseline import held_out_scores
from lba.data import DATA_PATH, RT_MAX, RT_MIN, load_trials, strength_bins, to_arrays
from lba.fit import (
    MODELS,
    drift_light,
    fit,
    log_likelihood,
    probability_of_light,
    trial_density,
    unpack,
)
from lba.model import finishing_time_pdf_cdf, race_pdf, simulate_race

PARAMS = dict(s=0.25, A=0.3, b=0.5)


def test_pdf_is_the_derivative_of_the_cdf() -> None:
    """f(t; v) of equation (2) equals the numerical derivative of F(t; v) of equation (1)."""
    t, h = np.linspace(0.1, 3.0, 50), 1e-5
    pdf, _ = finishing_time_pdf_cdf(t, 0.7, **PARAMS)
    upper = finishing_time_pdf_cdf(t + h, 0.7, **PARAMS)[1]
    lower = finishing_time_pdf_cdf(t - h, 0.7, **PARAMS)[1]
    np.testing.assert_allclose(pdf, (upper - lower) / (2 * h), atol=1e-5)


def test_cdf_tends_to_the_probability_of_a_positive_drift() -> None:
    """F(t; v) -> 1 - Phi(-v/s) as t grows: the accumulator may never finish (Remark 1)."""
    _, cdf = finishing_time_pdf_cdf(1e7, 0.2, **PARAMS)
    assert cdf == pytest.approx(ndtr(0.2 / 0.25), abs=1e-5)


@pytest.mark.parametrize("v", [0.5, 0.8, 1.2])
def test_race_probabilities_sum_to_one(v: float) -> None:
    """The race density g of equation (4), integrated over r_t and summed over answers, is 1."""
    total = sum(
        quad(lambda t: float(race_pdf(t, a, 1 - a, t0=0.2, **PARAMS)), 0.2, np.inf, limit=300)[0]
        for a in (v, 1 - v)
    )
    assert total == pytest.approx(1.0, abs=1e-4)


def test_nothing_is_faster_than_t0() -> None:
    """g(r_t) = 0 when r_t <= t0 (second case of equation (4))."""
    assert race_pdf(0.15, 0.7, 0.3, t0=0.2, **PARAMS) == 0.0


def test_model_parameter_validation_and_underflow_guard() -> None:
    """Invalid parameters raise ValueError and strongly negative drifts stay finite."""
    with pytest.raises(ValueError, match="s"):
        finishing_time_pdf_cdf(0.5, 0.7, s=0.0, A=0.3, b=0.5)
    with pytest.raises(ValueError, match="A"):
        finishing_time_pdf_cdf(0.5, 0.7, s=0.25, A=-0.1, b=0.5)
    with pytest.raises(ValueError, match="b"):
        race_pdf(0.5, 0.7, 0.3, s=0.25, A=0.5, b=0.5, t0=0.1)

    val = race_pdf(0.5, -10.0, -10.0, s=0.2, A=0.3, b=0.5, t0=0.1)
    assert np.isfinite(val)
    assert val >= 0.0


def test_simulator_matches_the_formula() -> None:
    """Simulated races give P(first wins, R <= r_t) equal to the integral of g, equation (4)."""
    rng = np.random.default_rng(0)
    n = 200_000
    rt, first = simulate_race(np.full(n, 0.7), np.full(n, 0.3), t0=0.2, rng=rng, **PARAMS)
    for upper in (0.6, 0.9, 1.5):
        exact = quad(lambda t: float(race_pdf(t, 0.7, 0.3, t0=0.2, **PARAMS)), 0.2, upper)[0]
        assert np.mean(first & (rt <= upper)) == pytest.approx(exact, abs=0.005)


@pytest.mark.skipif(not DATA_PATH.exists(), reason="data not downloaded yet")
def test_data_are_complete_and_folds_never_split_a_session() -> None:
    """N = 23,848 trials (Section 1), and every session lies in a single fold k (Section 4.3)."""
    trials = load_trials()
    assert len(trials) == 23_848
    assert trials.groupby(["id", "session"])["fold"].nunique().max() == 1


def test_data_helpers_and_checksum_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise to_arrays, strength_bins, resolve_data_path, and SHA-256 checking offline."""
    monkeypatch.setenv("LBA_DATA_DIR", str(tmp_path))
    assert data_mod.resolve_data_path() == tmp_path / "rr98.rda"

    df = pd.DataFrame(
        {
            "rt": [0.4, 0.8, 1.2],
            "strength": [0, 16, 32],
            "is_speed": [True, False, True],
            "correct": [True, False, True],
            "light": [False, True, True],
            "source": ["dark", "light", "light"],
        }
    )
    arr = to_arrays(df)
    assert arr["rt"].dtype == float
    assert arr["source_light"].tolist() == [False, True, True]
    assert strength_bins(df).tolist() == [1, 16, 31]

    # Mock download_data with matching and mismatched SHA-256
    payload = b"synthetic-rr98-bytes"
    expected_hash = hashlib.sha256(payload).hexdigest()

    class _FakeResp(io.BytesIO):
        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            self.close()

    monkeypatch.setattr(data_mod, "DATA_SHA256", expected_hash)
    monkeypatch.setattr(data_mod.urllib.request, "urlopen", lambda *a, **kw: _FakeResp(payload))
    out_file = data_mod.download_data(tmp_path / "sub" / "rr98.rda")
    assert out_file.read_bytes() == payload

    monkeypatch.setattr(data_mod, "DATA_SHA256", "0" * 64)
    with pytest.raises(RuntimeError, match="expected version"):
        data_mod.download_data(tmp_path / "bad.rda")


def test_all_model_specs_fixed_and_predicted_densities() -> None:
    """Exercise all 6 MODELS specs, fixed= constraints, and plots.predicted_densities offline."""
    rng = np.random.default_rng(7)
    n = 120
    strength = rng.integers(0, 33, size=n)
    is_speed = np.arange(n) % 2 == 0
    source_light = strength >= 16
    light = np.where(rng.random(n) < 0.85, source_light, ~source_light)
    rt = np.clip(rng.normal(0.55, 0.12, size=n), RT_MIN + 0.05, RT_MAX - 0.05)

    trials = pd.DataFrame(
        {
            "id": "s1",
            "session": 1,
            "instruction": np.where(is_speed, "speed", "accuracy"),
            "strength": strength,
            "source": np.where(source_light, "light", "dark"),
            "response": np.where(light, "light", "dark"),
            "rt": rt,
            "correct": light == source_light,
            "light": light,
            "is_speed": is_speed,
            "fold": 0,
        }
    )
    td = to_arrays(trials)

    param_rows = []
    for name, spec in MODELS.items():
        fixed = {"t0": 0.15} if "t0" in spec.free_names else None
        theta_hat, ll = fit(spec, td, n_starts=1, fixed=fixed, seed=0)
        assert len(theta_hat) == len(spec.free_names)
        assert np.isfinite(ll)
        assert ll == pytest.approx(log_likelihood(theta_hat, spec, td), abs=1e-6)
        if fixed is not None:
            assert theta_hat[spec.free_names.index("t0")] == pytest.approx(0.15)
        who = "all" if spec.pooled else "s1"
        for pname, val in zip(spec.free_names, theta_hat):
            param_rows.append({"model": name, "person": who, "parameter": pname, "value": float(val)})

    # Verify indicator turns lapse density to 0 outside [RT_MIN, RT_MAX]
    spec_ev = MODELS["+ evidence"]
    theta_ev = [r["value"] for r in param_rows if r["model"] == "+ evidence"]
    out_of_window = trial_density(theta_ev, spec_ev, td, rt=np.full(n, 0.05))
    assert np.all(out_of_window == 0.0)

    # Verify plots.predicted_densities integrates to 1 over [RT_MIN, RT_MAX]
    params_df = pd.DataFrame(param_rows)
    density = plots.predicted_densities(trials, params_df, "+ evidence")
    assert density.shape == (2, plots.RT_GRID.size)
    assert density.sum() * plots.RT_STEP == pytest.approx(1.0, abs=1e-6)

    # Verify t0 upper-bound guard does not invert bounds when an RT is below BOUNDS['t0'][0]
    fast_td = dict(td)
    fast_td["rt"] = np.full(n, 0.005)
    theta_fast, _ = fit(MODELS["original"], fast_td, n_starts=1, seed=0)
    assert np.all(np.isfinite(theta_fast))


def test_probability_of_light_matches_the_simulator() -> None:
    """`probability_of_light` agrees with the share of "light" answers in simulated races."""
    spec = MODELS["+ evidence"]
    theta = np.array(
        [0.0, 0.3, 1.0, 0.7, 15.0, 2.2, 0.30, 0.12, 0.28, 0.09, 0.25, 0.11, 0.12, 1e-4]
    )
    trial_data = {
        "strength": np.array([18.0, 13.0]),
        "is_speed": np.array([False, True]),
        "source_light": np.array([True, True]),
    }
    predicted = probability_of_light(theta, spec, trial_data)
    params, n = unpack(theta, spec, trial_data["is_speed"]), 200_000
    v = drift_light(params, trial_data["strength"])
    for i in range(2):
        s_i = float(np.asarray(params["s"])[i])
        A_i = float(np.asarray(params["A"])[i])
        gap_i = float(np.asarray(params["gap"])[i])
        t0_val = float(params["t0"])
        rng = np.random.default_rng(i)
        rt, light = simulate_race(np.full(n, v[i]), 1 - v[i], s_i, A_i, A_i + gap_i, t0_val, rng)
        seen = (rt >= RT_MIN) & (rt <= RT_MAX)
        assert light[seen].mean() == pytest.approx(predicted[i], abs=0.005)


def test_baseline_scores_as_well_as_the_truth_on_its_own_data() -> None:
    """Answers made by a logistic curve: the fitted one should score nearly as well as the truth."""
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


def test_fitting_recovers_known_parameters() -> None:
    """Simulate one person with known parameters and check that `fit` recovers key ones."""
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
    n = 8_000
    trial_data = {
        "strength": np.clip(np.round(rng.normal(16, 7, n)), 0, 32),
        "is_speed": np.arange(n) % 2 == 0,
        "rt": np.empty(n),
        "light": np.empty(n, dtype=bool),
        "source_light": np.zeros(n, dtype=bool),
    }
    params = unpack(theta, spec, trial_data["is_speed"])

    v = drift_light(params, trial_data["strength"])
    for speed in (False, True):
        i = trial_data["is_speed"] == speed
        s_i = float(np.asarray(params["s"])[i][0])
        A_i = float(np.asarray(params["A"])[i][0])
        gap_i = float(np.asarray(params["gap"])[i][0])
        t0_val = float(params["t0"])
        rt, light = simulate_race(v[i], 1 - v[i], s_i, A_i, A_i + gap_i, t0_val, rng)
        trial_data["rt"][i], trial_data["light"][i] = rt, light
    lapse = rng.random(trial_data["rt"].size) < float(params["p_guess"])
    trial_data["rt"][lapse] = rng.uniform(0.2, 2.5, lapse.sum())
    trial_data["light"][lapse] = rng.random(lapse.sum()) < 0.5

    estimate, ll = fit(spec, trial_data, n_starts=2)
    assert ll >= np.log(trial_density(theta, spec, trial_data)).sum()
    found = dict(zip(spec.free_names, estimate))
    assert found["t0"] == pytest.approx(0.12, abs=0.04)
    assert found["midpoint"] == pytest.approx(15.0, abs=0.4)
    for name in ("s[accuracy]", "s[speed]", "gap[speed]"):
        assert found[name] == pytest.approx(truth[name], rel=0.3)
