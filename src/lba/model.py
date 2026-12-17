"""The Linear Ballistic Accumulator (LBA): probabilities and simulation.

The idea in one paragraph
-------------------------
Each possible answer has its own "accumulator". On every trial an accumulator
  1. starts at a random height      k ~ Uniform(0, A)
  2. rises in a straight line with  d ~ Normal(v, s)
  3. finishes when it reaches the threshold b, i.e. after (b - k) / d seconds.
The first accumulator to finish determines the answer. The response time is its
finishing time plus t0, the time spent on seeing the stimulus and pressing the key.

Reference: Brown & Heathcote (2008), Cognitive Psychology 57, 153-178.
"""

import numpy as np
from scipy.special import ndtr  # standard normal CDF

_SQRT_2PI = np.sqrt(2.0 * np.pi)


def _phi(x):
    """Standard normal density."""
    return np.exp(-0.5 * x * x) / _SQRT_2PI


def finishing_time_pdf_cdf(t, v, s, A, b):
    """Density f(t) and distribution F(t) of ONE accumulator's finishing time.

    All arguments broadcast, so `v` and `b` may differ from trial to trial.
    `t` is decision time (response time minus t0) and must be positive.

    F does not reach 1 as t grows: with probability Phi(-v/s) the drift is
    negative and the accumulator never finishes.
    """
    ts = t * s
    z_top = (b - A - t * v) / ts  # standardised distance when starting at k = A
    z_bottom = (b - t * v) / ts  # standardised distance when starting at k = 0
    Phi_top, Phi_bottom = ndtr(z_top), ndtr(z_bottom)
    phi_top, phi_bottom = _phi(z_top), _phi(z_bottom)

    pdf = (v * (Phi_bottom - Phi_top) + s * (phi_top - phi_bottom)) / A
    cdf = 1.0 + (
        (b - A - t * v) * Phi_top - (b - t * v) * Phi_bottom + ts * (phi_top - phi_bottom)
    ) / A

    # Rounding can push values marginally outside their valid range.
    return np.maximum(pdf, 0.0), np.clip(cdf, 0.0, 1.0)


def race_pdf(rt, v_win, v_lose, s, A, b, t0):
    """Joint density of "this accumulator won" and "the response took rt seconds".

    The winner must finish exactly at t = rt - t0 while the loser is still running:
        f_win(t) * (1 - F_lose(t))

    We divide by P(at least one drift is positive), because a trial on which
    nobody ever finishes produces no response and so never appears in the data.
    """
    t = np.asarray(rt, dtype=float) - t0
    possible = t > 0  # a response cannot be faster than t0
    t_safe = np.where(possible, t, 1.0)  # placeholder that avoids dividing by zero

    f_win, _ = finishing_time_pdf_cdf(t_safe, v_win, s, A, b)
    _, F_lose = finishing_time_pdf_cdf(t_safe, v_lose, s, A, b)
    p_response = 1.0 - ndtr(-v_win / s) * ndtr(-v_lose / s)
    return np.where(possible, f_win * (1.0 - F_lose) / p_response, 0.0)


def simulate_race(v_first, v_second, s, A, b, t0, rng):
    """Simulate one race per entry of `v_first` / `v_second`.

    Returns (rt, first_won). Trials where both drifts are negative are redrawn,
    which matches the normalisation used in `race_pdf`.
    """
    v_first, v_second, b, t0 = np.broadcast_arrays(
        *(np.atleast_1d(np.asarray(x, dtype=float)) for x in (v_first, v_second, b, t0))
    )
    n = v_first.size
    rt, first_won = np.empty(n), np.empty(n, dtype=bool)
    todo = np.arange(n)
    while todo.size:
        start = rng.uniform(0.0, A, size=(2, todo.size))
        drift = rng.normal(np.stack([v_first[todo], v_second[todo]]), s)
        with np.errstate(divide="ignore"):
            time = np.where(drift > 0, (b[todo] - start) / drift, np.inf)
        fastest = time.min(axis=0)
        finished = np.isfinite(fastest)
        done = todo[finished]
        rt[done] = t0[done] + fastest[finished]
        first_won[done] = time[0, finished] < time[1, finished]
        todo = todo[~finished]
    return rt, first_won
