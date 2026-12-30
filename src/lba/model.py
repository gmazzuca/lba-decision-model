"""The Linear Ballistic Accumulator (LBA): probabilities and simulation.

Companion document: Section 2 ("The model"), docs/companion.pdf.

The idea in one paragraph
-------------------------
Each possible answer has its own "accumulator". On every trial an accumulator
  1. starts at a random height      K ~ Uniform(0, A)
  2. rises in a straight line with  D ~ Normal(v, s^2)
  3. finishes when it reaches the threshold b, i.e. at time T = (b - K) / D.
The first accumulator to finish determines the answer. The response time is
r_t = t0 + min(T_w, T_l): the finishing time of the winner plus t0, the time spent
on seeing the stimulus and pressing the key.

Notation (same symbols as the companion)
----------------------------------------
    t        decision time, t = r_t - t0 (seconds)
    r_t      response time (seconds), called `rt` in the code
    v        mean drift of one accumulator
    v_w, v_l mean drifts of the winner and the loser, `v_win` and `v_lose`
    s        standard deviation of the drift
    A        highest possible starting point
    b        threshold, b > A
    t0       time not spent on deciding (seconds)
    f, F     density and distribution function of T, equations (1)-(2)
    g        density of the race, equation (4)

Shapes: every function here broadcasts with NumPy rules. Scalars and arrays can
be mixed, and the output has the broadcast shape of the inputs.

References
----------
- Brown & Heathcote (2008), Cognitive Psychology 57(3), 153-178.
- Terry et al. (2015), Journal of Mathematical Psychology 68-69, 49-58.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import ndtr  # standard normal distribution function Phi

_SQRT_2PI = float(np.sqrt(2.0 * np.pi))
_TINY = float(np.finfo(float).tiny)


def _validate_lba_params(s: ArrayLike, A: ArrayLike, b: ArrayLike) -> None:
    """Validate strictly positive drift noise, starting-point bound, and threshold gap."""
    s_arr = np.asarray(s, dtype=float)
    A_arr = np.asarray(A, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    if np.any(s_arr <= 0.0):
        raise ValueError("Drift standard deviation `s` must be strictly positive.")
    if np.any(A_arr <= 0.0):
        raise ValueError("Starting-point upper bound `A` must be strictly positive.")
    if np.any(b_arr <= A_arr):
        raise ValueError("Threshold `b` must be strictly greater than `A`.")


def _phi(z: NDArray[np.float64]) -> NDArray[np.float64]:
    """Standard normal density phi(z) = exp(-z^2 / 2) / sqrt(2 pi)."""
    return np.asarray(np.exp(-0.5 * z * z) / _SQRT_2PI, dtype=float)


def finishing_time_pdf_cdf(
    t: ArrayLike,
    v: ArrayLike,
    s: ArrayLike,
    A: ArrayLike,
    b: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Density f(t; v) and distribution F(t; v) of ONE accumulator's finishing time T.

    Companion: Proposition 1, equations (1) and (2), Section 2.1. With
        z_A = (b - A - t v) / (t s),        z_0 = (b - t v) / (t s),
    we have
        F(t; v) = 1 + [ (b - A - t v) Phi(z_A) - (b - t v) Phi(z_0)
                        + t s (phi(z_A) - phi(z_0)) ] / A                    (1)
        f(t; v) = [ v (Phi(z_0) - Phi(z_A)) + s (phi(z_A) - phi(z_0)) ] / A  (2)

    F does not reach 1 as t grows: with probability Phi(-v/s) the drift is
    negative and the accumulator never finishes (Remark 1).

    Parameters
    ----------
    t : float or array
        Decision time t = r_t - t0, in seconds. Must be positive.
    v : float or array, broadcastable with `t`
        Mean drift v of this accumulator. May differ from trial to trial.
    s : float or array, broadcastable with `t`
        Standard deviation s of the drift, s > 0.
    A : float or array, broadcastable with `t`
        Highest starting point A, A > 0.
    b : float or array, broadcastable with `t`
        Threshold b, b > A.

    Returns
    -------
    f : array, broadcast shape of the inputs
        Density f(t; v) of T, equation (2). Clipped below at 0.
    F : array, broadcast shape of the inputs
        Distribution function F(t; v) = P(T <= t), equation (1). Clipped to [0, 1].
    """
    _validate_lba_params(s, A, b)
    t_arr = np.asarray(t, dtype=float)
    v_arr = np.asarray(v, dtype=float)
    s_arr = np.asarray(s, dtype=float)
    A_arr = np.asarray(A, dtype=float)
    b_arr = np.asarray(b, dtype=float)

    ts = t_arr * s_arr
    z_A = (b_arr - A_arr - t_arr * v_arr) / ts  # standardised distance from highest start k = A
    z_0 = (b_arr - t_arr * v_arr) / ts  # standardised distance from lowest start k = 0
    Phi_A = np.asarray(ndtr(z_A), dtype=float)
    Phi_0 = np.asarray(ndtr(z_0), dtype=float)
    phi_A, phi_0 = _phi(z_A), _phi(z_0)

    f = (v_arr * (Phi_0 - Phi_A) + s_arr * (phi_A - phi_0)) / A_arr
    F = (
        1.0
        + ((b_arr - A_arr - t_arr * v_arr) * Phi_A - (b_arr - t_arr * v_arr) * Phi_0 + ts * (phi_A - phi_0))
        / A_arr
    )

    # Rounding can push values marginally outside their valid range.
    return np.asarray(np.maximum(f, 0.0), dtype=float), np.asarray(np.clip(F, 0.0, 1.0), dtype=float)


def race_pdf(
    rt: ArrayLike,
    v_win: ArrayLike,
    v_lose: ArrayLike,
    s: ArrayLike,
    A: ArrayLike,
    b: ArrayLike,
    t0: ArrayLike,
) -> NDArray[np.float64]:
    """Race density g(r_t): the winner w answers at time r_t, given that somebody finishes.

    Companion: equation (4), Section 2.2. With t = r_t - t0,
        g(r_t) = f(t; v_w) [1 - F(t; v_l)] / (1 - Phi(-v_w/s) Phi(-v_l/s))   if t > 0,
        g(r_t) = 0                                                          otherwise.

    Literature convention note
    --------------------------
    This uses untruncated normal drifts D ~ Normal(v, s^2) conditioned jointly on
    min(T_w, T_l) < infinity, matching `rtdists::dLBA(..., posdrift=FALSE)`.
    Dropping the denominator recovers the unnormalized form in Brown & Heathcote
    (2008, Eq. 3). By contrast, per-accumulator zero-truncated normal LBA
    (`rtdists` default `posdrift=TRUE`; Terry et al., 2015) divides each single
    accumulator's f and F by Phi(v/s) and drops the joint denominator. When mean
    drifts are negative, these variants are not algebraically equivalent.

    Parameters
    ----------
    rt : float or array
        Response time r_t, in seconds.
    v_win : float or array, broadcastable with `rt`
        Mean drift v_w of the accumulator of the observed answer (the winner).
    v_lose : float or array, broadcastable with `rt`
        Mean drift v_l of the other accumulator (the loser).
    s, A, b : float or array, broadcastable with `rt`
        Drift standard deviation s > 0, highest start A > 0, and threshold b > A.
    t0 : float or array, broadcastable with `rt`
        Time t0 not spent on deciding, in seconds.

    Returns
    -------
    g : array, broadcast shape of the inputs
        Density g(r_t) of equation (4), in 1/seconds. Zero where r_t <= t0.
    """
    _validate_lba_params(s, A, b)
    rt_arr = np.asarray(rt, dtype=float)
    t0_arr = np.asarray(t0, dtype=float)
    v_win_arr = np.asarray(v_win, dtype=float)
    v_lose_arr = np.asarray(v_lose, dtype=float)
    s_arr = np.asarray(s, dtype=float)

    t = rt_arr - t0_arr
    possible = t > 0.0  # nobody can answer before t0
    # Replace t <= 0 with 1.0 to preserve broadcast shapes without dividing by zero.
    t_safe = np.where(possible, t, 1.0)

    f_win, _ = finishing_time_pdf_cdf(t_safe, v_win_arr, s_arr, A, b)
    _, F_lose = finishing_time_pdf_cdf(t_safe, v_lose_arr, s_arr, A, b)
    p_fail_w = np.asarray(ndtr(-v_win_arr / s_arr), dtype=float)
    p_fail_l = np.asarray(ndtr(-v_lose_arr / s_arr), dtype=float)
    p_somebody_finishes = np.maximum(1.0 - p_fail_w * p_fail_l, _TINY)
    return np.asarray(np.where(possible, f_win * (1.0 - F_lose) / p_somebody_finishes, 0.0), dtype=float)


def simulate_race(
    v_first: ArrayLike,
    v_second: ArrayLike,
    s: float,
    A: float,
    b: ArrayLike,
    t0: ArrayLike,
    rng: np.random.Generator,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Draw random races between two accumulators, one race per trial.

    Companion: Section 2.2. For every trial we draw the starts K ~ Uniform(0, A)
    and drifts D ~ Normal(v, s^2) of both accumulators, compute the finishing
    times T = (b - K) / D (infinite when D <= 0), and record
    r_t = t0 + min(T_first, T_second). Trials where both drifts are negative are
    redrawn, which is the conditioning on min(T_w, T_l) < infinity used in
    `race_pdf`. The simulation therefore follows the density g of equation (4).

    Parameters
    ----------
    v_first : float or array, shape (n,)
        Mean drift of the first accumulator, one value per trial.
    v_second : float or array, broadcastable to shape (n,)
        Mean drift of the second accumulator.
    s : float
        Drift standard deviation s > 0 (one value for all trials).
    A : float
        Highest starting point A > 0 (one value for all trials).
    b : float or array, broadcastable to shape (n,)
        Threshold b, b > A.
    t0 : float or array, broadcastable to shape (n,)
        Time t0 not spent on deciding, in seconds.
    rng : numpy.random.Generator
        Source of randomness.

    Returns
    -------
    rt : array of float, shape (n,)
        Simulated response times r_t, in seconds.
    first_won : array of bool, shape (n,)
        True where the first accumulator finished first.
    """
    _validate_lba_params(s, A, b)
    v_first_arr, v_second_arr, b_arr, t0_arr = np.broadcast_arrays(
        *(np.atleast_1d(np.asarray(x, dtype=float)) for x in (v_first, v_second, b, t0))
    )
    n = v_first_arr.size
    rt = np.empty(n, dtype=float)
    first_won = np.empty(n, dtype=bool)
    todo = np.arange(n)  # trials that still need a race somebody finishes
    while todo.size:
        K = rng.uniform(0.0, A, size=(2, todo.size))
        D = rng.normal(np.stack([v_first_arr[todo], v_second_arr[todo]]), s)
        with np.errstate(divide="ignore"):
            T = np.where(D > 0.0, (b_arr[todo] - K) / D, np.inf)
        fastest = T.min(axis=0)
        finished = np.isfinite(fastest)
        done = todo[finished]
        rt[done] = t0_arr[done] + fastest[finished]
        first_won[done] = T[0, finished] < T[1, finished]
        todo = todo[~finished]
    return rt, first_won
