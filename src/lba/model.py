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

Reference: Brown & Heathcote (2008), Cognitive Psychology 57, 153-178.
"""

import numpy as np
from scipy.special import ndtr  # standard normal distribution function Phi

_SQRT_2PI = np.sqrt(2.0 * np.pi)


def _phi(z):
    """Standard normal density phi(z) = exp(-z^2 / 2) / sqrt(2 pi).

    Parameters
    ----------
    z : float or array, any shape

    Returns
    -------
    phi : float or array, same shape as `z`
    """
    return np.exp(-0.5 * z * z) / _SQRT_2PI


def finishing_time_pdf_cdf(t, v, s, A, b):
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
    ts = t * s
    z_A = (b - A - t * v) / ts  # standardised distance from the highest start k = A
    z_0 = (b - t * v) / ts  # standardised distance from the lowest start k = 0
    Phi_A, Phi_0 = ndtr(z_A), ndtr(z_0)
    phi_A, phi_0 = _phi(z_A), _phi(z_0)

    f = (v * (Phi_0 - Phi_A) + s * (phi_A - phi_0)) / A
    F = 1.0 + ((b - A - t * v) * Phi_A - (b - t * v) * Phi_0 + ts * (phi_A - phi_0)) / A

    # Rounding can push values marginally outside their valid range.
    # therefore we use maximum and clip to avoid that
    return np.maximum(f, 0.0), np.clip(F, 0.0, 1.0)


def race_pdf(rt, v_win, v_lose, s, A, b, t0):
    """Race density g(r_t): the winner w answers at time r_t, given that somebody finishes.

    Companion: equation (4), Section 2.2. With t = r_t - t0,
        g(r_t) = f(t; v_w) [1 - F(t; v_l)] / (1 - Phi(-v_w/s) Phi(-v_l/s))   if t > 0,
        g(r_t) = 0                                                          otherwise.
    The numerator says that the winner finishes at t while the loser is still
    running. The denominator is P(min(T_w, T_l) < infinity): a trial on which
    nobody ever finishes produces no answer, so it is never in the data.

    Parameters
    ----------
    rt : float or array
        Response time r_t, in seconds.
    v_win : float or array, broadcastable with `rt`
        Mean drift v_w of the accumulator of the observed answer (the winner).
    v_lose : float or array, broadcastable with `rt`
        Mean drift v_l of the other accumulator (the loser).
    s, A, b : float or array, broadcastable with `rt`
        Drift standard deviation s, highest start A and threshold b, shared by
        both accumulators.
    t0 : float or array, broadcastable with `rt`
        Time t0 not spent on deciding, in seconds.

    Returns
    -------
    g : array, broadcast shape of the inputs
        Density g(r_t) of equation (4), in 1/seconds. Zero where r_t <= t0.
    """
    t = np.asarray(rt, dtype=float) - t0
    possible = t > 0  # nobody can answer before t0
    # t_safe: same shape as t, with every t <= 0 replaced by 1.0. The formulas of
    # Proposition 1 hold only for t > 0 (and divide by zero at t = 0), so we give
    # them any positive time there; those entries are set to 0 on the last line.
    # We keep the full shape instead of selecting t[possible], which would flatten
    # the array and break broadcasting with v_win, e.g. (1, 461) times x (n_cells, 1).
    t_safe = np.where(possible, t, 1.0)

    f_win, _ = finishing_time_pdf_cdf(t_safe, v_win, s, A, b)  # f(t; v_w)
    _, F_lose = finishing_time_pdf_cdf(t_safe, v_lose, s, A, b)  # F(t; v_l)
    p_somebody_finishes = 1.0 - ndtr(-v_win / s) * ndtr(-v_lose / s)
    return np.where(possible, f_win * (1.0 - F_lose) / p_somebody_finishes, 0.0)


def simulate_race(v_first, v_second, s, A, b, t0, rng):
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
        Drift standard deviation s (one value for all trials).
    A : float
        Highest starting point A (one value for all trials).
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
    v_first, v_second, b, t0 = np.broadcast_arrays(
        *(np.atleast_1d(np.asarray(x, dtype=float)) for x in (v_first, v_second, b, t0))
    )
    n = v_first.size
    rt, first_won = np.empty(n), np.empty(n, dtype=bool)
    todo = np.arange(n)  # trials that still need a race somebody finishes
    while todo.size:
        K = rng.uniform(0.0, A, size=(2, todo.size))  # starting points, shape (2, len(todo))
        D = rng.normal(np.stack([v_first[todo], v_second[todo]]), s)  # drifts, same shape
        with np.errstate(divide="ignore"):
            T = np.where(D > 0, (b[todo] - K) / D, np.inf)  # finishing times, same shape
        fastest = T.min(axis=0)  # min(T_first, T_second), shape (len(todo),)
        finished = np.isfinite(fastest)
        done = todo[finished]
        rt[done] = t0[done] + fastest[finished]
        first_won[done] = T[0, finished] < T[1, finished]
        todo = todo[~finished]
    return rt, first_won
