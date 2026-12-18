"""Linear Ballistic Accumulator models of fast two-choice decisions.

The mathematics is explained in docs/companion.pdf, and the docstrings use the
same symbols. Where each part lives:

    data.py      the experiment (Section 1): trials, x_i, r_{t,i}, folds
    model.py     one accumulator and the race (Sections 2.1-2.2): f, F, g
    fit.py       drift, lapses, likelihood, fitting, held-out score
                 (Sections 2.3-2.4, 3 and 4): v_light(x), p_i, l(theta)
    baseline.py  logistic regression on the answers only (not in the companion)
    plots.py     the figures
"""
