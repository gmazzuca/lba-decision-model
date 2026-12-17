"""Fit every model, score it on unseen sessions, and draw the figures.

    python scripts/run_analysis.py              # everything
    python scripts/run_analysis.py --figures    # redraw figures from saved results
"""

import os

# One thread per process: we already run many fits side by side.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from lba import baseline, plots
from lba.data import N_FOLDS, load_trials, to_arrays
from lba.fit import MODELS, fit, held_out_scores

ROOT = Path(__file__).resolve().parents[1]
RESULTS, FIGURES = ROOT / "results", ROOT / "figures"
BASELINE = "logistic regression"
T0_GRID = np.round(np.arange(0.02, 0.24, 0.02), 2)

TRIALS = load_trials()  # at module level so that worker processes have it too


def groups(spec):
    """Who gets a separate fit: everybody together, or each person alone."""
    return ["all"] if spec.pooled else sorted(TRIALS["id"].unique())


def subset(who):
    return TRIALS if who == "all" else TRIALS[TRIALS["id"] == who]


def run_job(job):
    """One independent piece of work, so that everything can run in parallel."""
    kind, model, who, value = job
    trials = subset(who)
    if kind == "baseline":
        return [baseline.held_out_scores(trials, value)]
    spec = MODELS[model]
    if kind == "fit":
        return fit(spec, to_arrays(trials), n_starts=4)
    if kind == "fold":
        return held_out_scores(spec, trials, value)
    return fit(spec, to_arrays(trials), n_starts=2, fixed={"t0": value})[1]  # "profile"


def analyse():
    jobs = []
    for name, spec in MODELS.items():
        for who in groups(spec):
            jobs.append(("fit", name, who, None))
            jobs += [("fold", name, who, k) for k in range(N_FOLDS)]
    people = sorted(TRIALS["id"].unique())
    jobs += [("baseline", BASELINE, who, k) for who in people for k in range(N_FOLDS)]
    # How much worse does the fit get when t0 is forced to a given value?
    for name in ("+ stimulus", "+ evidence"):
        for who in groups(MODELS[name]):
            jobs += [("profile", name, who, t0) for t0 in T0_GRID]

    with ProcessPoolExecutor() as pool:
        done = dict(zip(jobs, pool.map(run_job, jobs)))

    by_fold = pd.DataFrame(
        [{"model": j[1], **row} for j in jobs if j[0] in ("fold", "baseline") for row in done[j]]
    )
    n = len(TRIALS)
    comparison, parameters = [], []
    for name, spec in MODELS.items():
        fits = {who: done["fit", name, who, None] for who in groups(spec)}
        k = sum(len(theta) for theta, _ in fits.values())
        total = sum(ll for _, ll in fits.values())
        held_out = by_fold.loc[by_fold["model"] == name, "log_likelihood"].sum()
        comparison.append(
            {
                "model": name,
                "n_parameters": k,
                "log_likelihood": total,
                "bic": k * np.log(n) - 2 * total,
                "held_out_per_trial": held_out / n,
            }
        )
        for who, (theta, _) in fits.items():
            parameters += [
                {"model": name, "person": who, "parameter": p, "value": v}
                for p, v in zip(spec.free_names, theta)
            ]
    profile = [
        {"model": j[1], "person": j[2], "t0": j[3], "log_likelihood": ll}
        for j, ll in done.items()
        if j[0] == "profile"
    ]

    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(comparison).round(5).to_csv(RESULTS / "model_comparison.csv", index=False)
    by_fold.round(3).to_csv(RESULTS / "held_out_by_fold.csv", index=False)
    pd.DataFrame(parameters).round(6).to_csv(RESULTS / "parameters.csv", index=False)
    pd.DataFrame(profile).round(3).to_csv(RESULTS / "t0_profile.csv", index=False)


def report():
    """Print the numbers quoted in the README."""
    print(pd.read_csv(RESULTS / "model_comparison.csv").to_string(index=False))
    by_fold = pd.read_csv(RESULTS / "held_out_by_fold.csv")
    per_trial = by_fold["log_likelihood"] / by_fold["n_trials"]
    score = by_fold.assign(score=per_trial).pivot(
        index=["person", "fold"], columns="model", values="score"
    )
    print("\nFolds in which '+ evidence' predicts better, out of", len(score))
    for name in MODELS:
        if name != "+ evidence":
            print(f"  than {name:12s} {(score['+ evidence'] > score[name]).sum()}")

    columns = ["answer_log_likelihood", "answers_predicted"]
    total = by_fold.groupby("model")[["n_trials", *columns]].sum()
    print("\nPredicting only the answer, on unseen sessions (per trial)")
    print(total[columns].div(total["n_trials"], axis=0).round(4).to_string())


def draw():
    FIGURES.mkdir(exist_ok=True)
    comparison = pd.read_csv(RESULTS / "model_comparison.csv")
    parameters = pd.read_csv(RESULTS / "parameters.csv")
    profile = pd.read_csv(RESULTS / "t0_profile.csv")
    plots.model_comparison(comparison, FIGURES / "model_comparison.png")
    plots.choices_and_times(TRIALS, parameters, FIGURES / "choices_and_times.png")
    plots.rt_distributions(TRIALS, parameters, FIGURES / "rt_distributions.png")
    plots.t0_profile(profile, FIGURES / "t0_profile.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", action="store_true", help="only redraw the figures")
    if not parser.parse_args().figures:
        analyse()
    report()
    draw()
