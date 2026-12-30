"""Fit every model, score it on unseen sessions, and draw the figures.

Companion document: Sections 3 and 4, docs/companion.pdf. For every model this
computes theta_hat and l(theta_hat) (equation (7)), the BIC (Section 3.3) and the
held-out score of equation (9), and writes them to results/.

    python scripts/run_analysis.py              # everything
    python scripts/run_analysis.py --figures    # redraw figures from saved results
    python scripts/run_analysis.py --figures --random-cv  # also print random 5-fold CV score
"""

from __future__ import annotations

import os

# One thread per process: we already run many fits side by side.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from lba import baseline, plots
from lba.data import N_FOLDS, load_trials, strength_bins, to_arrays
from lba.fit import MODELS, ModelSpec, fit, held_out_scores, log_likelihood

ROOT = Path(__file__).resolve().parents[1]
RESULTS, FIGURES = ROOT / "results", ROOT / "figures"
BASELINE = "logistic regression"
T0_GRID = np.round(np.arange(0.02, 0.24, 0.02), 2)  # values at which t0 is held fixed, seconds

_WORKER_TRIALS: pd.DataFrame | None = None


def _init_worker(trials: pd.DataFrame) -> None:
    """Store the trials table once per worker process (avoids import-time I/O)."""
    global _WORKER_TRIALS
    _WORKER_TRIALS = trials


def groups(spec: ModelSpec, trials: pd.DataFrame) -> list[str]:
    """Who gets a separate fit: everybody together, or each person j alone."""
    return ["all"] if spec.pooled else sorted(trials["id"].unique())


def subset(trials: pd.DataFrame, who: str) -> pd.DataFrame:
    """Trials of one group ("all" or a single participant id)."""
    return trials if who == "all" else trials[trials["id"] == who]


def run_job(job: tuple[str, str, str, Any]) -> Any:
    """Run one independent piece of work inside a worker process."""
    if _WORKER_TRIALS is None:
        raise RuntimeError("Worker process was not initialized with trials data.")
    kind, model, who, value = job
    trials = subset(_WORKER_TRIALS, who)
    if kind == "baseline":
        return [baseline.held_out_scores(trials, value)]
    spec = MODELS[model]
    if kind == "fit":
        return fit(spec, to_arrays(trials), n_starts=4)
    if kind == "fold":
        return held_out_scores(spec, trials, value)
    return fit(spec, to_arrays(trials), n_starts=2, fixed={"t0": value})[1]  # "profile"


def analyse(trials: pd.DataFrame) -> None:
    """Run every fit, held-out score and t0 profile, and write the CSV tables to results/."""
    jobs: list[tuple[str, str, str, Any]] = []
    for name, spec in MODELS.items():
        for who in groups(spec, trials):
            jobs.append(("fit", name, who, None))
            jobs += [("fold", name, who, k) for k in range(N_FOLDS)]
    people = sorted(trials["id"].unique())
    jobs += [("baseline", BASELINE, who, k) for who in people for k in range(N_FOLDS)]
    for name in ("+ stimulus", "+ evidence"):
        for who in groups(MODELS[name], trials):
            jobs += [("profile", name, who, float(t0)) for t0 in T0_GRID]

    with ProcessPoolExecutor(initializer=_init_worker, initargs=(trials,)) as pool:
        done = dict(zip(jobs, pool.map(run_job, jobs)))

    by_fold = pd.DataFrame(
        [{"model": j[1], **row} for j in jobs if j[0] in ("fold", "baseline") for row in done[j]]
    )
    n = len(trials)
    comparison, parameters = [], []
    for name, spec in MODELS.items():
        fits = {
            who: cast(tuple[np.ndarray, float], done["fit", name, who, None])
            for who in groups(spec, trials)
        }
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


def random_split_score(trials: pd.DataFrame, seed: int = 0) -> float:
    """5-fold random-trial CV score for '+ evidence' (illustrates session leakage)."""
    spec = MODELS["+ evidence"]
    rng = np.random.default_rng(seed)
    total_ll = 0.0
    for _, part in trials.groupby("id"):
        folds = rng.integers(0, N_FOLDS, size=len(part))
        for k in range(N_FOLDS):
            train_data = to_arrays(part.iloc[folds != k])
            test_data = to_arrays(part.iloc[folds == k])
            theta_hat, _ = fit(spec, train_data, n_starts=2, seed=seed)
            total_ll += log_likelihood(theta_hat, spec, test_data)
    return total_ll / len(trials)


def report(trials: pd.DataFrame, include_random_cv: bool = False) -> None:
    """Print every summary number quoted in README.md and docs/companion.pdf."""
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

    parameters = pd.read_csv(RESULTS / "parameters.csv")
    p5 = parameters[parameters["model"] == "+ evidence"].pivot(
        index="person", columns="parameter", values="value"
    )
    span_acc = (p5["v_white[accuracy]"] - p5["v_black[accuracy]"]) / p5["s[accuracy]"]
    span_spd = (p5["v_white[speed]"] - p5["v_black[speed]"]) / p5["s[speed]"]
    scale_c = p5["s[accuracy]"] / p5["s[speed]"]
    span_table = pd.DataFrame(
        {
            "span_accuracy": span_acc.round(2),
            "span_speed": span_spd.round(2),
            "scale_c (s_acc/s_spd)": scale_c.round(2),
        }
    )
    print("\nGauge-invariant drift-to-noise span (v_white - v_black) / s and scale factor c")
    print(span_table.to_string())

    center_acc = trials[(strength_bins(trials) == 16) & (~trials["is_speed"])]
    pred_center = plots.predicted_densities(center_acc, parameters, "+ evidence").sum(axis=0)
    obs_q90 = float(center_acc["rt"].quantile(0.9))
    pred_q90 = float(plots._quantile(pred_center, 0.9))
    print(
        f"\nAmbiguous accuracy bin (x in 15..17) 90th-percentile RT: "
        f"predicted {pred_q90:.2f} s vs observed {obs_q90:.2f} s"
    )

    jf_acc = trials[(trials["id"] == "jf") & (~trials["is_speed"])]
    jf_medians = jf_acc.groupby("session")["rt"].median()
    first_sess = int(jf_medians.index.min())
    later = jf_medians.loc[jf_medians.index > first_sess]
    print(
        f"Participant jf accuracy median RT: session {first_sess} = {jf_medians.loc[first_sess]:.2f} s; "
        f"later sessions = {later.min():.2f}-{later.max():.2f} s"
    )

    if include_random_cv:
        r_score = random_split_score(trials)
        print(f"Random 5-fold CV score ('+ evidence'): {r_score:.3f} per trial")


def draw(trials: pd.DataFrame) -> None:
    """Draw all figures from the CSV files in results/ into figures/."""
    FIGURES.mkdir(exist_ok=True)
    comparison = pd.read_csv(RESULTS / "model_comparison.csv")
    parameters = pd.read_csv(RESULTS / "parameters.csv")
    profile = pd.read_csv(RESULTS / "t0_profile.csv")
    plots.model_comparison(comparison, FIGURES / "model_comparison.png")
    plots.choices_and_times(trials, parameters, FIGURES / "choices_and_times.png")
    plots.rt_distributions(trials, parameters, FIGURES / "rt_distributions.png")
    plots.t0_profile(profile, FIGURES / "t0_profile.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", action="store_true", help="only redraw the figures")
    parser.add_argument(
        "--random-cv",
        action="store_true",
        help="also compute the random 5-fold CV leakage diagnostic",
    )
    cli_args = parser.parse_args()
    trials = load_trials()
    if not cli_args.figures:
        analyse(trials)
    report(trials, include_random_cv=cli_args.random_cv)
    draw(trials)


if __name__ == "__main__":
    main()
