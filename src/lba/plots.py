"""Figures for the README and the companion. All curves are exact predictions, not simulations.

The predictions are the density p of equation (6) in docs/companion.pdf,
evaluated on the grid RT_GRID of 461 response times r_t in [RT_MIN, RT_MAX].
The tables read here are the CSV files written by scripts/run_analysis.py:

    parameters   results/parameters.csv: columns model, person, parameter, value
                 (one row per entry of theta_hat; person is "all" for pooled models)
    comparison   results/model_comparison.csv: columns model, n_parameters,
                 log_likelihood, bic, held_out_per_trial (the score of equation (9))
    profile      results/t0_profile.csv: columns model, person, t0, log_likelihood
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from numpy.typing import NDArray

from .data import RT_MAX, RT_MIN, strength_bins, to_arrays
from .fit import MODELS, trial_density

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
DARK_RESPONSE, LIGHT_RESPONSE = "#257de0", "#f47230"  # the two possible answers
FINAL, ORIGINAL = "#6a4ce2", "#8c8c8c"  # the two models we contrast

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 10.5,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": GRID,
        "axes.titlesize": 11,
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "lines.solid_capstyle": "round",
    }
)

RT_GRID: NDArray[np.float64] = np.linspace(RT_MIN, RT_MAX, 461)
RT_STEP: float = float(RT_GRID[1] - RT_GRID[0])  # spacing of RT_GRID: 0.005 s


def _save(fig: Figure, path: Path, title: str, subtitle: str, extra: float = 0.0) -> None:
    """Write a title and a subtitle above the panels, save the figure as PNG, and close it."""
    height = float(fig.get_figheight())
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 1.0 - (0.62 + extra) / height))
    fig.text(0.012, 1.0 - 0.1 / height, title, va="top", fontsize=13.5, fontweight="bold")
    fig.text(0.012, 1.0 - 0.36 / height, subtitle, va="top", fontsize=10.5, color=MUTED)
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)


def predicted_densities(
    trials: pd.DataFrame,
    parameters: pd.DataFrame,
    model: str,
) -> NDArray[np.float64]:
    """Average over `trials` of the predicted density p of equation (6), on RT_GRID.

    Renormalises so that the result integrates to 1 over [RT_MIN, RT_MAX].
    """
    spec = MODELS[model]
    table = parameters[parameters["model"] == model]
    total = np.zeros((2, RT_GRID.size), dtype=float)
    keys = ["id", "strength", "source", "is_speed"]
    cells = trials.drop_duplicates(keys)
    weights = trials.groupby(keys).size()
    for who, part in cells.groupby("id"):
        own = table[table["person"] == ("all" if spec.pooled else who)]
        values = dict(zip(own["parameter"], own["value"]))
        theta = [float(values[name]) for name in spec.free_names]
        w = weights.loc[list(part[keys].itertuples(index=False, name=None))].to_numpy(dtype=float)
        trial_data = {k: v[:, None] for k, v in to_arrays(part).items()}
        for answer in (0, 1):
            light = np.full((len(part), 1), bool(answer))
            p = trial_density(theta, spec, trial_data, rt=RT_GRID[None, :], light=light)
            total[answer] += w @ p
    total /= len(trials)
    return np.asarray(total / (total.sum() * RT_STEP), dtype=float)


def _quantile(density: NDArray[np.float64], q: float | NDArray[np.float64]) -> float | NDArray[np.float64]:
    """Quantile of a response-time density given on RT_GRID."""
    cdf = np.cumsum(density)
    if isinstance(q, (int, float)):
        return float(np.interp(float(q), cdf / cdf[-1], RT_GRID))
    return np.asarray(np.interp(np.asarray(q, dtype=float), cdf / cdf[-1], RT_GRID), dtype=float)


def model_comparison(comparison: pd.DataFrame, path: Path) -> None:
    """Bar chart of the held-out score of equation (9) for models 1-5."""
    labels = {
        "original": "1  Original: one fit for everyone",
        "per person": "2  Separate fit per person",
        "+ lapses": "3  + occasional lapses",
        "+ stimulus": "4  + drift depends on the stimulus",
        "+ evidence": "5  + instructions change evidence too",
    }
    comparison = comparison[comparison["model"].isin(labels)]
    score = comparison["held_out_per_trial"]
    fig, ax = plt.subplots(figsize=(8.6, 3.3))
    colors = [FINAL if m == "+ evidence" else "#bdb3ee" for m in comparison["model"]]
    ax.barh(range(len(score)), score, height=0.5, color=colors)
    for y, x in enumerate(score):
        ax.text(float(x) + 0.006, y, f"{float(x):.2f}", va="center")
    ax.set_yticks(range(len(score)), [labels[m] for m in comparison["model"]], color=INK)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0.0, float(score.max()) * 1.12)
    ax.set_xlabel("Held-out log-likelihood per trial (higher is better)")
    _save(
        fig,
        path,
        "Telling the model what people saw is the biggest improvement",
        "Scored on sessions left out of the fit, 5-fold cross-validation",
    )


def choices_and_times(trials: pd.DataFrame, parameters: pd.DataFrame, path: Path) -> None:
    """Share of 'light' answers and response-time quantiles across brightness x (companion Fig. 2)."""
    trials = trials.assign(bin=strength_bins(trials))
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.6), sharex=True, sharey="row")
    for col, (speed, name) in enumerate([(False, "Accuracy stressed"), (True, "Speed stressed")]):
        part = trials[trials["is_speed"] == speed]
        bins = np.sort(part["bin"].unique())
        top, bottom = axes[:, col]
        for model, color, label in (
            ("original", ORIGINAL, "Original model"),
            ("+ evidence", FINAL, "Final model"),
        ):
            preds = [predicted_densities(part[part["bin"] == b], parameters, model) for b in bins]
            top.plot(bins, [p[1].sum() * RT_STEP for p in preds], color=color, lw=2, label=label)
            for q in (0.1, 0.5, 0.9):
                bottom.plot(bins, [_quantile(p.sum(axis=0), q) for p in preds], color=color, lw=2)
        dots = dict(ls="", marker="o", ms=6.5, color=INK, mec="white", mew=1.2, zorder=5)
        by_bin = part.groupby("bin")
        top.plot(bins, by_bin["light"].mean(), label="Data", **dots)
        for q, label in ((0.1, "10th pct."), (0.5, "median"), (0.9, "90th pct.")):
            values = by_bin["rt"].quantile(q)
            bottom.plot(bins, values, **dots)
            if not speed:
                bottom.annotate(
                    label,
                    (float(bins[-1]), float(values.iloc[-1])),
                    (6, 0),
                    va="center",
                    textcoords="offset points",
                    fontsize=9,
                    color=MUTED,
                )
        top.set_title(name)
        bottom.set_xlabel("Stimulus brightness (0 = black, 32 = white)")
    axes[0, 0].set_xlim(-0.5, 39)
    axes[0, 0].set_xticks([0, 8, 16, 24, 32])
    axes[0, 0].set_ylabel('Share answering "light"')
    axes[1, 0].set_ylabel("Response time (s)")
    axes[1, 0].set_ylim(0, None)
    axes[0, 0].legend(loc="upper left")
    _save(
        fig,
        path,
        "The original model cannot see the stimulus; the final one can",
        "Dots: data from all three people. Lines: predictions. The original model knows only the "
        "hidden source of each\nstimulus, not its brightness, which is why its upper curve "
        "rises slowly and its times are flat.",
        extra=0.2,
    )


def rt_distributions(trials: pd.DataFrame, parameters: pd.DataFrame, path: Path) -> None:
    """Whole response-time distributions for easy and hard stimuli: data and predicted densities."""
    distance = (trials["strength"] - 16).abs()
    kinds = (
        ("Easy stimuli (nearly black or white)", distance >= 8),
        ("Hard stimuli (about half and half)", distance <= 3),
    )
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 5.8), sharex="col")
    for col, (speed, name) in enumerate([(False, "Accuracy stressed"), (True, "Speed stressed")]):
        edges = np.arange(RT_MIN, RT_MAX + 1e-9, 0.02 if speed else 0.05)
        for row, (kind, mask) in enumerate(kinds):
            ax = axes[row, col]
            part = trials[mask & (trials["is_speed"] == speed)]
            ax.hist(part["rt"], edges, density=True, color="#d5d5d5", label="Data")
            for model, color, label in (
                ("original", ORIGINAL, "Original model"),
                ("+ evidence", FINAL, "Final model"),
            ):
                total = predicted_densities(part, parameters, model).sum(axis=0)
                ax.plot(RT_GRID, total, color=color, lw=2, label=label)
            ax.set_title(f"{name}\n{kind}")
            ax.set_yticks([])
            ax.grid(False)
            ax.spines["left"].set_visible(False)
        axes[0, col].set_xlim(RT_MIN, 0.8 if speed else 2.2)
        axes[1, col].set_xlabel("Response time (s)")
    axes[0, 0].legend(loc="upper right")
    _save(
        fig,
        path,
        "Response times: the gain is largest when accuracy is stressed",
        "Distribution of response times, all three people together",
    )


def t0_profile(profile: pd.DataFrame, path: Path) -> None:
    """Profile of the log-likelihood in t0: how strongly the data constrain t0, per model."""
    people = sorted(profile["person"].unique())
    fig, axes = plt.subplots(1, len(people), figsize=(9.4, 3.9), sharey=True)
    for ax, who in zip(axes, people):
        for model, color, label in (
            ("+ stimulus", LIGHT_RESPONSE, "Model 4: instructions change caution only"),
            ("+ evidence", FINAL, "Model 5: instructions change evidence too"),
        ):
            p = profile[(profile["person"] == who) & (profile["model"] == model)]
            loss = p["log_likelihood"].max() - p["log_likelihood"]
            ax.plot(p["t0"], loss, color=color, lw=2, marker="o", ms=5, mec="white", label=label)
        ax.set_title(f"Person {who}")
        ax.set_ylim(-8, 250)
        ax.set_xticks([0, 0.1, 0.2])
        ax.set_xlabel("t0 forced to this value (s)")
    axes[0].set_ylabel("Loss in log-likelihood")
    handles, labels = axes[0].get_legend_handles_labels()
    top = 1.0 - 0.62 / float(fig.get_figheight())
    fig.legend(handles, labels, loc="upper left", ncols=2, bbox_to_anchor=(0.005, top))
    _save(
        fig,
        path,
        "The estimate of t0 depends on the model you believe",
        "Each curve is lowest at the t0 that model prefers; the two models disagree",
        extra=0.3,
    )
