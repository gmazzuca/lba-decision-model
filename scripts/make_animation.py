"""Animate the race between the two accumulators (needs ffmpeg).

    python scripts/make_animation.py

Uses the fitted parameters of one real person, so this is the actual model at work:
the same person, the same threshold, and only the stimulus differs between columns.

Companion document: Figure 1 and Sections 2.1-2.2, docs/companion.pdf. Each race
draws starts K ~ Uniform(0, A) and drifts D ~ Normal(v, s^2) for the "light" and
"dark" accumulators, with v = v_light(x) and v_dark(x) = 1 - v_light(x) from
equation (5). The black curves of the last part are the race density g of
equation (4).
"""

import shutil
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FFMpegWriter
from matplotlib.lines import Line2D

from lba.fit import MODELS, drift_light, unpack
from lba.model import race_pdf
from lba.plots import DARK_RESPONSE, GRID, INK, LIGHT_RESPONSE, MUTED

ROOT = Path(__file__).resolve().parents[1]
MODEL, PERSON = "+ evidence", "nh"
COLUMNS = (("Easy: an almost white square", 28), ("Hard: half black, half white", 16))
COLORS = (LIGHT_RESPONSE, DARK_RESPONSE)  # accumulator 0 is "light", 1 is "dark"

FPS, T_MAX, BIN = 20, 1.8, 0.05
N_SLOW, N_TOTAL = 4, 600  # a few races in slow motion, then many quickly
SLOWDOWN = 2.0  # slow-motion factor for the first races


def simulate_paths(v_light, params, rng):
    """Simulate N_TOTAL races, keeping start points and drifts so that we can draw them.

    Like `model.simulate_race`, for a single stimulus. Races that nobody finishes
    (both drifts negative) are redrawn.

    Parameters
    ----------
    v_light : float
        Mean drift v_light(x) toward "light"; the "dark" one is 1 - v_light.
    params : dict of float
        Named parameters of one person and instruction (from `fit.unpack`):
        uses "A", "gap" (b - A), "s" and "t0".
    rng : numpy.random.Generator

    Returns
    -------
    races : list of N_TOTAL tuples (start, drift, rt, winner)
        start   array, shape (2,): starting points K of ("light", "dark")
        drift   array, shape (2,): drifts D of ("light", "dark")
        rt      float: response time r_t = t0 + min(T_light, T_dark), seconds
        winner  int: 0 if "light" finished first, 1 if "dark"
    """
    races = []
    b = params["A"] + params["gap"]
    while len(races) < N_TOTAL:
        start = rng.uniform(0, params["A"], 2)
        drift = rng.normal([v_light, 1 - v_light], params["s"])
        # Finishing times T = (b - K) / D, infinite when D <= 0. Shape (2,).
        time = np.where(drift > 0, (b - start) / np.where(drift > 0, drift, 1), np.inf)
        if np.isfinite(time.min()):  # redraw races that nobody finishes
            races.append((start, drift, params["t0"] + time.min(), int(time.argmin())))
    return races


def main():
    """Simulate the races, draw them frame by frame, and write figures/race.mp4 and race.gif.

    Returns
    -------
    None.
    """
    if shutil.which("ffmpeg") is None:
        raise SystemExit("This script needs ffmpeg: https://ffmpeg.org")

    # One person's fitted parameters in the accuracy condition.
    table = pd.read_csv(ROOT / "results" / "parameters.csv")
    table = table[(table["model"] == MODEL) & (table["person"] == PERSON)]
    values = dict(zip(table["parameter"], table["value"]))
    spec = MODELS[MODEL]
    params = unpack([values[n] for n in spec.free_names], spec, is_speed=False)
    params = {k: float(v) for k, v in params.items()}
    b = params["A"] + params["gap"]  # threshold b
    # v_light(x) of the square in each column.
    drifts = [float(drift_light(params, strength)) for _, strength in COLUMNS]
    rng = np.random.default_rng(7)
    races = [simulate_paths(v, params, rng) for v in drifts]

    fig, axes = plt.subplots(2, 2, figsize=(9, 5.6), sharex=True,
                             gridspec_kw={"height_ratios": [1.15, 1]})
    fig.subplots_adjust(left=0.085, right=0.985, top=0.80, bottom=0.095, hspace=0.12, wspace=0.12)
    fig.text(0.012, 0.975, "Every decision is a race", va="top", fontsize=15, fontweight="bold")
    caption = fig.text(0.012, 0.915, "", va="top", fontsize=11, color=MUTED)
    handles = [Line2D([], [], color=c, lw=3) for c in COLORS]
    fig.legend(handles, ['evidence for "light"', 'evidence for "dark"'], ncols=2,
               loc="upper right", bbox_to_anchor=(0.99, 0.985))

    edges = np.arange(0, T_MAX + 1e-9, BIN)
    centers = edges[:-1] + BIN / 2
    panels = []
    for col, (title, _) in enumerate(COLUMNS):
        top, bottom = axes[:, col]
        top.set(title=title, ylim=(0, b * 1.2), xlim=(0, T_MAX), yticks=[])
        top.grid(False)
        top.axhline(b, color=MUTED, lw=1.5, ls=(0, (6, 4)))
        top.axvspan(0, params["t0"], color=GRID, alpha=0.6, lw=0)
        top.text(T_MAX, b * 1.03, "decision threshold", ha="right", va="bottom", fontsize=9,
                 color=MUTED)
        lines = [top.plot([], [], color=c, lw=2.6)[0] for c in COLORS]
        winner = top.plot([], [], "o", ms=10, mec="white", mew=1.5, zorder=5)[0]
        # Histogram of finished races: "light" answers upwards, "dark" downwards.
        bars = [bottom.bar(centers, 0 * centers, BIN * 0.86, color=c, alpha=0.75) for c in COLORS]
        curves = [bottom.plot([], [], color=INK, lw=1.8)[0] for _ in COLORS]
        bottom.axhline(0, color=MUTED, lw=1)
        bottom.set(yticks=[], xlabel="Time since the square appeared (s)")
        bottom.grid(False)
        share = bottom.text(0.98, 0.95, "", transform=bottom.transAxes, ha="right", va="top")
        panels.append((lines, winner, bars, curves, share, bottom))
    axes[0, 0].set_ylabel("Evidence")
    axes[1, 0].set_ylabel("Number of answers")

    def draw_race(col, n, now):
        """Draw race number n of a column as it stands at time `now`.

        Parameters
        ----------
        col : int
            Column: 0 for the easy square, 1 for the hard one.
        n : int
            Index of the race in races[col].
        now : float
            Time since the square appeared, seconds. np.inf draws the end.

        Returns
        -------
        decided : bool
            True once `now` has reached the race's response time r_t.
        """
        lines, winner, *_ = panels[col]
        start, drift, rt, first = races[col][n]
        t = min(now, rt)
        for i, line in enumerate(lines):
            if t <= params["t0"]:
                line.set_data([0, t], [start[i]] * 2)  # still only looking
            else:
                height = start[i] + drift[i] * (t - params["t0"])
                line.set_data([0, params["t0"], t], [start[i], start[i], height])
        decided = now >= rt
        winner.set_data([rt] if decided else [], [b] if decided else [])
        winner.set_color(COLORS[first])
        return decided

    def draw_histogram(col, n):
        """Update the histogram of response times of the first n races of a column.

        "light" answers are drawn upwards and "dark" answers downwards.

        Parameters
        ----------
        col : int
            Column: 0 for the easy square, 1 for the hard one.
        n : int
            Number of finished races to include.

        Returns
        -------
        None.
        """
        _, _, bars, _, share, ax = panels[col]
        rt = np.array([r[2] for r in races[col][:n]])
        first = np.array([r[3] for r in races[col][:n]], dtype=int)
        highest = [4.0, 4.0]
        for i, (group, sign) in enumerate(zip(bars, (1, -1))):
            count = np.histogram(rt[first == i], edges)[0]
            highest[i] = max(4.0, float(count.max()))
            for bar, c in zip(group, count):
                bar.set_height(sign * c)
        scale = max(highest)
        ax.set_ylim(-max(highest[1], 0.25 * scale) * 1.2, scale * 1.3)
        if n:
            share.set_text(f'{np.mean(first == 0):.0%} answer "light"  ·  {n} race{"s" if n > 1 else ""}')

    writer = FFMpegWriter(fps=FPS, extra_args=["-pix_fmt", "yuv420p", "-crf", "20"])
    mp4, gif = ROOT / "figures" / "race.mp4", ROOT / "figures" / "race.gif"
    with writer.saving(fig, mp4, dpi=100):
        # Part 1: a few races in slow motion.
        caption.set_text("Evidence for each answer climbs at a random speed. First to the line wins.")
        for n in range(N_SLOW):
            end = min(max(races[0][n][2], races[1][n][2]), T_MAX)
            for now in np.arange(0, end + 0.35, 1 / (FPS * SLOWDOWN)):
                for col in (0, 1):
                    draw_histogram(col, n + draw_race(col, n, now))
                writer.grab_frame()
        # Part 2: speed up, and watch the distributions appear.
        caption.set_text("Repeat many times: hard squares give slower and less consistent answers.")
        for n in np.unique(np.geomspace(N_SLOW + 1, N_TOTAL, 5 * FPS).astype(int)):
            for col in (0, 1):
                draw_race(col, n - 1, np.inf)
                draw_histogram(col, n)
            writer.grab_frame()
        # Part 3: overlay the exact formula that is fitted to the data.
        caption.set_text("Black: the exact formula for these distributions, which is what we fit to data.")
        t = np.linspace(params["t0"] + 1e-3, T_MAX, 400)
        for col, v in enumerate(drifts):
            for curve, v_win, sign in zip(panels[col][3], (v, 1 - v), (1, -1)):
                density = race_pdf(t, v_win, 1 - v_win, params["s"], params["A"], b, params["t0"])
                curve.set_data(t, sign * density * N_TOTAL * BIN)
        for _ in range(3 * FPS):
            writer.grab_frame()

    # GitHub plays GIFs inside a README, so convert (with a palette made for this clip).
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", mp4, "-vf",
         "fps=16,scale=860:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];"
         "[b][p]paletteuse=dither=none", gif],
        check=True,
    )  # fmt: skip
    print(f"Wrote {mp4.name} and {gif.name} ({gif.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
