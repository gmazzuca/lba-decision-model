"""Load the Ratcliff & Rouder (1998) brightness data.

Companion document: Section 1 ("The experiment"), docs/companion.pdf.

Three people saw squares made of black and white pixels and judged each one
"dark" or "light", in blocks that stressed either speed or accuracy.

Notation (same symbols as the companion)
----------------------------------------
    i        index of a trial
    x_i      brightness of the square, from 0 (all black) to 32 (all white),
             column `strength`
    r_{t,i}  response time in seconds, column `rt`, between RT_MIN and RT_MAX
    N        number of trials after removing outliers, N = 23,848
    j        a person, column `id`
    k        a fold, column `fold`, from 0 to N_FOLDS - 1 (Section 4.1)

A warning about the column `correct`
------------------------------------
Each stimulus was drawn from a "dark" or a "light" distribution, and these overlap.
`correct` only says whether the response matched that hidden `source`. A nearly
black square sometimes came from the "light" source, so calling it "dark" is
scored as an error. `correct` is therefore a noisy label, and the better models
here predict the response itself (`light`) instead.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyreadr  # reads R data files
from numpy.typing import NDArray

# The data belong to the R package rtdists, so this repository does not include them.
# The address points to one exact version, and the checksum confirms we received it.
DATA_URL = (
    "https://raw.githubusercontent.com/rtdists/rtdists/"
    "b3f16596a6260770adfa27208f904f5384e605d7/data/rr98.rda"
)
DATA_SHA256 = "91ff255d3cb557fc98692517163eb5b9615d4e6e05e98992b3a0d164945724d8"

# Without the flagged outliers, response times lie in this range (seconds):
# 0.2 <= r_{t,i} <= 2.5 (Section 1). The lapse density of equation (6) is
# uniform on it.
RT_MIN, RT_MAX = 0.2, 2.5

N_FOLDS = 5  # number of cross-validation folds k = 0, ..., 4 in equation (9)


def resolve_data_path() -> Path:
    """Resolve the location of `rr98.rda` safely for both checkouts and wheel installs.

    Precedence:
      1. `LBA_DATA_DIR` environment variable, if set.
      2. `<repo>/data/rr98.rda` when running inside a source checkout (detected via
         a sibling `pyproject.toml`) or when `./data/rr98.rda` already exists in cwd.
      3. `~/.cache/lba-decision-model/rr98.rda` for non-editable wheel installs.
    """
    env_dir = os.environ.get("LBA_DATA_DIR")
    if env_dir:
        return Path(env_dir).expanduser() / "rr98.rda"

    repo_root = Path(__file__).resolve().parents[2]
    if (repo_root / "pyproject.toml").is_file():
        return repo_root / "data" / "rr98.rda"

    cwd_candidate = Path.cwd() / "data" / "rr98.rda"
    if cwd_candidate.is_file():
        return cwd_candidate

    return Path.home() / ".cache" / "lba-decision-model" / "rr98.rda"


DATA_PATH: Path = resolve_data_path()


def download_data(path: Path | None = None) -> Path:
    """Download the data file from the rtdists repository (58 KB, only needed once).

    Parameters
    ----------
    path : pathlib.Path, optional
        Where to save the file. Defaults to `resolve_data_path()`.

    Returns
    -------
    path : pathlib.Path
        Location where the verified file was written. Raises RuntimeError if
        its SHA-256 checksum does not match DATA_SHA256.
    """
    target = resolve_data_path() if path is None else Path(path)
    print(f"Downloading the data from {DATA_URL}")
    with urllib.request.urlopen(DATA_URL, timeout=30) as response:
        content: bytes = response.read()
    if hashlib.sha256(content).hexdigest() != DATA_SHA256:
        raise RuntimeError("The downloaded data file is not the expected version.")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content)
    return target


def load_trials(path: Path | None = None) -> pd.DataFrame:
    """Read the data, remove the outliers, and add the columns the models need.

    Parameters
    ----------
    path : pathlib.Path, optional
        Location of rr98.rda. Downloaded first if missing. Defaults to
        `resolve_data_path()`.

    Returns
    -------
    trials : pandas.DataFrame, N = 23,848 rows (one per trial i)
        The original columns, among them
            id          person j ("jf", "kr" or "nh")
            session     number of the recording session
            instruction "speed" or "accuracy"
            strength    brightness x_i, from 0 to 32
            source      "dark" or "light": the hidden distribution x_i was drawn from
            response    "dark" or "light": the answer given
            rt          response time r_{t,i}, in seconds
        plus these added ones
            correct     bool, response == source
            light       bool, True if the answer was "light"
            is_speed    bool, True if speed was stressed
            fold        int in 0..4, the fold k of the trial (whole sessions)
    """
    target = resolve_data_path() if path is None else Path(path)
    if not target.exists():
        download_data(target)
    trials: pd.DataFrame = pyreadr.read_r(str(target))["rr98"]
    # R factors arrive as pandas categories; plain text is simpler to work with.
    for column in ("id", "instruction", "source", "response"):
        trials[column] = trials[column].astype(str)
    trials = trials[~trials["outlier"].astype(bool)].reset_index(drop=True)
    trials["correct"] = trials["correct"].astype(bool)
    trials["light"] = trials["response"] == "light"
    trials["is_speed"] = trials["instruction"] == "speed"
    # Cross-validation folds are made of whole sessions (Section 4.3). Trials from
    # one sitting resemble each other, so splitting them at random would make the
    # held-out score look better than it should.
    trials["fold"] = (trials["session"] - trials["session"].min()) % N_FOLDS
    return trials


def to_arrays(trials: pd.DataFrame) -> dict[str, NDArray[Any]]:
    """Convert a table of n trials into plain NumPy arrays, much faster inside the optimiser.

    The returned dictionary is called `trial_data` everywhere in fit.py.

    Parameters
    ----------
    trials : pandas.DataFrame, n rows
        Output of `load_trials`, or any subset of its rows.

    Returns
    -------
    trial_data : dict of arrays, each of shape (n,)
        "rt"           float, response times r_{t,i} in seconds
        "strength"     float, brightness x_i from 0 to 32
        "is_speed"     bool, True if speed was stressed
        "correct"      bool, True if the answer matched the hidden source
        "light"        bool, True if the answer was "light"
        "source_light" bool, True if x_i was drawn from the "light" distribution
    """
    return {
        "rt": trials["rt"].to_numpy(dtype=float),
        "strength": trials["strength"].to_numpy(dtype=float),
        "is_speed": trials["is_speed"].to_numpy(dtype=bool),
        "correct": trials["correct"].to_numpy(dtype=bool),
        "light": trials["light"].to_numpy(dtype=bool),
        "source_light": (trials["source"] == "light").to_numpy(dtype=bool),
    }


def strength_bins(trials: pd.DataFrame | Mapping[str, Any]) -> NDArray[np.int_]:
    """Group the 33 brightness values x_i into 11 bins of 3, labelled by their middle value.

    Bins are 0-2 -> 1, 3-5 -> 4, ..., 30-32 -> 31. Used only for the figures.

    Parameters
    ----------
    trials : pandas.DataFrame or mapping with a "strength" entry, n trials

    Returns
    -------
    bins : array of int, shape (n,)
        Middle brightness of the bin of each trial.
    """
    return (np.asarray(trials["strength"], dtype=int) // 3) * 3 + 1


def main() -> None:
    """CLI smoke check: verify dataset path and print trial summary."""
    trials = load_trials()
    print(f"Loaded {len(trials):,} trials for {sorted(trials['id'].unique())} from {resolve_data_path()}")
