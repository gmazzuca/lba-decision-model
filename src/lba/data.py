"""Load the Ratcliff & Rouder (1998) brightness data.

Three people saw squares made of black and white pixels and judged each one
"dark" or "light", in blocks that stressed either speed or accuracy.

`strength` runs from 0 (all black) to 32 (all white).

A warning about the column `correct`
------------------------------------
Each stimulus was drawn from a "dark" or a "light" distribution, and these overlap.
`correct` only says whether the response matched that hidden `source`. A nearly
black square sometimes came from the "light" source, so calling it "dark" is
scored as an error. `correct` is therefore a noisy label, and the better models
here predict the response itself (`light`) instead.
"""

import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadr  # reads R data files

# The data belong to the R package rtdists, so this repository does not include them.
# The address points to one exact version, and the checksum confirms we received it.
DATA_URL = (
    "https://raw.githubusercontent.com/rtdists/rtdists/"
    "b3f16596a6260770adfa27208f904f5384e605d7/data/rr98.rda"
)
DATA_SHA256 = "91ff255d3cb557fc98692517163eb5b9615d4e6e05e98992b3a0d164945724d8"
DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "rr98.rda"

# Without the flagged outliers, response times lie in this range (seconds).
RT_MIN, RT_MAX = 0.2, 2.5

N_FOLDS = 5


def download_data(path=DATA_PATH):
    """Fetch the data from the rtdists repository (58 KB, only needed once)."""
    print(f"Downloading the data from {DATA_URL}")
    with urllib.request.urlopen(DATA_URL, timeout=30) as response:
        content = response.read()
    if hashlib.sha256(content).hexdigest() != DATA_SHA256:
        raise RuntimeError("The downloaded data file is not the expected version.")
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(content)


def load_trials(path=DATA_PATH):
    """One row per trial, with the few extra columns the models need."""
    if not path.exists():
        download_data(path)
    trials = pyreadr.read_r(str(path))["rr98"]
    # R factors arrive as pandas categories; plain text is simpler to work with.
    for column in ("id", "instruction", "source", "response"):
        trials[column] = trials[column].astype(str)
    trials = trials[~trials["outlier"].astype(bool)].reset_index(drop=True)
    trials["correct"] = trials["correct"].astype(bool)
    trials["light"] = trials["response"] == "light"
    trials["is_speed"] = trials["instruction"] == "speed"
    # Cross-validation folds are made of whole sessions. Trials from one sitting
    # resemble each other, so splitting them at random would make the held-out
    # score look better than it should.
    trials["fold"] = (trials["session"] - trials["session"].min()) % N_FOLDS
    return trials


def to_arrays(trials):
    """Plain NumPy arrays: much faster than pandas inside the optimiser."""
    return {
        "rt": trials["rt"].to_numpy(float),
        "strength": trials["strength"].to_numpy(float),
        "is_speed": trials["is_speed"].to_numpy(bool),
        "correct": trials["correct"].to_numpy(bool),
        "light": trials["light"].to_numpy(bool),
        "source_light": (trials["source"] == "light").to_numpy(bool),
    }


def strength_bins(trials):
    """Group the 33 strengths into 11 bins of 3, labelled by their middle value."""
    return (np.asarray(trials["strength"]) // 3) * 3 + 1
