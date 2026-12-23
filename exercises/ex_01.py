"""Exercise 1: the rank score, its range, the basin split and the lock.

Read docs/lessons/01-rank-score-and-split.md, then replace each
`raise NotImplementedError` and run
    .venv/Scripts/python -m pytest exercises/test_01.py
"""

import numpy as np

MIN_PAIRS = 10
DAYS_IN_YEAR = 365
MIN_CHANGE = 1.0


def rank_agreement(pred: np.ndarray, level: np.ndarray, pair_mask: np.ndarray | None = None) -> float:
    """Kendall rank agreement between predicted and measured order for one camera.

    (right - wrong) / pairs, over every pair of photos. Pairs with equal levels
    are left out, and a tied prediction earns nothing. pair_mask is an optional
    n x n bool array; a pair (i, j) with i < j counts only if pair_mask[i, j].
    Return NaN when fewer than MIN_PAIRS pairs have different levels.
    Raise ValueError if pred or level holds NaN or infinity, or if the two are
    not 1-D arrays of the same length (put "1-D" in that message).

    Hints: np.triu_indices(n, 1) lists every pair once; np.sign does the rest.
    """
    raise NotImplementedError


def close_date_mask(days_of_year: np.ndarray, within: int = 30) -> np.ndarray:
    """n x n bool array: True where two calendar days are at most `within` apart.

    The distance wraps at New Year, whatever the years of the two photos.
    """
    raise NotImplementedError


def pairs_right(tau: float) -> float:
    """Share of pairs put in the right order that a rank agreement stands for."""
    raise NotImplementedError


def basin_range(
    values: np.ndarray, basins: list[str], draws: int = 10000, seed: int = 0
) -> tuple[float, float, float]:
    """Median over cameras with its 95% range, as (median, low, high).

    values[i] is camera i's score and basins[i] its basin. Each draw picks as many
    basins as there are, with replacement, and pools all their cameras. low and
    high are the 2.5th and 97.5th percentiles of the draws' medians. Drop cameras
    with no score (NaN) first, and raise ValueError("no camera has a score") if
    that leaves none. Use np.random.default_rng(seed).
    """
    raise NotImplementedError


def level_change(levels) -> float:
    """Highest level minus lowest, rounded to 4 decimals.

    Without rounding, 5.3 - 4.3 is 0.9999999999999996, just under a foot.
    """
    raise NotImplementedError


def make_split(
    cams: list[dict], pilot_sites: set[str], practice_max: int = 70, seed: int = 2026
) -> dict[str, list[str]]:
    """Camera ids of each group, sorted: "train", "practice", "final", "dropped".

    Each camera is a dict with cam_id, site, huc4 (its basin) and level_change. A
    camera whose level_change is None was unusable: it goes in no group, but its
    site still counts when deciding which basins hold a pilot site.

    1. Basins with no pilot site go to final.
    2. Shuffle the other basins with random.Random(seed). Each in turn goes to
       practice if it has a camera that moved MIN_CHANGE or more and those
       cameras keep practice at practice_max or fewer, and otherwise to train.
    3. Practice and final cameras that moved less are dropped. Train keeps all.

    The result must not depend on the order of cams: sort basins before shuffling.
    """
    raise NotImplementedError


class FinalTestLocked(Exception):
    """The final-test levels were asked for before the final test."""


def unlock_final() -> None:
    """Allow the final-test levels to be read, for as long as this program runs."""
    raise NotImplementedError


def check_unlocked(group: str) -> None:
    """Raise FinalTestLocked for group "final" unless unlock_final() was called."""
    raise NotImplementedError
