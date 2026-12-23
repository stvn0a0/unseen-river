"""Exercise 3: the cutoff below which the model says "cannot tell".

Read docs/lessons/03-cannot-tell.md, then replace `raise NotImplementedError`
and run
    .venv/Scripts/python -m pytest exercises/test_03.py
"""

from typing import NamedTuple

import numpy as np


class Cutoff(NamedTuple):
    value: float  # answer a pair if its probability is at least this
    answered: float  # share of all pairs that answers, by weight
    accuracy: float  # share of the answered pairs that are right, by weight


def pick_cutoff(prob: np.ndarray, right: np.ndarray, target: float = 0.80, floor: float = 0.20,
                weights: np.ndarray | None = None) -> Cutoff:
    """The lowest cutoff whose answered pairs are at least target right.

    prob[k] is pair k's probability, right[k] is 1 (right), 0 (wrong) or 0.5
    (equal scores), and weights[k] is how much it counts (1 each if None).

    - A pair is answered if its probability is at or above the cutoff, so pairs
      of the same probability are answered together.
    - Pairs at probability 0.5 are never answered. They still count among all
      pairs when you work out the share answered.
    - If the lowest good cutoff would answer less than floor, or none is good,
      return the one that answers the smallest share of at least floor, with its
      true accuracy. If even all the answerable pairs are under floor, answer
      them all.
    - Raise ValueError("no pair can be answered") if there are none, or all are
      at 0.5.

    Hints: sort by probability, highest first (np.argsort); np.cumsum gives the
    weight and the right weight answered at each step; a cutoff can only sit at
    the last of a run of equal probabilities. Sums of fractions come out a hair
    off (0.1 + 0.2 is not 0.3), so allow 1e-9 when comparing with target and floor.
    """
    raise NotImplementedError
