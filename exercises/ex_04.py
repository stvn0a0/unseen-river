"""Exercise 4: picking the game's pairs by a rule.

Read docs/lessons/04-the-game.md, then replace each `raise NotImplementedError`
and run
    .venv/Scripts/python -m pytest exercises/test_04.py
"""

from typing import NamedTuple


class Pair(NamedTuple):
    """Given. Nothing to do here."""

    pair_id: str
    cam_id: str
    name_a: str
    name_b: str
    level_a: float
    level_b: float

    @property
    def higher(self) -> str:
        return "A" if self.level_a > self.level_b else "B"

    @property
    def gap_ft(self) -> float:
        return round(abs(self.level_a - self.level_b), 4)


def eligible(samples: list[dict]) -> list[tuple[int, int]]:
    """The pairs (i, j), i < j, of one camera's photos that fit the rule.

    Each sample has "time" (like "2026-03-01T23:40:00", in UTC), "name" and
    "level" (feet). A pair fits if the photos are

    - 1 to 30 days apart, counting the time between them rounded to whole days
    - at most 60 minutes apart in time of day
    - at least 1.0 ft apart in level

    Hints: datetime.fromisoformat reads the time. Section 4 of the lesson has the
    trap. Levels have two decimals, but 1.13 - 0.13 is a hair under 1 on a
    computer, so round the difference to 4 decimals first.
    """
    raise NotImplementedError


def pick(cameras: dict[str, list[dict]], count: int = 70, seed: int = 2026) -> list[Pair]:
    """One random pair each from `count` random cameras that have one.

    - The same cameras and seed always give the same pairs, whatever order the
      dictionary is in.
    - If fewer cameras than `count` have a pair, use all of them.
    - Which photo is A is random.
    - pair_id is 10 random characters from a-z and 0-9.

    Hints: make one random.Random(seed) and use it for everything; sort the camera
    ids before you shuffle them.
    """
    raise NotImplementedError
