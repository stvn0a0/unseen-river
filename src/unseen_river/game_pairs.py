"""Which pairs of photos the game shows. The rule is in rules/GAME.md.

It sees only when the photos were taken and what the gauge said, never what a
model answered.
"""

import itertools
import random
import string
from datetime import datetime, timedelta
from typing import NamedTuple

from unseen_river import store

DAYS = range(1, 31)
MINUTES = 60  # apart in time of day, at most
FEET = 1.0  # apart by the gauge, at least
COUNT, SEED = 70, 2026
ID_LETTERS = string.ascii_lowercase + string.digits


def open_final_cameras() -> None:
    """Let the game read the final cameras. Refused until the final test has its result."""
    if not (store.ROOT / "results" / "final" / "RESULT.md").exists():
        raise store.FinalTestLocked("the final test has no result yet, and its cameras stay closed until then")
    store.unlock_final()


class Pair(NamedTuple):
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


def days_apart(one: datetime, other: datetime) -> tuple[int, timedelta]:
    """Whole days between two moments, and how far apart they are in time of day."""
    apart = abs(one - other)
    days = round(apart / timedelta(days=1))
    return days, abs(apart - timedelta(days=days))


def eligible(samples: list[dict]) -> list[tuple[int, int]]:
    """The pairs of one camera's photos, by position, that fit the rule."""
    times = [datetime.fromisoformat(sample["time"]) for sample in samples]
    found = []
    for i, j in itertools.combinations(range(len(samples)), 2):
        days, off = days_apart(times[i], times[j])
        gap = round(abs(samples[i]["level"] - samples[j]["level"]), 4)  # the gauge has two decimals
        if days in DAYS and off <= timedelta(minutes=MINUTES) and gap >= FEET:
            found.append((i, j))
    return found


def pick(cameras: dict[str, list[dict]], count: int = COUNT, seed: int = SEED) -> list[Pair]:
    """One random pair each from `count` random cameras, or from all that have one if they are fewer."""
    draw = random.Random(seed)
    order = sorted(cameras)
    draw.shuffle(order)
    pairs = []
    for cam_id in order:
        if len(pairs) == count:
            break
        if fits := eligible(cameras[cam_id]):
            both = [cameras[cam_id][position] for position in draw.choice(fits)]
            draw.shuffle(both)  # which one is A
            a, b = both
            pair_id = "".join(draw.choices(ID_LETTERS, k=10))
            pairs.append(Pair(pair_id, cam_id, a["name"], b["name"], a["level"], b["level"]))
    return pairs
