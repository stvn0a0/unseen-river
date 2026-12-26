"""Which photos each camera contributes, and the gauge reading joined to each.

All times are UTC without a zone. A photo's name ends in the moment it was
taken, and starts with the camera id and three underscores; a name in any other
format is ignored. Random draws are seeded from the camera id and don't depend
on the order of what they draw from.
"""

import random
from datetime import date, datetime, timedelta
from typing import NamedTuple

import numpy as np

FIRST_DAY, LAST_DAY = date(2025, 6, 15), date(2026, 12, 15)
MIDDAY_HOURS = range(10, 15)
MIN_PHOTOS = 200
MIN_SPAN = timedelta(days=360)


class Sample(NamedTuple):
    time: datetime
    name: str
    level: float


def taken_at(name: str) -> datetime | None:
    """When the photo was taken, going by its name, or None if the name doesn't say."""
    _, separator, stamp = name.rpartition("___")
    if not separator:
        return None
    try:
        return datetime.strptime(stamp, "%Y-%m-%dT%H-%M-%SZ.jpg")
    except ValueError:
        return None


def midday(names: list[str], lon: float) -> list[tuple[datetime, str]]:
    """(time, name) of the photos we may use, oldest first.

    Those taken from 10:00 to 14:59 local sun time (UTC + lon/15 hours), on a
    local date from FIRST_DAY to LAST_DAY.
    """
    kept = []
    for name in names:
        time = taken_at(name)
        if time is None:
            continue
        local = time + timedelta(hours=lon / 15)
        if local.hour in MIDDAY_HOURS and FIRST_DAY <= local.date() <= LAST_DAY:
            kept.append((time, name))
    return sorted(kept)


def join(photos: list[tuple[datetime, str]], times, levels, within_minutes: int = 30) -> list[Sample]:
    """Give each photo the nearest reading, dropping photos with none close enough.

    `times` must be in order. Of two readings equally near, the earlier one wins.
    """
    times = np.asarray(times, dtype="datetime64[s]")
    limit = np.timedelta64(within_minutes, "m")
    samples = []
    for time, name in photos:
        moment = np.datetime64(time, "s")
        after = int(np.searchsorted(times, moment))
        near = [i for i in (after - 1, after) if 0 <= i < len(times) and abs(times[i] - moment) <= limit]
        if near:
            nearest = min(near, key=lambda i: abs(times[i] - moment))
            samples.append(Sample(time, name, float(levels[nearest])))
    return samples


def _draw(pool: list[Sample], seed: str, n: int) -> list[Sample]:
    return random.Random(seed).sample(sorted(pool), min(n, len(pool)))


def choose(samples: list[Sample], cam_id: str, n: int = 200) -> list[Sample]:
    """n random samples (all of them if there are fewer), oldest first."""
    return sorted(_draw(samples, cam_id, n))


def extremes(samples: list[Sample], already: list[Sample], n: int = 100) -> list[Sample]:
    """Up to n/2 more samples from the highest water and n/2 from the lowest.

    High is at or above the level a tenth of the way down from the top, low the
    same from the bottom. None is in `already`, and none appears twice.
    """
    if not samples:
        return []
    cam_id = samples[0].name.rsplit("___", 1)[0]
    low, high = np.quantile([s.level for s in samples], [0.1, 0.9])
    taken = {s.name for s in already}
    extra = []
    for end, wanted in (("high", lambda s: s.level >= high), ("low", lambda s: s.level <= low)):
        pool = [s for s in samples if wanted(s) and s.name not in taken]
        drawn = _draw(pool, f"{cam_id} {end}", n // 2)
        taken.update(s.name for s in drawn)
        extra += drawn
    return sorted(extra)


def usable(samples: list[Sample]) -> str | None:
    """Why a camera with these joined samples can't be used, or None if it can."""
    if len(samples) < MIN_PHOTOS:
        return "few photos"
    times = [s.time for s in samples]
    if max(times) - min(times) < MIN_SPAN:
        return "under 12 months"
    return None
