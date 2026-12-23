"""Which photos each camera contributes, and the reading joined to each."""

import os
import subprocess
import sys
from datetime import datetime, timedelta

import numpy as np
import pytest

from unseen_river.sampling import Sample, choose, extremes, join, midday, taken_at, usable

ALASKA = -150.0  # local sun time is UTC - 10 h
NOON = datetime(2026, 5, 1, 12, 0)


def photo(moment: datetime, cam: str = "cam") -> str:
    return f"{cam}___{moment:%Y-%m-%dT%H-%M-%S}Z.jpg"


def samples(count: int, days: float = 400, cam: str = "cam") -> list[Sample]:
    """count samples spread evenly over `days`, each level higher than the last."""
    step = timedelta(days=days) / max(count - 1, 1)
    return [Sample(NOON + i * step, photo(NOON + i * step, cam), float(i)) for i in range(count)]


def test_midday_goes_by_local_sun_time():
    kept, dropped = datetime(2026, 5, 1, 22, 30), datetime(2026, 5, 1, 12, 30)
    assert midday([photo(dropped), photo(kept)], ALASKA) == [(kept, photo(kept))]


def test_midday_runs_from_10_00_to_14_59():
    times = [datetime(2026, 5, 1, h, m, s) for h, m, s in [(9, 59, 59), (10, 0, 0), (14, 59, 59), (15, 0, 0)]]
    assert [t for t, _ in midday([photo(t) for t in times], 0.0)] == times[1:3]


def test_midday_dates_are_local_at_far_west_and_east_longitudes():
    # Longitude -170 is UTC - 11:20, so these are early afternoon of the day before.
    too_early, last = datetime(2025, 6, 15, 0, 30), datetime(2026, 12, 16, 0, 30)
    assert [t for t, _ in midday([photo(too_early), photo(last)], -170.0)] == [last]
    # Longitude 170 is UTC + 11:20, so these are late morning of the day after.
    first, too_late = datetime(2025, 6, 14, 23, 0), datetime(2026, 12, 15, 23, 0)
    assert [t for t, _ in midday([photo(first), photo(too_late)], 170.0)] == [first]


def test_midday_orders_by_time():
    later, sooner = NOON + timedelta(days=1), NOON
    assert [t for t, _ in midday([photo(later), photo(sooner)], 0.0)] == [sooner, later]


def joined(*readings):
    """Join one photo at NOON to readings given as (minutes from NOON, level)."""
    times = np.array([NOON + timedelta(minutes=m) for m, _ in readings], dtype="datetime64[s]")
    return join([(NOON, "p")], times, np.array([level for _, level in readings]))


def test_join_takes_a_reading_up_to_30_minutes_away():
    assert joined((30, 2.0)) == [Sample(NOON, "p", 2.0)]
    assert joined((-30, 2.0)) == [Sample(NOON, "p", 2.0)]
    assert joined((31, 2.0)) == []
    assert joined((-31, 2.0)) == []
    assert joined() == []


def test_join_takes_the_nearer_of_two_readings():
    assert joined((-10, 1.0), (5, 2.0))[0].level == 2.0
    assert joined((-5, 1.0), (10, 2.0))[0].level == 1.0
    assert joined((-5, 1.0), (5, 2.0))[0].level == 1.0  # a tie goes to the earlier one


def test_choose_is_the_same_every_time_without_repeats():
    pool = samples(1000)
    first = choose(pool, "cam")
    assert first == choose(pool[::-1], "cam")
    assert len(first) == 200 == len({s.name for s in first})
    assert first == sorted(first)
    assert choose(pool, "other") != first
    assert choose(pool[:5], "cam") == pool[:5]


def test_extremes_come_from_the_top_and_bottom_tenth():
    pool = samples(2000)
    already = choose(pool, "cam")
    extra = extremes(pool, already)
    assert len(extra) == 100 == len({s.name for s in extra})
    assert not {s.name for s in extra} & {s.name for s in already}
    assert sum(s.level >= 1800 for s in extra) == 50
    assert sum(s.level < 200 for s in extra) == 50
    assert extra == extremes(pool[::-1], already)


def test_extremes_return_what_there_is():
    pool = samples(100)
    already = [pool[0], pool[99]]
    assert extremes(pool, already) == pool[1:10] + pool[90:99]
    assert extremes([], []) == []


def test_extremes_of_a_flat_river_repeat_no_photo():
    pool = [s._replace(level=1.0) for s in samples(80)]
    extra = extremes(pool, pool[:10])
    assert len(extra) == 70 == len({s.name for s in extra})


def test_choices_do_not_depend_on_the_python_run():
    code = (
        "from datetime import datetime, timedelta\n"
        "from unseen_river.sampling import Sample, choose, extremes\n"
        "pool = [Sample(datetime(2026, 1, 1) + timedelta(hours=i), f'cam___{i:04}', float(i)) for i in range(2000)]\n"
        "chosen = choose(pool, 'cam')\n"
        "print([s.name for s in chosen + extremes(pool, chosen)])\n"
    )
    runs = {
        subprocess.run([sys.executable, "-c", code], env={**os.environ, "PYTHONHASHSEED": seed},
                       capture_output=True, text=True, check=True).stdout
        for seed in ("1", "2")
    }
    assert len(runs) == 1


def test_usable_needs_enough_photos_over_enough_time():
    assert usable(samples(199)) == "few photos"
    assert usable(samples(200, days=300)) == "under 12 months"
    assert usable(samples(200, days=359.9)) == "under 12 months"
    assert usable(samples(200, days=360)) is None
    assert usable(samples(200, days=365)) is None
    assert usable([]) == "few photos"


@pytest.mark.parametrize("name", [
    "no-separator.jpg", "cam___yesterday.jpg", "cam___2026-05-01T12-00-00Z.png",
    "cam___2026-13-01T12-00-00Z.jpg", "",
])
def test_midday_ignores_a_name_in_another_format(name):
    assert taken_at(name) is None
    assert midday([name, photo(NOON)], 0.0) == [(NOON, photo(NOON))]


def test_taken_at_reads_the_time_in_the_name():
    assert taken_at(photo(NOON)) == NOON


def test_a_camera_id_may_hold_the_separator():
    name = photo(NOON, "NY___east___bank")
    assert taken_at(name) == NOON
    assert taken_at(f"{NOON:%Y-%m-%dT%H-%M-%S}Z.jpg") is None
