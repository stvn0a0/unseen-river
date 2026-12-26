"""The rule that picks the pairs of the game."""

import random
import re
from datetime import datetime, timedelta

import pytest

from unseen_river import game_pairs

START = datetime(2026, 3, 1, 23, 40)  # near midnight UTC, as for a camera in Alaska


def sample(days=0, minutes=0, level=5.0, cam="cam"):
    time = START + timedelta(days=days, minutes=minutes)
    return dict(time=time.isoformat(), name=f"{cam}___{time:%Y-%m-%dT%H-%M-%SZ}.jpg", level=level)


def cameras(count, seed=0):
    """Made-up cameras with 12 photos each, on different days, with random levels."""
    draw = random.Random(seed)
    return {f"WI_River_{n:04d}": [sample(days=2 * day, minutes=draw.randint(-25, 25), level=round(draw.uniform(1, 9), 2),
                                         cam=f"WI_River_{n:04d}") for day in range(12)] for n in range(count)}


@pytest.mark.parametrize("other, fits", [
    (dict(days=1, level=6.0), True),
    (dict(days=30, level=6.0), True),
    (dict(days=31, level=6.0), False),
    (dict(days=3, minutes=60, level=6.0), True),
    (dict(days=3, minutes=-60, level=6.0), True),
    (dict(days=3, minutes=61, level=6.0), False),
    (dict(days=3, minutes=-61, level=6.0), False),
    (dict(minutes=45, level=6.0), False),  # the same day
    (dict(days=3, level=5.99), False),
    (dict(days=3, level=4.0), True),
])
def test_only_pairs_inside_every_limit_are_eligible(other, fits):
    assert game_pairs.eligible([sample(), sample(**other)]) == ([(0, 1)] if fits else [])


def test_a_gap_of_exactly_one_foot_counts_whatever_the_rounding():
    short = [(cm / 100, (cm + 100) / 100) for cm in range(1, 700) if (cm + 100) / 100 - cm / 100 < 1.0]
    assert short  # a computer makes a little less than 1 of these
    for low, high in short:
        assert game_pairs.eligible([sample(level=low), sample(days=1, level=high)]) == [(0, 1)]


def test_one_pair_per_camera_and_the_same_draw_every_time():
    made_up = cameras(90)
    pairs = game_pairs.pick(made_up)
    assert len(pairs) == 70 == len({pair.cam_id for pair in pairs})
    assert game_pairs.pick(dict(reversed(made_up.items()))) == pairs
    assert game_pairs.pick(made_up, seed=1) != pairs
    for pair in pairs:
        by_name = {photo["name"]: photo for photo in made_up[pair.cam_id]}
        assert (by_name[pair.name_a]["level"], by_name[pair.name_b]["level"]) == (pair.level_a, pair.level_b)
        assert game_pairs.eligible([by_name[pair.name_a], by_name[pair.name_b]]) == [(0, 1)]


def test_a_camera_without_a_pair_is_passed_over():
    made_up = cameras(3) | {"WI_Flat": [sample(days=day) for day in range(5)]}
    assert {pair.cam_id for pair in game_pairs.pick(made_up)} == {f"WI_River_{n:04d}" for n in range(3)}


def test_a_and_b_are_higher_about_equally_often_and_so_is_the_later_photo():
    pairs = game_pairs.pick(cameras(1000), count=1000)
    assert 450 <= sum(pair.higher == "A" for pair in pairs) <= 550
    assert 450 <= sum(pair.name_a > pair.name_b for pair in pairs) <= 550


def test_the_higher_photo_and_the_gap_follow_the_gauge():
    pair = game_pairs.Pair("x", "cam", "a.jpg", "b.jpg", 2.4, 3.65)
    assert (pair.higher, pair.gap_ft) == ("B", 1.25)
    assert game_pairs.Pair("x", "cam", "a.jpg", "b.jpg", 3.65, 2.4).higher == "A"


def test_the_ids_say_nothing():
    ids = [pair.pair_id for pair in game_pairs.pick(cameras(90))]
    assert len(set(ids)) == 70
    assert all(re.fullmatch(r"[a-z0-9]{10}", pair_id) for pair_id in ids)
    assert not any("2026" in pair_id or "river" in pair_id for pair_id in ids)
