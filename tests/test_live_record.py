"""Counting the live record: each new photo against its camera's 30 days before."""

from datetime import date, timedelta

import pytest

from unseen_river import daily

FIRST = date(2026, 12, 31)


def shot(level, score, season=0.0):
    return dict(time="2026-12-31T18:00:00", name="x.jpg", level=level, score=score, season=season)


def day(offset, shots, missing=(), background=False):
    return dict(day=f"{FIRST + timedelta(days=offset)}", background=background, shots=shots,
                missing={cam: "no photo" for cam in missing})


def test_a_new_photo_is_compared_with_those_before_it():
    earlier = [shot(1.0, -2.0, 5.0), shot(3.0, 4.0, 1.0), shot(2.0, 9.0, 0.0)]
    # new: level 2.0, score 3.0. Right on the first two, and the third has the same level
    assert daily.compare(shot(2.0, 3.0, 2.0), earlier) == dict(pairs=2, model=2.0, season=0.0)


def test_equal_scores_count_half():
    assert daily.compare(shot(2.0, 3.0, 1.0), [shot(1.0, 3.0, 1.0)]) == dict(pairs=1, model=0.5, season=0.5)


def test_a_day_counts_only_pairs_with_the_new_photo():
    days = [day(-31, dict(a=shot(9.0, -9.0))),  # 31 days before the first: too old, and wrong
            day(-30, dict(a=shot(1.0, 1.0)), background=True), day(-1, dict(a=shot(2.0, 2.0)), background=True),
            day(0, dict(a=shot(3.0, 3.0)))]
    found = daily.summary(days)
    assert found["pairs"] == 2 and found["model"] == 1.0  # not the pair inside the background


def test_every_camera_counts_the_same():
    background = [day(-n, dict(a=shot(1.0, 1.0)) | (dict(b=shot(1.0, 1.0)) if n == 1 else {}), background=True)
                  for n in range(1, 11)]
    found = daily.summary(background + [day(0, dict(a=shot(2.0, 2.0), b=shot(2.0, 0.0)))])
    assert found["pairs"] == 11 and found["cameras"] == 2
    assert found["model"] == 0.5  # a has 10 of 10 right and b 0 of 1


def test_the_running_number_adds_up_all_days():
    days = [day(-1, dict(a=shot(1.0, 1.0, 1.0)), background=True), day(0, dict(a=shot(2.0, 2.0, 0.0))),
            day(1, dict(a=shot(3.0, 0.0, 0.5)))]
    # day 0: right, season wrong. Day 1 against two: the model wrong twice, the season right once
    found = daily.summary(days)
    assert (found["began"], found["day"], found["days"], found["pairs"]) == ("2026-12-31", "2027-01-01", 2, 3)
    assert found["model"] == pytest.approx(1 / 3, abs=1e-4) and found["season"] == pytest.approx(1 / 3, abs=1e-4)
    assert found["today"] == dict(cameras=1, pairs=2, model=0.0, season=0.5)


def test_missing_cameras_are_counted_by_reason():
    record = day(0, dict(a=shot(1.0, 1.0)), missing=("b", "c"))
    record["missing"]["d"] = "no reading"
    assert daily.summary([record])["missing"] == {"no photo": 2, "no reading": 1}


def test_a_record_without_pairs_yet_has_no_numbers():
    found = daily.summary([day(0, dict(a=shot(1.0, 1.0)))])
    assert found["pairs"] == 0 and found["model"] is None and found["season"] is None
    assert daily.summary([day(-1, dict(a=shot(1.0, 1.0)), background=True)]) is None  # it hasn't begun


def test_a_missed_day_leaves_a_gap_but_no_mistake():
    days = [day(0, dict(a=shot(1.0, 1.0))), day(3, dict(a=shot(2.0, 2.0)))]
    assert daily.summary(days)["days"] == 2 and daily.summary(days)["pairs"] == 1


@pytest.mark.parametrize("background, counted, lost", [
    ((-2, -1), (0, 1, 2), 0),
    ((-2, -1), (0, 3), 2),
    ((-2, -1), (2, 3), 2),  # the first days after the background
    ((-5, -1), (0,), 0),  # a hole in the background isn't a lost day
    ((), (0, 1), 0),
    ((), (0, 4), 3),
])
def test_lost_days_are_counted(background, counted, lost):
    days = [day(n, dict(a=shot(1.0, 1.0)), background=True) for n in background] + [day(n, dict(a=shot(2.0, 2.0))) for n in counted]
    assert daily.summary(days)["lost"] == lost


@pytest.mark.parametrize("last, newest, expected", [
    (date(2026, 12, 30), date(2026, 12, 31), [date(2026, 12, 31)]),
    (date(2026, 12, 28), date(2026, 12, 31), [date(2026, 12, 29), date(2026, 12, 30), date(2026, 12, 31)]),
    (date(2026, 12, 31), date(2026, 12, 31), []),
    (date(2027, 1, 2), date(2026, 12, 31), []),
    (date(2026, 12, 1), date(2026, 12, 31), [date(2026, 12, day) for day in range(25, 32)]),
])
def test_missed_days_are_made_up_for_up_to_a_week(last, newest, expected):
    assert daily.days_to_do(last, newest) == expected
