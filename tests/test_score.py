import numpy as np
import pytest

from unseen_river.score import basin_range, close_date_mask, pairs_right, rank_agreement


def test_perfect_and_reversed_order():
    y = np.arange(20.0)
    assert rank_agreement(y, y) == 1.0
    assert rank_agreement(-y, y) == -1.0


def test_equal_levels_are_left_out_and_tied_guesses_earn_nothing():
    y = np.array([1.0] * 10 + [2.0] * 10)
    assert rank_agreement(np.r_[np.zeros(10), np.ones(10)], y) == 1.0
    assert rank_agreement(np.zeros(20), y) == 0.0


def test_flat_river_has_no_score():
    assert np.isnan(rank_agreement(np.arange(20.0), np.ones(20)))


def test_close_dates_wrap_at_new_year():
    m = close_date_mask(np.array([360, 5, 100]))
    assert m[0, 1] and not m[0, 2]


def test_range_resamples_whole_basins():
    v = np.array([0.0] * 50 + [1.0])
    _, low_split, high_split = basin_range(v, [str(i) for i in range(51)])
    _, low, high = basin_range(v, ["a"] * 50 + ["b"])
    assert (low_split, high_split) == (0.0, 0.0) and (low, high) == (0.0, 1.0)


def test_pairs_right():
    assert pairs_right(0.30) == pytest.approx(0.65)
