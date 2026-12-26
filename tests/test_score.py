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


def test_pair_mask_limits_which_pairs_count():
    y = np.arange(20.0)
    pred = y.copy()
    pred[0] = 99.0
    without_first = np.ones((20, 20), bool)
    without_first[0, :] = without_first[:, 0] = False
    assert rank_agreement(pred, y) == pytest.approx(0.8)
    assert rank_agreement(pred, y, without_first) == 1.0


def test_a_score_needs_ten_pairs_with_different_levels():
    nine = np.r_[np.zeros(9), 1.0]
    ten = np.r_[np.zeros(10), 1.0]
    assert np.isnan(rank_agreement(nine, nine))
    assert rank_agreement(ten, ten) == 1.0


def test_range_ignores_cameras_with_no_score():
    scored = basin_range(np.array([0.2, 0.4]), ["b", "c"])
    assert basin_range(np.array([np.nan, 0.2, 0.4]), ["a", "b", "c"]) == scored


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("which", ["pred", "level"])
def test_non_finite_input_is_an_error(which, bad):
    arrays = {"pred": np.arange(20.0), "level": np.arange(20.0)}
    arrays[which][3] = bad
    with pytest.raises(ValueError):
        rank_agreement(**arrays)


@pytest.mark.parametrize(
    "pred, level",
    [
        (np.arange(21.0), np.arange(20.0)),
        (np.arange(19.0), np.arange(20.0)),
        (np.arange(20.0).reshape(20, 1), np.arange(20.0)),
        (np.arange(20.0), np.arange(20.0).reshape(20, 1)),
    ],
)
def test_mismatched_shapes_are_an_error(pred, level):
    with pytest.raises(ValueError, match="1-D"):
        rank_agreement(pred, level)


def test_range_median_is_over_cameras():
    # The mean is 0.47 and the median of the basin medians is 0.6.
    values = np.array([0.1, 0.2, 0.3, 0.4, 0.9, 0.6, 0.8])
    median, _, _ = basin_range(values, ["a"] * 5 + ["b", "c"])
    assert median == 0.4


@pytest.mark.parametrize("values", [[], [np.nan, np.nan]])
def test_range_with_no_scored_camera_is_an_error(values):
    with pytest.raises(ValueError, match="no camera has a score"):
        basin_range(np.array(values, float), ["a"] * len(values))
