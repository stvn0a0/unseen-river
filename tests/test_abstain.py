""""Cannot tell": probabilities, the cutoff and the saved rule, on made-up pairs."""

from datetime import datetime, timedelta

import numpy as np
import pytest

from unseen_river import abstain, store
from unseen_river.abstain import Cutoff, fit_scale, pick_cutoff, probability

pytestmark = pytest.mark.filterwarnings("error")  # no overflow or division by zero, anywhere here


def made_up_pairs(scale=2.0, count=200_000):
    """Gaps, and for each pair whether it was right, with probability sigmoid(gap / scale)."""
    rng = np.random.default_rng(3)
    gaps = rng.uniform(0, 8, count)
    return gaps, rng.random(count) < 1 / (1 + np.exp(-gaps / scale))


def pairs(*groups):
    """prob and right from groups of (probability, how many pairs, how many of them right)."""
    prob = np.concatenate([np.full(count, p) for p, count, _ in groups])
    right = np.concatenate([np.arange(count) < good for _, count, good in groups]).astype(float)
    return prob, right


# Probability

def test_a_gap_of_nothing_is_a_coin_flip():
    assert probability(0, 3.0) == 0.5


def test_the_probability_is_the_sigmoid_of_the_gap_over_the_scale_whatever_its_sign():
    assert probability(2.0, 2.0) == pytest.approx(0.7310586)
    assert probability(-2.0, 2.0) == probability(2.0, 2.0)
    np.testing.assert_allclose(probability(np.array([0.0, -4.0]), 2.0), [0.5, 0.8807971])


@pytest.mark.parametrize("gap, scale", [(1, 0), (1, -2), (1, np.inf), (1, np.nan), (np.nan, 1), (np.inf, 1)])
def test_probability_refuses_what_has_no_answer(gap, scale):
    with pytest.raises(ValueError):
        probability(gap, scale)


# The scale

def test_the_fitted_scale_is_within_5_percent_of_the_one_the_pairs_were_made_with():
    gaps, correct = made_up_pairs(scale=2.0)
    assert fit_scale(gaps, correct) == pytest.approx(2.0, rel=0.05)


def test_the_sign_of_a_gap_doesnt_change_the_fit():
    gaps, correct = made_up_pairs(count=1000)
    assert fit_scale(-gaps, correct) == fit_scale(gaps, correct)


def test_a_weight_of_three_counts_a_pair_three_times():
    gaps, correct = np.array([1.0, 2.0, 3.0, 1.5]), np.array([0, 1, 1, 1])
    weighted = fit_scale(gaps, correct, weights=np.array([3, 1, 1, 1]))
    assert weighted == pytest.approx(fit_scale(gaps[[0, 0, 0, 1, 2, 3]], correct[[0, 0, 0, 1, 2, 3]]))
    assert weighted > fit_scale(gaps, correct)


def test_pairs_with_equal_scores_say_nothing_about_the_scale():
    gaps, correct = made_up_pairs(count=1000)
    with_ties = fit_scale(np.r_[gaps, np.zeros(500)], np.r_[correct, np.full(500, 0.5)])
    assert with_ties == pytest.approx(fit_scale(gaps, correct))


@pytest.mark.parametrize("share_right", [0.5, 0.2, 0.0])
def test_a_model_no_better_than_guessing_gets_the_largest_scale(share_right):
    gaps = np.tile([1.0, 2.0, 3.0], 10)
    correct = np.full(30, share_right)
    scale = fit_scale(gaps, correct)
    assert scale == 2.0 * abstain.SCALE_SPAN
    assert 0.5 < probability(2.0, scale) < 0.501


def test_a_perfect_model_gets_the_smallest_scale():
    gaps = np.array([0.0, 1.0, 2.0, 3.0])
    scale = fit_scale(gaps, np.array([0.5, 1, 1, 1]))
    assert scale == 2.0 / abstain.SCALE_SPAN
    assert probability(1.0, scale) == pytest.approx(1.0)


def test_with_no_gap_at_all_any_scale_does_and_it_is_1():
    assert fit_scale(np.zeros(4), np.full(4, 0.5)) == 1.0
    assert fit_scale(np.empty(0), np.empty(0)) == 1.0


@pytest.mark.parametrize("gaps, correct, weights", [
    ([1.0, np.nan], [1, 0], None),
    ([1.0], [1, 0], None),
    ([1.0, 2.0], [1, 2], None),
    ([1.0, 2.0], [1, 0], [1, -1]),
])
def test_fit_scale_refuses_pairs_that_make_no_sense(gaps, correct, weights):
    with pytest.raises(ValueError):
        fit_scale(np.array(gaps), np.array(correct), None if weights is None else np.array(weights))


# The cutoff

def test_cutoff_is_the_lowest_one_that_gets_80_percent_right():
    # Answering from 0.9 up: 10/10. From 0.8: 18/20. From 0.7: 24/30, just 80%. From 0.6: 29/40.
    prob, right = pairs((0.6, 10, 5), (0.9, 10, 10), (0.7, 10, 6), (0.8, 10, 8))
    assert pick_cutoff(prob, right) == pytest.approx(Cutoff(0.7, 0.75, 0.8))


def test_cutoff_is_the_lowest_even_after_the_accuracy_dips():
    # From 0.9 up: 100%. From 0.8: 50%. From 0.7: 90%.
    prob, right = pairs((0.9, 20, 20), (0.8, 20, 0), (0.7, 160, 160))
    assert pick_cutoff(prob, right) == pytest.approx(Cutoff(0.7, 1.0, 0.9))


def test_cutoff_answers_20_percent_when_80_percent_right_would_answer_5():
    prob, right = pairs((0.9, 5, 5), (0.8, 15, 9), (0.6, 80, 40))
    found = pick_cutoff(prob, right)
    assert (found.value, found.answered) == pytest.approx((0.8, 0.2))
    assert found.accuracy == pytest.approx(0.7)


def test_cutoff_answers_the_smallest_share_past_20_percent_when_nothing_reaches_80():
    prob, right = pairs((0.9, 10, 7), (0.8, 30, 15), (0.6, 60, 30))
    assert pick_cutoff(prob, right) == pytest.approx(Cutoff(0.8, 0.4, 0.55))


def test_cutoff_answers_pairs_of_the_same_probability_together():
    # Cut between them and the first 6 would be all right; they go in as one.
    prob, right = pairs((0.7, 10, 6))
    assert pick_cutoff(prob, right) == pytest.approx(Cutoff(0.7, 1.0, 0.6))


def test_cutoff_counts_weight_and_not_pairs():
    # One camera with 90 wrong pairs and one with 10 right pairs, each of weight 1.
    prob, right = pairs((0.6, 90, 0), (0.9, 10, 10))
    weights = np.r_[np.full(90, 1 / 90), np.full(10, 1 / 10)]
    assert pick_cutoff(prob, right, weights=weights) == pytest.approx(Cutoff(0.9, 0.5, 1.0))


def test_cutoff_takes_a_share_that_only_rounding_puts_under_the_floor():
    # Eight weights of 0.1 add up to 0.7999999999999999.
    prob = np.linspace(0.99, 0.6, 10)
    found = pick_cutoff(prob, np.r_[np.ones(8), 0.0, 0.0], target=1.0, floor=0.8, weights=np.full(10, 0.1))
    assert found.value == prob[7] and found.answered == pytest.approx(0.8)


def test_cutoff_never_answers_pairs_with_equal_scores():
    # They are half right, and count among all pairs, but the model has no photo to pick.
    prob, right = pairs((0.9, 60, 60), (0.5, 40, 0))
    right[60:] = 0.5
    assert pick_cutoff(prob, right) == pytest.approx(Cutoff(0.9, 0.6, 1.0))
    assert pick_cutoff(prob, right, floor=0.9) == pytest.approx(Cutoff(0.9, 0.6, 1.0))


@pytest.mark.parametrize("prob", [[], [0.5, 0.5]])
def test_cutoff_refuses_when_no_pair_could_be_answered(prob):
    with pytest.raises(ValueError, match="no pair"):
        pick_cutoff(np.array(prob), np.full(len(prob), 0.5))


# Which pairs are used

def camera(cam_id="pr", levels=range(12), days=None, lon=0.0):
    days = range(len(levels)) if days is None else days
    times = [datetime(2026, 1, 1, 12) + timedelta(days=int(day)) for day in days]
    return store.CameraRecord(
        cam_id=cam_id, site="s", huc4="0101", lat=40.0, lon=lon, state="NY", tidal=False,
        times=np.array(times, dtype="datetime64[s]"), names=[f"{n}.jpg" for n in range(len(levels))],
        levels=np.array(levels, dtype=float), extra=[])


def test_each_camera_has_the_same_total_weight():
    cams = [camera("a", levels=range(6)), camera("b", levels=range(12))]
    gaps, right, weights, used = abstain.camera_pairs(cams, [cam.levels * 2 for cam in cams])
    assert used == 2 and len(gaps) == 15 + 66
    assert weights[:15].sum() == pytest.approx(1) and weights[15:].sum() == pytest.approx(1)
    assert gaps.min() == 2 and (right == 1).all()


def test_a_pair_is_right_wrong_or_half_right():
    levels = np.arange(5.0)
    pred = np.array([0.0, 2.0, 1.0, 3.0, 3.0])
    gaps, right, _, _ = abstain.camera_pairs([camera(levels=levels)], [pred])
    assert len(gaps) == 10
    assert sorted(right) == [0, 0.5] + [1] * 8
    assert gaps[right == 0.5] == 0 and gaps[right == 0] == 1


def test_only_pairs_close_in_date_with_different_levels_are_used():
    # Days 1 to 6 and 366 (New Year's Day again) are close; day 182 is close to none of them.
    cam = camera(levels=[1, 2, 3, 4, 5, 5, 9], days=[0, 1, 2, 3, 4, 365, 181])
    gaps, _, _, used = abstain.camera_pairs([cam], [np.arange(7.0)])
    assert used == 1 and len(gaps) == 15 - 1  # 6 close photos, one pair of equal levels


def test_a_camera_with_fewer_than_10_usable_pairs_is_left_out():
    cams = [camera("few", levels=range(4)), camera("ten", levels=range(5)), camera("flat", levels=[1] * 8),
            camera("none", levels=[])]
    preds = [np.arange(4.0), np.arange(5.0), np.arange(8.0), np.empty(0)]
    gaps, right, weights, used = abstain.camera_pairs(cams, preds)
    assert used == 1 and len(gaps) == len(right) == len(weights) == 10


def test_a_score_that_is_not_a_number_is_refused():
    with pytest.raises(ValueError, match="finite"):
        abstain.camera_pairs([camera()], [np.r_[np.nan, np.arange(11.0)]])


# The saved rule

@pytest.fixture
def saved(tmp_path):
    path = tmp_path / "abstain.json"
    store.write_json(path, dict(model="m1", scale=2.0, cutoff=float(probability(1.0, 2.0))))
    return path


def test_the_saved_rule_picks_the_higher_score_or_cannot_tell(saved):
    judge = abstain.load_rule("m1", saved)
    assert judge(5.0, 1.0) == ("first", pytest.approx(0.8807971))
    assert judge(1.0, 5.0) == ("second", pytest.approx(0.8807971))
    assert judge(1.0, 1.5) == (abstain.CANNOT_TELL, pytest.approx(0.5621765))


def test_a_gap_exactly_at_the_cutoff_is_answered(saved):
    assert abstain.load_rule("m1", saved)(1.0, 0.0)[0] == "first"


def test_equal_scores_are_never_answered(tmp_path):
    path = tmp_path / "abstain.json"
    store.write_json(path, dict(model="m1", scale=2.0, cutoff=0.5))
    assert abstain.load_rule("m1", path)(3.0, 3.0) == (abstain.CANNOT_TELL, 0.5)


def test_the_gap_of_two_low_precision_scores_is_not_rounded(saved):
    first, second = np.float32(1.1), np.float32(0.1)
    assert float(first - second) != float(first) - float(second)
    _, chance = abstain.load_rule("m1", saved)(first, second)
    assert chance == probability(float(first) - float(second), 2.0)


def test_applying_the_rule_to_many_pairs_answers_what_judging_each_does(saved):
    first, right = np.array([1.0, 1.2, 0.4, 0.0, 6.0]), np.array([1, 0, 1, 0.5, 1])
    weights = np.array([1.0, 2, 3, 4, 5])
    judge = abstain.load_rule("m1", saved)
    told = np.array([judge(score, 0.0)[0] != abstain.CANNOT_TELL for score in first])
    assert told.tolist() == [True, True, False, False, True]
    found = abstain.apply_rule(abstain.saved_rule("m1", saved), first, right, weights)
    assert found == pytest.approx((8 / 15, 6 / 8))


def test_applying_the_rule_with_nothing_to_answer(saved):
    rule = abstain.saved_rule("m1", saved)
    assert np.isnan(abstain.apply_rule(rule, *[np.empty(0)] * 3)).all()
    answered, accuracy = abstain.apply_rule(rule, np.array([0.1]), np.ones(1), np.ones(1))
    assert answered == 0 and np.isnan(accuracy)


def test_a_rule_made_for_another_model_is_refused(saved):
    with pytest.raises(ValueError, match="another model"):
        abstain.load_rule("m2", saved)


def test_a_missing_rule_says_how_to_make_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="06c_abstain.py"):
        abstain.load_rule("m1", tmp_path / "abstain.json")


# Which model a rule belongs to

SETTINGS = dict(backbone="siglip2", size=224, penalty=3)


def run_folder(root, weights=b"weights"):
    folder = root / "data" / "runs" / "best"
    folder.mkdir(parents=True, exist_ok=True)
    store.write_json(folder / "run.json", dict(epoch=2))
    (folder / "epoch-2.safetensors").write_bytes(weights)
    return dict(ships="finetuned", run="data/runs/best", inputs=dict(train="abc"))


def test_the_fine_tuned_model_is_known_by_its_weights(tmp_path):
    decision = run_folder(tmp_path)
    first = abstain.model_id(decision, SETTINGS, tmp_path)
    assert first.startswith("finetuned:") and first == abstain.model_id(decision, SETTINGS, tmp_path)
    run_folder(tmp_path, b"other weights")
    assert abstain.model_id(decision, SETTINGS, tmp_path) != first


def test_the_small_layer_is_known_by_its_settings_and_training_photos(tmp_path):
    decision = dict(ships="small_layer", inputs=dict(train="abc"))
    first = abstain.model_id(decision, SETTINGS, tmp_path)
    assert first.startswith("small_layer:")
    assert abstain.model_id(decision, SETTINGS | dict(penalty=10), tmp_path) != first
    assert abstain.model_id(decision | dict(inputs=dict(train="abd")), SETTINGS, tmp_path) != first
