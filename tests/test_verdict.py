import pytest

from unseen_river.verdict import Gain, final_verdict, practice_verdict, ship_finetuned

G = Gain


def test_practice():
    assert practice_verdict(0.35, [G(.10, .01, .2), G(.12, .02, .2)]) == "GO"
    assert practice_verdict(0.40, [G(.15, .05, .2), G(.10, -.01, .2)]) == "STOP"
    assert practice_verdict(0.34, [G(.15, .05, .2), G(.15, .05, .2)]) == "ASK"
    assert practice_verdict(0.40, [G(.09, .01, .2), G(.15, .05, .2)]) == "ASK"


def test_practice_stops_when_a_range_reaches_zero_or_lies_below_it():
    good = G(.15, .05, .2)
    assert practice_verdict(0.40, [good, G(.05, 0.0, .1)]) == "STOP"
    assert practice_verdict(0.40, [good, G(-.05, -.1, 0.0)]) == "STOP"
    assert practice_verdict(0.40, [good, G(-.10, -.2, -.01)]) == "STOP"
    assert practice_verdict(0.40, [G(-.10, -.2, -.01), good]) == "STOP"


@pytest.mark.parametrize("count", [0, 1, 3])
def test_practice_needs_both_season_methods(count):
    with pytest.raises(ValueError, match="both season methods"):
        practice_verdict(0.40, [G(.15, .05, .2)] * count)


def test_ship():
    assert ship_finetuned(G(.02, .001, .05)) and not ship_finetuned(G(.05, 0.0, .1))


def test_final():
    good = {k: G(.1, .01, .2) for k in ("season", "season_near", "brightness", "water")}
    assert final_verdict(0.45, good) == "STRONG"
    assert final_verdict(0.44, good) == "MODEST"
    assert final_verdict(0.50, good | {"water": G(.01, -.02, .1)}) == "MODEST"
    assert final_verdict(0.50, good | {"season_near": G(.05, 0.0, .1)}) == "WEAK"


def test_final_is_weak_when_only_the_season_method_is_not_beaten():
    good = {k: G(.1, .01, .2) for k in ("season", "season_near", "brightness", "water")}
    assert final_verdict(0.50, good | {"season": G(.05, 0.0, .1)}) == "WEAK"
