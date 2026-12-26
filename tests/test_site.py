"""The page is filled in from the final result, never by hand."""

import copy
import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("build_site", ROOT / "scripts" / "12_build_site.py")
script = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(script)

RESULT = json.loads((ROOT / "results" / "final" / "result.json").read_bytes())
SPLIT = json.loads((ROOT / "rules" / "split.json").read_bytes())
GAME = dict(opening="p1", played=70, removed=dict(face=1, view=2), steven=dict(right=41, wrong=20, unsure=6),
            model=dict(right=52, wrong=15), pairs=[dict(id="p1")])
FAILURE = dict(cam_id="WI_Bad_River", river="Bad River", state="Wisconsin", right_of_100=51, model="B", higher="A",
               confidence=0.93, gap_ft=2.14, date_a="2026-03-01", date_b="2026-03-10", photo_a="fail-1-a.webp",
               photo_b="fail-1-b.webp")


def build(result=RESULT, game=GAME, failures=(FAILURE,)):
    return script.build(result, SPLIT, game, list(failures))


def words(page):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", page))


def test_the_headline_numbers_are_those_of_the_result():
    text = words(build())
    for piece in ("105 cameras", "74 of 100", "20,999 photos", "44 river basins", "324 cameras", "15 of the 105",
                  "about 65 of 100", "76 of 100", "77 of 100", "0.002"):
        assert piece in text, piece


def test_every_method_has_its_two_numbers():
    table = re.search(r'<table class="methods">.*?</table>', build(), re.S)[0]
    rows = re.findall(r'<tr[^>]*><th scope="row">(.*?)</th><td>(\d+)</td><td>(\d+)</td></tr>', table, re.S)
    assert [(words(name).strip(), int(close), int(every)) for name, close, every in rows] == [
        ("Trained model", 74, 78), ("Small trained layer", 68, 71), ("Amount of water in the picture", 59, 63),
        ("Time of year, nearby cameras", 56, 63), ("Time of year", 54, 61), ("Brightness and color", 50, 49)]


def test_every_number_on_the_page_comes_from_the_result():
    """Another result changes every place that names a number of it."""
    other = copy.deepcopy(RESULT)
    for column in other["summary"].values():
        for found in column.values():
            for key in ("low", "median", "high"):
                found[key] = found[key] / 2 - 0.3
    for scored in other["scores"] + other["shortcuts"]["scores"]:
        scored["close_date"] = (scored["close_date"] or 0) / 2 - 0.3
    other["cannot_tell"].update(answered=0.31, accuracy=0.42)
    other["cannot_tell"]["practice"].update(accuracy=0.43)
    text = words(build(other))
    for old in ("74 of 100", "78", "about 65 of 100", "76 of 100", "77 of 100", "15 of the 105", "56"):
        assert not re.search(rf"\b{old}\b", text), old


def test_a_rehearsal_never_becomes_the_page():
    with pytest.raises(ValueError, match="rehearsal"):
        build(RESULT | dict(rehearsal=True))


def test_nothing_is_left_to_fill_in():
    assert not re.search(r"\{\{|\}\}", build())
    with pytest.raises(KeyError):
        script.fill("{{no_such_number}}", {})


def test_my_score_and_the_removed_pairs_are_told():
    text = words(build())
    assert "67 pairs" in text and "I got 41 right" in text and "The model got 52" in text
    assert "3 of the 70" in text


def test_the_failures_name_the_place_and_both_answers():
    text = words(build())
    assert "Bad River, Wisconsin" in text and "93% sure" in text and "2.1 feet" in text and "51 of 100" in text


@pytest.mark.parametrize("feet, says", [
    (0.02, "less than an inch"), (0.08, "less than an inch"), (0.09, "1 inch"), (0.25, "3 inches"), (0.94, "11 inches"),
    (0.97, "1.0 feet"), (2.14, "2.1 feet")])
def test_a_small_gap_is_told_in_inches(feet, says):
    assert script.gap_words(feet) == says


def test_the_page_says_that_the_games_pairs_are_easier():
    assert "at least a foot apart, so they are easier" in words(build())


def test_the_page_needs_nothing_from_elsewhere():
    page = build()
    assert not re.search(r'(?:src|srcset)="(?:https?:)?//', page)
    assert not re.search(r'<link[^>]+href="https?:', page)
    assert " style=" not in page and "<style" not in page  # the page's own rule forbids both
    styles = (ROOT / "site" / "style.css").read_text(encoding="utf-8")
    assert "http" not in styles and "@import" not in styles


def test_the_footer_says_what_this_is_not():
    text = words(build())
    assert "not a flood warning" in text.lower() and "provisional" in text and "US Geological Survey" in text
    assert "nothing about who gave it" in text and "random sample" in text
    assert "https://www.weather.gov" in build() and "https://www.usgs.gov" in build()


def test_the_browser_is_told_to_load_nothing_else():
    headers = (ROOT / "site" / "_headers").read_text(encoding="utf-8")
    assert "default-src 'self'" in headers and "unsafe" not in headers and "frame-ancestors 'none'" in headers
