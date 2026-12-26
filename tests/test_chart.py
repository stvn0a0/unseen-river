"""The README's chart shows the numbers of the final result."""

import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("chart", ROOT / "scripts" / "08_chart.py")
chart = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(chart)


def result(rehearsal=False):
    scores = dict(finetuned=0.5, small_layer=0.4, water=0.3, season_near=0.2, season=0.1, brightness=0.0)
    return dict(rehearsal=rehearsal, summary=dict(close_date={
        name: dict(median=score, low=score - 0.1, high=score + 0.1, cameras=7) for name, score in scores.items()}))


def test_each_method_has_its_number_and_its_place():
    drawn = chart.draw(result())
    assert re.findall(r'text-anchor="end">(\d+)<', drawn) == ["75", "70", "65", "60", "55", "50"]
    places = [float(x) for x in re.findall(r'<circle cx="([\d.]+)"', drawn)]
    assert places == sorted(places, reverse=True)
    assert places[-1] == pytest.approx(chart.place(50), abs=0.1)
    assert "on 7 cameras" in drawn


def test_a_rehearsal_is_never_drawn():
    with pytest.raises(ValueError, match="rehearsal"):
        chart.draw(result(rehearsal=True))


def test_the_saved_chart_is_that_of_the_saved_result():
    saved = json.loads(chart.RESULT.read_text(encoding="utf-8"))
    assert chart.CHART.read_text(encoding="utf-8") == chart.draw(saved)
