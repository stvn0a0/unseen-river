"""The pages for checking the snow flag by eye, on made-up photos."""

import csv
import importlib.util
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from test_shortcuts import camera, project  # noqa: F401  (project is a fixture)
from unseen_river import shortcuts, store

SPEC = importlib.util.spec_from_file_location("snow_sheet", Path(__file__).parents[1] / "scripts" / "snow_sheet.py")
sheet = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sheet)


def cameras(count=60, photos=10):
    return [camera(f"c{n:02}", levels=np.arange(photos)) for n in range(count)]


def leads(cams, snowy_cameras, snowy_photos=5):
    """The first snowy_photos of the first snowy_cameras cameras are flagged."""
    return {cam.cam_id: np.where((n < snowy_cameras) & (np.arange(len(cam.names)) < snowy_photos), 0.1, -0.1)
            for n, cam in enumerate(cams)}


def named(picked):
    return [(photo["cam_id"], photo["name"]) for photo in picked]


def test_half_of_100_photos_are_flagged_at_most_2_of_each_from_a_camera():
    cams = cameras()
    picked = sheet.pick(cams, leads(cams, 40), "practice", 1)
    assert len(picked) == len(set(named(picked))) == 100
    assert sum(photo["flagged"] for photo in picked) == 50
    for flagged in (True, False):
        of_half = [photo["cam_id"] for photo in picked if photo["flagged"] == flagged]
        assert max(np.unique(of_half, return_counts=True)[1]) <= sheet.PER_CAMERA == 2
    assert [photo["number"] for photo in picked] == list(range(1, 101))
    flags = [photo["flagged"] for photo in picked]
    assert sum(a != b for a, b in zip(flags, flags[1:])) > 25  # mixed, not one half after the other
    assert all(photo["flagged"] == (photo["lead"] > shortcuts.SNOW_THRESHOLD) for photo in picked)


def test_cameras_with_flagged_photos_are_among_the_unflagged_too():
    cams = cameras(30)  # every one has flagged photos, so missed snow is likely in any of them
    picked = sheet.pick(cams, leads(cams, 30), "practice", 1)
    halves = [{photo["cam_id"] for photo in picked if photo["flagged"] == flagged} for flagged in (True, False)]
    assert sum(not photo["flagged"] for photo in picked) == 50
    assert len(halves[0] & halves[1]) >= 20


def test_the_choice_is_the_same_on_every_run_in_any_order_of_cameras():
    cams = cameras()
    first = sheet.pick(cams, leads(cams, 40), "practice", 1)
    assert sheet.pick(cams[::-1], leads(cams, 40), "practice", 1) == first
    assert named(sheet.pick(cams, leads(cams, 40), "train", 1)) != named(first)


def test_too_few_flagged_photos_are_all_used():
    cams = cameras()
    picked = sheet.pick(cams, leads(cams, 4), "practice", 1)
    assert sum(photo["flagged"] for photo in picked) == 8  # 2 from each of 4 cameras
    assert sum(not photo["flagged"] for photo in picked) == 50


def test_a_recheck_repeats_no_earlier_photo():
    cams = cameras(120)
    first = sheet.pick(cams, leads(cams, 80), "practice", 1)
    again = sheet.pick(cams, leads(cams, 80), "practice", 2, set(named(first)))
    assert len(again) == 100 and not set(named(first)) & set(named(again))


@pytest.fixture
def saved(project, monkeypatch):
    """Eight practice cameras with photos, two of them snowy, and a stand-in for the flag."""
    cams = [camera(f"p{n}", levels=np.arange(6)) for n in range(8)]
    for cam in cams:
        for name in cam.names:
            path = store.photo_path(cam.cam_id, name, masked=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (160, 90), (90, 120, 150)).save(path, "JPEG")
    found = leads(cams, 2)
    monkeypatch.setattr(shortcuts, "snow_lead", lambda cam, device="cuda": found[cam.cam_id])
    monkeypatch.setattr(sheet.simple_step, "load", lambda: ([], cams))
    return cams


def rows(path):
    with open(path, newline="") as file:
        return list(csv.DictReader(file))


def test_the_pages_and_the_key_are_written_apart(saved, capsys):
    sheet.main([])
    folder = store.DATA / "sheets"
    assert sorted(path.name for path in folder.iterdir()) == [
        "snow_practice_1_1.jpg", "snow_practice_1_key.csv"]
    key = rows(folder / "snow_practice_1_key.csv")
    assert list(key[0]) == ["number", "cam_id", "name", "lead", "flagged"]
    assert sum(row["flagged"] == "True" for row in key) == 4 and len(key) == 18
    out = capsys.readouterr().out
    assert "only 4 flagged photos" in out and "at least 17 of the 18" in out and "snow_check.json" in out
    before = (folder / "snow_practice_1_1.jpg").read_bytes()
    sheet.main([])
    assert (folder / "snow_practice_1_1.jpg").read_bytes() == before


def test_a_second_draw_needs_the_first_and_leaves_its_photos_out(saved):
    with pytest.raises(SystemExit, match="snow_practice_1_key.csv is missing"):
        sheet.main(["--draw", "2"])
    sheet.main([])
    sheet.main(["--draw", "2"])
    first, second = (rows(store.DATA / "sheets" / f"snow_practice_{n}_key.csv") for n in (1, 2))
    assert not {(r["cam_id"], r["name"]) for r in first} & {(r["cam_id"], r["name"]) for r in second}


def test_a_key_that_was_checked_is_not_overwritten_by_a_different_choice(saved, monkeypatch):
    sheet.main([])
    key = store.DATA / "sheets" / "snow_practice_1_key.csv"
    before = key.read_bytes()
    monkeypatch.setattr(shortcuts, "SNOW_THRESHOLD", 0.2)
    with pytest.raises(SystemExit, match="--draw 2"):
        sheet.main([])
    assert key.read_bytes() == before
