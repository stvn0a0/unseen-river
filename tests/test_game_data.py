"""From my answers and the final test's saved scores to what the page shows."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from unseen_river import abstain, game_data, store

_SPEC = importlib.util.spec_from_file_location("game_data_step",
                                               Path(__file__).resolve().parents[1] / "scripts" / "11_game_data.py")
script = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(script)


def pair(n, level_a, level_b):
    cam = f"WI_Clear_River_at_Town_{n}"
    return dict(pair_id=f"pair{n}", cam_id=cam, level_a=level_a, level_b=level_b,
                name_a=f"{cam}___2026-03-02T18-00-00Z.jpg", name_b=f"{cam}___2026-03-12T18-20-00Z.jpg")


PAIRS = [pair(0, 5.0, 2.0), pair(1, 1.0, 9.0), pair(2, 4.0, 2.5), pair(3, 1.0, 3.25)]
SCORES = {"pair0": (3.0, -3.0), "pair1": (2.0, 1.0), "pair2": (0.1, 0.0), "pair3": (-9.0, 1.0)}
ANSWERS = {"pair0": "A", "pair1": "B", "pair2": "?", "pair3": "A"}
PLACES = {item["cam_id"]: dict(state="WI", lon=-90.0) for item in PAIRS}


@pytest.fixture
def judge(tmp_path):
    store.write_json(tmp_path / "abstain.json", dict(model="m", scale=2.0, cutoff=0.7))
    return abstain.load_rule("m", tmp_path / "abstain.json")


def build(judge, answers=ANSWERS, remove=None):
    return game_data.build(PAIRS, answers, remove or {}, SCORES, judge, PLACES)


def shown(data):
    return {item["id"]: item for item in data["pairs"]}


def test_the_models_pick_follows_the_saved_scores(judge):
    found = shown(build(judge))
    assert [found[f"pair{n}"]["model"] for n in range(4)] == ["A", "A", "A", "B"]
    assert [found[f"pair{n}"]["confidence"] for n in range(4)] == [0.95, 0.62, 0.51, 0.99]
    assert [found[f"pair{n}"]["sure"] for n in range(4)] == [True, False, False, True]


def test_the_gauge_says_which_is_higher_and_by_how_much(judge):
    found = shown(build(judge))
    assert [(found[f"pair{n}"]["higher"], found[f"pair{n}"]["gap_ft"]) for n in range(4)] == [
        ("A", 3.0), ("B", 8.0), ("A", 1.5), ("B", 2.25)]


def test_my_score_and_the_models_count_the_same_pairs(judge):
    data = build(judge)
    assert data["steven"] == dict(right=2, wrong=1, unsure=1)
    assert data["model"] == dict(right=3, wrong=1, right_where_i_answered=2)  # not on the one I passed on
    data = build(judge, remove={"pair3": "face"})
    assert data["steven"] == dict(right=2, wrong=0, unsure=1)
    assert data["model"] == dict(right=2, wrong=1, right_where_i_answered=1)


def test_removed_pairs_are_gone_and_counted(judge):
    data = build(judge, remove={"pair1": "view", "pair3": "view"})
    assert set(shown(data)) == {"pair0", "pair2"}
    assert data["removed"] == dict(view=2)
    assert data["played"] == 4


def test_the_opening_pair_has_the_largest_gap_of_those_kept(judge):
    assert build(judge)["opening"] == "pair1"
    assert build(judge, remove={"pair1": "plate"})["opening"] == "pair0"


@pytest.mark.parametrize("answers, remove, says", [
    ({key: ANSWERS[key] for key in ("pair0", "pair1", "pair2")}, {}, "pair3"),
    (ANSWERS | {"pair3": "yes"}, {}, "pair3"),
    (ANSWERS | {"other": "A"}, {}, "other"),
    (ANSWERS, {"other": "face"}, "other"),
    (ANSWERS, {"pair0": "ugly"}, "ugly"),
])
def test_answers_that_dont_fit_the_pairs_are_refused(judge, answers, remove, says):
    with pytest.raises(ValueError, match=says):
        build(judge, answers, remove)


def test_dates_are_the_cameras_own(judge):
    late = PAIRS[0] | dict(name_a="x___2026-03-02T01-30-00Z.jpg", name_b="x___2026-03-05T01-10-00Z.jpg")
    alaska = {late["cam_id"]: dict(state="AK", lon=-150.0)}
    [item] = game_data.build([late], {"pair0": "A"}, {}, SCORES, judge, alaska)["pairs"]
    assert (item["date_a"], item["date_b"], item["days_apart"]) == ("2026-03-01", "2026-03-04", 3)


@pytest.mark.parametrize("cam_id, name", [
    ("WI_Black_River_near_Galesville", "Black River near Galesville"),
    ("CA_GUADALUPE_R_ABV_HWY_101_A_SAN_JOSE_CA", "Guadalupe River above Hwy 101 at San Jose"),
    ("WI_JUMP_RIVER_AT_SHELDON", "Jump River at Sheldon"),
    ("TX_Lk_Houston_nr_Sheldon", "Lake Houston near Sheldon"),
    ("UT_North_Fork_Virgin_River_near_Springdale_UTAH", "North Fork Virgin River near Springdale"),
    ("WI_Spring_Harbor_Storm_Sewer_STAFF_at_Madison", "Spring Harbor storm sewer at Madison"),
    ("WI_Kinnickinnic_River_near_River_Falls_RIVER", "Kinnickinnic River near River Falls"),
    ("CO_Gunnison_River_at_Cnty_Rd_32_below_Gunnison", "Gunnison River below Gunnison"),
    ("NY_Genesee_River_at_Avon_Staff_Gage", "Genesee River at Avon"),
    ("GA_Savannah_River_at_USACE_Dock_at_Savannah", "Savannah River at Savannah"),
])
def test_a_camera_gets_a_readable_name(cam_id, name):
    assert game_data.river(cam_id) == name


def test_every_place_is_spelled_out(judge):
    item = shown(build(judge))["pair0"]
    assert (item["river"], item["state"]) == ("Clear River at Town 0", "Wisconsin")


# The script

@pytest.fixture
def project(tmp_path, monkeypatch, judge):
    monkeypatch.setattr(store, "ROOT", tmp_path)
    monkeypatch.setattr(store, "DATA", tmp_path / "data")
    monkeypatch.setattr(store, "SPLIT", tmp_path / "split.json")
    monkeypatch.setattr(store, "_final_unlocked", False)
    monkeypatch.setattr(script, "SITE", tmp_path / "site")
    monkeypatch.setattr(script, "WORKER_PAIRS", tmp_path / "worker" / "pairs.js")
    monkeypatch.setattr(script, "judge_of_the_final_model", lambda: judge)
    cameras = [item["cam_id"] for item in PAIRS]
    monkeypatch.setattr(script, "FAILURES", 1)
    store.write_json(tmp_path / "split.json", dict(final=cameras, train=[], practice=[], cameras={
        cam: dict(site=cam, huc4="0101", state="WI") for cam in cameras}))
    store.write_json(tmp_path / "data" / "sites.json", [
        dict(cam_id=cam, site=cam, state="WI", lat=45.0, lon=-90.0, tidal=False) for cam in cameras])
    store.write_json(tmp_path / "results" / "final" / "result.json", dict(ships="finetuned", scores=[
        dict(cam_id=cam, method=method, close_date=score if method == "finetuned" else 0.0)
        for method in ("season", "finetuned") for cam, score in zip(cameras, (0.9, 0.1, 0.8, 0.7), strict=True)]))
    store.write_json(tmp_path / "data" / "game" / "pairs.json", PAIRS)
    predictions = {}
    for item in PAIRS:
        names = [item["name_a"], "bad___2026-03-05T18-00-00Z.jpg", item["name_b"]]
        store.write_json(tmp_path / "data" / "samples" / f"{item['cam_id']}.json", dict(extremes=[], samples=[
            dict(time=time, name=name, level=level) for time, name, level in zip(
                ("2026-03-02T18:00:00", "2026-03-05T18:00:00", "2026-03-12T18:20:00"), names,
                (item["level_a"], 99.0, item["level_b"]), strict=True)]))
        predictions[item["cam_id"]] = list(SCORES[item["pair_id"]])  # none for the bad photo
        for name in (item["name_a"], item["name_b"]):
            for masked, color in ((True, "gray"), (False, "red")):
                path = store.photo_path(item["cam_id"], name, masked)
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (720, 405), color).save(path, "JPEG")
    store.write_json(tmp_path / "data" / "bad_photos.json",
                     {cam: {"bad___2026-03-05T18-00-00Z.jpg": "blank"} for cam in cameras})
    store.write_json(tmp_path / "results" / "final" / "steps" / "predictions-finetuned.json", dict(result=predictions))
    (tmp_path / "results" / "final" / "RESULT.md").write_text("done")
    store.write_json(tmp_path / "answers.json", dict(answers=ANSWERS, remove={"pair3": "face"}))
    return tmp_path


def test_it_writes_the_data_and_the_photos_of_the_kept_pairs(project, capsys):
    script.main([str(project / "answers.json")])
    data = json.loads((project / "site" / "data" / "game.json").read_text(encoding="utf-8"))
    assert [item["id"] for item in data["pairs"]] == ["pair0", "pair1", "pair2"]
    assert shown(data)["pair0"]["confidence"] == 0.95  # the bad photo has no score, and shifts none
    photos = {path.name for path in (project / "site" / "photos").iterdir()}
    assert photos == {f"pair{n}-{side}{kind}.webp" for n in range(3) for side in "ab" for kind in ("", "-original")} | {
        "fail-1-a.webp", "fail-1-b.webp"}
    covered = Image.open(project / "site" / "photos" / "pair0-a.webp").convert("RGB").getpixel((9, 9))
    assert max(covered) - min(covered) < 10
    assert (project / "worker" / "pairs.js").read_text() == 'export default ["pair0", "pair1", "pair2"];\n'
    out = capsys.readouterr().out
    assert "You: 2 right, 0 wrong, 1 can't tell" in out and "Model: 2 right, 1 wrong" in out and "1 removed" in out


def test_it_writes_where_the_model_fails(project):
    script.main([str(project / "answers.json")])
    [failure] = json.loads((project / "site" / "data" / "failures.json").read_text(encoding="utf-8"))
    assert (failure["cam_id"], failure["model"], failure["higher"], failure["right_of_100"]) == (PAIRS[1]["cam_id"], "A", "B", 55)
    assert (failure["photo_a"], failure["photo_b"]) == ("fail-1-a.webp", "fail-1-b.webp")
    red = Image.open(project / "site" / "photos" / "fail-1-a.webp").convert("RGB").getpixel((9, 9))
    assert red[0] > 150 > red[1]  # the original


def test_photos_of_an_earlier_build_dont_stay(project):
    script.main([str(project / "answers.json")])
    store.write_json(project / "answers.json", dict(answers=ANSWERS, remove={"pair0": "face"}))
    script.main([str(project / "answers.json")])
    assert not list((project / "site" / "photos").glob("pair0*"))


def test_nothing_is_written_until_every_pair_is_answered(project):
    store.write_json(project / "answers.json", dict(answers={"pair0": "A"}, remove={}))
    with pytest.raises(SystemExit, match="pair1"):
        script.main([str(project / "answers.json")])
    assert not (project / "site").exists()


# What the caption cover missed

def test_leftover_captions_are_covered_for_display_only():
    [name, box] = next(iter(game_data.ALSO_COVER.items()))
    photo = Image.new("RGB", (720, 540), "red")
    shown = game_data.covered(name, photo)
    left, top, right, bottom = box
    assert shown.getpixel((left, top)) == shown.getpixel((right - 1, bottom - 1)) == (128, 128, 128)
    assert shown.getpixel((right + 1, (top + bottom) // 2)) == (255, 0, 0)
    assert photo.getpixel((left, top)) == (255, 0, 0)  # the photo itself is untouched
    assert game_data.covered("another.jpg", photo) is photo


# Where it fails

def record(cam_id, days, levels):
    start = np.datetime64("2026-03-01T18:00:00")
    times = np.array([start + np.timedelta64(day, "D") for day in days])
    names = [f"{cam_id}___{str(time).replace(':', '-')}Z.jpg" for time in times]
    return store.CameraRecord(cam_id=cam_id, site=cam_id, huc4="0101", lat=45.0, lon=-90.0, state="WI", tidal=False,
                              times=times, names=names, levels=np.array(levels, dtype=float), extra=[])


def test_the_failures_are_the_surest_wrong_answers_on_the_weakest_cameras(judge):
    cams = [record("WI_Good_River", [0, 5], [1.0, 2.0]), record("WI_Bad_River", [0, 5, 9, 200], [3.0, 1.0, 1.0, 9.0]),
            record("WI_Poor_River", [0, 5, 9], [1.0, 2.0, 4.5])]
    scores = {"WI_Good_River": [9.0, 1.0], "WI_Bad_River": [0.0, 1.0, 4.0, -9.0], "WI_Poor_River": [2.0, 3.0, 0.0]}
    close = {"WI_Good_River": 0.6, "WI_Bad_River": 0.02, "WI_Poor_River": 0.1}
    first, second = game_data.worst_answers(cams, scores, close, judge, count=2)
    # not the photo 200 days away, though the model is surer and wrong about it
    assert (first["cam_id"], first["name_a"], first["name_b"]) == ("WI_Bad_River", cams[1].names[0], cams[1].names[2])
    assert (first["model"], first["higher"], first["gap_ft"], first["confidence"]) == ("B", "A", 2.0, 0.88)
    assert (first["river"], first["state"], first["right_of_100"]) == ("Bad River", "Wisconsin", 51)
    assert (first["date_a"], first["date_b"]) == ("2026-03-01", "2026-03-10")
    assert (second["cam_id"], second["name_a"], second["name_b"]) == ("WI_Poor_River", cams[2].names[1], cams[2].names[2])
