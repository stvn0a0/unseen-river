"""Shared paths and files, the camera records and the final-test guard."""

import json
import os
import numpy as np
import pytest

from unseen_river import store


def test_json_is_written_whole_and_read_back(tmp_path):
    path = tmp_path / "new" / "a.json"
    assert store.read_json(path, []) == []
    store.write_json(path, {"b": 1, "a": [2]})
    assert store.read_json(path, None) == {"a": [2], "b": 1}
    assert path.read_bytes() == b'{\n "a": [\n  2\n ],\n "b": 1\n}'
    assert [p.name for p in path.parent.iterdir()] == ["a.json"]


def sample(cam, day, level):
    time = f"2026-05-{day:02}T18:00:00"
    return dict(time=time, name=f"{cam}___{time.replace(':', '-')}Z.jpg", level=level)


@pytest.fixture
def data(tmp_path, monkeypatch):
    """One camera per group, each with two samples and one extreme in its file."""
    cams = {"tr": "train", "pr": "practice", "fi": "final", "dr": "dropped"}
    split = {group: [] for group in cams.values()}
    split["cameras"] = {}
    records = []
    for number, (cam, group) in enumerate(cams.items()):
        split[group].append(cam)
        split["cameras"][cam] = dict(site=f"s-{cam}", huc4=f"000{number}", state="NY", level_change=2.0)
        records.append(dict(site=f"s-{cam}", cam_id=cam, lat=40.0 + number, lon=-75.0, state="NY",
                            tidal=cam == "pr", huc=f"000{number}0101"))
        store.write_json(tmp_path / "samples" / f"{cam}.json", dict(
            cam_id=cam, site=f"s-{cam}", samples=[sample(cam, 2, 1.5), sample(cam, 3, 2.5)],
            extremes=[sample(cam, 1, 9.0)]))
    store.write_json(tmp_path / "sites.json", records)
    store.write_json(tmp_path / "split.json", split)
    monkeypatch.setattr(store, "DATA", tmp_path)
    monkeypatch.setattr(store, "SPLIT", tmp_path / "split.json")
    monkeypatch.setattr(store, "_final_unlocked", False)
    return tmp_path


def test_a_record_holds_what_the_camera_saw(data):
    [cam] = store.records("train")
    assert (cam.cam_id, cam.site, cam.huc4, cam.lat, cam.lon, cam.state, cam.tidal) == (
        "tr", "s-tr", "0000", 40.0, -75.0, "NY", False)
    assert cam.times.tolist() == np.array(["2026-05-02T18:00", "2026-05-03T18:00"], "datetime64[s]").tolist()
    assert cam.names == [sample("tr", 2, 0)["name"], sample("tr", 3, 0)["name"]]
    assert cam.levels.tolist() == [1.5, 2.5]
    [extreme] = cam.extra
    assert (extreme.name, extreme.level) == (sample("tr", 1, 0)["name"], 9.0)
    assert extreme.time.day == 1


def test_extremes_are_for_training_only(data):
    [cam] = store.records("practice")
    assert cam.extra == [] and cam.tidal is True
    store.unlock_final()
    [cam] = store.records("final")
    assert cam.extra == [] and cam.levels.tolist() == [1.5, 2.5]


def test_the_final_test_is_locked_until_unlocked(data):
    with pytest.raises(store.FinalTestLocked):
        store.records("final")
    with pytest.raises(store.FinalTestLocked):
        store.check_unlocked("final")
    store.check_unlocked("practice")
    store.unlock_final()
    assert [c.cam_id for c in store.records("final")] == ["fi"]


def test_a_changed_split_counts_at_once(data):
    store.check_camera("tr")
    with pytest.raises(store.FinalTestLocked):
        store.check_camera("fi")
    split, before = json.loads(store.SPLIT.read_bytes()), store.SPLIT.stat()
    store.write_json(store.SPLIT, split | dict(train=["fi"], final=["tr"]))
    os.utime(store.SPLIT, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = store.SPLIT.stat()
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)  # nothing gives it away
    store.check_camera("fi")
    with pytest.raises(store.FinalTestLocked):
        store.check_camera("tr")


def test_the_split_is_not_worked_through_again_for_every_photo(data, monkeypatch):
    times, real = [], json.loads
    monkeypatch.setattr(json, "loads", lambda text: (times.append(1), real(text))[1])
    for _ in range(3):
        assert store.group_of("pr") == "practice"
    assert len(times) <= 1


@pytest.mark.parametrize("group", ["dropped", "cameras", "Final", "all"])
def test_no_other_group_can_be_read_even_unlocked(data, group):
    store.unlock_final()
    with pytest.raises(ValueError, match="no records"):
        store.records(group)


def test_the_download_list_names_photos_and_no_levels(data):
    assert store.download_list("final") == {"fi": [sample("fi", 2, 0)["name"], sample("fi", 3, 0)["name"]]}
    assert store.download_list("practice") == {"pr": [sample("pr", 2, 0)["name"], sample("pr", 3, 0)["name"]]}
    assert store.download_list("train") == {"tr": [sample("tr", day, 0)["name"] for day in (1, 2, 3)]}
    assert list(store.download_list("dropped")) == ["dr"]
    with pytest.raises(store.FinalTestLocked):
        store.records("final")
    with pytest.raises(ValueError, match="no group"):
        store.download_list("cameras")


def test_bad_photos_are_left_out_of_every_record(data):
    bad = {"tr": {sample("tr", day, 0)["name"]: "blank" for day in (1, 2)},
           "pr": {sample("pr", 3, 0)["name"]: "broken"},
           "fi": {sample("fi", 2, 0)["name"]: "missing (404)"}}
    store.write_json(data / "bad_photos.json", bad)
    store.unlock_final()
    for group, day, level in (("train", 3, 2.5), ("practice", 2, 1.5), ("final", 3, 2.5)):
        [cam] = store.records(group)
        assert cam.names == [sample(cam.cam_id, day, 0)["name"]]
        assert cam.levels.tolist() == [level] and len(cam.times) == 1
        assert cam.times.tolist()[0].day == day
        assert cam.extra == []


def test_a_file_is_on_the_disk_before_it_takes_the_name(tmp_path, monkeypatch):
    synced = []

    def fsync(number):
        synced.append(((tmp_path / "a.json.part").read_bytes(), (tmp_path / "a.json").exists()))

    monkeypatch.setattr(os, "fsync", fsync)
    store.write_json(tmp_path / "a.json", 1)
    assert synced == [(b"1", False)]  # flushed, and not yet renamed


def test_covered_photos_can_be_kept_elsewhere_for_a_while(data, tmp_path):
    usual = store.photo_path("pr", "a.jpg", masked=True)
    with store.derived_in(tmp_path / "fresh"):
        assert store.derived() == tmp_path / "fresh"
        assert store.photo_path("pr", "a.jpg", masked=True) == tmp_path / "fresh" / usual.relative_to(data)
        assert store.photo_path("pr", "a.jpg", masked=False).is_relative_to(data / "photos" / "original")
        made_up = store.photo_path(f"{store.MADE_UP}1", "a.jpg", masked=False)
        assert made_up.is_relative_to(tmp_path / "fresh")
    assert store.derived() == data and store.photo_path("pr", "a.jpg", masked=True) == usual
    store.check_camera(f"{store.MADE_UP}1")


def test_a_file_that_is_not_json_is_named(tmp_path):
    (tmp_path / "a.json").write_text("{")
    with pytest.raises(ValueError, match="a.json is not valid JSON"):
        store.read_json(tmp_path / "a.json", None)
