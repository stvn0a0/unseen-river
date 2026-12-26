"""The photo step: what it saves, what it rules out and what a second run asks for."""

import importlib.util
import json
import sys
import urllib.error
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from unseen_river import store

SPEC = importlib.util.spec_from_file_location("photos", Path(__file__).parents[1] / "scripts" / "02_choose_photos.py")
photos = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(photos)

# One midday photo and reading a day. "good" has a year and more, "young" 300 days, "rare" 100 days.
DAYS = {"good": 500, "young": 300, "rare": 100}
FIRST = datetime(2025, 6, 20, 12, 0)


def moments(cam):
    return [FIRST + timedelta(days=i) for i in range(DAYS[cam])]


class FakeClient:
    """Stands in for usgs.Client."""

    def __init__(self, broken=()):
        self.asked = []
        self.requests = 0
        self.broken = set(broken)

    def photo_names(self, cam_id, start, end):
        self.asked.append(cam_id)
        assert start <= datetime(2025, 6, 14) and end >= datetime(2026, 12, 16, 12)
        if cam_id in self.broken:
            raise OSError("network down")
        return [f"{cam_id}___{m:%Y-%m-%dT%H-%M-%S}Z.jpg" for m in moments(cam_id)]


def set_up(data, cams, order=None):
    """Gauge data for `cams`, as step 1 leaves it, plus one candidate it hasn't reached."""
    (data / "gauges").mkdir(parents=True)
    records = []
    for cam in order or cams:
        times = np.array(moments(cam), dtype="datetime64[s]")
        np.savez(data / "gauges" / f"site-{cam}.npz", time=times, level=np.arange(len(times), dtype=float))
        records.append(dict(site=f"site-{cam}", cam_id=cam, lon=0.0))
    (data / "sites.json").write_text(json.dumps(records))
    cameras = [
        dict(camId=cam, nwisId=f"site-{cam}", createdDate="2024-01-01", hideCam=False, newestImageDT="2026-12-20")
        for cam in [*cams, "later", "dry"]
    ]
    (data / "cameras.json").write_text(json.dumps(cameras))
    (data / "skipped.json").write_text(json.dumps({"site-dry": dict(cam_id="dry", reason="no readings")}))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_saves_usable_cameras_and_rules_out_the_others(tmp_path, capsys):
    set_up(tmp_path, ["good", "young", "rare"])
    assert photos.run(FakeClient(), tmp_path, {}) == 0

    saved = read(tmp_path / "samples" / "good.json")
    assert (saved["cam_id"], saved["site"]) == ("good", "site-good")
    assert len(saved["samples"]) == 200 and len(saved["extremes"]) > 0
    assert saved["samples"][0].keys() == {"time", "name", "level"}
    assert not {s["name"] for s in saved["samples"]} & {s["name"] for s in saved["extremes"]}
    assert [p.name for p in (tmp_path / "samples").iterdir()] == ["good.json"]
    assert read(tmp_path / "unusable.json") == {"rare": "few photos", "young": "under 12 months"}
    assert capsys.readouterr().out.splitlines()[-4:] == [
        "usable: 1", "unusable, few photos: 1", "unusable, under 12 months: 1", "waiting for gauge data: 1"]

    again = FakeClient()
    assert photos.run(again, tmp_path, {}) == 0
    assert again.asked == []


def test_a_network_failure_is_left_for_the_next_run(tmp_path):
    set_up(tmp_path, ["good", "rare"])
    assert photos.run(FakeClient(broken=["rare"]), tmp_path, {}) == 1
    assert (tmp_path / "samples" / "good.json").exists()
    assert not (tmp_path / "unusable.json").exists()

    again = FakeClient()
    assert photos.run(again, tmp_path, {}) == 0
    assert again.asked == ["rare"]
    assert read(tmp_path / "unusable.json") == {"rare": "few photos"}


def test_results_do_not_depend_on_the_order_sites_arrive_in(tmp_path):
    cams = ["good", "young", "rare"]
    set_up(tmp_path / "a", cams)
    set_up(tmp_path / "b", cams, order=cams[::-1])
    photos.run(FakeClient(), tmp_path / "a", {})
    for _ in cams:  # one at a time, over several runs
        photos.run(FakeClient(), tmp_path / "b", {}, limit=1)
    for name in ("samples/good.json", "unusable.json"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()


def test_a_site_without_its_readings_file_waits(tmp_path, capsys):
    set_up(tmp_path, ["good"])
    (tmp_path / "gauges" / "site-good.npz").unlink()
    client = FakeClient()
    assert photos.run(client, tmp_path, {}) == 0
    assert client.asked == []
    assert capsys.readouterr().out.splitlines()[-1] == "waiting for gauge data: 2"


class OddNames(FakeClient):
    def photo_names(self, cam_id, start, end):
        return super().photo_names(cam_id, start, end) + ["thumbs.db", f"{cam_id}___latest.jpg"]


def test_names_in_another_format_are_ignored_and_counted(tmp_path, capsys):
    set_up(tmp_path, ["good"])
    assert photos.run(OddNames(), tmp_path, {}) == 0
    assert len(read(tmp_path / "samples" / "good.json")["samples"]) == 200
    out = capsys.readouterr().out
    assert "(2 bad names ignored)" in out
    assert "bad photo names ignored: 2" in out.splitlines()


def set_up_many(data, count):
    cams = [f"cam{i:02}" for i in range(count)]
    for cam in cams:
        DAYS[cam] = 100
    set_up(data, cams)
    return cams


def test_stops_after_five_failed_cameras_in_a_row(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys.modules[__name__], "DAYS", dict(DAYS))
    cams = set_up_many(tmp_path, 9)
    client = FakeClient(broken=cams)
    assert photos.run(client, tmp_path, {}) == 5
    assert client.asked == cams[:5]
    assert "Stopping after 5 failures in a row." in capsys.readouterr().out


def test_a_success_starts_the_count_of_failures_again(tmp_path, monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], "DAYS", dict(DAYS))
    cams = set_up_many(tmp_path, 10)
    client = FakeClient(broken=cams[:4] + cams[5:9])
    assert photos.run(client, tmp_path, {}) == 8
    assert client.asked == cams


class Refusing(FakeClient):
    """Answers the cameras in `codes` with that HTTP status."""

    def __init__(self, codes):
        super().__init__()
        self.codes = codes

    def photo_names(self, cam_id, start, end):
        names = super().photo_names(cam_id, start, end)
        if cam_id in self.codes:
            raise urllib.error.HTTPError("u", self.codes[cam_id], "no", {}, None)
        return names


def test_a_camera_refused_for_good_is_recorded_and_does_not_count_to_five(tmp_path, monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], "DAYS", dict(DAYS))
    cams = set_up_many(tmp_path, 9)
    client = Refusing({cam: 404 for cam in cams[:7]})
    assert photos.run(client, tmp_path, {}) == 7
    assert client.asked == cams
    failed = read(tmp_path / "photo_failed.json")
    assert sorted(failed) == cams[:7] and "404" in failed["cam00"]

    again = Refusing({cam: 404 for cam in cams[1:7]})  # cam00 answers this time
    photos.run(again, tmp_path, {})
    assert again.asked == cams[:7]
    assert sorted(read(tmp_path / "photo_failed.json")) == cams[1:7]


@pytest.mark.parametrize("code", [408, 429, 503])
def test_passing_trouble_is_not_recorded(tmp_path, monkeypatch, code):
    monkeypatch.setattr(sys.modules[__name__], "DAYS", dict(DAYS))
    cams = set_up_many(tmp_path, 7)
    client = Refusing({cam: code for cam in cams})
    assert photos.run(client, tmp_path, {}) == 5
    assert not (tmp_path / "photo_failed.json").exists()


@pytest.mark.parametrize("code", [401, 403])
def test_five_refusals_in_a_row_stop_the_run_and_record_nothing(tmp_path, monkeypatch, capsys, code):
    monkeypatch.setattr(sys.modules[__name__], "DAYS", dict(DAYS))
    cams = set_up_many(tmp_path, 9)
    client = Refusing({cam: code for cam in cams})
    assert photos.run(client, tmp_path, {}) == 5
    assert client.asked == cams[:5]
    assert not (tmp_path / "photo_failed.json").exists()
    assert "Stopping after 5 failures in a row." in capsys.readouterr().out


@pytest.mark.parametrize("code", [401, 403])
def test_a_refusal_is_recorded_only_if_a_later_camera_succeeds(tmp_path, monkeypatch, code):
    monkeypatch.setattr(sys.modules[__name__], "DAYS", dict(DAYS))
    cams = set_up_many(tmp_path, 5)
    client = Refusing({cam: code for cam in (cams[0], cams[1], cams[3], cams[4])})
    assert photos.run(client, tmp_path, {}) == 4
    assert sorted(read(tmp_path / "photo_failed.json")) == cams[:2]


class RefusingAgain(Refusing):
    """Also refuses a camera listed a second time, as if we had just been blocked."""

    def photo_names(self, cam_id, start, end):
        if cam_id in self.asked:
            self.asked.append(cam_id)
            raise urllib.error.HTTPError("u", 403, "no", {}, None)
        return super().photo_names(cam_id, start, end)


@pytest.mark.parametrize("client, recorded", [(Refusing, ["young"]), (RefusingAgain, [])])
def test_refusals_left_at_the_end_need_a_saved_camera_to_still_answer(tmp_path, capsys, client, recorded):
    set_up(tmp_path, ["good", "young"])
    asked = client({"young": 403})
    assert photos.run(asked, tmp_path, {}) == 1
    assert asked.asked == ["good", "young", "good"]
    assert list(store.read_json(tmp_path / "photo_failed.json", {})) == recorded
    assert ("not noted" in capsys.readouterr().out) is (not recorded)
