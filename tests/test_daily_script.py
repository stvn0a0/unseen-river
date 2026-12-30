"""The daily job, on made-up services and a made-up model."""

import importlib.util
import json
import urllib.error
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest

from unseen_river import daily, game_pairs, store, usgs

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("daily_step", ROOT / "scripts" / "14_daily.py")
step = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(step)

NOW = datetime(2026, 12, 31, 9, 30)  # UTC, seven hours late, as GitHub is. The last finished day is December 30.
CAMERAS = [dict(cam_id=f"c{n}", site=str(n), series_id=f"s{n}", lat=45.0, lon=-90.0) for n in range(4)]
SEASON = {f"c{n}": [float(day) for day in range(1, 367)] for n in range(4)}


def noon(day):
    return datetime(day.year, day.month, day.day, 18)


class Client:
    """A photo and a reading at noon every day. c1 never has a photo, c2 never a reading."""

    def __init__(self):
        self.asked, self.requests = [], 0

    def photo_names(self, cam_id, start, end):
        self.asked.append((cam_id, start, end))
        if cam_id == "c1":
            return []
        days = [start.date() + timedelta(days=n) for n in range((end - start).days + 2)]
        return [f"{cam_id}___{noon(day):%Y-%m-%dT%H-%M-%SZ}.jpg" for day in days if start <= noon(day) <= end]

    def _features(self, collection, **query):
        start, end = (datetime.fromisoformat(part.rstrip("Z")) for part in query["time"].split("/"))
        found = []
        for site in query["monitoring_location_id"].replace("USGS-", "").split(","):
            for n in range((end - start).days + 2):
                time = noon(start.date() + timedelta(days=n))
                if site != "2" and start <= time <= end:
                    found.append(dict(properties=dict(monitoring_location_id=f"USGS-{site}", time_series_id=f"s{site}",
                                                      value=str(time.day / 10), time=f"{time.isoformat()}+00:00")))
        return found


def judge(wanted):
    """Scores a photo by its day of the month. c3's photos are all broken."""
    judge.wanted = wanted
    return {(cam_id, name): float(daily.taken_at(name).day) for cam_id, name in wanted if cam_id != "c3"}


def run(folder, now=NOW, **more):
    return step.run(folder, Client(), CAMERAS, SEASON, judge, now, **more)


def saved(folder, day):
    return json.loads((folder / "days" / f"{day}.json").read_text(encoding="utf-8"))


@pytest.fixture
def begun(tmp_path):
    """The three background days before December 30."""
    run(tmp_path, now=NOW - timedelta(days=1), background=3)
    return tmp_path


def test_the_background_is_marked_and_not_counted(begun):
    assert sorted(path.stem for path in (begun / "days").iterdir()) == ["2026-12-27", "2026-12-28", "2026-12-29"]
    assert all(saved(begun, f"2026-12-{day}")["background"] for day in (27, 28, 29))
    assert not (begun / "latest.json").exists()


def test_a_day_is_recorded_with_what_is_missing(begun):
    assert run(begun) == [date(2026, 12, 30)]
    record = saved(begun, "2026-12-30")
    assert record["background"] is False
    assert record["shots"] == dict(c0=dict(time="2026-12-30T18:00:00", name="c0___2026-12-30T18-00-00Z.jpg", level=3.0,
                                           score=30.0, season=364.0))
    assert record["missing"] == dict(c1="no photo", c2="no reading", c3="broken photo")
    latest = json.loads((begun / "latest.json").read_text(encoding="utf-8"))
    assert (latest["began"], latest["day"], latest["pairs"], latest["model"]) == ("2026-12-30", "2026-12-30", 3, 1.0)
    assert latest["missing"] == {"broken photo": 1, "no photo": 1, "no reading": 1}


def test_only_photos_with_a_reading_are_scored(begun):
    run(begun)
    assert [cam_id for cam_id, _ in judge.wanted] == ["c0", "c3"]


def test_a_second_run_changes_nothing(begun):
    run(begun)
    before = {path: path.read_bytes() for path in begun.rglob("*.json")}
    assert run(begun, now=NOW + timedelta(hours=5)) == []
    assert {path: path.read_bytes() for path in begun.rglob("*.json")} == before


def test_missed_days_are_made_up_for(begun):
    assert run(begun, now=NOW + timedelta(days=2)) == [date(2026, 12, 30), date(2026, 12, 31), date(2027, 1, 1)]
    assert saved(begun, "2027-01-01")["shots"]["c0"]["season"] == 1.0
    assert json.loads((begun / "latest.json").read_text())["days"] == 3


def test_a_day_that_is_there_is_never_written_again(begun):
    path = begun / "days" / "2026-12-30.json"
    path.write_text("first", encoding="utf-8")
    with pytest.raises(FileExistsError):
        step.save_day(begun, dict(day="2026-12-30", background=False, shots={}, missing={}))
    assert path.read_text(encoding="utf-8") == "first"


def test_a_refusing_service_leaves_the_record_as_it_was(begun):
    client = Client()
    client._features = lambda *args, **query: (_ for _ in ()).throw(usgs.RateLimited("refused with a 3000 s wait"))
    with pytest.raises(usgs.RateLimited):
        step.run(begun, client, CAMERAS, SEASON, judge, NOW)
    assert not (begun / "days" / "2026-12-30.json").exists() and not (begun / "latest.json").exists()


def test_one_cameras_trouble_is_only_its_own(begun):
    client = Client()
    ask = client.photo_names

    def names(cam_id, start, end):
        if cam_id == "c0":
            raise OSError("no answer")
        return ask(cam_id, start, end)

    client.photo_names = names
    step.run(begun, client, CAMERAS, SEASON, judge, NOW)
    assert saved(begun, "2026-12-30")["missing"]["c0"] == "no answer"


def test_a_record_that_hasnt_a_start_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="background"):
        run(tmp_path)


# The frozen model

def test_a_model_with_another_checksum_is_refused(tmp_path):
    (tmp_path / "epoch-6.safetensors").write_bytes(b"another model")
    (tmp_path / "run.json").write_bytes(b"{}")
    with pytest.raises(SystemExit, match="not the frozen"):
        step.check_model(tmp_path)


def test_the_frozen_model_is_accepted():
    model = ROOT / "data" / "runs" / "tune" / "dinov2-448-lr1e-05-blocks4-epochs6-seed1"
    if not model.exists():
        pytest.skip("the trained model isn't here")
    step.check_model(model)


def test_a_photo_that_cant_be_fetched_has_no_score(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DATA", tmp_path)

    class Gone:
        def download(self, url):
            raise urllib.error.HTTPError(url, 404, "gone", {}, None)

    assert step.fetch(Gone(), "c0", "c0___2026-12-30T18-00-00Z.jpg") is False

    class Broken:
        def download(self, url):
            return b"not a photo"

    assert step.fetch(Broken(), "c0", "c0___2026-12-30T18-00-00Z.jpg") is False


# The season guess, as a table

def test_the_season_table_is_the_fitted_guess():
    fit = ROOT / "data" / "fitted" / "season_near.npz"
    if not fit.exists():
        pytest.skip("the fitted guess isn't here")
    import numpy as np

    from unseen_river import baselines
    table = json.loads((ROOT / "record" / "season.json").read_text(encoding="utf-8"))
    cameras = json.loads((ROOT / "record" / "cameras.json").read_text(encoding="utf-8"))
    assert set(table) == {camera["cam_id"] for camera in cameras} and all(len(row) == 366 for row in table.values())
    guess = baselines.SeasonNear()
    guess.load_fit(fit)
    game_pairs.open_final_cameras()
    for cam in store.records("final")[::20]:
        days = baselines.local_day_of_year(cam.times, cam.lon)
        apart = guess.predict(cam) - [table[cam.cam_id][day - 1] for day in days]
        assert np.ptp(apart) < 1e-3  # the same but for a constant, which cancels in every pair
