"""The daily job, on made-up services and a made-up model."""

import importlib.metadata
import importlib.util
import io
import json
import urllib.error
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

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
    return {(cam_id, name): "broken photo" if cam_id == "c3" else float(daily.taken_at(name).day) for cam_id, name in wanted}


def run(folder, now=NOW, client=None, fewest=1, **more):
    return step.run(folder, client or Client(), CAMERAS, SEASON, judge, now, fewest=fewest, **more)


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
        run(begun, client=client)
    assert not (begun / "days" / "2026-12-30.json").exists() and not (begun / "latest.json").exists()


def test_one_cameras_trouble_is_only_its_own(begun):
    client = Client()
    ask = client.photo_names

    def names(cam_id, start, end):
        if cam_id == "c0":
            raise OSError("no answer")
        return ask(cam_id, start, end)

    client.photo_names = names
    run(begun, client=client, fewest=0)
    assert saved(begun, "2026-12-30")["missing"]["c0"] == "no answer"


# A day that few cameras answered

class NoPhotosSince(Client):
    """An outage: no camera has a photo from this day on."""

    def __init__(self, day):
        super().__init__()
        self.day = day

    def photo_names(self, cam_id, start, end):
        return [name for name in super().photo_names(cam_id, start, end) if daily.taken_at(name).date() < self.day]


def test_a_thin_day_isnt_saved_while_it_can_be_tried_again(begun):
    with pytest.raises(SystemExit, match="Only 1 of the 4 cameras .* December 30, 2026"):
        run(begun, fewest=2)
    assert not (begun / "days" / "2026-12-30.json").exists() and not (begun / "latest.json").exists()
    assert run(begun, now=NOW + timedelta(days=1)) == [date(2026, 12, 30), date(2026, 12, 31)]


def test_days_before_a_thin_one_are_saved_and_later_ones_wait(begun, capsys):
    client = NoPhotosSince(date(2026, 12, 31))
    assert run(begun, now=NOW + timedelta(days=2), client=client) == [date(2026, 12, 30)]
    assert sorted(path.stem for path in (begun / "days").iterdir())[-1] == "2026-12-30"
    assert json.loads((begun / "latest.json").read_text())["day"] == "2026-12-30"
    assert "::warning::Only 0 of the 4 cameras" in capsys.readouterr().out


def test_a_thin_day_that_cant_wait_any_longer_is_recorded_as_it_is(begun):
    outage = date(2026, 12, 30)
    for late in range(6):  # December 30 to January 4 are the newest day, one after the other
        with pytest.raises(SystemExit):
            run(begun, now=NOW + timedelta(days=late), client=NoPhotosSince(outage))
    assert run(begun, now=NOW + timedelta(days=6), client=NoPhotosSince(outage)) == [outage]
    record = saved(begun, "2026-12-30")
    assert record["shots"] == {} and record["missing"]["c0"] == "no photo"


def test_the_background_is_taken_as_it_is(tmp_path):
    assert len(run(tmp_path, fewest=4, background=3)) == 3


def test_the_real_job_asks_for_most_of_the_cameras():
    assert step.FEWEST == 60


# Trouble that lasts

def cameras(count):
    return [dict(cam_id=f"c{n}", site=str(n), series_id=f"s{n}", lat=45.0, lon=-90.0) for n in range(10, 10 + count)]


def test_after_a_few_silent_cameras_in_a_row_the_rest_arent_asked():
    asked = []

    class Silent(Client):
        def photo_names(self, cam_id, start, end):
            asked.append(cam_id)
            raise OSError("no answer")

    found = step.look(Silent(), cameras(30), [date(2026, 12, 30)], NOW)[date(2026, 12, 30)]
    assert len(asked) == step.SILENT_IN_A_ROW
    assert set(found.values()) == {"no answer"} and len(found) == 30


def test_silent_cameras_among_others_stop_nothing():
    class Shaky(Client):
        def photo_names(self, cam_id, start, end):
            if int(cam_id[1:]) % 3:
                raise OSError("no answer")
            return super().photo_names(cam_id, start, end)

    found = step.look(Shaky(), cameras(30), [date(2026, 12, 30)], NOW)[date(2026, 12, 30)]
    assert sum(seen != "no answer" for seen in found.values()) == 10


def test_trouble_is_sat_out_for_minutes_not_hours(monkeypatch):
    monkeypatch.setattr(usgs, "GIVE_UP_WAITED", 3600)
    waits = []

    def get(url):
        raise OSError("no answer")

    with pytest.raises(OSError):
        step.new_client(get=get, sleep=waits.append).download("https://example.com")
    assert 30 <= sum(waits) <= 180


def test_a_record_that_hasnt_a_start_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="background"):
        run(tmp_path)


# The frozen model

def test_a_model_with_another_checksum_is_refused(tmp_path):
    (tmp_path / "epoch-6.safetensors").write_bytes(b"another model")
    (tmp_path / "run.json").write_bytes(b"{}")
    with pytest.raises(SystemExit, match="not the frozen"):
        step.check_frozen(tmp_path)


MODEL = ROOT / "data" / "runs" / "tune" / "dinov2-448-lr1e-05-blocks4-epochs6-seed1"
needs_model = pytest.mark.skipif(not MODEL.exists(), reason="the trained model isn't here")


@needs_model
def test_everything_that_was_frozen_and_is_used_is_checked():
    names = {name for name, _, _ in step.frozen_files(MODEL)}
    assert {name.rpartition("/")[2] for name in names if name.startswith("data/")} == {"epoch-6.safetensors", "run.json"}
    assert {"src/unseen_river/captions.py", "src/unseen_river/finetune.py", "src/unseen_river/small_layer.py",
            "src/unseen_river/store.py", "src/unseen_river/usgs.py"} <= names
    assert {name.rpartition("/")[2] for name in names if name.startswith("facebook/dinov2-base/")} == {
        "config.json", "model.safetensors", "preprocessor_config.json"}
    assert sum(name.endswith(".onnx") for name in names) == 3
    step.check_frozen(MODEL)


@needs_model
@pytest.mark.parametrize("changed", ["src/unseen_river/captions.py", "PP-OCRv6_det_small.onnx", "dinov2-base"])
def test_any_changed_file_stops_the_run(changed, monkeypatch, tmp_path):
    (tmp_path / "other").write_bytes(b"something else")
    real = step.frozen_files
    monkeypatch.setattr(step, "frozen_files", lambda model: [
        (name, tmp_path / "other" if changed in name else path, checksum) for name, path, checksum in real(model)])
    with pytest.raises(SystemExit, match=changed):
        step.check_frozen(MODEL)


@needs_model
def test_another_version_of_a_package_stops_the_run(monkeypatch):
    real = importlib.metadata.version
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "0.1" if name == "transformers" else real(name))
    with pytest.raises(SystemExit, match="transformers 0.1"):
        step.check_frozen(MODEL)


def test_pytorch_for_a_normal_processor_is_the_same_version(monkeypatch):
    real = importlib.metadata.version
    monkeypatch.setattr(importlib.metadata, "version", lambda name: real(name).partition("+")[0] + "+cpu" if name == "torch" else real(name))
    step.check_versions()


# Photos and their scores

class Photos:
    """Answers each photo with what is in `answers`, by its name: bytes, or an exception."""

    def __init__(self, answers):
        self.answers, self.asked = answers, []

    def download(self, url):
        name = url.rpartition("/")[2]
        self.asked.append(name)
        answer = self.answers[name]
        if isinstance(answer, Exception):
            raise answer
        return answer


def picture(shade):
    """A photo whose average brightness is about `shade`."""
    pixels = np.random.default_rng(shade).integers(shade - 30, shade + 30, (180, 320, 1)).repeat(3, axis=2)
    data = io.BytesIO()
    Image.fromarray(pixels.astype(np.uint8)).save(data, "JPEG", quality=95)
    return data.getvalue()


def refusal(code):
    return urllib.error.HTTPError("https://example.com", code, "refused", {}, None)


@pytest.mark.parametrize("answer, reason", [
    (picture(100), None), (refusal(404), "broken photo"), (b"not a photo", "broken photo"), (refusal(403), "no answer"),
    (refusal(503), "no answer"), (OSError("reset"), "no answer"), (usgs.RateLimited("a long wait"), "no answer")])
def test_a_photo_that_cant_be_used_has_its_reason(tmp_path, monkeypatch, answer, reason):
    monkeypatch.setattr(store, "DATA", tmp_path)
    assert step.fetch(Photos({"a.jpg": answer}), "made-up-1", "a.jpg") == reason
    assert store.photo_path("made-up-1", "a.jpg", masked=True).exists() == (reason is None)


def test_a_photo_that_cant_be_covered_is_never_scored(tmp_path, monkeypatch):
    def fail(cam_id, name):
        raise ValueError("a strange picture")

    monkeypatch.setattr(store, "DATA", tmp_path)
    monkeypatch.setattr(step.captions, "cover_photo", fail)
    assert step.fetch(Photos({"a.jpg": picture(100)}), "made-up-1", "a.jpg") == "broken photo"


@pytest.fixture
def brightness_judge(tmp_path, monkeypatch):
    """A Judge whose model scores a photo by the brightness of its covered copy."""
    class Brightness:
        def __init__(self, folder, device):
            assert device == "cpu"

        def predict(self, cam):
            return np.array([np.asarray(store.open_photo(cam.cam_id, name, masked=True)).mean() for name in cam.names])

    monkeypatch.setattr(store, "DATA", tmp_path)
    monkeypatch.setattr(step, "check_frozen", lambda folder: None)
    monkeypatch.setattr(step.finetune, "FineTuned", Brightness)
    return lambda answers: step.Judge(tmp_path, Photos(answers))


def test_every_photo_gets_its_own_score(brightness_judge):
    shades = {f"{letter}.jpg": 60 + 25 * n for n, letter in enumerate("fbdace")}
    wanted = [(f"made-up-{n % 2}", name) for n, name in enumerate(shades)]
    scores = brightness_judge({name: picture(shade) for name, shade in shades.items()} | {"d.jpg": refusal(404)})(wanted)
    assert list(sorted(scores)) == sorted(wanted) and scores.pop(("made-up-0", "d.jpg")) == "broken photo"
    for (_, name), score in scores.items():
        assert score == pytest.approx(shades[name], abs=5), name


def test_after_a_few_silent_photos_in_a_row_the_rest_arent_asked(brightness_judge):
    wanted = [("made-up-1", f"{n}.jpg") for n in range(40)]
    judge = brightness_judge({name: OSError("reset") for _, name in wanted})
    assert set(judge(wanted).values()) == {"no answer"}
    assert len(judge._client.asked) <= step.SILENT_IN_A_ROW + step.AT_ONCE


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
