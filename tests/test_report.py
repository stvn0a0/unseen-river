"""Practice scoring, on made-up cameras. No model is loaded."""

import importlib.util
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from unseen_river import baselines, lock, report, small_layer, store
from unseen_river.sampling import Sample
from unseen_river.score import basin_range

SPEC = importlib.util.spec_from_file_location("practice", Path(__file__).parents[1] / "scripts" / "05_practice.py")
practice = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(practice)


def camera(cam_id, levels, huc4="0101", times=None, lon=-90.0, extra=()):
    levels = np.asarray(levels, dtype=float)
    if times is None:
        times = np.datetime64("2026-03-01T18:00:00") + np.arange(len(levels)) * np.timedelta64(1, "D")
    return store.CameraRecord(
        cam_id=cam_id, site=f"s-{cam_id}", huc4=huc4, lat=40.0, lon=lon, state="NY", tidal=False,
        times=np.array(times, dtype="datetime64[s]"),
        names=[f"{cam_id}-{n}.jpg" for n in range(len(levels))], levels=levels, extra=list(extra))


class Given:
    """A method that predicts what it is told to for each camera."""

    def __init__(self, predictions):
        self.predictions = predictions

    def predict(self, cam):
        return np.asarray(self.predictions[cam.cam_id], dtype=float)


def table(rows):
    return pd.DataFrame(rows, columns=["cam_id", "huc4", "method", "all_pairs", "close_date"])


def scored(method, values, basins=("0101", "0102", "0103")):
    return [(f"c{n}", basins[n % len(basins)], method, value, value) for n, value in enumerate(values)]


def test_gain_is_the_median_of_per_camera_differences():
    df = table(scored("a", [0.1, 0.5, 0.9]) + scored("b", [0.0, 0.5, 0.2]))
    gain = report.gain(df, "a", "b", "close_date")
    assert gain.median == pytest.approx(0.1)  # not 0.5 - 0.2, the difference of the medians
    assert (gain.low, gain.high) == pytest.approx((0.0, 0.7))


def test_gain_resamples_whole_basins_and_leaves_out_cameras_without_both_scores():
    basins = ["1", "1", "2", "3", "3"]
    a = [0.9, 0.8, np.nan, 0.3, 0.7]
    b = [0.1, 0.2, 0.5, np.nan, 0.4]
    df = table(scored("a", a, basins) + scored("b", b, basins)[::-1])  # rows in any order
    expected = basin_range(np.array([0.8, 0.6, 0.3]), ["1", "1", "3"])
    assert report.gain(df, "a", "b", "all_pairs") == pytest.approx(expected)


@pytest.mark.parametrize("rows", [
    scored("a", [0.1, 0.5]) + scored("b", [0.0]),
    scored("a", [0.1]) + scored("b", [0.0, 0.5]),
    scored("a", [0.1]),
], ids=["only a", "only b", "no such method"])
def test_gain_refuses_a_camera_with_only_one_of_the_two_methods(rows):
    with pytest.raises(ValueError, match="one of"):
        report.gain(table(rows), "a", "b", "close_date")


def test_summary_counts_the_cameras_with_a_score():
    df = table(scored("a", [0.1, 0.5, np.nan, 0.9]) + scored("none", [np.nan]))
    found = report.summary(df, "close_date")
    low, high = basin_range(np.array([0.1, 0.5, 0.9]), ["0101", "0102", "0101"])[1:]
    assert found["a"] == dict(median=0.5, low=low, high=high, cameras=3)
    assert found["none"]["cameras"] == 0
    assert all(np.isnan(found["none"][key]) for key in ("median", "low", "high"))


def test_evaluate_scores_every_camera_and_method_and_keeps_those_with_no_score():
    cams = [camera("up", range(8), huc4="0201"), camera("flat", [3.0] * 8), camera("empty", [])]
    methods = {"right": Given(dict(up=range(8), flat=range(8))),
               "wrong": Given(dict(up=range(8, 0, -1), flat=range(8)))}
    df = report.evaluate(methods, cams)
    assert list(df.columns) == ["cam_id", "huc4", "method", "all_pairs", "close_date"]
    assert list(zip(df.cam_id, df.method)) == [
        (cam, method) for cam in ("up", "flat", "empty") for method in ("right", "wrong")]
    assert df.huc4.tolist() == ["0201", "0201", "0101", "0101", "0101", "0101"]
    assert df.all_pairs[:2].tolist() == df.close_date[:2].tolist() == [1.0, -1.0]
    assert df.all_pairs[2:].isna().all() and df.close_date[2:].isna().all()


def test_evaluate_does_not_hide_a_broken_method():
    with pytest.raises(ValueError, match="finite"):
        report.evaluate({"broken": Given(dict(a=[np.nan] * 8))}, [camera("a", range(8))])


def test_days_are_counted_at_the_camera_by_the_sun():
    times = np.array(["2027-01-01T03:00:00", "2027-01-01T12:00:00"], dtype="datetime64[s]")
    assert baselines.local_day_of_year(times, -120.0).tolist() == [365, 1]


def test_close_date_pairs_wrap_at_new_year():
    start = datetime(2026, 12, 27, 18)
    winter = [start + timedelta(days=n) for n in range(10)]  # 27 December to 5 January
    summer = [datetime(2026, 7, 1, 18) + timedelta(days=n) for n in range(5)]
    cam = camera("a", range(15), times=winter + summer)
    # Right within each season, wrong between them: summer is predicted lowest.
    pred = [*range(10), *range(-5, 0)]
    [row] = report.evaluate({"m": Given(dict(a=pred))}, [cam]).itertuples()
    assert row.close_date == 1.0  # the 45 winter pairs and 10 summer pairs, none across the seasons
    assert row.all_pairs == pytest.approx((55 - 50) / 105)


def training_cameras():
    """Twelve cameras in seven basins, some basins with several cameras."""
    basins = ["01"] * 4 + ["02"] * 2 + ["03"] * 2 + ["04", "05", "06", "07"]
    return [camera(f"t{n:02}", np.arange(8), huc4=basin,
                   extra=[Sample(datetime(2026, 3, 1, 18), f"t{n:02}-x.jpg", 9.0)])
            for n, basin in enumerate(basins)]


def test_folds_hold_whole_basins_balanced_and_the_same_every_time():
    cams = training_cameras()
    folds = report.basin_folds(cams)
    assert len(folds) == 5
    assert sorted(cam.cam_id for fold in folds for cam in fold) == sorted(cam.cam_id for cam in cams)
    basins = [{cam.huc4 for cam in fold} for fold in folds]
    assert sum(map(len, basins)) == len(set().union(*basins))  # no basin in two folds
    assert sorted(map(len, folds)) == [2, 2, 2, 2, 4]
    ids = lambda found: [[cam.cam_id for cam in fold] for fold in found]
    assert ids(report.basin_folds(cams[::-1])) == ids(folds)


def test_folds_need_a_basin_each():
    with pytest.raises(ValueError, match="basins"):
        report.basin_folds(training_cameras()[:8])


class Tracked:
    """A stand-in for SmallLayer. `quality` says how many of a camera's photos each setting gets right."""

    def __init__(self, log, quality, backbone, size, penalty):
        self.log, self.settings, self.quality = log, (backbone, size, penalty), quality

    def fit(self, train):
        self.train = train

    def predict(self, cam):
        self.log.append((self.settings, self.train, cam))
        right = self.quality(*self.settings)
        return np.where(np.arange(len(cam.levels)) < right, cam.levels, -cam.levels)


def choose(quality, cams=None):
    log = []
    cams = cams or training_cameras()
    chosen, scores = report.choose_settings(cams, lambda **settings: Tracked(log, quality, **settings))
    return chosen, scores, log


def test_each_training_camera_is_scored_by_a_model_that_never_saw_its_basin():
    cams = training_cameras()
    _, scores, log = choose(lambda *settings: 8, cams)
    assert len(scores) == 28
    assert {(s["backbone"], s["size"], s["penalty"]) for s in scores} == {
        (b, s, p) for b in ("siglip2", "dinov2") for s in (224, 448) for p in (1, 3, 10, 30, 100, 300, 1000)}
    assert all(s["close_date"] == 1.0 for s in scores)
    for settings in {entry[0] for entry in log}:
        predicted = [cam.cam_id for found, _, cam in log if found == settings]
        assert sorted(predicted) == [cam.cam_id for cam in cams]  # once each
    folds = [{cam.cam_id for cam in fold} for fold in report.basin_folds(cams)]
    for _, train, cam in log:
        assert cam.huc4 not in {other.huc4 for other in train}
        [held_out] = [fold for fold in folds if cam.cam_id in fold]
        assert sorted(other.cam_id for other in train) == sorted({c.cam_id for c in cams} - held_out)
        assert len(cam.names) == 8  # regular photos only
        assert all(len(other.extra) == 1 for other in train)


def test_the_highest_median_close_date_score_wins():
    chosen, scores, _ = choose(lambda backbone, size, penalty: 8 if (backbone, size, penalty) == ("dinov2", 448, 3) else 6)
    assert chosen == dict(backbone="dinov2", size=448, penalty=3)
    assert max(s["close_date"] for s in scores) == 1.0


def test_ties_go_to_the_larger_penalty_then_the_smaller_size():
    assert choose(lambda *settings: 8)[0] == dict(backbone="siglip2", size=224, penalty=1000)
    chosen = choose(lambda backbone, size, penalty: 8 if (size, penalty) in [(224, 3), (448, 10)] else 6)[0]
    assert (chosen["size"], chosen["penalty"]) == (448, 10)
    chosen = choose(lambda backbone, size, penalty: 8 if (backbone, size) != ("siglip2", 224) else 6)[0]
    assert chosen == dict(backbone="dinov2", size=224, penalty=1000)


def test_own_camera_reference_is_scored_on_the_photos_it_was_not_fitted_on(monkeypatch):
    def reference(cam, n_labeled, **settings):
        pred = cam.levels.copy()
        pred[:n_labeled] = np.nan
        return pred

    monkeypatch.setattr(small_layer, "own_camera_reference", reference)
    df = report.evaluate_own_camera([camera("a", range(45)), camera("b", range(20))],
                                    dict(backbone="siglip2", size=224, penalty=1))
    assert df.method.tolist() == ["own_camera", "own_camera"]
    assert df.all_pairs[0] == 1.0 and df.close_date[0] == 1.0
    assert np.isnan(df.all_pairs[1])


class BlueSegmenter:
    name, revision = "made-up/water", "1"

    def __call__(self, image):
        return np.asarray(image)[..., 2].mean() / 255


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A made-up project, locked: six training and three practice basins, 40 photos a camera.

    A photo's red says how high the water is. write(flip=True) redoes it with the
    practice cameras' levels upside down.
    """
    data = tmp_path / "data"
    monkeypatch.setattr(store, "DATA", data)
    monkeypatch.setattr(store, "SPLIT", tmp_path / "rules" / "split.json")
    monkeypatch.setattr(practice, "ROOT", tmp_path)
    monkeypatch.setattr(store, "_final_unlocked", False)

    def embed(backbone, size, images, device):
        rows = []
        for image in images:
            red, green, blue = np.asarray(image, dtype=np.float32).reshape(-1, 3).mean(axis=0) / 255
            rows.append([red + (0.3 if backbone == "dinov2" else 0) * green, green, blue])
        return np.array(rows, dtype=np.float32)

    monkeypatch.setattr(small_layer, "_embed", embed)
    groups = dict(train=[f"tr{n}" for n in range(6)], practice=[f"pr{n}" for n in range(3)],
                  final=["fi0"], dropped=[])

    def write(flip=False):
        random = np.random.default_rng(1)
        sites, cameras = [], {}
        for number, cam_id in enumerate(groups["train"] + groups["practice"]):
            cameras[cam_id] = dict(site=f"s-{cam_id}", huc4=f"{number:04}", state="NY")
            sites.append(dict(site=f"s-{cam_id}", lat=40.0, lon=-90.0, tidal=False))
            photos = []
            for n in range(40):
                level = float(random.uniform(0, 1))
                name = f"{cam_id}-{n}.jpg"
                path = store.photo_path(cam_id, name, masked=True)
                path.parent.mkdir(parents=True, exist_ok=True)
                color = (int(level * 250), int(random.integers(256)), int(random.integers(256)))
                Image.new("RGB", (32, 18), color).save(path, "JPEG")
                shown = 1 - level if flip and cam_id in groups["practice"] else level
                time = datetime(2026, 1, 1, 18) + timedelta(days=9 * n)
                photos.append(dict(time=time.isoformat(), name=name, level=shown))
            store.write_json(data / "samples" / f"{cam_id}.json", dict(samples=photos, extremes=[]))
        store.write_json(data / "sites.json", sites)
        store.write_json(store.SPLIT, dict(groups, cameras=cameras))

    write()
    for name in lock.LOCKED:
        path = tmp_path / name
        if path != store.SPLIT:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("made up\n")
    lock.write(tmp_path)
    return write


def run(tmp_path, name="simple.json"):
    out = tmp_path / "results" / name
    practice.run(out, segmenter=BlueSegmenter())
    return out


def test_the_script_scores_all_methods_and_writes_the_same_bytes_twice(project, tmp_path, capsys):
    out = run(tmp_path)
    printed = capsys.readouterr().out
    assert run(tmp_path, "again.json").read_bytes() == out.read_bytes()

    text = out.read_text()
    assert "NaN" not in text
    results = json.loads(text)
    methods = ["season", "season_near", "brightness", "water", "small_layer"]
    assert set(results["settings"]) == {"backbone", "size", "penalty"}
    assert len(results["cross_validation"]) == 28
    for column in ("all_pairs", "close_date"):
        assert set(results["summary"][column]) == set(methods)
        assert set(results["gains"][column]) == set(methods[:-1])
        assert results["summary"][column]["small_layer"]["cameras"] == 3
        assert results["gains"][column]["water"]["median"] > 0.5
    assert results["summary"]["all_pairs"]["small_layer"]["median"] > 0.8
    assert len(results["cameras"]) == 15
    assert {row["cam_id"] for row in results["cameras"]} == {"pr0", "pr1", "pr2"}
    assert results["own_camera"]["labeled_photos"] == 32
    assert len(results["own_camera"]["cameras"]) == 3
    assert all(name in printed for name in methods)
    assert "not a rival" in printed and "fewer photos" in printed
    assert "WARNING" not in printed


def test_practice_cameras_play_no_part_in_choosing_the_settings(project, tmp_path):
    before = json.loads(run(tmp_path).read_bytes())
    project(flip=True)
    after = json.loads(run(tmp_path).read_bytes())
    assert after["summary"] != before["summary"]  # the change did reach the practice scores
    assert after["settings"] == before["settings"]
    assert after["cross_validation"] == before["cross_validation"]


def test_the_script_warns_of_a_small_layer_that_looks_broken(project, tmp_path, capsys):
    project(flip=True)
    run(tmp_path)
    assert "look for a bug before going on" in capsys.readouterr().out


def test_the_script_warns_when_the_small_layer_has_no_score(project, tmp_path, capsys):
    for path in (store.DATA / "samples").glob("pr*.json"):
        saved = store.read_json(path, None)
        for photo in saved["samples"]:
            photo["level"] = 2.0
        store.write_json(path, saved)
    with pytest.raises(ValueError, match="no camera has a score"):  # there is no gain to report
        run(tmp_path)
    assert "look for a bug before going on" in capsys.readouterr().out


def test_nothing_is_fitted_when_a_locked_file_has_changed(project, tmp_path, monkeypatch):
    monkeypatch.setattr(report, "choose_settings", lambda train: pytest.fail("fitted before checking the lock"))
    (tmp_path / "rules" / "RULES.md").write_text("changed\n")
    with pytest.raises(SystemExit, match="RULES.md has changed since it was locked"):
        run(tmp_path)


def test_a_score_that_is_missing_is_written_as_null(tmp_path):
    assert store.without_nan(dict(a=[float("nan"), 0.5], b="x", c=3)) == dict(a=[None, 0.5], b="x", c=3)


@pytest.mark.parametrize("remove, message", [
    ("rules/split.json", "03_split.py"),
    ("rules/LOCK.txt", "lock_rules.py"),
    ("data/sites.json", "sites.json is missing"),
    ("data/samples/pr0.json", "pr0.json is missing"),
    ("data/photos/masked/tr0/tr0-0.jpg", "1 photos have no covered copy"),
])
def test_the_script_says_what_is_not_there_yet(project, tmp_path, remove, message):
    (tmp_path / remove).unlink()
    with pytest.raises(SystemExit, match=message):
        run(tmp_path)
    assert not (tmp_path / "results").exists()


@pytest.mark.parametrize("value, limit, shown", [
    (0.4496, 0.45, "+0.4496"), (0.45, 0.45, "+0.450"), (0.4504, 0.45, "+0.4504"), (0.31, 0.45, "+0.310"),
    (0.0004, 0, "+0.0004"), (-0.0004, 0, "-0.0004"), (0.0, 0, "+0.000"), (1e-17, 0, "+1e-17"), (0.1, 0, "+0.100"),
])
def test_a_number_near_its_limit_shows_on_which_side_it_is(value, limit, shown):
    assert report.beside(value, limit) == shown


def test_the_low_end_of_a_range_shows_whether_it_is_above_0():
    assert report.with_range(dict(median=0.1, low=0.0003, high=0.2)) == "+0.100 [+0.0003, +0.200]"
    assert report.with_range(dict(median=0.0999, low=0.01, high=0.2), least=0.1) == "+0.0999 [+0.010, +0.200]"
