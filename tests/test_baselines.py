"""The simple methods the model has to beat, on made-up rivers and photos."""

from datetime import datetime

import numpy as np
import pytest
from PIL import Image

from unseen_river import baselines, captions, store
from unseen_river.sampling import Sample
from unseen_river.score import rank_agreement


def times_of(days):
    """Midday UTC moments, `days` days after the start of 2026."""
    return np.datetime64("2026-01-01T18:00:00") + np.asarray(days) * np.timedelta64(1, "D")


def yearly(days, peak):
    return np.cos(2 * np.pi * (np.asarray(days) - peak) / 365)


def camera(cam_id, days, levels, lon=-90.0, lat=40.0, names=None, extra=()):
    days = np.asarray(days)
    return store.CameraRecord(
        cam_id=cam_id, site=f"s-{cam_id}", huc4="0101", lat=lat, lon=lon, state="NY", tidal=False,
        times=times_of(days), names=names or [f"{cam_id}-{n}.jpg" for n in range(len(days))],
        levels=np.asarray(levels, dtype=float), extra=list(extra))


def river(cam_id, peak, photos=73, **where):
    """A river whose water is highest on day `peak` of every year."""
    days = np.arange(photos) * 365 // photos
    return camera(cam_id, days, yearly(days, peak), **where)


def score(method, cam):
    return rank_agreement(method.predict(cam), cam.levels)


def test_rank_targets_run_from_low_to_high_and_ties_share_their_average():
    assert baselines.rank_target(np.array([3.0, 1.0, 2.0])).tolist() == [0.5, -0.5, 0.0]
    assert baselines.rank_target(np.array([1.0, 2.0, 2.0, 5.0, 0.0])).tolist() == [-0.25, 0.125, 0.125, 0.5, -0.5]
    assert baselines.rank_target(np.array([4.0, 4.0, 4.0])).tolist() == [0.0, 0.0, 0.0]
    assert baselines.rank_target(np.array([4.0])).tolist() == [0.0]


def test_season_reads_a_new_river_that_peaks_in_april_like_the_others():
    method = baselines.Season()
    method.fit([river(f"r{n}", peak=105) for n in range(5)])
    assert score(method, river("new", peak=105)) > 0.9


def test_season_near_learns_the_western_season_from_western_rivers():
    west = [river(f"w{n}", peak=167, lon=-120.0 - n) for n in range(3)]
    east = [river(f"e{n}", peak=75, lon=-75.0 - n) for n in range(6)]
    new = river("new", peak=167, lon=-119.0)
    plain, near = baselines.Season(), baselines.SeasonNear()
    plain.fit(west + east)
    near.fit(west + east)
    assert score(near, new) > score(plain, new)
    assert score(near, new) > 0.9


@pytest.mark.parametrize("method", [baselines.Season(), baselines.SeasonNear()])
def test_a_camera_with_many_photos_counts_no_more_than_the_others(method):
    april = [river(f"a{n}", peak=105, photos=20) for n in range(2)]
    method.fit(april + [river("october", peak=288, photos=365)])
    assert score(method, river("new", peak=105)) > 0.9


def test_the_extremes_of_training_cameras_are_fitted_too():
    def flat_with_extremes(cam_id):
        april, october = times_of(range(90, 120)), times_of(range(273, 303))
        extra = [Sample(t.astype(datetime), "x.jpg", level)
                 for times, level in ((april, 9.0), (october, 1.0)) for t in times]
        return camera(cam_id, [0, 100, 200], [5.0, 5.0, 5.0], extra=extra)

    method = baselines.Season()
    method.fit([flat_with_extremes("a"), flat_with_extremes("b")])
    new = river("new", peak=105)
    assert len(method.predict(new)) == len(new.levels)
    assert score(method, new) > 0.9


def test_season_goes_by_the_date_at_the_camera():
    far_west = baselines.season_features(np.array(["2026-01-01T05:00:00"], "datetime64[s]"), lon=-150.0)
    greenwich = baselines.season_features(np.array(["2025-12-31T19:00:00"], "datetime64[s]"), lon=0.0)
    assert far_west.shape == (1, 4)
    assert far_west.tolist() == greenwich.tolist()


@pytest.fixture
def photos(tmp_path, monkeypatch):
    """A function that saves one masked gray photo per level and returns their camera."""
    monkeypatch.setattr(store, "DATA", tmp_path)
    monkeypatch.setattr(store, "SPLIT", tmp_path / "split.json")
    monkeypatch.setattr(store, "_final_unlocked", False)
    split = {group: [] for group in store.GROUPS}

    def save(cam_id, grays, levels, group="train"):
        split[group].append(cam_id)
        store.write_json(tmp_path / "split.json", split)
        cam = camera(cam_id, range(len(grays)), levels)
        for name, gray in zip(cam.names, grays):
            path = store.photo_path(cam_id, name, masked=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (32, 18), (gray, gray, gray)).save(path, "JPEG")
        return cam

    return save


def test_brightness_returns_one_number_per_photo(photos):
    grays = list(range(40, 160, 10))
    method = baselines.Brightness()
    method.fit([photos("a", grays, grays), photos("b", grays, grays)])
    new = photos("new", grays, grays, group="practice")
    pred = method.predict(new)
    assert pred.shape == (len(grays),)
    assert np.isfinite(pred).all()
    assert rank_agreement(pred, new.levels) > 0.9


class FakeSegmenter:
    """Says the water share of each photo in turn, and counts the photos it sees."""

    name = "test/fake"
    revision = "one"

    def __init__(self, *shares):
        self.shares, self.seen = list(shares), 0

    def __call__(self, image):
        self.seen += 1
        return self.shares[self.seen - 1]


def test_water_amount_ranks_photos_by_their_water_share(photos):
    cam = photos("a", [10, 20, 30], [1.0, 3.0, 2.0])
    method = baselines.WaterAmount(FakeSegmenter(0.10, 0.50, 0.30))
    method.fit([cam])
    assert method.predict(cam).tolist() == [0.10, 0.50, 0.30]


def test_water_shares_are_kept_for_each_model(photos, tmp_path):
    cam = photos("a", [10, 20], [1.0, 2.0])
    first = FakeSegmenter(0.2, 0.4)
    assert baselines.WaterAmount(first).predict(cam).tolist() == [0.2, 0.4]
    again = FakeSegmenter()
    assert baselines.WaterAmount(again).predict(cam).tolist() == [0.2, 0.4]
    assert (first.seen, again.seen) == (2, 0)
    other = FakeSegmenter(0.6, 0.8)
    other.name = "test/other"
    assert baselines.WaterAmount(other).predict(cam).tolist() == [0.6, 0.8]
    saved = [path for path in (tmp_path / "cache").rglob("*") if path.is_file()]
    assert len(saved) == 4
    assert all(path.suffix == ".json" for path in saved)


def test_water_shares_are_kept_apart_by_revision_and_cover_version(photos, monkeypatch):
    cam = photos("a", [10], [1.0])
    segmenter = FakeSegmenter(0.1, 0.2, 0.3)

    def ask():
        return baselines.WaterAmount(segmenter).predict(cam).tolist()

    assert ask() == [0.1]
    segmenter.revision = "two"
    assert ask() == [0.2]
    monkeypatch.setattr(captions, "COVER_VERSION", captions.COVER_VERSION + 1)
    assert ask() == [0.3]
    assert ask() == [0.3]


def test_cached_water_shares_of_final_test_photos_stay_locked(photos, monkeypatch):
    cam = photos("fi", [10], [1.0], group="final")
    method = baselines.WaterAmount(FakeSegmenter(0.5))
    monkeypatch.setattr(store, "_final_unlocked", True)
    method.predict(cam)
    monkeypatch.setattr(store, "_final_unlocked", False)
    with pytest.raises(store.FinalTestLocked):
        method.predict(cam)


@pytest.mark.parametrize("method", [baselines.Brightness(), baselines.WaterAmount(FakeSegmenter(0.5))])
def test_final_test_photos_stay_locked(photos, method):
    cam = photos("fi", [10], [1.0], group="final")
    if isinstance(method, baselines.Brightness):
        method.fit([photos("a", [10, 200], [1.0, 2.0])])
    with pytest.raises(store.FinalTestLocked):
        method.predict(cam)


def test_the_water_labels_are_found_by_name():
    names = {0: "wall", 3: "sea", 5: "water", 8: "river", 9: "lake", 11: "waterfall"}
    assert baselines.water_labels(names) == [3, 5, 8, 9]
    with pytest.raises(ValueError, match="lake"):
        baselines.water_labels({3: "sea", 5: "water", 8: "river"})
