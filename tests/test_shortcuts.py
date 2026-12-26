"""The shortcut checks, on made-up photos and features. No model, card or network."""

from datetime import datetime, timedelta
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
import transformers
from PIL import Image, ImageDraw

from unseen_river import captions, report, shortcuts, small_layer, store


def camera(cam_id="pr", levels=(1, 2, 3), state="NY", tidal=False, huc4="0101", times=None, extra=()):
    levels = np.asarray(levels, dtype=float)
    if times is None:
        times = [datetime(2026, 1, 1, 18) + timedelta(days=n) for n in range(len(levels))]
    return store.CameraRecord(
        cam_id=cam_id, site=f"s-{cam_id}", huc4=huc4, lat=40.0, lon=-90.0, state=state, tidal=tidal,
        times=np.array(times, dtype="datetime64[s]"), names=[f"{n}.jpg" for n in range(len(levels))],
        levels=levels, extra=list(extra))


@pytest.fixture
def project(tmp_path, monkeypatch):
    """An empty data folder, with practice cameras "pr" and "p0" to "p9" and a final one "fi"."""
    monkeypatch.setattr(store, "DATA", tmp_path / "data")
    monkeypatch.setattr(store, "SPLIT", tmp_path / "split.json")
    monkeypatch.setattr(store, "_final_unlocked", False)
    practice = ["pr", *(f"p{n}" for n in range(10))]
    store.write_json(tmp_path / "split.json", dict(train=["tr"], practice=practice, final=["fi"], dropped=[]))
    return tmp_path


# Dropping photos

def test_without_removes_the_same_photos_from_times_names_and_levels():
    extra = [object()]
    cam = camera(levels=[1, 2, 3, 4], extra=extra)
    times = cam.times.copy()
    left = shortcuts.without(cam, np.array([False, True, False, True]))
    np.testing.assert_array_equal(left.times, times[[0, 2]])
    assert left.names == ["0.jpg", "2.jpg"]
    np.testing.assert_array_equal(left.levels, [1, 3])
    assert left.extra == extra and (left.cam_id, left.huc4, left.state) == ("pr", "0101", "NY")
    assert cam.names == ["0.jpg", "1.jpg", "2.jpg", "3.jpg"] and len(cam.levels) == 4
    np.testing.assert_array_equal(cam.times, times)


def test_a_camera_that_loses_all_its_photos_has_no_score():
    left = shortcuts.without(camera(), np.ones(3, bool))
    assert left.names == [] and len(left.times) == 0 and len(left.levels) == 0
    table = report.evaluate({"model": None}, [left])
    assert table[["all_pairs", "close_date"]].isna().all().all()


@pytest.mark.parametrize("drop", [np.zeros(2, bool), np.array([0, 1, 0])])
def test_without_refuses_anything_but_one_yes_or_no_per_photo(drop):
    with pytest.raises(ValueError, match="one True or False per photo"):
        shortcuts.without(camera(), drop)


# A moved view

WIDTH, HEIGHT, MARGIN = 640, 360, 128


def scene() -> np.ndarray:
    """A wide made-up landscape of gray shapes, to cut views out of."""
    rng = np.random.default_rng(1)
    image = Image.new("L", (WIDTH + 2 * MARGIN, HEIGHT), 90)
    pen = ImageDraw.Draw(image)
    for _ in range(90):
        x, y = rng.integers(0, image.width), rng.integers(0, image.height)
        pen.rectangle((x, y, x + rng.integers(10, 90), y + rng.integers(10, 70)), fill=int(rng.integers(20, 230)))
    return np.asarray(image, dtype=float)


def month_camera(moved, photos_per_month=6, cam_id="pr", boxes=(), brightness=lambda month: 1.0, land=None):
    """Saves a camera's masked photos: one month for each entry of moved.

    moved[month] is how far the view is moved sideways, as a share of the width.
    Every photo has its own light and noise, and water that stands at its own height.
    boxes are caption boxes painted over, each as (left, top, right, bottom).
    """
    land, rng = scene() if land is None else land, np.random.default_rng(2)
    times = []
    for month, shift in enumerate(moved):
        count = photos_per_month if isinstance(photos_per_month, int) else photos_per_month[month]
        left = MARGIN + round(shift * WIDTH)
        for n in range(count):
            view = land[:, left:left + WIDTH] * rng.uniform(0.9, 1.1) * brightness(month)
            view = view + rng.normal(0, 4, view.shape)
            view[int(rng.integers(280, 330)):] = 60
            image = Image.fromarray(np.clip(view, 0, 255).astype(np.uint8)).convert("RGB")
            for box in boxes:
                image.paste(captions.GRAY, box)
            path = store.photo_path(cam_id, f"{len(times)}.jpg", masked=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            image.save(path, "JPEG", quality=95)
            times.append(datetime(2026, 1 + month, 1, 18) + timedelta(days=n))
    return camera(cam_id, levels=range(len(times)), times=times)


@pytest.mark.parametrize("brightness", [lambda month: 1.0, lambda month: 0.5 if month >= 3 else 1.2],
                         ids=["steady", "darker later"])
def test_changed_brightness_is_no_move(project, brightness):
    assert shortcuts.view_shifted(month_camera([0] * 6, brightness=brightness)) is False


def test_a_small_sway_is_no_move(project):
    assert shortcuts.view_shifted(month_camera([0, 0.015, -0.01, 0.01, 0, -0.015])) is False


@pytest.mark.parametrize("moved", [
    [0, 0, 0, 0.15, 0.15, 0.15], [0.15, 0.15, 0.15, 0, 0, 0], [0, 0.15, 0, 0.15, 0, 0.15],
    [0, 0.15], [0, 0, 0, 0, -0.15, -0.15],
], ids=["later half", "earlier half", "every other month", "two months", "the other way"])
def test_a_lasting_move_of_15_percent_is_found(project, moved):
    assert shortcuts.view_shifted(month_camera(moved)) is True


def test_one_odd_month_is_not_a_lasting_move(project):
    assert shortcuts.view_shifted(month_camera([0, 0, 0.15, 0, 0, 0])) is False


def test_months_with_very_few_photos_are_ignored(project):
    cam = month_camera([0, 0, 0, 0.15, 0.15], photos_per_month=[6, 6, 6, 2, 2])
    assert shortcuts.view_shifted(cam) is False
    assert shortcuts.view_shifted(month_camera([0.15], cam_id="p0")) is False


def test_caption_boxes_that_never_move_do_not_hide_a_move(project):
    # A washed-out view under a bright sky: the boxes' outlines are stronger than anything in it.
    faint = 205 + (scene() - 128) * 0.08
    words = [(x, y, x + 44, y + 22) for x in range(8, 600, 64) for y in (8, 44)]
    moved = month_camera([0, 0, 0, 0.15, 0.15, 0.15], land=faint, boxes=words)
    assert shortcuts.view_shifted(moved) is True
    assert shortcuts.view_shifted(month_camera([0] * 6, cam_id="p0", land=faint, boxes=words)) is False


def soft_scene(seed, contrast=40.0) -> np.ndarray:
    """A landscape with no sharp outlines: smooth random shading, mostly broad shapes."""
    rng = np.random.default_rng(seed)
    across = WIDTH + 2 * MARGIN
    frequency = np.hypot(np.fft.fftfreq(across)[None, :], np.fft.fftfreq(HEIGHT)[:, None])
    frequency[0, 0] = 1
    image = np.fft.ifft2(np.fft.fft2(rng.normal(size=(HEIGHT, across))) / frequency ** 2).real
    image -= image.mean()
    return 120 + contrast * image / image.std()


WORDS = [(x, y, x + 44, y + 22) for x in range(8, 600, 64) for y in (8, 44)]


@pytest.mark.parametrize("boxes", [(), WORDS], ids=["no boxes", "boxes"])
# (seed, contrast, how much darker the last three months are). With the edges' average left in, the moved
# cameras of the first four came out as "not moved": the match locked onto no shift at all.
@pytest.mark.parametrize("seed, contrast, darker", [
    (0, 40, 1.0), (3, 30, 1.0), (7, 25, 1.0), (5, 20, 1.0), (1, 40, 0.7), (2, 25, 0.7), (3, 25, 0.7)])
def test_on_a_soft_view_a_move_is_found_and_none_is_made_up(project, seed, contrast, darker, boxes):
    land, light = soft_scene(seed, contrast), lambda month: darker if month >= 3 else 1.0
    moved = month_camera([0, 0, 0, 0.15, 0.15, 0.15], land=land, boxes=boxes, brightness=light)
    assert shortcuts.view_change(moved) == "moved"
    still = month_camera([0] * 6, cam_id="p0", land=land, boxes=boxes, brightness=light)
    assert shortcuts.view_change(still) == "not moved"


@pytest.mark.parametrize("moved", [[0] * 6, [0, 0, 0, 0.15, 0.15, 0.15]], ids=["still", "moved"])
@pytest.mark.parametrize("seed", [0, 1])
def test_months_too_faint_to_match_are_never_called_moved(project, seed, moved):
    cam = month_camera(moved, land=soft_scene(seed, contrast=5))
    assert shortcuts.view_change(cam) == "couldn't tell"
    assert shortcuts.view_shifted(cam) is False


def test_a_match_that_cannot_be_trusted_is_not_a_move(project):
    # So faint that the month to month noise decides the best match: this once came out as moved.
    cam = month_camera([0] * 6, land=soft_scene(1, contrast=3))
    assert shortcuts.view_change(cam) == "couldn't tell"


def test_one_usable_month_cannot_tell(project):
    assert shortcuts.view_change(month_camera([0.15])) == "couldn't tell"
    assert shortcuts.view_change(month_camera([0, 0], cam_id="p0")) == "not moved"
    assert shortcuts.view_change(camera("p1", levels=[])) == "couldn't tell"


def test_the_view_of_a_final_test_camera_stays_locked(project):
    for check in (shortcuts.view_change, shortcuts.view_shifted):
        with pytest.raises(store.FinalTestLocked):
            check(camera("fi", levels=[]))


# Snow

@pytest.fixture
def made_up_snow(project, monkeypatch):
    """Features whose pooled half points at "snow" or at "no snow" by the given amounts."""
    leads, asked = {}, []

    def features(cam_id, names, backbone, size, device, masked=True):
        asked.append((cam_id, backbone, size, device))
        rows = [[0.5 + leads[cam_id][name] / 2, 0.5 - leads[cam_id][name] / 2, 7.0, -7.0] for name in names]
        return np.array(rows, dtype=np.float32)

    monkeypatch.setattr(small_layer, "features", features)
    monkeypatch.setattr(shortcuts, "_embed_text", lambda sentences: np.eye(2, dtype=np.float32))
    return leads, asked


def test_snowy_takes_the_nearer_sentence(made_up_snow):
    leads, asked = made_up_snow
    cam = camera()
    leads["pr"] = {"0.jpg": 0.2, "1.jpg": -0.1, "2.jpg": 0.01}
    np.testing.assert_allclose(shortcuts.snow_lead(cam), [0.2, -0.1, 0.01], atol=1e-6)
    flags = shortcuts.snowy(cam)
    assert flags.dtype == bool and flags.tolist() == [True, False, True]
    assert shortcuts.snowy(cam, threshold=0.1).tolist() == [True, False, False]
    assert asked[0] == ("pr", "siglip2", 224, "cuda")


def test_a_camera_with_no_photos_has_no_snow_flags(made_up_snow):
    flags = shortcuts.snowy(camera(levels=[]))
    assert flags.dtype == bool and flags.shape == (0,)


def test_snow_is_refused_for_a_final_test_camera_before_anything_is_read(made_up_snow):
    _, asked = made_up_snow
    for levels in ([], [1, 2]):
        with pytest.raises(store.FinalTestLocked):
            shortcuts.snowy(camera("fi", levels=levels))
    assert asked == []


def test_the_two_sentences_are_read_once_by_the_pinned_model(project, monkeypatch):
    tokenizer, model = MagicMock(), MagicMock()
    tokenizer.return_value.return_value = {"input_ids": torch.zeros(2, 64, dtype=torch.long)}
    model.return_value.text_model.return_value.pooler_output = torch.tensor([[3.0, 4.0], [0.0, 2.0]])
    model.return_value.eval.return_value = model.return_value
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", tokenizer)
    monkeypatch.setattr(transformers.AutoModel, "from_pretrained", model)
    for _ in range(2):
        shortcuts._cached_text.cache_clear()  # the second time it comes from the file
        np.testing.assert_allclose(shortcuts._text_features(), [[0.6, 0.8], [0.0, 1.0]], rtol=1e-6)
    repo, revision = small_layer.BACKBONES["siglip2"]
    tokenizer.assert_called_once_with(repo, revision=revision, token=False)
    model.assert_called_once_with(repo, revision=revision, token=False, use_safetensors=True, dtype=torch.float32)
    tokenizer.return_value.assert_called_once_with(
        ["a river with snow or ice", "a river with no snow or ice"],
        padding="max_length", max_length=64, return_tensors="pt")


def test_the_sentences_are_read_again_if_their_length_changes(project, monkeypatch):
    lengths = []

    def embed(sentences):
        lengths.append(shortcuts.TEXT_LENGTH)
        return np.eye(2, dtype=np.float32)

    monkeypatch.setattr(shortcuts, "_embed_text", embed)
    for length in (64, 64, 32):
        monkeypatch.setattr(shortcuts, "TEXT_LENGTH", length)
        shortcuts._cached_text.cache_clear()
        shortcuts._text_features()
    assert lengths == [64, 32]


# Groups

@pytest.mark.parametrize("state, region", [
    ("NY", "Northeast"), ("PA", "Northeast"), ("OH", "Midwest"), ("ND", "Midwest"), ("DC", "South"),
    ("TX", "South"), ("MT", "West"), ("HI", "West"), ("PR", "other"), ("", "other"),
])
def test_the_region_comes_from_the_state(state, region):
    assert shortcuts.region(state) == region


def test_every_state_is_in_exactly_one_region():
    states = [state for states in shortcuts.REGIONS.values() for state in states]
    assert len(states) == len(set(states)) == 51  # with the District of Columbia


@pytest.mark.parametrize("low, high, group", [
    (3.3, 4.3, "1 to 2 ft"), (3.3, 5.3, "1 to 2 ft"), (3.3, 5.31, "over 2 to 5 ft"),
    (0.3, 5.3, "over 2 to 5 ft"), (0.3, 5.31, "over 5 ft"),
])
def test_an_exact_2_or_5_ft_belongs_to_the_group_below(low, high, group):
    assert shortcuts.level_group(camera(levels=[low, high])) == group


def test_a_camera_with_no_photos_has_no_level_group():
    assert shortcuts.level_group(camera(levels=[])) == "no photos"


# The scores and the report

class MadeUpModel:
    """Right about every photo that is painted over, and backwards with the captions left in."""

    def predict(self, cam, masked=True):
        return cam.levels if masked else -cam.levels


@pytest.fixture
def checked(project, monkeypatch):
    """Seven cameras: the first is tidal and moved, the last has nothing but snow."""
    cams = [camera(f"p{n}", levels=np.arange(8), huc4=f"01{n:02}", tidal=n == 0, state="NY" if n else "TX")
            for n in range(7)]
    snow = {f"p{n}": np.zeros(8, bool) for n in range(7)}
    snow["p6"][:] = True
    snow["p0"][:2] = True
    monkeypatch.setattr(shortcuts, "snowy", lambda cam, threshold=0.0, device="cuda": snow[cam.cam_id])
    views = {"p0": "moved", "p1": "couldn't tell"}
    monkeypatch.setattr(shortcuts, "view_change", lambda cam: views.get(cam.cam_id, "not moved"))
    return shortcuts.check_cameras(MadeUpModel(), cams)


def test_each_camera_is_scored_painted_over_left_in_and_without_snow(checked):
    scores, tags = checked
    close = scores.pivot(index="cam_id", columns="method", values="close_date")
    assert (close[shortcuts.PAINTED] == 1).all() and (close[shortcuts.LEFT_IN] == -1).all()
    assert close[shortcuts.NO_SNOW].isna().tolist() == [False] * 6 + [True]
    assert tags.set_index("cam_id").loc["p0", ["photos", "snowy", "tidal", "view", "level", "region"]].tolist() == [
        8, 2, "tidal", "moved", "over 5 ft", "South"]


def test_the_report_gives_every_split_both_columns_and_says_when_a_group_is_small(checked):
    text = shortcuts.report_text(*checked, "The made-up model, on seven practice cameras.")
    one = "+1.000 [+1.000, +1.000]"
    assert "The made-up model, on seven practice cameras." in text
    assert "10 of 56 photos are flagged" in text
    assert f"| all photos | {one} | 7 | {one} | 7 |  |" in text
    assert f"| without snowy photos | {one} | 6 | {one} | 6 |  |" in text
    two = "-2.000 [-2.000, -2.000]"
    assert f"| left in minus painted over, camera by camera | {two} | 7 | {two} | 7 |  |" in text
    few = "too few cameras to mean much"
    assert f"| tidal | {one} | 1 | {one} | 1 | {few} |" in text
    assert f"| not tidal | {one} | 6 | {one} | 6 |  |" in text
    assert f"| moved | {one} | 1 | {one} | 1 | {few} |" in text
    assert f"| not moved | {one} | 5 | {one} | 5 |  |" in text
    assert f"| couldn't tell | {one} | 1 | {one} | 1 | {few} |" in text
    assert f"| over 5 ft | {one} | 7 | {one} | 7 |  |" in text
    assert f"| 1 to 2 ft | no score | 0 | no score | 0 | {few} |" in text
    assert f"| South | {one} | 1 | {one} | 1 | {few} |" in text
    assert f"| West | no score | 0 | no score | 0 | {few} |" in text
    assert "1 camera has no close-date score without snowy photos" in text


def test_the_report_copes_with_every_photo_being_snowy(project, monkeypatch):
    monkeypatch.setattr(shortcuts, "snowy", lambda cam, threshold=0.0, device="cuda": np.ones(len(cam.names), bool))
    monkeypatch.setattr(shortcuts, "view_change", lambda cam: "not moved")
    scores, tags = shortcuts.check_cameras(MadeUpModel(), [camera("p0", levels=np.arange(8))])
    assert "| without snowy photos | no score | 0 | no score | 0 |" in shortcuts.report_text(scores, tags, "x")


def test_the_report_ends_with_one_line_for_each_camera(checked):
    text = shortcuts.report_text(*checked, "x")
    last = text[text.index("## Each camera"):]
    assert last.count("\n## ") == 0
    assert "| p0 | TX | 7.0 ft | tidal | moved | +1.000 | +1.000 |" in last
    assert "| p1 | NY | 7.0 ft | not tidal | couldn't tell | +1.000 | +1.000 |" in last
    assert len([line for line in last.splitlines() if line.startswith("| p")]) == 7


def test_a_camera_with_no_score_says_so_in_its_line(project, monkeypatch):
    monkeypatch.setattr(shortcuts, "snowy", lambda cam, threshold=0.0, device="cuda": np.zeros(len(cam.names), bool))
    monkeypatch.setattr(shortcuts, "view_change", lambda cam: "not moved")
    text = shortcuts.report_text(*shortcuts.check_cameras(MadeUpModel(), [camera("p0", levels=[1, 1, 1])]), "x")
    assert "| p0 | NY | 0.0 ft | not tidal | not moved | no score | no score |" in text


@pytest.mark.parametrize("check, line", [
    (None, "not checked yet."),
    (dict(right=93, shown=100, threshold=0.0), "93 of 100 right, which passes."),
    (dict(right=89, shown=100, threshold=0.0), "89 of 100 right, which fails (it takes 90)."),
    (dict(right=93, shown=100, threshold=0.02), "not checked yet (the last check was at threshold 0.02)."),
    (dict(right=40, shown=40, threshold=0.0),
     "40 of 40 right. Only 40 photos were shown, not 100, so this is a weak check."),
])
def test_the_report_says_how_the_check_by_eye_went(checked, check, line):
    assert f"Snow flag checked by eye: {line}" in shortcuts.report_text(*checked, "x", check)


def test_the_footer_says_that_not_moved_can_hide_a_move(checked):
    text = shortcuts.report_text(*checked, "x")
    assert '"not moved" can also hide a move when some months couldn\'t be compared' in " ".join(text.split())
