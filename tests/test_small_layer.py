"""The small trained layer, on made-up features and photos. No model is loaded."""

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
import transformers
from PIL import Image

from unseen_river import baselines, captions, small_layer, store
from unseen_river.score import rank_agreement

SETTINGS = dict(backbone="siglip2", size=224, penalty=1.0)


def camera(cam_id, levels):
    levels = np.asarray(levels, dtype=float)
    return store.CameraRecord(
        cam_id=cam_id, site=f"s-{cam_id}", huc4="0101", lat=40.0, lon=-90.0, state="NY", tidal=False,
        times=np.datetime64("2026-01-01T18:00:00") + np.arange(len(levels)) * np.timedelta64(1, "D"),
        names=[f"{cam_id}-{n}.jpg" for n in range(len(levels))], levels=levels, extra=[])


@pytest.fixture
def made_up(monkeypatch):
    """Cameras whose features carry the level in one direction, all others being noise.

    camera(cam_id, photos) makes one; shift[cam_id] is added to all its features.
    """
    rng = np.random.default_rng(0)
    rows, shift = {}, {}

    def make(cam_id, photos=60):
        levels = rng.uniform(0, 10, photos)
        cam = camera(cam_id, levels)
        for name, level in zip(cam.names, levels):
            row = rng.normal(0, 0.3, 8)
            row[3] = level + rng.normal(0, 0.1)
            rows[name] = row
        return cam

    def features(cam_id, names, backbone, size, device, masked=True):
        return np.array([rows[name] for name in names]) + shift.get(cam_id, 0)

    monkeypatch.setattr(small_layer, "features", features)
    return SimpleNamespace(camera=make, shift=shift)


def fitted(made_up):
    method = small_layer.SmallLayer(**SETTINGS)
    method.fit([made_up.camera(f"r{n}") for n in range(4)])
    return method


def test_the_layer_reads_an_unseen_camera(made_up):
    method = fitted(made_up)
    new = made_up.camera("new")
    assert rank_agreement(method.predict(new), new.levels) > 0.9


def test_adding_a_constant_to_a_cameras_features_changes_nothing(made_up):
    method = fitted(made_up)
    new = made_up.camera("new")
    before = method.predict(new)
    made_up.shift["new"] = np.arange(8) * 100.0
    assert np.allclose(method.predict(new), before)


def test_own_camera_reference_never_scores_a_photo_it_was_fitted_on(made_up, monkeypatch):
    used = []
    fit = small_layer.SmallLayer.fit
    monkeypatch.setattr(small_layer.SmallLayer, "fit",
                        lambda self, train: (used.append(train), fit(self, train)))
    cam = made_up.camera("a", photos=50)
    pred = small_layer.own_camera_reference(cam, 20, **SETTINGS)

    [[labeled]] = used
    assert len(labeled.names) == 20 and labeled.extra == []
    assert {name for name, p in zip(cam.names, pred) if np.isnan(p)} == set(labeled.names)
    held_out = np.isfinite(pred)
    assert rank_agreement(pred[held_out], cam.levels[held_out]) > 0.8
    assert set(labeled.names) != set(cam.names[:20])  # chosen at random
    np.testing.assert_array_equal(small_layer.own_camera_reference(cam, 20, **SETTINGS), pred)


def test_own_camera_reference_never_looks_at_the_other_photos_levels(made_up):
    cam = made_up.camera("a", photos=50)
    before = small_layer.own_camera_reference(cam, 20, **SETTINGS)
    cam.levels = np.where(np.isnan(before), cam.levels, -5 * cam.levels)
    np.testing.assert_array_equal(small_layer.own_camera_reference(cam, 20, **SETTINGS), before)


@pytest.mark.parametrize("levels", [np.arange(33), np.full(60, 2.0)], ids=["too few", "all equal"])
def test_own_camera_reference_gives_no_score_when_it_cannot_learn(made_up, levels):
    cam = made_up.camera("a", photos=len(levels))
    cam.levels = levels.astype(float)
    pred = small_layer.own_camera_reference(cam, **SETTINGS)
    assert len(pred) == len(levels) and np.isnan(pred).all()


def test_own_camera_reference_needs_two_labeled_photos(made_up):
    with pytest.raises(ValueError, match="n_labeled"):
        small_layer.own_camera_reference(made_up.camera("a"), 1, **SETTINGS)


@pytest.mark.parametrize("method", [small_layer.SmallLayer(**SETTINGS), baselines.Season()])
def test_a_camera_with_no_photos_is_named(made_up, method):
    with pytest.raises(ValueError, match="camera empty has no photos"):
        method.fit([made_up.camera("empty", photos=0)])
    method.fit([made_up.camera("a")])
    with pytest.raises(ValueError, match="camera empty has no photos"):
        method.predict(made_up.camera("empty", photos=0))


@pytest.fixture
def photos(tmp_path, monkeypatch):
    """Saved masked photos, and a stand-in for the model that records what it is given."""
    monkeypatch.setattr(store, "DATA", tmp_path)
    monkeypatch.setattr(store, "SPLIT", tmp_path / "split.json")
    monkeypatch.setattr(store, "_final_unlocked", False)
    store.write_json(tmp_path / "split.json", dict(train=["tr"], practice=[], final=["fi"], dropped=[]))
    for cam_id in ("tr", "fi"):
        for number in range(3):
            path = store.photo_path(cam_id, f"{number}.jpg", masked=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (32, 18), (number * 100,) * 3).save(path, "JPEG")
    calls = []

    def embed(backbone, size, images, device):
        calls.append((backbone, size, len(images)))
        return np.array([[np.asarray(image).mean(), size] for image in images], dtype=np.float32)

    monkeypatch.setattr(small_layer, "_embed", embed)
    return calls


def test_features_are_computed_once_and_come_in_the_order_asked(photos):
    first = small_layer.features("tr", ["2.jpg", "0.jpg"], "siglip2", 224)
    assert first.shape == (2, 2) and first[0, 0] > first[1, 0]
    again = small_layer.features("tr", ["0.jpg", "2.jpg"], "siglip2", 224)
    np.testing.assert_array_equal(again, first[::-1])
    assert photos == [("siglip2", 224, 2)]
    more = small_layer.features("tr", ["0.jpg", "1.jpg", "2.jpg"], "siglip2", 224)
    assert photos[1:] == [("siglip2", 224, 1)]
    np.testing.assert_array_equal(more[[2, 0]], first)


def test_the_next_photos_are_opened_while_the_model_works(photos, monkeypatch):
    names = ["0.jpg", "1.jpg", "2.jpg"]
    at_once = small_layer.features("tr", names, "siglip2", 224)
    opened, open_photo, embed = {name: threading.Event() for name in names}, store.open_photo, small_layer._embed

    def opening(cam_id, name, masked):
        image = open_photo(cam_id, name, masked)
        opened[name].set()
        return image

    def looking(backbone, size, images, device):
        row = embed(backbone, size, images, device)
        for name in names[len(photos) - 1:len(photos)]:  # the next one; none after the last
            assert opened[name].wait(10)
        return row

    monkeypatch.setattr(small_layer, "BATCH", 1)
    monkeypatch.setattr(store, "open_photo", opening)
    monkeypatch.setattr(small_layer, "_embed", looking)
    one_by_one = small_layer.features("tr", names, "siglip2", 448)
    assert photos == [("siglip2", 224, 3)] + [("siglip2", 448, 1)] * 3
    np.testing.assert_array_equal(one_by_one[:, 0], at_once[:, 0])  # each row is its own photo's


def test_features_are_kept_apart_by_model_revision_size_and_cover_version(photos, monkeypatch, tmp_path):
    def ask(backbone="siglip2", size=224):
        small_layer.features("tr", ["0.jpg"], backbone, size)
        return len(photos)

    assert ask() == 1
    assert ask(size=448) == 2
    assert ask(backbone="dinov2") == 3
    monkeypatch.setitem(small_layer.BACKBONES, "siglip2", ("google/siglip2-base-patch16-224", "newer"))
    assert ask() == 4
    monkeypatch.setattr(captions, "COVER_VERSION", captions.COVER_VERSION + 1)
    assert ask() == 5
    assert ask() == 5
    assert {path.suffix for path in (tmp_path / "cache").rglob("*") if path.is_file()} == {".npz"}


def test_features_are_kept_apart_by_precision_and_how_they_are_made(photos, monkeypatch):
    def ask(**where):
        small_layer.features("tr", ["0.jpg"], "siglip2", 224, **where)
        return len(photos)

    assert ask() == 1
    assert ask(device="cpu") == 2  # float32 rows are never mixed with half precision ones
    assert ask(device="cpu") == 2 and ask() == 2
    monkeypatch.setattr(small_layer, "FEATURES_VERSION", small_layer.FEATURES_VERSION + 1)
    assert ask() == 3


@pytest.mark.parametrize("backbone", list(small_layer.BACKBONES))
@pytest.mark.parametrize("device, dtype", [("cuda", torch.float16), ("cpu", torch.float32)])
def test_the_model_is_loaded_pinned_from_safetensors_without_a_token(monkeypatch, backbone, device, dtype):
    processor, model = MagicMock(), MagicMock()
    monkeypatch.setattr(transformers.AutoImageProcessor, "from_pretrained", processor)
    monkeypatch.setattr(transformers.AutoModel, "from_pretrained", model)
    monkeypatch.setattr(small_layer, "check_card", lambda: None)
    small_layer._load.__wrapped__(backbone, device)
    repo, revision = small_layer.BACKBONES[backbone]
    processor.assert_called_once_with(repo, revision=revision, token=False)
    model.assert_called_once_with(
        repo, revision=revision, token=False, use_safetensors=True, dtype=dtype)


def test_without_the_graphics_card_nothing_falls_back_to_the_processor(photos, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="no graphics card"):
        small_layer._load.__wrapped__("siglip2", "cuda")
    with pytest.raises(ValueError, match="device"):
        small_layer.features("tr", ["0.jpg"], "siglip2", 224, device="auto")


def test_cached_final_test_features_stay_locked(photos, monkeypatch):
    monkeypatch.setattr(store, "_final_unlocked", True)
    small_layer.features("fi", ["0.jpg"], "siglip2", 224)
    monkeypatch.setattr(store, "_final_unlocked", False)
    with pytest.raises(store.FinalTestLocked):
        small_layer.features("fi", ["0.jpg"], "siglip2", 224)


@pytest.mark.parametrize("cam_id, names, backbone, size, message", [
    ("tr", [], "siglip2", 224, "camera tr has no photos"),
    ("tr", ["0.jpg"], "clip", 224, "backbone"),
    ("tr", ["0.jpg"], "siglip2", 320, "size"),
])
def test_features_refuses_what_it_cannot_do(photos, cam_id, names, backbone, size, message):
    with pytest.raises(ValueError, match=message):
        small_layer.features(cam_id, names, backbone, size)


def test_photos_are_resized_whole_to_a_square_and_normalized():
    image = Image.new("RGB", (40, 20), (255, 0, 0))
    image.paste((0, 0, 255), (0, 0, 40, 2))  # a top strip that must not be cut off
    pixels = small_layer.photo_pixels([image], 20, mean=[0.5, 0.5, 0.5], std=[0.5, 0.25, 0.5])
    assert pixels.shape == (1, 3, 20, 20) and pixels.dtype == np.float32
    assert pixels[0, :, 10, 10].tolist() == [1.0, -2.0, -1.0]
    assert pixels[0, 2, 0, 10] > 0.5


def test_photos_prepared_together_are_the_same_as_one_by_one():
    random = np.random.default_rng(0)
    images = [Image.fromarray(random.integers(0, 256, (20 + 9 * n, 50, 3), dtype=np.uint8)) for n in range(6)]
    how = dict(size=28, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    together = small_layer.photo_pixels(images, **how)
    np.testing.assert_array_equal(together, np.stack([small_layer.photo_pixels([image], **how)[0] for image in images]))
    # In memory the three colors of a pixel stay side by side, as in a photo.
    assert together.dtype == np.float32 and together.transpose(0, 2, 3, 1).flags.c_contiguous


@pytest.mark.parametrize("backbone, patch_mean", [("siglip2", [0.6, 0.8]), ("dinov2", [0.0, 1.0])])
def test_pooled_and_mean_patch_features_are_each_scaled_to_length_1(backbone, patch_mean):
    # The first token is DINOv2's class token; SigLIP2 has none, so it is a patch like any other.
    output = SimpleNamespace(pooler_output=torch.tensor([[3.0, 4.0]]),
                             last_hidden_state=torch.tensor([[[6.0, 0.0], [0.0, 8.0]]]))
    model = lambda pixel_values, **options: output
    joined = small_layer.photo_features(backbone, model, torch.zeros(1, 3, 2, 2))
    assert joined[0].tolist() == pytest.approx([0.6, 0.8, *patch_mean])


def test_originals_are_read_and_cached_apart_from_masked_photos(photos, tmp_path):
    for number in range(3):
        path = store.photo_path("tr", f"{number}.jpg", masked=False)
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (32, 18), (250 - number * 100,) * 3).save(path, "JPEG")
    masked = small_layer.features("tr", ["0.jpg", "2.jpg"], "siglip2", 224)
    [before] = (tmp_path / "cache").rglob("tr.npz")
    original = small_layer.features("tr", ["0.jpg", "2.jpg"], "siglip2", 224, masked=False)
    assert masked[0, 0] < masked[1, 0] and original[0, 0] > original[1, 0]
    np.testing.assert_array_equal(small_layer.features("tr", ["0.jpg", "2.jpg"], "siglip2", 224), masked)
    np.testing.assert_array_equal(
        small_layer.features("tr", ["0.jpg", "2.jpg"], "siglip2", 224, masked=False), original)
    assert len(photos) == 2
    # Masked rows stay where they were before originals could be asked for.
    assert before.parent.relative_to(tmp_path).parts[-4:] == (
        f"features-{small_layer.FEATURES_VERSION}", f"cover-{captions.COVER_VERSION}", "224", "float16")
    assert len(list((tmp_path / "cache").rglob("tr.npz"))) == 2


def test_cached_features_of_originals_stay_locked_for_the_final_test(photos, monkeypatch):
    path = store.photo_path("fi", "0.jpg", masked=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 18)).save(path, "JPEG")
    monkeypatch.setattr(store, "_final_unlocked", True)
    small_layer.features("fi", ["0.jpg"], "siglip2", 224, masked=False)
    monkeypatch.setattr(store, "_final_unlocked", False)
    with pytest.raises(store.FinalTestLocked):
        small_layer.features("fi", ["0.jpg"], "siglip2", 224, masked=False)


def test_originals_are_scored_by_the_layer_fitted_on_masked_photos(made_up, monkeypatch):
    stub, asked = small_layer.features, []

    def features(cam_id, names, backbone, size, device, masked=True):
        asked.append(masked)
        rows = stub(cam_id, names, backbone, size, device)
        return rows if masked else -rows

    monkeypatch.setattr(small_layer, "features", features)
    method = fitted(made_up)
    cam = made_up.camera("new")
    coefficients = method._coefficients.copy()
    np.testing.assert_allclose(method.predict(cam, masked=False), -method.predict(cam))
    assert asked == [True] * 4 + [False, True]
    np.testing.assert_array_equal(method._coefficients, coefficients)
