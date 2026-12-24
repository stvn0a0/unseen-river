"""Finding small and faint captions, and covering several photos at once. All on made-up pictures."""

import hashlib
import subprocess
import sys
import threading

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from unseen_river import captions, store

LINES = ("USGS 01234567 Made Up River at Nowhere", "2026-04-22 12:00:03  41 F  12.9 V")


def leaves(seed: int, contrast: int = 100) -> Image.Image:
    """Something as busy as leaves and branches, with no writing in it."""
    noise = np.random.default_rng(seed)
    layers = [cv2.GaussianBlur(noise.normal(size=(405, 720)).astype(np.float32), (0, 0), size) for size in (1.2, 3, 9)]
    busy = sum(layer / layer.std() for layer in layers)
    shades = np.array([0.8, 1, 0.6]) * contrast / 2 * (busy / busy.std())[:, :, None]
    return Image.fromarray(np.clip(shades + (90, 110, 70), 0, 255).astype(np.uint8))


def write(image: Image.Image, size: int, shade: int, top: int = 2) -> list[tuple[int, ...]]:
    """Put LINES at the left and return the place of each."""
    draw, font, places = ImageDraw.Draw(image), ImageFont.load_default(size), []
    for number, line in enumerate(LINES):
        at = (4, top + number * (size + 3))
        draw.text(at, line, fill=(shade,) * 3, font=font)
        places.append(tuple(int(value) for value in draw.textbbox(at, line, font=font)))
    return places


def covered_part(image: Image.Image) -> np.ndarray:
    part = np.zeros((image.height, image.width), bool)
    for left, top, right, bottom in captions.find_text(image):
        part[top:bottom, left:right] = True
    return part


@pytest.mark.parametrize("seed, size, shade, top", [
    (1, 8, 190, 2), (2, 8, 190, 2), (2, 8, 235, 2), (2, 9, 190, 2), (2, 9, 190, 378)],
    ids=["small and faint", "small and faint, other leaves", "small and thin", "faint", "at the bottom"])
def test_a_small_or_faint_caption_over_leaves_is_covered(seed, size, shade, top):
    image = leaves(seed)
    places = write(image, size, shade, top)
    part = covered_part(image)
    for left, top, right, bottom in places:
        assert part[top:bottom, left:right].mean() > 0.98
    assert part.mean() < 0.05


@pytest.mark.parametrize("seed", range(1, 6))
def test_leaves_without_writing_are_left_alone(seed):
    assert covered_part(leaves(seed, contrast=70)).mean() < 0.005


@pytest.mark.parametrize("size", [(8, 6), (1440, 8), (31, 400), (40, 40), (33, 900)])
def test_odd_sizes_can_be_looked_at(size):
    noise = np.random.default_rng(1).integers(0, 256, (size[1], size[0], 3), np.uint8)
    for left, top, right, bottom in captions.find_text(Image.fromarray(noise)):
        assert 0 <= left < right <= size[0] and 0 <= top < bottom <= size[1]


def test_another_process_finds_the_same_boxes(tmp_path):
    image = leaves(1)
    write(image, 8, 190)
    image.save(tmp_path / "leaves.png")
    code = ("import sys; from PIL import Image; from unseen_river import captions; "
            "print(captions.find_text(Image.open(sys.argv[1])))")
    found = subprocess.run([sys.executable, "-c", code, tmp_path / "leaves.png"],
                           capture_output=True, text=True, check=True).stdout.strip()
    assert found == str(captions.find_text(image)) != "[]"


# Covering several photos at once

@pytest.fixture
def cams(tmp_path, monkeypatch):
    """Two training cameras with 8 saved photos each, and data/ in tmp_path."""
    cams = {cam: [f"{cam}-{number}.jpg" for number in range(8)] for cam in ("a", "b")}
    store.write_json(tmp_path / "split.json", {"train": list(cams), "practice": [], "final": [], "dropped": []})
    monkeypatch.setattr(store, "DATA", tmp_path)
    monkeypatch.setattr(store, "SPLIT", tmp_path / "split.json")
    for number, (cam, name) in enumerate((cam, name) for cam, names in cams.items() for name in names):
        image = leaves(number)
        write(image, 9, 190)
        path = store.photo_path(cam, name, masked=False)
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path, "JPEG", quality=95)
    return cams


def run(cams, folder, workers, monkeypatch, **options):
    with monkeypatch.context() as patched, store.derived_in(folder):
        patched.setattr(captions, "WORKERS", workers)
        return captions.cover_cameras(cams, lambda line: None, **options)


def copies(folder) -> dict[str, str]:
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in folder.rglob("*") if path.is_file()}


def test_the_copies_are_the_same_bytes_whatever_the_order_and_the_number_at_once(cams, tmp_path, monkeypatch):
    assert run(cams, tmp_path / "one", 1, monkeypatch) == (16, 0)
    run(cams, tmp_path / "again", 1, monkeypatch)
    backwards = {cam: names[::-1] for cam, names in reversed(cams.items())}
    run(backwards, tmp_path / "many", 12, monkeypatch)
    assert len(copies(tmp_path / "one")) == 16
    assert copies(tmp_path / "one") == copies(tmp_path / "again") == copies(tmp_path / "many")


def test_photos_are_covered_at_the_same_time_and_some_threads_stay_free(cams, tmp_path, monkeypatch):
    together = threading.Barrier(4, timeout=10)  # breaks unless 4 are being covered at once
    assert run(cams, tmp_path / "x", 4, monkeypatch, cover=lambda cam, name: together.wait()) == (16, 0)
    monkeypatch.setattr(captions.os, "cpu_count", lambda: 16)
    assert captions.WORKERS <= max(1, captions.os.cpu_count() - 2)


def test_a_stopped_run_leaves_whole_copies_and_the_next_one_makes_the_rest(cams, tmp_path, monkeypatch):
    run(cams, tmp_path / "whole", 4, monkeypatch)
    started = []

    def cover(cam, name):
        started.append(name)
        if name == "a-3.jpg":
            raise KeyboardInterrupt
        captions.cover_photo(cam, name)

    with pytest.raises(KeyboardInterrupt):
        run(cams, tmp_path / "stopped", 2, monkeypatch, cover=cover)
    made = copies(tmp_path / "stopped")
    assert 3 <= len(made) < 16 and len(started) < 16
    assert made.items() <= copies(tmp_path / "whole").items()
    assert run(cams, tmp_path / "stopped", 4, monkeypatch) == (16 - len(made), 0)
    assert copies(tmp_path / "stopped") == copies(tmp_path / "whole")


def test_bad_photos_are_recorded_once_in_order_by_the_caller(cams, tmp_path, monkeypatch):
    broken = [("a", "a-1.jpg"), ("a", "a-2.jpg"), ("b", "b-7.jpg")]
    for cam, name in broken:
        store.photo_path(cam, name, masked=False).write_bytes(b"broken")
    recorded, threads = [], set()

    def record(cam, name, problem):
        recorded.append((cam, name))
        threads.add(threading.current_thread())
        assert name not in store.bad_photos().get(cam, {})  # called before it is written down

    twice = {cam: names * 2 for cam, names in cams.items()}
    assert run(twice, tmp_path / "x", 8, monkeypatch, record=record) == (13, 0)
    assert recorded == broken and threads == {threading.current_thread()}
    assert store.bad_photos() == {"a": {"a-1.jpg": "broken", "a-2.jpg": "broken"}, "b": {"b-7.jpg": "broken"}}
    assert run(twice, tmp_path / "x", 8, monkeypatch, record=record) == (0, 0) and len(recorded) == 3
