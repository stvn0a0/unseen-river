"""Saving, guarding and covering photos, and the scripts that do it. All on made-up data."""

import errno
import importlib.util
import io
import json
import threading
import time
import urllib.error
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from unseen_river import captions, lock, store
from unseen_river.usgs import Client

GRAY = (128, 128, 128)


def script(file: str):
    path = Path(__file__).parents[1] / "scripts" / file
    spec = importlib.util.spec_from_file_location(path.stem.lstrip("0123456789_"), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


photos = script("04_photos.py")
sheet = script("caption_sheet.py")


def jpeg(pixels) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(np.asarray(pixels, dtype=np.uint8)).save(buffer, "JPEG", quality=95)
    return buffer.getvalue()


def scene(low=20, high=230) -> np.ndarray:
    """A sloping brightness with noise, like a picture of something."""
    slope = np.linspace(low, high, 320)[None, :, None] * np.ones((180, 1, 3))
    noise = np.random.default_rng(0).normal(0, 2, slope.shape)
    return np.clip(slope + noise, 0, 255)


PHOTO = jpeg(scene())
BLANK = jpeg(np.full((180, 320, 3), 90))


# Saving

def test_a_whole_photo_is_saved_and_half_of_one_is_not(tmp_path):
    path = tmp_path / "cam" / "a.jpg"
    assert store.save_photo(path, PHOTO[:len(PHOTO) // 2]) is False
    assert not path.exists() and list(path.parent.iterdir()) == []
    assert store.save_photo(path, PHOTO) is True
    assert path.read_bytes() == PHOTO
    assert [p.name for p in path.parent.iterdir()] == ["a.jpg"]


def test_a_leftover_part_file_is_replaced(tmp_path):
    path = tmp_path / "a.jpg"
    (tmp_path / "a.jpg.part").write_bytes(PHOTO[:100])
    assert store.save_photo(path, PHOTO) is True
    assert path.read_bytes() == PHOTO
    assert [p.name for p in tmp_path.iterdir()] == ["a.jpg"]


def test_a_reply_that_is_no_photo_is_not_saved(tmp_path):
    assert store.save_photo(tmp_path / "a.jpg", b"<html>Not here</html>") is False
    assert store.photo_problem(b"") == "broken"


def test_a_single_color_is_blank_even_with_a_little_writing(tmp_path):
    assert store.save_photo(tmp_path / "a.jpg", BLANK) is False
    assert store.photo_problem(BLANK) == "blank"
    captioned = Image.new("RGB", (720, 405))
    ImageDraw.Draw(captioned).text((10, 10), "2026-04-22 12:00", fill="white", font=ImageFont.load_default(28))
    assert store.photo_problem(jpeg(captioned)) == "blank"


def test_a_dark_photo_is_not_blank(tmp_path):
    dark = jpeg(scene(2, 45))
    assert np.asarray(Image.open(io.BytesIO(dark))).mean() < 30
    assert store.photo_problem(dark) is None
    assert store.save_photo(tmp_path / "a.jpg", dark) is True


# Covering

def test_boxes_are_painted_gray_with_a_margin():
    image = Image.new("RGB", (100, 80), (10, 200, 30))
    covered = captions.cover_text(image, [(20, 30, 40, 50)])
    pixels = np.asarray(covered)
    assert (pixels[26:54, 16:44] == GRAY).all()
    outside = np.ones((80, 100), bool)
    outside[26:54, 16:44] = False
    assert (pixels[outside] == (10, 200, 30)).all()
    assert (np.asarray(image) == (10, 200, 30)).all()


def test_boxes_past_the_edge_are_clipped():
    covered = captions.cover_text(Image.new("RGB", (50, 40)), [(-10, -10, 5, 5), (48, 38, 90, 90)])
    assert covered.size == (50, 40)
    assert covered.getpixel((0, 0)) == GRAY and covered.getpixel((8, 8)) == GRAY
    assert covered.getpixel((49, 39)) == GRAY and covered.getpixel((9, 9)) == (0, 0, 0)


def test_the_detector_finds_a_date():
    image = Image.new("RGB", (720, 405), (60, 90, 60))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(28)
    draw.text((30, 20), "2026-04-22 12:00", fill="white", font=font)
    left, top, right, bottom = draw.textbbox((30, 20), "2026-04-22 12:00", font=font)
    found = np.zeros((405, 720), bool)
    for x0, y0, x1, y1 in captions.find_text(image):
        found[y0:y1, x0:x1] = True
    assert found[top:bottom, left:right].mean() >= 0.8


def test_the_detector_finds_nothing_in_a_plain_picture():
    assert captions.find_text(Image.new("RGB", (720, 405), (60, 90, 60))) == []


def test_text_boxes_are_widened_by_their_height_on_each_side(monkeypatch):
    def look(pixels, area, scale, edge, sharpen=False):
        if not edge:
            yield captions.Piece(100, 150, 160, 170, 20, 60), True
            yield captions.Piece(5, 200, 710, 230, 30, 705), True
    monkeypatch.setattr(captions, "_look", look)
    assert captions.find_text(Image.new("RGB", (720, 405))) == [(0, 200, 720, 230), (80, 150, 180, 170)]


# The guard, downloading and covering, with one camera per group

def name(cam, day):
    return f"{cam}___2026-05-{day:02}T18-00-00Z.jpg"


@pytest.fixture
def data(tmp_path, monkeypatch):
    """Cameras tr, pr, fi and dr, each with 20 samples and 2 extremes."""
    cams = {"tr": "train", "pr": "practice", "fi": "final", "dr": "dropped"}
    split = {group: [cam] for cam, group in cams.items()}
    for cam in cams:
        store.write_json(tmp_path / "samples" / f"{cam}.json", dict(
            samples=[dict(name=name(cam, day)) for day in range(1, 21)],
            extremes=[dict(name=name(cam, day)) for day in (21, 22)]))
    store.write_json(tmp_path / "split.json", split)
    monkeypatch.setattr(store, "DATA", tmp_path)
    monkeypatch.setattr(store, "SPLIT", tmp_path / "split.json")
    monkeypatch.setattr(store, "_final_unlocked", False)
    monkeypatch.setattr(store, "ROOT", tmp_path / "project")
    for path in (store.ROOT / name for name in lock.LOCKED):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("made up\n")
    lock.write(store.ROOT)
    monkeypatch.setattr(captions, "find_text", lambda image: [(0, 0, 10, 10)])
    return tmp_path


class FakeClient:
    """Stands in for usgs.Client. `replies` maps a photo name to bytes, a status or an error."""

    def __init__(self, replies=None):
        self.replies = replies or {}
        self.asked = []

    def download(self, url):
        self.asked.append(url)
        reply = self.replies.get(url.rsplit("/", 1)[1], PHOTO)
        if isinstance(reply, int):
            raise urllib.error.HTTPError(url, reply, "no", {}, None)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def names(self):
        return sorted(url.rsplit("/", 1)[1] for url in self.asked)


def bad_photos(data):
    return store.read_json(data / "bad_photos.json", {})


def test_each_group_gets_its_own_photos_from_the_public_storage(data):
    client = FakeClient()
    assert photos.download(client) == 0
    assert client.names() == sorted(
        [name("tr", day) for day in range(1, 23)]
        + [name(cam, day) for cam in ("pr", "fi") for day in range(1, 21)])
    assert f"https://usgs-nims-images.s3.amazonaws.com/720/fi/{name('fi', 1)}" in client.asked
    assert (data / "photos" / "original" / "fi" / name("fi", 1)).read_bytes() == PHOTO
    assert not (data / "photos" / "masked").exists()
    assert bad_photos(data) == {}

    again = FakeClient()
    assert photos.download(again) == 0
    assert again.asked == []


def test_bad_photos_are_recorded_and_network_failures_retried(data, capsys):
    client = FakeClient({
        name("tr", 1): 404, name("tr", 2): 403, name("tr", 3): BLANK, name("pr", 1): PHOTO[:500],
        name("pr", 2): OSError("network down"), name("fi", 1): 400})
    assert photos.download(client) == 2
    assert bad_photos(data) == {
        "tr": {name("tr", 1): "missing (404)", name("tr", 2): "missing (403)", name("tr", 3): "blank"},
        "pr": {name("pr", 1): "broken"}}
    out = capsys.readouterr().out
    assert "more than 10% bad: tr (3 of 22)" in out
    assert "more than 10% bad: pr" not in out

    again = FakeClient()
    assert photos.download(again) == 0
    assert again.names() == [name("fi", 1), name("pr", 2)]


def test_a_run_stops_after_many_failures_in_a_row(data, monkeypatch, capsys):
    monkeypatch.setattr(photos, "GIVE_UP_AFTER", 3)
    monkeypatch.setattr(photos, "BATCH", 5)  # or all 62 can be fetched before it stops
    every = {name(cam, day): OSError("network down") for cam in ("tr", "pr", "fi") for day in range(1, 23)}
    client = FakeClient(every)
    assert photos.download(client) == 3
    assert len(client.asked) < 62
    assert "Stopping after 3 failures in a row." in capsys.readouterr().out


def test_refusals_in_a_row_stop_the_run_and_are_not_recorded(data, monkeypatch, capsys):
    monkeypatch.setattr(photos, "GIVE_UP_AFTER", 3)
    monkeypatch.setattr(photos, "BATCH", 5)  # or all 62 can be fetched before it stops
    every = {name(cam, day): 403 for cam in ("tr", "pr", "fi") for day in range(1, 23)}
    client = FakeClient(every)
    assert photos.download(client) == 3
    assert len(client.asked) < 62
    assert bad_photos(data) == {}
    assert "Stopping after 3 refusals (401 or 403) in a row" in capsys.readouterr().out


class NothingTwice(FakeClient):
    """Refuses a photo asked for a second time, as if we had just been blocked."""

    def download(self, url):
        again = url in self.asked
        data = super().download(url)
        if again:
            raise urllib.error.HTTPError(url, 403, "no", {}, None)
        return data


def test_a_photo_that_gets_through_or_is_missing_starts_the_refusals_again(data, monkeypatch):
    monkeypatch.setattr(photos, "GIVE_UP_AFTER", 3)
    monkeypatch.setattr(photos, "as_completed", list)  # results in the order asked
    refused = {name("tr", day): 403 for day in (1, 2, 4, 5, 7, 10)}
    client = NothingTwice(refused | {
        name("tr", 6): 404, name("tr", 8): OSError("network down"), name("tr", 9): 401})
    # tr 7, 9 and 10 are three refusals: a network failure in between changes nothing.
    assert photos.download(client) == 4
    assert bad_photos(data) == {"tr": {
        **{name("tr", day): "missing (403)" for day in (1, 2, 4, 5)}, name("tr", 6): "missing (404)"}}


def test_a_camera_refusing_all_its_photos_does_not_stop_the_run(data, monkeypatch, capsys):
    monkeypatch.setattr(photos, "GIVE_UP_AFTER", 3)
    monkeypatch.setattr(photos, "as_completed", list)
    client = FakeClient({name("pr", day): 403 for day in range(1, 21)})
    assert photos.download(client) == 0
    assert bad_photos(data) == {"pr": {name("pr", day): "missing (403)" for day in range(1, 21)}}
    assert name("fi", 20) in client.names()
    assert "Stopping" not in capsys.readouterr().out


def test_a_401_is_held_and_recorded_like_a_403(data):
    assert photos.download(FakeClient({name("fi", 20): 401})) == 0
    assert bad_photos(data) == {"fi": {name("fi", 20): "missing (401)"}}


def test_a_few_refusals_at_the_end_of_a_run_are_recorded(data):
    assert photos.download(FakeClient({name("fi", 20): 403})) == 0
    assert bad_photos(data) == {"fi": {name("fi", 20): "missing (403)"}}


def test_a_check_that_is_refused_stops_the_run_and_records_nothing(data, monkeypatch, capsys):
    monkeypatch.setattr(photos, "GIVE_UP_AFTER", 3)
    monkeypatch.setattr(photos, "BATCH", 8)
    monkeypatch.setattr(photos, "as_completed", list)
    client = NothingTwice({name("tr", day): 403 for day in range(3, 23)})
    assert photos.download(client) == 3
    assert bad_photos(data) == {}
    assert client.asked.count(photos.photo_url("tr", name("tr", 1))) == 2  # the check
    assert "Stopping after 3 refusals" in capsys.readouterr().out


def test_the_run_stops_when_refusals_keep_coming_though_checks_pass(data, monkeypatch, capsys):
    monkeypatch.setattr(photos, "GIVE_UP_AFTER", 2)
    monkeypatch.setattr(photos, "MAX_CHECKS", 3)
    monkeypatch.setattr(photos, "BATCH", 10)
    monkeypatch.setattr(photos, "as_completed", list)
    client = FakeClient({name("tr", day): 403 for day in range(2, 23)})
    assert photos.download(client) == 2
    assert bad_photos(data) == {"tr": {name("tr", day): "missing (403)" for day in range(2, 8)}}
    assert client.asked.count(photos.photo_url("tr", name("tr", 1))) == 4  # itself and 3 checks
    assert name("pr", 1) not in client.names()
    assert "may be partly blocking us" in capsys.readouterr().out


def test_never_more_than_4_requests_at_once_even_during_a_check(data, monkeypatch):
    monkeypatch.setattr(photos, "GIVE_UP_AFTER", 1)  # a check after every refusal
    monkeypatch.setattr(photos, "MAX_CHECKS", 1000)
    store.save_photo(store.photo_path("tr", name("tr", 1), masked=False), PHOTO)
    lock, now, peak, asked = threading.Lock(), [0], [0], []

    def get(url):
        with lock:
            asked.append(url)
            now[0] += 1
            peak[0] = max(peak[0], now[0])
        refused = url.endswith(("2T18-00-00Z.jpg", "7T18-00-00Z.jpg"))
        time.sleep(0.002 if refused else 0.02)
        with lock:
            now[0] -= 1
        if refused:
            raise urllib.error.HTTPError(url, 403, "no", {}, None)
        return PHOTO

    client, stop = photos.stoppable_client(get)
    assert photos.download(client, stop) == 0
    assert asked.count(photos.photo_url("tr", name("tr", 1))) > 5  # checks happened
    assert peak[0] == photos.WORKERS == 4


def test_a_request_waiting_to_try_again_holds_no_slot():
    waiting = threading.Semaphore(0)

    def get(url):
        if url == "up":
            return PHOTO
        waiting.release()
        raise OSError("network down")

    client, stop = photos.stoppable_client(get)

    def down():
        with pytest.raises(photos.Stopped):
            client.download("down")

    threads = [threading.Thread(target=down) for _ in range(photos.WORKERS)]
    for thread in threads:
        thread.start()
    for _ in threads:
        assert waiting.acquire(timeout=5)
    started = time.monotonic()
    assert client.download("up") == PHOTO
    assert time.monotonic() - started < 1  # their first wait is 3 seconds
    stop.set()
    for thread in threads:
        thread.join()


def test_final_photos_can_be_neither_opened_nor_covered(data):
    photos.download(FakeClient())
    for locked in (lambda: store.open_photo("fi", name("fi", 1)),
                   lambda: captions.cover_photo("fi", name("fi", 1)),
                   lambda: store.open_photo("fi", name("fi", 1), masked=True)):
        with pytest.raises(store.FinalTestLocked):
            locked()
    assert not (data / "photos" / "masked").exists()
    assert store.open_photo("pr", name("pr", 1)).size == (320, 180)
    store.unlock_final()
    captions.cover_photo("fi", name("fi", 1))
    assert store.open_photo("fi", name("fi", 1), masked=True).size == (320, 180)


def test_a_camera_in_no_group_cannot_be_opened(data):
    with pytest.raises(ValueError, match="no group"):
        store.open_photo("zz", name("zz", 1))


def test_text_is_covered_on_training_and_practice_photos(data):
    photos.download(FakeClient({name("tr", 1): 404}))
    assert photos.cover() == 0
    masked = data / "photos" / "masked"
    assert sorted(p.name for p in masked.iterdir()) == [captions.VERSION_FILE, "pr", "tr"]
    assert len(list((masked / "tr").iterdir())) == 21
    assert store.open_photo("tr", name("tr", 2), masked=True).getpixel((5, 5)) == pytest.approx(GRAY, abs=2)


@pytest.mark.parametrize("name", ["rules/LOCK.txt", "rules/split.json"])
def test_nothing_is_covered_before_the_rules_are_locked(data, name):
    photos.download(FakeClient())
    (store.ROOT / name).unlink()
    with pytest.raises(SystemExit, match=f"{name} is missing"):
        photos.cover()
    assert not (data / "photos" / "masked").exists()


def test_copies_of_another_version_stop_the_step_with_a_message(data):
    photos.download(FakeClient())
    photos.cover()
    (data / "photos" / "masked" / captions.VERSION_FILE).write_text("1\n")
    with pytest.raises(SystemExit, match="Nothing covered: .*version '1'"):
        photos.cover()


def test_covering_reports_photos_not_downloaded(data, capsys):
    assert photos.cover() == 42
    assert "not downloaded yet: 42" in capsys.readouterr().out


def test_the_sheet_shows_covered_training_photos(data):
    photos.download(FakeClient({name("tr", 1): 404}))
    picked = sheet.pick(100)
    assert picked == sheet.pick(100)
    assert sorted(picked) == [("tr", name("tr", day)) for day in range(2, 23)]
    assert len(sheet.pick(5)) == 5

    [first, second] = sheet.draw(picked)
    assert first == data / "sheets" / "captions_2026_1.jpg" and second.name == "captions_2026_2.jpg"
    with Image.open(first) as page:
        assert page.width == 4 * 720
        assert page.convert("RGB").getpixel((5, 5)) == pytest.approx(GRAY, abs=3)
    assert not (data / "photos" / "masked").exists()


def test_the_sheet_has_enlarged_strips_with_the_same_numbers(data):
    photos.download(FakeClient())
    pages = sheet.draw_strips(sheet.pick(10), 7)
    assert [page.name for page in pages] == ["strips_7_1.jpg", "strips_7_2.jpg"]
    with Image.open(pages[0]) as page:
        assert page.width == 2 * 720 and page.convert("RGB").getpixel((5, 5)) == pytest.approx(GRAY, abs=3)


def test_another_seed_takes_other_photos_and_can_leave_out_the_cameras_tuned_on(data, monkeypatch):
    photos.download(FakeClient())
    assert sheet.pick(5, 2028) == sheet.pick(5, 2028) != sheet.pick(5)
    assert sheet.pick(5, 2028, new_cameras=True) == []  # tr is the only camera, and in the tuning draws
    monkeypatch.setattr(sheet, "TUNED_ON", ())
    assert len(sheet.pick(5, 2028, new_cameras=True)) == 5


def test_an_error_leaves_the_queued_downloads_unrun(data):
    stop = threading.Event()

    class Failing(FakeClient):
        def download(self, url):
            self.asked.append(url)
            if url.endswith(name("tr", 1)):
                raise RuntimeError("a bug")
            stop.wait(5)  # like a client sitting out trouble
            return PHOTO

    client = Failing()
    with pytest.raises(RuntimeError):
        photos.download(client, stop)
    assert stop.is_set()
    assert len(client.asked) <= photos.WORKERS + 1


def test_downloads_are_queued_a_batch_at_a_time(data, monkeypatch):
    monkeypatch.setattr(photos, "BATCH", 4)
    client = FakeClient({name("tr", 1): RuntimeError("a bug")})
    with pytest.raises(RuntimeError):
        photos.download(client)
    assert len(client.asked) <= 4


def test_a_stopped_run_does_not_sit_out_network_trouble():
    client, stop = photos.stoppable_client()

    def down(url):
        raise OSError("network down")

    client._get = down
    stop.set()
    with pytest.raises(photos.Stopped):
        client.download("https://usgs-nims-images.s3.amazonaws.com/720/a/b")


def test_a_full_disk_stops_the_run_as_a_disk_error(data, monkeypatch, capsys):
    def full(path, content):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(store, "save_photo", full)
    monkeypatch.setattr(photos, "BATCH", 4)
    client = FakeClient()
    assert photos.download(client) > 0
    assert len(client.asked) <= 4 and bad_photos(data) == {}
    out = capsys.readouterr().out
    assert "Stopping: couldn't save to disk" in out and "No space left" in out
    assert "left for the next run" not in out


def test_refusals_left_at_the_end_need_a_saved_photo_to_still_work(data, monkeypatch, capsys):
    monkeypatch.setattr(photos, "as_completed", list)
    client = NothingTwice({name("fi", 20): 403})
    assert photos.download(client) == 1
    assert bad_photos(data) == {}
    assert "1 refused photos not recorded as bad" in capsys.readouterr().out
    assert len(client.asked) == 63 and client.asked[-1] in client.asked[:-1]


def test_refusals_with_no_saved_photo_to_ask_for_are_not_recorded(data, monkeypatch):
    monkeypatch.setattr(photos, "GIVE_UP_AFTER", 100)
    every = {name(cam, day): 403 for cam in ("tr", "pr", "fi") for day in range(1, 23)}
    client = FakeClient(every)
    assert photos.download(client) == 62
    assert bad_photos(data) == {} and len(client.asked) == 62


def test_the_summary_counts_bad_photos_by_reason(data, capsys):
    photos.download(FakeClient({name("tr", 1): BLANK, name("tr", 2): BLANK, name("pr", 1): 404}))
    out = capsys.readouterr().out.splitlines()
    assert "bad photos: 3 of 62" in out
    assert "bad photos, blank: 2" in out and "bad photos, missing (404): 1" in out


def test_an_unreadable_saved_photo_is_recorded_and_covering_goes_on(data):
    photos.download(FakeClient())
    broken = store.photo_path("tr", name("tr", 1), masked=False)
    broken.write_bytes(PHOTO[:100])
    assert photos.cover() == 0
    assert bad_photos(data) == {"tr": {name("tr", 1): "broken"}}
    assert len(list((data / "photos" / "masked" / "tr").iterdir())) == 21
    assert ("tr", name("tr", 1)) not in sheet.pick(100)


def test_covering_stops_if_the_copy_cannot_be_written(data, monkeypatch):
    photos.download(FakeClient())

    real = store.write_atomically

    def full(path, write):
        if path.suffix == ".jpg":
            raise OSError(errno.ENOSPC, "No space left on device")
        real(path, write)

    monkeypatch.setattr(store, "write_atomically", full)
    with pytest.raises(OSError, match="No space"):
        photos.cover()
    assert bad_photos(data) == {}
