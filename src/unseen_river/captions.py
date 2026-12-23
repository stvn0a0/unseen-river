"""Find the writing in a photo and paint over it.

Camera captions give the date, the station and sometimes the temperature, so
every model and method sees photos with them painted flat gray. Only the text
detector runs: what the writing says is never read.
"""

import functools
import math
from datetime import datetime

from PIL import Image

from unseen_river import store

# The detector's settings. THRESHOLD is how sure it must be that a pixel is
# text, BOX_THRESHOLD how sure on average over a box. Lower finds more.
THRESHOLD = 0.3
BOX_THRESHOLD = 0.5
MARGIN = 4
GRAY = (128, 128, 128)
# Cached results from covered photos are kept under this number. Raise it, and
# delete data/photos/masked, whenever a setting above or how a box is widened changes.
COVER_VERSION = 1

PROGRESS_EVERY = 500  # photos covered

# left, top, right, bottom, in pixels; right and bottom are just outside the box
Box = tuple[int, int, int, int]


@functools.cache
def _detector():
    from rapidocr import RapidOCR

    # The model file comes inside the rapidocr package, and runs on the processor.
    return RapidOCR(params={
        "Global.use_cls": False, "Global.use_rec": False, "Global.log_level": "error",
        "Det.thresh": THRESHOLD, "Det.box_thresh": BOX_THRESHOLD})


def find_text(image: Image.Image) -> list[Box]:
    """A box around each piece of writing the detector sees.

    Each is widened by its own height on both sides, within the picture, because
    the detector can stop short of a line's first letters.
    """
    found = _detector()(image.convert("RGB"), use_det=True, use_cls=False, use_rec=False)
    if found.boxes is None:
        return []
    boxes = []
    for x, y in (corners.T for corners in found.boxes):
        top, bottom = math.floor(y.min()), math.ceil(y.max())
        height = bottom - top
        boxes.append((max(math.floor(x.min()) - height, 0), top,
                      min(math.ceil(x.max()) + height, image.width), bottom))
    return boxes


def cover_text(image: Image.Image, boxes: list[Box]) -> Image.Image:
    """A copy of the image with each box, and MARGIN pixels around it, painted gray."""
    covered = image.convert("RGB")
    for left, top, right, bottom in boxes:
        area = (max(left - MARGIN, 0), max(top - MARGIN, 0),
                min(right + MARGIN, covered.width), min(bottom + MARGIN, covered.height))
        if area[0] < area[2] and area[1] < area[3]:
            covered.paste(GRAY, area)
    return covered


def cover_photo(cam_id: str, name: str) -> None:
    """Save the masked copy of a downloaded photo.

    Raises FinalTestLocked for a final-test camera until the final test.
    """
    image = store.open_photo(cam_id, name)
    covered = cover_text(image, find_text(image))
    store.write_atomically(store.photo_path(cam_id, name, masked=True),
                           lambda file: covered.save(file, "JPEG", quality=95))


def cover_cameras(wanted: dict[str, list[str]], say=functools.partial(print, flush=True),
                  cover=None, record=None) -> tuple[int, int]:
    """Cover these photos of each camera, but for bad ones and those with a copy already.

    An original that turns out to be unreadable is recorded as bad. Returns how
    many photos were covered and how many aren't downloaded yet.

    The final test gives its own cover(cam_id, name), for cover_photo, and
    record(cam_id, name, problem), called before a photo is recorded as bad.
    """
    cover = cover or cover_photo
    bad = store.bad_photos()
    covered = missing = 0
    for cam_id, names in wanted.items():
        for name in names:
            if name in bad.get(cam_id, {}) or store.photo_path(cam_id, name, masked=True).exists():
                continue
            if not store.photo_path(cam_id, name, masked=False).exists():
                missing += 1
                continue
            try:
                cover(cam_id, name)
            except (OSError, ValueError, SyntaxError):
                original = store.photo_path(cam_id, name, masked=False)
                problem = store.photo_problem(original.read_bytes())
                if not problem:  # the original is fine, so something else is wrong
                    raise
                if record:
                    record(cam_id, name, problem)
                store.record_bad(bad, [(cam_id, name, problem)])
                say(f"unreadable, recorded as bad: {name}")
                continue
            covered += 1
            if covered % PROGRESS_EVERY == 0:
                say(f"{datetime.now():%Y-%m-%d %H:%M:%S} {covered} covered")
    return covered, missing
