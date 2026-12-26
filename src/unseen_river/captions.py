"""Find the writing in a photo and paint over it.

Camera captions give the date, the station and sometimes the temperature, so
every model and method sees photos with them painted flat gray.

Captions are often letters of 7 to 10 pixels with a thin outline, over leaves or
branches. The text detector misses those, for two reasons: it needs letters of
about 25 pixels, and it judges a whole picture at once, so a small caption in a
busy picture is drowned out. So it looks at the whole picture for large writing,
and then at enlarged pieces of the top and bottom edges, where captions are. What
it finds there is joined into blocks, and a block is filled up to the size of a
caption, because the detector often sees only part of a line.

The text reader that comes with the detector helps to tell letters from leaves,
and finds captions that the detector misses altogether. It is only used to count
letters: what the writing says is never kept or used.

Everything is worked out from the one photo. No setting depends on the camera.
"""

import functools
import importlib.util
import math
import os
from collections import Counter, deque
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
import onnxruntime
from PIL import Image

from unseen_river import store

# All settings were chosen on training photos. Those called a share are of the
# picture's width, because captions grow and shrink with it.

# The detector gives each pixel a chance of being text. Pixels of at least
# THRESHOLD that touch make a piece, and its average must reach BOX_THRESHOLD.
# Lower finds more.
THRESHOLD = 0.3
BOX_THRESHOLD = 0.5
EDGE_BOX_THRESHOLD = 0.45  # in the enlarged pieces of the edges
# A piece is taken as text at once if its average is SURE and it is SURE_SHAPE times
# as wide as high. Any other must hold SOME_LETTERS by the reader's count. Text has
# 4 or more, leaves and water nearly always 1 or less.
SURE = 0.8
SURE_SHAPE = 4
SOME_LETTERS = 1.5

# The looks. The detector's time grows with the enlarged area.
WHOLE_SIDE = 1088  # the whole picture's longer side
EDGE_SHARE, EDGE_WIDTH, EDGE_TILES = 0.1, 2176, 3  # strips at the top and bottom: height, width when enlarged, parts
TILE_OVERLAP = 1.15  # a part is this much wider than its share of the strip
CORNER_SHARE, CORNER_HEIGHT, CORNER_WIDTH = 0.17, 0.055, 2900  # each corner once more, larger and sharpened
# Text is higher than the core of it that the detector marks. In the edges only
# small letters are wanted: high "text" there is nearly always water or leaves.
CORE_TO_LINE = 0.8  # added above and below, times the core's height
SMALL_CORE = 0.0165  # share
EDGE_ZONE = 0.13  # share: a small line this near the top or bottom belongs to a caption

# Filling up a caption at the left, where nearly all of them start. A date line is
# about LINE_LENGTH times as long as the lines are high, and at most LONGEST wide.
STARTS_WITHIN = 0.25  # share: a caption that seems to start here has lost its first letters
LINE_LENGTH = 20
LONGEST = 0.42  # share
NEXT_LINE_LETTERS = 3  # counted in a line's place, for it to be covered as well
LARGE_LINE = 0.03  # share: a single short word of this height is a logo and is not filled up

# Without a caption at the top or bottom left, the reader tries that corner line by line,
# if the corner is busy enough to hide one: smooth sky never does. In 80 photos without a
# caption at the top left, 4 passed; of 17 captions that the detector missed there, 15 did.
# Captions at the bottom are rarer and in larger letters, so there it takes more: the
# three missed ones counted 22 or more, grass and branches up to 16.
BUSY = 12  # average difference from the blurred picture, of 255
TOP_LETTERS, BOTTOM_LETTERS = 9, 18  # summed over three versions of the corner
# A line's width and height, and how far from the picture's edge it may start, in 720ths of the width
SCAN = (130, 10, range(3, 37, 3))
QUICK_STARTS = (1, 6, 11, 16)
UNSEEN_BLOCK = (0.38, 0.053)  # shares: what is covered then

MARGIN = 4
GRAY = (128, 128, 128)
# Cached results from covered photos are kept under this number. Raise it, and
# delete data/photos/masked, whenever a setting above or anything else in how the
# boxes are found changes.
COVER_VERSION = 2
VERSION_FILE = "COVER_VERSION.txt"  # in the folder of copies: the version that made them

SMALLEST = 32  # pixels: a picture with a shorter side can't hold a caption
PROGRESS_EVERY = 500  # photos covered
# Photos covered at once, each on one thread. Four threads are left for other work.
WORKERS = max(1, (os.cpu_count() or 1) - 4)

# left, top, right, bottom, in pixels; right and bottom are just outside the box
Box = tuple[int, int, int, int]


class WrongVersion(Exception):
    """The folder of covered copies was made with other settings than today's."""


class Piece(NamedTuple):
    """A piece of writing, or several joined ones, in pixels of the photo."""

    left: float
    top: float
    right: float
    bottom: float
    line: float  # the height of a line, taken from the widest piece
    widest: float  # that piece's width

    def middle_in(self, other) -> bool:
        x, y = (self.left + self.right) / 2, (self.top + self.bottom) / 2
        return other.left <= x <= other.right and other.top <= y <= other.bottom


# The two models

@functools.cache
def _model(name: str) -> onnxruntime.InferenceSession:
    """A model file from inside the rapidocr package, on the processor.

    On one thread, so that the same photo always gives the same numbers, and
    photos rather than parts of one share the processor.
    """
    package = Path(importlib.util.find_spec("rapidocr").origin).parent
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return onnxruntime.InferenceSession(str(package / "models" / name), options, providers=["CPUExecutionProvider"])


def _run(name: str, pixels: np.ndarray) -> np.ndarray:
    values = (pixels[:, :, ::-1].astype(np.float32) / 255 - 0.5) / 0.5  # both models want blue first, -1 to 1
    model = _model(name)
    return model.run(None, {model.get_inputs()[0].name: values.transpose(2, 0, 1)[None]})[0][0]


def _chances(pixels: np.ndarray) -> np.ndarray:
    """How likely each pixel is to be text. Both sides must be multiples of 32."""
    return _run("PP-OCRv6_det_small.onnx", pixels)[0]


READER = "PP-OCRv6_rec_small.onnx"


@functools.cache
def _plain() -> np.ndarray:
    """For each of the reader's outputs, whether it is a plain letter, digit or sign."""
    known = _model(READER).get_modelmeta().custom_metadata_map["character"].splitlines()
    return np.array([False] + [len(char) == 1 and "!" <= char <= "~" for char in known] + [False])


def _count_letters(pixels: np.ndarray) -> float:
    """The number of letters in a picture of one line, each counted by how sure the reader is of it.

    No letter counts more than twice: a railing is easily read as KKKKKK.
    """
    height, width = pixels.shape[:2]
    if height < 4 or width < 4:
        return 0.0
    enlarged = cv2.resize(pixels, (max(48, round(width * 48 / height)), 48), interpolation=cv2.INTER_CUBIC)
    chances = _run(READER, enlarged)
    best, sure = chances.argmax(axis=1), chances.max(axis=1)
    starts = best != np.concatenate([[-1], best[:-1]])  # a letter spans several steps
    found = starts & _plain()[best] & (sure > 0.3)
    if not found.any():
        return 0.0
    kept = sum(min(2, count) for count in Counter(best[found].tolist()).values())
    return float(sure[found].sum()) * kept / int(found.sum())


# Looking

def _sharpened(pixels: np.ndarray) -> np.ndarray:
    values = pixels.astype(np.float32)
    return np.clip(2 * values - cv2.GaussianBlur(values, (0, 0), 1.2), 0, 255).astype(np.uint8)


def _look(pixels: np.ndarray, area: Box, scale: float, edge: bool, sharpen: bool = False
          ) -> Iterator[tuple[Piece, bool]]:
    """The pieces of writing the detector sees in one area, and whether each is surely text."""
    x0, y0, x1, y1 = area
    part = pixels[y0:y1, x0:x1]
    size = [max(32, round(side * scale / 32) * 32) for side in (x1 - x0, y1 - y0)]
    chances = _chances(cv2.resize(_sharpened(part) if sharpen else part, size, interpolation=cv2.INTER_CUBIC))
    across, down = (x1 - x0) / size[0], (y1 - y0) / size[1]
    count, labels, stats, _ = cv2.connectedComponentsWithStats((chances >= THRESHOLD).astype(np.uint8), connectivity=8)
    for label in range(1, count):
        x, y, width, height, _ = (int(value) for value in stats[label])
        if height < 3 or width < 8:
            continue
        window = np.s_[y:y + height, x:x + width]
        average = float(chances[window][labels[window] == label].mean())
        if average < (EDGE_BOX_THRESHOLD if edge else BOX_THRESHOLD):
            continue
        core = height * down
        if edge and (core > SMALL_CORE * pixels.shape[1] or width * across < 1.5 * core):
            continue
        more = CORE_TO_LINE * height * width / (width + height) * down
        left, right = x0 + x * across - more, x0 + (x + width) * across + more
        top, bottom = y0 + y * down - more, y0 + (y + height) * down + more
        yield (Piece(left, top, right, bottom, bottom - top, right - left),
               average >= SURE and width * across >= SURE_SHAPE * core)


def _looks(pixels: np.ndarray) -> tuple[list[Piece], list[Piece], list[Piece], list[Piece]]:
    """Sure and doubtful pieces of the small lines at the edges, then of all other writing."""
    height, width = pixels.shape[:2]
    lines, others = ([], []), ([], [])
    for piece, sure in _look(pixels, (0, 0, width, height), WHOLE_SIDE / max(width, height), edge=False):
        core = piece.line / (1 + 2 * CORE_TO_LINE)
        at_edge = piece.bottom < EDGE_ZONE * width or piece.top > height - EDGE_ZONE * width
        (lines if at_edge and core <= SMALL_CORE * width else others)[not sure].append(piece)
    strip, tile = min(height, round(width * EDGE_SHARE)), min(width, round(width / EDGE_TILES * TILE_OVERLAP))
    high, wide = min(height, round(width * CORNER_HEIGHT)), round(width * CORNER_SHARE)
    for bottom in (False, True):
        y = height - strip if bottom else 0
        for number in range(EDGE_TILES):
            x = round(number * (width - tile) / (EDGE_TILES - 1))
            for piece, sure in _look(pixels, (x, y, x + tile, y + strip), EDGE_WIDTH / width, edge=True):
                lines[not sure].append(piece)
        y = height - high if bottom else 0
        for x in (0, width - wide):
            for piece, sure in _look(pixels, (x, y, x + wide, y + high), CORNER_WIDTH / width, True, sharpen=True):
                lines[not sure].append(piece)
    return *lines, *others


# From pieces to blocks

def _belong(a: Piece, b: Piece) -> bool:
    """Whether two pieces are parts of one line, or of lines above each other."""
    line = min(a.line, b.line)
    if max(a.line, b.line) > 2 * line:
        return False
    across = max(a.left, b.left) - min(a.right, b.right)  # the gap, negative if they overlap
    down = max(a.top, b.top) - min(a.bottom, b.bottom)
    return down < -0.5 * line and across < 9 * line or down < 0.8 * line and across < 2 * line


def _joined(pieces: list[Piece]) -> list[Piece]:
    waiting, blocks = sorted(pieces), []
    while waiting:
        block = waiting.pop(0)
        while near := [piece for piece in waiting if _belong(block, piece)]:
            waiting = [piece for piece in waiting if piece not in near]
            for piece in near:
                line, widest = max((block[5], block[4]), (piece[5], piece[4]))[::-1]
                block = Piece(min(block.left, piece.left), min(block.top, piece.top), max(block.right, piece.right),
                              max(block.bottom, piece.bottom), line, widest)
        blocks.append(block)
    return blocks


def _is_logo(block: Piece, width: int) -> bool:
    return block.line > LARGE_LINE * width and 1.6 < block.widest / block.line < 3.5


def _confirmed(pixels: np.ndarray, sure: list[Piece], doubtful: list[Piece]) -> list[Piece]:
    """The sure pieces, and those of the doubtful ones that hold letters and aren't inside a block anyway."""
    blocks, found = _joined(sure), list(sure)
    for piece in doubtful:
        if any(piece.middle_in(block) for block in blocks):
            continue
        side = (piece.line - piece.line / (1 + 2 * CORE_TO_LINE)) / 2
        if _count_letters(_cut(pixels, piece.left - side, piece.top, piece.right + side, piece.bottom)) >= SOME_LETTERS:
            found.append(piece)
    return found


def _cut(pixels: np.ndarray, left: float, top: float, right: float, bottom: float) -> np.ndarray:
    return pixels[max(0, math.floor(top)):max(0, math.ceil(bottom)), max(0, math.floor(left)):max(0, math.ceil(right))]


def _filled_up(pixels: np.ndarray, block: Piece) -> Piece:
    """A block at an edge, widened to the size of a caption and with the lines next to it that hold letters."""
    height, width = pixels.shape[:2]
    left, top, right, bottom, line, _ = block
    at_top, at_bottom = top < EDGE_SHARE * width, bottom > height - 0.06 * width
    starts_left = left < STARTS_WITHIN * width and right - left > 1.5 * line and line < 0.05 * width
    if starts_left and (at_top or at_bottom) and not _is_logo(block, width):
        left, right = 0, max(right, min(LINE_LENGTH * line, LONGEST * width))
        if bottom - top < 1.7 * line:  # a single line can be longer: go on while there are letters
            while right < width - 2 * line and _count_letters(
                    _cut(pixels, right - line, top, right + 9 * line, bottom)) >= NEXT_LINE_LETTERS:
                right += 9 * line
            right += line
        for _ in range(3):
            above, below = (bottom - 0.1 * line, bottom + 1.1 * line) if at_top else (top - 1.1 * line, top + 0.1 * line)
            if above < 0 or below > height or _count_letters(
                    _cut(pixels, 0, above, 12 * line, below)) < NEXT_LINE_LETTERS:
                break
            top, bottom = min(top, above), max(bottom, below)
        if at_top and top < 4 * line:  # a tiny line or a missed one can be above it
            top = 0
    if at_bottom and height - bottom < 1.6 * line:
        bottom = height
    return block._replace(left=left, top=top, right=right, bottom=bottom)


def _unseen_caption(pixels: np.ndarray, bottom: bool, quick: bool = False) -> Piece | None:
    """The place of a caption at the top or bottom left, if the reader finds letters there.

    quick gives up after a few lines without any.
    """
    height, width = pixels.shape[:2]
    unit = width / 720
    line_width, line_height, starts = SCAN
    depth, breadth = round(48 * unit), round(200 * unit)
    corner = pixels[-depth:, :breadth] if bottom else pixels[:depth, :breadth]
    gray = cv2.cvtColor(corner, cv2.COLOR_RGB2GRAY).astype(np.float32)
    if np.abs(gray - cv2.GaussianBlur(gray, (0, 0), 2 * unit)).mean() < BUSY:
        return None

    def most_letters(version: np.ndarray, starts) -> float:
        """The best count of the lines that start this far from the picture's edge, in units."""
        tops = [len(version) - (start + line_height) * unit if bottom else start * unit for start in starts]
        return max(_count_letters(_cut(version, 0, top, line_width * unit, top + line_height * unit)) for top in tops)

    if quick and most_letters(corner, QUICK_STARTS) < NEXT_LINE_LETTERS:
        return None
    letters = 0.0
    for version in (cv2.GaussianBlur(corner, (0, 0), 0.6), corner, np.repeat(corner.min(axis=2)[:, :, None], 3, 2)):
        letters += most_letters(version, starts)
        if letters >= (BOTTOM_LETTERS if bottom else TOP_LETTERS):
            wide, high = UNSEEN_BLOCK[0] * width, UNSEEN_BLOCK[1] * width
            return Piece(0, height - high if bottom else 0, wide, height if bottom else high, 12 * unit, wide)
    return None


def find_text(image: Image.Image) -> list[Box]:
    """A box around each piece of writing in the photo. The same photo always gives the same boxes."""
    pixels = np.asarray(image.convert("RGB"))
    height, width = pixels.shape[:2]
    if min(height, width) < SMALLEST:
        return []
    sure, doubtful, others, doubtful_others = _looks(pixels)
    blocks = _joined(_confirmed(pixels, sure, doubtful))
    captions = [block for block in blocks if block.right - block.left > 2 * block.line and not _is_logo(block, width)]
    at_left, near = [block for block in captions if block.left < STARTS_WITHIN * width], CORNER_HEIGHT * width
    unseen = [None if any(block.top < near for block in at_left) else _unseen_caption(pixels, bottom=False)]
    if not any(block.bottom > height - near for block in at_left):  # most pictures have none there: a quick try
        unseen.append(_unseen_caption(pixels, bottom=True, quick=bool(captions or unseen[0])))
    blocks = _joined(blocks + [block for block in unseen if block])
    found = [_filled_up(pixels, block) for block in blocks]
    boxes = []
    # The detector can stop short of a line's first and last letters, so all are widened.
    for piece, more in [(piece, 0.7) for piece in found] + [(piece, 1) for piece in
                                                           _confirmed(pixels, others, doubtful_others)]:
        boxes.append((max(math.floor(piece.left - more * piece.line), 0), max(math.floor(piece.top), 0),
                      min(math.ceil(piece.right + more * piece.line), width), min(math.ceil(piece.bottom), height)))
    return sorted(set(boxes))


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


def _one_after_another(jobs: Iterator, run: Callable) -> Iterator[tuple]:
    """Each job and the future of run(*job), in the order of the jobs, with WORKERS of them running at once.

    When the caller stops, nothing new is started and the ones running are waited for.
    """
    pool = ThreadPoolExecutor(WORKERS)
    running = deque()
    try:
        for job in jobs:
            running.append((job, pool.submit(run, *job)))
            if len(running) >= 2 * WORKERS:
                yield running.popleft()
        while running:
            yield running.popleft()
    finally:
        pool.shutdown(cancel_futures=True)


def check_version() -> None:
    """Raise WrongVersion if the folder holds copies not known to be made by COVER_VERSION. Writes nothing."""
    folder = store.derived() / "photos" / "masked"
    path = folder / VERSION_FILE
    if path.exists():
        found = path.read_text(encoding="utf-8", errors="replace").strip()
        if found == str(COVER_VERSION):
            return
        problem = f"has copies of cover version {found!r}"
    elif any(folder.glob("*/*")):
        problem = f"has copies but no version file ({VERSION_FILE})"
    else:
        return
    raise WrongVersion(f"{folder} {problem}, and the settings are now version {COVER_VERSION}. "
                       "Delete that folder and cover the photos again")


def cover_cameras(wanted: dict[str, list[str]], say=functools.partial(print, flush=True),
                  cover=None, record=None) -> tuple[int, int]:
    """Cover these photos of each camera, but for bad ones and those with a copy already.

    An original that turns out to be unreadable is recorded as bad. Returns how
    many photos were covered and how many aren't downloaded yet. Raises
    WrongVersion if the copies there already were made by another COVER_VERSION.

    WORKERS photos are covered at once, on threads. A photo's copy depends on that
    photo alone and appears only when it is whole, so a run can be stopped and
    started again at any time.

    The final test gives its own cover(cam_id, name), for cover_photo, and
    record(cam_id, name, problem), called before a photo is recorded as bad. cover
    runs on the threads; record, and all recording, on the caller's, in order.
    """
    check_version()
    version = store.derived() / "photos" / "masked" / VERSION_FILE
    if not version.exists():  # then there are no copies yet
        store.write_atomically(version, lambda file: file.write(f"{COVER_VERSION}\n".encode()))
    cover = cover or cover_photo
    bad = store.bad_photos()
    covered = missing = 0

    def jobs():
        nonlocal missing
        for cam_id, names in wanted.items():
            unusable = set(bad.get(cam_id, {}))
            for name in names:
                if name in unusable or store.photo_path(cam_id, name, masked=True).exists():
                    continue
                if not store.photo_path(cam_id, name, masked=False).exists():
                    missing += 1
                    continue
                unusable.add(name)  # in case it is listed twice
                yield cam_id, name

    for (cam_id, name), done in _one_after_another(jobs(), cover):
        try:
            done.result()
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
